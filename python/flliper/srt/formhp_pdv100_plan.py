# SPDX-License-Identifier: Apache-2.0
"""formhp_pdv100_plan -- pd-v100 (21.12.2026): the PLANNER of the V100 prefill group (P) of Mistral Large 5 / NemoChonk-Nano under Form B.

Decisions:

F1 (D takes over only when its MEASURED remaining time is shorter), F2
 (no size limit), F3 the pinned rotating part (~35 GiB)
Variant S (the V100 hold only the fp8 index of the cache, K/V stays in the ONE host copy), the experts' ONE host store repacked
on the card.

WHAT IT DECIDES (pure, CPU-tested, no number of its own -- every rate is a MEASUREMENT handed in, a missing one is a named refusal
:class:`PlanError`, never a default):
  * BOOT (:func:`boot_plan`): the stage ORDER (which card runs blocks [0, k)) and each card's FIXED blocks -- the outer end of its side,
    contiguous, as many as its measured room holds next to its posts and the index of the longest job; everything else is the ROTATING part
    (the host store, its bytes = the F3 post);
  * JOB (:func:`plan_job`): the split k, the chunk size T (one of the measured row counts), the RESIDENT extras (a job's spare room keeps
    rotating blocks of its side on the card: streamed once, not per chunk), the stage times of every chunk at its depth -- compute (the blocks'
    measured us a token at T, the indexer at the depth, the sparse attention, the raw -> TM repack of every streamed MoE block, the variant-S
    K/V gather) against the ingress (streamed bytes + hand-off rows + K/V picks, over the card's measured H2D rate; copies overlap compute) --
    the pipeline's total (fill + steady + drain) and the single-chunk FLOOR (a short prompt: both stages one after the other, the second
    prefetching its first slots meanwhile);
  * HAND-OFF (:func:`handoff_verdict`, user F1): D takes over only when (drain wait + copy-in + the rest at D's measured rate at that depth) is
    shorter than P's remaining time; without D's measured rate there is no hand-off (named).

Lines: ``PDV100-PLAN boot ...``, ``PDV100-PLAN job ...``, ``PDV100-HANDOFF ...``.

Fremdprojekte: none taken (a flow-shop of two stages with a streaming bound; the same shape as formhp_pf2b_stages' planner, which prices Qwen's
two layer families and cannot express Mistral's four block kinds, the weight stream or variant S -- read, not reused).
"""
from __future__ import annotations

import bisect
import dataclasses
import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

MARK = "PDV100-PLAN"
HANDOFF_MARK = "PDV100-HANDOFF"
MIB = 1 << 20

KIND_GDP_MOE = "gdp+moe"
KIND_ATTN_MOE = "attn+moe"
KIND_GDP_NONE = "gdp+none"
KIND_GDP_DENSE = "gdp+dense"
KINDS = (KIND_GDP_MOE, KIND_ATTN_MOE, KIND_GDP_NONE, KIND_GDP_DENSE)


class PlanError(ValueError):
    """A plan cannot be made from what was handed in (a rate missing, no room) -- named, never a guessed number."""


@dataclasses.dataclass(frozen=True)
class Block:
    idx: int
    kind: str
    nbytes: int                      # the compact bytes a block streams / occupies (experts in the store's form + dense MXFP8)
    wire: int = 0                    # the bytes it streams when they differ from what it occupies (the worker unpacks MXFP8 to fp16 ON the
                                     # card: a slot holds packed + unpacked, the link carries the packed record); 0 = nbytes

    @property
    def wire_bytes(self) -> int:
        return int(self.wire) if self.wire else int(self.nbytes)

    @property
    def moe(self) -> bool:
        return self.kind.endswith("moe")

    @property
    def attn(self) -> bool:
        return self.kind.startswith("attn")


def kinds_from_pattern(pattern: str) -> List[str]:
    """The block kinds of a ``hybrid_layer_pattern`` (``M`` GDP / ``*`` attention open a block, ``-`` dense / ``E`` MoE give it its FFN) -- the
    rule of configs/mistral_large_5.parse_hybrid_layer_pattern, written here because that module imports transformers (a test pins the two)."""
    mix: List[str] = []
    ffn: List[Optional[str]] = []
    for pos, sym in enumerate(pattern):
        if sym in "M*":
            mix.append("gdp" if sym == "M" else "attn")
            ffn.append(None)
        elif sym in "-E" and mix and ffn[-1] is None:
            ffn[-1] = "dense" if sym == "-" else "moe"
        else:
            raise PlanError(f"unexpected {sym!r} at position {pos} of the pattern")
    return [f"{m}+{f or 'none'}" for m, f in zip(mix, ffn)]


def blocks_from(pattern: str, bytes_by_kind: Mapping[str, int]) -> Tuple[Block, ...]:
    kinds = kinds_from_pattern(pattern)
    miss = sorted({k for k in kinds if k not in bytes_by_kind})
    if miss:
        raise PlanError(f"no bytes for block kind(s) {miss} (the checkpoint's own header sizes them)")
    return tuple(Block(i, k, int(bytes_by_kind[k])) for i, k in enumerate(kinds))


@dataclasses.dataclass(frozen=True)
class Geometry:
    """Per-token bytes of the model the planner prices (from the model's config, never typed in here)."""
    stream_bytes: int                # the stage hand-off row: [residual streams, hidden] in the stream dtype
    embed_bytes: int                 # one embedding row the first stage reads
    kv_bytes: int                    # K + V row of one SDSA layer in the host copy (int8 rows)
    index_bytes: int                 # one index key of one SDSA layer (fp8 + scale) -- what variant S keeps on the card
    topk: int                        # picks a query reads


@dataclasses.dataclass(frozen=True)
class CardRates:
    """What the bank (karte/pdv100/bank_v100.py) measured on ONE card, as the planner reads it."""
    name: str
    h2d_gbs: float                                   # pinned host -> card, a whole block (copy engine, next to compute)
    us_per_token: Mapping[str, Mapping[int, float]]  # block kind -> {rows: us a token of that block's compute at that chunk size}
    idx_us_per_row: Mapping[int, float]              # ONE SDSA layer's indexer + top-k, us a query row at depth (keys)
    attn_us_per_row: float                           # ONE SDSA layer's sparse attention over its picks, us a query row
    convert_ms_per_block: float                      # the raw -> TurboMind repack of one streamed MoE block
    kv_gather_gbs: float                             # variant S: scattered K/V rows read from the host copy
    room_mib: float                                  # NVML free at the planning event minus the card's posts (context, floor, work, streams, slots)
    #: device 21.12. (P group run, v100a fixed [0..6] + 2 slots): the activations of a chunk are NOT in room_mib -- 8k and 16k
    #: chunks ran out of memory ("15.43 GiB in use, tried to allocate 528 MiB"). Measured from the stage's peaks at two or more chunk
    #: lengths (the pieces fixed): MiB a CHUNK row holds (its residual streams, the MoE shortcut) and the pieces' working memory (the mixer
    #: piece, the feed-forward piece with its MoE pass, the indexer step) -- 0 / 0 = not priced (the old plans)
    act_mib_per_row: float = 0.0
    work_mib: float = 0.0
    #: the MiB of the stream's slots inside room_mib's posts -- a card whose side is all fixed has no slot (formhp_pdv100_worker.PStage
    #: builds slots only for streamed blocks), v100b all its MoE fixed
    slots_mib: float = 0.0
    #: pd85 (22.12.2026): the attention blocks' measured times hold their index and their attention already (stage_run runs whole blocks, the K/V on the
    #: card, depth 0 .. T). The plan put them on top a second time -- 9.3 + 2.49 us a row a layer, 1.5 s a pass of 59k: planned 20.5 s, both stages took 17.6
    #: (c11), planned 23.7, took 19.9 (22.12.). With this set only what the measurement does NOT hold comes on top (:meth:`attn_us`)
    attn_in_blocks: bool = False
    host_us_per_row: float = 0.0             # one layer's K / V to the host copy and its picks' bookkeeping, us a row (measured 22.12.: 0.65 + 0.33)

    def attn_us(self, depth: float, rows: float) -> float:
        """us a row of ONE sparse-MQA layer on top of its block's time, for ``rows`` rows behind ``depth`` keys."""
        if not self.attn_in_blocks:
            return self.idx_us(depth + rows / 2.0) + float(self.attn_us_per_row)
        # the index is linear in the keys: what the keys before the chunk add to the chunk's own triangle
        return self.idx_us(depth + rows / 2.0, origin=True) - self.idx_us(rows / 2.0, origin=True) + float(self.host_us_per_row)

    def act_mib(self, rows: int) -> float:
        return (float(self.work_mib) + float(self.act_mib_per_row) * float(rows)) if rows > 0 else 0.0

    def max_rows(self, used_mib: float) -> int:
        """The longest chunk this card holds next to ``used_mib`` of its room (fixed blocks, the index of the longest job); 0 = none."""
        if self.act_mib_per_row <= 0:
            raise PlanError(f"{self.name}: no measured activation memory a chunk row (act_mib_per_row)")
        return max(0, int((float(self.room_mib) - float(used_mib) - float(self.work_mib)) / float(self.act_mib_per_row)))

    def us_tok(self, kind: str, rows: int) -> float:
        tab = self.us_per_token.get(kind)
        if not tab:
            raise PlanError(f"{self.name}: no measured compute for block kind {kind}")
        return interp_log(tab, rows)

    def idx_us(self, depth: float, origin: bool = False) -> float:
        """``origin``: below the first measured depth on the line through 0 (no keys, no work) instead of flat."""
        if not self.idx_us_per_row:
            raise PlanError(f"{self.name}: no measured indexer rate")
        if origin:
            x0 = min(self.idx_us_per_row)
            if depth < x0:
                return float(self.idx_us_per_row[x0]) * max(0.0, float(depth)) / float(x0)
        return interp_lin(self.idx_us_per_row, depth)


def interp_log(tab: Mapping[int, float], x: float) -> float:
    """Linear in log(rows) between the measured points, flat outside them (the nearest measurement, never an extrapolated slope)."""
    pts = sorted((int(k), float(v)) for k, v in tab.items())
    if len(pts) == 1 or x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    i = bisect.bisect_right([p[0] for p in pts], x)
    (x0, y0), (x1, y1) = pts[i - 1], pts[i]
    t = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
    return y0 + t * (y1 - y0)


def interp_lin(tab: Mapping[int, float], x: float) -> float:
    """Linear in depth between the measured points; beyond the last one the slope of the last two (the indexer is linear in the keys),
    below the first flat."""
    pts = sorted((int(k), float(v)) for k, v in tab.items())
    if len(pts) == 1:
        return pts[0][1] * (max(x, 1.0) / max(pts[0][0], 1))
    if x <= pts[0][0]:
        return pts[0][1]
    i = min(bisect.bisect_right([p[0] for p in pts], x), len(pts) - 1)
    (x0, y0), (x1, y1) = pts[i - 1], pts[i]
    return y0 + (x - x0) * (y1 - y0) / (x1 - x0)


# ------------------------------------------------------------------------------------------------------------------------------------------
# boot
# ------------------------------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class BootPlan:
    order: Tuple[str, str]                    # (card of blocks [0, k), card of blocks [k, n))
    fixed: Mapping[str, Tuple[int, ...]]      # card -> its fixed blocks (contiguous at the outer end of its side)
    rotating: Tuple[int, ...]                 # every other block: the host store
    host_bytes: int
    line: str
    split: Optional[int] = None               # the boot's k when the boot fixes it (:func:`boot_by_links`); None = each job's choice


def boot_plan(blocks: Sequence[Block], cards: Mapping[str, CardRates], order: Tuple[str, str], geometry: Geometry, max_ctx: int,
              rows: int = 0) -> BootPlan:
    """The fixed blocks of each card: from the outer end of its side inward, contiguous, while they fit its room next to the index of the
    longest job (variant S: ``max_ctx`` index keys of every SDSA layer that may run on it -- the SDSA layers of its half and of the middle,
    priced as all SDSA layers of the model: a split k moves layers between the cards) AND the activations of a chunk of ``rows`` (the
    largest chunk the jobs of this boot may use: :meth:`CardRates.act_mib`)."""
    if len(order) != 2 or order[0] == order[1] or any(c not in cards for c in order):
        raise PlanError(f"order {order} must name the two cards of {sorted(cards)}")
    n_attn = sum(1 for b in blocks if b.attn)
    fixed: Dict[str, Tuple[int, ...]] = {}
    taken: set = set()
    for side, name in enumerate(order):
        room = float(cards[name].room_mib) * MIB - n_attn * geometry.index_bytes * float(max_ctx) - cards[name].act_mib(rows) * MIB
        seq = list(blocks) if side == 0 else list(reversed(blocks))
        got: List[int] = []
        for b in seq:
            if b.idx in taken or b.nbytes > room:
                break
            room -= b.nbytes
            got.append(b.idx)
        fixed[name] = tuple(sorted(got))
        taken.update(got)
    rot = tuple(b.idx for b in blocks if b.idx not in taken)
    host = sum(blocks[i].wire_bytes for i in rot)
    line = (f"{MARK} boot order={order[0]}>{order[1]} fixed " + " ".join(f"{c}={_span(fixed[c])}" for c in order)
            + f" rotating={len(rot)} blocks host={host / 2**30:.2f} GiB max_ctx={max_ctx} chunk_rows={rows}")
    return BootPlan(tuple(order), fixed, rot, host, line)


def _span(ix: Sequence[int]) -> str:
    return f"[{ix[0]}..{ix[-1]}]({len(ix)})" if ix else "[]"


# ------------------------------------------------------------------------------------------------------------------------------------------
# job
# ------------------------------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class StageCost:
    compute_ms: float
    ingress_ms: float
    parts: Mapping[str, float]
    sim_ms: Optional[float] = None            # the two-slot timeline (:func:`two_slot_ms`); None = the bound max(compute, ingress)

    @property
    def ms(self) -> float:
        # the copy engine overlaps the compute stream (two slots): block by block (sim_ms) -- the bound max(compute, ingress) only when the
        # timeline was not drawn; device 21.12.: the bound was 27 % short of a measured P group run (16.0 s planned, 22.0 s measured)
        if self.sim_ms is not None:
            return self.sim_ms
        return max(self.compute_ms, self.ingress_ms)

    @property
    def bound(self) -> str:
        return "stream" if self.ingress_ms > self.compute_ms else "compute"


def two_slot_ms(order: Sequence[int], compute_ms: Mapping[int, float], fetch_ms: Mapping[int, float], start_ms: float = 0.0) -> float:
    """The P worker's timeline of one chunk (formhp_pdv100_worker.PStage.run_chunk, two slots): the first streamed block's bytes are asked
    for at the start; when a streamed block is READY (its bytes in), the next streamed block's bytes are asked for into the other slot
    (free: its block computed before this one) -- the copy engine serves the asks in order, the compute stream runs the blocks in order,
    a streamed block waits for its bytes. ``fetch_ms`` names the streamed blocks. -> ms of the chunk."""
    S = [b for b in order if b in fetch_ms]
    t = float(start_ms)
    copy = float(start_ms)
    done: Dict[int, float] = {}
    if S:
        copy = copy + float(fetch_ms[S[0]])
        done[S[0]] = copy
    for b in order:
        if b in fetch_ms:
            k = S.index(b)
            t = max(t, done[b])
            if k + 1 < len(S):
                copy = max(copy, t) + float(fetch_ms[S[k + 1]])
                done[S[k + 1]] = copy
        t += float(compute_ms[b])
    return t


def stage_cost(card: CardRates, blocks: Sequence[Block], ids: Sequence[int], streamed: Iterable[int], rows: int, depth: float,
               first: bool, geometry: Geometry) -> StageCost:
    """One chunk of ``rows`` tokens at ``depth`` (tokens before it) through the blocks ``ids`` on ``card``; ``streamed`` = those of them that
    come over the link this chunk; ``first`` = the card runs block 0 (it reads embedding rows) -- else it receives the hand-off rows."""
    streamed = set(streamed)
    comp = 0.0
    attn_ms = 0.0
    kv_bytes = 0.0
    union = min(depth + rows, rows * geometry.topk)          # the distinct K/V rows a chunk's queries pick in one SDSA layer
    per_block: Dict[int, float] = {}
    for i in ids:
        b = blocks[i]
        c = card.us_tok(b.kind, rows) * rows / 1000.0
        comp += c
        if b.attn:
            a_ms = card.attn_us(depth, rows) * rows / 1000.0
            attn_ms += a_ms
            kv_bytes += union * geometry.kv_bytes
            c += a_ms + (union * geometry.kv_bytes / (float(card.kv_gather_gbs) * 1e6) if card.kv_gather_gbs > 0 else 0.0)
        per_block[i] = c
    n_conv = sum(1 for i in streamed if blocks[i].moe)
    conv_ms = n_conv * float(card.convert_ms_per_block)
    if kv_bytes and card.kv_gather_gbs <= 0:
        raise PlanError(f"{card.name}: no measured K/V gather rate (variant S)")
    kv_ms = kv_bytes / (float(card.kv_gather_gbs) * 1e6) if kv_bytes else 0.0
    w_bytes = sum(blocks[i].wire_bytes for i in streamed)
    hand = rows * (geometry.embed_bytes if first else geometry.stream_bytes)
    if card.h2d_gbs <= 0:
        raise PlanError(f"{card.name}: no measured H2D rate")
    ingress = (w_bytes + hand + kv_bytes) / (float(card.h2d_gbs) * 1e6)
    parts = {"blocks_ms": comp, "attn_ms": attn_ms, "convert_ms": conv_ms, "kv_ms": kv_ms, "weights_mib": w_bytes / MIB,
             "hand_mib": hand / MIB, "kv_mib": kv_bytes / MIB}
    fetch = {i: blocks[i].wire_bytes / (float(card.h2d_gbs) * 1e6) + (float(card.convert_ms_per_block) if blocks[i].moe else 0.0)
             for i in ids if i in streamed}
    sim = two_slot_ms(list(ids), per_block, fetch, start_ms=hand / (float(card.h2d_gbs) * 1e6))
    return StageCost(comp + attn_ms + conv_ms + kv_ms, ingress, parts, sim)


@dataclasses.dataclass(frozen=True)
class JobPlan:
    tokens: int
    prefix: int
    k: int
    rows: int
    chunks: int
    resident: Mapping[str, Tuple[int, ...]]
    first_chunk: Tuple[StageCost, StageCost]
    total_s: float
    floor_s: float
    line: str

    @property
    def tok_s(self) -> float:
        return self.tokens / self.total_s if self.total_s > 0 else 0.0


def _sides(blocks: Sequence[Block], k: int) -> Tuple[List[int], List[int]]:
    return list(range(0, k)), list(range(k, len(blocks)))


def plan_job(tokens: int, prefix: int, boot: BootPlan, blocks: Sequence[Block], cards: Mapping[str, CardRates], geometry: Geometry,
             row_choices: Sequence[int], job_room_mib: Optional[Mapping[str, float]] = None) -> JobPlan:
    """The best split k and chunk size for a job of ``tokens`` new tokens after ``prefix`` cached ones. A split must keep every fixed block on
    its card's side. ``job_room_mib`` = each card's room for THIS job beyond its boot posts (its spare after the fixed blocks, minus the index
    of this job's context): rotating blocks of its side that fit there stay RESIDENT (streamed once)."""
    if tokens <= 0:
        raise PlanError("a job needs new tokens")
    a, b = boot.order
    fa, fb = boot.fixed.get(a, ()), boot.fixed.get(b, ())
    k_lo = (max(fa) + 1) if fa else 1
    k_hi = min(fb) if fb else len(blocks) - 1
    if boot.split is not None:
        k_lo = k_hi = int(boot.split)
    if k_lo > k_hi:
        raise PlanError(f"the fixed blocks {_span(fa)} / {_span(fb)} leave no split")
    rows_ok = sorted({int(r) for r in row_choices if int(r) > 0})
    if not rows_ok:
        raise PlanError("no measured chunk size")
    best: Optional[JobPlan] = None
    for k in range(k_lo, k_hi + 1):
        side_a, side_b = _sides(blocks, k)
        res = {}
        for name, side, fx in ((a, side_a, fa), (b, side_b, fb)):
            room = float((job_room_mib or {}).get(name, 0.0)) * MIB
            extra: List[int] = []
            for i in sorted((i for i in side if i not in fx), key=lambda i: -blocks[i].nbytes):   # the biggest saves the most stream
                if blocks[i].nbytes <= room:
                    room -= blocks[i].nbytes
                    extra.append(i)
            res[name] = tuple(sorted(extra))
        st_a = [i for i in side_a if i not in fa and i not in res[a]]
        st_b = [i for i in side_b if i not in fb and i not in res[b]]
        for rows in rows_ok:
            t = min(rows, tokens)
            n = -(-tokens // t)
            costs: List[Tuple[StageCost, StageCost]] = []
            for c in range(n):
                d = prefix + c * t
                ca = stage_cost(cards[a], blocks, side_a, st_a if c else st_a + list(res[a]), t, d, True, geometry)
                cb = stage_cost(cards[b], blocks, side_b, st_b if c else st_b + list(res[b]), t, d, False, geometry)
                costs.append((ca, cb))
            total_ms = costs[0][0].ms + sum(max(costs[c + 1][0].ms, costs[c][1].ms) for c in range(n - 1)) + costs[-1][1].ms
            # a single chunk: the second stage prefetches its first two slots while the first runs
            pre = min(costs[0][0].ms, 2 * max((blocks[i].wire_bytes for i in st_b), default=0) / (float(cards[b].h2d_gbs) * 1e6))
            floor_ms = costs[0][0].ms + max(costs[0][1].compute_ms, costs[0][1].ingress_ms - pre)
            if n == 1:
                total_ms = floor_ms
            cand = JobPlan(tokens, prefix, k, t, n, res, costs[0], total_ms / 1000.0, floor_ms / 1000.0, "")
            if best is None or cand.total_s < best.total_s - 1e-12:
                best = cand
    assert best is not None
    ca, cb = best.first_chunk
    line = (f"{MARK} job tokens={tokens} prefix={prefix} k={best.k} rows={best.rows} chunks={best.chunks} "
            f"stage1={boot.order[0]} {ca.ms:.0f} ms ({ca.bound}: compute {ca.compute_ms:.0f} / ingress {ca.ingress_ms:.0f}) "
            f"stage2={boot.order[1]} {cb.ms:.0f} ms ({cb.bound}: compute {cb.compute_ms:.0f} / ingress {cb.ingress_ms:.0f}) "
            f"resident={sum(len(v) for v in best.resident.values())} total={best.total_s:.2f} s ({best.tok_s:.0f} tok/s) floor={best.floor_s:.2f} s")
    return dataclasses.replace(best, line=line)


# ------------------------------------------------------------------------------------------------------------------------------------------
# chunk x fixed blocks
# ------------------------------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Layout:
    rows: int                                 # the boot's longest chunk (the activations priced for it)
    boot: BootPlan
    jobs: Mapping[int, JobPlan]               # tokens -> the job's plan on this boot (chunks <= rows)


def chunk_limit(blocks: Sequence[Block], cards: Mapping[str, CardRates], order: Tuple[str, str], geometry: Geometry, max_ctx: int) -> int:
    """The longest chunk BOTH cards hold with no fixed block (the index of ``max_ctx`` beside it) -- the top of the chunk lengths worth
    pricing."""
    n_attn = sum(1 for b in blocks if b.attn)
    idx_mib = n_attn * geometry.index_bytes * float(max_ctx) / MIB
    return min(cards[c].max_rows(idx_mib) for c in order)


def layouts(tokens: Sequence[int], blocks: Sequence[Block], cards: Mapping[str, CardRates], order: Tuple[str, str], geometry: Geometry,
            max_ctx: int, row_choices: Sequence[int]) -> List[Layout]:
    """Every boot a chunk length of ``row_choices`` allows (up to :func:`chunk_limit`): its fixed blocks next to that chunk's activations
    (:func:`boot_plan`), and each job of ``tokens`` planned on it with chunks no longer than that. -> the layouts, the longest chunk first."""
    top = chunk_limit(blocks, cards, order, geometry, max_ctx)
    out: List[Layout] = []
    for r in sorted({int(x) for x in row_choices if 0 < int(x) <= top}, reverse=True):
        bp = boot_plan(blocks, cards, order, geometry, max_ctx, rows=r)
        jobs = {}
        for t in tokens:
            try:
                jobs[int(t)] = plan_job(int(t), 0, bp, blocks, cards, geometry, [x for x in row_choices if 0 < int(x) <= r])
            except PlanError:
                continue
        out.append(Layout(r, bp, jobs))
    return out


def best_layout(lays: Sequence[Layout], tokens: int) -> Optional[Layout]:
    got = [ly for ly in lays if int(tokens) in ly.jobs]
    return min(got, key=lambda ly: ly.jobs[int(tokens)].total_s) if got else None


def layout_lines(lays: Sequence[Layout], tokens: Sequence[int]) -> List[str]:
    """The table: one line per chunk length (fixed blocks per card, each job's time and rate), then the best per job."""
    lines = []
    for ly in lays:
        fx = " ".join(f"{c}={_span(ly.boot.fixed[c])}" for c in ly.boot.order)
        cells = " ".join(f"{t // 1000}k={ly.jobs[t].total_s:.1f}s/{ly.jobs[t].tok_s:.0f}tok/s(T={ly.jobs[t].rows}x{ly.jobs[t].chunks})"
                         for t in tokens if t in ly.jobs)
        lines.append(f"{MARK} layout chunk<={ly.rows} fixed {fx} host={ly.boot.host_bytes / 2**30:.1f} GiB: {cells}")
    for t in tokens:
        b = best_layout(lays, t)
        if b is not None:
            j = b.jobs[t]
            lines.append(f"{MARK} best {t} tokens: chunk<={b.rows} (T={j.rows} x {j.chunks}) fixed "
                         + " ".join(f"{c}={_span(b.boot.fixed[c])}" for c in b.boot.order) + f" k={j.k} -> {j.total_s:.1f} s, {j.tok_s:.0f} tok/s")
    return lines


# ------------------------------------------------------------------------------------------------------------------------------------------
# the boot by the measured links
# ------------------------------------------------------------------------------------------------------------------------------------------
def streams_hidden(card: CardRates, block: Block, rows: int) -> bool:
    """The RULE: a card streams a block only when the block's bytes cross its link while the block before it computes -- its fetch at the
    card's measured H2D no longer than its own compute at ``rows`` (the long jobs' chunk). v100b 21.12.: 2.0 GB at 3.30 GB/s = 0.61 s
    against 0.40 s of compute at 32k rows -> no; v100a at 13.37 GB/s: 0.15 s -> yes."""
    fetch_ms = block.wire_bytes / (float(card.h2d_gbs) * 1e6)
    return fetch_ms <= card.us_tok(block.kind, rows) * rows / 1000.0


def boot_by_links(blocks: Sequence[Block], cards: Mapping[str, CardRates], order: Tuple[str, str], geometry: Geometry, max_ctx: int,
                  rows: int) -> BootPlan:
    """The boot when ONE card's link cannot hide a MoE block's stream (:func:`streams_hidden` at the long chunk ``rows``): that card's side
    is ALL FIXED -- from its outer end inward, as long as the blocks, the index of their SDSA layers (``max_ctx`` keys) and a chunk's
    activations fit its room with its slots given back (it streams nothing: no slot) -- and the split k is where its side ends; the other
    card takes the rest, its fixed blocks from its outer end as :func:`boot_plan` lays them. Both links hide the stream (or neither): the
    plain :func:`boot_plan`, the split left to each job."""
    moe = [b for b in blocks if b.moe]
    if not moe:
        return boot_plan(blocks, cards, order, geometry, max_ctx, rows=rows)
    heavy = max(moe, key=lambda b: b.wire_bytes)
    slow = [c for c in order if not streams_hidden(cards[c], heavy, rows)]
    if len(slow) != 1:
        return boot_plan(blocks, cards, order, geometry, max_ctx, rows=rows)
    s = slow[0]
    f = order[1] if s == order[0] else order[0]
    cs, cf = cards[s], cards[f]
    room = (float(cs.room_mib) + float(cs.slots_mib) - cs.act_mib(rows)) * MIB
    seq = list(blocks) if s == order[0] else list(reversed(blocks))
    got: List[int] = []
    for b in seq:
        need = b.nbytes + (geometry.index_bytes * float(max_ctx) if b.attn else 0.0)
        if need > room:
            break
        room -= need
        got.append(b.idx)
    if not got or len(got) == len(blocks):
        raise PlanError(f"{s}: its side cannot be all fixed (room {cs.room_mib:.0f} MiB + slots {cs.slots_mib:.0f})")
    k = (max(got) + 1) if s == order[0] else min(got)
    side_f = [b for b in blocks if (b.idx >= k if s == order[0] else b.idx < k)]
    n_attn_f = sum(1 for b in side_f if b.attn)
    room_f = float(cf.room_mib) * MIB - n_attn_f * geometry.index_bytes * float(max_ctx) - cf.act_mib(rows) * MIB
    seq_f = side_f if f == order[0] else list(reversed(side_f))
    got_f: List[int] = []
    for b in seq_f:
        if b.nbytes > room_f:
            break
        room_f -= b.nbytes
        got_f.append(b.idx)
    fixed = {s: tuple(sorted(got)), f: tuple(sorted(got_f))}
    taken = set(got) | set(got_f)
    rot = tuple(b.idx for b in blocks if b.idx not in taken)
    host = sum(blocks[i].wire_bytes for i in rot)
    line = (f"{MARK} boot by links: {s} streams no MoE block ({heavy.wire_bytes / 2**30:.2f} GiB at {cs.h2d_gbs:.2f} GB/s against its compute at "
            f"{rows} rows) -> its side all fixed {_span(fixed[s])}, k={k}; {f} fixed {_span(fixed[f])} + {len(rot)} streamed "
            f"(host {host / 2**30:.2f} GiB) max_ctx={max_ctx} chunk_rows={rows}")
    return BootPlan(tuple(order), fixed, rot, host, line, split=k)


def resident_after_first(card: CardRates, blocks: Sequence[Block], side: Sequence[int], streamed: Sequence[int], rows: int,
                         max_ctx_rows: int, geometry: Geometry) -> List[int]:
    """The block cache (worker.PStage.set_capacity / _plan_slots): the streamed blocks that stay RESIDENT after a job's first chunk -- the
    card's room with its two slots given back, minus its fixed blocks, the job's index rows and its booked activations, in slots of the
    largest streamed block; all of them when the slots suffice, else the first n - 2 (two rotate). 0 slots' worth of slots_mib: none."""
    if not streamed or card.slots_mib <= 0 or card.act_mib_per_row <= 0:
        return []
    slot = max(blocks[i].nbytes for i in streamed) / MIB
    fixed = sum(blocks[i].nbytes for i in side if i not in set(streamed)) / MIB
    idx = sum(1 for i in side if blocks[i].attn) * geometry.index_bytes * float(max_ctx_rows) / MIB
    free = float(card.room_mib) + float(card.slots_mib) - fixed - idx - card.act_mib(rows)
    n = max(2, int(free // slot))
    if n >= len(streamed):
        return list(streamed)
    return list(streamed)[:n - 2]


def job_chunk(tokens: int, prefix: int, boot: BootPlan, blocks: Sequence[Block], cards: Mapping[str, CardRates], geometry: Geometry,
              rows_max: int, rows_min: int = 4096, cache: bool = True, mode: str = "free",
              parts: Optional[Dict[str, float]] = None) -> Tuple[int, int, float]:
    """The job of ``tokens`` cut into c EQUAL chunks (c = 1, 2, ...; a chunk never longer than
    ``rows_max``, never shorter than ``rows_min`` unless it is the only one), each priced by its two-slot timelines at its depth on the
    boot's split, the pipeline's total -> (rows a chunk, chunks, seconds) of the least total. ``mode`` = when the two cards compute
    (formhp_pdv100_load: both at once, stage 2 at half speed beside stage 1, or one after the other). ``parts`` (filled): ``s1_s`` = the
    seconds until stage 1's last pass ends -- what stage 1 can hold its own clock against; stage 2's last pass comes after it."""
    from flliper.srt.formhp_pdv100_load import pipeline_ms

    if boot.split is None:
        raise PlanError("job_chunk needs the boot's split (boot_by_links, or a BootPlan with split)")
    a, b = boot.order
    k = int(boot.split)
    side_a, side_b = _sides(blocks, k)
    st_a = [i for i in side_a if i not in boot.fixed.get(a, ())]
    st_b = [i for i in side_b if i not in boot.fixed.get(b, ())]
    best: Optional[Tuple[int, int, float]] = None
    # the chunk counts tried: every c up to 8 above the memory's floor, then 25 % steps (a long job's planning stays well under a second)
    c_floor = max(1, -(-int(tokens) // max(1, int(rows_max))))
    cs: List[int] = []
    c = c_floor
    while True:
        cs.append(c)
        if -(-int(tokens) // c) < int(rows_min) or c >= int(tokens):
            break
        c = c + 1 if c < c_floor + 8 else max(c + 1, int(c * 1.25))
    for c in cs:
        t = -(-int(tokens) // c)
        if t > int(rows_max):
            continue
        if t < int(rows_min) and c > 1:
            break
        costs = []
        ctx = int(prefix) + int(tokens)
        ra = resident_after_first(cards[a], blocks, side_a, st_a, t, ctx, geometry) if cache else []
        rb = resident_after_first(cards[b], blocks, side_b, st_b, t, ctx, geometry) if cache else []
        for j in range(c):
            rows = min(t, int(tokens) - j * t)
            if rows <= 0:
                break
            d = int(prefix) + j * t
            sa = st_a if j == 0 else [i for i in st_a if i not in ra]    # after the first chunk the cache's blocks move nothing
            sb = st_b if j == 0 else [i for i in st_b if i not in rb]
            costs.append((stage_cost(cards[a], blocks, side_a, sa, rows, d, True, geometry),
                          stage_cost(cards[b], blocks, side_b, sb, rows, d, False, geometry)))
        n = len(costs)
        total = pipeline_ms([x[0].ms for x in costs], [x[1].ms for x in costs], mode)
        if best is None or total / 1000.0 < best[2] - 1e-12:
            best = (t, n, total / 1000.0)
            if parts is not None:
                parts["s1_s"] = (total - costs[-1][1].ms) / 1000.0
    if best is None:
        raise PlanError(f"no chunk length <= {rows_max} rows for {tokens} tokens")
    return best


def card_from_rates(name: str, rates: Mapping, kinds: Mapping[int, str], room_mib: float, slots_mib: float,
                    idx_us_per_row: Mapping[int, float], attn_us_per_row: float, convert_ms_per_block: float = 0.0,
                    host_us_per_row: float = 0.98) -> CardRates:
    """A card's rates from a stage run's measurement (karte/pdv100/stage_run.py --rates: per T the blocks' compute ms, the peaks over the
    static, the H2D and the UVA gather): us a token of a kind at T = the median block of that kind (the lower one of two); T < 1000 is the
    first call's start-up, not a rate; the activation memory from the peaks at the shortest and the longest T >= 4096."""
    us: Dict[str, Dict[int, float]] = {}
    pk = []
    for T, r in rates["by_T"].items():
        T = int(T)
        if T < 1000:
            continue
        per: Dict[str, List[float]] = {}
        for blk, ms in r.get("block_ms", {}).items():
            per.setdefault(kinds[int(blk)], []).append(1000.0 * float(ms) / T)
        for k, v in per.items():
            us.setdefault(k, {})[T] = sorted(v)[(len(v) - 1) // 2]
        if T >= 4096:
            pk.append((T, (float(r["peak_gib"]) - float(rates["static_gib"])) * 1024.0))
    pk.sort()
    if len(pk) < 2:
        raise PlanError(f"{name}: the rates hold fewer than two peaks at T >= 4096 -- no activation memory")
    (t0, p0), (t1, p1) = pk[0], pk[-1]
    per_row = (p1 - p0) / (t1 - t0)
    if "h2d_gbs" not in rates or "kv_gather_gbs" not in rates:
        raise PlanError(f"{name}: the rates hold no H2D / gather measurement")
    return CardRates(name=name, h2d_gbs=float(rates["h2d_gbs"]), us_per_token=us, idx_us_per_row=dict(idx_us_per_row),
                     attn_us_per_row=float(attn_us_per_row), convert_ms_per_block=float(convert_ms_per_block),
                     kv_gather_gbs=float(rates["kv_gather_gbs"]), room_mib=float(room_mib), act_mib_per_row=per_row,
                     work_mib=p0 - per_row * t0, slots_mib=float(slots_mib), attn_in_blocks=True, host_us_per_row=float(host_us_per_row))


# ------------------------------------------------------------------------------------------------------------------------------------------
# hand-off (user F1)
# ------------------------------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class HandoffVerdict:
    to_d: bool
    p_rest_s: float
    d_rest_s: Optional[float]
    line: str


def rate_at(tab: Optional[Mapping[int, float]], depth: float) -> Optional[float]:
    """D's measured prefill rate (tok/s) at a depth: linear between measured depths, flat outside; None = never measured."""
    if not tab:
        return None
    pts = sorted((int(k), float(v)) for k, v in tab.items() if float(v) > 0)
    if not pts:
        return None
    if depth <= pts[0][0]:
        return pts[0][1]
    if depth >= pts[-1][0]:
        return pts[-1][1]
    i = bisect.bisect_right([p[0] for p in pts], depth)
    (x0, y0), (x1, y1) = pts[i - 1], pts[i]
    return y0 + (depth - x0) * (y1 - y0) / (x1 - x0)


def handoff_verdict(rest_tokens: int, depth: int, p_rest_s: float, drain_s: float, copy_in_s: float,
                    d_rate_by_depth: Optional[Mapping[int, float]]) -> HandoffVerdict:
    """F1 (21.12.): hand the job to D only when D's remaining
    time -- the wait until P's last stage reaches its chunk boundary (``drain_s``, option a), the copy of the states / rows into D's pools
    (``copy_in_s``), the rest at D's MEASURED rate (the rate's mean over the rest's depths) -- is shorter than P's remaining time. Without a
    measured D rate: no hand-off, named."""
    if rest_tokens <= 0:
        return HandoffVerdict(False, p_rest_s, 0.0, f"{HANDOFF_MARK} rest=0 verdict=finish_on_p why=nothing left")
    r0, r1 = rate_at(d_rate_by_depth, depth), rate_at(d_rate_by_depth, depth + rest_tokens)
    if r0 is None or r1 is None:
        return HandoffVerdict(False, p_rest_s, None, f"{HANDOFF_MARK} rest={rest_tokens} depth={depth} p_rest_s={p_rest_s:.2f} "
                                                     "verdict=finish_on_p why=no measured D rate (user F1: only by measurement)")
    # the rest's time on D: the integral of 1/rate over the rest, by the trapezoid of 1/rate (the rate falls with the depth)
    d_rest = drain_s + copy_in_s + rest_tokens * 0.5 * (1.0 / r0 + 1.0 / r1)
    to_d = d_rest < p_rest_s
    line = (f"{HANDOFF_MARK} rest={rest_tokens} depth={depth} p_rest_s={p_rest_s:.2f} d_rest_s={d_rest:.2f} (drain {drain_s:.2f} + copy "
            f"{copy_in_s:.2f} + rest at {r0:.0f}..{r1:.0f} tok/s) verdict={'hand_to_d' if to_d else 'finish_on_p'} why=user F1")
    return HandoffVerdict(to_d, p_rest_s, d_rest, line)
