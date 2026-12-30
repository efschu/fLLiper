# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-QSA-UNION-READ): a decode round's rows attend over the union of the cells eight neighbouring ones picked (jit_kernel/qsa_union, after Basalt v0.10.0 and NInfer), where the boot
found that faster than reading every row's cells for that row alone (verify_direct's split-KV kernel).

A session's eight rows pick almost the same 2 051 cells (24.12.2026, the server's counters: 425 groups of four a call, 405 a row), and in a recorded round they lie one behind the other (the layout
kernel, graph_metadata: MODE 1, ``extend_len`` rows a request), so a tile of eight rows is one session. With one session the way through the union has little to save; with eight it reads an eighth.

THE BOOT JUDGES IT, a row count at a time, in the plain forward that runs before a round is recorded: once the kernel is held against an FP64 form of the same attention, on cells the server's own writer
packed, over a context longer and one shorter than the list, with rows that attend to nothing, and out of a recording; then both ways are timed ON THE CARD (formhp_card_timer), the cells cold -- every
launch reads others, as in operation, where a round's experts lie between two calls --, at some numbers of parts, in the layout this server's rounds have, and beside it (for the log) with three or
four sessions in every eight rows. A failure of any kind keeps today's kernel, with an ERROR line.

EVERY ROW COUNT TAKES IT once it passed, one session's eight rows, too, where it costs 2 us a layer (24.6 -> 26.6, card probe): today's kernel rounds the keys to BF16 before it
multiplies. With vectors of the size the Qwen's own norm weights give, an output vector is then off by 0.29 % (this kernel: 0.17 %, the output's own rounding), and by up to 3.5 % where a score is as large
as those weights allow.
``FLLIPER_QSA_VERIFY_UNION``: 1 (default) = as said | auto = a row count takes the way that was faster in the layout it has | 0 = today's kernel."""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

from flliper.jit_kernel import qsa_union as K

logger = logging.getLogger(__name__)

TAG = "FORMHP-QSA-UNION-READ"
ENV = "FLLIPER_QSA_VERIFY_UNION"
#: rows x parts of the scratch at most, whatever the row count and the card: what the plan books (verify_direct.partial_scratch_bytes; 15 MiB with 24 heads) and what is allocated once
MOST_SLABS = 640
#: the contract: an output may be off by two units in the last bf16 place of what it adds up (prompt_rows.TOL)
TOL = 2.0 ** -6
FREE_MIB = 1104
#: groups of four a session's rows pick together, of one row's 512 (the server's counters, 24.12.2026)
SHARED = 1.05
#: rows of a session where sessions mix: three or four of them in every eight rows
MIXED = 3
#: sets of cells the timing goes round in: 64 sessions' unions, 150 MB, more than the card's cache holds
SETS = 64
CELLS_PER_GROUP = 4


class Found(NamedTuple):
    rows: int
    per_session: int
    parts: int                            # the best number of parts
    today_us: Optional[float]
    union_us: Optional[float]
    mixed: Tuple[Optional[float], Optional[float]]          # (today, the union) with three or four sessions in every eight rows

    @property
    def takes(self) -> bool:
        return self.union_us is not None and (self.today_us is None or self.union_us < self.today_us)


class UnionState:
    ok: Optional[bool] = None             # None = not looked at
    why: str = ""
    found: Dict[Tuple[int, int], Found] = {}
    launches: int = 0
    unraced: set = set()


def reset_for_tests() -> None:
    UnionState.ok, UnionState.why, UnionState.found, UnionState.launches, UnionState.unraced = None, "", {}, 0, set()


def way() -> str:
    try:
        from flliper.srt.environ import envs

        v = str(envs.FLLIPER_QSA_VERIFY_UNION.get())
    except Exception:  # noqa: BLE001 -- a bare unit context
        v = os.environ.get(ENV, "1")
    v = v.strip().lower()
    return "0" if v in ("0", "off", "false", "no") else "1" if v in ("1", "on", "true", "yes") else "auto"


def most_slabs() -> int:
    """Rows x parts the scratch must hold: 0 with the switch off."""
    return 0 if way() == "0" else MOST_SLABS


def parts_of(rows: int, kv_heads: int, sms: int, picks: int) -> List[int]:
    """Numbers of parts worth timing, most first: a block an SM at the most, and fewer (fewer partial results to write and to merge), none a table of a block could be too small for. [] = the scratch
    holds too few parts for this many rows."""
    top = max(1, min(int(sms) // max(1, int(kv_heads) * K.tiles_of(rows)), MOST_SLABS // max(1, int(rows)), K.MOST_PARTS))
    return sorted({x for x in (top, top * 5 // 6, top * 2 // 3, top // 2, top // 3) if x >= K.least_parts(picks)}, reverse=True)[:4]


def _capturing(q: torch.Tensor) -> bool:
    return q.is_cuda and torch.cuda.is_current_stream_capturing()


def _on_card(q: torch.Tensor) -> bool:
    return q.is_cuda


def _flat(t: torch.Tensor, kinds: Sequence[torch.dtype], align: int) -> bool:
    return t.dtype in kinds and t.is_contiguous() and t.data_ptr() % align == 0


def _fits(q, k_pool, v_pool, s8, req_to_token, req_rows, positions, lens, geo, page_table, page_shift) -> Optional[str]:
    """What the launcher would raise about, before it does."""
    ints = (torch.int32, torch.int64)
    if page_table is not None and (1 << int(page_shift)) != CELLS_PER_GROUP:
        return f"pages of {1 << int(page_shift)} cells"
    if not (_flat(q, (torch.bfloat16,), 16) and _flat(k_pool, (torch.uint8,), 16) and _flat(v_pool, (torch.uint8,), 16) and _flat(positions, (torch.int32,), 4) and _flat(lens, ints, 4)
            and _flat(req_rows, ints, 4) and _flat(req_to_token, (torch.int32,), 4) and req_to_token.dim() == 2 and (page_table is None or _flat(page_table, (torch.int32,), 4))):
        return "a tensor of another dtype or layout"
    if int(s8) != int(geo.row_bytes):
        return f"cells {s8} bytes apart"
    return K.unfit(q.device, int(q.shape[1]), int(geo.kv_heads), int(q.shape[2]), int(geo.row_bytes), int(positions.shape[1]))


def read(q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor, s8: int, req_to_token: torch.Tensor, req_rows: torch.Tensor, positions: torch.Tensor, lens: torch.Tensor, scale: float, geo,
         page_table: Optional[torch.Tensor], page_shift: int, per_session: int) -> Optional[torch.Tensor]:
    """The call's output [rows, heads, dim], or None: today's kernel takes it. ``per_session``: rows of one session behind each other in this round (0 = not known: timed as if every eight rows were
    three or four sessions', the unfavourable case). Never raises."""
    st, w = UnionState, way()
    n = int(q.shape[0])
    if w == "0" or st.ok is False or n == 0 or not _on_card(q):
        return None
    try:
        key = (n, int(per_session) or MIXED)
        if key not in st.found:
            if _capturing(q):
                if key not in st.unraced:
                    st.unraced.add(key)
                    logger.error("%s %d rows are recorded without having been timed before -> today's kernel in this recording", TAG, n)
                return None
            why = _fits(q, k_pool, v_pool, s8, req_to_token, req_rows, positions, lens, geo, page_table, page_shift)
            if why is not None:
                st.ok, st.why = False, why
                logger.warning("%s OFF: %s -> today's kernel", TAG, why)
                return None
            decide(key, q, k_pool, v_pool, req_to_token, req_rows, positions, lens, scale, geo, page_table, page_shift)
            if st.ok is not True or key not in st.found:
                return None
        f = st.found[key]
        if not (f.takes or w == "1") or n * f.parts > MOST_SLABS:                                 # (the scratch the plan has booked, forced or not)
            return None
        why = _fits(q, k_pool, v_pool, s8, req_to_token, req_rows, positions, lens, geo, page_table, page_shift)
        if why is not None:
            raise ValueError(why)
        out = _launch(q, k_pool, v_pool, geo, positions, lens, req_rows, req_to_token, scale, f.parts, page_table)
    except Exception as exc:  # noqa: BLE001 -- the launcher looks at its operands before it launches: raised = nothing ran
        st.ok, st.why = False, f"{type(exc).__name__}: {exc}"
        logger.error("%s raised (%s) -> today's kernel from here on", TAG, st.why)
        return None
    st.launches += 1
    return out


def _launch(q, k_pool, v_pool, geo, positions, lens, req_rows, req_to_token, scale, parts, page_table):
    from flliper.srt.layers.attention.qsa import oob_door, verify_direct as vd

    n, heads, hd = q.shape
    room = vd._scratch(q.device, max(int(n) * int(parts), vd.scratch_slabs(int(geo.kv_heads), int(positions.shape[1]), q.device)), int(heads), int(hd))
    return K.attend(q, k_pool, v_pool, int(geo.row_bytes), int(geo.kv_heads), positions, lens, req_rows, req_to_token, scale, int(parts), page_table=page_table, door=oob_door.counter(q.device), room=room)


# ------------------------------------------------------------------------------------------------------------------------------------------- the boot's decision
class Round(NamedTuple):
    """The inputs of a round that never was: ``sets`` of sessions, each with cells of its own."""
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    r2t: torch.Tensor                     # [sets x sessions, context]
    req: List[torch.Tensor]               # a set's lines of r2t
    pos: torch.Tensor
    lens: torch.Tensor
    table: torch.Tensor                   # group of the pool -> page of k / v
    rows: List[torch.Tensor]              # a set's picks as rows of k / v, -1: none (for the FP64 form)


def make_round(device, n: int, per_session: int, heads: int, k: int, geo, sets: int = 1, sessions: int = 0, context: int = 14080, short: bool = False, idle: int = 0, writer: bool = False,
               seed: int = 1224) -> Round:
    """``n`` rows, ``per_session`` of a session behind each other (``sessions`` in turn, 0 = as many as it takes); every session its own context, whole pages of 64 positions anywhere in the pool, whose
    groups lie anywhere on the card. A session's rows pick SHARED times one row's groups together. ``short``: a context the list is longer than. ``idle``: so many rows at the end as the padding of a
    recorded round (line 0, length 1, nothing picked). ``writer``: K and V packed by the server's writer out of random vectors, some of them zero; else random codes and scales, for the clock."""
    g = torch.Generator(device=device).manual_seed(seed)
    rnd = lambda *s: torch.rand(s, generator=g, device=device)  # noqa: E731
    length = k * 3 // 4 if short else context // 64 * 64
    context = -(-length // 64) * 64
    per_session, sessions = max(1, per_session), sessions or -(-n // max(1, per_session))
    groups, whole = k // CELLS_PER_GROUP, length // CELLS_PER_GROUP - 4                          # (the last four groups are the open positions': a list names a cell once)
    line = torch.arange(n, device=device) // per_session % sessions
    lens = torch.tensor([length - (per_session - 1 - i % per_session) for i in range(n)], device=device)
    # a session's groups: most in all of its rows, a row's own beside them; then the open positions at the end
    take = min(groups, whole)
    common = max(0, min(take, round(take * (per_session - SHARED) / max(1, per_session - 1)))) if per_session > 1 else 0
    order = rnd(sessions, whole).argsort(-1)
    own = torch.stack([order[int(line[i]), common:][torch.randperm(whole - common, generator=g, device=device)][: take - common] for i in range(n)])
    picked = torch.cat((order[line, :common], own), 1)                                          # [n, take]
    pos = torch.full((n, k), -1, dtype=torch.int32, device=device)
    pos[:, : take * 4] = (picked[:, :, None] * 4 + torch.arange(4, device=device)).reshape(n, -1).int()
    if k > take * 4:
        tail = min(k - take * 4, 3)
        pos[:, take * 4: take * 4 + tail] = (lens[:, None] - 1 - torch.arange(tail, device=device)).int()
    if idle:
        pos[n - idle:], lens[n - idle:] = -1, 1
    pages = sets * sessions * (context // 64)
    r2t = (torch.randperm(pages, generator=g, device=device)[:, None] * 64 + torch.arange(64, device=device)).reshape(sets * sessions, context).int()
    req = [(line + s * sessions).contiguous() for s in range(sets)]
    if idle:
        for r in req:
            r[n - idle:] = 0
    # only what some row picks gets a page of the card
    used = torch.zeros(pages * 16, dtype=torch.bool, device=device)
    slots = []
    for r in req:
        slot = torch.where(pos >= 0, torch.gather(r2t[r], 1, pos.long().clamp_min(0)), torch.full_like(pos, -1))
        used[(slot[slot >= 0] >> 2).long()] = True
        slots.append(slot)
    there = used.nonzero()[:, 0]
    table = torch.full((pages * 16,), -1, dtype=torch.int32, device=device)
    table[there] = torch.randperm(there.numel(), generator=g, device=device).int()
    cells = int(there.numel()) * 4
    if writer:
        from flliper.srt import formhp_kvint8 as ki

        def vectors():
            x = torch.randn((cells, int(geo.kv_heads), int(geo.head_dim)), generator=g, device=device) * torch.exp(torch.randn((cells, int(geo.kv_heads), 1), generator=g, device=device))
            x[rnd(cells) < 0.01] = 0.0
            return ki.quantize_rows(x, ki.align_of(geo))
        kp, vp = vectors(), vectors()
    else:
        from flliper.srt.layers.attention.qsa import prompt_rows

        kp, vp = prompt_rows._pool(cells, geo, device, g), prompt_rows._pool(cells, geo, device, g)
    q = (torch.randn((n, heads, int(geo.head_dim)), generator=g, device=device) * torch.exp(torch.randn((n, heads, 1), generator=g, device=device) * 0.5)).to(torch.bfloat16)
    rows = [torch.where(s >= 0, table[(s >> 2).long().clamp_min(0)] * 4 + (s & 3), s).int() for s in slots]
    return Round(q, kp, vp, r2t.contiguous(), req, pos.contiguous(), lens, table, rows)


def _today(r: Round, s: int, scale: float, geo) -> torch.Tensor:
    from flliper.srt.layers.attention.qsa import verify_direct as vd

    return vd.rows_direct(r.q, r.k[:, None], r.v[:, None], r.r2t, r.req[s], r.pos, r.lens, scale, geo, page_table=r.table, page_shift=2)


def _union(r: Round, s: int, scale: float, geo, parts: int) -> torch.Tensor:
    return _launch(r.q, r.k, r.v, geo, r.pos, r.lens, r.req[s], r.r2t, scale, parts, r.table)


def off(got: torch.Tensor, want: torch.Tensor, want_lse: torch.Tensor, terms: torch.Tensor) -> float:
    """The largest deviation, of what an output adds up; infinite where something is not finite, or stands where nothing is attended."""
    if not bool(torch.isfinite(got.float()).all()) or bool(got[torch.isinf(want_lse)].any()):
        return float("inf")
    return float(((got.double() - want.double()).abs() / terms.double().clamp_min(1e-30)).max())


def _record(fn, device):
    """(what ``fn`` returned inside a recording, the recording's replay, waited for)."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        held = fn()

    def replay() -> None:
        graph.replay()
        torch.cuda.synchronize(device)
    return held, replay


def selftest(device, heads: int, k: int, scale: float, geo, parts: Sequence[int], recorded: bool = True) -> Tuple[bool, str]:
    from flliper.jit_kernel.qsa_prompt_rows import reference

    said = []
    for what, n, per, kw in (("eight rows a session", 16, 8, {}), ("sessions across the tiles", 16, 3, {}), ("a context shorter than the list", 16, 8, {"short": True}),
                             ("padding rows", 16, 8, {"idle": 9})):
        r = make_round(device, n, per, heads, k, geo, writer=True, seed=len(what), **kw)
        want, lse, terms = reference(r.q, r.k, r.v, int(geo.row_bytes), int(geo.kv_heads), r.rows[0], scale)
        errs = [off(_union(r, 0, scale, geo, p), want, lse, terms) for p in parts]
        old = off(_today(r, 0, scale, geo), want, lse, terms)
        if recorded and _on_card(r.q):
            held, replay = _record(lambda: _union(r, 0, scale, geo, parts[0]), device)
            for _ in range(2):
                held.fill_(float("nan"))
                replay()
                errs.append(off(held, want, lse, terms))
            del held, replay
        if not max(errs) <= TOL:
            return False, f"{what}: off by {max(errs):.1e} of the terms (allowed {TOL:.1e}, today's kernel {old:.1e})"
        said.append(f"{what} {max(errs):.1e} (today {old:.1e})")
    return True, "off by at most, of the terms: " + ", ".join(said)


def _own_call(q, k_pool, v_pool, req_to_token, req_rows, positions, lens, scale, geo, page_table, page_shift, parts) -> Optional[str]:
    """Both ways on the arguments of the server's own call, whatever they are (before a recording mostly nothing to attend to): finite, and nothing where today's kernel finds nothing."""
    from flliper.srt.layers.attention.qsa import verify_direct as vd

    old = vd.rows_direct(q, k_pool, v_pool, req_to_token, req_rows, positions, lens, scale, geo, page_table=page_table, page_shift=page_shift)
    new = _launch(q, k_pool, v_pool, geo, positions, lens, req_rows, req_to_token, scale, parts, page_table)
    if new.shape != old.shape or new.dtype != old.dtype:
        return f"the call's own arguments: {tuple(new.shape)} {new.dtype} instead of {tuple(old.shape)} {old.dtype}"
    fine = torch.isfinite(old.float()).all(-1)
    if not bool(torch.isfinite(new.float()).all(-1)[fine].all()) or bool(new[(old == 0).all(-1)].any()):
        return "the call's own arguments: not finite, or something where nothing is attended"
    return None


def race(device, n: int, per_session: int, heads: int, k: int, scale: float, geo, sms: int, card: Any = None, room: Optional[int] = None, sets: int = SETS) -> Optional[Found]:
    """Both ways on the card's clock, in the round's own layout and with sessions mixed; None: no room for it."""
    from flliper.srt.layers.formhp_card_timer import TorchCard, launch_us

    if room is None:
        from flliper.srt.formhp_card_room import available_bytes

        room = int(available_bytes(device) or 0)
    sessions = -(-n // per_session)
    turns = max(1, sets // sessions)
    if turns * sessions * int(k * SHARED * 1.1) * 2 * int(geo.row_bytes) + (FREE_MIB << 20) > room:
        return None
    card = TorchCard(device) if card is None else card

    def timed(r: Round, fn) -> Optional[float]:
        turn = [0]

        def one() -> None:
            fn(turn[0] % len(r.req))
            turn[0] += 1
        return launch_us(one, card, reps=12, warmup=2)

    r = make_round(device, n, per_session, heads, k, geo, sets=turns)
    today = timed(r, lambda s: _today(r, s, scale, geo))
    us = {p: timed(r, lambda s, p=p: _union(r, s, scale, geo, p)) for p in parts_of(n, int(geo.kv_heads), sms, k)}
    there = {p: v for p, v in us.items() if v is not None}
    best = min(there, key=there.get) if there else max(us)
    mixed: Tuple[Optional[float], Optional[float]] = (None, None)
    if n > K.TILE:
        m = make_round(device, n, MIXED, heads, k, geo, sets=turns, sessions=min(8, -(-n // MIXED)))
        mixed = (timed(m, lambda s: _today(m, s, scale, geo)), timed(m, lambda s: _union(m, s, scale, geo, best)))
    f = lambda v: "?" if v is None else f"{v:.1f}"  # noqa: E731
    found = Found(n, per_session, best, today, there.get(best), mixed)
    logger.info("%s rows=%d, %d a session, us a layer, cells cold: today %s, over the union %s -> %s%s", TAG, n, per_session, f(today), ", ".join(f"{f(v)} in {p} parts" for p, v in us.items()),
                f"THE UNION in {best}" + ("" if found.takes else " all the same: it is exact") if found.takes or way() == "1" else "today's kernel",
                f"; with three or four sessions in every eight rows {f(mixed[0])} / {f(mixed[1])} (does not occur in this layout)" if n > K.TILE and per_session % K.TILE == 0 else
                f"; with three or four sessions in every eight rows {f(mixed[0])} / {f(mixed[1])}" if n > K.TILE else "")
    return found


def decide(key: Tuple[int, int], q, k_pool, v_pool, req_to_token, req_rows, positions, lens, scale: float, geo, page_table, page_shift) -> None:
    """A row count's verdict, outside a capture; before the first one the kernel itself is judged. Never raises."""
    from flliper.srt.layers.attention.qsa import verify_direct as vd

    st, device = UnionState, q.device
    n, per_session = key
    heads, k, sms = int(q.shape[1]), int(positions.shape[1]), vd.sm_count(device)
    try:
        with torch.no_grad():
            if st.ok is None:
                ok, why = selftest(device, heads, k, scale, geo, parts_of(16, int(geo.kv_heads), sms, k)[:2] or [K.least_parts(k)])
                st.ok, st.why = ok, why
                (logger.info if ok else logger.error)("%s self-test %s (%s)", TAG, "PASSED" if ok else "FAILED -> today's kernel", why)
                if not ok:
                    return
            some = parts_of(n, int(geo.kv_heads), sms, k)
            if not some:                                                                          # (more than 100 rows at 2051 picks: no round of eight sessions has them)
                logger.info("%s rows=%d: the scratch holds fewer than the %d parts this many picks need -> today's kernel", TAG, n, K.least_parts(k))
                st.found[key] = Found(n, per_session, K.least_parts(k), None, None, (None, None))
                return
            why = _own_call(q, k_pool, v_pool, req_to_token, req_rows, positions, lens, scale, geo, page_table, page_shift, some[0])
            if why is not None:
                st.ok, st.why = False, why
                logger.error("%s self-test FAILED -> today's kernel (%s)", TAG, why)
                return
            f = race(device, n, per_session, heads, k, scale, geo, sms)
            if f is None:
                logger.warning("%s rows=%d not timed: no room beside the plan -> %s", TAG, n, f"the union in {some[0]} parts" if way() == "1" else "today's kernel")
                f = Found(n, per_session, some[0], None, None, (None, None))
            st.found[key] = f
    except Exception as exc:  # noqa: BLE001 -- today's kernel is always there
        st.ok, st.why = False, f"{type(exc).__name__}: {exc}"
        logger.error("%s could not be judged (%s) -> today's kernel", TAG, st.why)
    finally:
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()                                                              # the test's pools go back before the round is recorded


def summary() -> str:
    """For verify_direct.captured_summary: which row counts read over the union."""
    st = UnionState
    if st.ok is not True or not st.found:
        return "union=-" if st.ok is None else f"union=0({st.why[:60]})"
    return "union=" + (",".join(f"r{n}/p{f.parts}" for (n, _s), f in sorted(st.found.items()) if f.takes or way() == "1") or "none_faster")
