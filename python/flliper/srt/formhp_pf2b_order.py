"""formhp-pf2b-runner-1108 REAL_RUNNER: the STAGE ORDER of a PF2b episode as records of the existing control channel (formhp_control KIND_STAGE).

Why the control channel: HostControl.send -> every peer's ``_apply_one`` at its round boundary,
acked with the (unchanged) map fingerprint, refused with NACK_FP -- ordered with ROWS / LAND / PREPARE, one mechanism for the 3080 (PeerControl)
and the V100 (formhp_v100_peer). No second steering area, no poll: a peer reads the record at the round start it reads anyway.

RECORD (header word 3 = ``job_word(op, episode)`` = op | (episode & 0x3fffffff) << 2; cells int32 [n, 5]):
  ARM   (-1, W, handoff_depth, max_reqs, n_seg), (-2, kv_depth, state_slot_base, prefix0_lo, prefix0_hi),
        then per segment (seg | card_rank << 16, l0, l1, src_rank, dst_rank)  -- src / dst = the neighbour stage's rank, the HOST for the
        input of the first / the output of the last segment; OPTIONALLY last (-5, aux_on, 0, 0, 0): the DFLASH aux capture is on -- a stage
        whose segment holds a DFLASH capture layer sends that layer's completed rows to the 5090's aux ring (formhp_pf2b_regions "aux",
        key ("aux", card, 0, segment)); absent = off. The peer builds its stage and acks only once it stands; else NACK.
  ARM tail cells (any order, after the segments): (-9, rest_tokens_lo, rest_tokens_hi,
        max_ctx, 0) = the episode's length (the stage pool's size); per route with V100 involvement two cells (-7, kind_code, src | dst << 16,
        segment or -1, offset) + (-8, nbytes, framed, region_code, 0) -- kind_code = index in KIND_CODES (req 0, part 1, hand 2, kv 3,
        state 4, aux 5), region_code = the same index (S5a: a V100's windows are parts of its own region -- the code -1 of the old
        external window is gone); offsets window-relative. The V100 computes no address itself.
        (-11, flags, stage1_lo, stage1_hi, 0) = the QSA cell (formhp-pf2b-qsarunner-1109, only when a V100 holds a QSA layer): flags bit 0 =
        the episode is TEXT_ONLY (1D positions), stage1 = the staged-YaRN stage-1 limit in tokens (0 = none); the V100 refuses its QSA layers BY
        NAME beyond it (the host then runs the episode without them).
  GO    (-3, pass_no, n_blocks, last, n_logit), then per block 22 cells = ArgBlock.pack() (ARG_BYTES 432 = 108 u32 words LE, padded with 0
        to 110), blocks in seq order, then n_logit cells (-6, seq, ordinal, row, 0) = PassBlocks.logit_rows (F1: GO carries the pass's
        manifest; a pass whose GO does not fit the channel's max_cells -- ``go_fits`` -- is no stage pass). It announces ONE stage pass: the
        round before which a peer applies it IS that pass (KIND_STAGE holds rounds). Sent at the start of the host's forward.
  END   (-4, reason_code, 0, 0, 0) -- tear down (pools, shells); acked when nothing runs any more. Also frees the episode's REGION
        (formhp_pf2b_epreg) of a rank that only got the LEND.
  LEND  (op 0, PF2b regions per episode, formhp_pf2b_epreg; before ARM): (-10, n_grants, lease_offset, lease_slot, 0), per TP rank
        (-14, rank, bytes_lo, bytes_hi, 0) = the bytes the host LENT that rank (the central decision: a peer allocates exactly this), per card
        of the episode (-15, rank, pci_domain, bus << 8 | dev << 3 | fn, 0), per writer of the HOST's region (-12, owner | writer << 8,
        bar1_lo, bar1_hi, size) -- a TP peer opens its region, holds it AS every card, maps the host's region and writes its reply into
        slot ``rank`` of the host's lease part (byte ``lease_offset + rank x lease_slot`` of the host region), then acks. S5a: a V100 granted a rank
        does exactly the same (handshake ``pf2b_lease_ver`` >= 2); a V100 without a grant acks at once.
  ARM tail cells of the episode's regions (formhp_pf2b_epreg, after the LEND): (-12, owner | writer << 8, bar1_lo, bar1_hi, size) per owner TP
        rank x writer = the owner's region in ITS BAR1 as held for that writer; (-13, code | owner << 8, offset, size, 0) per part (code =
        KIND_CODES index, 6 = credit, 7 = lease, 8 = bulk (a V100 owner's weight lanes)); (-15, ...) per card as in LEND. Every owner (a V100 too)
        maps the other owners' regions from these cells (formhp_pf2b_epreg.peer_windows); there is no separate V100 offer any more.

Host flow (formhp_pf2b_exec): ARM -> ``host_state`` at pass boundaries ("pending": today's path) -> per stage pass GO -> after the pass with
F_LAST_OF_EPISODE, or before any forward that is no stage pass, END. Only the host decides whether a pass is a stage pass.

PEER: the stage service of the process registers ONE handler (``register_peer_handler``); ``peer_apply`` decodes and calls it. No handler:
ARM is refused ("no stage service"), GO / END of an episode nobody armed ack unchanged. DEFERRED ACK: a handler may return a
``StageBuild`` handle instead of None / a reason (the ARM builds on its own thread beside the rounds); PeerControl keeps it in flight like an
asynchronous LAND and acks -- or NACKs with ``build.nack_reason`` -- at the first round boundary after ``build.finish()``.

One tree (einecode S2): the V100 peer imports this module like every other (v100_rank.py); the protocol numbers it shares with formhp_control /
formhp_pf2b_program are imported from there, not written again.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from flliper.srt.formhp_pf2b_program import RANKS, WORLD  # noqa: E402,F401 -- the board ranks and the world they are derived from: one definition (einecode S2; formhp-pf2b-world-1121)
from flliper.srt.layers.moe.formhp_control import CELL_WORDS, DEFAULT_MAX_CELLS, KIND_STAGE  # noqa: E402,F401 -- the control channel's numbers: one definition (einecode S2)

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-ORDER"
OP_LEND = 0
OP_ARM = 1
OP_GO = 2
OP_END = 3
OP_NAME = {OP_LEND: "LEND", OP_ARM: "ARM", OP_GO: "GO", OP_END: "END"}
EPISODE_MASK = 0x3FFFFFFF
# RANKS = formhp_pf2b_program.RANKS (imported above); the V100 ranks are external (no TP rank)
STATE_SLOT_BASE = 64
#: END reason codes (cell word 1)
END_DONE = 0          # the pass with F_LAST_OF_EPISODE ran
END_BREAK = 1         # a forward that is no stage pass (decode, EpisodeFull, a refusal before the first block)
END_CANCEL = 2        # ARM refused / not acked: the episode never ran
END_ABORT = 3         # a named error during a stage pass
END_REASON = {END_DONE: "done", END_BREAK: "break", END_CANCEL: "cancel", END_ABORT: "abort"}

_H_ARM, _H_MISC, _H_GO, _H_END, _H_AUX, _H_LOGIT, _H_ROUTE, _H_ROUTE2, _H_LEN = -1, -2, -3, -4, -5, -6, -7, -8, -9
_H_LEND, _H_REGION, _H_PART, _H_GRANT, _H_CARD = -10, -12, -13, -14, -15
#: formhp-pf2b-qsarunner-1109 (R-D, design v100-attention-pf2b-design-1109 section 6): the ARM tail cell that tells a V100 what it cannot know itself --
#: (-11, flags, stage1_lo, stage1_hi, 0). flags bit 0 = TEXT_ONLY (every request of the episode has 1D text positions; an absent bit = image / mRoPE
#: positions), stage1 = the staged-YaRN stage-1 limit in tokens ((hi << 31) | lo; 0 = no staged YaRN). Sent only when the plan puts a QSA layer on a
#: V100; an ARM without it keeps today's meaning. The same constant as ``formhp_pf2b_compute_1cat.H_QSA`` (the test compares).
_H_QSA = -11
#: formhp-pf2bswmm-1110: the episode's OWNER SET (-16, rank bit mask, 0, 0, 0): the ranks that own experts and send MoE windows this episode (the seats whose handshake
#: carries ``pf2b_owner`` = 1, plus every TP rank). Absent = every seat of the exchange geometry (the meaning before). Every rank restricts its geometry to it
#: before it builds the episode's windows -- no rank decides alone (the host alone reads the V100 handshakes).
_H_OWN = -16
#: (406) formhp-pf2b-yarnstage-1130 step 4: the ANGLES of the episode's staged-YaRN stage for a card without the staged cache (a V100: its QSA
#: layers compute RoPE from an inverse-frequency vector). Sent only for a stage > 1 and only when the caller gives them: one head cell
#: (-17, n, mscale bits, stage, 0) and ceil(n / 4) value cells (-18, four fp32 bit patterns) -- the host's own numbers
#: (``StagedYaRNMRotaryEmbedding._stage_inv_freq(f)`` / ``_stage_mscale(f)``), bit for bit, so no card recomputes the YaRN formula. An ARM
#: without them keeps the meaning before: a V100 refuses its QSA layers for a stage > 1 by name.
_H_YARN, _H_YARNV = -17, -18
QSA_FLAG_TEXT_ONLY = 1
#: part codes beyond KIND_CODES (formhp_pf2b_epreg.CREDIT_CODE / LEASE_CODE / BULK_CODE)
CREDIT_CODE = 6
LEASE_CODE = 7
BULK_CODE = 8
#: route kind codes = formhp_pf2b_regions.KINDS order (re-stated: path-loadable; the test compares)
KIND_CODES = ("req", "part", "hand", "kv", "state", "aux")
#: one argument block in GO: ARG_BYTES (432) / 4 = 108 words, padded to 22 cells x 5
BLOCK_CELLS = 22


def _program():
    """formhp_pf2b_program (stdlib only). As a member of the flliper package (the host: ``__name__`` starts with ``flliper.``) the PACKAGE module,
    exactly what the old absolute import yielded -- ONE module object, also when nothing imported it yet. Loaded by path (the V100 peer under
    ``python -I``, where ``__package__`` can be '' or a private module name) the relative import is never tried: the sibling file by path. NEVER an
    import of the flliper package from the peer's copy, not even a lazy one or one in a ``try`` (v100rest-1109)."""
    import importlib.util
    import os
    import sys

    if __name__.startswith("flliper."):
        from . import formhp_pf2b_program as P   # package-relative: the host's module object

        return P
    name = "formhp_pf2b_program_bypath"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), "formhp_pf2b_program.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@dataclasses.dataclass(frozen=True)
class OrderRoute:
    kind: str
    src: int
    dst: int
    segment: int
    offset: int
    nbytes: int
    framed: bool
    region_code: int        # index in KIND_CODES of the region the route lands in (S5a: always the kind's own region; -1 = the old external window, gone)


def routes_for_v100(region_plan: Any, tp_world: int) -> Tuple[OrderRoute, ...]:
    """The routes of an episode's region plan with a V100 (rank >= tp_world) at either end -- what ARM tells the V100s (S5a: every route is a REGION
    route and carries its kind code; the code -1 of the old external V100 window is gone)."""
    out = []
    for key, rt in sorted(region_plan.routes.items(), key=lambda kv: (KIND_CODES.index(kv[0][0]), kv[0][1:])):
        if int(rt.src) < int(tp_world) and int(rt.dst) < int(tp_world):
            continue
        out.append(OrderRoute(rt.kind, int(rt.src), int(rt.dst), int(key[3]), int(rt.offset), int(rt.nbytes), bool(rt.framed),
                              KIND_CODES.index(rt.kind)))
    return tuple(out)


class OrderError(ValueError):
    """A malformed stage record (torn, unknown op, bad segment chain)."""


@dataclasses.dataclass(frozen=True)
class RegionCell:
    """``owner``'s episode region in the owner's BAR1 as held for ``writer``: offset + size (formhp_pf2b_epreg)."""
    owner: int
    writer: int
    bar1_offset: int
    size: int


@dataclasses.dataclass(frozen=True)
class PartCell:
    code: int               # KIND_CODES index, CREDIT_CODE, LEASE_CODE
    owner: int
    offset: int
    size: int


@dataclasses.dataclass(frozen=True)
class CardCell:
    rank: int
    domain: int
    word: int               # bus << 8 | dev << 3 | fn

    @property
    def bdf(self) -> str:
        w = int(self.word)
        return f"{int(self.domain):04x}:{(w >> 8) & 0xFF:02x}:{(w >> 3) & 0x1F:02x}.{w & 0x7}"


@dataclasses.dataclass(frozen=True)
class LendOrder:
    """The LEND record: what each TP rank may allocate (bytes), the episode's cards, the host region's specs, where the replies go."""
    episode: int
    grants: Tuple[Tuple[int, int], ...]          # (rank, bytes)
    cards: Tuple[CardCell, ...]
    regions: Tuple[RegionCell, ...]              # the host's region as held for each writer
    lease_offset: int
    lease_slot: int

    def grant(self, rank: int) -> int:
        return int(dict(self.grants).get(int(rank), 0))

    def bdf(self, rank: int) -> Optional[str]:
        for c in self.cards:
            if c.rank == int(rank):
                return c.bdf
        return None

    def region(self, owner: int, writer: int) -> Optional[RegionCell]:
        for r in self.regions:
            if r.owner == int(owner) and r.writer == int(writer):
                return r
        return None


@dataclasses.dataclass(frozen=True)
class Seg:
    idx: int
    card_rank: int
    l0: int
    l1: int
    src_rank: int
    dst_rank: int


@dataclasses.dataclass(frozen=True)
class StageOrder:
    episode: int
    width: int
    depth: int
    max_reqs: int
    kv_depth: int
    state_slot_base: int
    prefix0: int
    segments: Tuple[Seg, ...]
    aux: bool = False          # DFLASH aux capture on (the optional (-5, ...) cell)
    routes: Tuple[OrderRoute, ...] = ()    # routes with V100 involvement (-7 / -8 cells)
    rest_tokens: int = 0       # the episode's length (-9 cell; 0 = not given)
    max_ctx: int = 0
    regions: Tuple[RegionCell, ...] = ()   # PF2b regions per episode: every owner x writer (-12 cells)
    parts: Tuple[PartCell, ...] = ()       # every owner's parts (-13 cells)
    cards: Tuple[CardCell, ...] = ()       # the episode's cards (-15 cells)
    #: the QSA cell (-11): None = the ARM carries none (nothing stated); True / False = TEXT_ONLY flag; ``rope_stage1_max`` = the staged-YaRN stage-1 limit (0 = none)
    qsa_text_only: Optional[bool] = None
    rope_stage1_max: int = 0
    #: the episode's owner ranks (-16 cell); () = not stated: every seat of the geometry
    owners: Tuple[int, ...] = ()
    #: formhp-pf2b-bulkkeep-1125 (224): the V100 stage ranks whose dense weights STAND on the card from an earlier episode of this boot -- the host sends
    #: them no bulk payload (third word of the -16 cell, a rank mask); () = every V100 stage gets its weights sent, as before
    bulk_kept: Tuple[int, ...] = ()
    #: (380) formhp-pf2b-yarnstage-1129: the staged-YaRN stage of the episode's request(s) (fifth word of the -9 cell; 0 on the wire = 1 = the
    #: original context, what every ARM said before). A stage card adds the stage's row offset (``yarn_staged.stage_offsets``) to the positions of
    #: its QSA layers and fills its RoPE reserve up to offset + max_ctx; a V100 (no YaRN port) refuses its QSA layers for a stage > 1 by name.
    rope_stage: int = 1
    #: (406) the stage's angles (the -17 / -18 cells): the inverse frequencies of the stage's RoPE (``rotary_dim / 2`` fp32 values) and the YaRN
    #: attention scale the cos / sin rows carry; () = not sent (stage 1, or a host without the port)
    rope_inv: Tuple[float, ...] = ()
    rope_mscale: float = 1.0

    def region(self, owner: int, writer: int) -> Optional[RegionCell]:
        for r in self.regions:
            if r.owner == int(owner) and r.writer == int(writer):
                return r
        return None

    def bdf(self, rank: int) -> Optional[str]:
        for c in self.cards:
            if c.rank == int(rank):
                return c.bdf
        return None

    def mine(self, rank: int) -> List[Seg]:
        return [s for s in self.segments if s.card_rank == int(rank)]

    def host_layers(self, host_rank: int = 0) -> List[Tuple[int, int]]:
        """The host's ranges in layer order -- the peers' cursor range for the host's windows of a stage pass."""
        return [(s.l0, s.l1) for s in self.segments if s.card_rank == int(host_rank)]

    def plan_segments(self, ranks: Mapping[str, int] = RANKS) -> List[Tuple[str, int, int]]:
        card = {int(v): k for k, v in ranks.items()}
        return [(card[s.card_rank], s.l0, s.l1) for s in self.segments]


def job_word(op: int, episode: int) -> int:
    if int(op) not in OP_NAME:
        raise OrderError(f"unknown stage op {op}")
    return (int(op) & 3) | ((int(episode) & EPISODE_MASK) << 2)


def split_job(job: int) -> Tuple[int, int]:
    j = int(job) & 0xFFFFFFFF
    return j & 3, (j >> 2) & EPISODE_MASK


def order_from_plan(plan_segments: Sequence[Tuple[str, int, int]], width: int, depth: int, *, episode: int,
                    ranks: Optional[Mapping[str, int]] = None, host: str = "5090", max_reqs: int = 16, kv_depth: int = 4,
                    prefix0: int = 0, state_slot_base: int = STATE_SLOT_BASE, aux: bool = False,
                    routes: Sequence[OrderRoute] = (), rest_tokens: int = 0, max_ctx: int = 0,
                    regions: Sequence[RegionCell] = (), parts: Sequence[PartCell] = (), cards: Sequence[CardCell] = (),
                    qsa_text_only: Optional[bool] = None, rope_stage1_max: int = 0, owners: Sequence[int] = (),
                    bulk_kept: Sequence[int] = (), rope_stage: int = 1, rope_inv: Sequence[float] = (),
                    rope_mscale: float = 1.0) -> StageOrder:
    """The stage order of a plan's segments (card, l0, l1) in layer order. Neighbouring segments must touch (l1 == next l0); the input of the
    first and the output of the last come from / go to the host."""
    rk = dict(RANKS if ranks is None else ranks)
    if not plan_segments:
        raise OrderError("a stage order without segments")
    if int(width) <= 0 or int(depth) <= 0:
        raise OrderError(f"bad width {width} / depth {depth}")
    hr = int(rk[host])
    segs: List[Seg] = []
    n = len(plan_segments)
    for i, (card, l0, l1) in enumerate(plan_segments):
        if card not in rk:
            raise OrderError(f"segment {i}: card {card!r} has no rank ({sorted(rk)})")
        if not 0 <= int(l0) < int(l1):
            raise OrderError(f"segment {i}: empty / negative range [{l0}, {l1})")
        if i and int(plan_segments[i - 1][2]) != int(l0):
            raise OrderError(f"segment {i}: [{l0}, {l1}) does not continue [{plan_segments[i - 1][1]}, {plan_segments[i - 1][2]})")
        src = hr if i == 0 else int(rk[plan_segments[i - 1][0]])
        dst = hr if i == n - 1 else int(rk[plan_segments[i + 1][0]])
        segs.append(Seg(i, int(rk[card]), int(l0), int(l1), src, dst))
    return StageOrder(int(episode) & EPISODE_MASK, int(width), int(depth), int(max_reqs), int(kv_depth), int(state_slot_base),
                      int(prefix0), tuple(segs), bool(aux), tuple(routes), int(rest_tokens), int(max_ctx), tuple(regions), tuple(parts),
                      tuple(cards), None if qsa_text_only is None else bool(qsa_text_only), max(0, int(rope_stage1_max)),
                      tuple(sorted({int(o) for o in owners})), tuple(sorted({int(r) for r in bulk_kept})), max(1, int(rope_stage or 1)),
                      tuple(_f32(x) for x in (rope_inv or ())), _f32(rope_mscale if rope_inv else 1.0))


def _f32(x: Any) -> float:
    """The fp32 value of ``x`` as a Python float (what the -18 cells carry and give back, bit for bit)."""
    return float(np.float32(x))


def _f32_bits(x: Any) -> int:
    return int(np.array([x], dtype=np.float32).view(np.int32)[0])


def _bits_f32(w: Any) -> float:
    return float(np.array([int(w)], dtype=np.int64).astype(np.int32).view(np.float32)[0])


def _cells(rows: Iterable[Sequence[int]]) -> np.ndarray:
    a = np.asarray([[int(x) for x in r] for r in rows], dtype=np.int64)
    if a.size and (a.max() > 0x7FFFFFFF or a.min() < -0x80000000):
        raise OrderError("a stage cell word does not fit int32")
    return a.astype(np.int32).reshape(-1, CELL_WORDS)


def arm_cells(order: StageOrder) -> np.ndarray:
    p = int(order.prefix0)
    rows = [(_H_ARM, order.width, order.depth, order.max_reqs, len(order.segments)),
            (_H_MISC, order.kv_depth, order.state_slot_base, p & 0x7FFFFFFF, p >> 31)]
    for s in order.segments:
        if not 0 <= s.idx < (1 << 15) or not 0 <= s.card_rank < (1 << 15):
            raise OrderError(f"segment {s.idx} / rank {s.card_rank} beyond 15 bits")
        rows.append((s.idx | (s.card_rank << 16), s.l0, s.l1, s.src_rank, s.dst_rank))
    if order.aux:
        rows.append((_H_AUX, 1, 0, 0, 0))
    _rs = max(1, int(getattr(order, "rope_stage", 1) or 1))
    if not 1 <= _rs < 256:
        raise OrderError(f"rope stage {_rs} beyond 8 bits")
    if order.rest_tokens or order.max_ctx or _rs > 1:
        rt = int(order.rest_tokens)
        rows.append((_H_LEN, rt & 0x7FFFFFFF, rt >> 31, int(order.max_ctx), _rs if _rs > 1 else 0))     # (380) word 5: the YaRN stage (0 = stage 1)
    _inv = tuple(getattr(order, "rope_inv", ()) or ())
    if _inv:                                   # (406) the stage's angles: only a stage > 1 has any to send
        if _rs <= 1:
            raise OrderError(f"rope angles ({len(_inv)} values) with rope stage {_rs}: stage 1 is the plain RoPE, it sends none")
        if len(_inv) > 4096:
            raise OrderError(f"rope angles: {len(_inv)} values")
        rows.append((_H_YARN, len(_inv), _f32_bits(getattr(order, "rope_mscale", 1.0)), _rs, 0))
        for i in range(0, len(_inv), 4):
            v = [_f32_bits(x) for x in _inv[i: i + 4]]
            rows.append((_H_YARNV, *(v + [0] * (4 - len(v)))))
    for r in order.routes:
        if not (0 <= r.src < (1 << 16) and 0 <= r.dst < (1 << 15)):
            raise OrderError(f"route {r}: ranks beyond 16 bits")
        rows.append((_H_ROUTE, KIND_CODES.index(r.kind), r.src | (r.dst << 16), int(r.segment), int(r.offset)))
        rows.append((_H_ROUTE2, int(r.nbytes), int(bool(r.framed)), int(r.region_code), 0))
    rows.extend(_region_rows(order.regions))
    for p in order.parts:
        if not (0 <= int(p.code) < 256 and 0 <= int(p.owner) < 256):
            raise OrderError(f"part {p}: code / owner beyond 8 bits")
        rows.append((_H_PART, int(p.code) | (int(p.owner) << 8), int(p.offset), int(p.size), 0))
    rows.extend(_card_rows(order.cards))
    if order.qsa_text_only is not None:
        lim = max(0, int(order.rope_stage1_max))
        rows.append((_H_QSA, QSA_FLAG_TEXT_ONLY if order.qsa_text_only else 0, lim & 0x7FFFFFFF, lim >> 31, 0))
    if order.owners or order.bulk_kept:
        if any(not 0 <= int(o) < 31 for o in tuple(order.owners) + tuple(order.bulk_kept)):
            raise OrderError(f"owner ranks {order.owners} / kept ranks {order.bulk_kept} beyond the 31-bit mask")
        rows.append((_H_OWN, sum(1 << int(o) for o in order.owners), sum(1 << int(r) for r in order.bulk_kept), 0, 0))   # (224) word 2: bulk kept
    return _cells(rows)


def _region_rows(regions: Sequence[RegionCell]) -> List[Tuple[int, ...]]:
    out = []
    for r in regions:
        if not (0 <= int(r.owner) < 256 and 0 <= int(r.writer) < 256) or int(r.bar1_offset) < 0 or not 0 <= int(r.size) <= 0x7FFFFFFF:
            raise OrderError(f"region {r}: owner / writer beyond 8 bits or size beyond 31 bits")
        o = int(r.bar1_offset)
        out.append((_H_REGION, int(r.owner) | (int(r.writer) << 8), o & 0x7FFFFFFF, o >> 31, int(r.size)))
    return out


def _card_rows(cards: Sequence[CardCell]) -> List[Tuple[int, ...]]:
    return [(_H_CARD, int(c.rank), int(c.domain), int(c.word), 0) for c in cards]


def _region_of(row: Sequence[int]) -> RegionCell:
    w = int(row[1])
    return RegionCell(w & 0xFF, (w >> 8) & 0xFF, (int(row[3]) << 31) | int(row[2]), int(row[4]))


def lend_cells(episode: int, grants: Mapping[int, int], cards: Sequence[CardCell], regions: Sequence[RegionCell], *, lease_offset: int,
               lease_slot: int) -> np.ndarray:
    """LEND of one episode (module docstring): grants {TP rank: bytes}, the episode's cards, the host region's specs per writer."""
    del episode   # the episode rides in the job word
    rows: List[Tuple[int, ...]] = [(_H_LEND, len(grants), int(lease_offset), int(lease_slot), 0)]
    for r, n in sorted(grants.items()):
        n = int(n)
        rows.append((_H_GRANT, int(r), n & 0x7FFFFFFF, n >> 31, 0))
    rows.extend(_card_rows(cards))
    rows.extend(_region_rows(regions))
    return _cells(rows)


def go_cells(pass_no: int, n_blocks: int, last: bool, blocks: Optional[Sequence[Any]] = None,
             logit_rows: Optional[Mapping[int, Sequence[Tuple[int, int]]]] = None) -> np.ndarray:
    """GO of one pass; ``blocks`` = its ArgBlocks (the manifest, F1), ``logit_rows`` = PassBlocks.logit_rows {seq: [(ordinal, row)]}."""
    blocks = list(blocks or ())
    if blocks and len(blocks) != int(n_blocks):
        raise OrderError(f"GO of pass {pass_no}: {len(blocks)} blocks, n_blocks {n_blocks}")
    logit = [(int(seq), int(o), int(r)) for seq in sorted(logit_rows or {}) for o, r in (logit_rows or {})[seq]]
    head = np.asarray([[_H_GO, int(pass_no), int(n_blocks), int(bool(last)), len(logit)]], dtype=np.int32)
    parts = [head]
    for b in blocks:
        raw = b.pack() if hasattr(b, "pack") else bytes(b)
        words = np.zeros(BLOCK_CELLS * CELL_WORDS, dtype="<u4")
        w = np.frombuffer(raw, dtype="<u4")
        if len(w) > len(words):
            raise OrderError(f"an argument block of {len(raw)} B does not fit {BLOCK_CELLS} cells")
        words[: len(w)] = w
        parts.append(words.view("<i4").astype(np.int32).reshape(BLOCK_CELLS, CELL_WORDS))
    if logit:
        parts.append(_cells([(_H_LOGIT, s, o, r, 0) for s, o, r in logit]))
    return np.concatenate(parts, axis=0).astype(np.int32)


def go_fits(cells: Any, max_cells: int = DEFAULT_MAX_CELLS) -> bool:
    """Does this GO fit the control channel (``HostControl.layout.max_cells``)? A pass that does not is no stage pass (END BREAK)."""
    return int(np.asarray(cells).reshape(-1, CELL_WORDS).shape[0]) <= int(max_cells)


#: formhp-pf2b-end2-1109 A12.2: END cell word 2 (``flags``) bit 0 = END2 (the two-phase END of this episode: STOP word, then FREE at the quorum)
END_FLAG_END2 = 1


#: the ARM record's head: row 0 = (_H_ARM, W, depth, max_reqs, n_segments), row 1 = the misc header; the n segment rows follow (``arm_cells`` writes them in that order)
ARM_HEAD_ROWS = 2


def arm_names_rank(cells: Any, rank: int) -> bool:
    """Does an ARM record name a segment of the card ``rank`` (the segment row's first word carries the segment index in bits 0-15 and the card RANK in bits 16-30)?
    Unreadable cells say True (the refusal as before, never an ack of what was not understood). Moved here from formhp_v100_peer (einecode S2): one reader of the
    layout ``arm_cells`` writes; the V100 peer reads one header with it and loads no stage module."""
    try:
        c = np.asarray(cells, dtype=np.int64).reshape(-1, CELL_WORDS)
        n = int(c[0, 4])
        if c.shape[0] < ARM_HEAD_ROWS + n:
            return True
        return any(((int(w) >> 16) & 0x7FFF) == int(rank) for w in c[ARM_HEAD_ROWS:ARM_HEAD_ROWS + n, 0])
    except Exception:  # noqa: BLE001
        return True


def arm_not_for(order: Any, rank: int, lent_episode: Optional[int]) -> bool:
    """Does a DECODED ARM record leave the card ``rank`` out (True = armskip: the service acks it without a build)? True exactly when the ARM names
    owners (the owner cell is set) and ``rank`` is not one of them, NO segment of the order belongs to the rank (``mine`` is exactly that), and no
    LEND of THIS episode stands (``lent_episode`` None or another episode than ``order.episode``). Empty owners (no owner cell) = every seat of the
    geometry has a seat: False. Any unreadable input: False -- never an ack of what was not understood."""
    try:
        owners = tuple(order.owners)
        if not owners or int(rank) in owners:
            return False
        if order.mine(int(rank)):
            return False
        return lent_episode is None or int(lent_episode) != int(order.episode)
    except Exception:  # noqa: BLE001
        return False


def end_cells(reason_code: int = END_DONE, end2: bool = False) -> np.ndarray:
    """``(-4, reason_code, flags, 0, 0)``; ``flags`` bit 0 = END2. Old decoders never read word 2 (the V100's ``decode_stage`` neither)."""
    return _cells([(_H_END, int(reason_code), END_FLAG_END2 if end2 else 0, 0, 0)])


def decode(cells: Any, job: int) -> Tuple[int, int, Any]:
    """-> (op, episode, payload): ARM -> StageOrder, GO -> {"pass_no", "n_blocks", "last"}, END -> {"reason", "reason_name"}."""
    c = np.asarray(cells, dtype=np.int64).reshape(-1, CELL_WORDS)
    op, ep = split_job(job)
    if op not in OP_NAME:
        raise OrderError(f"stage record job {job}: unknown op {op}")
    if op == OP_LEND:
        if c.shape[0] < 1 or int(c[0, 0]) != _H_LEND:
            raise OrderError(f"LEND of episode {ep}: header cell missing ({c[:1].tolist()})")
        _h, n_g, lease_off, lease_slot, _z = (int(x) for x in c[0])
        grants, cards, regions = [], [], []
        for row in c[1:]:
            h = int(row[0])
            if h == _H_GRANT:
                grants.append((int(row[1]), (int(row[3]) << 31) | int(row[2])))
            elif h == _H_CARD:
                cards.append(CardCell(int(row[1]), int(row[2]), int(row[3])))
            elif h == _H_REGION:
                regions.append(_region_of(row))
            else:
                raise OrderError(f"LEND of episode {ep}: unknown cell {row.tolist()}")
        if len(grants) != n_g:
            raise OrderError(f"LEND of episode {ep}: {len(grants)} grant cells, header says {n_g}")
        return op, ep, LendOrder(ep, tuple(grants), tuple(cards), tuple(regions), lease_off, lease_slot)
    if op == OP_ARM:
        if c.shape[0] < 2 or int(c[0, 0]) != _H_ARM or int(c[1, 0]) != _H_MISC:
            raise OrderError(f"ARM of episode {ep}: header cells missing ({c[:2].tolist()})")
        _h, W, depth, max_reqs, n = (int(x) for x in c[0])
        _m, kv_depth, ssb, plo, phi = (int(x) for x in c[1])
        if c.shape[0] < 2 + n:
            raise OrderError(f"ARM of episode {ep}: {c.shape[0] - 2} segment cells, header says {n}")
        aux, routes, rest, mctx = False, [], 0, 0
        rstage = 1                             # (380) the staged-YaRN stage (fifth word of the -9 cell; absent / 0 = 1)
        rinv: List[float] = []                 # (406) the stage's angles (-17 head, -18 values)
        rms = 1.0
        regs: List[RegionCell] = []
        parts: List[PartCell] = []
        cards: List[CardCell] = []
        qtext: Optional[bool] = None
        qlim = 0
        owners: Tuple[int, ...] = ()
        kept: Tuple[int, ...] = ()            # (224) the V100 ranks whose bulk weights stand
        tail = c[2 + n:]
        i = 0
        while i < len(tail):
            h = int(tail[i, 0])
            if h == _H_REGION:
                regs.append(_region_of(tail[i]))
            elif h == _H_PART:
                w = int(tail[i, 1])
                parts.append(PartCell(w & 0xFF, (w >> 8) & 0xFF, int(tail[i, 2]), int(tail[i, 3])))
            elif h == _H_CARD:
                cards.append(CardCell(int(tail[i, 1]), int(tail[i, 2]), int(tail[i, 3])))
            elif h == _H_AUX:
                aux = bool(int(tail[i, 1]))
            elif h == _H_QSA:
                qtext, qlim = bool(int(tail[i, 1]) & QSA_FLAG_TEXT_ONLY), (int(tail[i, 3]) << 31) | int(tail[i, 2])
            elif h == _H_OWN:
                owners = tuple(b for b in range(31) if int(tail[i, 1]) >> b & 1)
                kept = tuple(b for b in range(31) if int(tail[i, 2]) >> b & 1)      # (224)
            elif h == _H_LEN:
                rest, mctx = (int(tail[i, 2]) << 31) | int(tail[i, 1]), int(tail[i, 3])
                rstage = max(1, int(tail[i, 4]))
            elif h == _H_YARN:
                n_inv, rms = int(tail[i, 1]), _bits_f32(tail[i, 2])
                n_cells = -(-n_inv // 4)
                vals = tail[i + 1: i + 1 + n_cells]
                if n_inv < 1 or len(vals) != n_cells or any(int(v[0]) != _H_YARNV for v in vals):
                    raise OrderError(f"ARM of episode {ep}: the rope angle cells are torn ({n_inv} values announced, {len(vals)} value cell(s) follow)")
                rinv = [_bits_f32(w) for v in vals for w in v[1:]][:n_inv]
                i += n_cells
            elif h == _H_ROUTE and i + 1 < len(tail) and int(tail[i + 1, 0]) == _H_ROUTE2:
                a, b = tail[i], tail[i + 1]
                sd = int(a[2])
                routes.append(OrderRoute(KIND_CODES[int(a[1])], sd & 0xFFFF, (sd >> 16) & 0x7FFF, int(a[3]), int(a[4]), int(b[1]),
                                         bool(int(b[2])), int(b[3])))
                i += 1
            else:
                raise OrderError(f"ARM of episode {ep}: unknown tail cell {tail[i].tolist()} (or a torn route pair)")
            i += 1
        c = c[: 2 + n]
        segs = []
        for i, r in enumerate(c[2:]):
            w0, l0, l1, src, dst = (int(x) for x in r)
            if w0 < 0:
                raise OrderError(f"ARM of episode {ep}: segment cell {i} is a header ({r.tolist()})")
            idx, card = w0 & 0xFFFF, (w0 >> 16) & 0x7FFF
            if idx != i:
                raise OrderError(f"ARM of episode {ep}: segment cell {i} names segment {idx}")
            segs.append(Seg(idx, card, l0, l1, src, dst))
        for a, b in zip(segs, segs[1:]):
            if a.l1 != b.l0:
                raise OrderError(f"ARM of episode {ep}: segment {b.idx} [{b.l0}, {b.l1}) does not continue [{a.l0}, {a.l1})")
        return op, ep, StageOrder(ep, W, depth, max_reqs, kv_depth, ssb, (phi << 31) | plo, tuple(segs), aux, tuple(routes), rest, mctx,
                                  tuple(regs), tuple(parts), tuple(cards), qtext, qlim, owners, kept, rstage, tuple(rinv), rms if rinv else 1.0)
    r = [int(x) for x in c[0]] if c.shape[0] else [0] * CELL_WORDS
    if op == OP_GO:
        if r[0] != _H_GO:
            raise OrderError(f"GO of episode {ep}: header {r[0]}")
        nb, nl = int(r[2]), int(r[4])
        blocks: List[Any] = []
        want = 1 + nl + (nb * BLOCK_CELLS if c.shape[0] > 1 + nl else 0)
        if c.shape[0] != want:
            raise OrderError(f"GO of episode {ep}: {c.shape[0]} cells, expected {want} ({nb} blocks, {nl} logit rows)")
        if want > 1 + nl:
            P = _program()
            raw = np.asarray(cells, dtype=np.int64).reshape(-1, CELL_WORDS)[1: 1 + nb * BLOCK_CELLS].astype(np.int32)
            words = raw.reshape(nb, BLOCK_CELLS * CELL_WORDS).view(np.uint32)
            blocks = [P.ArgBlock.unpack(words[k].astype("<u4").tobytes()) for k in range(nb)]
        logit: Dict[int, List[Tuple[int, int]]] = {}
        for row in c[c.shape[0] - nl:] if nl else []:
            if int(row[0]) != _H_LOGIT:
                raise OrderError(f"GO of episode {ep}: logit cell header {int(row[0])}")
            logit.setdefault(int(row[1]), []).append((int(row[2]), int(row[3])))
        return op, ep, {"pass_no": r[1], "n_blocks": nb, "last": bool(r[3]), "blocks": blocks, "logit_rows": logit}
    if c.shape[0] != 1:
        raise OrderError(f"{OP_NAME[op]} of episode {ep}: {c.shape[0]} cells, expected 1")
    if r[0] != _H_END:
        raise OrderError(f"END of episode {ep}: header {r[0]}")
    return op, ep, {"reason": r[1], "reason_name": END_REASON.get(r[1], str(r[1])), "end2": bool(int(r[2]) & END_FLAG_END2)}


# ---------------------------------------------------------------------------------------------------------------------------------------------
# peer side
# ---------------------------------------------------------------------------------------------------------------------------------------------

Handler = Callable[[int, int, Any], Optional[str]]
_PEER: Dict[str, Any] = {"handler": None, "applied": {OP_LEND: 0, OP_ARM: 0, OP_GO: 0, OP_END: 0}, "nacks": 0, "last": None}


def register_peer_handler(fn: Optional[Handler]) -> None:
    """The stage service of THIS process (one; a second registration replaces the first, None removes it)."""
    _PEER["handler"] = fn


def reset_for_tests() -> None:
    _PEER.update(handler=None, applied={OP_LEND: 0, OP_ARM: 0, OP_GO: 0, OP_END: 0}, nacks=0, last=None)


class StageBuild:
    """A deferred answer to an ARM (or END): the handler returns it at once, builds on its own thread, then calls ``finish()`` (ack) or
    ``finish("why")`` (NACK). The fields are the ones PeerControl's in-flight job reads (``done`` event, ``error``, ``kind``, ``job``)."""

    kind = "STAGE"

    def __init__(self, job: int = 0):
        import threading

        self.done = threading.Event()
        self.error: Optional[BaseException] = None
        self.job = int(job)
        self.nack_reason: Optional[str] = None
        self.nack_detail: Tuple[int, int, int, int] = (0, 0, 0, 0)

    def finish(self, why: Optional[str] = None, detail: Tuple[int, int, int, int] = (0, 0, 0, 0)) -> None:
        self.nack_reason = None if why is None else str(why)
        self.nack_detail = tuple(int(x) for x in detail)[:4]   # type: ignore[assignment]
        self.done.set()


def peer_apply(cells: Any, job: int) -> Any:
    """A peer's STAGE record (its round boundary): None = ack, a string = the refusal (NACK), a :class:`StageBuild` (anything with a
    ``done`` event) = acked later by PeerControl. Never raises -- a malformed record or a raising handler is a NACK with its name."""
    try:
        op, ep, payload = decode(cells, job)
    except Exception as exc:  # noqa: BLE001
        _PEER["nacks"] += 1
        return f"malformed stage record (job {job}): {type(exc).__name__}: {str(exc)[:160]}"
    _PEER["last"] = (op, ep)
    fn = _PEER["handler"]
    if fn is None:
        if op in (OP_ARM, OP_LEND):
            _PEER["nacks"] += 1
            return "no stage service in this process"
        return None
    try:
        why = fn(op, ep, payload)
    except Exception as exc:  # noqa: BLE001 -- the handler's failure is the stage's refusal, never a dead peer loop
        why = f"stage service raised {type(exc).__name__}: {str(exc)[:160]}"
    if why is not None and hasattr(why, "done"):
        if getattr(why, "job", 0) == 0:
            why.job = int(job)
        _PEER["applied"][op] = _PEER["applied"].get(op, 0) + 1
        return why
    if why is not None:
        _PEER["nacks"] += 1
        return str(why)
    _PEER["applied"][op] = _PEER["applied"].get(op, 0) + 1
    return None


def nack_detail(cells: Any, job: int) -> Tuple[int, int, int, int]:
    """The 4 x u16 behind the NACK word (HostControl._note_nack reads them as layer / expert / capacity / held): op, episode (low 16 bits),
    the first segment's l0 (ARM) and the number of cells."""
    op, ep = split_job(job)
    c = np.asarray(cells).reshape(-1, CELL_WORDS)
    l0 = int(c[2, 1]) if op == OP_ARM and c.shape[0] > 2 else 0
    return (op, ep & 0xFFFF, max(0, l0), int(c.shape[0]))


# ---------------------------------------------------------------------------------------------------------------------------------------------
# host side
# ---------------------------------------------------------------------------------------------------------------------------------------------


def host_send(control: Any, live_map: Any, op: int, episode: int, cells: Any) -> Tuple[Optional[str], int]:
    """HOST: one STAGE record through the control channel (the unchanged map fingerprint, like formhp_peer_rows.host_send). -> (refusal reason
    or None, job). Refusals here are the channel's own (capacity, a record still out, a lane gate) -- the caller treats them as "not now"."""
    # HOST only: package-relative (loaded by path in the V100 peer there is no usable package, ``__package__`` is '' or a private module name: this raises before any lookup, flliper is never asked)
    from .layers.moe.formhp_control import (KIND_STAGE as _K, FormhpCommitTorn, FormhpControlError, FormhpStampRefused,
                                            tier_map_digest)

    assert int(_K) == KIND_STAGE
    c = np.asarray(cells, dtype=np.int32).reshape(-1, CELL_WORDS)
    pre = getattr(control, "preflight", None)
    why = pre(len(c)) if pre is not None else None
    if why:
        return str(why), -1
    job = job_word(op, episode)
    try:
        control.send(c, tier_map_digest(live_map), kind=KIND_STAGE, job=job)
    except FormhpStampRefused:
        # formhp-round-stamp-1111 (review A3, Auflage 5): the fatal classes go THROUGH -- the ranks already diverge, a "not now"
        # would hide that behind a retry and keep computing with two maps
        raise
    except FormhpCommitTorn:
        raise
    except FormhpControlError as exc:
        return f"{type(exc).__name__}: {str(exc)[:160]}", -1
    logger.info("%s HOST sent %s episode=%d cells=%d job=%d", MARK, OP_NAME[int(op)], int(episode), int(c.shape[0]), job)
    return None, job


def host_state(control: Any, job: int, detail_out: Optional[List[Dict[str, int]]] = None) -> str:
    """HOST: the outcome of the STAGE record ``job`` without waiting -- "pending" (not every peer acked yet), "acked", "nacked" (some peer
    refused: its detail stays readable through ``control.take_nacks``-style lists only here, it is taken)."""
    if not control.verify(block=False):
        return "pending"
    nacks = control.take_nacks(int(job)) if hasattr(control, "take_nacks") else []
    if nacks and detail_out is not None:
        detail_out.extend(nacks)    # formhp-pf2b-qsarunner-1109: the NACK's detail words (formhp_pf2b_qsa.qsa_nack reads the V100's QSA refusal)
    if nacks:
        logger.warning("%s HOST job %d refused by %s", MARK, int(job), [(n.get("peer"), n.get("seat")) for n in nacks][:5])
        return "nacked"
    return "acked"


def host_lazy_state(control: Any, job: int, n: int, detail_out: Optional[List[Dict[str, int]]] = None) -> str:
    """(208) HOST, after :func:`host_state` said "acked" for an ARM: the late seats' answer to record ``n`` (the V100s -- the control's
    ``verify`` does not wait for them) -- "pending", "acked" or "nacked" (the detail taken like ``host_state``'s). A control without late
    seats (or a stand-in without the method): "acked"."""
    fn = getattr(control, "lazy_answered", None)
    if not callable(fn) or int(n) <= 0:
        return "acked"
    if not fn(int(n), int(job)):
        return "pending"
    nacks = control.take_nacks(int(job)) if hasattr(control, "take_nacks") else []
    if nacks:
        if detail_out is not None:
            detail_out.extend(nacks)
        logger.warning("%s HOST job %d refused by the late seat(s) %s", MARK, int(job), [(k.get("peer"), k.get("seat")) for k in nacks][:5])
        return "nacked"
    return "acked"


#: S5a: the peer's LEND version that OPENS its own region at the LEND (answers in its lease slot, exactly as a 3080 does): handshake ``pf2b_lease_ver``.
#: Version 1 (the field absent) only acked the record and pinned a window of its own at the ARM -- the host does not plan such a seat any more.
LEASE_VER = 2


def opens_region(hs: Mapping[str, Any]) -> bool:
    """A seat's handshake says it opens its region at the LEND: ``pf2b_lease`` = 1 and ``pf2b_lease_ver`` >= LEASE_VER. A fact of the peer's tree,
    never of its card: whoever announces it is an owner."""
    try:
        return int((hs or {}).get("pf2b_lease", 0)) == 1 and int((hs or {}).get("pf2b_lease_ver", 0) or 0) >= LEASE_VER
    except (TypeError, ValueError):
        return False


def v100_lease_capable(handshakes: Iterable[Mapping[str, Any]]) -> Tuple[bool, str]:
    """PF2b regions per episode: every V100 seat must open its region at the LEND (handshake ``"pf2b_lease": 1`` and ``"pf2b_lease_ver"`` >= 2, S5a)
    before the host sends one -- a V100 that does not know op 0 refuses the record (NACK), one on version 1 would ack it and open nothing (the host
    would then map a region that is not there); this names it up front."""
    bad = []
    for i, hs in enumerate(handshakes or ()):
        if not opens_region(hs):
            bad.append(str((hs or {}).get("rank", (hs or {}).get("card", i))))
    if bad:
        return False, (f"v100 peer without per-episode regions of its own (handshake pf2b_lease != 1 or pf2b_lease_ver < {LEASE_VER} on "
                       f"{','.join(bad)}: it opens its region at the LEND only from the peer tree of Ein Code S5a -- update the peer tree)")
    return True, "every v100 seat opens its region at LEND"


def v100_end2_capable(handshakes: Iterable[Mapping[str, Any]]) -> Tuple[bool, str]:
    """formhp-pf2b-end2-1109 A12.2 / end2-v3 §5: every V100 seat must carry ``"pf2b_end2": 1`` AND ``"pf2b_end2_ver"`` equal to THIS tree's END2 page
    version (it set them only with the END2 page attached and its board rank equal to its PF2b rank) before the host marks an episode END2 -- a V100
    that would not write a verdict keeps every region of the episode held for ever, and one on another page version reads the words differently.
    Refusal text names the version and the peer's own reason."""
    from . import formhp_pf2b_end2 as _e2      # 7xc: package-relative like host_send (host-side only; the path-loaded V100 copy holds no flliper import, v100rest-1109 pin)

    bad = []
    for i, hs in enumerate(handshakes or ()):
        hs = hs or {}
        try:
            ok = int(hs.get("pf2b_end2", 0)) == 1 and int(hs.get("pf2b_end2_ver", -1)) == int(_e2.VERSION)
        except (TypeError, ValueError):
            ok = False
        if not ok:
            who = str(hs.get("rank", hs.get("card", i)))
            bad.append(f"{who} (pf2b_end2={hs.get('pf2b_end2', 0)} pf2b_end2_ver={hs.get('pf2b_end2_ver', '-')} why={hs.get('pf2b_end2_why', '-')})")
    if bad:
        return False, (f"v100 peer without two-phase END VERSION {_e2.VERSION} on {', '.join(bad)}: the peer tree's formhp_pf2b_end2 is older "
                       "-- update the peer tree")
    return True, "every v100 seat writes verdicts"


def v100_capable(handshakes: Iterable[Mapping[str, Any]]) -> Tuple[bool, str]:
    """Every V100 seat's handshake must carry ``"pf2b_stage": 1`` before the host sends any STAGE record (a V100 that does not know the kind
    would take it for a COMMIT)."""
    bad = []
    n = 0
    for i, hs in enumerate(handshakes or ()):
        n += 1
        try:
            ok = int((hs or {}).get("pf2b_stage", 0)) == 1
        except (TypeError, ValueError):
            ok = False
        if not ok:
            bad.append(str((hs or {}).get("rank", (hs or {}).get("card", i))))
    if bad:
        return False, f"v100 peer without stage (handshake pf2b_stage != 1 on {','.join(bad)})"
    return True, f"{n} v100 seat(s) speak STAGE"
