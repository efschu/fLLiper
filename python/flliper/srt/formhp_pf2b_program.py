"""formhp-pf2b-runner-1108 S1c: the EPISODE PROGRAM of the prefill stage pipeline -- argument block, stage inbox, transport abstraction, the op
program per card and a discrete-event simulator that executes it.

ONE DRIVER: the device ops (stream wait / write on a flag, the device-ordered collect chain) are S-E5's (desk/formhp-se5-1108,
``formhp_pfcpp.stream_wait_u32`` / ``stream_write_u32``, ``DevOrderChain``), and the C++ driver that executes a program is shared by the wavefront
and the stages. This module therefore writes the PF2b program in that driver's op vocabulary -- ``DENSE(range)``, ``PUT(seat, slot)``,
``WAIT(flag, want)``, ``LAND/ADD(slot)``, ``CREDIT(seat, slot)``, ``HANDOFF`` -- plus the PF2b specialisations agreed with S-E5 (cross-process
hand-off = PUT + WAIT/LAND/CREDIT; ``KV_OUT`` = PUT of a QSA layer's new cells to the 5090 + WAIT/SCATTER there; ``STATE_IN/OUT`` = GDN state at the
episode's ends; the OWNER service = wait-any over the sender areas -> experts -> PUT partial -> CREDIT). Until the shared op type exists the ops are
a small dataclass with the same names; the transport is behind ``StageLink`` (the narrow abstraction asked for), so the device
form can be swapped in without touching the program.

NOTHING HANGS ON PYTHON: the program is composed ONCE per episode (a list of ops per card and stream); the driver issues it, the device orders it
(every dependency across cards is a flag the consumer's stream waits on). Per micro-batch the host only reads the argument block (its own mirror).

THE ARGUMENT BLOCK rides every hand-off (``ArgBlock``): sequence number, pass, micro-batch row range of the pass, layer range of the receiving
stage, flags (last micro-batch of the pass / of the episode) and one segment per request in the micro-batch (request ordinal in the episode = its
GDN state slot on the stage, start/len of its rows, its prefix length at the micro-batch, its position base). The receiving stage needs NO cache
locations: a stage's new QSA cells go back to the 5090 in micro-batch row order (``KV_OUT``) and the 5090 scatters them with its own
``out_cache_loc`` slice of the pass, which it already holds.

THE SIMULATOR (``simulate``) is the program's acceptance on the CPU: it executes every stream in order, a ``WAIT`` blocks until the named flag
reaches its value, a ``PUT`` into a slot needs the slot's previous use consumed (credit), every card has ONE compute resource (its stage's compute
stream and its owner service share the SMs) and one outgoing copy queue. It reports the makespan (cross-checked against the planner's flow shop),
the busy time per card and -- the point -- any deadlock or dependency violation by name. No bit-equality.
"""

from __future__ import annotations

import collections
import dataclasses
import struct
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

# ---------------------------------------------------------------------------------------------------------------------------------------------
# argument block
# ---------------------------------------------------------------------------------------------------------------------------------------------

ARG_MAGIC = 0x50463242  # "PF2B"
ARG_VERSION = 1
#: requests per micro-batch the block can name (a bundle of up to 6 seats + slack)
ARG_MAX_REQS = 16
F_LAST_OF_PASS = 1
F_LAST_OF_EPISODE = 2
#: formhp-pf2b-marksnap-1125 (227): the block ENDS at a position whose GDN state is wanted home beside the pass end's (the turn anchor's
#: mark, an extra_buffer track cut inside the pass): every card copies the state of the block's LAST REAL segment's request behind this
#: block and sends it home at the pass end as one more STATE_OUT payload (in block order, behind the requests' own)
F_SNAP = 4
_HDR = struct.Struct("<IHHqiiiiiiii")       # magic, version, flags, seq, pass, row0, rows, layer0, layer1, n_reqs, episode, rsv
_SEG = struct.Struct("<iiiiq")             # req ordinal, start (in the micro-batch), len, prefix at the micro-batch, position base
ARG_BYTES = 16 * (-(-(_HDR.size + ARG_MAX_REQS * _SEG.size) // 16))


@dataclasses.dataclass(frozen=True)
class ReqSeg:
    req: int          # request ordinal in the episode (= its GDN state slot on a stage)
    start: int        # first row of this request inside the micro-batch
    length: int
    prefix: int       # tokens of this request before the micro-batch's first row of it (cached prefix + earlier rows)
    pos0: int         # position of its first row in this micro-batch


@dataclasses.dataclass(frozen=True)
class ArgBlock:
    seq: int          # micro-batch sequence number in the episode (monotone; = the hand-off slot's use counter source)
    pass_no: int
    row0: int         # first row of the micro-batch inside its pass
    rows: int
    layer0: int       # the receiving stage's layer range [layer0, layer1)
    layer1: int
    segs: Tuple[ReqSeg, ...]
    flags: int = 0
    episode: int = 0

    def __post_init__(self) -> None:
        if not (0 < len(self.segs) <= ARG_MAX_REQS):
            raise ValueError(f"an argument block names 1..{ARG_MAX_REQS} requests, got {len(self.segs)}")
        if self.rows <= 0 or not (0 <= self.layer0 < self.layer1):
            raise ValueError(f"bad rows {self.rows} / layers [{self.layer0}, {self.layer1})")
        pos = 0
        for s in self.segs:
            if s.start != pos or s.length <= 0 or s.prefix < 0:
                raise ValueError(f"segments must tile the micro-batch in order without gaps: {self.segs}")
            pos += s.length
        if pos != self.rows:
            raise ValueError(f"segments cover {pos} rows, the micro-batch has {self.rows}")

    def pack(self) -> bytes:
        out = bytearray(ARG_BYTES)
        _HDR.pack_into(out, 0, ARG_MAGIC, ARG_VERSION, int(self.flags), int(self.seq), int(self.pass_no), int(self.row0), int(self.rows),
                       int(self.layer0), int(self.layer1), len(self.segs), int(self.episode), 0)
        for i, s in enumerate(self.segs):
            _SEG.pack_into(out, _HDR.size + i * _SEG.size, int(s.req), int(s.start), int(s.length), int(s.prefix), int(s.pos0))
        return bytes(out)

    @classmethod
    def unpack(cls, buf: bytes) -> "ArgBlock":
        if len(buf) < ARG_BYTES:
            raise ValueError(f"argument block needs {ARG_BYTES} B, got {len(buf)}")
        magic, ver, flags, seq, pass_no, row0, rows, l0, l1, n, ep, _ = _HDR.unpack_from(buf, 0)
        if magic != ARG_MAGIC or ver != ARG_VERSION:
            raise ValueError(f"not a PF2B argument block (magic {magic:#x}, version {ver})")
        if not (0 < n <= ARG_MAX_REQS):
            raise ValueError(f"argument block names {n} requests")
        segs = tuple(ReqSeg(*_SEG.unpack_from(buf, _HDR.size + i * _SEG.size)) for i in range(n))
        return cls(seq=seq, pass_no=pass_no, row0=row0, rows=rows, layer0=l0, layer1=l1, segs=segs, flags=flags, episode=ep)


def snap_request(blk: "ArgBlock") -> Optional[Tuple[int, int]]:
    """(227) (request ordinal, position) a block flagged :data:`F_SNAP` saves: its last REAL segment (the padding scratch segment, req < 0,
    is never the one) and that segment's end. None = the block is not flagged."""
    if not (int(blk.flags) & F_SNAP):
        return None
    real = [s for s in blk.segs if int(s.req) >= 0]
    if not real:
        return None
    return int(real[-1].req), int(real[-1].pos0) + int(real[-1].length)


def snap_cuts(blocks: Sequence["ArgBlock"]) -> List[Tuple[int, int]]:
    """(227) the pass's snapshot cuts as (request ordinal, position), in block order -- what a rank that derives the pass from its own batch
    reads from the host's manifest (the cut positions are the scheduler's on the host; every rank cuts the same blocks from them)."""
    out: List[Tuple[int, int]] = []
    for b in blocks:
        sr = snap_request(b)
        if sr is not None:
            out.append(sr)
    return out


def micro_batch_blocks(passes: Sequence[Sequence[Tuple[int, int, int]]], width: int, layer0: int, layer1: int, *, episode: int = 0,
                       grain: int = 1, pad_slot: bool = False, cuts: Optional[Sequence[Sequence[Tuple[int, int]]]] = None) -> List[ArgBlock]:
    """The argument blocks of an episode. ``passes`` = per pass the requests in it as (req ordinal, rows in this pass, prefix before this pass),
    in row order. Every pass is cut into ``width``-row micro-batches (a pass's tail may be smaller; a micro-batch never spans two passes, their KV
    is allocated per pass); a request's rows split across micro-batches carry their growing prefix. ``grain`` (QSA: the compress ratio, 4 --
    qsa_check_prefix_grain / K11 refuses any extend whose prefix is off it): a cut INSIDE a request moves down to the request's next grain
    boundary (that micro-batch is narrower than ``width`` and runs eager); a pass prefix off the grain is refused by name.
    ``pad_slot`` (pf2b-prefill-1111 part 4c review C-dryrun): the caller pads every micro-batch narrower than ``width`` with ONE scratch segment (req -1) so
    the V100 only sees full-width forms; the argument block holds at most ARG_MAX_REQS segments, so a narrower micro-batch keeps one segment place free --
    it is cut after ARG_MAX_REQS - 1 segments (at a request boundary) and the rest starts the next micro-batch. Without it a padded block would not fit
    and the stage would meet a new width (a LATE CAPTURE, forbidden).
    ``cuts`` ((227), per pass: (req ordinal, position) with ``prefix < position <= prefix + rows`` of that request in this pass, on the
    grain): a block ENDS at every such position and carries :data:`F_SNAP` -- the request's state there is saved on every card. A cut
    outside its request's rows of the pass or off the grain is refused by name."""
    g = max(1, int(grain))
    for reqs in passes:
        for req, _n, pre in reqs:
            if int(pre) % g:
                raise ValueError(f"request {req}: pass prefix {pre} is not a multiple of the QSA grain {g}")
    out: List[ArgBlock] = []
    seq = 0
    n_pass = len(passes)
    for p, reqs in enumerate(passes):
        total = sum(int(r[1]) for r in reqs)
        cut_rows: List[int] = []           # (227) pass rows at which a block must end, ascending
        if cuts is not None and p < len(cuts) and cuts[p]:
            base, acc = {}, 0
            for req, n, pre in reqs:
                base[int(req)] = (acc, int(pre), int(n))
                acc += int(n)
            for creq, cpos in cuts[p]:
                if int(creq) not in base:
                    raise ValueError(f"snapshot cut: request {creq} is not in pass {p}")
                a0, pre, n = base[int(creq)]
                off = int(cpos) - pre
                if not (0 < off <= n):
                    raise ValueError(f"snapshot cut: position {cpos} of request {creq} is outside its rows of pass {p} ({pre}..{pre + n}]")
                if int(cpos) % g:
                    raise ValueError(f"snapshot cut: position {cpos} of request {creq} is not a multiple of the QSA grain {g}")
                cut_rows.append(a0 + off)
            cut_rows = sorted(set(cut_rows))
        row = 0
        while row < total:
            take = min(int(width), total - row)
            for cr in cut_rows:                          # (227) the block ends at the next cut inside it
                if row < cr < row + take:
                    take = cr - row
                    break
            if g > 1 and row + take < total:
                acc = 0
                for _req, n, _pre in reqs:
                    if acc < row + take < acc + int(n):
                        cut = (row + take - acc) % g
                        if cut and row + take - cut > row:
                            take -= cut
                        break
                    acc += int(n)
            if pad_slot and take < int(width):
                ends, acc = [], 0
                for _req, n, _pre in reqs:
                    lo, hi = max(row, acc), min(row + take, acc + int(n))
                    if lo < hi:
                        ends.append(hi - row)
                    acc += int(n)
                if len(ends) >= ARG_MAX_REQS:
                    take = ends[ARG_MAX_REQS - 2]     # the first ARG_MAX_REQS - 1 segments; the scratch segment takes the last place
            segs: List[ReqSeg] = []
            pos, acc = 0, 0
            for req, n, pre in reqs:
                lo, hi = max(row, acc), min(row + take, acc + int(n))
                if lo < hi:
                    segs.append(ReqSeg(int(req), pos, hi - lo, int(pre) + (lo - acc), int(pre) + (lo - acc)))
                    pos += hi - lo
                acc += int(n)
            flags = F_LAST_OF_PASS if row + take >= total else 0
            if flags and p == n_pass - 1:
                flags |= F_LAST_OF_EPISODE
            if (row + take) in cut_rows:
                flags |= F_SNAP
            out.append(ArgBlock(seq=seq, pass_no=p, row0=row, rows=take, layer0=layer0, layer1=layer1, segs=tuple(segs), flags=flags,
                                episode=episode))
            seq += 1
            row += take
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------
# stage inbox (hand-off) geometry and the transport abstraction
# ---------------------------------------------------------------------------------------------------------------------------------------------

#: payload slots on 16 B (the exchange's SLOT_ALIGN: 16 B loads / stores of the captured kernels)
SLOT_ALIGN = 16


def _al(n: int) -> int:
    return -(-int(n) // SLOT_ALIGN) * SLOT_ALIGN


@dataclasses.dataclass(frozen=True)
class HandoffLayout:
    """One stage's INBOX for micro-batches from its upstream stage: ``[arrive flags x depth | consumed flags x depth] (aligned) | slots x depth``,
    each slot = ``[argument block | HC stream rows x width x hc_row_bytes | PLE rows x width x ple_row_bytes | token ids x width x 4]``
    (the ids: a stage's PLE layers embed per layer from the token ids, and the V100 stage has no scheduler batch to read them from). The upstream stage PUTs a slot and
    writes the arrive flag (value = the slot's use); the stage's stream WAITs on it, LANDs (reads in place or copies), and CREDITs the consumed
    flag (in the UPSTREAM card's window -- the same direction rule as the exchange: the consumer writes the producer's credit)."""

    width: int
    depth: int = 2
    hc_row_bytes: int = 4 * 2560 * 2
    ple_row_bytes: int = 0
    ids_row_bytes: int = 4
    #: Fix A framing (formhp_pf2b_frame): a writer the receiver does not see in order (V100 -> 3080) frames the whole slot content
    #: [argument block | HC | ids] in 512-B tiles with a trailer each; the receiver verifies + re-reads
    framed: bool = False

    @property
    def payload_bytes(self) -> int:
        return ARG_BYTES + self.width * (self.hc_row_bytes + self.ple_row_bytes + self.ids_row_bytes)

    @property
    def flag_bytes(self) -> int:
        return _al(8 * self.depth)

    @property
    def slot_bytes(self) -> int:
        if self.framed:
            from .formhp_pf2b_frame import framed_bytes   # package-relative (host / planner side; see formhp_pf2b_order.host_send)

            return _al(framed_bytes(self.payload_bytes))
        return (_al(ARG_BYTES) + _al(self.width * self.hc_row_bytes) + _al(self.width * self.ple_row_bytes)
                + _al(self.width * self.ids_row_bytes))

    @property
    def required_bytes(self) -> int:
        return self.flag_bytes + self.depth * self.slot_bytes

    def arrive_flag(self, slot: int) -> int:
        return 4 * int(slot)

    def consumed_flag(self, slot: int) -> int:
        return 4 * self.depth + 4 * int(slot)

    def slot(self, k: int) -> int:
        return self.flag_bytes + int(k) * self.slot_bytes

    def arg_off(self, k: int) -> int:
        return self.slot(k)

    def hc_off(self, k: int) -> int:
        return self.slot(k) + _al(ARG_BYTES)

    def ple_off(self, k: int) -> int:
        return self.hc_off(k) + _al(self.width * self.hc_row_bytes)

    def ids_off(self, k: int) -> int:
        return self.ple_off(k) + _al(self.width * self.ple_row_bytes)

    def slot_of(self, seq: int) -> int:
        return int(seq) % self.depth

    def use_of(self, seq: int) -> int:
        return int(seq) // self.depth + 1


class StageLink(Protocol):
    """The narrow transport of a stage hand-off. The device form (S-E5's put ring + stream wait / write) and the CPU fake implement it; the
    program never names the transport."""

    def put_handoff(self, seq: int, arg: bytes, hc: Any, ple: Any = None) -> None: ...   # into the downstream inbox slot + arrive flag

    def await_handoff(self, seq: int) -> Tuple[bytes, Any, Any]: ...                    # the stream waits for the arrive flag (device form)

    def credit(self, seq: int) -> None: ...                                               # consumed flag into the upstream window


class FakeStageLink:
    """In-memory StageLink for tests: a slot ring of ``depth`` with arrive / consumed counters; a put into a slot whose previous use was not
    consumed raises (the credit rule), a wait on a use that never arrived raises (no blocking in a test)."""

    def __init__(self, layout: HandoffLayout):
        self.L = layout
        self.slots: Dict[int, Tuple[bytes, Any, Any]] = {}
        self.arrive = [0] * layout.depth
        self.consumed = [0] * layout.depth

    def put_handoff(self, seq: int, arg: bytes, hc: Any, ple: Any = None) -> None:
        k, u = self.L.slot_of(seq), self.L.use_of(seq)
        if self.consumed[k] < u - 1:
            raise RuntimeError(f"hand-off slot {k} use {u}: previous use {u - 1} not consumed (consumed={self.consumed[k]})")
        self.slots[k] = (arg, hc, ple)
        self.arrive[k] = u

    def await_handoff(self, seq: int) -> Tuple[bytes, Any, Any]:
        k, u = self.L.slot_of(seq), self.L.use_of(seq)
        if self.arrive[k] < u:
            raise RuntimeError(f"hand-off seq {seq}: slot {k} carries use {self.arrive[k]}, waiting for {u}")
        return self.slots[k]

    def credit(self, seq: int) -> None:
        k, u = self.L.slot_of(seq), self.L.use_of(seq)
        self.consumed[k] = max(self.consumed[k], u)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the program (S-E5 driver vocabulary + PF2b specialisations)
# ---------------------------------------------------------------------------------------------------------------------------------------------

DENSE, PUT, WAIT, LAND, ADD, CREDIT, KV_OUT, STATE_IN, STATE_OUT, EXPERTS = (
    "DENSE", "PUT", "WAIT", "LAND", "ADD", "CREDIT", "KV_OUT", "STATE_IN", "STATE_OUT", "EXPERTS")
#: streams of a card: the stage's compute stream, its copy queue (request puts, KV cells), its HAND-OFF stream (micro-batch hand-offs and GDN
#: state; its own stream so a hand-off that waits for the downstream credit never blocks the stage's own MoE puts -- the simulator found that
#: deadlock in the first draft), the host's landing stream (KV cells / state of the other stages).
#: The OWNER service is not a fixed op list: it answers the request PUTs addressed to the card in arrival order (wait-any over the senders).
COMPUTE, COPY, LANDING, HANDOFF = "compute", "copy", "landing", "handoff"
#: request row on the wire: h bf16 + top-k ids i32 + weights f32 (formhp_exchange req slot), partial row: bf16
REQ_ROW_BYTES = 2560 * 2 + 10 * 4 + 10 * 4
PART_ROW_BYTES = 2560 * 2
#: owners that get COMPACT rows (only rows with a hit on their experts): the V100 x4 seat (pfcollect 08.11.: 20.7 % of the rows)
COMPACT_ROW_FRAC = {"v100b": 0.21}


@dataclasses.dataclass(frozen=True)
class Op:
    kind: str
    card: str
    stream: str
    mb: int = -1
    layer: int = -1
    peer: str = ""                  # the other card (seat / sender / owner / next stage)
    flag: str = ""                  # WAIT: the flag waited on; PUT / CREDIT / KV_OUT: the flag written
    value: int = 0                  # WAIT: the value waited for (>=); PUT / CREDIT / KV_OUT: the value written
    credit_flag: str = ""           # PUT: the slot's consumed flag must be >= credit_value before the PUT may land (the slot's previous use)
    credit_value: int = 0
    nbytes: int = 0
    rows: int = 0
    ms: float = 0.0                 # compute duration (DENSE / EXPERTS), filled by the composer from the stage model
    after: str = ""                 # a PUT / KV_OUT: the compute op whose result it carries ("dense:<card>:<mb>:<layer>" /
    #                                 "add:<card>:<mb>:<layer>") -- on the device the put stream waits on that op's event


@dataclasses.dataclass
class Program:
    ops: Dict[Tuple[str, str], List[Op]]      # (card, stream) -> ops in issue order
    owner_requests: Dict[str, List[Op]]       # owner card -> the request PUTs addressed to it (answered wait-any, arrival order)
    stages: List[Tuple[str, int, int]]        # (card, l0, l1) of the live stages in order
    micro_batches: List[int]
    link_gbps: Dict[str, float]
    host: str

    def count(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for lst in self.ops.values():
            for o in lst:
                out[o.kind] = out.get(o.kind, 0) + 1
        out["OWNER_REQ"] = sum(len(v) for v in self.owner_requests.values())
        return out


def _f(*parts: Any) -> str:
    return ":".join(str(p) for p in parts)


def req_flag(sender: str, owner: str, k: int) -> str:
    return _f("req", sender, owner, k)


def reqcons_flag(sender: str, owner: str, k: int) -> str:
    return _f("reqcons", sender, owner, k)


def part_flag(sender: str, owner: str, k: int) -> str:
    return _f("part", sender, owner, k)


def partcons_flag(sender: str, owner: str, k: int) -> str:
    return _f("partcons", sender, owner, k)


def compose(stages: Sequence[Tuple[str, int, int]], mbs: Sequence[int], *, owners: Sequence[str], qsa: Sequence[bool], dense_ms,
            expert_ms, link_gbps: Mapping[str, float], depth: int = 2, handoff_depth: Optional[int] = None, in_flight: int = 2,
            hc_row_bytes: int = 4 * 2560 * 2, kv_cell_bytes: int = 1088, state_bytes: int = 3 * 1024 * 1024 + 61440, host: str = "5090",
            requests: int = 1, row_frac: Optional[Mapping[str, float]] = None, prefix_cells: int = 0) -> Program:
    """The episode program. ``stages`` = SEGMENTS (card, l0, l1) in layer order, contiguous, covering every layer; a card may own SEVERAL
    segments (a V100 holds the GDN runs between the QSA layers); ``mbs`` = micro-batch rows; ``owners`` = every expert-owner
    card; ``qsa[l]`` = layer l is QSA; ``dense_ms(card, layer, rows, mb_index)`` = a layer's dense on that card, ``expert_ms(card, rows)`` = the
    card's expert work for ``rows`` over ALL layers (an owner's share per window is 1 / layers of it).

    WORK ITEMS: one item per (segment s, micro-batch group g of ``in_flight``). A card runs its items in DIAGONAL order (g + s ascending, the
    older group first): item (s, g) is produced one step before (s + 1, g) needs it, so every hand-off ring holds about two groups
    (``handoff_depth`` default 2 x in_flight) even when the card is re-entered several segments later.
    Inside an item the compute stream runs the wavefront of its micro-batches (a, b): (a, l0), (b, l0), (a, l0 + 1), ...: before the first layer
    of a micro-batch WAIT + LAND + CREDIT its hand-off (segment s > 0); before DENSE(j, l) collect every pending window of j; DENSE(j, l); a
    non-host card's QSA layer sends its new cells to the host (KV_OUT; host landing stream per source card WAIT + LAND = scatter); PUT the rows to
    every foreign owner (credit-gated) + EXPERTS (the card's own share, inline); once ``in_flight`` windows are pending, collect the oldest
    (WAIT every owner's partial, ADD, CREDIT). After a micro-batch's last layer of the segment is collected, PUT its hand-off to segment s + 1
    on the card's hand-off stream (credit-gated). Non-host segments: STATE_IN (host PUT, first item WAITs) and STATE_OUT after the last item."""
    ops: Dict[Tuple[str, str], List[Op]] = {}
    reqs: Dict[str, List[Op]] = {o: [] for o in owners}
    n_layers = len(qsa)
    frac = dict(COMPACT_ROW_FRAC if row_frac is None else row_frac)
    segs = [(str(c), int(a), int(b)) for c, a, b in stages]
    hd = int(handoff_depth or 2 * max(1, in_flight))
    G = [list(range(g0, min(len(mbs), g0 + max(1, in_flight)))) for g0 in range(0, len(mbs), max(1, in_flight))]

    def add(o: Op) -> None:
        ops.setdefault((o.card, o.stream), []).append(o)

    wins: Dict[Tuple[str, str], int] = {}          # (sender, owner) -> windows so far (the exchange's slot ring), in the sender's issue order
    for s, (card, l0, l1) in enumerate(segs):
        if card != host:
            sb = state_bytes * max(1, requests) * sum(1 for l in range(l0, l1) if not qsa[l])
            add(Op(PUT, host, HANDOFF, mb=0, peer=card, flag=_f("state_in", s), value=1, nbytes=sb))
            na = sum(1 for l in range(l0, l1) if qsa[l])
            if prefix_cells > 0 and na > 0:
                # KV_IN (V1): the cached prefix's KV cells of the segment's QSA layers into the stage's mirror (they already live at home: no
                # write-back); the card waits only before its FIRST QSA layer, the GDN layers in front of it run
                add(Op(PUT, host, HANDOFF, mb=0, peer=card, flag=_f("kv_in", s), value=1, nbytes=int(prefix_cells) * kv_cell_bytes * na))

    def item(s: int, gi: int) -> None:
        card, l0, l1 = segs[s]
        group = G[gi]
        foreign = [o for o in owners if o != card]
        last = s == len(segs) - 1
        pending: List[Tuple[int, int, List[Tuple[str, int, int]]]] = []

        def collect(it: Tuple[int, int, List[Tuple[str, int, int]]]) -> None:
            j, l, seats = it
            for o, k, u in seats:
                add(Op(WAIT, card, COMPUTE, mb=j, layer=l, peer=o, flag=part_flag(card, o, k), value=u))
            add(Op(ADD, card, COMPUTE, mb=j, layer=l))
            for o, k, u in seats:
                add(Op(CREDIT, card, COMPUTE, mb=j, layer=l, peer=o, flag=partcons_flag(card, o, k), value=u))
            if l == l1 - 1 and not last:
                k, u = j % hd, j // hd + 1
                add(Op(PUT, card, HANDOFF, mb=j, peer=segs[s + 1][0], flag=_f("hand", s + 1, k), value=u, credit_flag=_f("handcons", s + 1, k),
                       credit_value=u - 1, nbytes=mbs[j] * (hc_row_bytes + 4) + ARG_BYTES, rows=mbs[j], after=_f("add", card, j, l)))

        if gi == 0 and card != host:
            add(Op(WAIT, card, COMPUTE, mb=0, layer=l0, peer=host, flag=_f("state_in", s), value=1))
        first_qsa = next((l for l in range(l0, l1) if qsa[l]), None)
        for l in range(l0, l1):
            if gi == 0 and card != host and prefix_cells > 0 and l == first_qsa:
                add(Op(WAIT, card, COMPUTE, mb=0, layer=l, peer=host, flag=_f("kv_in", s), value=1))
            for j in group:
                if l == l0 and s > 0:
                    k, u = j % hd, j // hd + 1
                    add(Op(WAIT, card, COMPUTE, mb=j, layer=l, peer=segs[s - 1][0], flag=_f("hand", s, k), value=u))
                    add(Op(LAND, card, COMPUTE, mb=j, layer=l))
                    add(Op(CREDIT, card, COMPUTE, mb=j, layer=l, peer=segs[s - 1][0], flag=_f("handcons", s, k), value=u))
                while any(p[0] == j for p in pending):
                    collect(pending.pop(next(i for i, p in enumerate(pending) if p[0] == j)))
                add(Op(DENSE, card, COMPUTE, mb=j, layer=l, rows=mbs[j], ms=float(dense_ms(card, l, mbs[j], j))))
                if card != host and qsa[l]:
                    add(Op(KV_OUT, card, COPY, mb=j, layer=l, peer=host, flag=_f("kv", card, j, l), value=1, nbytes=mbs[j] * kv_cell_bytes,
                           after=_f("dense", card, j, l)))
                    add(Op(WAIT, host, LANDING + ":" + card, mb=j, layer=l, peer=card, flag=_f("kv", card, j, l), value=1))
                    add(Op(LAND, host, LANDING + ":" + card, mb=j, layer=l))
                seats: List[Tuple[str, int, int]] = []
                for o in foreign:
                    i = wins.get((card, o), 0)
                    wins[(card, o)] = i + 1
                    k, u = i % depth, i // depth + 1
                    put = Op(PUT, card, COPY, mb=j, layer=l, peer=o, flag=req_flag(card, o, k), value=u, credit_flag=reqcons_flag(card, o, k),
                             credit_value=u - 1, nbytes=int(mbs[j] * REQ_ROW_BYTES * float(frac.get(o, 1.0))), rows=mbs[j],
                             after=_f("dense", card, j, l))
                    add(put)
                    reqs[o].append(put)
                    seats.append((o, k, u))
                add(Op(EXPERTS, card, COMPUTE, mb=j, layer=l, rows=mbs[j], ms=float(expert_ms(card, mbs[j])) / n_layers))
                pending.append((j, l, seats))
                if len(pending) >= max(1, in_flight):
                    collect(pending.pop(0))
        while pending:
            collect(pending.pop(0))
        if gi == len(G) - 1 and card != host:
            add(Op(PUT, card, HANDOFF, mb=len(mbs) - 1, peer=host, flag=_f("state_out", s), value=1,
                   nbytes=state_bytes * max(1, requests) * sum(1 for l in range(l0, l1) if not qsa[l]),
                   after=_f("add", card, len(mbs) - 1, l1 - 1)))
            add(Op(WAIT, host, LANDING + ":" + card, mb=len(mbs) - 1, peer=card, flag=_f("state_out", s), value=1))

    for card in dict.fromkeys(c for c, _a, _b in segs):
        mine = [s for s, (c, _a, _b) in enumerate(segs) if c == card]
        for s, gi in sorted(((s, gi) for s in mine for gi in range(len(G))), key=lambda x: (x[1] + x[0], -x[0])):
            item(s, gi)
    return Program(ops=ops, owner_requests=reqs, stages=list(segs), micro_batches=list(mbs), link_gbps=dict(link_gbps), host=host)


class ProgramViolation(AssertionError):
    pass


def check_program(prog: Program) -> Dict[str, int]:
    """The data dependencies, read off the program order alone (independent of time), per SEGMENT (a card may own several): on the owning card's
    compute stream DENSE(j, l) comes after the collect (ADD) of (j, l - 1) inside the segment and after the hand-off WAIT of (j, segment) at a
    segment's first layer; DENSE(j, l) comes after DENSE(j - 1, l) (KV / GDN state of layer l, FIFO); every layer of every micro-batch runs exactly
    once on the card of its segment; every request PUT is collected exactly once by its sender. Raises ProgramViolation naming the broken rule."""
    seg_of: Dict[int, Tuple[int, str, int, int]] = {}
    for si, (card, l0, l1) in enumerate(prog.stages):
        for l in range(l0, l1):
            seg_of[l] = (si, card, l0, l1)
    n_layers = max(l1 for _c, _l0, l1 in prog.stages)
    seen_dense: Dict[Tuple[int, int], str] = {}
    for card in dict.fromkeys(c for c, _a, _b in prog.stages):
        lst = prog.ops.get((card, COMPUTE), [])
        added: set = set()
        handed: set = set()
        dense_done: set = set()
        for op in lst:
            if op.kind == ADD:
                added.add((op.mb, op.layer))
            elif op.kind == WAIT and op.flag.startswith("hand:"):
                handed.add((op.mb, int(op.flag.split(":")[1])))
            elif op.kind == DENSE:
                j, l = op.mb, op.layer
                si, c, l0, _l1 = seg_of[l]
                if c != card:
                    raise ProgramViolation(f"{card}: DENSE(mb {j}, layer {l}) but layer {l} belongs to {c} (segment {si})")
                if l > l0 and (j, l - 1) not in added:
                    raise ProgramViolation(f"{card}: DENSE(mb {j}, layer {l}) before the collect of layer {l - 1}")
                if l == l0 and si > 0 and (j, si) not in handed:
                    raise ProgramViolation(f"{card}: DENSE(mb {j}, layer {l}) before its hand-off into segment {si} arrived")
                if j > 0 and (j - 1, l) not in dense_done:
                    raise ProgramViolation(f"{card}: DENSE(mb {j}, layer {l}) before DENSE(mb {j - 1}, layer {l}) (state FIFO)")
                if (j, l) in seen_dense:
                    raise ProgramViolation(f"layer {l} of mb {j} runs twice ({seen_dense[(j, l)]} and {card})")
                seen_dense[(j, l)] = card
                dense_done.add((j, l))
    for j in range(len(prog.micro_batches)):
        for l in range(n_layers):
            if (j, l) not in seen_dense:
                raise ProgramViolation(f"layer {l} of mb {j} never runs")
    waits: Dict[Tuple[str, int], int] = {}
    for (_card, _stream), lst in prog.ops.items():
        for op in lst:
            if op.kind == WAIT and op.flag.startswith("part:"):
                key = (op.flag, op.value)
                waits[key] = waits.get(key, 0) + 1
    for o, plist in prog.owner_requests.items():
        for req in plist:
            _, sdr, _o, k = req.flag.split(":")
            if waits.get((part_flag(sdr, o, int(k)), req.value), 0) != 1:
                raise ProgramViolation(f"request {req.flag}={req.value} (mb {req.mb}, layer {req.layer}) is not collected exactly once")
    return prog.count()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the simulator
# ---------------------------------------------------------------------------------------------------------------------------------------------


class ProgramDeadlock(RuntimeError):
    pass


@dataclasses.dataclass
class SimResult:
    makespan_ms: float
    busy_ms: Dict[str, float]
    copy_ms: Dict[str, float]
    ops_done: int
    owner_served: Dict[str, int]


def simulate(prog: Program, expert_ms, *, n_layers: Optional[int] = None, trace: Optional[List[Tuple[str, Any]]] = None) -> SimResult:
    """Execute ``prog`` (list scheduling, earliest start first): streams in issue order; WAIT until the flag holds the value; a credit-gated PUT
    until the slot's previous use is consumed; per card ONE compute resource (stage compute and owner service share the SMs), one put
    channel per (card, peer) at the slower of the two links and the card's egress lane at its own rate; the owner service answers the arrived requests addressed to it in arrival order, once the sender's partial slot is free, and
    consumes the request slot when it starts. Raises ProgramDeadlock naming every blocked stream head when nothing can progress."""
    L = int(n_layers or max(l1 for _c, _l0, l1 in prog.stages))
    flags: Dict[str, Tuple[int, float]] = {}
    pos = {key: 0 for key in prog.ops}
    st_t = {key: 0.0 for key in prog.ops}
    gpu: Dict[str, float] = {}
    cpy: Dict[str, float] = {}             # egress lane of a card (its own link rate)
    chan: Dict[Tuple[str, str], float] = {}  # one put stream per (card, peer) (formhp_worker_forward._put_stream_for), at the slower link
    own: Dict[str, float] = {}             # the owner service of a card (a HIGH-PRIORITY stream: its kernels take SMs at CTA granularity,
    #                                        so it does not wait for the card's running dense op -- it stretches it; serialized among itself)
    busy: Dict[str, float] = {}
    cms: Dict[str, float] = {}
    # per owner and sender a FIFO: one sender's requests arrive in its copy stream's order, so only each sender's oldest unanswered request
    # is a candidate (wait-any over the senders = the earliest of those heads)
    done_at: Dict[str, float] = {}         # "dense:<card>:<mb>:<layer>" / "add:..." -> end time (the events a put stream waits on)
    queue: Dict[str, Dict[str, collections.deque]] = {}
    for o, v in prog.owner_requests.items():
        per: Dict[str, collections.deque] = {}
        for req in v:
            per.setdefault(req.card, collections.deque()).append(req)
        queue[o] = per
    served = {o: 0 for o in queue}
    done = 0

    def fv(name: str) -> Tuple[int, float]:
        return flags.get(name, (0, 0.0))

    def setf(name: str, v: int, t: float) -> None:
        if v > fv(name)[0]:
            flags[name] = (v, t)

    def link(a: str, b: str) -> float:
        return max(1e-3, min(prog.link_gbps.get(a, 20.0), prog.link_gbps.get(b, 20.0)))

    def ready(key: Tuple[str, str], op: Op) -> Optional[float]:
        t = st_t[key]
        if op.kind == WAIT:
            v, ft = fv(op.flag)
            return None if v < op.value else max(t, ft)
        if op.kind in (PUT, KV_OUT):
            if op.after:
                if op.after not in done_at:
                    return None
                t = max(t, done_at[op.after])
            if op.credit_flag and op.credit_value > 0:
                v, ft = fv(op.credit_flag)
                if v < op.credit_value:
                    return None
                t = max(t, ft)
            return max(t, cpy.get(op.card, 0.0), chan.get((op.card, op.peer), 0.0))
        if op.kind in (DENSE, EXPERTS, ADD, LAND):
            return max(t, gpu.get(op.card, 0.0))
        return t

    while True:
        best = None
        for key, lst in prog.ops.items():
            if pos[key] < len(lst):
                rt = ready(key, lst[pos[key]])
                if rt is not None and (best is None or rt < best[0]):
                    best = (rt, 0, key)
        for o, per in queue.items():
            # arrival order: the earliest-arrived sender head whose partial slot is free
            cand = None
            for dq in per.values():
                if not dq:
                    continue
                req = dq[0]
                v, ft = fv(req.flag)
                if v < req.value:
                    continue
                _, s, _o, k = req.flag.split(":")
                pv, pt = fv(partcons_flag(s, o, int(k)))
                if pv < req.value - 1:
                    continue
                t = max(ft, pt if req.value > 1 else 0.0, own.get(o, 0.0))
                if cand is None or t < cand[0]:
                    cand = (t, req)
            if cand is not None and (best is None or cand[0] < best[0]):
                best = (cand[0], 1, (o, cand[1]))
        if best is None:
            if all(pos[k] >= len(v) for k, v in prog.ops.items()) and not any(dq for per in queue.values() for dq in per.values()):
                break
            heads = []
            for k, lst in prog.ops.items():
                if pos[k] < len(lst):
                    op = lst[pos[k]]
                    heads.append(f"{k[0]}/{k[1]} {op.kind} mb={op.mb} l={op.layer} {op.flag or ''}>={op.value} credit {op.credit_flag}>={op.credit_value}")
            heads += [f"owner {o}: {sum(len(dq) for dq in per.values())} unanswered" for o, per in queue.items()
                      if any(per.values())]
            raise ProgramDeadlock(f"no progress after {done} ops; blocked: " + "; ".join(heads[:16]))
        t, kind, arg = best
        if kind == 1:
            o, req = arg
            _, s, _o, k = req.flag.split(":")
            setf(reqcons_flag(s, o, int(k)), req.value, t)          # the request slot is consumed when the owner starts
            dur = float(expert_ms(o, req.rows)) / L
            end = t + dur
            own[o] = end
            # SM sharing: the card's compute stream is pushed back by the owner work it shares the SMs with
            gpu[o] = (max(gpu.get(o, 0.0), t) + dur) if gpu.get(o, 0.0) > t else gpu.get(o, 0.0)
            busy[o] = busy.get(o, 0.0) + dur
            pb = req.nbytes * PART_ROW_BYTES / REQ_ROW_BYTES   # the partial covers the rows the request carried (compact or full)
            c0 = max(end, cpy.get(o, 0.0), chan.get((o, s), 0.0))
            c1 = c0 + pb / (link(o, s) * 1e9) * 1e3
            cpy[o] = c0 + pb / (prog.link_gbps.get(o, 20.0) * 1e9) * 1e3
            chan[(o, s)] = c1
            cms[o] = cms.get(o, 0.0) + (c1 - c0)
            setf(part_flag(s, o, int(k)), req.value, c1)
            queue[o][s].popleft()
            served[o] += 1
            if trace is not None:   # the execution order = a valid topological order of every op (DeviceDriver enqueues in it)
                trace.append(("owner", (o, req)))
            continue
        key = arg
        op = prog.ops[key][pos[key]]
        if op.kind in (DENSE, EXPERTS, ADD, LAND):
            end = t + float(op.ms)
            gpu[op.card] = end
            busy[op.card] = busy.get(op.card, 0.0) + float(op.ms)
            if op.kind in (DENSE, ADD):
                done_at[_f("dense" if op.kind == DENSE else "add", op.card, op.mb, op.layer)] = end
        elif op.kind in (PUT, KV_OUT):
            end = t + op.nbytes / (link(op.card, op.peer) * 1e9) * 1e3
            cpy[op.card] = t + op.nbytes / (prog.link_gbps.get(op.card, 20.0) * 1e9) * 1e3
            chan[(op.card, op.peer)] = end
            cms[op.card] = cms.get(op.card, 0.0) + (end - t)
            setf(op.flag, op.value, end)
        elif op.kind == CREDIT:
            end = t
            setf(op.flag, op.value, end)
        else:
            end = t
        st_t[key] = end
        pos[key] += 1
        done += 1
        if trace is not None:
            trace.append(("op", op))
    span = max(list(st_t.values()) + list(gpu.values()) + list(cpy.values()) + list(chan.values()) + list(own.values()) + [0.0])
    return SimResult(makespan_ms=span, busy_ms=busy, copy_ms=cms, ops_done=done, owner_served=served)


def from_plan(plan: Any, rows: Optional[Sequence[int]] = None, *, rs: Optional[Mapping[str, Any]] = None, prefix0: int = 0,
              owners: Optional[Sequence[str]] = None, in_flight: int = 2) -> Tuple[Program, Any]:
    """The program of a ``formhp_pf2b_stages.StagePlan`` (its live stages and width; ``rows`` = the episode's passes, cut per pass like the
    planner) with the planner's rates; returns (program, expert_ms) so ``simulate`` uses the same owner rates."""
    from . import formhp_pf2b_stages as S   # package-relative (host / planner side)

    rs = dict(rs or S.rates())
    fam = S.families()
    stages = [(s.card, s.l0, s.l1) for s in plan.stages if s.layers > 0]
    mbs = S.micro_batches(list(rows or [plan.tokens]), plan.width) if plan.width > 0 else []
    pref = [prefix0]
    for m in mbs[:-1]:
        pref.append(pref[-1] + m)
    # The OWNER vocabulary of the program = the cards THAT PLAN actually holds stages on (decision 11.11.: the form's
    # cards, one stage per card), not the whole five-card list a full rates() would suggest. The owner service fans out
    # over exactly these cards, so the counts (OWNER_REQ per layer = len(cards) - 1) and the drvprog streams follow the
    # INPUT form. Without plan stages fall back to the rates' cards, as before.
    plan_cards = {c for c, _l0, _l1 in stages}
    owners = list(owners or [c for c in S.OWNERS if c in rs and (not plan_cards or c in plan_cards)])

    def dense_ms(card: str, layer: int, rows: int, j: int) -> float:
        return rs[card].layer_ms(fam[layer], rows, pref[j])

    def expert_ms(card: str, rows: int) -> float:
        return rs[card].moe_ms_per_row * float(rows)

    prog = compose(stages, mbs, owners=owners, qsa=fam, dense_ms=dense_ms, expert_ms=expert_ms,
                   link_gbps={c: rs[c].link_gbps for c in owners}, in_flight=in_flight, prefix_cells=int(prefix0))
    return prog, expert_ms


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the shared driver's op type (S-E5 formhp_drvprog): one vocabulary for the wavefront and the stages
# ---------------------------------------------------------------------------------------------------------------------------------------------

#: formhp-pf2b-world-1121:
#: the cards of the Form are READ from the launch's own description, not written here. One source for every PF2b table
#: (RANKS here, the card tuples of formhp_pf2b_stages, the V100 board ranks of formhp_v100_peer).
WORLD_PEERS_ENV = "FLLIPER_FORMHP_PEER_CARDS"     # one ';'-separated entry per partner seat in rank order: ``name=..,kernel=..,...`` (formhp_topology.parse_peer_cards)
WORLD_HOST_ENV = "FLLIPER_FORMHP_HOST_CARD"       # the host card's name (rank 0); unset: "5090"
#: the world of a process without a description (unit tests, a tool): the five cards the tables were written for on 08.11.
WORLD_DEFAULT = (("5090", False), ("3080a", False), ("3080b", False), ("v100a", True), ("v100b", True))


def world_from_env(env: Optional[Mapping[str, str]] = None) -> Tuple[Tuple[str, bool], ...]:
    """``((name, external), ...)`` in RANK order: the host first, then one card per partner seat of ``FLLIPER_FORMHP_PEER_CARDS``. ``external`` = the card computes
    with its own kernel behind the second driver (``kernel=sm70...``: a V100 -- BAR1 hand-offs, 1Cat stage compute); every other card is a CUDA card of the TP family.
    A description that does not NAME every seat uniquely (or none at all) answers :data:`WORLD_DEFAULT` -- a table keyed by names cannot be built from seats nobody
    named, and guessing names would silently shift ranks. Pure (``os`` only: this module is imported by the lean V100 hull, it pulls in nothing else); the env is the
    same in every rank of a boot, so every rank derives the same world."""
    import os

    e = os.environ if env is None else env
    raw = str(e.get(WORLD_PEERS_ENV, "") or "").strip()
    host = str(e.get(WORLD_HOST_ENV, "") or "").strip() or WORLD_DEFAULT[0][0]
    if not raw:
        return WORLD_DEFAULT
    out: List[Tuple[str, bool]] = [(host, False)]
    for item in raw.split(";"):
        kv = dict((k.strip(), v.strip()) for k, v in (p.split("=", 1) for p in item.split(",") if "=" in p))
        name = kv.get("name", "")
        if not name or any(name == n for n, _x in out):
            return WORLD_DEFAULT
        out.append((name, kv.get("kernel", "").lower().startswith("sm70")))
    return tuple(out)


WORLD = world_from_env()
#: card names -> ranks of the Form B (rank 0 the host, then the partner seats in the order the launch describes them; today: 5090, 3080a, 3080b, v100a, v100b)
RANKS = {name: rank for rank, (name, _ext) in enumerate(WORLD)}
#: the world's EXTERNAL cards (the V100s: own kernel behind the second driver) and its CUDA partners (the TP peers that can swap experts with the host over P2P), each
#: in rank order -- the membership tests the PF2b modules spelled ``startswith("v100")`` / ``("3080a", "3080b")``
EXTERNAL_CARDS = tuple(name for name, ext in WORLD if ext)
PARTNER_CARDS = tuple(name for rank, (name, ext) in enumerate(WORLD) if rank > 0 and not ext)


def is_external(card: Any) -> bool:
    """Is ``card`` one of the world's external cards (a V100)? By the launch's description, never by the spelling of its name."""
    return str(card) in EXTERNAL_CARDS
#: the regions of the shared Addr (formhp_drvprog, S-E5 7240d8b09): a request slot, a partial in the sender's inbox, a stage hand-off, a KV
#: landing buffer, a GDN state block -- the same (sender, owner, slot) in two regions are two words. A hand-off slot is 64 x segment + ring
#: slot (a card pair can meet at several segment boundaries), a state slot is the segment.


def hand_slot(segment: int, k: int) -> int:
    return 64 * int(segment) + int(k)


def to_drvprog(prog: Program, ranks: Optional[Mapping[str, int]] = None) -> Dict[int, List[Any]]:
    """``prog`` in the shared op type of the driver (``formhp_drvprog.Op``), per card (rank) in issue order over its streams; the owner
    service is written in the request order per sender (the device form answers wait-any, the static check is order-agnostic). Mapping:
    request = PUT Addr(sender, owner, k, "req") seq u; partial = PUT Addr(owner, sender, k, "part") seq u by the owner, the sender WAITs /
    ADDs / CREDITs it; the owner WAITs the request, runs EXPERTS, PUTs the partial and CREDITs the request slot; hand-off = HANDOFF(cross)
    Addr(stage, next, 64 x segment + k, "hand"), the next stage WAIT + LAND(handoff_in) + CREDIT; KV_OUT = Addr(stage, host, 0, "kv") with a
    running seq, host WAIT + LAND(scatter_kv); STATE_IN / STATE_OUT = Addr(host, stage, segment, "state") / Addr(stage, host, segment, "state"),
    WAIT + LAND(state_block) without credit."""
    from . import formhp_drvprog as D   # package-relative (host / planner side)

    R = dict(RANKS if ranks is None else ranks)
    host = R[prog.host]
    out: Dict[int, List[Any]] = {}
    segs = prog.stages
    stage_of = {c: i for i, (c, _a, _b) in reversed(list(enumerate(segs)))}   # a card's first segment (the op's ``stage`` field)
    kv_seq: Dict[str, int] = {}
    kv_land_seq: Dict[str, int] = {}

    def emit(card: str, op: Any) -> None:
        out.setdefault(R[card], []).append(op)

    def lay(l: int) -> Tuple[int, int]:
        return (int(l), int(l) + 1)

    for (card, stream), lst in prog.ops.items():
        pend_seats: Dict[Tuple[int, int], List[Tuple[str, int, int]]] = {}
        for op in lst:
            c, st = R[card], stream
            sg = stage_of.get(card, 0)
            if op.kind == DENSE:
                emit(card, D.Op(D.OpKind.DENSE, c, st, rng=op.mb, stage=sg, layers=lay(op.layer), rows=op.rows))
            elif op.kind == EXPERTS:
                emit(card, D.Op(D.OpKind.EXPERTS, c, st, rng=op.mb, stage=sg, layers=lay(op.layer), rows=op.rows))
            elif op.kind == PUT and op.flag.startswith("req:"):
                _, s, o, k = op.flag.split(":")
                emit(card, D.Op(D.OpKind.PUT, c, "put", addr=D.Addr(R[s], R[o], int(k), "req"), seq=op.value, rng=op.mb, stage=sg, layers=lay(op.layer),
                                rows=op.rows))
            elif op.kind == WAIT and op.flag.startswith("part:"):
                _, s, o, k = op.flag.split(":")
                pend_seats.setdefault((op.mb, op.layer), []).append((o, int(k), op.value))
                emit(card, D.Op(D.OpKind.WAIT, c, st, addr=D.Addr(R[o], R[s], int(k), "part"), seq=op.value, rng=op.mb, stage=sg,
                                layers=lay(op.layer)))
            elif op.kind == ADD:
                for o, k, u in pend_seats.pop((op.mb, op.layer), []):
                    emit(card, D.Op(D.OpKind.ADD, c, st, addr=D.Addr(R[o], c, k, "part"), seq=u, rng=op.mb, stage=sg, layers=lay(op.layer)))
            elif op.kind == CREDIT and op.flag.startswith("partcons:"):
                _, s, o, k = op.flag.split(":")
                emit(card, D.Op(D.OpKind.CREDIT, c, st, addr=D.Addr(R[o], R[s], int(k), "part"), seq=op.value, rng=op.mb, stage=sg,
                                layers=lay(op.layer)))
            elif op.kind == PUT and op.flag.startswith("hand:"):
                _, sn, k = op.flag.split(":")
                sn = int(sn)
                emit(card, D.Op(D.OpKind.HANDOFF, c, st, addr=D.Addr(c, R[segs[sn][0]], hand_slot(sn, int(k)), "hand"), seq=op.value, rng=op.mb,
                                stage=sn - 1, rows=op.rows, cross=True))
            elif op.kind == WAIT and op.flag.startswith("hand:"):
                _, sn, k = op.flag.split(":")
                sn = int(sn)
                a = D.Addr(R[segs[sn - 1][0]], c, hand_slot(sn, int(k)), "hand")
                emit(card, D.Op(D.OpKind.WAIT, c, st, addr=a, seq=op.value, rng=op.mb, stage=sn))
                emit(card, D.Op(D.OpKind.LAND, c, st, addr=a, seq=op.value, rng=op.mb, stage=sn, payload="handoff_in"))
            elif op.kind == CREDIT and op.flag.startswith("handcons:"):
                _, sn, k = op.flag.split(":")
                sn = int(sn)
                emit(card, D.Op(D.OpKind.CREDIT, c, st, addr=D.Addr(R[segs[sn - 1][0]], c, hand_slot(sn, int(k)), "hand"), seq=op.value, rng=op.mb,
                                stage=sn))
            elif op.kind == LAND:
                pass   # hand-off LAND is emitted with its WAIT; the host's KV / state LAND with theirs
            elif op.kind == KV_OUT:
                n = kv_seq.get(card, 0) + 1
                kv_seq[card] = n
                emit(card, D.Op(D.OpKind.KV_OUT, c, st, addr=D.Addr(c, host, 0, "kv"), seq=n, rng=op.mb, stage=sg, layers=lay(op.layer),
                                rows=op.rows))
            elif op.kind == WAIT and op.flag.startswith("kv:"):
                _, src, _j, _l = op.flag.split(":")
                n = kv_land_seq.get(src, 0) + 1
                kv_land_seq[src] = n
                a = D.Addr(R[src], host, 0, "kv")
                emit(card, D.Op(D.OpKind.WAIT, c, st, addr=a, seq=n, rng=op.mb, layers=lay(op.layer)))
                emit(card, D.Op(D.OpKind.LAND, c, st, addr=a, seq=n, rng=op.mb, layers=lay(op.layer), payload="scatter_kv", credit=False))
            elif op.kind == PUT and op.flag.startswith("state_in:"):
                sn = int(op.flag.split(":")[1])
                emit(card, D.Op(D.OpKind.STATE_IN, c, st, addr=D.Addr(c, R[segs[sn][0]], sn, "state"), seq=1, stage=sn))
            elif op.kind == WAIT and op.flag.startswith("state_in:"):
                sn = int(op.flag.split(":")[1])
                a = D.Addr(host, c, sn, "state")
                emit(card, D.Op(D.OpKind.WAIT, c, st, addr=a, seq=1, stage=sn))
                emit(card, D.Op(D.OpKind.LAND, c, st, addr=a, seq=1, stage=sn, payload="state_block", credit=False))
            elif op.kind == PUT and op.flag.startswith("kv_in:"):
                sn = int(op.flag.split(":")[1])
                emit(card, D.Op(D.OpKind.STATE_IN, c, st, addr=D.Addr(c, R[segs[sn][0]], 64 + sn, "state"), seq=1, stage=sn))
            elif op.kind == WAIT and op.flag.startswith("kv_in:"):
                sn = int(op.flag.split(":")[1])
                a = D.Addr(host, c, 64 + sn, "state")
                emit(card, D.Op(D.OpKind.WAIT, c, st, addr=a, seq=1, stage=sn))
                emit(card, D.Op(D.OpKind.LAND, c, st, addr=a, seq=1, stage=sn, payload="scatter_prefix_kv", credit=False))
            elif op.kind == PUT and op.flag.startswith("state_out:"):
                sn = int(op.flag.split(":")[1])
                emit(card, D.Op(D.OpKind.STATE_OUT, c, st, addr=D.Addr(c, host, sn, "state"), seq=1, rng=op.mb, stage=sn))
            elif op.kind == WAIT and op.flag.startswith("state_out:"):
                sn = int(op.flag.split(":")[1])
                src = segs[sn][0]
                a = D.Addr(R[src], host, sn, "state")
                emit(card, D.Op(D.OpKind.WAIT, c, st, addr=a, seq=1))
                emit(card, D.Op(D.OpKind.LAND, c, st, addr=a, seq=1, payload="state_block", credit=False))
            else:
                raise ValueError(f"to_drvprog: no mapping for {op.kind} {op.flag!r} on {card}/{stream}")
    for o, plist in prog.owner_requests.items():
        oc = R[o]
        for req in plist:
            _, s, _o, k = req.flag.split(":")
            a_req, a_part = D.Addr(R[s], oc, int(k), "req"), D.Addr(oc, R[s], int(k), "part")
            emit(o, D.Op(D.OpKind.WAIT, oc, "owner", addr=a_req, seq=req.value, rng=req.mb, layers=lay(req.layer)))
            emit(o, D.Op(D.OpKind.EXPERTS, oc, "owner", rng=req.mb, layers=lay(req.layer), rows=req.rows))
            emit(o, D.Op(D.OpKind.CREDIT, oc, "owner", addr=a_req, seq=req.value, rng=req.mb, layers=lay(req.layer)))
            emit(o, D.Op(D.OpKind.PUT, oc, "owner", addr=a_part, seq=req.value, rng=req.mb, layers=lay(req.layer), rows=req.rows))
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the KV / STATE write-back PAYLOAD on the wire (formhp-pf2b-qsarunner-1109): ONE definition for the host
# (formhp_pf2b_exec, formhp_pf2b_stagesvc) and the V100 stage compute part (formhp_pf2b_compute_1cat imports THIS file). Stdlib only: no torch
# here -- the tensors are the caller's, this reads only their ``.shape`` / ``.dtype``.
# ---------------------------------------------------------------------------------------------------------------------------------------------

#: payload keys. Re-stated here (a test pins them to ``p_layer_split.WB_K / WB_V / WB_SSM`` and ``formhp_pf2b_pools.WB_QK / WB_QS``): this module imports nothing
WB_K = "swing_k:"
WB_V = "swing_v:"
WB_SSM = "swing_ssm:"
WB_QK = "pf2b_qsa_ck:"
WB_QS = "pf2b_qsa_ks:"


def payload_spec(attn: Sequence[int], gdn: Sequence[int], kv_of: Callable[[int], Tuple[Any, Any]],
                 state_of: Callable[[int], Sequence[Any]], n_loc: int, n_state: int, *, gdn_wb: bool,
                 qsa_ck: Optional[Callable[[int], Any]] = None, n_ck: int = 0,
                 qsa_ks: Optional[Callable[[int], Any]] = None, n_ks: int = 0) -> List[Tuple[str, Tuple[int, ...], Any]]:
    """(key, shape, dtype) of a write-back payload (p_layer_split.writeback_payload + formhp_pf2b_pools QSA keys) in the wire order (sorted
    keys) -- from the pools' row shapes, without gathering anything. ``qsa_ks`` / ``n_ks`` (review P8,
    6a): the KEY-STATE RING rows of the open end group, key ``pf2b_qsa_ks:<l>`` ``(n_ks,) + ring row`` (sorted between ``pf2b_qsa_ck:`` and
    ``swing_k``)."""
    out: List[Tuple[str, Tuple[int, ...], Any]] = []
    for l in attn:
        k, v = kv_of(l)
        out.append((f"{WB_K}{l}", (int(n_loc),) + tuple(k.shape[1:]), k.dtype))
        out.append((f"{WB_V}{l}", (int(n_loc),) + tuple(v.shape[1:]), v.dtype))
        if qsa_ck is not None and n_ck:
            c = qsa_ck(l)
            out.append((f"{WB_QK}{l}", (int(n_ck),) + tuple(c.shape[1:]), c.dtype))
        if qsa_ks is not None and n_ks:
            r = qsa_ks(l)
            out.append((f"{WB_QS}{l}", (int(n_ks),) + tuple(r.shape[1:]), r.dtype))
    if gdn_wb:
        for l in gdn:
            for i, buf in enumerate(state_of(l)):
                out.append((f"{WB_SSM}{l}.{i}", (int(n_state),) + tuple(buf.shape[1:]), buf.dtype))
    return sorted(out, key=lambda t: t[0])


def ks_tail_positions(segs: Sequence[Any], ratio: int) -> List[Tuple[int, int]]:
    """Review P8: the positions of the OPEN END GROUP of every segment of a block -- ``[end - end % R, end)`` with ``end = pos0 + length`` -- as
    ``(request ordinal, position)`` in segment order. ``n_ks`` of the block = the length of this list (``sum(end % R)``); a segment that ends on
    the raster contributes nothing. The raw index keys of these positions are what the host's pending ring needs for the first group a DECODE
    closes (``qsa_indexer`` closes it from the ring); the compressed key ``ck`` exists only for groups the block completed."""
    if not ratio:
        return []
    out: List[Tuple[int, int]] = []
    for sg in segs:
        if int(sg.req) < 0:        # pf2b-prefill-pf2b-1111 part 4c: the padding scratch segment has no home ring -- no tail goes home
            continue
        end = int(sg.pos0) + int(sg.length)
        rem = end % int(ratio)
        out.extend((int(sg.req), p) for p in range(end - rem, end))
    return out


def ck_group_starts(positions: Sequence[int], ratio: int) -> List[int]:
    """formhp-pf2b-qsarunner-1109 (ONE code): the INDICES (into ``positions``) of the tokens that START a compressed-key group -- position % ratio == 0
    (the QSA compressed key ``ck`` of a group lives at the slot of its first token: ``slot // ratio``, ``tail_handoff.group_slots``). Empty for ratio 0.
    The host (``formhp_pf2b_exec.ck_locs`` gathers the slots with it) and the V100 stage (its image cells) use THIS list."""
    if not ratio:
        return []
    r = int(ratio)
    return [i for i, p in enumerate(positions) if int(p) % r == 0]


def ck_cells(locs: Sequence[int], positions: Sequence[int], ratio: int) -> List[int]:
    """The compressed-key slots of a block's tokens as plain ints: ``locs[i] // ratio`` for every group start (same cells as ``formhp_pf2b_exec.ck_locs``)."""
    return [int(locs[i]) // int(ratio) for i in ck_group_starts(positions, ratio)]

