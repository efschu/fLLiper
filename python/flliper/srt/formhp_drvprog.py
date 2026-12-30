# SPDX-License-Identifier: Apache-2.0
"""formhp-se5-1108: the ONE op vocabulary of the prefill driver program -- shared by S-E5 (today's wavefront: one stage, K token ranges)
and PF2b (the stage pipeline over the cards, formhp_pf2b_program.py). Agreed with the PF2b seat 08.11. (no second driver): a program is,
per card, an ordered list of :class:`Op`; the wavefront is the special case of one stage.

Pure data (no torch, no CUDA): the program builders and the CPU simulator (PF2b) produce / check these; the device side executes them
through the shared device-ordered hand-over (formhp_devorder.DevOrderChain on top of formhp_pfcpp.stream_wait_u32 / stream_write_u32).

Addressing: every exchange op carries :class:`Addr` = (sender, owner, slot) and a sequence number ``seq`` per (sender, slot) -- pipeline
windows do not arrive in layer order (PF2b), so the word a WAIT expects is the sender's sequence, not (round, layer, chunk). With one
sender this is byte-identical to today's geometry (formhp_exchange MultiSenderGeometry, PF2b S1b).

Ops (kind -- meaning -- the fields it uses):
  DENSE      the dense / attention part of ``layers`` for ``rng`` (a token range / micro-batch) on ``card``
  PUT        rows (or a payload) of ``rng`` into the owner's request slot ``addr``, flag = ``seq`` (formhp_pf_put / the C++ put ring, PF1)
  WAIT       the stream waits until the word of ``addr`` is not older than ``seq`` (stream_wait_u32; never the thread)
  WAIT_ANY   an owner service waits for the first of up to 8 sender words (formhp_pfcpp.wait_any_u32 on its own thread / stream)
  LAND       the landed payload of ``addr`` moves where it belongs (inbox -> device, scatter of KV cells, a state block): ``payload`` names
             the callback
  ADD        the landed partial of ``addr`` is added into the window's accumulator of ``rng``
  CREDIT     the slot ``addr`` is handed back: the consumed word = ``seq`` written on the stream (stream_write_u32)
  HANDOFF    the next range / stage may go on: within a process an event (``cross=False``), across processes a PUT of the HC stream +
             argument block into the next stage's hand-off slot (``cross=True``), which the next stage takes with WAIT + LAND + CREDIT
  KV_OUT     the new KV cells of a QSA layer of a non-5090 stage: PUT into the 5090's landing buffer; the 5090 does WAIT + LAND(scatter)
  STATE_IN / STATE_OUT   a GDN state block at an episode's start / end: PUT + WAIT / LAND, no credit
  EXPERTS    expert compute of ``rng`` / ``layers`` on ``card``: a stage's OWN experts of its layer inline on its compute stream (like
             host_tier today), or the owner service's answer to one request (formhp-pf2b-runner-1108: without it a program has no MoE work)
"""

from __future__ import annotations

import dataclasses
import enum
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = ["OpKind", "Addr", "Op", "EXCHANGE_KINDS", "check_program", "ProgramError", "op_to_dict", "op_from_dict", "REGIONS"]


class OpKind(str, enum.Enum):
    DENSE = "DENSE"
    PUT = "PUT"
    WAIT = "WAIT"
    WAIT_ANY = "WAIT_ANY"
    LAND = "LAND"
    ADD = "ADD"
    CREDIT = "CREDIT"
    HANDOFF = "HANDOFF"
    KV_OUT = "KV_OUT"
    STATE_IN = "STATE_IN"
    STATE_OUT = "STATE_OUT"
    EXPERTS = "EXPERTS"


#: the kinds that address a slot of an exchange window
EXCHANGE_KINDS = frozenset({OpKind.PUT, OpKind.WAIT, OpKind.LAND, OpKind.ADD, OpKind.CREDIT, OpKind.KV_OUT, OpKind.STATE_IN,
                            OpKind.STATE_OUT})


@dataclasses.dataclass(frozen=True)
class Addr:
    """One slot of an owner's window as seen by one sender (sender == owner for a card's own inbox)."""
    sender: int
    owner: int
    slot: int
    #: which region of the owner's window (PF2b 08.11.): "req" (a request slot), "part" (a partial in the sender's inbox), "hand" (a stage
    #: hand-off slot), "kv" (a KV landing buffer), "state" (a GDN state block) -- the same (sender, owner, slot) in two regions are two words
    region: str = "req"

    def __post_init__(self) -> None:
        if self.region not in REGIONS:
            raise ValueError(f"Addr region {self.region!r} (one of {REGIONS})")

    def key(self) -> Tuple[int, int, int, str]:
        return (self.sender, self.owner, self.slot, self.region)


@dataclasses.dataclass(frozen=True)
class Op:
    kind: OpKind
    card: int                                  # the card (rank / seat) that executes the op
    stream: str = "compute"                    # the executing stream's role on that card ("compute", "inbox", "put", "owner", ...)
    addr: Optional[Addr] = None                # exchange ops
    seq: int = 0                               # the sequence number per (sender, slot) the op writes / waits for
    rng: int = 0                               # token range (wavefront) / micro-batch (PF2b)
    stage: int = 0                             # PF2b stage; the wavefront has one (0)
    layers: Tuple[int, int] = (0, 0)           # [first, last) layers of a DENSE; (l, l + 1) for an exchange op of layer l
    rows: int = 0
    credit: bool = True                        # LAND / ADD followed by a CREDIT (False: STATE_* / a hand-off without one)
    cross: bool = False                        # HANDOFF across processes (a PUT of the HC stream + argument block)
    payload: str = ""                          # LAND: the callback's name (inbox_to_device, scatter_kv, state_block, ...)
    words: Tuple[Addr, ...] = ()               # WAIT_ANY: the sender words (<= 8)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, OpKind):
            object.__setattr__(self, "kind", OpKind(self.kind))
        if self.kind in EXCHANGE_KINDS and self.addr is None:
            raise ValueError(f"{self.kind.value} needs an addr")
        if self.kind is OpKind.WAIT_ANY and not (1 <= len(self.words) <= 8):
            raise ValueError(f"WAIT_ANY over {len(self.words)} words (1..8)")
        if self.kind in (OpKind.DENSE, OpKind.EXPERTS) and not (self.layers[1] > self.layers[0] >= 0):
            raise ValueError(f"{self.kind.value} over layers {self.layers}")


class ProgramError(ValueError):
    pass


REGIONS = ("req", "part", "hand", "kv", "state")


def op_to_dict(op: "Op") -> Dict[str, object]:
    """Plain data (JSON-able): the form a peer without a flliper import (the V100 peer, python -I) reads -- kind as its name, addr as a list
    [sender, owner, slot, region], words as a list of such lists. Fields at their defaults are left out."""
    d: Dict[str, object] = {"kind": op.kind.value, "card": op.card}
    dflt = Op(OpKind.HANDOFF, 0)
    for f in dataclasses.fields(Op):
        if f.name in ("kind", "card"):
            continue
        v = getattr(op, f.name)
        if f.name == "addr":
            if v is not None:
                d["addr"] = [v.sender, v.owner, v.slot, v.region]
        elif f.name == "words":
            if v:
                d["words"] = [[a.sender, a.owner, a.slot, a.region] for a in v]
        elif f.name == "layers":
            if tuple(v) != dflt.layers:
                d["layers"] = list(v)
        elif v != getattr(dflt, f.name):
            d[f.name] = v
    return d


def op_from_dict(d: Dict[str, object]) -> "Op":
    """The inverse of :func:`op_to_dict` (round trip exact)."""
    kw = dict(d)
    kind = OpKind(kw.pop("kind"))
    card = int(kw.pop("card"))
    if "addr" in kw:
        a = kw.pop("addr")
        kw["addr"] = Addr(int(a[0]), int(a[1]), int(a[2]), str(a[3]) if len(a) > 3 else "req")
    if "words" in kw:
        kw["words"] = tuple(Addr(int(a[0]), int(a[1]), int(a[2]), str(a[3]) if len(a) > 3 else "req") for a in kw.pop("words"))
    if "layers" in kw:
        kw["layers"] = tuple(int(x) for x in kw.pop("layers"))
    return Op(kind, card, **kw)


def check_program(ops_by_card: Dict[int, Sequence[Op]]) -> List[str]:
    """Static checks every program must pass before it runs (the PF2b simulator adds the dynamic deadlock check):
    1. per (sender, owner, slot) the sequence numbers a sender PUTs rise by exactly 1;
    2. every WAIT of the owner names a (sender, slot, seq) some card PUTs (a wait nobody can satisfy hangs a stream);
    3. a CREDIT exists for every LAND / ADD with ``credit`` (a slot never handed back stalls the sender);
    4. on one card and stream, a WAIT never precedes the PUT on the same stream that satisfies it (self-deadlock of a stream).
    Returns the list of findings (empty = ok); :func:`ProgramError` is for callers that want to raise."""
    out: List[str] = []
    puts: Dict[Tuple[int, int, int], List[int]] = {}
    put_pos: Dict[Tuple[int, int, int, int], Tuple[int, str, int]] = {}
    for card, ops in ops_by_card.items():
        for i, op in enumerate(ops):
            if op.kind in (OpKind.PUT, OpKind.KV_OUT, OpKind.STATE_IN, OpKind.STATE_OUT) or (op.kind is OpKind.HANDOFF and op.cross):
                if op.addr is None:
                    out.append(f"card {card} op {i}: {op.kind.value} without addr")
                    continue
                k = op.addr.key()
                puts.setdefault(k, []).append(op.seq)
                put_pos[k + (op.seq,)] = (card, op.stream, i)
    for k, seqs in puts.items():
        for a, b in zip(seqs, seqs[1:]):
            if b != a + 1:
                out.append(f"sender {k[0]} -> owner {k[1]} slot {k[2]} ({k[3]}): seq {a} then {b} (must rise by 1)")
    for card, ops in ops_by_card.items():
        landed: List[Tuple[int, int, int, int]] = []   # (sender, owner, slot, seq) of every LAND / ADD that owes a credit
        credited: set = set()
        for i, op in enumerate(ops):
            if op.kind is OpKind.WAIT:
                k = op.addr.key()
                src = put_pos.get(k + (op.seq,))
                if src is None:
                    out.append(f"card {card} op {i}: WAIT {k} seq {op.seq} that no card PUTs")
                elif src[0] == card and src[1] == op.stream and src[2] > i:
                    out.append(f"card {card} stream {op.stream}: WAIT op {i} before its own PUT op {src[2]} (stream self-deadlock)")
            elif op.kind in (OpKind.LAND, OpKind.ADD) and op.credit:
                key = op.addr.key() + (op.seq,)
                if key not in landed:
                    landed.append(key)
            elif op.kind is OpKind.CREDIT:
                credited.add(op.addr.key() + (op.seq,))
        for key in landed:
            if key not in credited:
                out.append(f"card {card}: slot {key[:4]} seq {key[4]} landed but never credited (the sender stalls)")
    return out


def ops_of_kind(ops: Iterable[Op], kind: OpKind) -> List[Op]:
    return [o for o in ops if o.kind is kind]
