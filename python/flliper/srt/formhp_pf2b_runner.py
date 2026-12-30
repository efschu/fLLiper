"""formhp-pf2b-runner-1108 S1g (part 1): the STAGE RUNNER's reference execution of an episode program, with STAGECLOCK and the standard
PREFILLCLOCK line on the new path.

What runs on the cards in the end is the program (formhp_pf2b_program.compose / to_drvprog) issued by the shared S-E5 driver: a CUDA graph per
stage and micro-batch width for the dense + own experts, device-ordered hand-overs (formhp_devorder), the owner service on its own streams
(formhp_pf2b_owner) -- Python per micro-batch only to read the argument block and replay. That form needs the cards.

This module is the CPU form of the same execution, ``MockDriver``: every (card, stream) of the program is a thread that executes its ops IN
ORDER, every flag word is a counter behind a condition variable (a WAIT that never comes raises after ``timeout_s`` -- a deadlock fails, it
never hangs), every owner answers each foreign sender's windows in that sender's order on its own thread (the owner service), a PUT waits
for the compute op it carries (``Op.after``: the event the put stream waits on). The model is a callback object (``StageModel`` protocol), so
the same driver runs a toy model in the tests and is the reference the device form is checked against: the final hidden states, the HOME
copy of every QSA layer's KV cells (KV_OUT) and every GDN layer's state (STATE_OUT) must match a sequential run (coherence, allclose -- no
bit-equality criterion).

Instruments (the standard set on the new path, plan 5k §3b):
* ``FORMHP-PF2B-STAGECLOCK card=... episode=... tokens=... wall_ms=... dense_ms=... experts_ms=... owner_ms=... add_ms=... wait_ms=...
  handoff_ms=... items=...`` per card and episode (busy / wait split -- the measurement gap M-E of the design: per-stage card time on every pass);
* ``FORMHP-PREFILLCLOCK rank=0 round=<episode> tokens=... wall_ms=... tok_s=... mode=pf2b-stages`` -- the line every prefill path writes;
* ``FEATURE-EFFECT pf2b-stages`` gets the MEASURED tok/s per size class beside the priced one.
"""

from __future__ import annotations

import collections
import dataclasses
import logging
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from flliper.srt import formhp_pf2b_program as P

logger = logging.getLogger(__name__)

STAGECLOCK = "FORMHP-PF2B-STAGECLOCK"


class StageModel(Protocol):
    """The model as the runner sees it. ``dense`` runs layer ``layer`` of micro-batch ``mb`` on ``card`` (the card keeps the layer's KV /
    state: all micro-batches of a layer run on one card, in order) and returns (out rows, kv rows or None); ``route`` gives (ids, weights);
    ``experts(card, layer, out, ids, w)`` = the contribution of the experts ``card`` owns; ``embed(mb)`` = the first layer's input;
    ``state(card, layer)`` = a GDN layer's state on that card (for STATE_OUT)."""

    def embed(self, mb: int) -> Any: ...
    def dense(self, card: str, layer: int, mb: int, x: Any) -> Tuple[Any, Any]: ...
    def route(self, layer: int, out: Any) -> Tuple[Any, Any]: ...
    def experts(self, card: str, layer: int, out: Any, ids: Any, w: Any) -> Any: ...
    def state(self, card: str, layer: int) -> Any: ...


class RunnerDeadlock(RuntimeError):
    pass


class _Flags:
    def __init__(self, timeout_s: float):
        self.v: Dict[str, int] = collections.defaultdict(int)
        self.cv = threading.Condition()
        self.timeout_s = float(timeout_s)
        self.failed: Optional[str] = None

    def set(self, name: str, value: int) -> None:
        with self.cv:
            if value > self.v[name]:
                self.v[name] = value
            self.cv.notify_all()

    def wait(self, name: str, value: int, who: str) -> float:
        t0 = time.perf_counter()
        with self.cv:
            ok = self.cv.wait_for(lambda: self.v[name] >= value or self.failed is not None, timeout=self.timeout_s)
            if self.failed is not None:
                raise RunnerDeadlock(self.failed)
            if not ok:
                self.failed = f"{who}: {name} >= {value} never came (at {self.v[name]}) within {self.timeout_s:.1f} s"
                self.cv.notify_all()
                raise RunnerDeadlock(self.failed)
        return (time.perf_counter() - t0) * 1e3


@dataclasses.dataclass
class EpisodeResult:
    out: Dict[int, Any]                         # mb -> hidden after the last layer
    kv_home: Dict[Tuple[int, int], Any]          # (layer, mb) -> KV rows the host holds (own layers + KV_OUT of the others)
    state_home: Dict[int, Any]                   # GDN layer -> state the host holds after the episode (STATE_OUT, or its own)
    clock: Dict[str, Dict[str, float]]           # card -> STAGECLOCK fields
    wall_ms: float


class MockDriver:
    """Executes ``prog`` with ``model`` on CPU threads (see the module doc)."""

    def __init__(self, prog: P.Program, model: StageModel, *, qsa: Sequence[bool], timeout_s: float = 20.0):
        self.prog, self.m, self.qsa = prog, model, list(qsa)
        self.f = _Flags(timeout_s)
        self.lock = threading.Lock()
        self.events: Dict[str, threading.Event] = collections.defaultdict(threading.Event)
        self.out: Dict[Tuple[int, int], Any] = {}         # (mb, layer) -> dense out (on the stage card)
        self.route: Dict[Tuple[int, int], Tuple[Any, Any]] = {}
        self.own: Dict[Tuple[int, int], Any] = {}
        self.kvrows: Dict[Tuple[int, int], Any] = {}
        self.hidden: Dict[Tuple[int, int], Any] = {}      # (mb, layer) -> hidden after the layer's ADD
        self.hand: Dict[Tuple[int, int, int], Any] = {}   # (segment, slot, use) -> hidden
        self.req: Dict[Tuple[str, str, int, int], Tuple[int, int]] = {}
        self.part: Dict[Tuple[str, str, int, int], Any] = {}
        self.kv_home: Dict[Tuple[int, int], Any] = {}
        self.state_home: Dict[int, Any] = {}
        self.final: Dict[int, Any] = {}
        self.seg_of = {l: si for si, (_c, a, b) in enumerate(prog.stages) for l in range(a, b)}
        self.clock: Dict[str, Dict[str, float]] = collections.defaultdict(lambda: collections.defaultdict(float))
        self.errors: List[BaseException] = []

    # -- helpers ----------------------------------------------------------------------------------------------------------------------------
    def _tick(self, card: str, key: str, t0: float) -> None:
        with self.lock:
            self.clock[card][key] += (time.perf_counter() - t0) * 1e3

    def _input(self, card: str, j: int, l: int) -> Any:
        """Layer 0: the embedding; a segment's first layer: its hand-off (segment > 0); else the card's own ADD of layer l - 1."""
        si = self.seg_of[l]
        if l == 0:
            return self.m.embed(j)
        if l == self.prog.stages[si][1]:
            return self.hidden_in[(j, si)]
        return self.hidden[(j, l - 1)]

    # -- the stream threads -----------------------------------------------------------------------------------------------------------
    def _stream(self, card: str, stream: str, ops: List[P.Op]) -> None:
        waited: Dict[Tuple[int, int], List[Tuple[str, str, int, int]]] = collections.defaultdict(list)
        try:
            for op in ops:
                t0 = time.perf_counter()
                if op.kind == P.WAIT:
                    self.f.wait(op.flag, op.value, f"{card}/{stream}")
                    self._tick(card, "wait_ms", t0)
                    if op.flag.startswith("part:"):
                        _, s, o, k = op.flag.split(":")
                        waited[(op.mb, op.layer)].append((s, o, int(k), op.value))
                    elif op.flag.startswith("hand:"):
                        si = int(op.flag.split(":")[1])
                        k = int(op.flag.split(":")[2])
                        self.hidden_in[(op.mb, si)] = self.hand[(si, k, op.value)]
                    elif op.flag.startswith("kv:"):
                        _, src, j, l = op.flag.split(":")
                        self.kv_home[(int(l), int(j))] = self.kvrows[(int(j), int(l))]
                    elif op.flag.startswith("state_out:"):
                        si = int(op.flag.split(":")[1])
                        c, a, b = self.prog.stages[si]
                        for l in range(a, b):
                            if not self.qsa[l]:
                                self.state_home[l] = self.m.state(c, l)
                elif op.kind == P.DENSE:
                    x = self._input(card, op.mb, op.layer)
                    out, kv = self.m.dense(card, op.layer, op.mb, x)
                    ids, w = self.m.route(op.layer, out)
                    self.out[(op.mb, op.layer)], self.route[(op.mb, op.layer)] = out, (ids, w)
                    if kv is not None:
                        self.kvrows[(op.mb, op.layer)] = kv
                        if card == self.prog.host:
                            self.kv_home[(op.layer, op.mb)] = kv
                    self.events[P._f("dense", card, op.mb, op.layer)].set()
                    self._tick(card, "dense_ms", t0)
                elif op.kind == P.EXPERTS:
                    out = self.out[(op.mb, op.layer)]
                    ids, w = self.route[(op.mb, op.layer)]
                    self.own[(op.mb, op.layer)] = self.m.experts(card, op.layer, out, ids, w)
                    self._tick(card, "experts_ms", t0)
                elif op.kind == P.ADD:
                    j, l = op.mb, op.layer
                    h = self.out[(j, l)] + self.own[(j, l)]
                    for s, o, k, u in waited.pop((j, l), []):
                        h = h + self.part[(s, o, k, u)]
                    self.hidden[(j, l)] = h
                    if l == len(self.qsa) - 1:
                        self.final[j] = h
                    self.events[P._f("add", card, j, l)].set()
                    self._tick(card, "add_ms", t0)
                elif op.kind == P.LAND:
                    pass
                elif op.kind == P.CREDIT:
                    self.f.set(op.flag, op.value)
                elif op.kind in (P.PUT, P.KV_OUT):
                    if op.after:
                        if not self.events[op.after].wait(self.f.timeout_s):
                            raise RunnerDeadlock(f"{card}/{stream}: {op.after} never finished")
                    if op.credit_flag and op.credit_value > 0:
                        self.f.wait(op.credit_flag, op.credit_value, f"{card}/{stream} credit")
                    if op.flag.startswith("req:"):
                        _, s, o, k = op.flag.split(":")
                        self.req[(s, o, int(k), op.value)] = (op.mb, op.layer)
                    elif op.flag.startswith("hand:"):
                        si, k = int(op.flag.split(":")[1]), int(op.flag.split(":")[2])
                        self.hand[(si, k, op.value)] = self.hidden[(op.mb, self.prog.stages[si - 1][2] - 1)]
                        self._tick(card, "handoff_ms", t0)
                    self.f.set(op.flag, op.value)
        except BaseException as exc:  # noqa: BLE001 -- surface it on the main thread
            self.errors.append(exc)
            with self.f.cv:
                self.f.failed = self.f.failed or f"{card}/{stream}: {type(exc).__name__}: {exc}"
                self.f.cv.notify_all()

    def _owner(self, owner: str, sender: str, reqs: List[P.Op]) -> None:
        try:
            for r in reqs:
                _, s, o, k = r.flag.split(":")
                self.f.wait(r.flag, r.value, f"owner {owner} <- {sender}")
                if r.value > 1:
                    self.f.wait(P.partcons_flag(s, o, int(k)), r.value - 1, f"owner {owner} -> {sender} slot")
                t0 = time.perf_counter()
                j, l = self.req[(s, o, int(k), r.value)]
                ids, w = self.route[(j, l)]
                self.part[(s, o, int(k), r.value)] = self.m.experts(owner, l, self.out[(j, l)], ids, w)
                self._tick(owner, "owner_ms", t0)
                self.f.set(P.reqcons_flag(s, o, int(k)), r.value)
                self.f.set(P.part_flag(s, o, int(k)), r.value)
        except BaseException as exc:  # noqa: BLE001
            self.errors.append(exc)
            with self.f.cv:
                self.f.failed = self.f.failed or f"owner {owner}<-{sender}: {type(exc).__name__}: {exc}"
                self.f.cv.notify_all()

    def run(self) -> EpisodeResult:
        self.hidden_in: Dict[Tuple[int, int], Any] = {}
        t0 = time.perf_counter()
        threads = [threading.Thread(target=self._stream, args=(c, s, ops), daemon=True, name=f"pf2b-{c}-{s}")
                   for (c, s), ops in self.prog.ops.items()]
        for o, reqs in self.prog.owner_requests.items():
            per: Dict[str, List[P.Op]] = collections.defaultdict(list)
            for r in reqs:
                per[r.card].append(r)
            threads += [threading.Thread(target=self._owner, args=(o, s, lst), daemon=True, name=f"pf2b-owner-{o}-{s}")
                        for s, lst in per.items()]
        for th in threads:
            th.start()
        for th in threads:
            th.join(self.f.timeout_s * 4)
        if self.errors:
            raise RunnerDeadlock(self.f.failed or str(self.errors[0])) from self.errors[0]
        # the host's own GDN layers are home already
        for si, (c, a, b) in enumerate(self.prog.stages):
            if c == self.prog.host:
                for l in range(a, b):
                    if not self.qsa[l]:
                        self.state_home[l] = self.m.state(c, l)
        wall = (time.perf_counter() - t0) * 1e3
        return EpisodeResult(out=dict(self.final), kv_home=dict(self.kv_home), state_home=dict(self.state_home),
                             clock={c: dict(v) for c, v in self.clock.items()}, wall_ms=wall)


def stageclock_lines(res: EpisodeResult, *, episode: int, tokens: int) -> List[str]:
    keys = ("dense_ms", "experts_ms", "owner_ms", "add_ms", "wait_ms", "handoff_ms")
    return [f"{STAGECLOCK} card={c} episode={episode} tokens={tokens} wall_ms={res.wall_ms:.1f} "
            + " ".join(f"{k}={float(d.get(k, 0.0)):.1f}" for k in keys)
            + " (per stage card and episode: busy per op kind, waits on flags; the device form fills the same fields from CUDA events)"
            for c, d in sorted(res.clock.items())]


def prefillclock_line(*, episode: int, tokens: int, wall_ms: float) -> str:
    """The standard prefill line on the new path (plan 5k §3b: a path that does not write it is not done)."""
    tok_s = tokens / (wall_ms / 1e3) if wall_ms > 0 else 0.0
    return f"FORMHP-PREFILLCLOCK rank=0 round={episode} tokens={tokens} wall_ms={wall_ms:.1f} tok_s={tok_s:.0f} mode=pf2b-stages"


def report(res: EpisodeResult, *, episode: int, tokens: int) -> None:
    """Write the instruments of one episode and book the measured tok/s into FEATURE-EFFECT pf2b-stages."""
    for line in stageclock_lines(res, episode=episode, tokens=tokens):
        logger.info("%s", line)
    logger.info("%s", prefillclock_line(episode=episode, tokens=tokens, wall_ms=res.wall_ms))
    try:
        from flliper.srt import feature_effect as fe
        from flliper.srt import formhp_pf2b_stages as S

        S._arm()
        fe.observe(S.EFFECT_NAME, tokens / (res.wall_ms / 1e3) if res.wall_ms > 0 else 0.0,
                   key="measured_tok_s:" + ("lt12k" if tokens < 12288 else "ge12k"))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


# ---------------------------------------------------------------------------------------------------------------------------------------------
# S1g part 2: the DEVICE form in one process (the 2-stage card smoke) -- and the same code on the CPU
# ---------------------------------------------------------------------------------------------------------------------------------------------


class DeviceDriver:
    """The episode program on real streams in ONE process (several cards visible): every (card, stream) of the program is a CUDA stream on
    that card's device, every owner service (owner, sender) a HIGH-PRIORITY stream on the owner's device; a flag set is an event recorded on
    the producing stream, a WAIT is the consuming stream waiting on it (cross-device), a PUT is a P2P copy on the sending stream behind the
    compute op it carries (``Op.after``). The host enqueues everything in ONE pass, in the simulator's execution order (a valid topological
    order: every event is recorded before anybody waits on it), and never waits on the device until the episode's end.

    The cross-PROCESS form (the TP ranks of the server) replaces the events by flag words (S-E5 stream_wait_u32 / stream_write_u32 through
    formhp_devorder) and the copies by the put ring into the planned regions (formhp_pf2b_regions); the program and this order stay the same.

    On the CPU (``devices`` all cpu) streams and events are absent and every op runs at enqueue time -- in the same topological order, which
    is the device form's data routing checked without a card."""

    def __init__(self, prog: P.Program, model: Any, *, qsa: Sequence[bool], devices: Mapping[str, Any]):
        import torch

        self.torch = torch
        self.prog, self.m, self.qsa = prog, model, list(qsa)
        self.dev = dict(devices)
        self.cuda = any(getattr(d, "type", "cpu") == "cuda" for d in self.dev.values())
        self.streams: Dict[Tuple[str, str], Any] = {}
        self.ev: Dict[Tuple[str, int], Any] = {}
        self.timing: List[Tuple[str, str, Any, Any]] = []
        self.out: Dict[Tuple[int, int], Any] = {}
        self.route: Dict[Tuple[int, int], Tuple[Any, Any]] = {}
        self.own: Dict[Tuple[int, int], Any] = {}
        self.kvrows: Dict[Tuple[int, int], Any] = {}
        self.hidden: Dict[Tuple[int, int], Any] = {}
        self.hidden_in: Dict[Tuple[int, int], Any] = {}
        self.hand: Dict[Tuple[int, int, int], Any] = {}
        self.req: Dict[Tuple[str, str, int, int], Tuple[Any, Any, Any, int, int]] = {}
        self.part: Dict[Tuple[str, str, int, int], Any] = {}
        self.kv_home: Dict[Tuple[int, int], Any] = {}
        self.state_dev: Dict[int, Any] = {}
        self.state_home: Dict[int, Any] = {}
        self.final: Dict[int, Any] = {}
        self.waited: Dict[Tuple[str, int, int], List[Tuple[str, str, int, int]]] = collections.defaultdict(list)
        self.seg_of = {l: si for si, (_c, a, b) in enumerate(prog.stages) for l in range(a, b)}

    # -- streams / events ----------------------------------------------------------------------------------------------------------------
    def _stream(self, card: str, name: str, high: bool = False):
        if not self.cuda:
            return None
        key = (card, name)
        if key not in self.streams:
            self.streams[key] = self.torch.cuda.Stream(device=self.dev[card], priority=-1 if high else 0)
        return self.streams[key]

    def _ctx(self, s):
        import contextlib

        return self.torch.cuda.stream(s) if s is not None else contextlib.nullcontext()

    def _set(self, flag: str, value: int, s) -> None:
        if s is not None:
            e = self.torch.cuda.Event()
            e.record(s)
            self.ev[(flag, int(value))] = e
        else:
            self.ev[(flag, int(value))] = True

    def _wait(self, flag: str, value: int, s, who: str) -> None:
        e = self.ev.get((flag, int(value)))
        if e is None:
            raise RunnerDeadlock(f"{who}: {flag} = {value} was not produced before its wait was enqueued (enqueue order broken)")
        if s is not None:
            s.wait_event(e)

    def _timed(self, card: str, kind: str, s, fn):
        if s is None:
            return fn()
        a, b = self.torch.cuda.Event(enable_timing=True), self.torch.cuda.Event(enable_timing=True)
        a.record(s)
        r = fn()
        b.record(s)
        self.timing.append((card, kind, a, b))
        return r

    def _input(self, card: str, j: int, l: int):
        si = self.seg_of[l]
        if l == 0:
            return self.m.embed(j).to(self.dev[card])
        if l == self.prog.stages[si][1]:
            return self.hidden_in[(j, si)]
        return self.hidden[(j, l - 1)]

    # -- one op ----------------------------------------------------------------------------------------------------------------------------
    def _op(self, op: P.Op) -> None:
        card = op.card
        s = self._stream(card, op.stream, high=False)
        with self._ctx(s):
            if op.kind == P.WAIT:
                self._wait(op.flag, op.value, s, f"{card}/{op.stream}")
                if op.flag.startswith("part:"):
                    _, sd, o, k = op.flag.split(":")
                    self.waited[(card, op.mb, op.layer)].append((sd, o, int(k), op.value))
                elif op.flag.startswith("hand:"):
                    si, k = int(op.flag.split(":")[1]), int(op.flag.split(":")[2])
                    self.hidden_in[(op.mb, si)] = self.hand[(si, k, op.value)]
                elif op.flag.startswith("kv:"):
                    _, _src, j, l = op.flag.split(":")
                    self.kv_home[(int(l), int(j))] = self.kvrows[(int(j), int(l))]
                elif op.flag.startswith("state_out:"):
                    si = int(op.flag.split(":")[1])
                    self.state_home.update(self.state_dev.get(si, {}))
            elif op.kind == P.DENSE:
                x = self._input(card, op.mb, op.layer)

                def f():
                    out, kv = self.m.dense(card, op.layer, op.mb, x)
                    return out, kv, self.m.route(op.layer, out)
                out, kv, (ids, w) = self._timed(card, "dense_ms", s, f)
                self.out[(op.mb, op.layer)], self.route[(op.mb, op.layer)] = out, (ids, w)
                if kv is not None:
                    self.kvrows[(op.mb, op.layer)] = kv
                    if card == self.prog.host:
                        self.kv_home[(op.layer, op.mb)] = kv
                self._set(P._f("dense", card, op.mb, op.layer), 1, s)
            elif op.kind == P.EXPERTS:
                ids, w = self.route[(op.mb, op.layer)]
                self.own[(op.mb, op.layer)] = self._timed(card, "experts_ms", s,
                                                           lambda: self.m.experts(card, op.layer, self.out[(op.mb, op.layer)], ids, w))
            elif op.kind == P.ADD:
                j, l = op.mb, op.layer
                h = self.out[(j, l)] + self.own[(j, l)]
                for sd, o, k, u in self.waited.pop((card, j, l), []):
                    h = h + self.part[(sd, o, k, u)]
                self.hidden[(j, l)] = h
                if l == len(self.qsa) - 1:
                    self.final[j] = h
                self._set(P._f("add", card, j, l), 1, s)
            elif op.kind == P.CREDIT:
                self._set(op.flag, op.value, s)
            elif op.kind in (P.PUT, P.KV_OUT):
                if op.after:
                    self._wait(op.after, 1, s, f"{card}/{op.stream} after")
                if op.credit_flag and op.credit_value > 0:
                    self._wait(op.credit_flag, op.credit_value, s, f"{card}/{op.stream} credit")
                if op.flag.startswith("req:"):
                    _, sd, o, k = op.flag.split(":")
                    ids, w = self.route[(op.mb, op.layer)]
                    d = self.dev[o]
                    self.req[(sd, o, int(k), op.value)] = (self.out[(op.mb, op.layer)].to(d, non_blocking=True), ids.to(d, non_blocking=True),
                                                           w.to(d, non_blocking=True), op.mb, op.layer)
                elif op.flag.startswith("hand:"):
                    si, k = int(op.flag.split(":")[1]), int(op.flag.split(":")[2])
                    src_l = self.prog.stages[si - 1][2] - 1
                    self.hand[(si, k, op.value)] = self.hidden[(op.mb, src_l)].to(self.dev[self.prog.stages[si][0]], non_blocking=True)
                elif op.kind == P.KV_OUT:
                    self.kvrows[(op.mb, op.layer)] = self.kvrows[(op.mb, op.layer)].to(self.dev[self.prog.host], non_blocking=True)
                elif op.flag.startswith("state_out:"):
                    si = int(op.flag.split(":")[1])
                    c, a, b = self.prog.stages[si]
                    self.state_dev[si] = {l: self.m.state(c, l).to(self.dev[self.prog.host], non_blocking=True)
                                          for l in range(a, b) if not self.qsa[l]}
                self._set(op.flag, op.value, s)

    def _owner(self, owner: str, req: P.Op) -> None:
        _, sd, o, k = req.flag.split(":")
        s = self._stream(owner, f"owner<-{sd}", high=True)
        with self._ctx(s):
            self._wait(req.flag, req.value, s, f"owner {owner}<-{sd}")
            if req.value > 1:
                self._wait(P.partcons_flag(sd, o, int(k)), req.value - 1, s, f"owner {owner}->{sd} slot")
            x, ids, w, j, l = self.req[(sd, o, int(k), req.value)]
            y = self._timed(owner, "owner_ms", s, lambda: self.m.experts(owner, l, x, ids, w))
            self.part[(sd, o, int(k), req.value)] = y.to(self.dev[sd], non_blocking=True)
            self._set(P.reqcons_flag(sd, o, int(k)), req.value, s)
            self._set(P.part_flag(sd, o, int(k)), req.value, s)

    def run(self) -> EpisodeResult:
        tr: List[Tuple[str, Any]] = []
        P.simulate(self.prog, lambda c, r: 1.0, trace=tr)          # the enqueue order (topological); the times are irrelevant here
        if self.cuda:
            for d in set(self.dev.values()):
                self.torch.cuda.synchronize(d)
        t0 = time.perf_counter()
        for kind, x in tr:
            if kind == "op":
                self._op(x)
            else:
                o, req = x
                self._owner(o, req)
        # the host's own GDN layers are home already
        for si, (c, a, b) in enumerate(self.prog.stages):
            if c == self.prog.host:
                for l in range(a, b):
                    if not self.qsa[l]:
                        self.state_home[l] = self.m.state(c, l)
        enq_ms = (time.perf_counter() - t0) * 1e3
        if self.cuda:
            for d in set(self.dev.values()):
                self.torch.cuda.synchronize(d)
        wall = (time.perf_counter() - t0) * 1e3
        clock: Dict[str, Dict[str, float]] = collections.defaultdict(lambda: collections.defaultdict(float))
        for card, kind, a, b in self.timing:
            clock[card][kind] += float(a.elapsed_time(b))
        for c in self.dev:
            clock[c]["enqueue_ms"] = enq_ms
        return EpisodeResult(out=dict(self.final), kv_home=dict(self.kv_home), state_home=dict(self.state_home),
                             clock={c: dict(v) for c, v in clock.items()}, wall_ms=wall)
