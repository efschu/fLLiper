# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-PFLINE): one layer of a WIDE prompt pass on the host card's own clock, step by step -- where the card works, where it stands, and who it stands for.

WHY. Start 12b (23.12., passes of 14 336 rows, 1 450 .. 1 515 ms): the 3080s wait ~500 ms a pass for the host card, the host card is 993 ms inside its 48 expert windows and only 625 of them are named
by the clocks there are (FORMHP-PREFILLCLOCK: its own experts, the cold ones; FORMHP-PFDENSE: the first range's dense). FORMHP-PFCARD cuts a window at five seams, for passes of up to 1 024 rows, and a
wavefront hands the card over in the middle of its ``collect``.

WHAT. A mark is a CUDA event on the compute stream and the host thread's clock beside it. ``FormhpHostRuntime`` sets them in the order the card runs them: ``in`` (the window opens: the last range's dense
is over), ``wire`` (rows and lists for the partners), ``put``, ``tier`` (its own experts are queued), ``cold`` (the streamed ones), ``c0 .. cN`` (each sub-chunk's answers added), ``hand<r>`` (range r
has its rows) and ``early<r>`` (range r's next dense is over, its rows go out), ``back<r>``, ``out``. Between two marks: the card's milliseconds, the thread's milliseconds, and ``lag`` -- how far the card
was behind the thread when it passed the second mark. A lag near zero = the card had run dry and waited for the thread; a large one = the thread is ahead, the card (or a partner it waits for) decides.

THE STEPS (qwen-1223, start 13: ~3 ms a layer between ``tier`` and ``cold`` had no name, nor had a part of the dense runs). Inside a marked pass the code between two of these marks may name its own steps
(:func:`step`): the cold stream's (``zero``, ``plan``, ``wait``, ``conv``, ``slot``, ``comp``, ``ahead``), what the first range's attention does with the cells of earlier passes (``cells0``, ``cells1``),
and every ``dense_mark`` of the decode's clock (``hc_attn``, ``block``, ``route``, ... -- this object stands in for that clock while its pass runs, formhp_denseclock). A step of a dense run carries its
range in front: ``0:block`` = the mixer or the attention of range 0, ``L:route`` = the router of the last one.

One pass in :data:`EVERY` wide ones is marked (``FLLIPER_FORMHP_PFLINE`` = that number, also in the switch file; 0 = never), ~20 events a window, ~2 us each. The means over the inner layers are printed
per kind of layer, once the events are through, on the side thread. Never raises into a pass.

ONE PASS ON EVERY CARD'S CLOCK (qwen-1224). The means say that the card stands ~0.5 ms at some of a layer's answers, not why: by the sums the partners have 9 ms a layer to spare and the answer should have
been in long ago. ``FLLIPER_FORMHP_PFLINE_DUMP=<n>`` in the switch file: the next n wide passes are written down mark by mark, here with what runs beside the compute stream (:func:`side`: a request
leaving on its put stream, an answer's flag seen and its rows landed on the seat's chain), on each partner that serves without graphs with the phases of every piece (formhp_peer_cardclock) -- one file a
card and pass in the switch file's folder, ``pf-line-<time>-<round>-r<rank>.json``. A partner's clock is laid over this card's by the requests it was waiting for: seen right behind sent. What the scheduler
thread did behind the pass, until the next one's first expert layer, goes into ``pf-gap-...`` (formhp_pfgap_where).

Fremdprojekte: CUPTI / Nsight Systems show the same with every kernel, but slow each prefill pass until the server restarts (measured on the 95B) and need the admin route; Basalt's per-layer events
(prefill.cpp, MIT) are the pattern."""
from __future__ import annotations

import collections
import logging
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

from flliper.srt import formhp_denseclock as _dc

logger = logging.getLogger(__name__)

MARK = "FORMHP-PFLINE"
EVERY, WIDE_ROWS = 12, 4096
#: the card passed a mark less than this behind the thread: it had nothing left to do
DRY_MS = 0.15
#: a marked pass is read this long after its last mark (its events are through by then; if not, it is left out)
READ_AFTER_S = 0.5

#: a pass has at most this many marks (48 layers, four ranges with ~20 dense steps each): beyond it something else runs under it, the marks are dropped
MAX_MARKS = 8000

_KINDS: List[str] = []

DUMP_ENV = "FLLIPER_FORMHP_PFLINE_DUMP"
_DUMP: Dict[str, Any] = {"want": "", "left": 0}


def dump_next() -> bool:
    """Is the wide pass that begins now one of those the switch file asks for: every new value counts down once, on every card for itself."""
    import os

    want = str(os.environ.get(DUMP_ENV, "") or "").strip()
    if want != _DUMP["want"]:
        try:
            _DUMP.update(want=want, left=max(0, int(want.split(":")[0] or 0)))      # ("3:b" asks for three once more)
        except ValueError:
            _DUMP.update(want=want, left=0)
    if _DUMP["left"] <= 0:
        return False
    _DUMP["left"] -= 1
    return True


def write(rank: int, round_no: int, data: Dict[str, Any], what: str = "line") -> str:
    """One card's marks of one pass into a file (``what`` = "gap": the scheduler thread behind it, formhp_pfgap_where). Never raises."""
    try:
        import json
        import os

        from flliper.srt.formhp_pass_profile import folder

        path = os.path.join(folder(), f"pf-{what}-{time.strftime('%m%d_%H%M%S', time.gmtime())}-{int(round_no)}-r{int(rank)}.json")
        with open(path, "w") as f:
            json.dump(data, f)
        logger.info("%s round=%d rank=%d written to %s", MARK, int(round_no), int(rank), path)
        return path
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("%s round=%s rank=%s could not be written (%s: %s)", MARK, round_no, rank, type(exc).__name__, exc)
        return ""


def kinds(names: Sequence[str]) -> None:
    """The kind of every layer (a model says it once); without it all layers are one kind."""
    _KINDS[:] = [str(n) for n in names]


def every() -> int:
    try:
        from flliper.srt.environ import envs

        return int(envs.FLLIPER_FORMHP_PFLINE.get())
    except Exception:  # noqa: BLE001 -- a bare unit context
        return EVERY


class _StandIn:
    """Where ``dense_mark`` finds the decode's clock (``formhp_denseclock._ARMED``), for the one pass that is marked."""

    def __init__(self, line: "Line"):
        self._line = line

    def mark(self, label: str, layer: Optional[int] = None, kind: Optional[str] = None) -> None:
        self._line.step(label)


class Line:
    def __init__(self, new_event: Callable[[], Any], emit: Callable[[str], None] = logger.info, clock: Callable[[], float] = time.perf_counter):
        self._new, self._emit, self._clock = new_event, emit, clock
        self.on, self.seen, self.head = False, 0, ""
        self.dump, self.round_no = False, 0
        self.sides: List[Tuple[int, str, float, Any]] = []
        self._stand_in, self._run = _StandIn(self), ""
        self.marks: List[Tuple[int, str, float, Any]] = []
        self.todo: Deque[Tuple[Any, ...]] = collections.deque(maxlen=4)

    def begin(self, round_no: int, rows: int, ranges: str) -> None:
        """The pass's first window opens."""
        self._off()
        self.marks, self.sides, self.dump = [], [], False
        if int(rows) < WIDE_ROWS:
            return
        self.dump, self.round_no = dump_next(), int(round_no)
        n = every()
        if n <= 0 and not self.dump:
            return
        self.seen += 1
        if self.dump or (self.seen - 1) % n == 0:
            self.on, self.head = True, f"round={int(round_no)} rows={int(rows)} ranges={ranges}"
            if _dc._ARMED is None:                    # (armed = a decode graph is being recorded: that clock's)
                _dc._ARMED = self._stand_in

    def _off(self) -> None:
        self.on = False
        if _dc._ARMED is self._stand_in:
            _dc._ARMED = None

    def step(self, name: str) -> None:
        """A step inside what runs between two of the forward's own marks: in a window it is that layer's; in a dense run (behind ``hand<r>`` / ``out``) the next layer's, with its range in front."""
        if self.on and self.marks:
            la, last = self.marks[-1][0], self.marks[-1][1]
            if last == "out" or last.startswith("hand"):
                la, self._run = la + 1, "L" if last == "out" else last[4:]
            self._put(la, f"{self._run}:{name}" if self._run else name)

    def mark(self, layer: int, name: str) -> None:
        """One of the forward's own marks."""
        self._run = ""
        self._put(layer, name)

    def _put(self, layer: int, name: str) -> None:
        if not self.on:
            return
        try:
            ev = self._new()
            ev.record()
            self.marks.append((int(layer), name, self._clock(), ev))
            if len(self.marks) > MAX_MARKS:
                raise RuntimeError("more marks than a pass has")
        except Exception:  # noqa: BLE001 -- an instrument
            self._off()
            self.marks = []

    def side(self, layer: int, name: str) -> None:
        """An event on the stream that is current, beside the compute stream's marks (a pass that is written down only)."""
        if self.on and self.dump:
            try:
                ev = self._new()
                ev.record()
                self.sides.append((int(layer), name, self._clock(), ev))
            except Exception:  # noqa: BLE001 -- an instrument
                self.dump = False

    def end(self) -> None:
        if self.on:
            self._off()
            self.todo.append((self.head, self.marks, time.monotonic(), self.sides if self.dump else None, self.round_no))
            self.marks, self.sides = [], []

    def collect(self, now: Optional[float] = None) -> None:
        """The side thread's turn: print what is through."""
        now = time.monotonic() if now is None else now
        while self.todo and now - self.todo[0][2] >= READ_AFTER_S:
            head, marks, _t, sides, round_no = self.todo.popleft()
            try:
                if sides is not None and marks and all(m[3].query() for m in (marks[-1], *sides)):
                    first, t0 = marks[0][3], marks[0][2]
                    table = lambda v: [[la, name, round((h - t0) * 1e3, 4), round(float(first.elapsed_time(ev)), 4)] for la, name, h, ev in v]  # noqa: E731
                    write(0, round_no, {"head": head, "round": round_no, "t0": t0, "marks": table(marks), "sides": table(sides)})
                for z in report(head, marks):
                    self._emit(z)
            except Exception as exc:  # noqa: BLE001
                logger.warning("%s: a pass could not be read (%s: %s)", MARK, type(exc).__name__, exc)


def report(head: str, marks: Sequence[Tuple[int, str, float, Any]]) -> List[str]:
    if len(marks) < 4 or not marks[-1][3].query():
        return []
    card = [float(marks[0][3].elapsed_time(m[3])) for m in marks]                # ms since the first mark
    host = [(m[2] - marks[0][2]) * 1e3 for m in marks]
    off = max(h - c for h, c in zip(host, card))                                 # the card cannot pass a mark before the thread set it: the closest pair is lag 0
    last = max(m[0] for m in marks)
    out: List[str] = []
    seg: Dict[str, Dict[Tuple[str, str], List[Tuple[float, float, float]]]] = {}
    order: Dict[str, List[Tuple[str, str]]] = {}
    layers: Dict[str, set] = {}
    for i in range(1, len(marks)):
        l0, a, _h, _e = marks[i - 1]
        l1, b, _h, _e = marks[i]
        if l0 == 0 or l1 >= last:                                                # the first and the last layer have no neighbour on one side
            continue
        k = _KINDS[l1] if l1 < len(_KINDS) else "all"
        key = (a, b)
        s = seg.setdefault(k, {})
        if key not in s:
            s[key] = []
            order.setdefault(k, []).append(key)
        s[key].append((card[i] - card[i - 1], host[i] - host[i - 1], card[i] + off - host[i]))
        layers.setdefault(k, set()).add(l1)
    for k, s in seg.items():
        n = max(1, len(layers[k]))
        parts, c_all, h_all, dry = [], 0.0, 0.0, 0.0
        for key in order[k]:
            v = s[key]
            c, h = sum(x[0] for x in v) / len(v), sum(x[1] for x in v) / len(v)
            c_all, h_all = c_all + sum(x[0] for x in v) / n, h_all + sum(x[1] for x in v) / n
            lag = sum(x[2] for x in v) / len(v)
            ran_dry = sum(x[2] < DRY_MS for x in v)
            dry += ran_dry / n
            parts.append(f"{key[0]}>{key[1]}={c:.2f}/{h:.2f}/{lag:.1f}" + (f"(dry {ran_dry}/{len(v)})" if ran_dry else ""))
        out.append(f"{MARK} {head} kind={k} layers={n} card={c_all:.2f} host={h_all:.2f} ms a layer, marks passed dry={dry:.1f} a layer | " + " ".join(parts)
                   + " (from>to = card ms / host-thread ms / the card's lag behind the thread at the second mark, means; dry = the card had nothing left to do there and waited for the thread)")
    return out


# ------------------------------------------------------------------------------------------------------------------------------- the process's one
_LINE: Dict[str, Any] = {"obj": None, "tried": False}


def side(layer: int, name: str) -> None:
    """What runs beside the compute stream of a pass that is written down (:meth:`Line.side`); one look at a global otherwise."""
    ln = _LINE["obj"]
    if ln is not None and ln.dump:
        ln.side(layer, name)


def step(name: str) -> None:
    """A named step of a marked pass (:meth:`Line.step`); one look at a global otherwise."""
    ln = _LINE["obj"]
    if ln is not None and ln.on:
        ln.step(name)


def line() -> Optional[Line]:
    if _LINE["tried"]:
        return _LINE["obj"]
    _LINE["tried"] = True
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        obj = Line(lambda: torch.cuda.Event(enable_timing=True))
        from flliper.srt import feature_effect as fe

        fe.add_collector(obj.collect)
        _LINE["obj"] = obj
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("%s ON=0: %s: %s", MARK, type(exc).__name__, exc)
    return _LINE["obj"]
