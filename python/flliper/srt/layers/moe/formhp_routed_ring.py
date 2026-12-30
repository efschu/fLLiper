# SPDX-License-Identifier: Apache-2.0
"""ds41-1228 FORMHP-ROUTED-RING: in a short prompt pass the 5090 brings its experts of host RAM from the first moment of a window on.

WHY. A routed window (a follow-up question, the last rows of a long prompt) shares the experts of host RAM over the CPU and every card so that all are done at one time (FORMHP-PFLEVEL). The CPU and the partner cards
begin when the split is known. The 5090 began last: the buffers of its call came out of the compute stream's memory anew in every window, so its first copy stood behind all the card had queued by then -- the requests
and its own experts. DeepSeek-V4.1, two passes written down (FLLIPER_FORMHP_PFLINE_DUMP): its first byte 4.6 to 13.9 ms after the window began, in windows of 45 to 95.

WHAT. The groups of buffers of such a call (one or two waves of experts, :func:`groups`: what the price of the pass has booked for it) are made at the pass's first routed window and stay until its last. Only the first
one waits for their memory. From then on

  * :meth:`RoutedRing.begin` sends the window's first wave as soon as its split is known, in front of the requests;
  * :meth:`RoutedRing.more` sends the second one behind them, in front of this card's own experts;
  * the call that computes them (``GpuStreamColdWave.__call__``) takes those as they come and sends the rest, as before. A group is written again once what was in it has been computed (its event), as in the wide ring;
  * :meth:`RoutedRing.send_ahead` sends for experts of the NEXT window, when this one is over (FORMHP-HEAT-AHEAD, which says which and how many, and for which there is one group more, two in a pass of many rows). They are
    that window's first waves. One that it does not ask for lies there and is read by nobody; one whose bytes may be another expert's by now (an exchange, ``ca_tier_version``) is not used. A copy that needs their group
    takes it.

A call nobody began for (a second one in a window: experts another side could not do) sends its waves itself. A window whose layer does not lie behind the last one's belongs to a new pass: the groups of the one that was
given up go first. No room for them: this pass runs with buffers a call, as before, by name. In a pass of 64 rows or fewer the groups are in no price: they take as many experts as the card has room for over that pass's price
and its hard line (``formhp_chunk_fit.short_stage``), and a window with more of them has more waves.

One line a pass: ``FORMHP-ROUTED-RING round= windows= waves= early= groups= ahead=`` (early = waves that were under way when the call that computes them came).

``FLLIPER_FORMHP_ROUTED_RING=0`` (also in the switch file, read at every window) = buffers a call, as before.

Third-party projects: nothing taken over. Basalt's routed window (``src/prefill/prefill.cpp``, MIT) loads into the slots of its one ring the same way; this is the ring of this repo's wide windows (``_ring_for``), kept small."""

from __future__ import annotations

import logging
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

from flliper.srt.layers.moe import formhp_heat_ahead as _ahead

logger = logging.getLogger(__name__)

MARK, ENV = "FORMHP-ROUTED-RING", "FLLIPER_FORMHP_ROUTED_RING"


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def state() -> Tuple[bool, int]:
    """(this ring, the most groups of it that go ahead of a window): what :func:`groups` goes by (a price that is remembered asks for it). Only a window whose sides end together (FORMHP-PFLEVEL) sends ahead for the next one:
    a model that has that off (Qwen3.8-Flash-Next) would allocate and book a group nobody ever writes."""
    from flliper.srt.layers.moe import formhp_pflevel as _pfl

    return on(), _ahead.groups(1 << 30) if on() and _pfl.on() else 0


def front(T: int) -> int:
    """The groups for what goes ahead of a window of ``T`` rows."""
    return min(state()[1], _ahead.groups(int(T)))


def groups(T: int, wave: int) -> Tuple[int, int, Optional[Tuple[int, str]]]:
    """(groups, experts a group, (cold rows such calls had, measured how)) of a routed call of ``T`` rows, ``wave`` = the most a group takes: those rows (``routed_booked_rows``) in one wave, or in two that take turns,
    and those for what goes ahead of the next window (:func:`front`; a window that is a part of a pass has fewer rows than it, and never more of them than the price). The price of a pass (``formhp_chunk_fit.ring_parts``)
    and the ring are made by this one rule. None = nothing measured yet, full waves."""
    from flliper.srt.layers.moe.formhp_cold_stream import routed_booked_rows

    wave, got, more = max(1, int(wave)), routed_booked_rows(int(T)), front(T)
    if got is None:
        return 2 + more, wave, None
    size = min(wave, max(1, int(got[0])))
    return (2 if int(got[0]) > size else 1) + more, size, got


#: :attr:`RoutedRing._room` before this pass has asked
_ASK = object()


class Window:
    """One call's experts (``asked``) in the order of their waves (``rows``, ``cuts`` = (first, how many)), and the waves under way: number -> (group, event behind its copies). ``kept`` = what went ahead for it, its first
    waves; ``lone`` = the ones of those that this call does not compute."""

    __slots__ = ("layer", "asked", "rows", "lone", "cuts", "loads", "sent", "picked")

    def __init__(self, layer: int, rows: Sequence[int], size: int, picked: Any = None, kept: Sequence["Went"] = ()):
        self.layer, self.asked, self.picked = int(layer), [int(r) for r in rows], picked
        there = [r for w in kept for r in w.rows]
        before, mine = set(there), set(self.asked)
        self.rows = [*there, *(r for r in self.asked if r not in before)]
        self.lone = [r for r in there if r not in mine]
        n, k = len(self.rows), 0
        self.cuts: List[Tuple[int, int]] = []
        for w in kept:
            self.cuts.append((k, len(w.rows)))
            k += len(w.rows)
        self.loads = n - k
        self.cuts += [(i, min(int(size), n - i)) for i in range(k, n, int(size))]
        self.sent: Dict[int, Tuple[int, Any]] = {i: (w.group, w.event) for i, w in enumerate(kept)}

    def wave(self, i: int) -> List[int]:
        at, n = self.cuts[i]
        return self.rows[at : at + n]


class Went(NamedTuple):
    """A wave that went ahead: ``rows`` into ``group``, behind ``event``; ``scales`` = whose bytes they were then."""

    rows: List[int]
    group: int
    event: Any
    scales: Any


class Kept(NamedTuple):
    """What went ahead for ``layer``; ``version`` = the table's then."""

    layer: int
    waves: List[Went]
    version: int

    @property
    def rows(self) -> List[int]:
        return [r for w in self.waves for r in w.rows]


class RoutedRing:
    """The groups of ``cs`` (``GpuStreamColdWave``). One thread at a time: the one that serves the pass's windows."""

    def __init__(self, cs: Any):
        self.cs = cs
        self.bufs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self.size, self._form, self._stream = 0, None, None
        self.consumed: List[Any] = []           # group -> the event behind the last call that read it (the call that computes writes it there): what a copy into it waits for
        self._next, self._at = 0, -1            # the group to be written next; the layer of the last window
        self._win: Optional[Window] = None      # begun, not taken yet
        self._none = False                      # there was no room in this pass
        self._room: Any = _ASK                  # bytes all its buffers may take together (:meth:`room`)
        #: the last ring of a short pass: experts a group, bytes of an expert's two parts, and :func:`_cache` when it went back (None = it has not). Its blocks lie in torch's cache then: one that fits into them takes nothing
        self._left: Optional[Tuple[int, Tuple[int, int], Optional[Tuple[int, int]]]] = None
        self._fit: Optional[float] = None       # .. of what goes ahead, in front of a pass whose groups are small
        self._kept: Optional[Kept] = None       # what went ahead for a window to come
        self._front = 0                         # the groups there are for that
        #: the last ring made: the experts of the groups ahead beyond the first, and the number of the pool pass it was made in (0 = in none). What that pass took is written down without them (formhp_chunk_fit.TOOK)
        self.second = self.made_in = 0
        self.ahead = _ahead.Ahead()
        self.stats = {"passes": 0, "windows": 0, "waves": 0, "early": 0, "no_room": 0}
        self._said, self._made = dict(self.stats), "0"

    # -- the pass
    def _ready(self, layer: int, T: int, row: int, again: bool) -> bool:
        """The groups are there for a window of ``layer`` (``again``: a call inside it): the pass's, or new ones at its first window."""
        cs = self.cs
        experts = cs.arenas.get(int(layer)) or []
        if not on() or int(T) >= int(cs.stream_all_min) or not 0 <= int(row) < len(experts):
            self.drop()
            return False
        if int(layer) < self._at or (int(layer) == self._at and not again):
            self.drop()                         # a new pass, and the last one never came to its end
        self._at = int(layer)
        form = (tuple(experts[int(row)].gu.shape), tuple(experts[int(row)].down.shape))
        if self.bufs and self._form == form:
            return True
        if self._none:
            return False
        if self.bufs:                           # (a format whose layers are not alike)
            self._give_back()
        return self._make(int(layer), int(T), form)

    def _make(self, layer: int, T: int, form: Tuple[Any, Any]) -> bool:
        from flliper.srt.layers.moe import formhp_pflevel as _pfl
        from flliper.srt.layers.moe.formhp_cold_stream import _slot_buf

        cs = self.cs
        cs.drop_wide_ring()
        n, size, _by = groups(T, _pfl.wave_slots(cs.wave))
        self._front = front(T)
        room, had, most, drawn = self.room(), None, size, None
        if room is not None:
            size, had = max(1, min(most, self._fits(n, form))), _reserved()
            self._room = _ASK                   # (a layer whose experts have another size asks again: the card has less by then)
            if self._fit is None:
                self._fit = self.ahead.fit
        make = lambda k: [(torch.empty((k, *form[0]), dtype=torch.uint8, device=cs.device), _slot_buf("w2", k, form[1], cs.device)) for _ in range(n)]  # noqa: E731
        try:
            made = make(size)
            if room is not None:
                drawn, by_room = max(0, _reserved() - had), max(1, min(most, room // (n * bytes_of(form))))
                if size > by_room and drawn > room:
                    made = None                 # (the last ring's blocks were in somebody's use: torch has gone to the driver for these, and gives them back; the pass's peak has them)
                    torch.cuda.empty_cache()
                    size, made = by_room, make(by_room)
                    drawn = max(drawn, _reserved() - had)
        except torch.OutOfMemoryError as exc:
            self._none = True
            self.second = self.made_in = 0      # (a pass that broke off had no number: this one has the same)
            self.stats["no_room"] += 1
            _caught(exc)
            if self.stats["no_room"] == 1 or self.stats["no_room"] % 256 == 0:
                logger.warning("%s no room for %d x %d experts at layer %d (count %d): this pass makes its buffers a call", MARK, n, size, layer, self.stats["no_room"])
            return False
        self.bufs, self.size, self._form, self.consumed, self._next, self._made = made, size, form, [None] * n, 0, f"{n}x{size}"
        self.second, self.made_in = max(0, self._front - 1) * size, _pool_pass()
        self._left = (size, parts_of(form), None) if room is not None else None
        if cs._copy_stream is not None:
            self._stream = torch.cuda.current_stream(cs.device)
            cs._copy_stream.wait_stream(self._stream)            # the memory is the compute stream's: waited for once a pass, not once a window
        self.stats["passes"] += 1
        _staged(self.held_bytes(), True, drawn)
        return True

    def _fits(self, n: int, form: Tuple[Any, Any]) -> int:
        """Experts a group of a short pass's ring: what the card has room for, or as many as the last ring's blocks hold while they lie in torch's cache. The driver counts those as taken: every other short pass, and every layer
        behind one of another size, would have had one expert a group."""
        room = self.room() // (n * bytes_of(form))
        was, had, then = self._left or (0, (0, 0), None)
        now = _cache() if then is not None else None
        if now is None or now[0] != then[0] or now[1] + SOME < then[1]:      # (given back to the driver since, or in somebody's use)
            return room
        need = parts_of(form)
        return max(room, was if need == had else min(was * a // (b + b // 64) for a, b in zip(had, need)))      # (a part may have guard rows behind it)

    def room(self) -> Optional[int]:
        """Bytes this pass may have experts of host RAM in, all its buffers together: asked once a ring. None = they are in its price."""
        if self._room is _ASK:
            cf = sys.modules.get("flliper.srt.formhp_chunk_fit")            # (the card whose passes are priced has it loaded)
            try:
                self._room = None if cf is None else cf.short_stage()
            except Exception as exc:  # noqa: BLE001 -- the card cannot be asked: the ring as ever, by name
                self._room = None
                if not self.stats.get("not_asked"):
                    logger.warning("%s what a short pass may take was not read (%s: %s): the ring is made as ever (named once)", MARK, type(exc).__name__, exc)
                self.stats["not_asked"] = self.stats.get("not_asked", 0) + 1
        return self._room

    def call_wave(self, wave: int, form: Tuple[Any, Any]) -> int:
        """Experts a buffer of a call without the ring takes, ``wave`` at the most: two such buffers fit into :meth:`room`."""
        room = self.room()
        return wave if room is None else max(1, min(int(wave), room // (2 * bytes_of(form))))

    def _give_back(self) -> None:
        if self.bufs and self._stream is not None:
            self._stream.wait_stream(self.cs._copy_stream)       # no copy writes into them any more when their memory is used again
        if self.bufs:
            cf = sys.modules.get("flliper.srt.formhp_chunk_fit")
            if cf is not None:
                cf.short_stage_over()                            # (a short pass's are booked while they stand)
        self.bufs, self.consumed, self._win, self._stream, self._form, self._kept = [], [], None, None, None, None
        if self._left is not None and self._left[2] is None:
            self._left = (*self._left[:2], _cache())

    def drop(self) -> None:
        """The pass is over, or given up: its buffers go back."""
        self._give_back()
        self._at, self._none, self._room = -1, False, _ASK
        if self._fit is not None:
            self.ahead.fit, self._fit = self._fit, None          # (what one expert a group was late with says nothing of the next pass's groups)

    def end_round(self, round_no: int, emit: Callable[[str], None] = logger.info) -> None:
        """The pass's last window is over: its line, and the buffers go back."""
        d, self._said = {k: v - self._said[k] for k, v in self.stats.items()}, dict(self.stats)
        went = self.ahead.take()
        if d["waves"]:
            emit(f"{MARK} round={int(round_no)} windows={d['windows']} waves={d['waves']} early={d['early']} groups={self._made} {went or 'ahead=-'} (the main card's experts of host RAM in a short prompt pass; early = "
                 f"waves under way when the call that computes them came; ahead = sent for before the window that computes them, used = that it asked for, late = windows in which they were not all there; {ENV}=0 = buffers "
                 f"a call, {_ahead.ENV}=0 = nothing ahead)")
        self.drop()

    def held_bytes(self) -> int:
        return sum(int(t.numel()) * int(t.element_size()) for b in self.bufs for t in b)

    # -- a window
    def begin(self, layer: int, rows: Sequence[int], T: int) -> int:
        """The window's split is known, ``rows`` are this card's: their first wave goes out. -> waves sent"""
        self._win = None
        if not len(rows) or not self._ready(layer, T, rows[0], again=False):
            return 0
        self._win = self._window(layer, rows)
        self.stats["windows"] += 1
        self.cs._land_ahead(self.cs.arenas[int(layer)], self._win.rows)
        return self.more(1)

    def more(self, most: Optional[int] = None) -> int:
        """.. and the next ones, as long as there is a group this window has not written to. -> waves sent"""
        win, n = self._win, 0
        while win is not None and len(win.sent) < min(len(win.cuts), len(self.bufs)) and (most is None or n < most):
            self._send(win, len(win.sent))
            n += 1
        self.stats["early"] += n
        return n

    def take(self, layer: int, rows: Sequence[int], T: int) -> Optional[Window]:
        """The call that computes ``rows``: the window that was begun with just these, or one of its own. None = there are no groups, the call makes its buffers itself."""
        win, self._win = self._win, None
        if win is not None and self.bufs and on() and win.layer == int(layer) and win.asked == [int(r) for r in rows]:
            return win
        if not len(rows) or not self._ready(layer, T, rows[0], again=True):
            return None
        return self._window(layer, rows)

    def _window(self, layer: int, rows: Sequence[int]) -> Window:
        """The call's window; what went ahead for it are its first waves, but one of which it asks for nobody."""
        k, waves = self._kept, []
        if k is not None and k.layer <= int(layer):
            self._kept, mine = None, {int(r) for r in rows}
            waves = [w for w in k.waves if mine.intersection(w.rows)] if k.layer == int(layer) and self._good(k) else []
            self.ahead.note(len(k.rows), sum(len(mine.intersection(w.rows)) for w in waves), all(w.event is None or bool(w.event.query()) for w in k.waves), self.most_ahead())
            if waves:                           # what is loaded now goes into the groups behind them, round to them again when they have been computed. (The turn may stand elsewhere: a wave of nobody's behind them,
                self._next = (waves[-1].group + 1) % len(self.bufs)         #  or the last window loaded something else after they had gone)
        return Window(layer, rows, self.size, self.cs._ca_picked(layer), waves)

    def wave(self, win: Window, i: int) -> Tuple[int, Any]:
        """(group, event behind its copies) of the window's ``i``-th wave: under way already, or sent now."""
        if i not in win.sent:
            self._send(win, i)
        return win.sent[i]

    def _send(self, win: Window, i: int) -> None:
        win.sent[i] = self._copy(win.layer, win.wave(i), win.picked)
        self.stats["waves"] += 1

    def _copy(self, layer: int, rows: Sequence[int], picked: Any = None) -> Tuple[int, Any]:
        """``rows`` into the group whose turn it is -> (group, event behind the copies)."""
        cs, g, t = self.cs, self._next, time.perf_counter()
        self._next = (g + 1) % len(self.bufs)
        if self._kept is not None and any(w.group == g for w in self._kept.waves):      # what is needed now never waits for what may be needed
            left = [w for w in self._kept.waves if w.group != g]
            self._kept = self._kept._replace(waves=left) if left else None
        event = cs._copy_wave(cs.arenas[layer], rows, self.bufs[g], self.consumed[g], stream=cs._copy_stream, picked=picked)
        cs._iss_add("copy", t)
        return g, event

    # -- the window to come (FORMHP-HEAT-AHEAD)
    def _good(self, k: Kept) -> bool:
        """Are the bytes still those experts'? By the version of the table, and only by one that can be read then and now: the scales alone tell nothing where every expert has the same ones (EXL3: 1.0)."""
        now, experts = self.cs.table_version(), self.cs.arenas.get(k.layer) or []
        return now is not None and now == k.version and all(self.cs._plan_snapshot(experts, w.rows) == w.scales for w in k.waves)

    def most_ahead(self) -> int:
        """Experts that go ahead of a window at the most."""
        return self.size * max(1, self._front)

    def here(self, layer: int) -> List[int]:
        """The rows of ``layer`` that went ahead and are still what they were: the split of the window leaves them to this card."""
        k = self._kept
        return list(k.rows) if k is not None and k.layer == int(layer) and self._good(k) else []

    def send_ahead(self, layer: int, rows: Sequence[int]) -> int:
        """The window in front of ``layer`` is over. ``rows`` = what ``layer`` will most likely ask for, the surest first: as many as :class:`formhp_heat_ahead.Ahead` lets go set out. -> how many"""
        cs = self.cs
        experts = cs.arenas.get(int(layer)) or []
        rows = [int(r) for r in rows if 0 <= int(r) < len(experts)][: self.ahead.many(self.most_ahead())]
        if not rows or len(self.bufs) < 2 or not state()[1] or self._form != (tuple(experts[rows[0]].gu.shape), tuple(experts[rows[0]].down.shape)):
            return 0
        parts = [rows[i : i + self.size] for i in range(0, len(rows), self.size)]
        version, scales = cs.table_version(), [cs._plan_snapshot(experts, p) for p in parts]
        if version is None:                     # (nobody could tell later whose bytes they are)
            return 0
        if self._kept is not None:              # the window it went ahead for asked this card for nothing
            self.ahead.note(len(self._kept.rows), 0, True, self.most_ahead())
            self._kept = None
        self._kept = Kept(int(layer), [Went(p, *self._copy(int(layer), p), s) for p, s in zip(parts, scales)], version)
        return len(rows)


def parts_of(form: Tuple[Any, Any]) -> Tuple[int, int]:
    """Bytes of an expert's two parts in a buffer, by their shapes."""
    a, b = (max(1, math.prod(int(n) for n in shape)) for shape in form)
    return a, b


def bytes_of(form: Tuple[Any, Any]) -> int:
    return sum(parts_of(form))


#: bytes by which torch's unused memory comes and goes beside the rounds
SOME = 8 << 20


def _pool_pass() -> int:
    """The number the pool pass under way will have (``formhp_pfpool.last_pass``), 0 = there is none."""
    pp = sys.modules.get("flliper.srt.formhp_pfpool")
    return int(pp.last_pass()["id"]) + 1 if pp is not None and pp.active() else 0


def _reserved() -> int:
    """Bytes torch has of the driver; 0 = nobody can say."""
    from flliper.srt import formhp_short_room as sr

    st = sr.cache_stats()
    return 0 if st is None else int(st[0])


def _cache() -> Optional[Tuple[int, int]]:
    """(bytes torch has given back to the driver since the start, bytes it holds unused); None = nobody can say."""
    from flliper.srt import formhp_short_room as sr

    st = sr.cache_stats()
    return None if st is None else (int(st[2]), int(st[0]) - int(st[1]))


def _staged(n: int, ring: bool, drawn: Optional[int] = None) -> None:
    cf = sys.modules.get("flliper.srt.formhp_chunk_fit")
    if cf is not None:
        cf.note_short_stage(int(n), ring, drawn)


def note_buffers(bufs: Sequence[Tuple[torch.Tensor, torch.Tensor]]) -> None:
    """A call has made its buffers itself."""
    _staged(sum(int(t.numel()) * int(t.element_size()) for b in bufs for t in b), False)


def _caught(exc: BaseException) -> None:
    try:                                        # a caught OOM is no OOM step (formhp_vram_ledger.oom_caught)
        from flliper.srt import formhp_vram_ledger as _fvl

        _fvl.oom_caught(MARK, exc)
    except Exception:  # noqa: BLE001 -- an instrument
        pass
