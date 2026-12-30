# SPDX-License-Identifier: Apache-2.0
"""formhp-image-exec-1130 (383), step 2 of the image phase: the ORDER in which the 5090 is given to the image part and taken back -- an executor over
injected hands (no torch, no scheduler import; the wiring into the scheduler process is step 3).


THE ORDER (scheduler thread of rank 0, the server fully idle -- the entry gate of ``formhp_image_phase`` holds text back):

  BEGIN  1. read the card (free bytes, what each source can give) and PLAN (``formhp_image_phase.plan_release``): the feasibility check. A plan
            that is short changes nothing and refuses by name.
         2. the continuous expert exchange stands clear (its loads in flight write into rows the room is about to take).
         3. THE ROOM: the Hauptverteiler is asked with the image part's need and decides the room (``formhp_chunk_fit.ChunkFit.lend_extern``:
            need - free - pool, whole slots, at most its ceiling) -- the memory distributor distributes the memory.
         4. the card is READ; what is still missing below need + the hard line leaves as DENSE weights in ONE release (``DenseFree`` holds one
            release at a time): the mirrored block first, then whole layers of the rest into the spill file.
         5. the card is READ AGAIN: fewer free bytes than need + the hard line = the phase is taken back and refused with both numbers -- the
            image part is never loaded into a card that is short (an OOM is a booking error).
         6. the need is BOOKED with the Hauptverteiler; the image model loads.
  SERVE  one image per call; a failed image answers its request and leaves the phase standing.
  END    always in THIS order, whatever of BEGIN was reached (the order PF2b's episode end has proven at the device: the dense weights are home
         before the room's rows return): the model unloads, the booking goes, the dense weights come back (a reload that fails keeps the phase
         in ``restoring``: it is tried again at every tick and NOTHING under it is given back before it -- no row and no exchange over missing
         weights), the room goes back (the scheduler's own hand-back tick: rows and experts return by the ticks that follow, as after any
         prefill), the exchange goes on.
  A BEGIN that fails takes back every step it had taken, in that same order.
  ``begin(..., need_mib=N, load=False)`` is the DRY phase: the card is given and taken back without an image model (the instrument for the two
  ways' times).

The hands (``Hands``) are callables the wiring provides; each is named for what it does to the real server. Times of every step are kept
(``ImagePhaseExec.last``) and printed in ONE line per BEGIN / END -- the way back is the number asked for.

Fremdprojekte: keine gesucht -- die Reihenfolge ueber die eigenen Bausteine (Raum-Leihe, DenseFree, Hauptverteiler, Tausch-Ausfuehrer); das
Rueckgaengig-Machen in umgekehrter Reihenfolge ist das uebliche Muster (contextlib.ExitStack), hier ausgeschrieben, weil ein Schritt des Rueckwegs
scheitern und spaeter wiederholt werden darf."""

from __future__ import annotations

import dataclasses
import logging
import os
import time
import traceback
from typing import Any, Callable, Dict, Optional, Sequence

from flliper.srt import formhp_image_phase as IP

logger = logging.getLogger(__name__)

MARK = "FORMHP-IMAGE-PHASE"
#: s the exchange of experts between the cards may take to come to its end before a card is given. With nobody computing its last copies are over in
#: milliseconds, and it gives a card that does not answer up by itself after some seconds. Past it whoever asked for the card is refused by name
EXCHANGE_WAIT_S = 30.0


class ExchangeWait:
    """How long the end of the exchange has been waited for, over the idle ticks that looked for it. A look counts for a second at the most: between two of
    them the server may have computed for minutes."""

    def __init__(self) -> None:
        self.at: Optional[float] = None
        self.s = 0.0

    def over(self, now: float) -> bool:
        """It has something under way yet, at ``now``: has it been waited for long enough?"""
        if self.at is not None:
            self.s += min(1.0, now - self.at)
        self.at = now
        return self.s > EXCHANGE_WAIT_S


def where(exc: BaseException, frames: int = 8) -> str:
    """The innermost ``frames`` frames of ``exc`` as one line ("file:line function <- ..."), innermost first. (391) device Z1E27 30.11.:
    "BEGIN taken back: ... ValueError: invalid literal for int() with base 10: 'GPU-3a000004-...'" named WHAT failed in the image
    model's load and not WHERE -- a failure that is caught and answered must still be findable from the log of the boot it happened in."""
    try:
        tb = traceback.extract_tb(exc.__traceback__)[-int(frames):]
        return " <- ".join(f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in reversed(tb)) or "no frames"
    except Exception:  # noqa: BLE001 -- a note beside the answer
        return "frames unreadable"


class PhaseRefused(RuntimeError):
    """The phase was not begun (or was taken back): the card is as it was. The text is the reason for the request's answer."""


@dataclasses.dataclass
class Hands:
    """What the executor does to the server. Every callable may raise; ``free_mib`` / the source readings must not change anything."""

    free_mib: Callable[[], float]                                  # the card's free MiB now (the driver's, the allocator's cache given back first)
    sources: Callable[[], Sequence[IP.Source]]                     # what the card can give now (formhp_image_phase.host_sources of live readings)
    exchange_hold: Callable[[bool], None]                          # the continuous expert exchange stands clear (True) / goes on (False)
    exchange_idle: Callable[[], bool]                              # ... and has no load in flight any more
    room_ask: Callable[..., float]                                 # (need MiB[, full_arena]) the Hauptverteiler decides the room for this need -> MiB the room holds now;
    #                                                                full_arena=True (391): also the rows above a pass's ceiling (the source 'experts-rest')
    room_back: Callable[[], None]                                  # the room goes back (the hand-back tick; the rows return by the ticks that follow)
    dense_release: Callable[[bool, float], float]                  # (the mirrored block, MiB of the rest in whole layers into the spill file) -> MiB released
    dense_reload: Callable[[], None]                               # every released dense weight back at its address (raises when it cannot)
    book: Callable[[float], None]                                  # the Hauptverteiler holds this many MiB for the image part (0 = gone)
    model_need_mib: Callable[[int, int], float]                    # the image part's need on the card for an image of (width, height)
    model_load: Callable[[], Any]
    model_generate: Callable[..., Any]
    model_unload: Callable[[], Any]
    #: (399) the way back's LAST step, behind the exchange: the open hand-back of the phase's room is driven to its end -- every displaced expert is
    #: on the card again before the text server goes on (no CPU expert in the decode). None (test doubles, a server without the
    #: executor's gate) = the step is not registered: the rows return by the ticks that follow, as before.
    room_settle: Optional[Callable[[], Any]] = None
    #: (401) EDIT: (encoded reference images) -> (width, height) the image part produces when the request names no size. None = this
    #: server's image part cannot size an edit (an edit without a size is then refused by name). ``model_need_mib`` takes the number of
    #: reference images as an optional third argument, ``model_generate`` the keywords ``images`` and ``size_from_reference``.
    model_output_size: Optional[Callable[..., Any]] = None
    #: (416) WHO the phase is for: (the Hauptverteiler's consumer name of the room, the ledger's name of the booking); called with no
    #: argument = the image part (every image phase resets it). None = hands that know the image part only.
    set_consumer: Optional[Callable[..., None]] = None


#: the way back, always in this order (the docstring's END). 'experts' (399) stands behind 'exchange': the hand-back's fill runs like after every
#: prefill, with the exchange going on.
BACK_ORDER = ("model", "book", "dense", "room", "exchange", "experts")


class ImagePhaseExec:
    IDLE, HOLDING, OPEN, RESTORING = "idle", "holding", "open", "restoring"

    def __init__(self, hands: Hands, line_mib: float = IP.HARD_LINE_MIB, clock: Callable[[], float] = time.perf_counter):
        self.h = hands
        self.line_mib = float(line_mib)
        self.clock = clock
        self.state = self.IDLE
        self.plan: Optional[IP.ReleasePlan] = None
        self.need_mib = 0.0
        self._undo: Dict[str, Callable[[], Any]] = {}      # back steps registered so far, by name (run in BACK_ORDER)
        self._wait = ExchangeWait()
        self.consumer = ""                                 # (416) "" = the image part; else the consumer the open phase is for
        self.loaded = False
        self.last: Dict[str, Any] = {}
        self.counters: Dict[str, int] = {"begun": 0, "refused": 0, "taken_back": 0, "images": 0, "image_errors": 0, "ended": 0, "reload_retries": 0}

    # -- BEGIN --------------------------------------------------------------------------------------------------------------------
    def begin(self, width: int, height: int, need_mib: Optional[float] = None, load: bool = True,
              consumer: Optional[Sequence[str]] = None) -> bool:
        """-> True: the phase is open (the model is loaded). False: the exchange still has loads in flight -- call again at the next tick.
        Raises :class:`PhaseRefused` when the phase cannot be had, also when the exchange does not come to its end; the card is then as it was.
        ``need_mib`` / ``load=False``: the DRY phase -- this many MiB are made free and booked, no image model is asked or loaded.
        ``consumer`` (416): (room consumer, booking name) of a phase that is NOT the image part's (``formhp_vram_yield``: the card is
        given to another user of it); None = the image part."""
        if self.state == self.OPEN:
            return True
        if self.state == self.RESTORING:
            raise PhaseRefused(f"{MARK}: the last phase is still being taken back (the dense weights are not home yet)")
        t0 = self.clock()
        if self.state == self.IDLE:
            if not IP.enabled():
                raise PhaseRefused(f"{MARK}: switched off ({IP.ENV}=0)")
            self.consumer = str(consumer[0]) if consumer else ""
            _setc = getattr(self.h, "set_consumer", None)
            if _setc is not None:                  # (416) every phase says who it is for (an image phase resets a yield's names)
                _setc(*(tuple(consumer) if consumer else ()))
            try:
                need = float(need_mib) if need_mib is not None else float(self.h.model_need_mib(int(width), int(height)))
                plan = IP.plan_release(need, float(self.h.free_mib()), list(self.h.sources()), self.line_mib)
            except Exception as exc:  # noqa: BLE001 -- the image part cannot say its need / the card cannot be read: nothing was changed
                self.counters["refused"] += 1
                why = f"{MARK}: the phase cannot be planned ({type(exc).__name__}: {str(exc)[:240]})"
                logger.warning("%s", why)
                raise PhaseRefused(why) from exc
            if not plan.ok:
                self.counters["refused"] += 1
                logger.warning("%s", plan.line())
                raise PhaseRefused(plan.line())
            self.plan, self.need_mib = plan, need
            self.last = {"t_begin": t0, "steps": []}
            self._undo = {}
            self._undo["exchange"] = lambda: self.h.exchange_hold(False)
            self.h.exchange_hold(True)
            self.state, self._wait = self.HOLDING, ExchangeWait()
        if not self.h.exchange_idle():
            if not self._wait.over(self.clock()):
                return False
            self.counters["refused"] += 1
            why = (f"{MARK}: the exchange of experts between the cards has not come to its end within {EXCHANGE_WAIT_S:.0f} s: its copies need the rows "
                   f"that would go -- nothing is released, the exchange goes on")
            logger.warning("%s", why)
            self._take_back()
            raise PhaseRefused(why)
        plan = self.plan
        assert plan is not None
        want = self.need_mib + self.line_mib
        try:
            free = float(self.h.free_mib())
            if free < want:
                # a back step is registered BEFORE a step that can fail half-way (a refused lend may have lent a part, a release released a part)
                self._undo["room"] = self.h.room_back
                self._want_settle()
                self.last["room_mib"] = float(self._step("room out", lambda: self.h.room_ask(self.need_mib)) or 0.0)
                free = float(self.h.free_mib())
            self.last["free_after_room_mib"] = free
            if free < want:
                lack = want - free
                mirrored_mib = float(sum(s.mib for s in self.h.sources() if s.name == "dense-mirrored"))
                rest_mib = max(0.0, lack - mirrored_mib)
                self._undo["dense"] = self.h.dense_reload
                got = self._step("dense out", lambda: self.h.dense_release(mirrored_mib > 0.0, rest_mib))
                self.last["dense_released_mib"] = float(got or 0.0)
                free = float(self.h.free_mib())
            if free < want and float(sum(x.mib for x in self.h.sources() if x.name == "experts-rest" and x.built)) > 0.0:
                # (391) LAST: the rows a pass keeps for the decoding seats -- only what the room and the dense weights did not pay
                self._undo["room"] = self.h.room_back
                self._want_settle()
                self.last["room_mib"] = float(self._step("rest out", lambda: self.h.room_ask(self.need_mib, True)) or 0.0)
                free = float(self.h.free_mib())
            self.last["free_after_release_mib"] = free
            if free < want:
                raise PhaseRefused(f"{MARK}: after the release the card has {free:.0f} MiB free, the image part needs {self.need_mib:.0f} + the "
                                   f"line {self.line_mib:.0f} (room {self.last.get('room_mib', 0.0):.0f} MiB, dense "
                                   f"{self.last.get('dense_released_mib', 0.0):.0f} MiB given) -- on paper: {plan.line()}")
            self._undo["book"] = lambda: self.h.book(0.0)
            self._step("book", lambda: self.h.book(self.need_mib))
            if load:
                self._undo["model"] = self.h.model_unload        # a load that fails half-way has loaded something
                self._step("load", self.h.model_load)
        except Exception as exc:  # noqa: BLE001 -- whatever failed: the card goes back, the request is refused with the reason
            why = str(exc) if isinstance(exc, PhaseRefused) else f"{MARK}: {type(exc).__name__}: {str(exc)[:240]}"
            self.counters["taken_back"] += 1
            logger.warning("%s BEGIN taken back: %s", MARK, why)
            if not isinstance(exc, PhaseRefused):
                logger.warning("%s BEGIN failed at: %s", MARK, where(exc))
            self._take_back()
            raise PhaseRefused(why) from exc
        self.state = self.OPEN
        self.loaded = bool(load)
        self.counters["begun"] += 1
        self.last["begin_ms"] = (self.clock() - t0) * 1e3
        logger.info("%s BEGIN for %dx%d%s need=%.0f MiB: room %.0f MiB, dense %.0f MiB given, free now %.0f MiB | steps ms: %s | on paper: %s", MARK,
                    int(width), int(height), "" if load else f" (DRY: no image model{'; for ' + self.consumer if self.consumer else ''})",
                    self.need_mib, self.last.get("room_mib", 0.0),
                    self.last.get("dense_released_mib", 0.0), self.last.get("free_after_release_mib", -1.0), self._steps_txt(), plan.line())
        return True

    # -- SERVE --------------------------------------------------------------------------------------------------------------------
    def generate(self, prompt: str, width: int, height: int, **kw: Any) -> Any:
        if self.state != self.OPEN:
            raise PhaseRefused(f"{MARK}: no phase is open (state {self.state})")
        if not self.loaded:
            raise PhaseRefused(f"{MARK}: the open phase is a dry one (no image model was loaded)")
        t0 = self.clock()
        try:
            out = self.h.model_generate(prompt, width=int(width), height=int(height), **kw)
        except Exception:
            self.counters["image_errors"] += 1
            raise
        self.counters["images"] += 1
        self.last["image_ms"] = (self.clock() - t0) * 1e3
        return out

    # -- END ----------------------------------------------------------------------------------------------------------------------
    def end(self) -> bool:
        """-> True: the card is the text server's again. False: a step of the way back failed -- the phase stays ``restoring``, call again."""
        if self.state == self.IDLE:
            return True
        if self.state == self.RESTORING:
            self.counters["reload_retries"] += 1
        t0 = self.clock()
        self.last.setdefault("steps", [])
        self.last["steps"] = [s for s in self.last["steps"] if not s[0].startswith("back:")]
        ok = self._take_back()
        if ok:
            self.counters["ended"] += 1
            self.last["end_ms"] = (self.clock() - t0) * 1e3
            logger.info("%s END: the card is the text server's again in %.0f ms (priced %.0f ms) | steps ms: %s", MARK, self.last["end_ms"],
                        self.plan.back_ms if self.plan is not None else -1.0, self._steps_txt("back:"))
        return ok

    def _take_back(self) -> bool:
        """The registered back steps in :data:`BACK_ORDER`. A step that fails stops the way back THERE (what lies under it must not be given
        back before it: no rows and no exchange over missing dense weights); it and the rest stay registered."""
        for name in BACK_ORDER:
            fn = self._undo.get(name)
            if fn is None:
                continue
            try:
                self._step("back:" + name, fn)
            except Exception as exc:  # noqa: BLE001 -- named; tried again at the next call
                self.state = self.RESTORING
                logger.error("%s the way back stopped at '%s' (%s: %s) -- nothing under it is given back before it; tried again at the next tick", MARK,
                             name, type(exc).__name__, str(exc)[:200])
                return False
            del self._undo[name]
        self.state = self.IDLE
        self.loaded = False
        return True

    # -- helpers ------------------------------------------------------------------------------------------------------------------
    def _want_settle(self) -> None:
        """(399) A room was asked: its return is driven to its end as the way back's last step, where the hands can do that."""
        fn = getattr(self.h, "room_settle", None)
        if fn is not None:
            self._undo["experts"] = fn

    def _step(self, name: str, fn: Callable[[], Any]) -> Any:
        t0 = self.clock()
        try:
            return fn()
        finally:
            self.last.setdefault("steps", []).append((name, (self.clock() - t0) * 1e3))

    def _steps_txt(self, prefix: str = "") -> str:
        return " | ".join(f"{n[len(prefix):] if prefix else n} {ms:.0f}" for n, ms in self.last.get("steps", ())
                          if n.startswith(prefix) and (prefix or not n.startswith("back:"))) or "-"

    def status(self) -> Dict[str, Any]:
        return {"state": self.state, "need_mib": self.need_mib, "release_mib": self.plan.release_mib if self.plan is not None else 0.0,
                "undo": [n for n in BACK_ORDER if n in self._undo], **self.counters}
