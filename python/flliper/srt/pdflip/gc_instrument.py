# SPDX-License-Identifier: Apache-2.0
"""GC instrument and optional gc.freeze() for the scheduler (rank) processes.

Part FR (26.09.) found three single-rank D-round stalls of ~0.5 s; candidate:
a Python generation-2 collection on that rank's scheduler.  Upstream arms
``--gc-warning-threshold-secs`` only in the TokenizerManager process
(``managers/tokenizer_manager.py``), i.e. not where a D round can stall.

* ``server_args.gc_warning_threshold_secs > 0``: the same warning callback
  (``utils.common.configure_gc_warning``) is armed in every scheduler once the
  scheduler is up (boot-time collections during weight load are not the
  question).  Default 0.0 -> nothing, as upstream.
* ``FLLIPER_PDFLIP_GC_FREEZE=1`` (launcher ``--d-gc-freeze on`` / ``--p-gc-freeze
  on``, and the nextflash and qwen27b rows' group switch defaults for P and D): one
  ``gc.freeze()`` at the same point -- after every runner in the process has
  captured its CUDA graphs -- so later gen-2 passes no longer walk the boot
  objects.  Unset -> nothing, EXCEPT on a Form B process (``FLLIPER_FORMHP`` on;
  nemochonk-1220 v18): there unset freezes, only "0" keeps it off.
* FORMHP-GC-QUIET (``FLLIPER_FORMHP_GC_QUIET``, on): in the processes of a Form B server no full pass starts by itself in the middle of the work any more; it runs
  where nobody waits for it and freezes what is left (:class:`Quiet`).
* the GC clock (nemochonk-1220 v18 / v18c): every collection timed (``clock_now``), hooked
  by the buffer-swap executor of a Form B host (its scans name the GC time inside them),
  counted from the freeze on (v18b); ``arm_after_boot`` hooks no callback of its own.

NF 13.10. (boot b60520f01d, 11 of 455 flips over 6 s, max 9.2 s): a gen-2 pass
over the ~1.12 M never-frozen boot objects took 4.4-5.4 s on PP0/PP1 once the
cold heap had been swapped out (host pswpin 270-565 MiB in those seconds); the
pass holds the GIL, so the P leg stood still and D waited in its collect
(``done/nf-flip-langsam-analyse-1013.md``).  The freeze takes the boot heap out
of every later pass; the marker below names what was frozen per rank.

TWO TRAPS, both covered by tests:

* CPython 3.12 parks its immortal objects in the permanent generation on every
  collection (375 measured on a bare interpreter after ``gc.collect()``), so
  ``gc.get_freeze_count() > 0`` is NOT "someone froze" (b25e417304).  A freeze
  counts as present only from :data:`FOREIGN_FREEZE_MIN` objects (a real freeze
  of a scheduler process is ~800k); a rank that already carries one is left
  alone and the marker says so.
* a later CUDA-graph capture (``base_cuda_graph_runner.freeze_gc``) used to end
  in ``gc.unfreeze()`` -- which hands the WHOLE permanent generation back, this
  freeze included, followed by a full collection over 1.1 M objects, i.e. the
  stall itself, inside a flip.  The runner now asks
  :func:`permanent_generation_populated` and leaves a populated permanent
  generation alone.
"""

from __future__ import annotations

import gc
import logging
import os
import time
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

FREEZE_ENV = "FLLIPER_PDFLIP_GC_FREEZE"

#: the per-rank line of the after-boot freeze (the metal criterion: ``frozen``
#: ~ 1.1 M, ``gen2_after`` a few thousand, and no LONG GARBAGE COLLECTION line
#: over a second afterwards).
FREEZE_MARKER = "GC-FREEZE"

#: Above this many objects the permanent generation holds a real freeze;
#: below it, only the immortals CPython 3.12 parks there itself (375 measured
#: after a bare ``gc.collect()``).  Same value as ``model_loader/load_gc.py``
#: ``_FOREIGN_FREEZE_MIN`` (a test pins the two together).
FOREIGN_FREEZE_MIN = 20000


#: 30.09. (NF y3z ep52, PP0 5.4 s process-wide still): the group env that
#: arms the warning without the CLI flag -- the launcher sets it for P.
WARN_ENV = "FLLIPER_PDFLIP_GC_WARN_SECS"
P_GC_WARN_DEFAULT_S = 0.5


def warn_secs_from_env(env: Optional[Mapping[str, str]] = None) -> float:
    """``FLLIPER_PDFLIP_GC_WARN_SECS`` as seconds (0.0 = off or unparsable)."""
    if env is None:
        from flliper.srt.environ import envs

        try:
            v = float(envs.FLLIPER_PDFLIP_GC_WARN_SECS.get() or 0.0)
        except (TypeError, ValueError):
            return 0.0
    else:
        try:
            v = float(str(env.get(WARN_ENV, "") or "0").strip() or 0.0)
        except ValueError:
            return 0.0
    return v if v > 0.0 else 0.0


#: the Form B layout switch (environ.FLLIPER_FORMHP, set by the launcher's --formhp mode)
FORMHP_ENV = "FLLIPER_FORMHP"


def freeze_requested(env: Optional[Mapping[str, str]] = None) -> bool:
    """``FLLIPER_PDFLIP_GC_FREEZE``: "1" freezes, "0" never does. nemochonk-1220 (v100 v18): UNSET on a Form B process
    (``FLLIPER_FORMHP`` on) freezes too -- the Form B scheduler thread runs the decode's round boundaries, and a generation-2 pass over the
    never-frozen boot heap halted it: candidate 11a2cb6806 "FORMHP-BUFSWAP SLOW-SCAN ms=437.7 cpu_ms=437.0 inputs_ms=0.7 est_ms=1.2
    launch_ms=433.0 (launch calls 4, launched 0)" in launches whose timed steps took 2 ms (``xchg_ready_ms_sum`` +0.2, ``host_land_ms_sum``
    +1.3, ``peer_lease_ms_sum`` +0.1, ``xchg_post_ms_sum`` +0.7 in that minute; 532 launch calls before it in 171 ms), every peer waiting
    "wall_ms=.../436.37", the boot without a freeze or a GC warning ("gc_warning_threshold_secs=0.0"). Unset elsewhere: nothing, as before."""
    e = env if env is not None else os.environ
    v = str(e.get(FREEZE_ENV, "") or "").strip()
    if v:
        return v == "1"
    return str(e.get(FORMHP_ENV, "") or "").strip().lower() in ("1", "true", "yes", "on")


# --- nemochonk-1220 (v100 v18): the GC clock -------------------------------------------------------------------------------------------
#: every collection of the interpreter, timed on the thread that runs it (``gc.callbacks``; a collection holds the GIL, so one start / stop pair
#: is open at a time). Readers: the buffer-swap executor's scans (SLOW-SCAN gc_ms / gc2, the FORMHP-BUFSWAP line's gc_* fields). A pause above
#: :data:`CLOCK_LONG_MS` is counted apart.
CLOCK_LONG_MS = 50.0
#: nemochonk-1220 (v20): a generation-2 pass above this many ms marks a
#: refreeze for the next replay launch (:func:`refreeze_if_due`), at most REFREEZE_MAX times a boot (0 = never) -- front_gc_guard.REFREEZE_MS / _MAX.
#: Device 057e550b1c (20.12.): after the boot freeze the gen-2 passes took 21-34.5 ms ("gc2_n=24 ... gc2_max_ms=34.5 gc2_last_ms=21.5"), one a 45 s,
#: walking what the process kept since the boot -- each a halt of the scheduler thread; frozen, the next pass skips them.
REFREEZE_MS = float(os.environ.get("FLLIPER_FORMHP_GC_REFREEZE_MS", "") or 20.0)
REFREEZE_MAX = int(float(os.environ.get("FLLIPER_FORMHP_GC_REFREEZE_MAX", "") or 8))
_CLOCK: dict = {"t0": None, "gen": 0, "n": 0, "n2": 0, "ms": 0.0, "ms2": 0.0, "max_ms": 0.0, "max2_ms": 0.0, "last2_ms": 0.0, "long": 0,
                "frozen": 0, "refreezes": 0, "refreeze_due_ms": 0.0, "refreeze_capped": 0}


def _clock_cb(phase: str, info: Mapping[str, object]) -> None:
    try:
        if phase == "start":
            _CLOCK["t0"] = time.perf_counter()
            _CLOCK["gen"] = int(info.get("generation", 0) or 0)
            return
        t0 = _CLOCK["t0"]
        if phase != "stop" or t0 is None:
            return
        _CLOCK["t0"] = None
        ms = (time.perf_counter() - float(t0)) * 1000.0
        _CLOCK["n"] += 1
        _CLOCK["ms"] += ms
        _CLOCK["max_ms"] = max(float(_CLOCK["max_ms"]), ms)
        if int(_CLOCK["gen"]) >= 2:
            _CLOCK["n2"] += 1
            _CLOCK["ms2"] += ms
            _CLOCK["max2_ms"] = max(float(_CLOCK["max2_ms"]), ms)
            _CLOCK["last2_ms"] = ms
            if ms > REFREEZE_MS and int(_CLOCK.get("frozen", 0)) > 0:      # (v20) only where the boot froze: its survivors at the next launch
                _CLOCK["refreeze_due_ms"] = max(float(_CLOCK.get("refreeze_due_ms", 0.0) or 0.0), ms)
        if ms > CLOCK_LONG_MS:
            _CLOCK["long"] += 1
    except Exception:  # noqa: BLE001 -- a clock never breaks a collection
        pass


def clock_on() -> bool:
    """Hook the GC clock once (idempotent). -> True when it is hooked."""
    try:
        if _clock_cb not in gc.callbacks:
            gc.callbacks.append(_clock_cb)
        return True
    except Exception:  # noqa: BLE001
        return False


def clock_reset() -> None:
    """(v18b) the clock's counters back to zero (the hook stays): called by :func:`freeze_after_boot` right after the freeze, so the clock and every
    reader of it (the FORMHP-BUFSWAP line's gc_long / gc2_max_ms) count the collections of the frozen process only."""
    for k in ("n", "n2", "long", "refreezes", "refreeze_capped"):
        _CLOCK[k] = 0
    for k in ("ms", "ms2", "max_ms", "max2_ms", "last2_ms", "refreeze_due_ms"):
        _CLOCK[k] = 0.0


def refreeze_if_due() -> Optional[int]:
    """nemochonk-1220 (v20): after a generation-2 pass above :data:`REFREEZE_MS` (the GC clock marked it) freeze its survivors -- every object the
    collector tracks now -- with one ``gc.freeze()`` (O(1): the generations' lists are spliced onto the permanent one), at most :data:`REFREEZE_MAX`
    times a boot and only where the boot froze (:func:`freeze_after_boot`; ``FLLIPER_PDFLIP_GC_FREEZE=0`` keeps both off). The count ``+n`` is
    ``len(gc.get_objects())`` of the UNFROZEN heap (what the triggering pass walked) -- never the frozen list (``gc.get_freeze_count`` walks it, v18d).
    Called right after a replay launch (``CascadeSwapDriver.after_launch``), beside the GPU round. The price, as in front_gc_guard: a cycle among the
    frozen objects that later becomes garbage is never collected -- bounded by the cap. -> objects frozen now, or None."""
    due = float(_CLOCK.get("refreeze_due_ms", 0.0) or 0.0)
    if due <= 0.0:
        return None
    _CLOCK["refreeze_due_ms"] = 0.0
    if int(_CLOCK.get("frozen", 0)) <= 0:
        return None
    if int(_CLOCK.get("refreezes", 0)) >= REFREEZE_MAX:
        _CLOCK["refreeze_capped"] = int(_CLOCK.get("refreeze_capped", 0)) + 1
        return None
    t0 = time.perf_counter()
    n = objects_tracked()
    gc.freeze()
    cost_ms = (time.perf_counter() - t0) * 1000.0
    _CLOCK["refreezes"] = int(_CLOCK.get("refreezes", 0)) + 1
    _CLOCK["frozen"] = int(_CLOCK.get("frozen", 0)) + int(n)
    logger.info("GC-REFREEZE frozen=+%d nach %.1f ms (refreeze %d/%d, frozen now %d, count + freeze %.1f ms beside the GPU round; the next "
                "generation-2 pass skips them -- front_gc_guard's refreeze for the Form B scheduler)", int(n), due, int(_CLOCK["refreezes"]),
                REFREEZE_MAX, int(_CLOCK["frozen"]), cost_ms)
    return int(n)


# --- FORMHP-GC-QUIET: the full pass where nobody waits for it --------------------------------------------------------------------------
QUIET_ENV, QUIET_MARK = "FLLIPER_FORMHP_GC_QUIET", "FORMHP-GC-QUIET"
#: passes of generation 1 after which CPython starts a full one by itself after all (its own number: 10): the net for a process whose loop calls none of the functions below for a long time
QUIET_NET = 5000
#: a loop is idle once it has had no work for so long; with work all the time the pass runs at most this often; one line of it a minute, and at once for a long one
QUIET_AFTER_S, QUIET_BUSY_S, QUIET_SAY_S = 0.3, 120.0, 60.0


def memory_mib() -> Tuple[int, int]:
    """(memory of its own, of it in the swap) of this process in MiB, as the kernel counts it; (-1, -1) where it cannot be read."""
    got = {}
    try:
        with open("/proc/self/status", encoding="ascii", errors="replace") as f:
            for line in f:
                if line.startswith(("RssAnon:", "VmSwap:")):
                    got[line[:7]] = int(line.split()[1]) // 1024
        return got["RssAnon"] + got["VmSwap:"], got["VmSwap:"]
    except (OSError, KeyError, ValueError, IndexError):
        return -1, -1


class Quiet:
    """One process's full collections.

    A full pass walks every object that is not frozen, with the interpreter's lock held. CPython starts one whenever enough young passes went by, wherever the program is, and each walks everything built
    since the last freeze once more. On the Qwen (state bea1fae7ff, eight sessions) that were 387 passes in the first 32 minutes, 23 s in all: 21 ms each at first and 40 to 50 once the freezes behind a long
    one were used up (:data:`REFREEZE_MAX`), 137 at the most on other days and 455 on a host whose heap lay in the swap. They freed a few hundred objects each.

    Here CPython's own full pass is off (the young ones stay). Ours runs when one would be due by CPython's own count and the process has had no work for :data:`QUIET_AFTER_S`; with work all the time, at most
    every :data:`QUIET_BUSY_S`, where the loop says that it costs least (:func:`round_tick`). It collects first and freezes what is left, every time: nothing that is garbage by then is kept, no object is
    walked twice, so a pass is as long as what was built since the last one, however long the server runs. The price: a ring of objects that becomes garbage after it was frozen stays. The line says how
    much memory the process has and how much more than at the start."""

    def __init__(self, name: str, clock: Callable[[], float] = time.monotonic):
        self.name, self.clock, self.text = name, clock, None  # type: Tuple[str, Callable[[], float], Optional[str]]
        self.orig: Optional[Tuple[int, int, int]] = None      # CPython's thresholds while ours stand
        self.seq: Any = None
        self.since = self.last = clock()
        self.passes = {"idle": 0, "busy": 0}
        self.longest = {"idle": 0.0, "busy": 0.0}
        self.ms, self.objects, self.garbage = 0.0, 0, 0
        self.said: Optional[float] = None
        self.memory = memory_mib()[0]

    # -- the switch ------------------------------------------------------------------------------------------------------------------------
    def follow(self) -> bool:
        """The switch, also while the process serves; True = the full pass is ours."""
        text = os.environ.get(QUIET_ENV, "")
        if text != self.text:
            self.text = text
            want = text.strip().lower() not in ("0", "off", "no", "false")
            if want and self.orig is None:
                from flliper.srt.pdflip.front_gc_guard import supported

                ok, why = supported()
                if ok:
                    self.orig, self.last = tuple(gc.get_threshold()), self.clock()
                    gc.set_threshold(self.orig[0], self.orig[1], QUIET_NET)
                logger.info("%s %s: %s", QUIET_MARK, self.name, f"no full pass in the middle of the work any more (thresholds {self.orig} -> {gc.get_threshold()}): once there was no work for {QUIET_AFTER_S:g} s, "
                            f"or every {QUIET_BUSY_S:g} s at the most ({QUIET_ENV}=0 = as before)" if ok else f"off, {why}: CPython's own schedule stays")
            elif not want and self.orig is not None:
                gc.set_threshold(*self.orig)
                self.orig = None
                logger.info("%s %s: off by %s=%s, CPython's own schedule again", QUIET_MARK, self.name, QUIET_ENV, text)
        return self.orig is not None

    # -- when ------------------------------------------------------------------------------------------------------------------------------
    def due(self) -> bool:
        """CPython would have started a full pass by now."""
        return self.orig is not None and gc.get_count()[2] > self.orig[2] and gc.isenabled()

    def idle(self, seq: Any = None) -> bool:
        """A step of a loop without work. ``seq``: whatever changes with every piece of work; None = the caller has waited long enough itself. True = a pass ran."""
        if not self.follow():
            return False
        if seq is not None:
            now = self.clock()
            if seq != self.seq:
                self.seq, self.since = seq, now
            if now - self.since < QUIET_AFTER_S:
                return False
        return self.due() and self.run("idle")

    def busy(self) -> bool:
        """A step of a loop at work, at the place where a pause costs least. True = a pass ran."""
        return self.due() and self.clock() - self.last >= QUIET_BUSY_S and self.run("busy")

    # -- the pass --------------------------------------------------------------------------------------------------------------------------
    def run(self, why: str) -> bool:
        t0 = time.perf_counter()
        garbage = gc.collect()
        kept = objects_tracked(2)
        gc.freeze()
        ms = (time.perf_counter() - t0) * 1000.0
        now = self.last = self.clock()
        self.passes[why] += 1
        self.longest[why] = max(self.longest[why], ms)
        self.ms, self.objects, self.garbage = self.ms + ms, self.objects + kept, self.garbage + garbage
        _CLOCK["frozen"], _CLOCK["refreezes"], _CLOCK["refreeze_due_ms"] = int(_CLOCK.get("frozen", 0)) + kept, int(_CLOCK.get("refreezes", 0)) + 1, 0.0
        if self.said is None or now - self.said >= QUIET_SAY_S or ms >= CLOCK_LONG_MS:
            self.said = now
            mem, swap = memory_mib()
            logger.info("%s %s: a full pass %s, %.1f ms: %d new objects put aside, %d were garbage | since the start: %d without work (longest %.1f ms), %d under load (longest %.1f ms), %.0f ms in all, "
                        "%d objects put aside, %d were garbage | memory %d MiB (%+d since the start), %d of it in the swap", QUIET_MARK, self.name, "without work" if why == "idle" else "under load", ms, kept,
                        garbage, self.passes["idle"], self.longest["idle"], self.passes["busy"], self.longest["busy"], self.ms, self.objects, self.garbage, mem, mem - self.memory, swap)
        return True


#: this process's, made with the freeze behind its start; None = CPython's own schedule (any process but a Form B server's)
_QUIET: Optional[Quiet] = None
_QUIET_SAID = [False]


def quiet_start(name: str, env: Optional[Mapping[str, str]] = None) -> Optional[Quiet]:
    """Behind the freeze at the end of the start. The thresholds change at the first call of a loop below: a process whose loop has none keeps CPython's schedule."""
    global _QUIET
    e = os.environ if env is None else env
    formb = str(e.get(FORMHP_ENV, "") or "").strip().lower() in ("1", "true", "yes", "on")
    _QUIET = Quiet(name) if formb and freeze_requested(env) else None
    return _QUIET


def _quiet(call: Callable[[Quiet], bool]) -> bool:
    q = _QUIET
    if q is None:
        return False
    try:
        return bool(call(q))
    except Exception as exc:  # noqa: BLE001 -- the collector never ends a loop
        if not _QUIET_SAID[0]:
            _QUIET_SAID[0] = True
            logger.warning("%s %s: %s: %s (named once)", QUIET_MARK, q.name, type(exc).__name__, exc)
        return False


def quiet_due() -> bool:
    """A pass waits for a moment without work."""
    return _quiet(lambda q: q.follow() and q.due())


def quiet_idle(seq: Any = None) -> bool:
    """:meth:`Quiet.idle` of this process."""
    return _quiet(lambda q: q.idle(seq))


def partner_idle(wake: Any, mark: int) -> bool:
    """In front of a partner's block, the host has said that it has no work: a pass that is due runs once nothing has come for :data:`QUIET_AFTER_S` (``wake.still``)."""
    return _quiet(lambda q: q.follow() and q.due() and wake.still(mark, QUIET_AFTER_S) and q.run("idle"))


def round_tick() -> None:
    """Once a round, beside the card's work: the pass under load when it is due, or the refreeze of before where the full pass is CPython's."""
    if _quiet(lambda q: q.follow()):
        _quiet(lambda q: q.busy())
    else:
        refreeze_if_due()


def clock_now() -> dict:
    """A copy of the clock: collections ``n`` / gen-2 ``n2``, their ms ``ms`` / ``ms2``, the longest ``max_ms`` / ``max2_ms``, the newest gen-2 pass
    ``last2_ms``, pauses above :data:`CLOCK_LONG_MS` ``long``, the objects the freeze took ``frozen`` (counted once by :func:`freeze_after_boot`).
    O(1): no heap walk (v18d)."""
    return {k: v for k, v in _CLOCK.items() if k not in ("t0", "gen")}


def objects_tracked(generation: Optional[int] = None) -> int:
    """How many objects the collector tracks (``generation``: in that one). NOT ``len(gc.get_objects())``: between the two calls the interpreter may hand its lock on, and the list
    still holds every object -- also the tuple another thread is just building, which must have no second owner: "SystemError: tupleobject.c:909: bad argument to internal function"
    in THAT thread. Here both calls happen inside C, and the list is gone before anybody else runs."""
    return next(map(len, map(gc.get_objects, (generation,))))


def permanent_generation_populated() -> bool:
    """True when the permanent generation holds a REAL freeze (>=
    :data:`FOREIGN_FREEZE_MIN` objects) -- not the 3.12 immortals."""
    try:
        return gc.get_freeze_count() >= FOREIGN_FREEZE_MIN
    except Exception:  # noqa: BLE001 - an unreadable count is "nobody froze"
        return False


def _frozen_by_the_template() -> int:
    """Objects this process was forked with, frozen already (srt/rank_template.py: its imports). They stay frozen: nobody here may ``gc.unfreeze()`` them, so
    :func:`permanent_generation_populated` counts them; the boot's own freeze comes on top."""
    import sys

    return int(getattr(sys.modules.get("flliper.srt.rank_template"), "FROZEN", 0) or 0)


def rank_label(tp_rank: int, pp_rank: Optional[int] = None) -> str:
    return f"PP{pp_rank}TP{tp_rank}" if pp_rank is not None else f"TP{tp_rank}"


def freeze_after_boot(tp_rank: int, pp_rank: Optional[int] = None) -> bool:
    """One ``gc.collect()`` (nothing already garbage gets frozen) and one
    ``gc.freeze()``, then the ``GC-FREEZE frozen=<n> gen2_after=<m> rank=<r>``
    line.  Returns True when it froze; a rank whose permanent generation
    already holds a real freeze is left alone (False, and the line says so)."""
    label = rank_label(tp_rank, pp_rank)
    if permanent_generation_populated() and gc.get_freeze_count() - _frozen_by_the_template() >= FOREIGN_FREEZE_MIN:
        logger.info(
            "%s skipped rank=%s: %d objects already frozen (a second freeze adds nothing "
            "and gc.unfreeze() could not give back only one part)",
            FREEZE_MARKER, label, gc.get_freeze_count(),
        )
        return False
    t0 = time.perf_counter()
    gc.collect()
    collect_ms = (time.perf_counter() - t0) * 1000.0
    gen2_before = objects_tracked(2)
    gc.freeze()
    frozen = gc.get_freeze_count()
    gen2_after = objects_tracked(2)
    logger.info(
        "%s frozen=%d gen2_after=%d rank=%s gen2_before=%d collect_ms=%.0f",
        FREEZE_MARKER, frozen, gen2_after, label, gen2_before, collect_ms,
    )
    # nemochonk-1220 (v18b): the GC clock counts from the freeze on -- the collection the freeze itself runs (0.35-0.49 s per rank on the device,
    # 11a2cb6806 betrieb "LONG GARBAGE COLLECTION DETECTED | Generation 2 | Duration: 0.4205s") and the boot's collections before it
    # are no pause of the serving process; left in, every boot read gc_long >= 1 and gc2_max_ms ~ 400 (named on the GC-FREEZE line instead)
    clock_reset()
    # (v18d) the frozen count, counted HERE once: gc.get_freeze_count() walks the permanent generation's list -- no reader may ask it per round
    _CLOCK["frozen"] = int(frozen)
    return True


def freeze_front(name: str, env: Optional[Mapping[str, str]] = None) -> bool:
    """qwen-1224: the same freeze for the two processes every answer passes through -- the tokenizer manager with the HTTP server, the detokenizer --, as soon as they hold what they serve with, in front of the
    weights' loading. Start 15d (66d275a49b), 24.12.2026, a question of 476 new tokens: done on the card after 0.6 s, its first token out after 2.9 ("TOKENIZER-LOOP-LAG max_ms=2252"; role=tokenizer
    swap_mib=707 -> 411, d_majflt=44695). The loading had pushed 0.8 GB of this process into the swap, and its first full pass over 5 M objects read them back page by page; the next question waited 1.6 s for the
    detokenizer's (d_majflt=20352). Once after every start (15c: 2 025 ms), to whoever asks then."""
    if not freeze_requested(env):
        return False
    t0 = time.perf_counter()
    gc.collect()
    n = objects_tracked()
    gc.freeze()
    logger.info("%s frozen=%d process=%s in %.0f ms (no full pass walks them again)", FREEZE_MARKER, n, name, (time.perf_counter() - t0) * 1e3)
    quiet_start(name, env)
    return True


def arm_after_boot(server_args, tp_rank: int, env: Optional[Mapping[str, str]] = None,
                   pp_rank: Optional[int] = None) -> dict:
    """Called once per scheduler process right after the Scheduler exists.
    Returns what was armed ({'warn': secs|None, 'freeze': bool}) for tests. nemochonk-1220 (v18c): it hooks NO GC clock of its own -- the clock is
    hooked by the process that reports it (the buffer-swap executor of a Form B host, at its construction); here only the warning's callback, when
    asked (test_pdflip_d_reshard_seg_0926 pins the count: none off, exactly one with the warning)."""
    out = {"warn": None, "freeze": False}
    thr = float(getattr(server_args, "gc_warning_threshold_secs", 0.0) or 0.0)
    if thr <= 0.0:
        thr = warn_secs_from_env(env)  # 30.09.: P's default via the launcher
    if thr > 0.0:
        from flliper.srt.utils.common import configure_gc_warning

        configure_gc_warning(thr)
        out["warn"] = thr
        logger.info("PDFLIP-GC warn armed in scheduler TP%d: collections > %.3f s are logged", tp_rank, thr)
    if freeze_requested(env):
        out["freeze"] = freeze_after_boot(tp_rank, pp_rank)
        quiet_start(rank_label(tp_rank, pp_rank), env)
    return out
