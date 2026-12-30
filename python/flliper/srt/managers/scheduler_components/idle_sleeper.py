import logging
from typing import Dict, List, Optional, Tuple

import zmq

from flliper.srt.environ import envs
from flliper.srt import formhp_peerwake as _peerwake
from flliper.srt.observability.req_time_stats import real_time
from flliper.srt.platforms import current_platform

logger = logging.getLogger(__name__)

# step-up ladder. Read as: "after N consecutive idle ticks, poll for
# T milliseconds". The first rung is deliberately a ZERO-poll rung: while the
# server has only just gone idle the loop keeps its current spin behaviour
# byte-for-byte (no poll syscall at all), so a gap between two batches shorter
# than the first rung is indistinguishable from today. Only a loop that has
# been idle for the whole first rung starts to block.
#
#   ticks <=  32 : no poll        (~2 ms of real time -- legacy behaviour)
#   ticks <= 160 : poll   1 ms    (reached after ~2 ms idle)
#   ticks <= 288 : poll  10 ms    (reached after ~130 ms idle)
#   ticks >  288 : poll  50 ms    (reached after ~1.4 s idle, the cap)
#
# The cap is what bounds the cadence of everything the loop does per tick that
# is NOT woken by a socket (round counters, ladder samples, metrics): at the
# cap those still tick at ~20 Hz. It is deliberately far below the 1000 ms flat
# poll this class used before, because this fork has several per-tick consumers
# that a one-second park would visibly stall.
IDLE_POLL_LADDER: Tuple[Tuple[int, int], ...] = (
    (32, 0),
    (160, 1),
    (288, 10),
)
IDLE_POLL_CAP_MS = 50

#: formhp-idleloop-1112: the detached peers (formhp_peerwake) hear IDLE when this loop's OWN ladder has left the zero-poll rung AND the 1 ms rung -- i.e. the first
#: rung that parks the loop in a poll on its sockets (idle_ticks > this). A count of the loop's own idle iterations, not a clock; BUSY follows at the first
#: iteration with work (``reset``).
IDLE_RING_AFTER_TICKS = IDLE_POLL_LADDER[1][0]
#: formhp-idleloop-1112: the SAME count as a boot variable (``FLLIPER_FORMHP_PEER_IDLE_RING_TICKS``, default UNCHANGED = IDLE_RING_AFTER_TICKS = 160, no behaviour change): how many consecutive
#: idle iterations of the host loop pass before the detached peers are told IDLE. Smaller = the peers' armed spin is released sooner after a burst (less idle current, the first request
#: after a pause meets an un-armed peer: a longer first round). Read ONCE per IdleSleeper (a boot setting, a count -- never a clock); measured by peer_idle_ring_measure_1112.sh.
RING_TICKS_ENV = "FLLIPER_FORMHP_PEER_IDLE_RING_TICKS"


def ring_ticks(env=None) -> int:
    """The IDLE edge's tick count from ``FLLIPER_FORMHP_PEER_IDLE_RING_TICKS``: unset / empty -> IDLE_RING_AFTER_TICKS; an integer >= 1 -> that; anything else (not a number, < 1) ->
    the default, with a warning (never a silent odd value)."""
    import os

    raw = str((os.environ if env is None else env).get(RING_TICKS_ENV, "") or "").strip()
    if not raw:
        return IDLE_RING_AFTER_TICKS
    try:
        v = int(raw)
    except ValueError:
        v = 0
    if v < 1:
        logger.warning("%s=%r is not an integer >= 1: the default %d stays", RING_TICKS_ENV, raw, IDLE_RING_AFTER_TICKS)
        return IDLE_RING_AFTER_TICKS
    return v

#: formhp-idleloop-1112 (review A3): the state "work is queued but NOTHING is schedulable" (grant wait, HiCache drain, a prefix fetch) runs no batch and never reaches
#: ``maybe_sleep``; the loop spins at the zero-poll rung, so a peer armed by the last BUSY would hold its spin for the whole state. The scheduler reports that state as
#: an EDGE: this many CONSECUTIVE no-batch iterations (a count, never a clock; 8x the idle ring, so a one-batch gap between rounds never rings) = IDLE; the next batch's
#: ``reset()`` rings BUSY before it runs, exactly as after a real idle phase.
NOBATCH_RING_AFTER_TICKS = 8 * IDLE_RING_AFTER_TICKS

#: formhp-ackring-1121: a waiter asked for the IDLE ring NOW (:func:`ring_idle_asap`); honoured at the next no-batch iteration, dropped by a batch
_RING_ASAP: List[Optional[str]] = [None]
RING_ASAP_STATS: Dict[str, int] = {"asked": 0, "rung": 0, "dropped_by_batch": 0}


def ring_idle_asap(why: str) -> None:
    """formhp-ackring-1121: the peers' armed spin must end NOW -- a change waits on a record that only a released peer acks, and no batch is coming.

    Boot Z1B36 (02a86c75b1) 21.11., ONE session: its decode ended (last round) with a no-halt switch (job 1693, 62 moves)
    published for a round head; its next request (71 k new tokens) needed the KV at 131 072 tokens; ``FORMHP-KVELASTIC deferred 77824->131072: the
    buffer-swap switch is published for a round head`` 15 times, ``nohalt_wait_ack`` 78 159 ticks -- the 3080s, armed for a round that never came, did
    not ack; ``PDFLIP D-ADMIT-REFUSED ... gate=lifetime`` 1301 times, ``ADMISSION-WEDGE: 2 queued, 0 running``. It ended only at the no-batch edge:
    ``FORMHP-PEERWAKE no-batch edge: 1281 consecutive iterations ... (55605 ms) -> IDLE to the peers``, then both 3080s applied the commit at once and
    the request ran. The edge counts ITERATIONS (8 x the idle ring) because an iteration of that state used to cost microseconds; here each one ran
    the whole admission (~43 ms).

    The waiter knows the EVENT: it calls this, and the next iteration that has queued work and no batch rings IDLE at once (the next batch rings BUSY
    first, exactly as after the counted edge). A batch that comes first drops the ask -- its round head serves the record. Never raises."""
    try:
        _RING_ASAP[0] = str(why or "-")
        RING_ASAP_STATS["asked"] += 1
    except Exception:  # noqa: BLE001
        pass


#: formhp-z4d-1114 (Z4D point 0, Z4C17 server, perf uprobes on libcuda in the scheduler thread, 8 s, 8 min after the last request: cuLaunchKernel 58/s, cuMemcpyDtoHAsync 96/s,
#: cuStreamSynchronize 58/s, cuEventQuery 38/s -- the 5090 stays P1 / ~80 W): the ladder above ends at a 50 ms rung (UNCHANGED: its CPU-only per-tick consumers -- the census counter, the idle metrics,
#: the load snapshot -- keep their 20 Hz), but every iteration of the loop also ran the round tick (kv_elastic ahead pump, hand-back, zc, ...), the index guard / extend-beacon polls, the pool census
#: and the allocator door's device read. IDLE QUIET: once the loop is fully idle and one FULL pass has run past the end of the ladder (the LAST reconcile after the work), each further iteration
#: runs ``on_idle`` only (no round tick, no device poll, no pool census, no door read) and sleeps its 50 ms rung. It leaves quiet at: a socket / event fd readable in the poll (a request, a control
#: message, the cascade's wake fd), a received request, work (``reset``), a state that is not fully idle -- and, only as an optional safety net (default OFF, counted), after
#: ``FLLIPER_FORMHP_IDLE_QUIET_FULL_EVERY`` quiet iterations. ``FLLIPER_FORMHP_IDLE_QUIET`` (default ON; 0 = every idle iteration as before).
QUIET_ENV = "FLLIPER_FORMHP_IDLE_QUIET"
QUIET_FULL_EVERY_ENV = "FLLIPER_FORMHP_IDLE_QUIET_FULL_EVERY"
#: formhp-z4e-1114 (review Z4D Auflage 1): ONE exit per quiet episode this many seconds after the entry (default 11 = the RESERVE hold 5 s + one pass period 5 s + margin; 0 = none), so the time-driven round-tick
#: housekeeping (RESERVE release, PinCache trim, statecache RECLAIM) runs once with its idle seconds; pending work of those modules keeps the loop out of quiet altogether (``_idle_quiet_why``).
QUIET_MAINT_S_ENV = "FLLIPER_FORMHP_IDLE_QUIET_MAINT_S"
#: the quiet state may begin only after the ladder reached its cap rung (idle_ticks above the last threshold): the first ~1.5 s after the work keep the legacy iterations (the reconcile).
QUIET_AFTER_TICKS = IDLE_POLL_LADDER[-1][0]


#: formhp-z4d-1114: the process-wide fact "the loop is in the idle quiet state" for the few consumers that gate a device read on it (``pool_stats_observer.get_pool_stats``' door poll).
_QUIET_NOW = [False]


def quiet_now() -> bool:
    """True while the loop is SETTLED (census / door read stop) -- see ``IdleSleeper.settle``."""
    return _QUIET_NOW[0]


def _gate_totals() -> dict:
    """formhp-z4e-1114: the swap cascade's idle gate totals (heat / ring / prefill / placer cuts) for the quiet lines; {} without the module."""
    try:
        import sys as _sys

        m = _sys.modules.get("flliper.srt.layers.moe.formhp_swap_cascade")
        return dict(getattr(m, "GATE_TOTALS", {}) or {}) if m is not None else {}
    except Exception:  # noqa: BLE001
        return {}


#: formhp-z4d-1114: what the quiet state saved, per path (since boot): loop iterations whose body was skipped (round tick, device polls, batch planning), pool censuses not run (``on_idle``),
#: allocator door reads not made (``get_pool_stats``, both callers: the census and the load snapshot). Printed on every FORMHP-IDLE-QUIET enter / leave line.
_SKIPS = {"iterations": 0, "census": 0, "door": 0, "idle_cap_scan_skips": 0}


CAP_SCAN_SKIP_ENV = "FLLIPER_FORMHP_IDLE_CAP_SCAN_SKIP"


def cap_scan_skip() -> bool:
    """formhp-z4g-1114: skip the idle point's full KV-row-cap scan (``kv_backing_relief.settle_pending_caps``) while the loop is SETTLED. ``FLLIPER_FORMHP_IDLE_CAP_SCAN_SKIP`` (default ON; 0 = scanned every idle tick as before)."""
    import os

    if str(os.environ.get(CAP_SCAN_SKIP_ENV, "1")).strip().lower() in ("0", "off", "false", "no"):
        return False
    return quiet_now()


def quiet_note(name: str) -> None:
    _SKIPS[name] = _SKIPS.get(name, 0) + 1


def quiet_skips() -> dict:
    d = dict(_SKIPS)
    try:   # formhp-z4f-1114 (review Z4E A5): the hand-back ticks skipped at true idle ride on the same ``saved`` figure (the hooks module counts them)
        import sys as _sys

        m = _sys.modules.get("flliper.srt.formhp_scheduler_hooks")
        if m is not None:
            d["handback"] = int(m.IDLE_HANDBACK_SKIPS["n"])
    except Exception:  # noqa: BLE001
        pass
    return d


def quiet_enabled(env=None) -> bool:
    import os

    return str((os.environ if env is None else env).get(QUIET_ENV, "1")).strip().lower() not in ("0", "off", "false", "no")


def _env_int(name: str, default: int, lo: int, env=None) -> int:
    import os

    raw = str((os.environ if env is None else env).get(name, "") or "").strip()
    if not raw:
        return default
    try:
        v = int(raw)
    except ValueError:
        v = lo - 1
    if v < lo:
        logger.warning("%s=%r is not an integer >= %d: the default %d stays", name, raw, lo, default)
        return default
    return v


#: nemochonk-1224 (FORMHP-LOOP-SPIN): this many iterations in a row without a batch are one window. At rest the ladder above needs >= 12 s for the first one and 25 s for each further one (20 iterations a second); a window
#: with more than ``SPIN_PER_S`` iterations a second in which the swap cascade got nowhere is a loop nobody holds back, and one line says so -- whatever the reason, in every model. Until now only the lines of the quiet
#: state could show it (the 95B, 24.12.2026: ~200 full iterations a second at rest), and a server whose loop is not in the quiet state showed nothing. An event taken is no reason to turn: that very
#: circle took two a round trip (the buffer swap's own timer, 410 a second, not one step further) -- what counts is a step that changed something, and the line names the events' kinds.
SPIN_ITERS = 512
SPIN_PER_S = 60.0
#: the line at most this often per place (``idle`` / ``queued``); it names the windows seen since the last one
SPIN_SAY_S = 60.0
#: nemochonk-1224: the enter / leave lines of the quiet state: this many at once, then one per ``QUIET_LINE_EVERY_S`` (each kind for itself), and the next one names how many were left out. The five minutes above wrote
#: 240 557 of them, 148.6 MiB
QUIET_LINES_AT_ONCE = 20
QUIET_LINE_EVERY_S = 3.0


def _cascade_seen() -> Tuple[int, int, int, Dict[str, int]]:
    """Of the swap cascade since the boot: (steps that changed something, times it was woken, events that wait now, events by kind); zeros without the module."""
    try:
        import sys as _sys

        m = _sys.modules.get("flliper.srt.layers.moe.formhp_cascade_wake")
        if m is not None:
            c = m.counts()
            return int(c.get("progress", 0)), int(c.get("wakes", 0)), int(m.pending()), dict(c.get("kinds") or {})
    except Exception:  # noqa: BLE001 -- an instrument never breaks the loop
        pass
    return 0, 0, 0, {}


def idle_poll_timeout_ms(idle_ticks: int) -> int:
    """Poll timeout in ms for the `idle_ticks`-th consecutive idle tick.

    `idle_ticks` is 1-based: the first idle tick after any work is tick 1.
    Returns 0 for "do not poll at all" (not "poll with a zero timeout") --
    the caller must skip the syscall so the legacy path stays byte-identical.
    """
    for threshold, timeout_ms in IDLE_POLL_LADDER:
        if idle_ticks <= threshold:
            return timeout_ms
    return IDLE_POLL_CAP_MS


class IdleSleeper:
    """
    In setups which have long inactivity periods it is desirable to reduce
    system power consumption when flliper does nothing. This would lead not only
    to power savings, but also to more CPU thermal headroom when a request
    eventually comes. This is important in cases when multiple GPUs are connected
    as each GPU would otherwise pin one thread at 100% CPU usage.

    The simplest solution is to use zmq.Poller on all sockets that may receive
    data that needs handling immediately.

    The poll timeout is no longer a flat 1000 ms. It steps up along
    IDLE_POLL_LADDER, so the transition out of a loaded phase costs nothing and
    only a genuinely quiet loop parks. `reset()` puts the ladder back on its
    first rung and MUST be called whenever the scheduler had work in an
    iteration -- that is what makes "any running or queued batch => exact
    current behaviour" a property of the code rather than a hope.
    """

    #: formhp-z4d-1114: class-level defaults (a sleeper built without ``__init__``, as the old tests do, is never quiet)
    _idle_rung_sent = False   # (a sleeper built with ``__new__`` -- test_idle_spin_1276's reset test -- has none of the ``__init__`` state)
    _nobatch_ticks = 0
    _peer_ring = False
    _settled = False
    _hold_said = False
    _maint_done = False
    _maint_at = None
    _maint_s = 0.0
    _quiet = False
    _quiet_armed = False
    _quiet_polls = 0
    _quiet_full_every = 0
    #: formhp-leanidle-1202 (461): moves at every ``reset`` (a batch, or queued work without one) -- the event "the scheduler had work" for idle-time
    #: housekeeping that counts its own idle seconds (``formhp_kv_elastic.lean_idle_due``); a counter, never a clock
    work_seq = 0
    #: nemochonk-1224 (FORMHP-LOOP-SPIN): the running window's begin (time, what the cascade had done), the begin of the iterations without a batch, what the poll found in it, per place the last line's time and the windows since; the two lines' budgets
    _spin_t0 = 0.0
    _spin_begin = 0.0
    _spin_seen: Tuple[int, int, int, Dict[str, int]] = (0, 0, 0, {})
    _spin_by: Optional[Dict[object, int]] = None
    _spin_said: Optional[Dict[str, List[float]]] = None
    _line_budget: Optional[Dict[str, List[float]]] = None

    def __init__(self, sockets):
        self.poller = zmq.Poller()
        self.last_empty_time = real_time()
        for s in sockets:
            self.poller.register(s, zmq.POLLIN)

        self.empty_cache_interval = envs.FLLIPER_EMPTY_CACHE_INTERVAL.get()
        self.idle_ticks = 0
        self._idle_rung_sent = False
        self._ring_after = ring_ticks()   # formhp-idleloop-1112: the IDLE edge's count (default 160 = unchanged), read once
        self._peer_ring = False       # formhp-idleloop-1112: only the normal / overlap loops ring (``enable_peer_ring``): they are the loops that call ``reset`` before every batch
        self._nobatch_ticks = 0
        self._nobatch_t0 = 0.0
        # formhp-z4d-1114: the idle quiet state (see QUIET_ENV); ``enable_quiet`` arms it for the loops that carry the skip gate
        self._quiet_armed = False
        self._quiet = False
        self._quiet_full_every = _env_int(QUIET_FULL_EVERY_ENV, 0, 0)
        self._maint_s = float(_env_int(QUIET_MAINT_S_ENV, 11, 0))   # > the RESERVE hold (5 s) + one pass period (5 s): the timed housekeeping gets its idle seconds once
        self._quiet_polls = 0
        self._quiet_t0 = 0.0
        self._quiet_ep_skips = 0
        #: totals since boot (the line's counters): entered / left by reason / skipped iterations / polls that returned with nothing
        self.quiet_stats = {"enter": 0, "skips": 0, "leave_event": 0, "leave_recv": 0, "leave_work": 0, "leave_state": 0, "leave_heartbeat": 0, "polls": 0}

    def _spin_window(self, where: str, ticks: int) -> None:
        """Every iteration without a batch (``where`` = idle: nothing to do; queued: work waits, nothing can run), ``ticks`` = how many in a row: a compare, and at the window's end the clock."""
        if ticks != 1 and ticks % SPIN_ITERS:
            return
        now, seen = real_time(), _cascade_seen()
        t0, seen0, by = self._spin_t0, self._spin_seen, self._spin_by or {}
        self._spin_t0, self._spin_seen, self._spin_by = now, seen, {}
        if ticks == 1:
            self._spin_begin = now
            return
        dt = max(1e-6, now - t0)
        steps = max(0, seen[0] - seen0[0])
        if (SPIN_ITERS - steps) / dt <= SPIN_PER_S:
            return
        if self._spin_said is None:
            self._spin_said = {}
        st = self._spin_said.setdefault(where, [float("-inf"), 0.0])
        st[1] += 1
        if now - st[0] < SPIN_SAY_S:
            return
        n, st[0], st[1] = int(st[1]), now, 0.0
        kinds = ",".join(f"{k}:{v}" for v, k in sorted(((v - seen0[3].get(k, 0), k) for k, v in seen[3].items() if v > seen0[3].get(k, 0)), reverse=True)[:3]) or "-"
        found = ",".join(f"{'fd' + str(k) if isinstance(k, int) else k}:{v}" for k, v in sorted(by.items(), key=lambda kv: -kv[1])[:4]) or "-"
        logger.log(logging.WARNING if where == "idle" else logging.INFO,
                   "FORMHP-LOOP-SPIN where=%s iters=%d in %.2f s (%.0f/s; at rest %.0f/s) in_a_row=%d since_s=%.1f cascade_steps=%d cascade_wakes=%d events=%s waiting=%d poll_found=%s settled=%s quiet=%s windows=%d since the last line: the loop turns "
                   "without a batch and nothing holds it back (%s)", where, SPIN_ITERS, dt, SPIN_ITERS / dt, 1000.0 / IDLE_POLL_CAP_MS, ticks, now - self._spin_begin, steps, max(0, seen[1] - seen0[1]), kinds, seen[2], found, self._settled, self._quiet, n,
                   "poll_found = what ended the poll at once" if where == "idle" else "work is queued and no batch can be built")

    def _line_due(self, kind: str) -> Optional[int]:
        """May a line of this kind be written now? None = no (it is counted), else how many of its kind were left out since the last one."""
        now = real_time()
        if self._line_budget is None:
            self._line_budget = {}
        b = self._line_budget.setdefault(kind, [float(QUIET_LINES_AT_ONCE), now, 0.0])
        b[0], b[1] = min(float(QUIET_LINES_AT_ONCE), b[0] + max(0.0, now - b[1]) / QUIET_LINE_EVERY_S), now
        if b[0] < 1.0:
            b[2] += 1
            return None
        b[0] -= 1.0
        left, b[2] = int(b[2]), 0.0
        return left

    def enable_quiet(self) -> None:
        """formhp-z4d-1114: the scheduler's ``event_loop_normal`` / ``event_loop_overlap`` entry (the loops that carry the skip gate ``Scheduler._idle_quiet_skip``)."""
        self._quiet_armed = quiet_enabled()

    def quiet_active(self) -> bool:
        return self._quiet

    def settled(self) -> bool:
        return self._settled

    # -- formhp-z4e-1114: two levels --------------------------------------------------------------------------------------------------------------------------------------------------
    # SETTLED (light): the loop is fully idle and one FULL pass ran past the end of the ladder -- the pool census and the allocator door read stop (``quiet_now``). It does NOT wait for the cascade's
    # events to stop (Z4D boot ..._22524352e3_1114_205853: the quiet state never began because the loop's own idle events kept it from holding -- 0 FORMHP-IDLE-QUIET lines -- while the census / door
    # read ran in every one of ~20 iterations a second). It ends at work (``reset``), a request / control message on a SOCKET (poll) and a received request; the cascade's event fd does not end it.
    # QUIET (the iteration body skip) needs SETTLED plus ``Scheduler._idle_quiet_why() is None``.
    def settle(self) -> bool:
        """After a FULL fully-idle ``on_idle`` pass past the end of the ladder. True = settled now."""
        if not self._quiet_armed or self._settled or self.idle_ticks <= QUIET_AFTER_TICKS:
            return False
        self._settled = True
        _QUIET_NOW[0] = True
        self._hold_said = False
        self.quiet_stats["settle"] = self.quiet_stats.get("settle", 0) + 1
        logger.info("FORMHP-IDLE-QUIET settled idle_ticks=%d: the pool census and the allocator door read stop until work / a request / a control message (the 50 ms cadence and the cascade's "
                    "events are unchanged); totals %s saved %s gates %s (%s=0 = every idle iteration as before)", self.idle_ticks, self.quiet_stats, quiet_skips(), _gate_totals(), QUIET_ENV)
        return True

    def unsettle(self, reason: str) -> None:
        """Work / a request / a control message: the census and door read run again; the quiet state (if any) ends with it."""
        if self._quiet:
            self.quiet_leave(reason)
        if not self._settled:
            return
        self._settled = False
        _QUIET_NOW[0] = False
        self._maint_done = False
        key = "unsettle_" + reason
        self.quiet_stats[key] = self.quiet_stats.get(key, 0) + 1

    def quiet_hold_note(self, why: str) -> None:
        """The diagnosis line (Z4E priority 0): ONCE per settled episode, the first condition that keeps the iteration body skip out -- event driven, no clock."""
        if self._hold_said:
            return
        self._hold_said = True
        self.quiet_stats["hold"] = self.quiet_stats.get("hold", 0) + 1
        logger.info("FORMHP-IDLE-QUIET hold reason=%s idle_ticks=%d (the first condition that keeps the iteration body running; settled: census / door stopped) totals %s gates %s",
                    why, self.idle_ticks, self.quiet_stats, _gate_totals())

    def quiet_enter(self) -> bool:
        """After SETTLED and ``_idle_quiet_why() is None``: from now on the loop skips its iteration body until a wake. Pollers park here (not at the no-batch edge). True = entered now."""
        if not self._quiet_armed or self._quiet or not self._settled:
            return False
        self._quiet = True
        self._quiet_polls = 0
        self._quiet_ep_skips = 0
        self._quiet_t0 = real_time()
        self._maint_at = None if (self._maint_done or self._maint_s <= 0) else self._quiet_t0 + self._maint_s
        self.quiet_stats["enter"] += 1
        left = self._line_due("enter")
        if left is not None:
            logger.info("FORMHP-IDLE-QUIET enter%s idle_ticks=%d: from here each idle iteration runs on_idle only (no round tick, no device poll, no pool census, no door read), the "
                        "%d ms poll cadence is unchanged; leaves at a message / event / work%s; optional safety net every %s quiet iterations; totals %s saved %s gates %s (%s=0 = every idle iteration as before)",
                        f" (+{left} not written)" if left else "", self.idle_ticks, idle_poll_timeout_ms(self.idle_ticks), "" if self._maint_at is None else f" and once at +{self._maint_s:g} s for the timed housekeeping",
                        self._quiet_full_every or "never", self.quiet_stats, quiet_skips(), _gate_totals(), QUIET_ENV)
        _peerwake.quiet_edge(True)   # the permanent pollers park HERE (never at the no-batch edge: the start-up after an idle phase measures)
        return True

    def quiet_leave(self, reason: str) -> None:
        if not self._quiet:
            return
        self._quiet = False
        key = "leave_" + reason
        self.quiet_stats[key] = self.quiet_stats.get(key, 0) + 1
        left = self._line_due("leave")
        if left is not None:
            logger.info("FORMHP-IDLE-QUIET leave reason=%s after %.1f s%s: skipped_iterations=%d (idle_quiet_skips total %d) quiet_polls=%d totals %s saved %s gates %s", reason, real_time() - self._quiet_t0,
                        f" (+{left} not written)" if left else "", self._quiet_ep_skips, self.quiet_stats["skips"], self._quiet_polls, self.quiet_stats, quiet_skips(), _gate_totals())
        _peerwake.quiet_edge(False)   # BUSY: the pollers sample again BEFORE the round tick of the next iteration (grow / room lend / return are measured)

    def quiet_maint_due(self) -> bool:
        """The ONE-SHOT exit to the next time-driven housekeeping (RESERVE release 5 s, PinCache trim 5 s, statecache RECLAIM 2 s need that much idle): once per episode, never a period."""
        at = self._maint_at
        return at is not None and not self._maint_done and real_time() >= at

    def quiet_maint_taken(self) -> None:
        self._maint_done = True
        self._maint_at = None

    def quiet_skipped(self) -> None:
        self.quiet_stats["skips"] += 1
        self._quiet_ep_skips += 1
        quiet_note("iterations")

    def enable_peer_ring(self) -> None:
        """formhp-idleloop-1112 (review A1): the scheduler's ``event_loop_normal`` / ``event_loop_overlap`` entry. Only those loops ring BUSY (``reset()`` before every batch),
        so only they may ring IDLE and announce CAP_IDLE -- in any other loop (PP, disagg, pdmux, multiplex) the peers never block (no announcement = no block)."""
        self._peer_ring = True
        _peerwake.register_capability(_peerwake.CAP_IDLE)

    def reset(self, no_batch: bool = False) -> None:
        """Drop back to the first (zero-poll) rung. Called from the loaded path. ``no_batch=True``: queued work but no batch this iteration (see NOBATCH_RING_AFTER_TICKS)."""
        self.idle_ticks = 0
        self.work_seq += 1          # formhp-leanidle-1202 (461): the idle phase of the idle-time housekeeping ends here
        if self._settled or self._quiet:
            self.unsettle("work")   # formhp-z4d-1114: work (a batch, or queued work without one) ends the quiet / settled state
        if no_batch:
            if not self._nobatch_ticks:
                self._nobatch_t0 = real_time()
            self._nobatch_ticks += 1
            self._spin_window("queued", self._nobatch_ticks)
            ask = _RING_ASAP[0]
            if ask is not None and (self._idle_rung_sent or not self._peer_ring):
                _RING_ASAP[0] = ask = None     # the peers heard IDLE in this phase already (or this loop never rings): nothing more to say
            if self._peer_ring and ask is not None and not self._idle_rung_sent:
                # formhp-ackring-1121: the waiter's event -- IDLE now, not after 8 x ring iterations (see ring_idle_asap)
                self._idle_rung_sent = True
                _RING_ASAP[0] = None
                RING_ASAP_STATS["rung"] += 1
                if RING_ASAP_STATS["rung"] <= 3 or RING_ASAP_STATS["rung"] % 64 == 0:
                    logger.info("FORMHP-PEERWAKE ack ring #%d (%s): queued work, no batch, and a change waits on a record the armed peers hold -- IDLE to "
                                "the peers now (iteration %d of this no-batch phase, %.0f ms; the counted edge would ring at %d; the next batch rings "
                                "BUSY first) -- formhp-ackring-1121", RING_ASAP_STATS["rung"], ask, self._nobatch_ticks,
                                (real_time() - self._nobatch_t0) * 1000.0, 8 * self._ring_after + 1)
                _peerwake.ring_idle()
                return
            if self._peer_ring and self._nobatch_ticks > 8 * self._ring_after and not self._idle_rung_sent:
                self._idle_rung_sent = True
                if not self.__dict__.get("_nobatch_logged"):
                    self._nobatch_logged = True
                    logger.info("FORMHP-PEERWAKE no-batch edge: %d consecutive iterations with queued work and no schedulable batch (%.0f ms) -> IDLE to the peers "
                                "(their armed spin is released; the next batch rings BUSY first) [first occurrence in this process]",
                                self._nobatch_ticks, (real_time() - self._nobatch_t0) * 1000.0)
                _peerwake.ring_idle()
            return
        self._nobatch_ticks = 0
        if _RING_ASAP[0] is not None:   # formhp-ackring-1121: a batch runs -- its round head serves the record, the ask is void
            _RING_ASAP[0] = None
            RING_ASAP_STATS["dropped_by_batch"] += 1
        if self._idle_rung_sent:   # formhp-idleloop-1112: the edge OUT of idle, once: the detached peers arm again (a no-op without a ringer, never raises)
            self._idle_rung_sent = False
            _peerwake.ring_busy()

    def maybe_sleep(self):
        self.idle_ticks += 1
        self._nobatch_ticks = 0   # a fully idle iteration ends a no-batch run (the idle ladder takes over)
        self._spin_window("idle", self.idle_ticks)
        if self._peer_ring and self.idle_ticks > self._ring_after and not self._idle_rung_sent:
            self._idle_rung_sent = True   # formhp-idleloop-1112: the edge INTO idle, once per idle phase: the detached peers release their armed spin and block
            _peerwake.ring_idle()
        quiet = self._quiet
        timeout_ms = idle_poll_timeout_ms(self.idle_ticks)   # the cadence is the ladder's, quiet or not
        if timeout_ms > 0:
            events = self.poller.poll(timeout_ms)
            if events and self._spin_by is not None:
                for sk, _m in events:
                    k = sk if isinstance(sk, int) else "socket"
                    self._spin_by[k] = self._spin_by.get(k, 0) + 1
            if events and self._settled and any(not isinstance(sk, int) for sk, _m in events):
                self.unsettle("event")   # a SOCKET is readable (a request / a control message): the census runs again; the cascade's event fd (an int) does not unsettle
            elif quiet:
                if events:
                    self.quiet_leave("event")   # an event fd is readable (the cascade's wake): the next iteration is a full one, the loop stays settled
                else:
                    self._quiet_polls += 1
                    self.quiet_stats["polls"] += 1
                    if self._quiet_full_every and self._quiet_polls >= self._quiet_full_every:
                        self.quiet_leave("heartbeat")   # the safety net against a lost wake (counted)
        if (
            self.empty_cache_interval > 0
            and real_time() - self.last_empty_time > self.empty_cache_interval
        ):
            self.last_empty_time = real_time()
            current_platform.empty_cache()
