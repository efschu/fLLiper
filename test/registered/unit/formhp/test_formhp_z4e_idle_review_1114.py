# SPDX-License-Identifier: Apache-2.0
"""formhp-z4e-1114 (Z4E): the Z4D idle quiet state NEVER ENTERED in the boot (0 FORMHP-IDLE-QUIET lines, boot ..._22524352e3_1114_205853) -- the loop's own idle events kept it from holding while the pool
census / door read ran in every one of ~20 iterations a second; plus the review Z4D conditions (review_Z4D.md Auflagen 1, 2, 5, 6, 7, 8).

METAL (D-log ..._22524352e3_1114_205853): idle windows 21:06:2x / 21:08:3x: 186 FORMHP-SWAP-IDLE-GATE and 186 FORMHP-PLATZ ereignis=pass_end+room_landed lines per 10 s (one pair per idle iteration); after
FORMHP-KVELASTIC BROKEN the loop stood in the not-fully-idle state (5 refused requests, on_idle returns before its census tail) and the 5090 fell to P8 / 31 W with 0 libcuda calls on TP0 -- the
idle census / door read / load snapshot of ``on_idle`` is what the card was woken by. FAKE (CPU). Each test names its MUTANT.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_peerwake as pw  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.managers.scheduler_components import idle_sleeper as isl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (isl.QUIET_ENV, isl.QUIET_FULL_EVERY_ENV, isl.QUIET_MAINT_S_ENV, pw.POLLER_PARK_ENV, "FLLIPER_FORMHP_IDLE_HANDBACK_SKIP",
              sc.IDLE_NO_HEAT_PLAN_ENV, sc.IDLE_NO_RING_PARK_ENV, sc.IDLE_NO_HEAT_PREFILL_ENV):
        monkeypatch.delenv(k, raising=False)
    pw.reset_for_tests()
    isl._SKIPS.update({"iterations": 0, "census": 0, "door": 0})
    isl._QUIET_NOW[0] = False
    yield
    pw.reset_for_tests()
    isl._QUIET_NOW[0] = False


class _FakePoller:
    def __init__(self, events=()):
        self.calls, self.events = [], list(events)

    def poll(self, t):
        self.calls.append(t)
        return self.events.pop(0) if self.events else []


def _sleeper(ticks=None, events=()):
    sl = isl.IdleSleeper([])
    sl.poller = _FakePoller(events)
    sl.enable_quiet()
    sl.idle_ticks = isl.QUIET_AFTER_TICKS + 1 if ticks is None else ticks
    return sl


# ---------------------------------------------------------------------------------------------------------------------
# the integration test (review 7): the REAL ``Scheduler.on_idle`` through settle -> census skip -> quiet -> leave
# ---------------------------------------------------------------------------------------------------------------------
def _idle_self(why=None):
    from flliper.srt.managers.scheduler import Scheduler

    sched = mock.MagicMock()
    sched.enable_hisparse = False
    sched.tp_worker.model_runner.dual_p_kv = None
    sched.is_fully_idle.return_value = True
    sched.pdflip_dormant = False
    sched.weight_updater = None
    sched.idle_census = None
    sched.enable_unified_memory = False
    sched.token_to_kv_pool_allocator.reclaim_abandoned_free_group = None
    sched._idle_census_control_hold.return_value = False
    sched.invariant_checker._check_all_pools.return_value = (False, [])
    sched._idle_quiet_why = lambda: why
    sched.idle_sleeper = _sleeper()
    return Scheduler, sched


def test_1_on_idle_settles_skips_the_census_and_enters_quiet(caplog):
    """The real ``on_idle``: the pass that runs PAST the ladder does its census (the last reconcile), then settles and -- with nothing pending -- enters quiet; the next pass does NO census; a request
    (``unsettle``) brings it back. MUTANT: settle never called -> the census runs every pass -> red; MUTANT: the census skip tests ``_quiet`` instead of ``_settled`` -> red when the hold keeps quiet out (test 2)."""
    Scheduler, sched = _idle_self()
    sl = sched.idle_sleeper
    with caplog.at_level(logging.INFO, logger=isl.logger.name):
        Scheduler.on_idle(sched)
    assert sched.invariant_checker._check_all_pools.call_count == 1
    assert sl.settled() and sl.quiet_active()
    Scheduler.on_idle(sched)
    Scheduler.on_idle(sched)
    assert sched.invariant_checker._check_all_pools.call_count == 1   # the census did not run again
    assert isl.quiet_skips()["census"] == 2
    sl.unsettle("recv")
    Scheduler.on_idle(sched)
    assert sched.invariant_checker._check_all_pools.call_count == 2
    assert any("FORMHP-IDLE-QUIET enter" in r.getMessage() for r in caplog.records)


def test_2_a_pending_condition_keeps_quiet_out_but_the_census_still_stops(caplog):
    """The Z4D failure: the loop's own events (cascade pending ...) kept the whole state from holding, so the census ran 20x a second. Now: SETTLED (census / door stop) does not wait for them, QUIET does;
    the first failing condition is named ONCE per episode (``FORMHP-IDLE-QUIET hold reason=``). MUTANT: settle tied to the holds -> the census keeps running -> red; MUTANT: the line every pass -> red."""
    Scheduler, sched = _idle_self(why="cascade_event_pending(n=3,top_kinds_since_boot=plan:9)")
    sl = sched.idle_sleeper
    with caplog.at_level(logging.INFO, logger=isl.logger.name):
        for _ in range(4):
            Scheduler.on_idle(sched)
    assert sl.settled() and not sl.quiet_active()
    assert sched.invariant_checker._check_all_pools.call_count == 1   # settled after the first pass: no census although quiet never began
    lines = [r.getMessage() for r in caplog.records if "FORMHP-IDLE-QUIET hold reason=" in r.getMessage()]
    assert len(lines) == 1 and "cascade_event_pending(n=3" in lines[0]


def test_3_work_ends_the_episode_and_the_hold_is_named_again():
    """A new episode (work in between) names its hold again. MUTANT: the once-flag survives ``unsettle`` -> red."""
    sl = _sleeper()
    sl.settle()
    sl.quiet_hold_note("a")
    sl.quiet_hold_note("a")
    assert sl.quiet_stats["hold"] == 1
    sl.reset()
    sl.idle_ticks = isl.QUIET_AFTER_TICKS + 1
    sl.settle()
    sl.quiet_hold_note("b")
    assert sl.quiet_stats["hold"] == 2


# ---------------------------------------------------------------------------------------------------------------------
# review 2: the poller edges are the QUIET state's, not the peers' idle ring
# ---------------------------------------------------------------------------------------------------------------------
def test_4_the_poller_edge_is_quiet_enter_and_leave_never_the_ring():
    """``ring_idle`` / ``ring_busy`` (also the no-batch edge) do NOT park the pollers; ``quiet_enter`` parks, ``quiet_leave`` resumes. MUTANT: the ring fires the edge again -> red; MUTANT: enter / leave
    without the edge -> red."""
    seen = []
    pw.on_idle_edge(seen.append)
    assert seen == [False]
    pw.ring_idle()
    pw.ring_busy()
    assert seen == [False]
    sl = _sleeper()
    sl.settle()
    assert seen == [False]   # settled alone parks nothing
    sl.quiet_enter()
    assert seen == [False, True]
    sl.quiet_leave("state")
    assert seen == [False, True, False]
    sl.quiet_enter()
    sl.reset(no_batch=True)   # the no-batch state ends quiet (work) and resumes the pollers
    assert seen == [False, True, False, True, False]


# ---------------------------------------------------------------------------------------------------------------------
# review 1: the round tick's housekeeping and the one-shot exit
# ---------------------------------------------------------------------------------------------------------------------
def test_5_round_tick_pending_names_each_source(monkeypatch):
    """``round_tick_pending``: seats / nan purge / alloc sentinel / host-KV event / KV elastic map-up, fill, refill, release candidates, stage pending / statecache leak -> the name; nothing -> None.
    MUTANT: any one source dropped -> its case returns None -> red."""
    from flliper.srt import formhp_alloc_sentinel as asn
    from flliper.srt import formhp_hostkv as hkv
    from flliper.srt import formhp_seats as seats
    from flliper.srt.layers.moe import formhp_nan_purge as nanp

    sched = SimpleNamespace(_formhp_kvelastic_broken=None, _formhp_mem_sched=SimpleNamespace(pending=None))
    ex = SimpleNamespace(__dict__={})
    kvm = SimpleNamespace(installed=lambda: ex)
    monkeypatch.setitem(__import__("sys").modules, "flliper.srt.formhp_kv_elastic", kvm)
    monkeypatch.setattr(seats, "pending", lambda: False)
    monkeypatch.setattr(nanp, "pending", lambda: False)
    monkeypatch.setattr(asn, "pending", lambda s: False)
    monkeypatch.setattr(hkv, "event_due", lambda s=None: False)
    sc_mod = __import__("sys").modules.get("flliper.srt.formhp_statecache")
    if sc_mod is not None:
        monkeypatch.setattr(sc_mod, "_STATE", {}, raising=False)
    assert hooks.round_tick_pending(sched) is None
    monkeypatch.setattr(seats, "pending", lambda: True)
    assert hooks.round_tick_pending(sched) == "seats"
    monkeypatch.setattr(seats, "pending", lambda: False)
    monkeypatch.setattr(nanp, "pending", lambda: True)
    assert hooks.round_tick_pending(sched) == "nan_purge"
    monkeypatch.setattr(nanp, "pending", lambda: False)
    monkeypatch.setattr(asn, "pending", lambda s: True)
    assert hooks.round_tick_pending(sched) == "alloc_sentinel"
    monkeypatch.setattr(asn, "pending", lambda s: False)
    monkeypatch.setattr(hkv, "event_due", lambda s=None: True)
    assert hooks.round_tick_pending(sched) == "hostkv_event"
    monkeypatch.setattr(hkv, "event_due", lambda s=None: False)
    for name, why in (("_mapup", "kv_mapup"), ("_fill_job", "kv_fill"), ("_refill", "kv_refill")):
        ex2 = SimpleNamespace()
        ex2.__dict__[name] = {"x": 1}
        kvm.installed = lambda e=ex2: e
        assert hooks.round_tick_pending(sched) == why, name
    kvm.installed = lambda: ex
    sched._formhp_mem_sched = SimpleNamespace(pending=3)
    # formhp-z4m-1115: a standing lean shrink is NEVER idle work -- it pauses at idle and a request runs it again
    assert hooks.round_tick_pending(sched) is None
    sched._formhp_mem_sched = SimpleNamespace(pending=None)
    from flliper.srt import formhp_statecache as sc2      # (a stand-in put into sys.modules here stayed there for every test behind it)

    # Z4F (Z4E boot): the STANDING estimate alone is no work -- only an owed re-ask (``reclaim_wait``) holds
    monkeypatch.setattr(sc2, "_STATE", {"leak_est": 5}, raising=False)
    assert hooks.round_tick_pending(sched) is None
    monkeypatch.setattr(sc2, "_STATE", {"leak_est": 5, "reclaim_wait": (None, None)}, raising=False)
    assert hooks.round_tick_pending(sched) == "statecache_reclaim"
    monkeypatch.setattr(sc2, "_STATE", {"leak_est": 5, "reclaim_wait": (None, None), "reclaim_broken": "x"}, raising=False)
    assert hooks.round_tick_pending(sched) is None
    monkeypatch.setattr(sc2, "_STATE", {"leak_est": 5, "reclaim_wait": (None, None), "reclaim_empty_streak": 3}, raising=False)
    assert hooks.round_tick_pending(sched) is None
    monkeypatch.setattr(sc2, "_STATE", {"leak_est": 0, "reclaim_wait": (None, None)}, raising=False)
    assert hooks.round_tick_pending(sched) is None
    # a BROKEN KV elastic has no housekeeping to freeze
    sched2 = SimpleNamespace(_formhp_kvelastic_broken="boom", _formhp_mem_sched=SimpleNamespace(pending=3))
    kvm.installed = lambda: SimpleNamespace(__dict__={"_mapup": {"x": 1}})
    assert hooks.round_tick_pending(sched2) is None


def test_6_one_shot_maintenance_exit_once_per_episode():
    """Quiet leaves ONCE (reason maint) at +MAINT_S for the time-driven housekeeping, then stays (settled -> quiet again at once) with no second deadline in the episode; ``reset`` starts a new episode.
    MUTANT: the deadline repeats (a period) -> red; MUTANT: no exit -> red."""
    from flliper.srt.managers import scheduler as sm

    sl = _sleeper()
    sl.settle()
    sl._maint_s = 0.05
    sl.quiet_enter()
    s = object.__new__(sm.Scheduler)
    s.idle_sleeper = sl
    s.slept = []
    s.on_idle = lambda: s.slept.append(1)
    s._idle_quiet_holds = lambda: True
    assert s._idle_quiet_skip([]) is True            # before the deadline: skipped
    time.sleep(0.08)
    assert s._idle_quiet_skip([]) is False and not sl.quiet_active() and sl.settled() and sl.quiet_stats["leave_maint"] == 1
    assert sl.quiet_enter() is True                  # the end of the full iteration: quiet again
    time.sleep(0.08)
    assert s._idle_quiet_skip([]) is True            # no second exit in this episode
    sl.reset()
    sl.idle_ticks = isl.QUIET_AFTER_TICKS + 1
    sl.settle()
    sl.quiet_enter()
    assert sl._maint_at is not None                  # a new episode has its one exit again


# ---------------------------------------------------------------------------------------------------------------------
# priority 0: the idle churn at its source
# ---------------------------------------------------------------------------------------------------------------------
def _driver(nodecode=True, idle=True):
    d = object.__new__(sc.CascadeSwapDriver)
    d.skips = {}
    d._idle = idle
    d._nodecode = nodecode
    d._plan_body = lambda: None
    return d


def test_7_no_placer_step_at_idle_without_a_decode(monkeypatch, caplog):
    """``_plan`` hands over to the placer at idle only when a batch decodes (the Z4D boot: one FORMHP-PLATZ pass_end+room_landed per idle iteration). MUTANT: the gate dropped -> the step runs at idle -> red;
    MUTANT: the gate always on -> no step in the decode -> red. The cut is counted and NAMED ONCE per episode."""
    calls = []
    monkeypatch.setattr(sc._placer, "step", lambda drv: calls.append(1))
    d = _driver(nodecode=True)
    with caplog.at_level(logging.INFO, logger=sc.logger.name):
        for _ in range(5):
            d._plan()
    assert calls == [] and d.skips["idle_no_placer"] == 5
    assert len([r for r in caplog.records if "cut=placer begins" in r.getMessage()]) == 1
    d2 = _driver(nodecode=False)
    d2._plan()
    assert calls == [1]


def test_8_the_gate_line_is_one_per_kind_and_episode(caplog):
    """FORMHP-SWAP-IDLE-GATE came 8667 times in 6 min. Now ONE line per kind and episode (an episode ends at a real round boundary: ``round_ticks`` moves); the counters stay exact.
    MUTANT: the line every hit -> red; MUTANT: the episode never ends -> red."""
    d = _driver()
    d.round_ticks = 7
    with caplog.at_level(logging.INFO, logger=sc.logger.name):
        for _ in range(50):
            sc._idle_gate_note(d, "heat")
        sc._idle_gate_note(d, "ring")
        d.round_ticks = 8
        for _ in range(50):
            sc._idle_gate_note(d, "heat")
    lines = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-IDLE-GATE" in r.getMessage()]
    assert len(lines) == 3 and d.skips["idle_no_heat_plan"] == 100 and d.skips["idle_no_ring_park"] == 1
    assert sc._idle_gate_fmt(d).startswith(" idle_gate=heat:100,ring:1,")


def test_9_the_handback_tick_is_skipped_only_with_nothing_to_give_back(monkeypatch):
    """``_idle_handback_skip``: nothing running / waiting / chunked / lent / open / owed -> skipped (counted); every one of them turns it off. MUTANT: any test dropped -> its case is skipped -> red;
    MUTANT: the switch ignored -> red."""
    class _B:
        def __init__(self, empty=True):
            self._e = empty

        def is_empty(self):
            return self._e

    def sched(**kw):
        d = dict(running_batch=_B(), last_batch=None, chunked_req=None, waiting_queue=[])
        d.update(kw)
        return SimpleNamespace(**d)

    def ex(**kw):
        e = SimpleNamespace(lendack_drv=None)
        e.__dict__.update(kw)
        return e

    n0 = hooks.IDLE_HANDBACK_SKIPS["n"]
    assert hooks._idle_handback_skip(sched(), ex()) is True and hooks.IDLE_HANDBACK_SKIPS["n"] == n0 + 1
    assert hooks._idle_handback_skip(sched(), None) is False
    assert hooks._idle_handback_skip(sched(running_batch=_B(False)), ex()) is False
    assert hooks._idle_handback_skip(sched(last_batch=_B(False)), ex()) is False
    assert hooks._idle_handback_skip(sched(chunked_req=object()), ex()) is False
    assert hooks._idle_handback_skip(sched(waiting_queue=[1]), ex()) is False
    for k, v in (("_handback", object()), ("lent", {3: {1: 2}}), ("transient", 4096), ("room_owed", True)):
        assert hooks._idle_handback_skip(sched(), ex(**{k: v})) is False, k
    assert hooks._idle_handback_skip(sched(), ex(lendack_drv=SimpleNamespace(room_wanted=1.0))) is False
    monkeypatch.setenv("FLLIPER_FORMHP_IDLE_HANDBACK_SKIP", "0")
    assert hooks._idle_handback_skip(sched(), ex()) is False


# ---------------------------------------------------------------------------------------------------------------------
# review 5 (pause / stop under one lock) and 8 (the kvstream monitor's last line)
# ---------------------------------------------------------------------------------------------------------------------
def test_10_native_ring_pause_and_stop_do_not_overlap():
    """``_NativeRing.pause`` runs under the ring's lock with ``stop``: a pause after the stop does nothing (no call on a deleted native object), a stop during a pause waits for it. MUTANT: no lock ->
    the overlap is possible -> red (the test holds the lock and checks the pause waits)."""
    from flliper.srt.mem_ledger import corridor_trace as ct

    calls = []
    lib = SimpleNamespace(formhp_bg_trace_pause=lambda h, p: calls.append(("pause", h, p)), formhp_bg_trace_stop=lambda h: calls.append(("stop", h)))
    ring = ct._NativeRing(lib, 0x1234, {}, "GPU-x", 100)
    ring.pause(True)
    assert calls == [("pause", 0x1234, 1)]
    ring._lk.acquire()
    th = threading.Thread(target=lambda: ring.pause(False), daemon=True)
    th.start()
    time.sleep(0.1)
    assert th.is_alive() and calls == [("pause", 0x1234, 1)]   # waits for the lock (the stop's window)
    ring._lk.release()
    th.join(2.0)
    assert calls[-1] == ("pause", 0x1234, 0)
    ring.stop()
    ring.pause(True)
    ring.stop()
    assert calls[-2:] == [("pause", 0x1234, 0), ("stop", 0x1234)] and len(calls) == 3   # stop once, no pause after it


def test_11_the_kvstream_monitor_prints_the_open_window_once_at_the_parking_edge(monkeypatch):
    """At the quiet edge the monitor reads ONCE more and prints the window that was still open (rounds were counted but the window had not closed), then parks. MUTANT: no flush -> no line -> red;
    MUTANT: a flush when nothing is new -> a second line -> red."""
    from flliper.srt import formhp_kvstream as kvs

    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_LOG_ROUNDS", "64")
    cls = kvs.pool_class()
    pool = object.__new__(cls)
    pool.layer_streams = [object()] * 2
    state = {"calls": 0, "reads": 0}

    def counters_read():
        state["reads"] += 1
        return {"calls": state["calls"]}

    printed = []
    pool.counters_read = counters_read
    pool.counters_line = lambda tot: (printed.append(int(tot["calls"])) or f"KVSTREAM calls={tot['calls']}")
    monkeypatch.setattr(kvs, "_capture_collision", lambda e: False, raising=False)
    state["calls"] = 10
    th = pool.start_monitor(period_s=60.0)   # the clock ceiling is far away: only the rounds window can print (the very first pass prints: no window yet)
    try:
        t_end = time.monotonic() + 8.0
        while printed != [10] and time.monotonic() < t_end:
            time.sleep(0.02)
        assert printed == [10]
        state["calls"] = 20   # 5 more rounds of 2 layers: far below the 64-round window -> no line yet
        time.sleep(0.7)
        assert printed == [10]
        pw.quiet_edge(True)
        t_end = time.monotonic() + 8.0
        while printed != [10, 20] and time.monotonic() < t_end:
            time.sleep(0.02)
        assert printed == [10, 20]   # the open window, once, at the edge
        time.sleep(0.8)
        r0 = state["reads"]
        time.sleep(0.8)
        assert state["reads"] == r0 and printed == [10, 20]   # parked: no read, no second line
        pw.quiet_edge(False)
    finally:
        th._stop_event.set()
        th.join(5.0)
    assert not th.is_alive()


# ---------------------------------------------------------------------------------------------------------------------
# points 1 + 2 (Z4EK boot): the permanent hold reasons
# ---------------------------------------------------------------------------------------------------------------------
def _bare_sched(monkeypatch):
    """a bare Scheduler for ``_idle_quiet_why`` with every other condition clear"""
    from flliper.srt.layers.moe import formhp_cascade_wake as cw
    from flliper.srt.managers import scheduler as sm

    monkeypatch.setattr(sm, "_formhp_host_detached", lambda: True)
    monkeypatch.setattr(cw, "pending", lambda: 0)
    monkeypatch.setattr(sc, "idle_due_without_event", lambda: False)
    monkeypatch.setattr(sc, "_INSTALLED", None)
    monkeypatch.setattr(hooks, "round_tick_pending", lambda s: None)
    s = object.__new__(sm.Scheduler)
    s.is_fully_idle = lambda: True
    s.dual_group_lanes = []
    s.kv_reshard_runtime = None
    s.kv_capacity_runtime = None
    s.ps = SimpleNamespace(tp_size=3)
    return s


def test_12_cxxrun_holds_only_while_a_run_is_active(monkeypatch):
    """``sched._cxxrun`` is set ONCE at the first RUN and never taken back (formhp_round_run_sched.py): ``is not None`` held for ever after it and QUIET never began (Z4EK boot). Now: hold only while ``active()``;
    an object without ``active`` holds (unknown = safe); the side driver holds only while a side chunk is in flight. MUTANT: the old ``is not None`` -> the idle SchedRun holds -> red; MUTANT: side test dropped -> red."""
    s = _bare_sched(monkeypatch)
    assert s._idle_quiet_why() is None
    s.__dict__["_cxxrun"] = SimpleNamespace(active=lambda: False)   # a finished RUN: the object stays
    assert s._idle_quiet_why() is None
    s.__dict__["_cxxrun"] = SimpleNamespace(active=lambda: True)
    assert s._idle_quiet_why() == "cxxrun"
    s.__dict__["_cxxrun"] = object()
    assert s._idle_quiet_why() == "cxxrun"
    del s.__dict__["_cxxrun"]
    # Z4F (review Z4E A1): the side driver holds only with a chunk IN FLIGHT = ``batch is not None`` (``SideDriver.idle()`` returns False for "not busy" and its True branch pumps the lane + resets the sleeper: never called here)
    called = []
    s.__dict__["_formhp_pdconc_side"] = SimpleNamespace(batch=None, idle=lambda: called.append(1) or True)   # the driver exists after the first side read; nothing in flight
    assert s._idle_quiet_why() is None
    s.__dict__["_formhp_pdconc_side"] = SimpleNamespace(batch=object(), idle=lambda: called.append(1) or False)
    assert s._idle_quiet_why() == "side_chunk"
    assert called == []   # ``idle()`` (side effects) is never called from the hold test
    s.__dict__["_formhp_pdconc_side"] = object()   # no ``batch`` at all: unknown = safe = holds
    assert s._idle_quiet_why() == "side_chunk"


def test_13_empty_reclaim_runs_end_the_statecache_hold(monkeypatch):
    """Z4EK boot: FORMHP-STATECACHE leak_est=6 with "reclaim runs=84 empty=84 moved=0 evicted=0": the standing estimate held the idle quiet state out for ever. Now the EMPTY runs of one
    estimate are counted: below RECLAIM_EMPTY_HOLD_RUNS the estimate holds (``round_tick_pending``), from there on it does not; a run that moves something, a changed estimate or a round that ran starts the count
    again; the reclaim's own 2-s cadence is unchanged. MUTANT: the streak not counted -> the hold stays -> red; MUTANT: a round does not clear it -> red; MUTANT: the hold ignores the streak -> red."""
    from flliper.srt import formhp_statecache as sc_

    st = {"allocator": object(), "counters": {"cold_active": 0}, "hot": 10, "slots": 12, "line_t": 1e12, "census_t": 1e12, "census": object()}
    monkeypatch.setattr(sc_, "_STATE", st)
    monkeypatch.setattr(sc_, "_drain_probes", lambda: None)
    monkeypatch.setattr(sc_, "_census_side_active", lambda s: False)
    monkeypatch.setattr(sc_, "_census_read", lambda s: (4, 0, 0.0))   # hot_free 4 -> leak = (10 - 4) - holders = 6
    monkeypatch.setattr(sc_, "_active_holders", lambda sched: 0)
    monkeypatch.setattr(sc_, "reclaim_every_s", lambda env=None: 2.0)
    runs = []
    result = {"v": (0, 0)}
    monkeypatch.setattr(sc_, "reclaim", lambda sched, **kw: runs.append(kw["cause"]) or result["v"])
    busy = {"v": False}
    sched = SimpleNamespace(running_batch=None, chunked_req=None, cur_batch=None)
    monkeypatch.setattr(sc_, "_idle", lambda s: not busy["v"])
    monkeypatch.setitem(__import__("sys").modules, "flliper.srt.formhp_statecache", sc_)
    sk = SimpleNamespace(_formhp_kvelastic_broken=None, _formhp_mem_sched=SimpleNamespace(pending=None))
    for mod, name, val in (("flliper.srt.formhp_seats", "pending", lambda: False), ("flliper.srt.layers.moe.formhp_nan_purge", "pending", lambda: False),
                           ("flliper.srt.formhp_alloc_sentinel", "pending", lambda s: False), ("flliper.srt.formhp_hostkv", "event_due", lambda s=None: False)):
        monkeypatch.setattr(__import__(mod, fromlist=["x"]), name, val)
    monkeypatch.setitem(__import__("sys").modules, "flliper.srt.formhp_kv_elastic", SimpleNamespace(installed=lambda: None))
    n = sc_.RECLAIM_EMPTY_HOLD_RUNS
    for i in range(n):
        sc_.tick(sched, now=100.0 + 3.0 * i)
    assert len(runs) == n and st["leak_est"] == 6 and st["reclaim_empty_streak"] == n
    assert hooks.round_tick_pending(sk) is None            # no re-ask owed: the standing estimate alone holds nothing (Z4F)
    st["reclaim_wait"] = (None, None)                       # a re-ask owed, but N empty runs: no hold either
    assert hooks.round_tick_pending(sk) is None
    sc_.tick(sched, now=100.0 + 3.0 * n)
    assert len(runs) == n + 1                              # the reclaim's cadence is unchanged
    busy["v"] = True
    sc_.tick(sched, now=120.0)                             # a round ran: the count starts again
    st["reclaim_wait"] = (None, None)
    assert st["reclaim_empty_streak"] == 0 and hooks.round_tick_pending(sk) == "statecache_reclaim"   # a re-ask owed and fewer than N empty runs: it holds
    st.pop("reclaim_wait", None)
    assert hooks.round_tick_pending(sk) is None            # the same state without an owed re-ask: nothing to wait for
    busy["v"] = False
    result["v"] = (2, 0)                                   # a run that MOVES something: no streak
    sc_.tick(sched, now=123.0)
    assert st["reclaim_empty_streak"] == 0 and st["reclaim_empty_leak"] is None
    result["v"] = (0, 0)
    sc_.tick(sched, now=126.0)
    assert st["reclaim_empty_streak"] == 1
    st["reclaim_empty_leak"] = 5                           # the estimate CHANGED since the empty run: counted afresh
    sc_.tick(sched, now=129.0)
    assert st["reclaim_empty_streak"] == 1


def test_14_the_quiet_lines_carry_the_handback_skips():
    """review Z4E A5: the ``saved`` figure of the FORMHP-IDLE-QUIET lines carries the hand-back ticks skipped at idle next to iterations / census / door. MUTANT: the key dropped -> red."""
    n0 = hooks.IDLE_HANDBACK_SKIPS["n"]
    assert isl.quiet_skips()["handback"] == n0
    hooks.IDLE_HANDBACK_SKIPS["n"] = n0 + 3
    try:
        assert isl.quiet_skips()["handback"] == n0 + 3
    finally:
        hooks.IDLE_HANDBACK_SKIPS["n"] = n0


def test_15_the_idle_cap_scan_stops_when_settled_and_comes_back_with_work(monkeypatch):
    """Z4F boot perf --call-graph dwarf: per idle tick one elementwise + one bool-reduce kernel + a DtoH/sync = ``KvRowCap._take_above_cap`` via ``settle_pending_caps`` -> ``settle_pending(force=True)`` at the idle point,
    also while SETTLED / QUIET. Now: the pre-settle ticks and the first settled tick scan (the point comes before the settle at the end of ``on_idle``), later ticks do NOT (counted ``idle_cap_scan_skips``); work /
    a request unsettles and the scan runs again; the switch ``FLLIPER_FORMHP_IDLE_CAP_SCAN_SKIP=0`` scans as before. The REAL ``Scheduler.on_idle``. MUTANT: the gate dropped -> the scan runs at every tick -> red;
    MUTANT: the gate on ``_quiet`` instead of settled -> red when quiet is held out; MUTANT: the switch ignored -> red."""
    from flliper.srt.managers import kv_backing_relief as kbr

    scans = []
    monkeypatch.setattr(kbr, "settle_pending_caps", lambda alloc: scans.append(1) or 0)
    Scheduler, sched = _idle_self(why="cascade_event_pending(n=1)")   # settled, quiet held out: the scan skip does not wait for quiet
    sl = sched.idle_sleeper
    Scheduler.on_idle(sched)
    assert scans == [1] and sl.settled()          # the tick that settles still scanned
    n0 = isl.quiet_skips()["idle_cap_scan_skips"]
    Scheduler.on_idle(sched)
    Scheduler.on_idle(sched)
    assert scans == [1] and isl.quiet_skips()["idle_cap_scan_skips"] == n0 + 2
    sl.unsettle("recv")
    sl.idle_ticks = isl.QUIET_AFTER_TICKS + 1
    Scheduler.on_idle(sched)
    assert scans == [1, 1]                         # unsettled: scanned again (and settled again at its end)
    monkeypatch.setenv(isl.CAP_SCAN_SKIP_ENV, "0")
    Scheduler.on_idle(sched)
    assert scans == [1, 1, 1]                      # the switch 0: scanned although settled
    # before the first settle (the ladder's ticks) every tick scans
    Scheduler2, sched2 = _idle_self()
    sched2.idle_sleeper.idle_ticks = 5
    monkeypatch.delenv(isl.CAP_SCAN_SKIP_ENV, raising=False)
    isl._QUIET_NOW[0] = False
    Scheduler2.on_idle(sched2)
    Scheduler2.on_idle(sched2)
    assert scans[3:] == [1, 1]
