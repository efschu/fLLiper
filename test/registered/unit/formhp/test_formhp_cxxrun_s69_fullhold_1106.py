# SPDX-License-Identifier: Apache-2.0
"""§69 (230eb / 230ec RUNGAP: 78-87 % of all RUN ends were ``new_request``; in a window with running = 6 = every seat taken and a queue of 7,
61 of 64 ends ended for a waiting set the pass could not admit -- ~28 ms of card idle each, 3-4 ms per round, the load gate's RED): with every
seat taken a waiting-set change or the 0.5 s re-ask ends no RUN. The pass's seat-independent work (prefetch progress, HiCache service, deferred
prefetches) runs as a held round INSIDE the RUN; one slow safety end per FULL_REEVAL_S keeps the room levers' cadence.

Danger directions pinned here (mutants in the commit message):
  * the seat read wrong (a free seat held: a starved head) -> a free seat still ends the RUN at the next round, with the held round present;
  * the held round skipped (the RUN goes on but the prefetch progress / HiCache service never runs) -> it runs once per consumed round;
  * wrong outputs: the RUN is untouched by an arrival (token streams == the Python reference byte for byte over the REAL event loop).
"""

from __future__ import annotations

import inspect
import types

import pytest

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402


class _Clock:
    def __init__(self, dt):
        self.t, self.dt = 1000.0, dt

    def monotonic(self):
        self.t += self.dt
        return self.t

    def monotonic_ns(self):
        return int(self.monotonic() * 1e9)

    def perf_counter(self):
        return self.monotonic()


class _Run:
    """A RUN of ``grant`` rounds: one round per ``step``; ends at the round after a new_request ask."""

    def __init__(self, st, grant=200):
        self.st, self.grant, self.done, self.asked = st, grant, 0, False
        self.consumed = types.SimpleNamespace(value=0)

    def request(self, ev):
        if ev == "new_request":
            self.asked = True

    def paused_round(self):
        return None

    def step(self):
        self.tick = getattr(self, "tick", 0) + 1
        if self.tick % 3:
            return None                   # two idle scheduler iterations per round (the real loop spins ~20 per round): no round consumed
        self.done += 1
        self.st.rounds += 1
        if self.asked:
            return types.SimpleNamespace(status="declined", why="boundary", events=["new_request"], error=None)
        if self.done >= self.grant:
            return types.SimpleNamespace(status="declined", why="grant", events=[], error=None)
        return None


def _sched(running=6, seats=6, full_pass=True, waiting=2):
    st = rs.SchedRun(types.SimpleNamespace(cxxrun_end=lambda batch, end: None))
    sched = types.SimpleNamespace(waiting_queue=[types.SimpleNamespace(rid=f"w{i}") for i in range(waiting)],
                                  running_batch=types.SimpleNamespace(reqs=[object()] * running), last_batch=None)
    sched.get_num_allocatable_reqs = lambda n, slot_held=0: max(0, seats - int(n))
    sched._formhp_solo = True
    sched.full_calls = []
    if full_pass is True:
        sched._formhp_run_full_pass = lambda rb: (sched.full_calls.append(rb), True)[1]
    elif full_pass is not False:
        sched._formhp_run_full_pass = full_pass
    sched.__dict__["_cxxrun"] = st
    return st, sched


def _one_run(st, sched, grant=200, arrivals=False):
    st.driver, st.batch = _Run(st, grant), types.SimpleNamespace(req_pool_indices=None)
    st.full_round, st.full_last = -1, None         # what try_start sets
    n = 0
    while rs.loop_step(sched):
        n += 1
        if arrivals and n in (10, 1000):
            sched.waiting_queue.append(types.SimpleNamespace(rid=f"a{n}"))   # new requests arrive during the RUN
    return st.driver.done


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("FLLIPER_FORMHP_CXXRUN_FULL_HOLD", "FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_S", "FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_HARD_S",
              "FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(rs, "time", _Clock(0.005))   # 2 ms per clock read: the 0.5 s re-ask of §28b falls due many times inside a RUN
    yield
    rs.reset_for_tests()


def test_arrivals_and_the_reask_interval_end_no_run_while_every_seat_is_taken(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_S", "0")        # no safety end: the RUN runs its whole grant
    st, sched = _sched()
    assert _one_run(st, sched, arrivals=True) == 200
    assert st.nr_ends == 0 and not st.nr_src                              # 0 RUN ends for new_request
    assert st.nr_avoided.get("sig", 0) >= 1 and st.nr_avoided.get("reeval", 0) >= 1, st.nr_avoided   # what §28b would have ended, counted
    assert st.full_held == 200 and len(sched.full_calls) == 200            # the held round ran once per consumed round, never per idle iteration (600 iterations)


def test_the_same_load_ended_every_half_second_before_the_switch(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_FULL_HOLD", "0")
    st, sched = _sched()
    assert _one_run(st, sched, arrivals=True) < 200                       # §28b: the first sight of the waiting set ends the RUN
    assert st.nr_ends == 1 and st.nr_src == {"sig": 1} and not sched.full_calls
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_FULL_HOLD", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S", "0")      # 0 = every round asks (before §28b): the §69 hold does not apply either
    st2, sched2 = _sched()
    assert _one_run(st2, sched2) == 1 and not sched2.full_calls


def test_a_free_seat_ends_the_run_at_the_next_round_with_the_held_round_present():
    st, sched = _sched(running=5)                                        # one free seat: the pass can admit the head
    assert _one_run(st, sched, arrivals=True) == 1
    assert st.nr_src == {"seat": 1} and not sched.full_calls              # DQH has no decision here (no _formhp_run_held_pass): §33 asks at once
    st2, sched2 = _sched(running=6)

    def finish_at_round_5(rb):
        sched2.full_calls.append(rb)
        if len(sched2.full_calls) == 5:
            sched2.running_batch.reqs.pop()                                # a request finished: a seat is free from the next round on
        return True

    sched2._formhp_run_full_pass = finish_at_round_5
    n = _one_run(st2, sched2)
    assert n == 6 and st2.nr_src == {"seat": 1}                           # held rounds 1-5, the freed seat asks at round 6 (the pass admits the head)


def _seat_changing_pass(sched, at):
    """A held round that changes what a pass could price at its ``at``-th call (a seat-set change that keeps every seat taken: a finished request replaced
    by a new one is the real case; here one more resident object)."""
    def f(rb):
        sched.full_calls.append(rb)
        if len(sched.full_calls) == at:
            sched.running_batch.reqs.append(object())
        return True
    return f


def test_the_safety_end_comes_when_the_room_state_changed_and_is_named(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_S", "0.3")
    st, sched = _sched(running=6, seats=5)                                  # every seat taken (6 of 5)
    sched._formhp_run_full_pass = _seat_changing_pass(sched, 5)             # the state key moves at round 5, before the interval is due
    n = _one_run(st, sched)
    assert 5 < n < 200 and st.nr_src == {"full_reeval": 1} and st.nr_ends == 1   # the first look after the interval sees the change
    assert st.full_t0 is None                                                # the end reset the hold: the pass that follows counts as the re-ask


def test_an_unchanged_room_state_ends_nothing_at_the_soft_interval(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_S", "0.3")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_HARD_S", "0")     # no hard bound
    st, sched = _sched()
    assert _one_run(st, sched) == 200 and st.nr_ends == 0                   # the whole grant: 230ed's 65 empty safety ends do not happen
    assert 2 <= st.full_skipped <= 12                                       # the interval came due and RE-ARMED about once per 0.3 s (not at every iteration), counted


def test_the_hard_bound_ends_the_run_whatever_the_state_says(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_S", "0.3")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_HARD_S", "1.0")
    st, sched = _sched()
    n = _one_run(st, sched)
    assert 1 < n < 200 and st.nr_src == {"full_reeval": 1} and st.full_skipped >= 1   # skipped at the soft looks, ended at the hard bound


def test_an_unreadable_room_state_ends_the_run_at_the_soft_interval_as_s69(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_S", "0.3")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_HARD_S", "0")
    monkeypatch.setattr(rs, "_room_key", lambda sched: None)
    st, sched = _sched()
    n = _one_run(st, sched)
    assert 1 < n < 200 and st.nr_src == {"full_reeval": 1} and st.full_skipped == 0


def test_the_held_round_is_not_applicable_where_the_scheduler_says_so():
    st, sched = _sched(full_pass=lambda rb: None)                         # warm request / not the Form B host
    n = _one_run(st, sched)
    assert n == 1 and st.nr_src == {"sig": 1} and st.full_held == 0       # the §28b rule decides (as §42b for the free seat)
    st2, sched2 = _sched(full_pass=False)                                 # a scheduler without the method
    assert _one_run(st2, sched2) == 1 and st2.nr_src == {"sig": 1}


def test_a_raising_held_round_falls_back_to_the_28b_rule_named_and_counted(caplog):
    import logging

    caplog.set_level(logging.INFO)

    def boom(rb):
        raise RuntimeError("x")

    st, sched = _sched(full_pass=boom)
    n = _one_run(st, sched)
    assert n == 1 and st.full_errors >= 1 and st.nr_src == {"sig": 1}
    assert any("full-seat held round raised RuntimeError" in m for m in caplog.messages)


def test_the_scheduler_held_round_does_the_drain_the_service_and_the_deferred_prefetches():
    from flliper.srt.managers.scheduler import Scheduler

    log = []
    s = types.SimpleNamespace(_formhp_solo=True, enable_hicache_storage=True, waiting_queue=[types.SimpleNamespace(rid="9f2c")])
    s._drain_prefetch_progress = lambda: (log.append("drain"), {"r": True})[1]
    s._hicache_iteration_service = lambda: log.append(("service", dict(s._pass_prefetch_verdicts)))
    s._retry_deferred_prefetches = lambda: log.append("retry")
    assert Scheduler._formhp_run_full_pass(s, types.SimpleNamespace(reqs=[])) is True
    assert log == ["drain", ("service", {"r": True}), "retry"] and "_pass_prefetch_verdicts" not in s.__dict__   # the memo belongs to the pass
    log.clear()
    s.enable_hicache_storage = False
    assert Scheduler._formhp_run_full_pass(s, types.SimpleNamespace(reqs=[])) is True and log == ["drain", ("service", {"r": True})]
    s._formhp_solo = False
    log.clear()
    assert Scheduler._formhp_run_full_pass(s, types.SimpleNamespace(reqs=[])) is None and log == []
    s._formhp_solo = True
    s.waiting_queue = [types.SimpleNamespace(rid="formhp-cxxwarm-default-bs6-5-951839391")]
    assert Scheduler._formhp_run_full_pass(s, types.SimpleNamespace(reqs=[])) is None and log == []   # CXXWARM phases: the §28b rule (§42b)


def test_the_held_round_does_not_end_a_run_via_an_exception_in_the_pass_work():
    from flliper.srt.managers.scheduler import Scheduler

    s = types.SimpleNamespace(_formhp_solo=True, enable_hicache_storage=False, waiting_queue=[])
    s._drain_prefetch_progress = lambda: {}

    def bad():
        raise ValueError("service")

    s._hicache_iteration_service = bad
    with pytest.raises(ValueError):
        Scheduler._formhp_run_full_pass(s, types.SimpleNamespace(reqs=[]))
    assert "_pass_prefetch_verdicts" not in s.__dict__                    # the memo never outlives the round; _full_round names the error


def test_the_end_line_names_the_sources_and_the_avoided_ends():
    src = inspect.getsource(rs.loop_step)
    assert "NEWREQ ends=%d by_src=%s avoided=%s" in src
    assert "_ask(st, drv, " in src and "st.nr_src[src]" in src
    assert rs.full_hold_on() is True and rs.full_reeval_s() == 3.0 and rs.full_reeval_hard_s() == 30.0


def test_wiring_the_loop_step_branches_in_the_order_free_seat_full_hold_s28b():
    # formhp-seatbundle-1108: the every-seat-taken chain moved into _full_branch (shared by the per-round and the seat-event mode), unchanged in order
    src = inspect.getsource(rs.loop_step)
    assert src.index("if _seat_free(sched, st):") < src.index("_full_branch(sched, st, drv, sig, None)")
    fb = inspect.getsource(rs._full_branch)
    a, b, c = fb.index("if full_hold_on()"), fb.index("elif sig != st.nr_sig"), fb.index('_ask(st, drv, "sig" if sig != st.nr_sig else "reeval")')
    assert a < b < c


# -- the REAL event loop + the real C++ engine (CPU world of s2b2): an arrival during a RUN, every seat taken ------------------------------
@pytest.fixture(scope="module")
def L():
    from flliper.srt.speculative import formhp_round_loop as rl

    return rl.lib()


@pytest.fixture(autouse=False)
def _s2b2_env(monkeypatch):
    import test_formhp_cxxrun_s2b2_1105 as w2

    for k, v in (("FLLIPER_FORMHP_CXXLOOP", "1"), ("FLLIPER_FORMHP_CXXLOOP_RUN", "1"), ("FLLIPER_FORMHP_CXXRUN_FULL", "1"),
                 ("FLLIPER_FORMHP_CXXRUN_GRANT", "12")):
        monkeypatch.setenv(k, v)
    from flliper.srt.speculative import formhp_round_run as rr

    rr.reset_for_tests()
    rs.reset_for_tests()
    return w2


@pytest.mark.parametrize("seat_free", [False, True])
def test_arrival_during_a_run_over_the_real_event_loop(L, monkeypatch, _s2b2_env, seat_free):
    """Every seat taken: the arrival ends NO RUN (the runs end by the grant / max_new only), the held round ran inside the RUN, the token streams
    equal the Python reference byte for byte. A free seat (the mutant direction of the seat read): the arrival ends the RUN at a boundary and
    today's path admits it with no run active -- as before."""
    w2 = _s2b2_env
    monkeypatch.setattr(rs, "_seat_free", lambda sched, st: seat_free)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_S", "0")
    calls = []
    real_init = w2.StubScheduler.__init__

    def init(self, *a, **k):
        real_init(self, *a, **k)
        self._formhp_run_full_pass = lambda rb: (calls.append(1), True)[1]

    monkeypatch.setattr(w2.StubScheduler, "__init__", init)
    s, w = w2._loop(L, monkeypatch, inject_at=70, max_tokens=160)
    w2._check_streams(w)
    assert not w.mismatch, w.mismatch[:3]
    whys = [(e.why, tuple(e.events)) for e in w.runs]
    st = s.__dict__["_cxxrun"]
    assert not any(e.error for e in w.runs)
    if seat_free:
        assert ("boundary", ("new_request",)) in whys, whys
        assert not calls and st.nr_src.get("seat", 0) >= 1
    else:
        assert not any("new_request" in ev for _, ev in whys), whys     # 0 RUN ends for new_request
        assert st.nr_ends == 0 and calls and st.full_held == len(calls)
        assert st.nr_avoided.get("sig", 0) >= 1                          # the §28b rule would have ended the RUN at the arrival
        assert st.rounds >= 25 and any(e.why == "grant" for e in w.runs)   # the RUNs went on through the arrival (grants only)


@pytest.fixture(autouse=True)
def _seat_rounds_mode(monkeypatch):
    """formhp-seatbundle-1108: this file pins the per-round seat read -- the mode behind FLLIPER_FORMHP_CXXRUN_SEAT_EVENTS=0 (switch 0 = as before); the
    seat-event mode (the default) is pinned in test_formhp_seatbundle_1108.py."""
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_SEAT_EVENTS", "0")
