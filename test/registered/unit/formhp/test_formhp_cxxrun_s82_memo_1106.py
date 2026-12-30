# SPDX-License-Identifier: Apache-2.0
"""§82 REFUSAL MEMO (230ef: DQH evaluated 1533 passes in 378 s and held 1; ~1350 of them admitted nobody and each ended a RUN, ~36 ms of card idle): a free
seat whose last pass admitted nobody does not end the RUN again for the SAME situation (waiting signature + the room gate's state key unchanged) until one
changes (a fresh pass at once) or the MEASURED cap runs out. Danger direction: STARVATION -- a head that became admissible but is never re-priced: the cap
(8 x the median gap after which earlier memos' keys changed, at least the re-ask interval) bounds it; counters memo skips / changed / expired / starve_max_ms."""

from __future__ import annotations

import types

import pytest

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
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
    def __init__(self, st, grant=300):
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
            return None
        self.done += 1
        self.st.rounds += 1
        if self.asked:
            return types.SimpleNamespace(status="declined", why="boundary", events=["new_request"], error=None)
        if self.done >= self.grant:
            return types.SimpleNamespace(status="declined", why="grant", events=[], error=None)
        return None


def _sched(running=3, seats=6, waiting=2):
    st = rs.SchedRun(types.SimpleNamespace(cxxrun_end=lambda batch, end: None))
    sched = types.SimpleNamespace(waiting_queue=[types.SimpleNamespace(rid=f"w{i}") for i in range(waiting)],
                                  running_batch=types.SimpleNamespace(reqs=[object()] * running), last_batch=None)
    sched.get_num_allocatable_reqs = lambda n, slot_held=0: max(0, seats - int(n))
    sched._formhp_solo = True
    sched.full_calls = []
    sched._formhp_run_full_pass = lambda rb: (sched.full_calls.append(rb), True)[1]   # the held round's work
    sched.dqh_calls = 0

    def dqh(rb):
        sched.dqh_calls += 1
        return False   # DQH says "evaluate": the pre-§82 free seat ends the RUN at every round

    sched._formhp_run_held_pass = dqh
    sched.__dict__["_cxxrun"] = st
    return st, sched


class _Key:
    v = ("k", 0)


def _one_run(st, sched, grant=300, memo=True, change_at=None):
    st.driver, st.batch = _Run(st, grant), types.SimpleNamespace(req_pool_indices=None)
    st.full_round, st.full_last = -1, None
    st.dqh_round, st.dqh_last = st.rounds, "wait"
    if memo:
        st.end_seat = True
        rs.memo_arm(sched, st, True)
    n = 0
    while rs.loop_step(sched):
        n += 1
        if change_at is not None and n == change_at:
            _Key.v = ("k", 1)
    return st.driver


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("FLLIPER_FORMHP_CXXRUN_REFUSAL_MEMO", "FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S", "FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_HARD_S"):
        monkeypatch.delenv(k, raising=False)
    _Key.v = ("k", 0)
    monkeypatch.setattr(rs, "_room_key", lambda sched: _Key.v)
    monkeypatch.setattr(rs, "time", _Clock(0.001))
    yield
    rs.reset_for_tests()


def test_without_the_memo_a_free_seat_asks_every_round(monkeypatch):
    st, sched = _sched()
    drv = _one_run(st, sched, memo=False)
    assert drv.asked and drv.done <= 2                  # the §42 free seat: DQH says evaluate -> the RUN ends at the first round
    assert st.memo_skips == 0


def test_a_refused_unchanged_situation_ends_no_run_again(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S", "100000")       # the cap far away: the whole grant runs
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_HARD_S", "0")
    st, sched = _sched()
    drv = _one_run(st, sched)
    assert not drv.asked and drv.done == 300             # 0 additional RUN ends over 300 rounds
    assert st.memo_skips == 300 and st.memo_changed == 0 and st.memo_expired == 0
    assert len(sched.full_calls) == 300 and sched.dqh_calls == 0     # the held round's work ran once per round; DQH was not asked


def test_a_state_change_re_prices_at_once_and_teaches_the_cap(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S", "100000")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_HARD_S", "0")
    st, sched = _sched()
    drv = _one_run(st, sched, change_at=120)             # the room gate's key changes mid-RUN
    assert drv.asked and drv.done < 60                   # asked at the next round after the change, not 300 rounds later
    assert st.memo_changed == 1 and st.memo is None and len(st.memo_gaps) == 1 and st.memo_gaps[0] > 0
    assert st.memo_starve_max == st.memo_gaps[0]


def test_a_new_head_or_a_changed_waiting_set_re_prices_at_once(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S", "100000")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_HARD_S", "0")
    st, sched = _sched()
    st.driver, st.batch = _Run(st), types.SimpleNamespace(req_pool_indices=None)
    st.end_seat = True
    rs.memo_arm(sched, st, True)
    n = 0
    while rs.loop_step(sched) and n < 200:
        n += 1
        if n == 30:
            sched.waiting_queue.insert(0, types.SimpleNamespace(rid="new-head"))
    assert st.driver.asked and st.memo_changed == 1


def test_starvation_is_bounded_by_the_measured_cap_mutant_without_expiry_is_red(monkeypatch):
    """The danger direction: nothing in the key changes but the head became admissible. The cap ends the memo (the pass re-prices)."""
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S", "0.2")         # start cap (no gaps measured yet)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_HARD_S", "0")
    st, sched = _sched()
    drv = _one_run(st, sched)
    assert drv.asked, "the memo never expired: a head that became admissible would starve (mutant: no expiry)"
    assert st.memo_expired == 1 and st.memo_changed == 0
    cap = rs.memo_cap_s(st)
    assert 0.19 <= st.memo_starve_max <= cap + 0.05      # waited about the cap, not longer


def test_the_cap_is_measured_from_earlier_gaps_and_clamped(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S", "0.5")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_HARD_S", "30")
    st, _ = _sched()
    assert rs.memo_cap_s(st) == 0.5                     # no history: the re-ask interval
    st.memo_gaps = [0.2, 0.2]
    assert rs.memo_cap_s(st) == 0.5                     # fewer than MEMO_MIN_GAPS
    st.memo_gaps = [0.2, 0.3, 0.4]
    assert rs.memo_cap_s(st) == pytest.approx(8 * 0.3)  # 8 x the median
    st.memo_gaps = [0.01, 0.01, 0.01]
    assert rs.memo_cap_s(st) == 0.5                     # never below the re-ask interval
    st.memo_gaps = [100.0, 100.0, 100.0]
    assert rs.memo_cap_s(st) == 30.0                    # never above the §72 hard bound


def test_arm_only_after_a_refusal_that_ended_for_a_free_seat():
    st, sched = _sched()
    st.end_seat = True
    rs.memo_arm(sched, st, True)
    assert st.memo is not None
    rs.memo_arm(sched, st, False)                       # a forward ran between (the pass admitted somebody): cleared
    assert st.memo is None
    st.end_seat = False                                 # the RUN ended for a finish / grant / another ask
    rs.memo_arm(sched, st, True)
    assert st.memo is None
    st.end_seat = True
    sched.waiting_queue = []                            # nothing waits: nothing was refused
    rs.memo_arm(sched, st, True)
    assert st.memo is None


def test_unreadable_room_key_or_no_held_round_means_no_memo(monkeypatch):
    st, sched = _sched()
    st.end_seat = True
    monkeypatch.setattr(rs, "_room_key", lambda s: None)
    rs.memo_arm(sched, st, True)
    assert st.memo is None
    monkeypatch.setattr(rs, "_room_key", lambda s: _Key.v)
    rs.memo_arm(sched, st, True)
    assert st.memo is not None
    del sched._formhp_run_full_pass                     # no held round to run (not the Form B host / a warm request)
    st.driver, st.batch = _Run(st), types.SimpleNamespace(req_pool_indices=None)
    assert rs.loop_step(sched) in (True, False)
    for _ in range(10):
        if not rs.loop_step(sched):
            break
    assert st.memo is None and st.driver.asked          # the §42 evaluation as before


def test_switch_off_is_the_free_seat_asking_every_round(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_REFUSAL_MEMO", "off")
    st, sched = _sched()
    drv = _one_run(st, sched)
    assert drv.asked and drv.done <= 2 and st.memo is None and st.memo_skips == 0


def test_the_newreq_line_names_the_memo(caplog):
    st, sched = _sched()
    st.memo_skips, st.memo_changed, st.memo_expired, st.memo_starve_max = 7, 2, 1, 0.31
    st.driver, st.batch = _Run(st, 1), types.SimpleNamespace(req_pool_indices=None)
    with caplog.at_level("INFO"):
        while rs.loop_step(sched):
            pass
    line = [r.getMessage() for r in caplog.records if "NEWREQ ends=" in r.getMessage()]
    assert line and "memo=on:skips=7,changed=2,expired=1,starve_max_ms=310" in line[0]


@pytest.fixture(autouse=True)
def _seat_rounds_mode(monkeypatch):
    """formhp-seatbundle-1108: this file pins the per-round seat read -- the mode behind FLLIPER_FORMHP_CXXRUN_SEAT_EVENTS=0 (switch 0 = as before); the
    seat-event mode (the default) is pinned in test_formhp_seatbundle_1108.py."""
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_SEAT_EVENTS", "0")
