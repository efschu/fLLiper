# SPDX-License-Identifier: Apache-2.0
"""§42: with a free seat a RUN ends for ``new_request`` only when the pass would EVALUATE the head -- DQH judges every consumed round on the
same inputs as the held iteration before §28b (one per round), and a held round does the held iteration's work inside the RUN (230dr RUNGAP:
46-62 of 64 switches without a forward ended for a head DQH then held, ~29 ms of card idle each)."""

import inspect
import types

import pytest

from flliper.srt.speculative import formhp_round_run_sched as rs


class _Run:
    """A RUN that consumes one round per ``step`` (as ``_consume`` would: st.rounds += 1) and ends at the round after a new_request."""

    def __init__(self, st, grant=64):
        self.st, self.grant, self.done, self.asked = st, grant, 0, False
        self.consumed = types.SimpleNamespace(value=0)

    def request(self, ev):
        if ev == "new_request":
            self.asked = True

    def paused_round(self):
        return None

    def step(self):
        self.done += 1
        self.st.rounds += 1
        if self.asked:
            return types.SimpleNamespace(status="declined", why="boundary", events=["new_request"], error=None)
        if self.done >= self.grant:
            return types.SimpleNamespace(status="declined", why="grant", events=[], error=None)
        return None


def _sched(answers=None):
    st = rs.SchedRun(types.SimpleNamespace(cxxrun_end=lambda batch, end: None))
    sched = types.SimpleNamespace(waiting_queue=[types.SimpleNamespace(rid="h")], running_batch=types.SimpleNamespace(reqs=[object()] * 5),
                                  last_batch=None)
    sched.get_num_allocatable_reqs = lambda n, slot_held=0: max(0, 6 - int(n))   # one free seat
    sched._formhp_solo = True                                                     # §48: the seat count decides on the Form B host
    if answers is not None:
        it = iter(answers)
        calls = []
        sched._formhp_run_held_pass = lambda rb: (calls.append(rb), next(it, True))[1]
        sched.calls = calls
    sched.__dict__["_cxxrun"] = st
    return st, sched


def _one_run(st, sched, grant=64):
    st.driver, st.batch = _Run(st, grant), types.SimpleNamespace(req_pool_indices=None)
    st.dqh_round, st.dqh_last = st.rounds, "wait"          # what try_start sets
    while rs.loop_step(sched):
        pass
    return st.driver.done


def test_held_rounds_keep_the_run_and_an_evaluation_ends_it(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S", "1000")
    st, sched = _sched([True, True, True, False])
    assert _one_run(st, sched) == 5                          # rounds 1-3 held, round 4 judged "evaluate" -> the RUN ends after round 5
    assert st.dqh_held == 3 and st.dqh_evals == 1 and len(sched.calls) == 4


def test_without_a_dqh_decision_the_free_seat_ends_the_run_at_the_first_round(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_NEWREQ_REEVAL_S", "1000")
    st, sched = _sched(None)                                 # no _formhp_run_held_pass: §33 asks before the first round
    assert _one_run(st, sched) == 1
    st2, sched2 = _sched([None])                             # DQH gives no decision (off / not the Form B host): at its first judged round
    assert _one_run(st2, sched2) == 2


def test_nothing_is_judged_before_the_first_consumed_round_and_each_round_once():
    st, sched = _sched([True, True])
    st.dqh_round, st.dqh_last = st.rounds, "wait"                     # what try_start sets
    assert rs._dqh_round(sched, st) is True and sched.calls == []   # "wait": no round of this RUN consumed yet
    st.rounds += 2
    assert rs._dqh_round(sched, st) is True and len(sched.calls) == 2
    assert rs._dqh_round(sched, st) is True and len(sched.calls) == 2  # the same rounds are never judged twice


def test_the_held_pass_runs_the_drain_dqh_and_the_held_work():
    from flliper.srt.managers.scheduler import Scheduler

    log = []
    s = types.SimpleNamespace()
    s._formhp_solo = True
    s.pdflip_d_head_hold = types.SimpleNamespace(enabled=True, state=types.SimpleNamespace(fingerprint=("fp",)))
    s._drain_prefetch_progress = lambda: (log.append("drain"), {"r1": True})[1]
    s._pdflip_dqh_holds = lambda rb: (log.append(("holds", rb, dict(s._pass_prefetch_verdicts))), True)[1]
    s._pdflip_dqh_held_side = lambda: log.append("side")
    assert Scheduler._formhp_run_held_pass(s, "RB") is True
    assert log == ["drain", ("holds", "RB", {"r1": True}), "side"]          # DQH reads the round's memo ...
    assert "_pass_prefetch_verdicts" not in s.__dict__                       # ... and the round consumes it (review s42 M2)
    log.clear()
    s._pdflip_dqh_holds = lambda rb: False
    assert Scheduler._formhp_run_held_pass(s, "RB") is False and log == ["drain"]
    s.pdflip_d_head_hold.state.fingerprint = None
    assert Scheduler._formhp_run_held_pass(s, "RB") is False          # not armed: the pass evaluates
    s.pdflip_d_head_hold.enabled = False
    assert Scheduler._formhp_run_held_pass(s, "RB") is None
    s._formhp_solo = False
    assert Scheduler._formhp_run_held_pass(s, "RB") is None


def test_the_elif_chain_uses_the_same_held_work():
    from flliper.srt.managers import scheduler as S

    src = inspect.getsource(S.Scheduler)
    assert "elif self._pdflip_dqh_holds(running_batch):" in src
    i = src.index("elif self._pdflip_dqh_holds(running_batch):")
    assert "self._pdflip_dqh_held_side()" in src[i:i + 900]
    side = inspect.getsource(S.Scheduler._pdflip_dqh_held_side)
    for stmt in ('self._pdflip_sa_pass = getattr(self, "_pdflip_sa_pass", 0) + 1', 'self._admission_decline_note = "gate=pdflip_d_head_hold"',
                 "_formhp_dqh_funds.note_held(self)", "self._hicache_iteration_service()", "self._retry_deferred_prefetches()"):
        assert stmt in side


# -- §42b: no held round inside a RUN while a CXXWARM request is queued or running (230du CXXWARM BOOT FAIL strict) -----------------------------
def test_warm_requests_keep_the_free_seat_run_end_of_s33():
    from flliper.srt.managers.scheduler import Scheduler

    log = []
    s = types.SimpleNamespace()
    s._formhp_solo = True
    s.pdflip_d_head_hold = types.SimpleNamespace(enabled=True, state=types.SimpleNamespace(fingerprint=("fp",)))
    s._drain_prefetch_progress = lambda: (log.append("drain"), {})[1]
    s._pdflip_dqh_holds = lambda rb: True
    s._pdflip_dqh_held_side = lambda: log.append("side")
    warm = types.SimpleNamespace(rid="formhp-cxxwarm-default-bs6-5-951839391")
    agent = types.SimpleNamespace(rid="9f2c1d")
    s.waiting_queue = [warm]
    assert Scheduler._formhp_run_held_pass(s, types.SimpleNamespace(reqs=[agent])) is None and log == []
    s.waiting_queue = [agent]
    assert Scheduler._formhp_run_held_pass(s, types.SimpleNamespace(reqs=[warm])) is None and log == []
    assert Scheduler._formhp_run_held_pass(s, types.SimpleNamespace(reqs=[agent])) is True and log == ["drain", "side"]


@pytest.fixture(autouse=True)
def _seat_rounds_mode(monkeypatch):
    """formhp-seatbundle-1108: this file pins the per-round seat read -- the mode behind FLLIPER_FORMHP_CXXRUN_SEAT_EVENTS=0 (switch 0 = as before); the
    seat-event mode (the default) is pinned in test_formhp_seatbundle_1108.py."""
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_SEAT_EVENTS", "0")
