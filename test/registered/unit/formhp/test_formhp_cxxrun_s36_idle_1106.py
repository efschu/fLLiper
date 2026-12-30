# SPDX-License-Identifier: Apache-2.0
"""§36 (230dn bs6 under 6 agents: ~280 scheduler iterations per 50-ms round, MainThread 39.7 ms CPU per round, round-side 5.6 ms): inside a RUN the round side's
hand-over runs between two rounds only, never per idle iteration.

formhp-runwake-1109 REPLACED the second half of §36: the idle iteration no longer waits on the next seq word with 100 us naps and a 2 ms bound
(``FLLIPER_FORMHP_CXXRUN_IDLE_WAIT_MS`` is gone); ``loop_step`` marks an iteration that may sleep (``st.park``) and the scheduler loop calls ``park()`` after the
side hand-over -- the thread then sleeps in the process's poller until the next EVENT (test_formhp_runwake_1109.py pins the poller and the end-to-end loop)."""

import inspect
import types

from flliper.srt.speculative import formhp_round_run_sched as rs


class _Drv:
    """A RUN driver: ``ready`` rounds become consumable at the next ``step``; ``pause_at`` = a round waiting at its pause."""

    def __init__(self, st):
        self.st = st
        self.consumed = types.SimpleNamespace(value=10)
        self.ring = types.SimpleNamespace(seq_host=lambda r: 0x1000 + 8 * r)
        self.L = "lib"
        self.ready = 0
        self.pause_at = None
        self.resumed = []

    def request(self, ev):
        pass

    def step(self):
        while self.ready:
            self.ready -= 1
            self.consumed.value += 1
            self.st.rounds += 1
        return None

    def paused_round(self):
        return self.pause_at

    def resume_pause(self, p):
        self.resumed.append(p)
        self.pause_at = None


def _setup():
    st = rs.SchedRun(types.SimpleNamespace(cxxrun_boundary=lambda batch, p: None))
    st.batch = types.SimpleNamespace()
    st.driver = _Drv(st)
    sched = types.SimpleNamespace(waiting_queue=[], running_batch=types.SimpleNamespace(reqs=[]), last_batch=None)
    sched.__dict__["_cxxrun"] = st
    return st, sched


def test_an_idle_iteration_may_sleep_afterwards_and_owes_no_hand_over():
    st, sched = _setup()
    assert rs.loop_step(sched) is True
    assert st.park is True and st.idle_iters == 1                   # nothing consumed, no boundary, no request: the loop sleeps (park) after this iteration
    assert rs.round_side_due(sched) is False                        # no hand-over for an idle iteration


def test_a_consumed_round_may_sleep_a_boundary_or_an_arrival_do_not():
    st, sched = _setup()
    st.driver.ready = 2
    assert rs.loop_step(sched) is True and rs.round_side_due(sched) is True   # two rounds consumed: hand-over due ...
    assert st.park is True and st.idle_iters == 0                              # ... and the loop sleeps after it (the next event is the next round)
    assert rs.loop_step(sched, recv_n=1) is True and st.park is False          # a request arrived: the loop goes on, no sleep
    assert rs.round_side_due(sched) is False
    st.driver.pause_at = 12                                                    # consumed 12 >= the paused round: the boundary is served, no sleep
    assert rs.loop_step(sched) is True and st.driver.resumed == [12] and rs.round_side_due(sched) is True and st.park is False
    assert st.iters == 3


def test_no_run_means_the_hand_over_stays_due():
    assert rs.round_side_due(types.SimpleNamespace()) is True


def test_the_scheduler_passes_its_recv_count_gates_the_hand_over_then_parks_and_the_sched_line_reports_it():
    from flliper.srt.managers import scheduler as S

    src = inspect.getsource(S)
    assert "_cxxrun_sched.loop_step(self, len(recv_reqs) if recv_reqs else 0)" in src
    assert "if _cxxrun_sched.round_side_due(self):  # §36" in src
    # the sleep comes AFTER the (due) hand-over and before the next iteration (formhp-runwake-1109); between them only what a running decode lets be done beside it (FORMHP-SHORT-REST)
    i = src.index("if _cxxrun_sched.round_side_due(self):  # §36")
    branch = [z.split("  #")[0].strip() for z in src[i:src.index("continue", i)].splitlines()]
    assert branch[:2] == ["if _cxxrun_sched.round_side_due(self):", "_round_side.round_boundary(self)"] and branch[-2:] == ["_cxxrun_sched.park(self)", ""], branch
    assert branch[2:-2] == ["_formhp_hooks.measure_ahead(self, beside_run=True)"], branch
    ls = inspect.getsource(rs.loop_step)
    assert "iters_per_round=%.1f idle_waits=%d" in ls and "st.idle_wait_ns / 1e6 / max(1, st.rounds)" in ls
    assert "FLLIPER_FORMHP_CXXRUN_IDLE_WAIT_MS" not in inspect.getsource(rs), "the 2 ms tick's switch is gone (no switches for dead paths)"
