# SPDX-License-Identifier: Apache-2.0
"""formhp-startrefused-1110: a RUN restart after a pass that admitted NOBODY is no seat event.

7xc4e …184343.D.log: starts=10144, rounds_per_run=1.6, newreq_ends=9603, newreq_held=0, seat_events arrival:77 leave:17 start:10051, Prefill
batches 1789 for ~10.9k RUN switches (RUNGAP: 164 x 64 clean switches = no forward between). Every restart made a "start" seat event, the free seat asked
again, the RUN ended after ~1.6 rounds for a pass (60-90 ms, s_admit_loop = the radix matches of 5-13 waiting requests) that refused the same head again.

Pinned (CPU, plain pytest, never -n):
* the pass changed nothing (same waiting queue count/head/tail, same running rows as when the RUN ended for "new_request") -> no start event, the free seat
  waits for a leave / an arrival / a landing (the existing refused-situation path); counted ``start_refused``;
* a pass that admitted somebody (queue or rows changed) or a RUN that ended for another reason -> the start event as before (``start_asked``);
* an empty queue, the switch off (FLLIPER_FORMHP_START_REFUSED_HOLD=0), a non-event mode -> as before;
* the loop: with the hold the decode runs on for many rounds and asks only at an arrival; MUTANT without the hold asks at the first round.
"""

from __future__ import annotations

import inspect
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

import test_formhp_seatbundle_1108 as SB  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
_env = SB._env


def _req(rid):
    return types.SimpleNamespace(rid=rid)


def _case(queue=("w0", "w1"), rows=("r0", "r1", "r2")):
    st = rs.SchedRun(types.SimpleNamespace())
    st.ev_mode = True
    sched = types.SimpleNamespace(waiting_queue=[_req(r) for r in queue])
    batch = types.SimpleNamespace(reqs=[_req(r) for r in rows])
    st.end_state = (rs._queue_sig(sched.waiting_queue), tuple(r.rid for r in batch.reqs))
    return st, sched, batch


def test_same_queue_and_rows_after_the_pass_is_a_refused_situation():
    st, sched, batch = _case()
    assert rs._pass_changed_nothing(sched, st, batch) is True and st.end_state is None     # consumed once


def test_a_pass_that_admitted_or_changed_something_makes_the_start_event():
    st, sched, batch = _case()
    sched.waiting_queue = sched.waiting_queue[1:]                                          # the head was admitted: the queue changed
    assert rs._pass_changed_nothing(sched, st, batch) is False
    st, sched, batch = _case()
    batch.reqs.append(_req("joined"))                                                      # a row joined
    assert rs._pass_changed_nothing(sched, st, batch) is False
    st, sched, batch = _case()
    sched.waiting_queue.append(_req("late"))                                               # an arrival during the pass
    assert rs._pass_changed_nothing(sched, st, batch) is False


def test_no_end_state_empty_queue_off_and_the_round_mode_ask_as_before(monkeypatch):
    st, sched, batch = _case()
    st.end_state = None
    assert rs._pass_changed_nothing(sched, st, batch) is False                             # the RUN did not end for a new_request
    st, sched, batch = _case(queue=())
    assert rs._pass_changed_nothing(sched, st, batch) is False                             # nothing waits
    st, sched, batch = _case()
    st.ev_mode = False
    assert rs._pass_changed_nothing(sched, st, batch) is False                             # the per-round mode has its own memo
    monkeypatch.setenv("FLLIPER_FORMHP_START_REFUSED_HOLD", "0")
    st, sched, batch = _case()
    assert rs._pass_changed_nothing(sched, st, batch) is False                             # switched off


def test_try_start_and_the_end_use_the_pass_check_and_count_both_ways():
    ts = inspect.getsource(rs.try_start)
    assert "_pass_changed_nothing(" in ts and "st.start_refused += 1" in ts and "st.start_asked += 1" in ts
    assert ts.index("_pass_changed_nothing(") < ts.index('"start"')
    assert "st.end_state = " in inspect.getsource(rs.loop_step)                            # recorded where the RUN ends, before the pass


def _run(refused, rounds=45):
    st, sched, drv, b3 = SB._world(n_run=3)                                                 # a free seat, 3 waiting
    st.seat_ev = None if refused else "start"                                               # what try_start sets
    asked_at = []
    for i in range(rounds * 3):
        if not rs.loop_step(sched):
            break
        if drv.asked and not asked_at:
            asked_at.append(drv.done)
    return st, drv, asked_at


def test_a_refused_restart_runs_on_and_the_unrefused_one_asks_at_once():
    st, drv, asked_at = _run(refused=True)
    assert drv.asked == 0 and drv.done >= 40                                                # the decode ran 40+ rounds: nobody was asked for
    st, drv, asked_at = _run(refused=False)
    assert asked_at and asked_at[0] <= 1                                                    # the old start event: the RUN ends after one round


def test_mutant_always_start_event_is_the_baseline_ping_pong():
    st, drv, asked_at = _run(refused=False)
    assert drv.asked == 1 and asked_at[0] <= 1                                              # red against the hold: rounds_per_run ~1 (7xc4e: 1.6)
