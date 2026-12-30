# SPDX-License-Identifier: Apache-2.0
"""formhp-dqhsoft-1106 (item 15): DQH (the admission hold) priced a refused head again on a head / waiting / running / KV-stage /
seat-LIMIT change, a funds rise, and at the latest every 16 passes -- "a seat is free" was no reason of its own: held=238 against evaluated=391 (52 % of the passes
of a window without a new admission pricing) with a free seat all the time. Now a head beside a free decode seat is priced again once the last evaluated pass is
older than one decode round (outside a C++ RUN); the phase-choice instrument counts the prefill passes that hold a head back and the stall in seconds, and PFGAP names
the real wait apart from the continuation's own prefill time."""

from __future__ import annotations

import inspect
import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_dqh_funds as DF  # noqa: E402
from flliper.srt import formhp_pfgap as PG  # noqa: E402
from flliper.srt import formhp_phase_choice_effect as PC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Dqh:
    def __init__(self):
        self.state = types.SimpleNamespace(fingerprint=("armed",))


def _sched(seats=1, queue=1):
    s = types.SimpleNamespace(waiting_queue=[object()] * queue, running_batch=types.SimpleNamespace(reqs=[object()] * 5))
    s.get_num_allocatable_reqs = lambda n: seats
    return s


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_DQH_FUNDS", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_DQH_SEAT_SOFT", raising=False)
    PC.ROUND_EWMA["ms"] = 40.0
    PC._SIDE["t"] = None


def test_a_head_beside_a_free_seat_is_priced_again_after_one_round():
    s, dqh = _sched(), _Dqh()
    f = DF.get(s)
    f.last_eval_t = 100.0
    assert DF.seat_free_reprice(s, dqh, now=100.020) is False and dqh.state.fingerprint is not None       # inside the soft time (40 ms): held
    assert DF.seat_free_reprice(s, dqh, now=100.045) is True and dqh.state.fingerprint is None             # past one round: priced now
    assert f.n_seat_reprice == 1 and f.seat_reprice_total == 1 and f.last_eval_t == pytest.approx(100.045)


def test_no_reprice_without_a_free_seat_a_head_or_with_the_switch_off(monkeypatch):
    dqh = _Dqh()
    for s in (_sched(seats=0), _sched(queue=0)):
        DF.get(s).last_eval_t = 0.0
        assert DF.seat_free_reprice(s, dqh, now=50.0) is False
    s = _sched()
    DF.get(s).last_eval_t = 0.0
    monkeypatch.setenv("FLLIPER_FORMHP_DQH_SEAT_SOFT", "0")
    assert DF.seat_free_reprice(s, dqh, now=50.0) is False
    monkeypatch.delenv("FLLIPER_FORMHP_DQH_SEAT_SOFT")
    monkeypatch.setenv("FLLIPER_FORMHP_DQH_FUNDS", "0")
    assert DF.seat_free_reprice(s, dqh, now=50.0) is False


def test_the_old_sixteen_pass_only_hold_goes_red(monkeypatch):
    monkeypatch.setattr(DF, "seat_free_reprice", lambda *a, **k: False)
    s, dqh = _sched(), _Dqh()
    DF.get(s).last_eval_t = 0.0
    with pytest.raises(AssertionError):
        assert DF.seat_free_reprice(s, dqh, now=50.0) is True


def test_an_evaluated_pass_restarts_the_soft_time_and_held_passes_are_counted_by_reason(caplog):
    s = _sched()
    DF.pass_begin(s)
    assert DF.get(s).last_eval_t is not None
    DF.note_held(s)
    s2 = _sched(seats=0)
    DF.get(s2)
    DF.note_held(s2)
    assert DF.get(s).held_by_reason["seat_free"] == 1 and DF.get(s2).held_by_reason["no_seat"] == 1
    f = DF.get(s)
    f.n_seat_reprice = 3
    with caplog.at_level(logging.INFO, logger=DF.logger.name):
        DF.line(s, now=f._line_t + 61.0)
    txt = " ".join(r.getMessage() for r in caplog.records)
    assert "seat_free_reprice=3" in txt and "held_by_reason={'seat_free': 1" in txt


def test_the_scheduler_prices_soft_outside_a_run_and_not_inside_one():
    from flliper.srt.managers import scheduler as S

    src = inspect.getsource(S.Scheduler._pdflip_dqh_holds)
    assert "seat_free_reprice" in src and '_dqh_in_run' in src
    run_src = inspect.getsource(S.Scheduler._formhp_run_held_pass)
    assert "self._dqh_in_run = True" in run_src and "self._dqh_in_run = False" in run_src


# -- (b) the instruments -------------------------------------------------------------------------------------------------------------
def test_a_prefill_pass_that_holds_the_head_back_is_counted_and_the_stall_in_seconds(monkeypatch):
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    PC._fe()
    clock = iter([100.0, 101.0, 103.5])
    monkeypatch.setattr(PC.time, "perf_counter", lambda: next(clock))
    head = types.SimpleNamespace(wedge_arrival_time=1.0, time_stats=types.SimpleNamespace(forward_entry_time=0.0))
    monkeypatch.setattr(PC, "_arrival", lambda r: 1.0)
    monkeypatch.setattr(PC, "_entry", lambda r: 0.0)
    monkeypatch.setattr(PC, "_bound", lambda f: 10.0)
    sched = types.SimpleNamespace(waiting_queue=[head], running_batch=types.SimpleNamespace(reqs=[object()] * 5))
    sched.get_num_allocatable_reqs = lambda n: 1
    prefill = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: True, is_mixed=lambda: False))
    for _ in range(3):
        PC.round_side(sched, prefill)
    f = fe._FEATURES[PC.NAME]
    assert f.counters.get("free_seat_waits_prefill") == 3 and not f.counters.get("free_seat_waits")
    assert f.counters.get("free_seat_wait_s") == pytest.approx(1.0 + 2.5)          # the gaps between counted passes, not passes only
    v, why, extra = PC._verdict(f, 60.0)
    assert "free_seat_waits_prefill=3" in extra and "free_seat_wait_s=3.5" in extra


def test_pfgap_names_the_real_wait_apart_from_a_continuations_own_prefill_time():
    ts = types.SimpleNamespace(wait_queue_entry_time=1000.0, forward_entry_time=1003.0, scheduler_recv_time=999.9, created_time=999.8)
    line = PG._req_clock(types.SimpleNamespace(time_stats=ts), 1100.0)
    assert "queue_ms=100000.0" in line and "wait_ms=3000.0" in line and "run_ms=97000.0" in line
    first = PG._req_clock(types.SimpleNamespace(time_stats=types.SimpleNamespace(wait_queue_entry_time=10.0, forward_entry_time=0.0)), 10.5)
    assert "queue_ms=500.0" in first and "wait_ms=500.0" in first and "run_ms=-" in first
