# SPDX-License-Identifier: Apache-2.0
"""formhp-surplus5-1110 (CPU only): Nachreview of c5f4f98b9 -- D1-Rest (the RUN owns the batch) and A5-K ("a prefill can START" without the room gate)."""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_surplus_experts_1109 as sx  # noqa: E402
import test_formhp_surplus_f2_1109 as f2  # noqa: E402
from test_formhp_surplus_f2_1109 import boss  # noqa: E402,F401  (fixture)
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_handback_nopause as npb  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean():
    ke.set_run_owns_batch(None)
    npb.reset_for_tests()
    yield
    ke.set_run_owns_batch(None)
    npb.reset_for_tests()


class _Post:
    def __init__(self):
        self.done, self.seq, self.errors, self.last_rc, self.round, self.ns_max = 1, 1, 0, 0, 3, 0


class _Drv:
    """A RUN driver whose post has landed (the card did the edit): ``confirm`` closes the pending return at once."""

    def __init__(self):
        self.post, self.running = _Post(), object()

    def paused_round(self):
        return None

    def post_landed(self):
        return True

    def post_pending(self):
        return False


def _seen(monkeypatch):
    seen = []
    monkeypatch.setattr(vh.BOSS, "surplus_event", lambda source, why="": seen.append(source), raising=False)
    return seen


def _pending_return(ex):
    ex._land_post = {"drv": _Drv(), "seq": 1, "confirms": [], "t_submit": 0.0, "what": "commit", "items": 0, "cells": 0, "h2d_bytes": 0, "fill_bytes": 0, "serve_ms": 0.0, "round_submit": 2}
    npb.PENDING["ex"] = ex
    ex._handback = {"t0": 0.0, "t_end": 0.0}
    ex._handback_log_body = lambda t, **kw: (setattr(ex, "_handback", None), {"ms": 1.0})[1]
    ex.handback_check = lambda now=None: ex._handback_log(0.0)     # (the close the real handback_check does once the room is back)


def test_d1_rest_the_nopause_confirm_in_an_active_run_never_reaches_the_household_synchronously(monkeypatch):
    """loop_step -> npb.iteration() -> confirm -> handback_check -> the close: OUTSIDE ``_in_serve``, but the RUN owns the batch."""
    ex = sx._world().ex
    seen = _seen(monkeypatch)
    ke.set_run_owns_batch(lambda: True)
    _pending_return(ex)
    assert ex._in_serve == 0, "this path is not covered by the serve flag"
    npb.iteration()
    assert ex.__dict__.get("_handback") is None, "the confirm path did not close the return (the test does not drive the real path)"
    assert seen == [], "the household ran inside the RUN (nopause confirm)"
    assert ex._surplus_due == "handback-closed"
    ke.set_run_owns_batch(lambda: False)             # the RUN ended; the KV tick (outside the RUN) hands it over once
    ex.surplus_deliver()
    assert seen == ["nachgeholt:handback-closed"] and ex._surplus_due is None
    ex.surplus_deliver()
    assert seen == ["nachgeholt:handback-closed"]


def test_d1_rest_the_tick_does_not_deliver_while_the_run_still_owns_the_batch(monkeypatch):
    ex = sx._world().ex
    seen = _seen(monkeypatch)
    ex._surplus_due = "handback-closed"
    ke.set_run_owns_batch(lambda: True)
    ex.surplus_deliver()
    assert seen == [] and ex._surplus_due == "handback-closed"
    ke.set_run_owns_batch(lambda: 1 / 0)             # unreadable = not owned (the registered question must never stall the household)
    ex.surplus_deliver()
    assert seen == ["nachgeholt:handback-closed"]


def test_d1_rest_the_event_itself_checks_the_run_first_no_measurement_inside_it(boss):
    ex = boss.surplus_exec = f2.FakeCeiling()
    ex.run_owns_batch = lambda: True
    probed = []
    boss.surplus_probe = lambda: probed.append(1) or {"avail_mib": 3000.0, "line_mib": 0.0, "note": "t"}
    f2._acct(3000.0)
    out = boss.surplus_event("pass_end")
    assert out["grown"] == 0.0 and probed == [] and ex.grown == [], "measured / grew inside the RUN"
    assert ex._surplus_due == "pass_end"
    ex.run_owns_batch = lambda: False
    assert boss.surplus_event("nachgeholt:pass_end")["grown"] > 0 and probed == [1]


def test_d1_rest_the_boot_registers_the_question_once_with_the_loop_steps_own_test():
    import inspect

    src = inspect.getsource(hooks)
    assert src.count("set_run_owns_batch(") == 1
    i = src.index("set_run_owns_batch(")
    assert '"_cxxrun"' in src[i:i + 200] and ".active()" in src[i:i + 200]
    assert "set_run_owns_batch" not in inspect.getsource(hooks.handback_tick), "registered per round"


# ---- A5-K ----------------------------------------------------------------------------------------------------------------------------------
class _Sched:
    def __init__(self, waiting=0, seats=1, chunked=False, joining=0):
        self.waiting_queue = [object()] * waiting
        self.chunked_req = object() if chunked else None
        self.running_batch = types.SimpleNamespace(reqs=[object()] * 2)
        self.last_batch = None
        self._seats = seats
        self.gate_asked = 0

    def get_num_allocatable_reqs(self, bs):
        return self._seats + 0 * bs


def test_a5k_startable_is_a_chunked_request_or_a_waiting_one_with_a_free_seat_never_the_room_gate(monkeypatch):
    from flliper.srt import formhp_room_gate as RG

    asked = []
    monkeypatch.setattr(RG, "pass_begin", lambda s: asked.append(1) or object())
    monkeypatch.setattr(RG, "blocks", lambda *a, **k: "REFUSED: KV price over the budget")      # the gate would refuse every request
    assert hooks.prefill_can_start(_Sched(waiting=3, seats=1)) is True, "a request with a free seat that fails on memory is exactly the one the surplus must not grow into"
    assert hooks.prefill_can_start(_Sched(waiting=3, seats=0)) is False, "every seat taken: nothing starts"
    assert hooks.prefill_can_start(_Sched(waiting=0, seats=5)) is False
    assert hooks.prefill_can_start(_Sched(waiting=0, seats=0, chunked=True)) is True
    assert asked == [], "RG.pass_begin side effect (n_pass) in the startable question"
    s = _Sched(waiting=1)
    s.get_num_allocatable_reqs = lambda bs: 1 / 0
    assert hooks.prefill_can_start(s) is True, "unreadable seats: the waiting request counts"


def test_a5k_the_registered_fact_is_the_seat_fact_and_names_itself_once_per_boot(caplog):
    import inspect
    import logging

    src = inspect.getsource(hooks)
    i = src.index("CF.set_prefill_startable(")
    assert "prefill_can_start(self)" in src[i:i + 120] and "long_prefill_waiting(self, tick=True" not in src[i:i + 120]
    cf.set_prefill_startable(lambda: True)
    try:
        with caplog.at_level(logging.INFO):
            for _ in range(3):
                assert cf.prefill_startable_now() == (True, True)
        assert sum("startable_known=1" in r.getMessage() for r in caplog.records) == 1
    finally:
        cf.set_prefill_startable(None)
