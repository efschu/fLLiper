# SPDX-License-Identifier: Apache-2.0
"""formhp-z4m-1115: a standing lean shrink (``ms.pending``) is never idle work -- the loop may go quiet,
``lean_evict_step`` pauses while SETTLED and runs again after ``unsettle``. CPU only. Mutants: the hold back in ``round_tick_pending`` -> test_1 red; the SETTLED gate removed -> test_2 red."""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _sched(settled, pending=3):
    ms = types.SimpleNamespace(pending=pending)
    return types.SimpleNamespace(
        _formhp_mem_sched=ms,
        _formhp_solo=True,
        idle_sleeper=types.SimpleNamespace(_settled=settled),
    ), ms


def test_1_a_standing_lean_shrink_does_not_hold_the_idle_loop(monkeypatch):
    sched, ms = _sched(True)
    fake_ex = types.SimpleNamespace()
    fake_m = types.SimpleNamespace(installed=lambda: fake_ex)
    monkeypatch.setitem(__import__("sys").modules, "flliper.srt.formhp_kv_elastic", fake_m)
    n0 = hooks.IDLE_PAUSE_EXEMPT["n"]
    why = hooks.round_tick_pending(sched)
    assert why != "kv_stage_pending"
    assert hooks.IDLE_PAUSE_EXEMPT["n"] == n0 + 1
    assert ms.pending == 3  # the shrink stays standing


def test_2_lean_evict_step_pauses_while_settled_and_runs_after_unsettle(monkeypatch):
    sched, ms = _sched(True)
    monkeypatch.setattr(ke, "lean_evict_on", lambda: True)
    monkeypatch.setitem(ke._LEAN_EVICT, "target", {"ms": ms, "pend": 99})  # pend differs: a running step drops the target as stale
    stale0 = ke._LEAN_EVICT["stale"]
    assert ke.lean_evict_step(sched) is None
    assert ke._LEAN_EVICT["stale"] == stale0  # settled: the step did not even look at the target
    sched.idle_sleeper._settled = False  # unsettle: a request / work
    assert ke.lean_evict_step(sched) is None
    assert ke._LEAN_EVICT["stale"] == stale0 + 1  # the step runs again


def test_3_a_waiting_reserve_release_does_not_hold_the_idle_loop(monkeypatch):
    sched, _ms = _sched(True, pending=None)
    ex = types.SimpleNamespace(_release_pending=(1.0, [(0, 0, 8)], 8))
    fake_m = types.SimpleNamespace(installed=lambda: ex)
    monkeypatch.setitem(__import__("sys").modules, "flliper.srt.formhp_kv_elastic", fake_m)
    n0 = hooks.IDLE_PAUSE_EXEMPT.get("release", 0)
    assert hooks.round_tick_pending(sched) != "kv_reserve_release"
    assert hooks.IDLE_PAUSE_EXEMPT["release"] == n0 + 1
    ex2 = types.SimpleNamespace(_refill={"x": 1})
    fake_m.installed = lambda: ex2
    assert hooks.round_tick_pending(sched) == "kv_refill"  # the real work holders stay


def test_426_a_host_give_is_not_paused_at_idle(monkeypatch):
    """formhp-hostkonto-reserve-1130: the host below its account's floor is no housekeeping that waits for the next request."""
    sched, _ms = _sched(True, pending=None)
    fake_m = types.SimpleNamespace(installed=lambda: None)
    monkeypatch.setitem(__import__("sys").modules, "flliper.srt.formhp_kv_elastic", fake_m)
    fake_m.installed = lambda: types.SimpleNamespace(_host_give_req=4096)                                   # the account / the idle poke asked
    assert hooks.round_tick_pending(sched) == "kv_reserve_give"
    fake_m.installed = lambda: types.SimpleNamespace(_release_pending=(1.0, [(0, 0, 8)], 8), _host_give={"need": 8})   # a give's rows wait
    assert hooks.round_tick_pending(sched) == "kv_reserve_give"
    fake_m.installed = lambda: types.SimpleNamespace(_release_pending=(1.0, [(0, 0, 8)], 8), _host_give=None, _host_give_req=0)
    assert hooks.round_tick_pending(sched) != "kv_reserve_give", "a plain waiting release still pauses at idle (z4m2)"
