# SPDX-License-Identifier: Apache-2.0
"""formhp-a2-handback-ec-1108 (Auflage A2 aus): the handback-ec job's re-look runs on EVENTS --
a posted give-back, a consumer ask (take / wait_result / result_for_pending) and a pdconc side read's end each kick the job once; while
nothing asks, nothing wakes (the old form kept the side worker awake on the RELOOK_S = 50 ms period). Switch
FLLIPER_FORMHP_HANDBACK_EC_EVENTS (default on; 0 = the old period). The pause/resume and safe-point gate semantics are unchanged.

An EVENT WAKES: every observed wake follows a kick (counted per source). WITHOUT AN EVENT NO WAKE: idle means zero kicks over a
paused stretch of time, and asks count exactly once each. OLD MODE REACHABLE: events=0 registers the job with its period again.
GATE SEMANTICS: the ready-truth-table kv_elastic consumes (result_for_pending / wait_result / take) is bit-for-bit the old one.

CPU only, plain pytest, never -n."""

from __future__ import annotations

import logging
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_handback_side as HB  # noqa: E402
from flliper.srt import formhp_pdconc as PDC  # noqa: E402
from flliper.srt import formhp_round_side as rs  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


class _StubWorker:
    """What the module sees of a side worker: the register call's shape and every kick, recorded."""

    def __init__(self) -> None:
        self.kicks: list = []
        self.reg_calls: list = []
        self.jobs: dict = {}

    def register(self, name, tick_fn, apply_fn, period_s=None, *, state_fn=None, on_result=None, event_only=False, info_fn=None):
        self.reg_calls.append({"name": name, "period_s": period_s, "event_only": event_only})
        return True

    def kick(self, name=None, after_s=None) -> None:
        self.kicks.append((name, after_s))

    def apply_ready(self) -> int:
        return 0

    def is_alive(self) -> bool:
        return True


@pytest.fixture(autouse=True)
def _world(monkeypatch):
    for e in (HB.ENV, HB.ENV_EC, rs.ENV):
        monkeypatch.delenv(e, raising=False)
    HB.reset_for_tests()
    fe.reset_for_tests()
    stub = _StubWorker()
    monkeypatch.setattr(rs, "_W", [stub])
    yield stub
    HB.reset_for_tests()
    fe.reset_for_tests()


def _post(why="prefill-done"):
    HB.post({"ev": None, "dev": 0, "stream": 0, "why": why, "need_resident": False, "ring_mib": 0.0, "stg": (0.0, 0)})


def test_events_mode_is_the_default_and_the_job_is_registered_event_only(_world):
    assert HB.events_on() is True                          # no env: the event form is on (rule: new features default on)
    assert HB.available() is True
    call = _world.reg_calls[0]
    assert call["name"] == HB.JOB and call["event_only"] is True


def test_old_mode_is_reachable_and_keeps_the_period(_world, monkeypatch):
    monkeypatch.setenv(HB.ENV_EC, "0")
    assert HB.events_on() is False
    assert HB.available() is True
    call = _world.reg_calls[0]
    assert call["event_only"] is False and call["period_s"] == pytest.approx(HB.RELOOK_S)


def test_an_ask_wakes_the_job_exactly_once_each(_world):
    HB.available()
    _post()
    _world.kicks.clear()                                   # post() itself kicks (the demand form of formhp-roundside-ondemand)
    assert HB.result_for_pending() is False                # no result yet: the ask demanded one
    assert HB.wait_result(0.0) is False                    # nothing handed over yet -- the first ask's kick is still unserved
    assert HB.take() is None                               # a boundary ask without a result: the outstanding kick covers it
    # formhp-a2-review-1108: ONE kick per unserved demand (the asks come once per scheduler iteration inside a RUN -- a kick
    # each made the side thread spin); the side look that serves it re-opens the demand
    assert _world.kicks == [(HB.JOB, None)], _world.kicks
    HB._S["ask_out"] = False                               # the side look served it (``_tick`` clears the flag first)
    assert HB.take() is None
    assert _world.kicks == [(HB.JOB, None)] * 2, _world.kicks


def test_without_an_event_the_job_is_never_woken(_world):
    HB.available()
    assert HB.result_for_pending() is False                # nothing pending: asks stay silent (no pending = nothing to re-look at)
    assert HB.wait_result(0.0) is False
    assert HB.take() is None
    assert _world.kicks == []
    time.sleep(0.02)                                       # the old form's period would have looked >= 1 more time in these 20 ms
    assert HB.stats()["wakes"] == 0 and _world.kicks == []


def test_a_pending_ask_wakes_once_and_time_adds_nothing_more(_world):
    HB.available()
    _post()
    _world.kicks.clear()
    HB.result_for_pending()
    HB.wait_result(0.0)
    HB.take()
    n = len(_world.kicks)
    time.sleep(0.02)                                       # no cadence: another 20 ms without an event adds no wake
    assert len(_world.kicks) == n == 1, _world.kicks       # formhp-a2-review-1108: one kick per unserved demand


def test_the_end_of_a_side_read_wakes_the_deferred_look(_world, monkeypatch):
    monkeypatch.setattr(PDC, "side_read_active", lambda: True)
    HB.available()
    _post()
    assert HB._tick(None) is None                          # deferred beside the read: asked again when the read ends
    assert HB.stats()["defer"] == 1 and HB.pending() is True
    _world.kicks.clear()
    HB.side_read_ended()                                   # THE event: the read's end (formhp_pdconc._end_read calls this)
    assert HB.JOB in [k[0] for k in _world.kicks]
    assert HB.stats()["kick_readend"] == 1
    HB.side_read_ended()                                   # second call: nothing deferred any more, no second wake
    assert len(_world.kicks) == 1


def test_pause_and_gate_semantics_are_unchanged(_world):
    HB.available()
    _post()
    assert HB.result_for_pending() is False                # the gate is not ready before the result (as before)
    res = {"seq": HB.pending_post(), "t": time.monotonic(), "resident": 7 * MIB, "gc1": 3 * MIB,
           "sync_ms": 1.0, "empty_ms": 2.0, "snap_ms": 0.5, "why": "prefill-done"}
    HB._apply(res)
    assert HB.result_for_pending() is True                 # the gate is ready when the pending request's result is in the slot
    assert HB.wait_result(0.0) is True
    got = HB.take()
    assert got is not None and HB.stats()["applied"] == 1 and HB.stats()["stale"] == 0


def test_wirkungszeile_names_wakes_per_min_kicks_and_mode(_world, monkeypatch, caplog):
    import torch

    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(CF, "_host_general_cache", lambda: 5 * MIB)
    t = {"now": 0.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "1")
    HB.available()
    with caplog.at_level(logging.INFO):
        assert HB.JOB not in [k[0] for k in _world.kicks]  # the ON line went out on available()
    _post()
    assert HB._tick(None) is not None                      # the first look measures (one wake)
    HB.result_for_pending()                                # an ask: the result is in the job box, not yet handed over
    HB.note_path_ms(0.1)
    t["now"] = 5.0
    lines = [ln for ln in fe.tick() if f"name={HB.FE_NAME}" in ln]
    assert lines and "wakes_per_min=" in lines[0], lines
    assert "kicks=post:1" in lines[0] and "events=on" in lines[0], lines[0]
    assert "verdict=OK" in lines[0], lines[0]


def test_available_says_a_swallowed_error_once_per_process(_world, monkeypatch, caplog):
    """7xb integration (review leasecut-r3 finding c / H6): ``available()``'s broad except returned False silently for ANY error (a changed ``register`` signature looked
    like "no side worker"). Now one WARN line (exception type + text) per process; the return value is unchanged."""
    def boom(*a, **kw):
        raise TypeError("register() got an unexpected keyword argument 'x'")

    monkeypatch.setattr(_world, "register", boom)
    with caplog.at_level(logging.WARNING):
        assert HB.available() is False
        assert HB.available() is False
    warns = [r for r in caplog.records if HB.MARK in r.getMessage() and "available() failed" in r.getMessage()]
    assert len(warns) == 1 and "TypeError" in warns[0].getMessage() and "unexpected keyword" in warns[0].getMessage()
    HB.reset_for_tests()   # a fresh process: the line may be said again
    with caplog.at_level(logging.WARNING):
        assert HB.available() is False
    assert len([r for r in caplog.records if "available() failed" in r.getMessage()]) == 2
