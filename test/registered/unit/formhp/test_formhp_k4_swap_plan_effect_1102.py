"""FEATURE-EFFECT swap-plan (layers/moe/formhp_swap_plan_effect.py on feature_effect): the scheduler thread's ms per swap plan
(inline compute or take-over of a finished plan) against the 10-ms target; extras name the inline reasons, take-overs, the window
share the scheduler thread planned and the plan thread's own ms."""

from __future__ import annotations

import pytest

from flliper.srt import feature_effect as fe
from flliper.srt.layers.moe import formhp_swap_plan_effect as spe


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv(spe.ENV, "1")
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    t = {"now": 1000.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    fe.reset_for_tests()
    fe.tick()   # opens the window at t0
    yield t
    fe.reset_for_tests()


def _line(t):
    t["now"] += fe.window_s() + 1.0
    lines = [ln for ln in fe.tick() if f"name={spe.NAME} " in ln]
    assert len(lines) == 1, lines
    return lines[0]


def test_inline_idle_push_plans_over_target_are_an_impl_gap(_fresh):
    for ms in (8.0, 12.0, 30.0, 250.0):
        spe.inline("idle_push", ms)
    spe.inline("round", 5.0)
    spe.taken(0.2)
    spe.bg(25.0)
    ln = _line(_fresh)
    assert "metric=sched_ms_per_swap_plan" in ln and "target=10" in ln and "verdict=IMPL_GAP" in ln
    assert "inline=idle_push:4,round:1" in ln and "taken=1" in ln and "share_taken_pct=17" in ln
    assert "bg_n=1" in ln and "physics_src=take_over_p50" in ln


def test_all_plans_taken_over_is_ok(_fresh):
    for _ in range(6):
        spe.taken(0.3)
    for ms in (20.0, 40.0):
        spe.bg(ms)
    ln = _line(_fresh)
    assert "verdict=OK" in ln and "inline=0" in ln and "share_taken_pct=100" in ln and "bg_n=2" in ln


def test_switch_off_records_nothing(monkeypatch, _fresh):
    monkeypatch.setenv(spe.ENV, "0")
    spe.inline("round", 3.0)
    spe.taken(0.1)
    _fresh["now"] += fe.window_s() + 1.0
    assert not [ln for ln in fe.tick() if f"name={spe.NAME} " in ln]
