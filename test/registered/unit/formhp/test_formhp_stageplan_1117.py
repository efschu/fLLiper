# SPDX-License-Identifier: Apache-2.0
"""formhp-stageplan-1117: a hold that ONLY a refused 5090 staging room stands for does not defer the planning of the next job (P2B10: room_want_job ~800/min,
stage_refused 11-12/min, jobs=0 under load). A room / hand-back want still defers; a PREPARE is still deferred by a stage want; the switch off = as before."""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from flliper.srt import formhp_lendack as LA  # noqa: E402


def _drv():
    return SimpleNamespace(room_wanted=0.0, skips={}, _idle=False)


def test_a_stage_only_hold_lets_the_job_be_planned():
    d = _drv()
    LA.want(d, clock=lambda: 100.0, who="stage")
    assert d.room_wanted > 0
    assert LA.defer(d, "job", clock=lambda: 101.0) is False


def test_a_room_want_still_defers_the_job():
    d = _drv()
    LA.want(d, clock=lambda: 100.0, who="stage")
    LA.want(d, clock=lambda: 100.5, who="room")
    assert LA.defer(d, "job", clock=lambda: 101.0) is True


def test_a_stage_hold_still_defers_a_prepare():
    d = _drv()
    LA.want(d, clock=lambda: 100.0, who="stage")
    assert LA.defer(d, "prepare", clock=lambda: 101.0) is True


def test_switch_off_defers_as_before(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_STAGE_HOLD_PLANS", "0")
    d = _drv()
    LA.want(d, clock=lambda: 100.0, who="stage")
    assert LA.defer(d, "job", clock=lambda: 101.0) is True


def test_stage_hold_live_names_a_standing_staging_refusal():
    d = _drv()
    assert LA.stage_hold_live(d, clock=lambda: 100.0) is False
    LA.want(d, clock=lambda: 100.0, who="stage")
    assert LA.stage_hold_live(d, clock=lambda: 101.0) is True
    assert LA.stage_hold_live(d, clock=lambda: 100.0 + LA.bound_s() + 1.0) is False   # lapsed at its bound
    LA.want(d, clock=lambda: 200.0, who="room")
    LA.next_decision(d, who="stage")
    assert LA.stage_hold_live(d, clock=lambda: 201.0) is False   # the release event ends it, a room want is no stage hold
