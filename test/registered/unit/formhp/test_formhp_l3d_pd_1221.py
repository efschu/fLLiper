# SPDX-License-Identifier: Apache-2.0
"""line l3: while the disk tier
looks a request's prefix up or reads it back (FORMHP-L3D hold), the P group does not take it -- neither at the arrival (maybe_divert) nor
by a later round's redivert. A miss ends the hold and the next round diverts as before; a hit lands the prefix on the card first.
Harness: pd-v100's test_formhp_pdv100_adopt_1221 (the real tree, the group directory, D decoding). CPU only."""
from __future__ import annotations

import pytest

from flliper.srt import formhp_l3d as L3
from flliper.srt import formhp_pdv100_adopt as AD
from flliper.test.ci.ci_register import register_cpu_ci

from test_formhp_pdv100_adopt_1221 import _fx, _req, _sched, group  # noqa: F401  (group: the fixture)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _Hold:
    def __init__(self, rids):
        self.rids = set(rids)

    def holds(self, req):
        return str(req.rid) in self.rids


@pytest.fixture(autouse=True)
def _tier(monkeypatch):
    monkeypatch.setattr(L3, "_L3D", None)
    yield


@pytest.mark.usefixtures("group")
def test_a_held_request_is_not_diverted_and_a_released_one_is(monkeypatch):
    _m, fx = _fx(True)
    s = _sched(fx)                                    # D decodes: busy, the group alive
    r = _req(range(800, 820), "h1")
    n0 = AD._STATS.get("l3d_held", 0)
    monkeypatch.setattr(L3, "_L3D", _Hold({"h1"}))
    assert not AD.maybe_divert(s, r)
    assert AD._STATS.get("l3d_held", 0) == n0 + 1 and "h1" not in AD._PARKED
    monkeypatch.setattr(L3, "_L3D", _Hold(set()))     # the lookup missed: the hold is gone
    assert AD.maybe_divert(s, r) and "h1" in AD._PARKED


@pytest.mark.usefixtures("group")
def test_the_rounds_redivert_skips_a_held_request(monkeypatch):
    _m, fx = _fx(True)
    s = _sched(fx)
    held, free = _req(range(300, 320), "held"), _req(range(500, 520), "free")
    s.waiting_queue = [held, free]
    monkeypatch.setattr(L3, "_L3D", _Hold({"held"}))
    assert AD.redivert_waiting(s) == 1
    assert [r.rid for r in s.waiting_queue] == ["held"] and "free" in AD._PARKED and "held" not in AD._PARKED


@pytest.mark.usefixtures("group")
def test_mutant_a_divert_blind_to_the_hold_takes_the_held_request(monkeypatch):
    """The double work this rule removes: without the check the group computes a prefix the disk tier is reading back."""
    _m, fx = _fx(True)
    s = _sched(fx)
    monkeypatch.setattr(L3, "_L3D", _Hold({"h2"}))
    monkeypatch.setattr(L3, "holds", lambda req: False)       # the mutant: the divert does not see the hold
    assert AD.maybe_divert(s, _req(range(700, 720), "h2"))


@pytest.mark.usefixtures("group")
def test_the_tier_off_changes_nothing():
    _m, fx = _fx(True)
    assert AD.maybe_divert(_sched(fx), _req(range(100, 120), "plain"))
    assert not AD.maybe_divert(_sched(fx, decoding=False), _req(range(130, 150), "idle"))   # D idle: D prefills it itself (F2)


# ------------------------------------------------------------------------------------------------------------- the display
# (after a hit, the PREFIX job's rows in the shared host copy: mem_cache/test_formhp_l3d_prefixjob_1221.py -- it needs the mem_cache
# conftest's CPU device and the disk tier's harness)
@pytest.mark.usefixtures("group")
def test_the_display_carries_the_l3d_hold_count():
    """pd-v100: l3d_held in /v1/loads -- pgroup_snapshot's totals carry every _STATS key."""
    snap = AD.pgroup_snapshot()
    assert snap is not None and "l3d_held" in snap["totals"]
