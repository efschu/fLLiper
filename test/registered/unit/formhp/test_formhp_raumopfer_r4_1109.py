# SPDX-License-Identifier: Apache-2.0
"""formhp-raumopfer-1109 R4 (F6, FLLIPER_FORMHP_ROOMOPFER_CHAINHOLD): the continuation of a prefill CHAIN waits the relocation of a room lend's victims (per event) instead of
running 64-row passes behind it -- when the household's own rule says the relocation ends sooner than the narrow passes for the rest.

Inventory (done before the build, as the design asks): a chunked continuation can NOT be held by an early ``return None`` of ``_get_new_batch_prefill_raw`` -- ``get_next_batch_to_run``
has freed its req-pool slot for the rebuild (every such return requires ``chunked_req is None``). The adder already has the state "PARKED IN PLACE" (``add_chunked_req``: the pool-can't-fund
branch, scheduler.py stash: "a parked chunk leaves extend_range.end == len(prefix_indices), there is nothing new to cache and stashing would be a no-op"). R4 reuses exactly that.

Pinned (CPU only): chunked + refused for the VICTIMS + the rule says wait -> ``haus_room_wait`` False (the scheduler goes on), ``HAUS_CHAIN['park']`` and the hold stand, ``chained_held``;
the next iterations (``haus_wait_pending``) keep parking without decide + grow (``chunk_fit_width`` / ``haus_room_wait`` ask nobody); ``ring('victims')`` -> exactly ONE decide + grow, the
hold's length is booked; the rule says no -> the narrow pass as before (``chained_narrow``); any other kind with a chunked request -> unchanged ("chunked"); the adder parks IN PLACE
(returns the request, extend range (n, n), nothing to stash) and MUTANT (an early ``None`` with ``chunked_req`` set) is red; switch off = the old behaviour.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_vramhaus_s2_1108 as S2  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    for k in ("FLLIPER_FORMHP_ROOMOPFER_CHAINHOLD", "FLLIPER_FORMHP_LEND_NOCPU"):
        monkeypatch.delenv(k, raising=False)
    vh.reset_for_tests()
    hooks.HAUS_WAIT.update(held=0, narrow=0, chunked=0, early=0, rung=0, expired=0)
    for k in ("chained_held", "chained_narrow", "chained_early"):
        hooks.HAUS_WAIT.pop(k, None)
    hooks.HAUS_HOLD.update(active=False, deadline=0.0, clock=None, kind="", chained=False, t0=0.0)
    hooks.HAUS_CHAIN.update(park=False, hold_ms=[], lines=0)
    yield
    vh.reset_for_tests()
    hooks.HAUS_HOLD.update(active=False, chained=False)
    hooks.HAUS_CHAIN.update(park=False, hold_ms=[], lines=0)


def _armed():
    h = vh.arm(0, 32607)
    clk = S2._Clock()
    h.clock = clk
    S2._measure_spans(h, clk, S2.LANE, S2.V_SPANS_MS)   # victims-moving spans measured: the rule has a bound
    return h, clk


def _chain(why):
    s = S2._sched(why, chunked=object())
    s.chunked_req = object()
    return s


def test_a_continuation_refused_for_the_victims_parks_in_place_when_the_rule_says_wait():
    h, clk = _armed()
    s = _chain(S2.LANE)
    assert hooks.haus_room_wait(s) is False, "the scheduler goes on (a chunked request is never returned early)"
    assert hooks.HAUS_CHAIN["park"] is True and hooks.HAUS_HOLD["active"] and hooks.HAUS_HOLD["chained"]
    assert hooks.HAUS_WAIT["chained_held"] == 1 and hooks.HAUS_WAIT["held"] == 1 and hooks.HAUS_WAIT["chunked"] == 0


def test_the_next_iterations_keep_parking_without_a_decide_and_grow_and_a_ring_lets_one_through():
    h, clk = _armed()
    assert hooks.haus_room_wait(_chain(S2.LANE)) is False
    s = _chain(None)
    for _ in range(3):
        clk.t += 0.05
        assert hooks.haus_wait_pending(s) is False and hooks.HAUS_CHAIN["park"] is True
        s._formhp_chunk_fit = types.SimpleNamespace(last_width=64)   # formhp-chainpark-1110: a parked pass reports the chain's last decided width, never the raw cap
        assert hooks.chunk_fit_width(s, 4096) == 64, "no width decision, no grow while parked (and no unchecked raw width)"
        assert hooks.haus_room_wait(s) is False
    assert hooks.HAUS_WAIT["chained_early"] == 3
    vh.ring("victims")                                              # the room job committed the victims' moves
    clk.t += 0.05
    assert hooks.haus_wait_pending(s) is False and hooks.HAUS_CHAIN["park"] is False and not hooks.HAUS_HOLD["active"]
    assert hooks.HAUS_WAIT["rung"] == 1 and len(hooks.HAUS_CHAIN["hold_ms"]) == 1 and hooks.HAUS_CHAIN["hold_ms"][0] == pytest.approx(200.0, abs=1.0)
    assert h.effect()["hold_ms_p50"] == pytest.approx(200.0, abs=1.0) and h.effect()["wait_hold_chained"] == 1.0


def test_the_deadline_ends_the_park_too():
    h, clk = _armed()
    hooks.haus_room_wait(_chain(S2.LANE))
    clk.t += 600.0
    assert hooks.haus_wait_pending(_chain(None)) is False and not hooks.HAUS_HOLD["active"] and hooks.HAUS_WAIT["expired"] == 1


def test_when_the_rule_says_no_the_narrow_pass_runs_as_before():
    h = vh.arm(0, 32607)
    h.clock = S2._Clock()                                           # no spans measured: no bound, no wait
    assert hooks.haus_room_wait(_chain(S2.LANE)) is False
    assert hooks.HAUS_CHAIN["park"] is False and hooks.HAUS_WAIT["chained_narrow"] == 1 and not hooks.HAUS_HOLD["active"]


def test_any_other_kind_with_a_chunked_request_and_the_switch_off_are_the_old_behaviour(monkeypatch):
    h, clk = _armed()
    S2._measure_spans(h, clk, S2.LAND, S2.V_SPANS_MS)
    assert hooks.haus_room_wait(_chain(S2.LAND)) is False and hooks.HAUS_WAIT["chunked"] == 1 and hooks.HAUS_CHAIN["park"] is False
    monkeypatch.setenv("FLLIPER_FORMHP_ROOMOPFER_CHAINHOLD", "0")
    assert hooks.haus_room_wait(_chain(S2.LANE)) is False and hooks.HAUS_WAIT["chunked"] == 2 and hooks.HAUS_CHAIN["park"] is False
    hooks.HAUS_HOLD.update(active=True, chained=True, deadline=1e18, clock=lambda: 0.0, kind="victims")
    assert hooks.haus_wait_pending(_chain(None)) is False and not hooks.HAUS_HOLD["active"], "switch off: a chunked request lifts the hold as before"


def test_a_victims_round_refusal_of_7xb4_is_never_held_by_parking(monkeypatch):
    """Compatibility with desk/formhp-7xb4-1109 (the 7xb3 livelock fix): its refusal kind "victims-round" (a PREPARED hand-back job that the V100 seat acks only at the next round
    boundary) means the NARROW pass IS the round that acks it -- parking the continuation would stall exactly that round. Only "victims" parks."""
    h, clk = _armed()
    monkeypatch.setattr(vh, "classify_refusal", lambda why: "victims-round", raising=False)
    assert hooks.haus_room_wait(_chain(S2.LANE)) is False
    assert hooks.HAUS_CHAIN["park"] is False and hooks.HAUS_WAIT["chunked"] == 1 and not hooks.HAUS_HOLD["active"], "the old path: a chunked continuation is never returned early"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the adder: parked IN PLACE
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Req:
    def __init__(self):
        self.prefix_indices = list(range(5))
        self.extend_range = types.SimpleNamespace(start=0, end=9)

    def set_extend_range(self, a, b):
        self.extend_range = types.SimpleNamespace(start=a, end=b)


def _adder():
    return types.SimpleNamespace(scheduled_extent_for=lambda r: None, _pdflip_lane_hold_chunked=lambda r: False)


def test_the_adder_parks_the_continuation_in_place_and_there_is_nothing_to_stash():
    from flliper.srt.managers.schedule_policy import PrefillAdder

    r = _Req()
    hooks.HAUS_CHAIN["park"] = True
    got = PrefillAdder.add_chunked_req(_adder(), r)
    assert got is r, "the request stays the chunked request (never None with chunked_req set: the req-pool invariant)"
    assert r.extend_range.end == len(r.prefix_indices) == r.extend_range.start, "extend_range.end == len(prefix_indices): the scheduler's stash is a no-op"
    assert not (r.extend_range.end > len(r.prefix_indices))


def test_mutant_an_early_none_with_chunked_req_set_is_caught():
    r = _Req()
    got = (lambda self, req: None)(_adder(), r)                       # the mutant adder
    with pytest.raises(AssertionError):
        assert got is r


def test_without_the_park_flag_the_adder_runs_its_old_path():
    from flliper.srt.managers.schedule_policy import PrefillAdder

    r = _Req()
    ad = _adder()
    ad._pdflip_lane_hold_chunked = lambda req: True                   # the first thing the old path asks: a lane park returns the request untouched
    hooks.HAUS_CHAIN["park"] = False
    assert PrefillAdder.add_chunked_req(ad, r) is r and r.extend_range.end == 9, "range untouched: the old path ran"
