"""formhp-zcbase-1027: the ZC cost model's existing load per stage follows FORMHP-GRAPHCLOCK, per batch size.

formb111 / formb115: ``ZcCostModel.observe`` only ever followed the CPU door; the 5090 / 3080 bases stayed at their seeds (0.19 / 0.10 ms
per layer, the 3080 one measured at rows=8), so at bs6 the min-max plan handed each 3080 48-52 CPU-tier experts a round while
GRAPHCLOCK measured peer_rtt 15.8 ms a round (0.33 ms per layer). Checked:

* a measured 3080 seat leg of 0.33 ms per layer at rows=48 -> the plan at rows=48 gives the 3080s fewer experts than the seed plan;
* a measurement equal to the model's own prediction (seed base + its assist part) keeps the seed base (the assist is subtracted);
* the base is kept per rows: a rows=8 measurement does not move the rows=48 plan once rows=48 has its own; the nearest is used;
* without any measurement the plan is the seed plan (13/0/5/4); the module hook is a no-op without an installed host.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_formhp_zc3_1027 import BS6_DOOR, _world  # noqa: E402

from flliper.srt.layers.moe import formhp_zc as Z  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

L = 2


def _seg(peer_ms: float, host_ms: float, layers: int = L, peer2_ms=None):
    """A GRAPHCLOCK sample: host_tier in ns over the window, the seat legs in us per layer."""
    p2 = peer_ms if peer2_ms is None else peer2_ms
    return {"host_tier": host_ms * 1e6 * layers, "legs": {"seat0": [peer_ms * 1e3] * layers, "seat1": [p2 * 1e3] * layers},
            "peer_rtt_l": [peer_ms * 1e6] * layers}


def _peer_share(zc):
    return sum(c[Z.OWNER_PEER1] + c[Z.OWNER_PEER2] for c in zc.last_counts)


def test_seed_plan_unchanged_without_measurement():
    _a, _sh, zc, tier, cpu_row, heat = _world(R=16)
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)
    assert [(c[Z.OWNER_CPU], c[Z.OWNER_HOST], c[Z.OWNER_PEER1], c[Z.OWNER_PEER2]) for c in zc.last_counts] == [(13, 0, 5, 4)] * 2
    assert "base_obs=0" in zc.line()


def test_measured_busy_3080s_take_fewer_cpu_experts_at_bs6():
    _a, _sh, zc, tier, cpu_row, heat = _world(R=16)
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)
    seed = _peer_share(zc)
    zc.last_rows = 48
    p1 = zc.model.base_ms[Z.OWNER_PEER1] + zc._assist_ms(Z.OWNER_PEER1)  # the model's own prediction of the seat leg
    p2 = zc.model.base_ms[Z.OWNER_PEER2] + zc._assist_ms(Z.OWNER_PEER2)
    for _ in range(40):  # converged EWMA: the 3080s measured 0.23 ms a layer busier than the seed says (0.10 -> 0.33)
        zc.observe_clock(_seg(peer_ms=p1 + 0.23, host_ms=0.19, peer2_ms=p2 + 0.23), L)
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)
    assert zc.model.base_ms[Z.OWNER_PEER1] > 0.25, zc.model.base_ms
    assert _peer_share(zc) < seed, (zc.last_counts, seed)
    line = zc.line()
    assert "base_ms host/peer1/peer2=" in line and "@rows=48" in line


def test_prediction_equal_measurement_keeps_the_seed_base():
    _a, _sh, zc, tier, cpu_row, heat = _world(R=16)
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)
    b_p, b_h = zc.model.base_ms[Z.OWNER_PEER1], zc.model.base_ms[Z.OWNER_HOST]
    pred_p = b_p + zc._assist_ms(Z.OWNER_PEER1)
    pred_h = b_h + zc._assist_ms(Z.OWNER_HOST)
    zc.last_rows = 48
    pred_p2 = zc.model.base_ms[Z.OWNER_PEER2] + zc._assist_ms(Z.OWNER_PEER2)
    zc.observe_clock(_seg(peer_ms=pred_p, host_ms=pred_h, peer2_ms=pred_p2), L)
    got = zc.base_by_rows[48]
    assert abs(got[Z.OWNER_PEER1] - b_p) < 1e-6 and abs(got[Z.OWNER_PEER2] - b_p) < 1e-6
    assert abs(got[Z.OWNER_HOST] - b_h) < 1e-6


def test_base_is_kept_per_rows_and_the_nearest_is_used():
    _a, _sh, zc, tier, cpu_row, heat = _world(R=16)
    zc.last_rows = 8
    zc.observe_clock(_seg(peer_ms=0.05, host_ms=0.10), L)
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)  # only rows=8 measured: the nearest
    assert zc.base_rows == 8 and abs(zc.model.base_ms[Z.OWNER_PEER1] - 0.05) < 1e-6
    zc.last_rows = 48
    zc.observe_clock(_seg(peer_ms=3.0, host_ms=0.3), L)
    zc.last_rows = 8
    zc.observe_clock(_seg(peer_ms=0.05, host_ms=0.10), L)
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)
    assert zc.base_rows == 48 and zc.model.base_ms[Z.OWNER_PEER1] > 0.5
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=8, door=BS6_DOOR)
    assert zc.base_rows == 8 and zc.model.base_ms[Z.OWNER_PEER1] < 0.1


def test_peer_rtt_fallback_and_no_rows_no_op():
    _a, _sh, zc, *_ = _world(R=16)
    zc.last_rows = 0
    zc.observe_clock(_seg(0.3, 0.2), L)
    assert not getattr(zc, "base_by_rows", {})
    zc.last_rows = 16
    seg = _seg(0.3, 0.2)
    seg["legs"] = {"seat0": [], "seat1": []}  # an older kernel: no seat stamps -> the layer's peer_rtt for both seats
    zc.observe_clock(seg, L)
    assert abs(zc.base_by_rows[16][Z.OWNER_PEER1] - 0.3) < 1e-6 and abs(zc.base_by_rows[16][Z.OWNER_PEER2] - 0.3) < 1e-6


def test_module_hook_without_host_is_a_no_op():
    old = Z._INSTALLED
    try:
        Z._INSTALLED = None
        Z.observe_clock(_seg(0.3, 0.2), L)  # no exception, nothing to update
    finally:
        Z._INSTALLED = old
