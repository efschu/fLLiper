# SPDX-License-Identifier: Apache-2.0
"""formhp-cascade-x4cost-1107: the swap cascade prices the partner classes at EQUAL WORK, through the plan's class model.

230v6b (5 cards): PEERSKEW last_share of the x4 73-82 % (x16 15-21 %). FORMHP-SWAP-TIER-SCALE said speed x16 0.86 / x4 0.81 from window costs
121 / 129 us -- taken at each class's OWN load (3.8 / 2.6 touched experts): the class that carries fewer experts looked as fast as the one
that carries more, and the planner's load per bandwidth treated the slow-link card as 94 % of the x16. The same event overwrote ``peer_bw``
(the lanes' GB/s) with those dimensionless speeds, which shrank the grow lane budget 4.5-fold. CPU only."""

from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402

from flliper.srt import formhp_class_cost as cc  # noqa: E402
from flliper.srt import formhp_tier_cost as tc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

from test_formhp_p1_cascade_1107 import CARDS, _driver, _drive, _recorder, tier_class_table  # noqa: E402
from test_formhp_classcost_lookup_1107 import _drive_lk  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _lk_every_round(monkeypatch):
    monkeypatch.setattr(tc, "LK_STRIDE", 1)


register_cpu_ci(est_time=20, suite="base-a-test-cpu")

M, X16, X4 = "marlin/bf16", "sm70_nvfp4_fp16/fp16", "sm70_nvfp4_fp16/fp16/slowlink"


def _by(m=(60.0, 6.0), a=(150.0, 14.0), b=(220.0, 30.0)):
    return {M: cc.ClassCost(M, *m, "distinct", 100.0, "fit", "measured"), X16: cc.ClassCost(X16, *a, "distinct", 100.0, "fit", "measured"),
            X4: cc.ClassCost(X4, *b, "distinct", 100.0, "fit", "measured")}


def test_fewer_experts_do_not_make_the_slow_link_card_look_as_fast():
    by = _by()
    ops = {M: (12.0, 1.0), X16: (8.0, 1.0), X4: (3.0, 1.0)}               # the x4 carries the fewest experts (230v6b: 2.6 against 3.75)
    old = {c: v.fixed_us + v.per_us * ops[c][0] for c, v in by.items()}      # the old speed: window cost at the class's OWN load
    old_ratio = old[X16] / old[X4]
    got = cc.equal_work_speeds(by, ops)
    assert got is not None and set(got) == {M, X16, X4}
    assert got[M]["speed"] == 1.0
    assert 0.8 < old_ratio < 0.95                                        # the picture of 230v6b: 0.86 / 0.81
    ratio = got[X4]["speed"] / got[X16]["speed"]
    assert ratio < 0.65 < old_ratio                                       # at the same work the x4 is far dearer: its load share falls
    assert got[X4]["speed"] < got[X16]["speed"] < got[M]["speed"] <= 1.0
    d = got[X4]
    assert abs(d["d_ref"] - (12.0 + 8.0 + 3.0) / 3.0) < 1e-9 and d["d_own"] == 3.0 and d["source"] == "fit"
    assert abs(d["t_us"] - (220.0 + 30.0 * d["d_ref"])) < 1e-6             # fixed part (request + put over the link) + per x the common work


def test_the_plans_a1_floor_applies_to_the_cascade_too_and_is_named():
    by = _by(a=(150.0, 14.0), b=(220.0, 5.0))                            # a noisy x4 fit says it computes cheaper per expert than the x16
    ops = {M: (10.0, 1.0), X16: (10.0, 1.0), X4: (10.0, 1.0)}
    got = cc.equal_work_speeds(by, ops)
    assert abs(got[X4]["per_us"] - 14.0) < 1e-9 and "raised to" in got[X4]["floor"] + got[X4]["source"]
    assert by[X4].per_us == 5.0                                           # the caller's objects are untouched


def test_no_operating_point_or_mixed_units_keep_the_link_rates():
    by = _by()
    assert cc.equal_work_speeds(by, {M: (10.0, 1.0), X16: (8.0, 1.0)}) is None
    assert cc.equal_work_speeds(by, {M: (10.0, 1.0), X16: (0.0, 0.0), X4: (3.0, 1.0)}) is None
    by[X16].unit = "lookups"
    assert cc.equal_work_speeds(by, {M: (10.0, 1.0), X16: (8.0, 1.0), X4: (3.0, 1.0)}) is None


def test_the_recorder_scale_comes_from_the_plans_model_and_names_its_source():
    rec = _drive_lk(_recorder(), np.random.default_rng(5), lines=14, cens_level=20.0)   # per-LOOKUP evidence for every class (formhp-classcost-lookup-1107)
    det = rec.scale_detail()
    assert det is not None and set(det) == {M, X16, X4}
    assert all(d["source"].startswith("fit n=") and d["d_ref"] > 0 for d in det.values())
    sc_ = rec.measured_scale()
    assert sc_[1] == sc_[2] == 1.0 and sc_[5] < sc_[4] < 1.0                # review R3: the V100 x16 is strictly slower than the 3080, the x4 than the x16
    assert {t: det[c]["speed"] for t, c in rec.peer_classes.items()} == sc_
    assert _recorder().scale_detail() is None and _recorder().measured_scale() is None              # no evidence: the link rates stay
    assert _drive(_recorder(classes=False), np.random.default_rng(5)).scale_detail() is None
    assert _drive(_recorder(), np.random.default_rng(5)).scale_detail() is None                     # per-expert fits alone: no scale (the per-distinct route is gone)


def test_the_driver_line_shows_cost_source_and_speed_per_class_and_keeps_the_lane_rates(caplog):
    rec = _drive_lk(_recorder(), np.random.default_rng(5), lines=14, cens_level=20.0)
    tc.arm(rec)
    try:
        d = _driver(tier_class_table(4, ()))
        d.executor.peer_link_gbs = {4: 6.0, 5: 1.5}
        caplog.set_level(logging.INFO)
        assert d.on_measured_scale(rec.measured_scale(), rec.class_window_costs() or {}) is True
    finally:
        tc.disarm()
    msg = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-TIER-SCALE" in r.getMessage()]
    assert len(msg) == 1 and "EQUAL WORK" in msg[0] and "fit n=" in msg[0] and "d_ref=" in msg[0] and X4 in msg[0] and "speed " in msg[0]
    assert d.executor.peer_link_gbs == {4: 6.0, 5: 1.5}                    # the lanes' GB/s are not the planner's weight
    assert d.executor.peer_bw == d.executor.peer_margin_scale and max(d.executor.peer_bw.values()) <= 1.0


def test_the_on_line_names_the_equal_work_rule_and_the_new_effect_keys():
    line = sc.p1_on_line()
    assert "EQUAL WORK" in line and "partner_speed_min" in line and "partner_speed_measured" in line


def test_p1_effect_counts_the_speed_in_use(monkeypatch):
    from flliper.srt import feature_effect as fe

    seen = {}
    monkeypatch.setattr(fe, "count", lambda name, key, v: seen.__setitem__(key, v))
    d = _driver(tier_class_table(4, ()))
    d.executor.peer_margin_scale = {1: 1.0, 2: 1.0, 4: 0.6, 5: 0.45}
    d.skips = {"scale_updates": 3}
    d.partner_free_homes = lambda: {}
    d.jobs_done = 0
    d._p1_effect(60.0, 0)
    assert seen["partner_speed_min_now"] == 0.45 and seen["partner_speed_measured_now"] == 1.0
    d.skips = {}
    d._p1_effect(60.0, 0)
    assert seen["partner_speed_measured_now"] == 0.0                       # the link-rate guess still plans


def test_the_grow_lane_budget_reads_only_the_link_rates_and_never_the_planner_weights(monkeypatch):
    from test_formhp_growlane_1107 import T4, _stub

    d, ex = _stub(room_floor=0)
    d.executor.peer_link_gbs = {T4: 6.0}
    d.executor.peer_bw = {T4: 0.8}                                         # what the cascade's measured speed leaves there
    monkeypatch.setenv("FLLIPER_FORMHP_GROW_LANE_WAIT_MS", "300")
    from flliper.srt.formhp_plan import expert_layer_bytes

    want = max(1, int(0.3 * 6.0e9 / expert_layer_bytes()))
    assert ex._lane_budget(d, {(0, T4): 5}) == want
    d.executor.peer_link_gbs = {}                                         # review F2: no link rate known (the differ filter, no external seats)
    assert ex._lane_budget(d, {(0, T4): 5}) == want                       # the design guess (fastest 6 GB/s) -- NOT the dimensionless 0.8 as GB/s
    del d.executor.peer_link_gbs
    assert ex._lane_budget(d, {(0, T4): 5}) == want


def test_the_executor_has_link_rates_of_its_own_and_construct_fills_them_unfiltered():
    from test_formhp_swap_lfu_1026 import lexec, tables

    ex = lexec(tables(1))
    assert ex.peer_link_gbs == {} and ex.peer_bw == {}                    # created in __init__, not borrowed from peer_bw
    src = open(__import__("flliper.srt.formhp_construct", fromlist=["x"]).__file__).read()
    wire = src[src.index("executor.peer_link_gbs = {int(peer_tier(s))"):]
    wire = wire[:wire.index("if _ext:")]
    assert "link_gbs" in wire and "swap_link_rates" not in wire and "differ" not in wire    # every partner seat with a rate > 0


def test_the_request_chance_is_equalised_too_so_a_card_with_few_requests_gets_no_discount():
    """Review F1 (bs1): x16 fixed 60 / per 15 / d 0.6 / p 0.45 against x4 fixed 120 / per 15 / d 0.3 / p 0.25."""
    by = {X16: cc.ClassCost(X16, 60.0, 15.0, "distinct", 9.0, "fit", "measured"), X4: cc.ClassCost(X4, 120.0, 15.0, "distinct", 9.0, "fit", "measured")}
    got = cc.equal_work_speeds(by, {X16: (0.6, 0.45), X4: (0.3, 0.25)})
    assert abs(got[X4]["p_ref"] - 0.35) < 1e-12 and abs(got[X4]["d_ref"] - 0.45) < 1e-12 and got[X4]["p_own"] == 0.25
    own_p = (60.0 * 0.45 + 15.0 * 0.45) / (120.0 * 0.25 + 15.0 * 0.45)          # the discounted form: 0.92
    assert abs(own_p - 0.92) < 0.01
    assert abs(got[X4]["speed"] / got[X16]["speed"] - 0.57) < 0.01 and got[X4]["speed"] < got[X16]["speed"]


def test_a_cost_that_is_not_a_finite_non_negative_number_gives_no_scale_not_speed_one():
    ops = {M: (10.0, 1.0), X16: (8.0, 1.0), X4: (3.0, 1.0)}
    for bad in (float("nan"), float("inf"), -1.0):
        by = _by()
        by[X4].per_us = bad
        assert cc.equal_work_speeds(by, ops) is None
        by = _by()
        by[X16].fixed_us = bad
        assert cc.equal_work_speeds(by, ops) is None
    assert cc.equal_work_speeds(_by(m=(0.0, 0.0)), {M: (10.0, 1.0), X16: (8.0, 1.0), X4: (3.0, 1.0)})[M]["speed"] == 1.0   # a class that costs 0 is the fastest
    assert cc.equal_work_speeds(_by(), {M: (float("nan"), 1.0), X16: (8.0, 1.0), X4: (3.0, 1.0)}) is None
    assert cc.equal_work_speeds(_by(), {M: (10.0, float("nan")), X16: (8.0, 1.0), X4: (3.0, 1.0)}) is None


def test_the_scale_line_names_the_window_cost_as_information_and_the_p_of_every_class(caplog):
    rec = _drive_lk(_recorder(), np.random.default_rng(5), lines=14, cens_level=20.0)
    tc.arm(rec)
    try:
        d = _driver(tier_class_table(4, ()))
        caplog.set_level(logging.INFO)
        d.on_measured_scale(rec.measured_scale(), rec.class_window_costs() or {})
    finally:
        tc.disarm()
    msg = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-TIER-SCALE" in r.getMessage()][0]
    assert "information only" in msg and "NOT their ratio" in msg and "p_ref=" in msg and " p=" in msg
