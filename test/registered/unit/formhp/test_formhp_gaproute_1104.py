# SPDX-License-Identifier: Apache-2.0
"""formhp-gaproute-1104 (package W H-W2, reviews pw2 v1/v2): the plan's admission gate takes the tuner's MEASURED route gaps.
Mapping (F1/R6): min_gap = gap_host_cpu, peer_margin = gap_host_peer - gap_host_cpu SIGNED (the comparator subtracts the
margin unclamped); peers step min_gap = gap_peer_cpu; unmeasured routes keep their old thresholds (peer route min_gap +
peer_margin); adoption starts with cost_src=fit (F6). Wiring pinned through CascadeExecutor.plan_programs with the C++
planner on AND off (samples P7/P10/P13-P16 of review pw2 v2, killed mutants M3/M4/M6/M7/M9/M10 there). CPU only.
"""

from __future__ import annotations

import logging
import math
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe.formhp_swap_tune import TuneValue
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_swap_lfu_1026 import E, ids_of, lexec, tables  # noqa: F401

register_cpu_ci(est_time=25, suite="base-a-test-cpu")

BJ = {"host_peer": 19.0, "host_cpu": 1.0, "peer_cpu": 1.07}


@pytest.fixture(autouse=True)
def _strict(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PLACE_COST_ON", "0")  # the strict tier order, as the swap_lfu fixture
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LFU_NOISE_Z", "0")  # isolate the gate from the +/- z sigma margin


def _tv(vals, src="measured"):
    return {r: TuneValue(v, src if isinstance(src, str) else src[r]) for r, v in vals.items()}


def _measured(ex, vals, cost_src="fit", src="measured"):
    tv = _tv(vals, src)
    ex.tuner.gap = lambda r: tv[r]
    ex.tuner.tier_costs = lambda: ({0: 2.2, 1: 5.7, 2: 66.0}, cost_src)


def _gates(hs):
    return hs.min_gap, hs.min_gap + hs.peer_margin


# -- F1: mapping exact, signed, with the named fallbacks --------------------------------------------------------------


def test_measured_routes_map_exactly():
    hs, ps = sc._gap_route_settings(sc.CascadeSettings(), _tv(BJ), True)
    assert _gates(hs) == (1.0, 19.0)  # CPU route = hc; peer route = gap + margin = hp
    assert ps.min_gap == 1.07


def test_P3_inversion_keeps_routes_apart_signed():
    hs, _ps = sc._gap_route_settings(sc.CascadeSettings(), _tv({"host_peer": 1.0, "host_cpu": 1.5, "peer_cpu": 1.0}), True)
    assert _gates(hs) == (1.5, 1.0)  # cpu 1.5, peer 1.0 -- each route its OWN measured threshold, margin = -0.5


def test_P2_partial_keeps_the_peer_route_at_three():
    s = sc.CascadeSettings()
    hs, _ps = sc._gap_route_settings(s, _tv({"host_peer": 11.5, "host_cpu": 1.0, "peer_cpu": 1.07},
                                            {"host_peer": "seed", "host_cpu": "measured", "peer_cpu": "measured"}), True)
    assert _gates(hs)[1] == _gates(s)[1]  # unmeasured peer route keeps min_gap + peer_margin (= 3.0)


def test_measured_inf_closes_only_its_own_route():
    hs, _ps = sc._gap_route_settings(sc.CascadeSettings(), _tv({"host_peer": float("inf"), "host_cpu": 1.0,
                                                                "peer_cpu": 1.0}), True)
    assert hs.min_gap == 1.0 and math.isinf(hs.peer_margin) and hs.peer_margin > 0


def test_switch_off_is_inert():
    os.environ["FLLIPER_FORMHP_SWAP_GAP_ROUTE"] = "0"
    try:
        s = sc.CascadeSettings()
        hs, ps = sc._gap_route_settings(s, _tv(BJ), True)
        assert hs is s and ps is s
    finally:
        del os.environ["FLLIPER_FORMHP_SWAP_GAP_ROUTE"]


# -- F3/R3: the wiring, pinned at the plan_programs level (samples P7/P10/P13-P16) --------------------------------------


@pytest.mark.parametrize("cpp", ["1", "0"])
def test_P4_peer_lead_10_moves_flat_not_under_the_route_gate(monkeypatch, cpp):
    """A 3080 expert 10 above the coldest 5090 expert: flat (3.0) moves it, the bj gate (19) does not."""
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_CPP", cpp)
    tabs = tables(1)
    h = np.zeros(E)
    h[ids_of(tabs, TIER_HOST)] = 5.0
    h[ids_of(tabs, TIER_PEER1) + ids_of(tabs, TIER_PEER2)] = 4.0
    p = ids_of(tabs, TIER_PEER1)[0]
    h[p] = 15.0
    ex = lexec(tabs)
    ex.heat[0] = h
    flat = ex.plan_programs()[0]
    ex2 = lexec(tables(1))
    ex2.heat[0] = h.copy()
    _measured(ex2, BJ)
    route = ex2.plan_programs()[0]
    assert any(int(x.swap.promote) == p for x in flat)
    assert not any(int(x.swap.promote) == p for x in route)


@pytest.mark.parametrize("cpp", ["1", "0"])
def test_P7_cpu_lead_12_moves_under_the_route_gate_busy_included(monkeypatch, cpp):
    """CPU expert 1.2 over EVERY 3080 expert at the base heat: route peer_cpu 1.07 admits, flat 1.5 not (busy-filter in)."""
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_CPP", cpp)
    tabs = tables(1)
    h = np.zeros(E)
    h[ids_of(tabs, TIER_HOST)] = 50.0
    h[ids_of(tabs, TIER_PEER1) + ids_of(tabs, TIER_PEER2)] = 10.0
    c = ids_of(tabs, TIER_CPU)[0]
    h[c] = 11.2
    ex = lexec(tabs)
    ex.heat[0] = h
    _measured(ex, BJ)
    hs, ps = sc._gap_route_settings(ex.settings, _tv(BJ), True)
    hb, pb = ex._busy_layers(hs, ps)
    assert (bool(hb[0]), bool(pb[0])) == (False, True)
    ch = ex.plan_programs()[0]
    exf = lexec(tables(1))
    exf.heat[0] = h.copy()
    chf = exf.plan_programs()[0]
    assert any(int(x.swap.promote) == c for x in ch)
    assert not any(int(x.swap.promote) == c for x in chf)


def test_P10_marginal_off_is_inert():
    """tier_costs() says mean -> fit_ok False -> nothing adopted, the flat settings stay (also the rule's source)."""
    ex = lexec(tables(1))
    _measured(ex, BJ, cost_src="mean")
    ex.plan_programs()
    assert ex._rule_settings is ex.settings


def test_P13_on_line_once_per_source_flip(caplog):
    ex = lexec(tables(1))
    caplog.set_level(logging.INFO)
    ex.plan_programs()  # seeds
    _measured(ex, BJ, cost_src="kept")
    ex.plan_programs()
    ex.plan_programs()
    _measured(ex, BJ, cost_src="fit")
    ex.plan_programs()
    lines = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-GAPS" in r.getMessage()]
    assert len(lines) == 3
    assert "cost_src=fit" in lines[-1] and "cost_src=kept" in lines[1] and "cost_src=mean" in lines[0]


@pytest.mark.parametrize("cpp", ["1", "0"])
def test_P14_busy_layer_still_holds_the_peer_lead(monkeypatch, cpp):
    """The layer is busy through the CPU candidate; the 3080 lead of 10 must still stay under the route gate (kills M4)."""
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_CPP", cpp)
    tabs = tables(1)
    h = np.zeros(E)
    h[ids_of(tabs, TIER_HOST)] = 5.0
    h[ids_of(tabs, TIER_PEER1) + ids_of(tabs, TIER_PEER2)] = 4.0
    p = ids_of(tabs, TIER_PEER1)[0]
    c = ids_of(tabs, TIER_CPU)[0]
    h[p] = 15.0
    h[c] = 30.0
    ex = lexec(tabs)
    ex.heat[0] = h
    _measured(ex, BJ)
    ch = ex.plan_programs()[0]
    assert any(int(x.swap.promote) == c for x in ch)
    assert not any(int(x.swap.promote) == p for x in ch)


@pytest.mark.parametrize("cpp", ["1", "0"])
def test_P15_routes_stay_kept_apart(monkeypatch, cpp):
    """hc=1.0, pc=2.0, lead 1.5: CPU -> 3080 must NOT move (pc), CPU -> 5090 must move (hc) -- kills M3/M4."""
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_CPP", cpp)
    tabs = tables(1)
    gap2 = {"host_peer": 19.0, "host_cpu": 1.0, "peer_cpu": 2.0}
    h = np.zeros(E)
    h[ids_of(tabs, TIER_HOST)] = 50.0
    h[ids_of(tabs, TIER_PEER1) + ids_of(tabs, TIER_PEER2)] = 10.0
    c = ids_of(tabs, TIER_CPU)[0]
    h[c] = 11.5
    ex = lexec(tabs)
    ex.heat[0] = h
    _measured(ex, gap2)
    ch = ex.plan_programs()[0]
    h2 = np.zeros(E)
    h2[ids_of(tabs, TIER_HOST)] = 10.0
    h2[ids_of(tabs, TIER_PEER1) + ids_of(tabs, TIER_PEER2)] = 20.0
    h2[c] = 11.5
    ex2 = lexec(tables(1))
    ex2.heat[0] = h2
    _measured(ex2, gap2)
    ch2 = ex2.plan_programs()[0]
    assert not any(int(x.swap.promote) == c for x in ch)
    assert any(int(x.swap.promote) == c and sc.pair_route(x) == "host_cpu" for x in ch2)


def test_P16_rule_inversions_counts_with_the_effective_settings():
    tabs = tables(1)
    h = np.zeros(E)
    h[ids_of(tabs, TIER_HOST)] = 5.0
    h[ids_of(tabs, TIER_PEER1) + ids_of(tabs, TIER_PEER2)] = 4.0
    p = ids_of(tabs, TIER_PEER1)[0]
    h[p] = 15.0
    ex = lexec(tabs)
    ex.heat[0] = h
    _measured(ex, BJ)
    ex.plan_programs()
    ex.heat[0] = h
    assert ex.rule_inversions() == 0  # lead 10 < 19: the rule acts on nothing -- the instrument must agree


def test_P11_the_no_spare_source_is_the_driver_not_the_executor():
    # w_gap_route reads the merged counter from the DRIVER's self.skips (:9265); the executor has none (:11547 merges at
    # the plan hand-over) -- a component fed from the wrong object would sit at 0 forever
    ex = lexec(tables(1))
    assert not hasattr(ex, "skips")


# -- review v3: T1-T3 pin the parts R3's probes left open (mutants M11-M14) --------------------------------------------


def test_T1_rule_inversions_part_b_prices_with_the_peer_gap():
    # hc=1.0 != pc=2.0, CPU lead 1.5 over the coldest 3080 expert: the part-b count must use pc (0 violations);
    # with the HOST gap it would count 1 -- that is mutant M11
    tabs = tables(1)
    h = np.zeros(E)
    h[ids_of(tabs, TIER_HOST)] = 50.0
    h[ids_of(tabs, TIER_PEER1) + ids_of(tabs, TIER_PEER2)] = 10.0
    c = ids_of(tabs, TIER_CPU)[0]
    h[c] = 11.5
    ex = lexec(tabs)
    ex.heat[0] = h
    _measured(ex, {"host_peer": 19.0, "host_cpu": 1.0, "peer_cpu": 2.0})
    ex.plan_programs()
    ex.heat[0] = h
    assert ex.rule_inversions() == 0


def test_T2_effect_verdict_reads_p50_and_the_shared_reference():
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    # the window verdict is on the p50 (M13: p90 would flip the first case), against the module constant (M14)
    f = fe.register("w_gap_route_probe", "cold_share_since_commit", sc.GAP_ROUTE_COLD_REF, None,
                    lower_is_better=True, verdict_fn=sc._gap_effect_verdict)
    assert f.hyp.target == pytest.approx(0.016)
    for v in (0.005, 0.010, 0.9):
        fe.observe("w_gap_route_probe", v)
    assert sc._gap_effect_verdict(f, 60.0)[0] == "OK"  # p50 0.01 <= ref; p90 (~0.8) would say IMPL_GAP
    f.clear()
    f.samples["metric"] = [0.02, 0.03, 0.04]
    assert sc._gap_effect_verdict(f, 60.0)[0] == "IMPL_GAP"
    # the REAL registration in _gap_effect_components must carry the same reference as the constant
    drv = types.SimpleNamespace(skips={"no_spare": 0}, totals={"host_peer": 0}, executor=None)
    sc._gap_effect_components(drv, 60.0)
    real = fe.register("w_gap_route", "-", 0.0, None)  # idempotent register: returns the helper's record
    assert real.hyp.target == pytest.approx(sc.GAP_ROUTE_COLD_REF)


def test_T3_components_come_from_the_driver_counters():
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    drv = types.SimpleNamespace(skips={"no_spare": 50}, totals={"host_peer": 30}, executor=None)
    sc._gap_effect_components(drv, 60.0)  # first window: baseline only
    drv.skips["no_spare"] = 90
    drv.totals["host_peer"] = 50
    sc._gap_effect_components(drv, 60.0)
    f = fe.register("w_gap_route", "-", 0.0, None)
    assert f.samples.get("no_spare_per_min", []) == [40.0]  # M12 (ex.skips) would read 0 here
    assert f.samples.get("host_peer_pairs_per_min", []) == [20.0]
