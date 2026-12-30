# SPDX-License-Identifier: Apache-2.0
"""formhp-partnerbal-1108: the decode partner balance moves experts by the MEASURED finish time of the partner cards, not by heat
(the 3080s answer last in 84 % of the layer samples, 11.8 ms per round against 6.3 ms on the V100 x16).

Pinned (CPU only, plain pytest):
  * the rule takes the slow partner by its MEASURED finish, also when it holds LESS heat than the fast one (mutant "by heat" = red);
  * the 4-cycle: slow partner's hottest -> 5090, 5090's coldest -> fast partner, its coldest -> CPU row, CPU's hottest -> the freed slot;
  * equal finish / overshoot / no payback within the horizon / a colder candidate than the 5090's coldest / a hotter CPU row without price = no cycle;
  * the executor: plan_programs takes the cycles as BalanceCycle through take(), net moves = 4 single moves on existing routes, a permutation;
    one step per PEERSKEW window (the same picture is never acted on twice), switch off = nothing;
  * the instrument: partner_finish_ms per partner tier and spread_ms on the FORMHP-SWAP-TUNE line.
"""

from __future__ import annotations

import dataclasses
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt import formhp_partner_balance as pb
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe.expert_heat_migration import tier_class_table
from flliper.srt.layers.moe.formhp_swap_tune import TuneValue
from flliper.srt.layers.moe.formhp_swaps import TierTables
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

T4, T5 = 4, 5


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(pb.ENV_ON, raising=False)
    monkeypatch.delenv(pb.ENV_PER_LAYER, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PLACE_COST_ON", "0")
    yield
    pb.set_active(None)


# ---------------------------------------------------------------------------------------------------------------------------
# the pure rule
# ---------------------------------------------------------------------------------------------------------------------------
#        host 0-3            tier1 (3080) 4-8      tier4 (V100 x16) 9-13    CPU 14-16
ROW = [0] * 4 + [TIER_PEER1] * 5 + [T4] * 5 + [TIER_CPU] * 3
#: the 3080 holds LESS heat (30) than the x16 (80) but is measured SLOWER (260 against 140 us in this layer)
HEAT = [50, 50, 50, 5] + [20, 3, 3, 2, 2] + [20, 20, 20, 17, 3] + [4, 1, 1]
PRICES = [("distinct", 3.58), ("lookups", 6.7)]   # the 3080's Marlin class per touched expert, the sm70 class per lookup


def rule(**kw):
    a = dict(tiers=[TIER_PEER1, T4], finish_us=[260.0, 140.0], prices=PRICES, share=[0.8, 0.2], lookups=16.0, horizon_rounds=1e5,
             cycle_cost_us=5600.0, host_per_us=1.5, host_us=60.0, cpu_per_us=None, max_cycles=2, tier_host=TIER_HOST, tier_cpu=TIER_CPU)
    a.update(kw)
    heat = a.pop("heat", HEAT)
    return pb.plan_layer_cycles(np.asarray(heat, np.float64), ROW, **a)


def test_the_slow_partner_by_measured_finish_gives_to_the_fast_one_even_when_it_holds_less_heat():
    cyc = rule()
    assert len(cyc) == 1, cyc
    cy = cyc[0]
    assert (cy.slow, cy.fast) == (TIER_PEER1, T4), cy   # by finish time: 3080 slow, x16 fast (by heat it would be the reverse)
    assert (cy.c, cy.v, cy.w, cy.z) == (4, 3, 13, 14), cy   # 3080's hottest, 5090's coldest, x16's coldest, CPU's hottest
    assert cy.d_slow_us > 0.0 and cy.gain_us > 0.0
    # the second cycle stops: the 3080's next hottest (3) is colder than the 5090's next coldest (50) -- the 5090 never gets colder
    assert rule(max_cycles=5) == cyc


def test_the_mirrored_measurement_mirrors_the_cycle():
    """Same heat, the x16 measured slower: the x16 gives (heat plays no role in the direction)."""
    cyc = rule(finish_us=[140.0, 260.0], share=[0.2, 0.8])
    assert len(cyc) == 1 and (cyc[0].slow, cyc[0].fast) == (T4, TIER_PEER1), cyc
    assert cyc[0].c == 9 and cyc[0].w in (7, 8)   # the x16's hottest goes up, the 3080's coldest (2, lower id first) to the CPU row


def test_equal_finish_or_overshoot_moves_nothing():
    assert rule(finish_us=[200.0, 200.0]) == []
    # the gap (1 us) is smaller than the cycle's own shift: the x16 would end later than the 3080
    assert rule(finish_us=[141.0, 140.0]) == []


def test_no_payback_within_the_horizon_moves_nothing():
    assert rule(horizon_rounds=100.0) == []     # 1.3 us x 100 rounds < two pairs' price 5.6 ms
    assert len(rule(horizon_rounds=1e4)) == 1


def test_the_5090_never_gets_colder_and_the_cpu_row_never_hotter_without_a_price():
    hot_host = list(HEAT)
    hot_host[3] = 25.0                          # the 5090's coldest (25) is hotter than the 3080's hottest (20)
    assert rule(heat=hot_host) == []
    hot_w = list(HEAT)
    hot_w[13] = 9.0                             # the x16's coldest (9) is hotter than the CPU's hottest (4)
    assert rule(heat=hot_w) == []
    assert len(rule(heat=hot_w, cpu_per_us=0.0)) == 1   # with a CPU price (0 here) the extra touches are priced instead


def test_blocked_experts_take_no_move():
    # the 3080's hottest pinned: its next (3) is colder than the 5090's coldest (5) -> no cycle; the 5090's coldest pinned -> the next (50) is hotter
    assert rule(blocked={4}) == [] and rule(blocked={3}) == []


# ---------------------------------------------------------------------------------------------------------------------------
# the executor
# ---------------------------------------------------------------------------------------------------------------------------
L, E = 4, 24
CAP = {TIER_HOST: 4, TIER_PEER1: 5, TIER_PEER2: 5, T4: 4, T5: 3, TIER_CPU: 3}   # host 0-3, p1 4-8, p2 9-13, x16 14-17, x4 18-20, cpu 21-23
LAYER_HEAT = [50, 50, 50, 5] + [40, 10, 10, 10, 10] + [20, 10, 10, 10, 10] + [8, 8, 8, 2] + [6, 6, 6] + [3, 1, 1]
SEATS = (TIER_PEER1, TIER_PEER2, T4, T5)


class _Costs:
    def __init__(self):
        self._c = [types.SimpleNamespace(unit="distinct", per_us=3.58), types.SimpleNamespace(unit="distinct", per_us=3.58),
                   types.SimpleNamespace(unit="lookups", per_us=6.7), types.SimpleNamespace(unit="lookups", per_us=6.7)]

    def seat_cost(self, j):
        return self._c[j]


def world():
    tabs = TierTables.initial(L, E, CAP)
    s = dataclasses.replace(sc.CascadeSettings(), background=False, summary_every_s=0.0, tune_every_s=0.0)
    tc = tier_class_table(4)
    ex = sc.CascadeExecutor(tabs, s.executor_config(s.class_pairs(), tier_class=tc), s, top_k=8)
    ex.heat[:] = np.asarray(LAYER_HEAT, np.float64)[None, :]
    ex._busy_layers = lambda *a: (np.zeros(L, bool), np.zeros(L, bool))   # the heat-ranked steps rest: only the balance step plans
    ex.tuner.t_round = lambda: TuneValue(0.02, "measured")
    ex.tuner.memory_rounds = lambda: 100.0
    ex.tuner.swap_cost = lambda: TuneValue(0.0028, "measured")
    return tabs, ex


def balance():
    now = [0.0]
    b = pb.PartnerBalance(SEATS, layers=L, top_k=8, costs=_Costs(), host_costs=(30.6, 1.5), emit=lambda s: None, clock=lambda: now[0])
    pb.set_active(b)
    b.on_hits({"rows": 2.0, "distinct": [[4.0] * L] + [[3.0] * L] * 4, "lookups": [[4.0] * L] * 5})
    return b, now


def window(b, now, t, fin=(260.0, 255.0, 140.0, 185.0)):
    now[0] = t
    meds = [[fin[j]] * L for j in range(4)]
    b.on_skew(meds, {"seat_sum_med_ms": [fin[j] * L / 1e3 for j in range(4)], "last_share": [0.43, 0.41, 0.064, 0.097], "samples": 9})


def moves(ex, chosen):
    mv = sc.net_moves(ex.tables, chosen)
    sc.check_permutation(mv)
    return {(l, e): (int(st), int(dt)) for l, e, st, _sa, dt, _da in mv}


def test_the_executor_takes_the_cycle_by_measured_finish_and_moves_each_expert_once():
    _t, ex = world()
    b, now = balance()
    window(b, now, 0.0)
    window(b, now, 200.0)   # the x16 has been the fastest for 200 s = 10000 rounds: the cycle pays back
    chosen, *_ = ex.plan_programs()
    mv = moves(ex, chosen)
    for l in range(1, L):   # layer 0 is skipped (its arrival carries the round's start)
        assert mv[(l, 4)] == (TIER_PEER1, TIER_HOST), mv      # the slow 3080's hottest -> 5090
        assert mv[(l, 3)] == (TIER_HOST, T4), mv              # the 5090's coldest -> the fast x16
        assert mv[(l, 17)] == (T4, TIER_CPU), mv              # the x16's coldest -> CPU row
        assert mv[(l, 21)] == (TIER_CPU, TIER_PEER1), mv      # the CPU's hottest -> the 3080's freed slot
    assert not any(l == 0 for l, _e in mv)
    assert len(mv) == 4 * (L - 1)
    assert b.cycles_total == L - 1 and b.last_cycles == L - 1
    # the same picture is never acted on twice; the window after the step is the first that measured it -> not yet either
    chosen2, *_ = ex.plan_programs()
    assert not chosen2
    window(b, now, 210.0)
    assert not ex.plan_programs()[0]
    window(b, now, 220.0)
    assert ex.plan_programs()[0]


def test_a_young_imbalance_or_the_switch_off_moves_nothing(monkeypatch):
    _t, ex = world()
    b, now = balance()
    window(b, now, 0.0)   # age 0 -> horizon = the usage memory (100 rounds): no cycle pays back
    assert not ex.plan_programs()[0]
    assert "no_cycle" in b.summary()
    window(b, now, 200.0)
    monkeypatch.setenv(pb.ENV_ON, "0")
    assert not ex.plan_programs()[0]
    monkeypatch.setenv(pb.ENV_ON, "1")
    assert ex.plan_programs()[0]


def test_a_flipped_picture_resets_the_horizon():
    _t, ex = world()
    b, now = balance()
    window(b, now, 0.0)
    window(b, now, 200.0, fin=(260.0, 255.0, 190.0, 150.0))   # now the x4 is the fastest: its age starts at 200 s
    assert b.snapshot().age_s == 0.0
    assert not ex.plan_programs()[0]


def test_the_summary_line_carries_partner_finish_and_spread():
    _t, ex = world()
    b, now = balance()
    window(b, now, 0.0)
    line = ex.tuner.line()
    assert "partnerbal on" in line and "partner_finish_ms=t1:1.04,t2:1.02,t4:0.56,t5:0.74" in line and "spread_ms=0.48" in line, line


def test_attach_seat_hits_wires_the_balance_on_a_boot_with_external_cards(monkeypatch, caplog):
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_peerskew as ps
    from flliper.srt import formhp_topology as topo

    monkeypatch.setenv(topo.PEER_CARDS_ENV, "name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;"
                       "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=0,vram=14500,bdf=0000:14:00.0;"
                       "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=0,vram=14500,"
                       "bdf=0000:11:00.0")
    obs = types.SimpleNamespace(seat_hits=None, class_fit=None)
    ins = types.SimpleNamespace(external_cards=2, budgets_mib=(32607, 20480, 20480, 14500, 14500), model_dir="", top_k=10, hidden_size=2560)
    boot = types.SimpleNamespace(inputs=ins, layer_plan=None, num_layers=8)
    try:
        with caplog.at_level("INFO"):
            rec = fc.attach_seat_hits(obs, boot)
        b = obs.partner_balance
        assert pb.active() is b and b.tiers == (TIER_PEER1, TIER_PEER2, T4, T5)
        assert b.on_skew in ps.WINDOW_LISTENERS and b.on_hits in rec.callbacks
        assert any(r.getMessage().startswith("FORMHP-PARTNERBAL ON") for r in caplog.records)
    finally:
        b = getattr(obs, "partner_balance", None)
        if b is not None:
            b.detach()
        if getattr(obs, "class_fit", None) is not None:
            obs.class_fit.detach()
