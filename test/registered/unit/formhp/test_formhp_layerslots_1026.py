# SPDX-License-Identifier: Apache-2.0
"""formhp-layerslots-1026: expert slots PER LAYER by measured heat (formhp_layer_slots + the placement / construct / KV elastic
seams that must accept per-layer counts). CPU only."""

from __future__ import annotations

import gzip
import itertools
import json
import os
import shutil
import types

import numpy as np
import pytest

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_layer_slots as ls
from flliper.srt.formhp_placement import (
    TIER_CPU,
    TIER_HOST,
    TIER_PEER1,
    TIER_PEER2,
    PlacementError,
    deal_placement,
    read_placement_json,
    write_placement_json,
)
from flliper.srt.pdflip import d_seat_vram as V
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

HERE = os.path.dirname(os.path.abspath(__file__))
PRIOR_GZ = os.path.join(HERE, "fixtures", "formhp_heat_drawn_48x512.json.gz")
PRIOR_META = os.path.join(HERE, "fixtures", "formhp_heat_drawn_48x512.json.meta.json")
CARDS = (32607, 20480, 20480)


def _prior(tmp_path, meta=True):
    path = str(tmp_path / "heat.json")
    with gzip.open(PRIOR_GZ, "rb") as src, open(path, "wb") as dst:
        shutil.copyfileobj(src, dst)
    if meta:
        shutil.copy(PRIOR_META, path + ".meta.json")
    return path


def _heat20():
    with gzip.open(PRIOR_GZ, "rt") as handle:
        d = json.load(handle)
    return np.array([d[str(l)] for l in range(len(d))], np.float64)


# ------------------------------------------------------------------------------------------------------------------------------
# the greedy
# ------------------------------------------------------------------------------------------------------------------------------
def test_greedy_matches_brute_force_on_small_concave_curves():
    rng = np.random.default_rng(7)
    for _ in range(30):
        L, E = 3, 6
        curves = -np.sort(-rng.integers(0, 50, size=(L, E)).astype(float), axis=1)
        lo, hi = [1] * L, [E - 1] * L
        for budget in range(sum(lo), sum(hi) + 1):
            n = ls.greedy_counts(curves, budget, lo, hi)
            best = max(sum(curves[l, :c[l]].sum() for l in range(L))
                       for c in itertools.product(*[range(lo[l], hi[l] + 1) for l in range(L)]) if sum(c) == budget)
            assert int(n.sum()) == budget
            assert sum(curves[l, :n[l]].sum() for l in range(L)) == pytest.approx(best)


def test_greedy_refuses_a_budget_below_the_floors():
    with pytest.raises(ls.LayerSlotError):
        ls.greedy_counts(np.ones((4, 8)), 3, [1] * 4, [7] * 4)


def test_peer_split_hits_every_capacity_exactly_with_a_floor():
    block = np.array([5, 4, 7, 2, 9, 3])
    a, b = ls.split_peer_counts(block, [15, 15])
    assert int(a.sum()) == 15 and int(b.sum()) == 15
    assert np.array_equal(a + b, block) and (a >= 1).all() and (b >= 1).all()
    assert np.abs(a - b).max() <= 1  # equal cards: equal counts per layer up to the rounding of an odd block
    a, b = ls.split_peer_counts(block, [20, 10])
    assert int(a.sum()) == 20 and int(b.sum()) == 10


def test_peer_split_never_places_above_a_card_that_buys_one_per_layer():
    """nemochonk-1220 (hotfix 3): v100b bought 28 expert-layers on 28 layers; the floor of one lifted it on a layer the
    cumulative rounding left at 0, the later targets did not count the lift, and the boot died ("peer4: 29 expert-layers
    placed, the card buys 28", 20.12.). Before the fix 2409 of these 4000 blocks broke it."""
    rng = np.random.default_rng(0)
    L = 28
    for _ in range(4000):
        units = [5586, 5586, int(rng.integers(1300, 1700)), L]
        w = rng.uniform(0.6, 1.4, L)
        block = np.floor(w / w.sum() * sum(units)).astype(np.int64)
        block[: sum(units) - int(block.sum())] += 1
        outs = ls.split_peer_counts(block, units)
        assert [int(o.sum()) for o in outs] == units          # every card exactly at what it buys (the block is full)
        assert np.array_equal(sum(outs), block)               # every layer's block unchanged
        assert all((o >= 1).all() for o in outs)              # the floor of one holds where the capacity pays for it


def test_peer_split_refuses_a_block_above_all_capacities():
    with pytest.raises(ls.LayerSlotError):
        ls.split_peer_counts(np.array([5, 5, 5]), [4, 4])


# ------------------------------------------------------------------------------------------------------------------------------
# the prior in the fixtures (formhp_heat_drawn_48x512.json.gz) is drawn, no server counted it: per-layer counts and the before/after figures
# ------------------------------------------------------------------------------------------------------------------------------
def _drawn(L=48, E=512, lookups=1_000_000):
    """Lognormal curves, the rarely asked experts rarer than that; a layer's width falls from 0.91 to 0.68 over the first ten layers and grows to 1.51 at the last one. (numpy keeps RandomState's numbers.)"""
    rng, out = np.random.RandomState(1), []
    for width in 0.66 + 0.25 * np.exp(-np.arange(L) / 3.0) + 0.85 * (np.arange(L) / (L - 1.0)) ** 2.6:
        z = rng.standard_normal(E)
        p = np.exp(width * np.where(z < 0, 1.3 * z, z))
        c = np.floor(p / p.sum() * lookups)
        c[int(np.argmax(c))] += lookups - c.sum()
        out.append(c)
    return np.array(out)


def test_the_prior_in_the_fixtures_is_the_drawn_one():
    heat = _heat20()
    assert heat.shape == (48, 512) and (heat.sum(axis=1) == 1_000_000).all() and np.abs(heat - _drawn()).max() <= 1


def test_cold_lookups_drop_and_capacities_hold_on_the_drawn_prior():
    heat = _heat20()
    L, E = heat.shape
    units = {TIER_HOST: 101 * L, TIER_PEER1: 142 * L, TIER_PEER2: 142 * L}
    plan = ls.allocate_layer_slots(heat, units, num_experts=E, uniform_slots={TIER_HOST: 101, TIER_PEER1: 142, TIER_PEER2: 142},
                                   rows=(48, 2048))
    tot = plan.totals()
    for t, u in units.items():
        assert tot[t] == u
        assert int(plan.counts[t].min()) >= 1
    assert int(plan.counts[TIER_CPU].min()) >= 1
    assert all(int(sum(plan.counts[t][l] for t in plan.counts)) == E for l in range(L))
    m = plan.metrics
    # 4.68 % -> 4.03 % of all lookups cold, 22.5 -> 19.3 per token round
    assert m["before_share"] == pytest.approx(0.04684, abs=2e-4)
    assert m["after_share"] == pytest.approx(0.04025, abs=2e-4)
    assert m["after_per_token"] < m["before_per_token"] * 0.88
    assert m["after_host_share"] >= m["before_host_share"]
    assert not plan.is_uniform
    g = E - plan.counts[TIER_CPU]
    assert int(g[7]) > int(g[47])  # the wide middle layer gets more GPU experts than the concentrated last one
    lines = ls.plan_lines(plan)
    assert lines[0].startswith("layer-slots: PER LAYER by heat") and "expected cold" in lines[-1]


def test_uniform_heat_stays_uniform():
    heat = np.ones((4, 16))
    plan = ls.allocate_layer_slots(heat, {TIER_HOST: 12, TIER_PEER1: 8, TIER_PEER2: 8}, num_experts=16)
    assert plan.totals()[TIER_HOST] == 12
    assert int(plan.counts[TIER_HOST].max()) - int(plan.counts[TIER_HOST].min()) <= 1


def test_prior_kind(tmp_path):
    p = _prior(tmp_path)
    assert ls.prior_is_counts(p, _heat20())[0]
    os.remove(p + ".meta.json")
    ok, why = ls.prior_is_counts(p, _heat20())
    assert ok and "sums agree" in why
    ranking = np.tile(np.arange(16, 0, -1, dtype=float), (4, 1))
    ranking[1, 8:] = 0.0  # a ranking's zero tail: the layer sums disagree
    assert not ls.prior_is_counts(str(tmp_path / "none.json"), ranking)[0]


# ------------------------------------------------------------------------------------------------------------------------------
# the placement with per-layer capacity
# ------------------------------------------------------------------------------------------------------------------------------
def test_deal_per_layer_validates_and_round_trips(tmp_path):
    rng = np.random.default_rng(3)
    heat = rng.random((4, 16))
    lc = {TIER_HOST: [2, 4, 3, 1], TIER_PEER1: [3, 2, 2, 1], TIER_PEER2: [2, 3, 2, 1]}
    t = deal_placement(heat, {TIER_HOST: 2, TIER_PEER1: 2, TIER_PEER2: 2}, 16, 4, heat_source="x", layer_capacity=lc)
    assert not t.uniform
    for tier, c in lc.items():
        assert list(t.layer_counts(tier)) == c
    assert list(t.layer_counts(TIER_CPU)) == [9, 7, 9, 13]
    assert t.tier_totals()[TIER_HOST] == 10
    for l in range(4):  # the hottest go to the host on every layer
        hot = set(np.argsort(-heat[l], kind="stable")[: lc[TIER_HOST][l]].tolist())
        assert set(t.experts_of(TIER_HOST, l)) == hot
    assert "PER LAYER" in t.summary()
    path = write_placement_json(str(tmp_path / "p.json"), t)
    back = read_placement_json(path)
    assert np.array_equal(back.tier_of, t.tier_of) and list(back.layer_counts(TIER_HOST)) == lc[TIER_HOST]


def test_deal_per_layer_refuses_more_gpu_slots_than_experts_and_takes_an_empty_cpu_layer():
    # formhp-v100-1106 (every expert in VRAM): an EMPTY CPU tier on a layer is valid (was refused); more GPU slots
    # than the layer has experts is not
    t = deal_placement(None, {TIER_HOST: 1}, 4, 2, layer_capacity={TIER_HOST: [2, 4]})
    t.validate()
    assert int((t.tier_of[1] == 3).sum()) == 0 and int((t.tier_of[0] == 3).sum()) == 2
    with pytest.raises(PlacementError):
        deal_placement(None, {TIER_HOST: 1}, 4, 2, layer_capacity={TIER_HOST: [2, 5]})


# ------------------------------------------------------------------------------------------------------------------------------
# the boot plan
# ------------------------------------------------------------------------------------------------------------------------------
def test_boot_plan_goes_per_layer_on_a_counts_prior_and_names_the_uniform_cases(tmp_path):
    prior = _prior(tmp_path)
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, heat_prior=prior))
    assert not boot.tables.uniform and not boot.layer_plan.is_uniform
    plan = boot.plan
    for i, role in enumerate(fc.ROLES):
        assert boot.expert_layers_of(role) == plan.expert_layers[i] >= plan.slots[i] * boot.num_layers
        assert sum(boot.slots_of(role, l) for l in range(boot.num_layers)) == boot.expert_layers_of(role)
    lines = fc.plan_lines(boot)
    assert any("layer-slots: PER LAYER by heat" in ln for ln in lines)
    assert any("expected cold (prior, uniform -> per layer)" in ln for ln in lines)
    off = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, heat_prior=prior, layer_slots=False))
    assert off.tables.uniform and any("UNIFORM source=uniform (switched off" in ln for ln in fc.plan_lines(off))
    none = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS))
    assert none.tables.uniform and any("no heat prior" in ln for ln in fc.plan_lines(none))
    assert not any("layer slots" in n for n in none.notes)


def test_local_expert_count_is_per_layer(monkeypatch, tmp_path):
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, heat_prior=_prior(tmp_path)))
    monkeypatch.setattr(fc.fw, "formhp_active", lambda: True)
    monkeypatch.setattr(fc, "_PROCESS_BOOT", (boot, "host"))
    got = [fc.local_expert_count(512, layer_id=l) for l in range(boot.num_layers)]
    assert got == [boot.slots_of("host", l) for l in range(boot.num_layers)] and len(set(got)) > 1
    with pytest.raises(fc.FormhpConstructError):
        fc.local_expert_count(512)
    assert fc.local_expert_count(512, is_nextn=True, layer_id=3) == 512


# ------------------------------------------------------------------------------------------------------------------------------
# the KV elastic over per-layer rows
# ------------------------------------------------------------------------------------------------------------------------------
class _Spans:
    available = True

    def __init__(self):
        self.calls = []

    def set_spans(self, ptr, spans, now):
        self.calls.append((int(ptr), tuple(spans)))
        return 0


def test_arena_rows_give_up_the_same_depth_per_layer():
    rb, g = 100, 100
    rows = {0: 6, 1: 4, 2: 2}
    tensors = [ke._RowTensor(l, "w13", 0x1000 * (l + 1), V.RowTensorGeom(f"L{l}.w13", r, r, rb, r * rb), True)
               for l, r in rows.items()]
    arena = ke.ArenaRows(tensors, 0, g, _Spans())
    assert arena.slots_boot == 6
    assert [arena.rows_of(l, 6) for l in rows] == [6, 4, 2]
    assert [arena.rows_of(l, 4) for l in rows] == [4, 2, 1]  # depth 2, the smallest layer stops at MIN_HOST_SLOTS
    assert arena.freed(4) == (2 + 2 + 1) * rb
    assert arena.set_rows(4) == 0 and arena.rows_on == 4
    assert arena.mapped_prefix_bytes(1, "w13") == 2 * rb
    uni = ke.ArenaRows([ke._RowTensor(l, "w13", 0x1000 * (l + 1), V.RowTensorGeom(f"L{l}.w13", 6, 6, rb, 6 * rb), True)
                        for l in range(2)], 6, g, _Spans())
    assert all(uni.rows_of(l, k) == k for l in range(2) for k in range(1, 7))


# ------------------------------------------------------------------------------------------------------------------------------
# start placement == the cascade's target: zero pairs right after the boot
# ------------------------------------------------------------------------------------------------------------------------------
def _cascade(tables):
    from flliper.srt.layers.moe import formhp_swap_cascade as sc
    from flliper.srt.layers.moe.formhp_swaps import TierTables

    s = sc.CascadeSettings(background=False, summary_every_s=0.0, slots_per_peer=8, tune_every_s=0.0)
    tabs = TierTables(tables.tier_of.copy(), tables.slot_of.copy(), tables.cpu_row.copy())
    return sc, sc.CascadeExecutor(tabs, s.executor_config(s.class_pairs()), s, top_k=10)


@pytest.mark.parametrize("per_layer", [True, False])
def test_boot_placement_is_the_cascade_target_zero_pairs(tmp_path, per_layer):
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, heat_prior=_prior(tmp_path), layer_slots=per_layer))
    assert boot.tables.uniform is (not per_layer)
    sc, ex = _cascade(boot.tables)
    note = ls.seed_cascade_prior(ex, boot.heat)
    assert note.startswith("usage seed: prior")
    d = ex.tuner.decay_per_round().value
    for l in range(boot.num_layers):
        assert sc.tier_inversions(ex.heat[l], boot.tables.tier_of[l], ex.cfg.tier_class, d) == (0, 0), l
        assert sc.plan_lfu_layer(ex.heat[l], boot.tables.tier_of[l], ex.settings, tier_class=ex.cfg.tier_class) == [], l
    for l in range(boot.num_layers):
        ex.win[l] = ex.since[l] = 10 ** 6  # every layer due
    chosen, planned, link, deferred = ex.plan_lfu()
    assert (chosen, planned, link, deferred) == ([], {}, 0, 0)


def test_unseeded_usage_is_what_moved_formb21(tmp_path):
    """The defect the seed removes: a usage that starts at zero takes its target from the first prompt alone."""
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, heat_prior=_prior(tmp_path)))
    sc, ex = _cascade(boot.tables)
    rng = np.random.default_rng(0)
    prompt = rng.poisson(np.maximum(boot.heat / boot.heat.sum(axis=1, keepdims=True) * 4096 * 10, 0.0))
    for l in range(boot.num_layers):
        ex.observe_row(l, prompt[l])
    raw, _sig = sc.tier_inversions(ex.heat[0], boot.tables.tier_of[0], ex.cfg.tier_class, 0.9)
    assert raw > 0  # the prompt's sample alone disagrees with the prior's order
    sc2, ex2 = _cascade(boot.tables)
    ls.seed_cascade_prior(ex2, boot.heat)
    assert sc2.tier_inversions(ex2.heat[0], boot.tables.tier_of[0], ex2.cfg.tier_class, 0.9) == (0, 0)


def test_prior_usage_keeps_the_order_and_scales_every_layer():
    h = np.array([[3.0, 1.0, 2.0, 2.0], [0.0, 0.0, 0.0, 0.0], [10.0, 0.0, 5.0, 5.0]])
    u = ls.prior_usage(h, 100.0)
    assert u[0].sum() == pytest.approx(100.0) and u[2].sum() == pytest.approx(100.0) and not u[1].any()
    for l in (0, 2):
        assert list(np.argsort(-u[l], kind="stable")) == list(np.argsort(-h[l], kind="stable"))
        assert u[l][2] == u[l][3]


# ------------------------------------------------------------------------------------------------------------------------------
# the window objective: sum over layers of max(host, peer, cpu) at the measured per-lookup costs
# ------------------------------------------------------------------------------------------------------------------------------
def test_max_branch_refine_never_worse_keeps_totals_and_floors():
    heat = _heat20()
    L, E = heat.shape
    units = {TIER_HOST: 4885, TIER_PEER1: 6819, TIER_PEER2: 6819}
    costs = ls.BranchCosts(0.9, 5.65, 54.0, source="test")
    lookups = ls.allocate_layer_slots(heat, units, num_experts=E)
    window = ls.allocate_layer_slots(heat, units, num_experts=E, uniform_slots={TIER_HOST: 101, TIER_PEER1: 142, TIER_PEER2: 142},
                                     costs=costs)
    assert window.totals() == lookups.totals()
    curves = -np.sort(-heat, axis=1)
    g_l = E - lookups.counts[TIER_CPU]
    g_w = E - window.counts[TIER_CPU]
    t_l, _ = ls.window_times(curves, lookups.counts[TIER_HOST], g_l, costs, n_peers=2, top_k=10)
    t_w, _ = ls.window_times(curves, window.counts[TIER_HOST], g_w, costs, n_peers=2, top_k=10)
    assert t_w.sum() <= t_l.sum() + 1e-9
    m = window.metrics
    # formhp-slotcost-1026 pin pulled to the computed value: the window is now E[max(GPU, CPU race)] over touched experts (Poisson
    # CPU, two-role optimiser); the drawn prior, seed costs, 1-row window: 1562.3 -> 1419.2 us (-9.2%)
    assert m["after_max_branch_us"] < m["before_max_branch_us"] * 0.92
    assert int(window.counts[TIER_HOST].min()) >= 1 and int(window.counts[TIER_CPU].min()) >= 1
    assert any("layer-slots window" in ln for ln in ls.plan_lines(window))


def test_max_branch_refine_on_random_layers_never_worse_and_sometimes_better():
    rng = np.random.default_rng(11)
    better = 0
    for _ in range(60):
        L, E = 4, 24
        curves = -np.sort(-(rng.pareto(rng.uniform(0.5, 3.0), size=(L, E)) + 1e-3), axis=1)
        costs = ls.BranchCosts(1.0, float(rng.uniform(2, 12)), float(rng.uniform(5, 60)), source="test")
        h = np.full(L, 4)
        g = np.full(L, 14)
        h2, g2 = ls.refine_max_branch(curves, h, g, costs, n_peers=2)
        assert int(h2.sum()) == int(h.sum()) and int(g2.sum()) == int(g.sum())
        assert (h2 >= 1).all() and (g2 - h2 >= 2).all() and (g2 <= E - 1).all()
        before, _ = ls.window_times(curves, h, g, costs, n_peers=2)
        after, _ = ls.window_times(curves, h2, g2, costs, n_peers=2)
        assert after.sum() <= before.sum() + 1e-9
        better += int(after.sum() < before.sum() - 1e-9)
    assert better > 0


def test_branch_costs_measured_before_seed(tmp_path):
    assert ls.branch_costs("", env={}).source.startswith("seed")
    assert ls.branch_costs("", env={"FLLIPER_FORMHP_TIER_COST_US": "1.39,12,191"}).cpu_us == 191.0
    p = str(tmp_path / "h.json")
    with open(p + ".meta.json", "w") as handle:
        json.dump({"schema": ls.LIVE_HEAT_SCHEMA, "cost_lookup_us": {"host": 1.0, "peer": 9.0, "cpu": 100.0}}, handle)
    c = ls.branch_costs(p, env={})
    assert (c.host_us, c.peer_us, c.cpu_us) == (1.0, 9.0, 100.0) and "prior meta" in c.source


# ---------------------------------------------------------------------------------------------------------------------------------
# formhp-exl3-1121: FINDING fourth EXL3 boot (21.11.) -- "peer3: 1500 expert-layers placed, the card buys 1499"

def test_a_small_peer_is_never_lifted_above_its_capacity_by_the_one_per_layer_floor():
    """With the fixed layers packed the 5090 holds a third more experts and a V100 buys only ~31 per layer: the floor of one expert
    per peer and layer pushed it one above its capacity on the last layers and the boot refused. The split hands such an excess to a
    peer with room on the same layer; a split that was within capacity before is untouched."""
    import numpy as np

    from flliper.srt import formhp_layer_slots as ls

    rng = np.random.default_rng(7)
    L = 48
    seen_repair = 0
    for trial in range(300):
        units = [int(rng.integers(3000, 9000)), int(rng.integers(3000, 9000)), int(rng.integers(20, 2000)), int(rng.integers(1, 600))]
        total = sum(units) - int(rng.integers(0, 3))                     # the peers' block: their capacity, or a few below it
        base = total // L
        block = np.full(L, base, dtype=np.int64)
        block[: total - base * L] += 1
        rng.shuffle(block)
        out = ls.split_peer_counts(block, units)
        assert bool((sum(out) == block).all()), (trial, "a layer's block changed")
        assert all(int(o.sum()) <= u for o, u in zip(out, units)), (trial, units, [int(o.sum()) for o in out])
        assert all(int(o.min()) >= 0 for o in out)
    # the repair itself (one rule since the 422B merge: nemochonk-1220's _cap_peer_totals): within capacity nothing moves; an excess goes to the peer
    # with room, layer by layer; nobody has room = refused by name, never a silent CPU rest
    a = [np.array([3, 3, 3]), np.array([1, 1, 1])]
    same = [x.copy() for x in a]
    ls._cap_peer_totals(same, [9, 3])
    assert all(np.array_equal(x, y) for x, y in zip(a, same))
    fixed = [np.array([3, 3, 3]), np.array([1, 1, 2])]
    ls._cap_peer_totals(fixed, [10, 3])
    assert [int(x.sum()) for x in fixed] == [10, 3] and np.array_equal(fixed[0] + fixed[1], np.array([4, 4, 5]))
    with pytest.raises(ls.LayerSlotError):
        ls._cap_peer_totals([np.array([3, 3, 3]), np.array([1, 1, 2])], [9, 3])
    del seen_repair
