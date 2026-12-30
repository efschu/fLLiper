# SPDX-License-Identifier: Apache-2.0
"""formhp-slotcost-1026: FORMHP-TIER-COST (the per-tier window cost: fixed per request + per touched expert, measured on this
rig, kept per model / cards / CPU) and the slot planner's window objective that prices the layers with it. CPU only."""

from __future__ import annotations

import gzip
import json
import os
import shutil

import numpy as np
import pytest

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_layer_slots as ls
from flliper.srt import formhp_tier_cost as tc
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "fixtures")
PRIOR_GZ = os.path.join(FIX, "formhp_heat_drawn_48x512.json.gz")
PRIOR_META = os.path.join(FIX, "formhp_heat_drawn_48x512.json.meta.json")
CARDS = (32607, 20480, 20480)
FORMB31 = ls.BranchCosts(1.4713, 6.3928, 90.255, 0.0, 27.35, 94.554, "formb31 log fit", 8)


def _heat20():
    with gzip.open(PRIOR_GZ, "rt") as handle:
        d = json.load(handle)
    return np.array([d[str(l)] for l in range(len(d))], np.float64)


def _prior(tmp_path):
    path = str(tmp_path / "heat.json")
    with gzip.open(PRIOR_GZ, "rb") as src, open(path, "wb") as dst:
        shutil.copyfileobj(src, dst)
    shutil.copy(PRIOR_META, path + ".meta.json")
    return path


def _model_dir(tmp_path, name="Qwen3.8-Flash-Next-ABLITERATED-NVFP4-dealignai"):
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(os.path.join(FIX, "formhp_dealignai_config.json"), d / "config.json")
    return str(d)


def _entry(host=(0.0, 1.5), peer=(27.0, 6.4), cpu=(95.0, 90.0), rows=8, model=""):
    def t(ab):
        return {"fixed_us": ab[0], "per_expert_us": ab[1], "status": "fit", "n": 48}

    return {"host": t(host), "peer": t(peer), "cpu": t(cpu), "rows": rows, "boot": "unit", "model": model}


# ------------------------------------------------------------------------------------------------------------------------------
# the fit
# ------------------------------------------------------------------------------------------------------------------------------
def test_fit_separates_fixed_and_per_expert_and_refuses_a_flat_design():
    rng = np.random.default_rng(3)
    f = tc.Fit2()
    for _ in range(200):
        d = float(rng.uniform(0.5, 12.0))
        p = 1.0 - np.exp(-d)
        f.add(p, d, 95.0 * p + 90.0 * d + float(rng.normal(0, 5)))
    a, b = f.solve()
    assert abs(a - 95.0) < 6.0 and abs(b - 90.0) < 1.0
    flat = tc.Fit2()
    for _ in range(10):
        flat.add(1.0, 6.0, 640.0)  # one operating point: the split is not identified
    assert not flat.identified() and flat.solve() is None
    neg = tc.Fit2()  # a negative intercept is clamped (non-negative least squares), never handed on
    for d in (1.0, 2.0, 3.0, 4.0):
        neg.add(1.0, d, -50.0 + 100.0 * d)
    a, b = neg.solve()
    assert a == 0.0 and b > 0


# ------------------------------------------------------------------------------------------------------------------------------
# the runtime recorder
# ------------------------------------------------------------------------------------------------------------------------------
def test_recorder_fits_the_per_layer_stamps_writes_the_store_and_skips_prefill(tmp_path):
    L, E, top_k, rows = 6, 64, 4, 8
    rng = np.random.default_rng(5)
    tier = np.zeros((L, E), np.int64)
    for l in range(L):  # host 0..9, peers 10..(29+l) alternating, cpu the rest: layers differ in their cold width
        tier[l, 10:30 + 2 * l] = np.where(np.arange(10, 30 + 2 * l) % 2 == 0, TIER_PEER1, TIER_PEER2)
        tier[l, 30 + 2 * l:] = TIER_CPU
    lines = []
    store = str(tmp_path / "tc.json")
    rec = tc.TierCostRecorder("k1", layers=L, top_k=top_k, max_decode_rows=48, every=1, path=store, boot="unit",
                              emit=lines.append)
    truth = {"cpu": (90.0, 80.0), "peer": (25.0, 6.0), "host": (0.0, 1.5)}
    for line_no in range(6):
        peer_l, cpu_l, host_s = [], [], []
        for _ in range(8):
            t_peer, t_cpu, t_host = np.zeros(L), np.zeros(L), 0.0
            for l in range(L):
                ids = rng.choice(E, size=rows * top_k, p=np.linspace(2.0, 0.1, E) / np.linspace(2.0, 0.1, E).sum())
                row = np.bincount(ids, minlength=E).astype(np.float64)
                rec.on_row(l, row, tier[l])
                d = np.bincount(tier[l][row > 0], minlength=4)
                dp = max(d[1], d[2])
                t_cpu[l] = (truth["cpu"][0] if d[3] else 0.0) + truth["cpu"][1] * d[3]
                t_peer[l] = (truth["peer"][0] if dp else 0.0) + truth["peer"][1] * dp
                t_host += truth["host"][1] * d[0]
            peer_l.append((t_peer * 1e3).tolist())
            cpu_l.append((t_cpu * 1e3).tolist())
            host_s.append(t_host * 1e3)
        # a prefill window between the decode rounds is not an operating point
        for l in range(L):
            rec.on_row(l, np.full(E, 100.0), tier[l])
        rec.on_clock(peer_l, cpu_l, host_s)
    ent = tc.lookup("k1", store)
    assert ent is not None and rec.written >= 1 and lines and lines[-1].startswith(tc.MARK)
    assert ent["rows"] == rows
    for t in ("cpu", "peer"):
        assert ent[t]["status"] == "fit"
        assert abs(ent[t]["per_expert_us"] - truth[t][1]) < 0.25 * truth[t][1], (t, ent[t])
    assert abs(ent["cpu"]["fixed_us"] - truth["cpu"][0]) < 0.35 * truth["cpu"][0], ent["cpu"]


def test_recorder_keeps_the_previous_tier_it_cannot_identify(tmp_path):
    prev = _entry()
    rec = tc.TierCostRecorder("k2", layers=2, top_k=1, max_decode_rows=8, every=1, previous=prev,
                              path=str(tmp_path / "s.json"))
    for x in (1.0, 2.0, 3.0, 4.0) * 4:  # cpu and peer vary per layer, the host has one point per line only (§35: 8 lines x 2 layers)
        rec._add("cpu", 1.0, x, 90 + 80 * x, None, 0.0)   # §51b: this boot's points go through _add (the evidence bound counts them)
        rec._add("peer", 1.0, x, 25 + 6 * x, None, 0.0)
    ent = rec.entry()
    assert ent["host"]["status"] == "kept" and ent["host"]["per_expert_us"] == prev["host"]["per_expert_us"]
    assert ent["cpu"]["status"] == "fit"
    fresh = tc.TierCostRecorder("k3", layers=2, top_k=1, max_decode_rows=8, every=1, path=str(tmp_path / "s.json"))
    fresh.fits["cpu"].add(1.0, 1.0, 1.0)
    assert fresh.entry() is None  # no fit and nothing to keep: no half entry is handed to the next plan


# ------------------------------------------------------------------------------------------------------------------------------
# the store and the plan's costs
# ------------------------------------------------------------------------------------------------------------------------------
def test_plan_costs_measured_store_before_meta_and_seed_override_first(tmp_path):
    md = _model_dir(tmp_path)
    prior = _prior(tmp_path)
    store = str(tmp_path / "tc.json")
    env = {"FLLIPER_FORMHP_TIER_COST_FILE": store}
    key = tc.plan_key(md, CARDS)
    assert key.startswith(tc.model_fingerprint(md) + "/32607+20480+20480MiB/")
    c = tc.plan_costs(prior, md, CARDS, env=env)
    assert c.source.startswith("seed") and "no FORMHP-TIER-COST entry" in c.source and c.key == key
    assert tc.write_entry(key, _entry(model=md), store)
    c = tc.plan_costs(prior, md, CARDS, env=env)
    assert c.source.startswith("measured: FORMHP-TIER-COST") and c.rows == 8 and c.key == key
    assert (c.cpu_fixed_us, c.cpu_us, c.peer_fixed_us) == (95.0, 90.0, 27.0)
    other = tc.plan_costs(prior, md, (24576, 16384, 16384), env=env)  # other cards: never priced with this rig's numbers
    assert other.source.startswith("seed")
    over = tc.plan_costs(prior, md, CARDS, env=dict(env, FLLIPER_FORMHP_TIER_COST_US="1,2,3,0,10,20,16"))
    assert (over.peer_fixed_us, over.cpu_fixed_us, over.rows) == (10.0, 20.0, 16) and over.key == key


def test_plan_costs_finds_the_same_checkpoint_name_under_another_fingerprint_and_names_it(tmp_path):
    seeded_from = _model_dir(tmp_path / "metacopy")
    booted = _model_dir(tmp_path / "real")
    with open(os.path.join(booted, "config.json"), "a") as fh:
        fh.write("\n")  # other bytes -> other fingerprint
    store = str(tmp_path / "tc.json")
    tc.write_entry(tc.plan_key(seeded_from, CARDS), _entry(model=seeded_from), store)
    c = tc.plan_costs("", booted, CARDS, env={"FLLIPER_FORMHP_TIER_COST_FILE": store})
    assert c.source.startswith("measured") and "same checkpoint dir name" in c.source
    assert c.key == tc.plan_key(booted, CARDS) != tc.plan_key(seeded_from, CARDS)


def test_boot_plan_prices_the_layers_with_the_store_and_balances_the_peers_by_it(tmp_path, monkeypatch):
    md = _model_dir(tmp_path)
    store = str(tmp_path / "tc.json")
    monkeypatch.setenv("FLLIPER_FORMHP_TIER_COST_FILE", store)
    monkeypatch.delenv("FLLIPER_FORMHP_TIER_COST_US", raising=False)
    tc.write_entry(tc.plan_key(md, CARDS), _entry(model=md), store)
    # nemochonk-1220 (v16): the window's rows are the BOOT's (its launch: BootInputs.plan_rows), no longer the entry's -- this boot runs 8
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, heat_prior=_prior(tmp_path), model_dir=md, plan_rows=8))
    assert boot.layer_plan.costs.source.startswith("measured: FORMHP-TIER-COST")
    lines = fc.plan_lines(boot)
    win = [ln for ln in lines if "layer-slots window (" in ln]   # §70: a REFUSED line may precede the window line
    assert win and "8-row decode window" in win[0] and "cpu 95+90/expert" in win[0] and "CPU critical in" in win[0]
    assert any("layer-slots cpu-light" in ln for ln in lines)
    assert any("measured peer cost per touched expert" in n for n in boot.notes)
    for t in (TIER_HOST, TIER_PEER1, TIER_PEER2):
        assert int(boot.layer_plan.counts[t].min()) >= 1


# ------------------------------------------------------------------------------------------------------------------------------
# the window objective
# ------------------------------------------------------------------------------------------------------------------------------
def test_the_cpu_race_lets_a_slow_gpu_window_hide_a_rare_cold_expert():
    h, g = np.array([4]), np.array([8])
    rare = np.array([[100.0] * 8 + [0.01] * 8], np.float64)  # 64 rows: the peers always busy, a cold expert ~1 window in 150
    c = ls.BranchCosts(1.0, 1.0, 50.0, 0.0, 300.0, 20.0, "test", 64)
    t, crit = ls.window_times(rare, h, g, c, n_peers=2, top_k=1)
    assert crit[TIER_CPU] == 0 and crit[TIER_PEER1] == 1
    assert t[0] == pytest.approx(300.0 + 2.0, rel=0.02)  # the peers' fixed 300 us + two touched experts each
    wide = np.array([[100.0] * 8 + [40.0] * 8], np.float64)  # a wide cold tail: several cold experts in every window
    t2, crit2 = ls.window_times(wide, h, g, c, n_peers=2, top_k=1)
    assert crit2[TIER_CPU] == 1 and t2[0] > 300.0


def test_optimiser_never_worse_than_its_start_and_keeps_totals_floors():
    rng = np.random.default_rng(7)
    for _ in range(25):
        L, E = 6, 40
        curves = -np.sort(-(rng.pareto(rng.uniform(0.5, 3.0), size=(L, E)) + 1e-3), axis=1)
        c = ls.BranchCosts(float(rng.uniform(0.5, 3)), float(rng.uniform(2, 12)), float(rng.uniform(20, 120)),
                           0.0, float(rng.uniform(0, 80)), float(rng.uniform(0, 150)), "test", int(rng.integers(1, 16)))
        h = np.full(L, 6)
        g = np.full(L, 26)
        h2, g2 = ls.optimise_window(curves, h, g, c, n_peers=2, top_k=4)
        assert int(h2.sum()) == int(h.sum()) and int(g2.sum()) == int(g.sum())
        assert (h2 >= 1).all() and (g2 - h2 >= 2).all() and (g2 <= E - 1).all()
        before, _ = ls.window_times(curves, h, g, c, n_peers=2, top_k=4)
        after, _ = ls.window_times(curves, h2, g2, c, n_peers=2, top_k=4)
        assert after.sum() <= before.sum() * (1 + 1e-6)


def test_lagrange_hits_the_budget_and_cleans_a_layer_the_local_search_cannot_reach():
    # two layers: layer 0 has a long thin cold tail (cleaning it removes the CPU's fixed part only after many experts),
    # layer 1 is concentrated. A one-unit search from an even split never pays the first steps.
    E = 30
    c0 = np.r_[np.full(6, 50.0), np.full(24, 0.4)]
    c1 = np.r_[np.full(6, 50.0), np.geomspace(5.0, 0.001, 24)]
    curves = np.vstack([c0, c1])
    c = ls.BranchCosts(0.1, 0.1, 10.0, 0.0, 5.0, 400.0, "test", 2)
    h = np.array([3, 3])
    g = np.array([18, 18])
    wc = ls.WindowCurves(curves, top_k=1, rows=c.rows)
    gl = ls.lagrange_gpu_counts(wc, h, g, c, n_peers=2)
    assert int(gl.sum()) == 36 and (gl >= h + 2).all() and (gl <= E - 1).all()
    t_even, _ = ls.window_times(curves, h, g, c, n_peers=2, top_k=1, wc=wc)
    t_lag, _ = ls.window_times(curves, h, gl, c, n_peers=2, top_k=1, wc=wc)
    assert t_lag.sum() <= t_even.sum()


def test_formb31_costs_say_the_cpu_binds_by_capacity_not_placement():
    """formb31 (26.10.) log fit on the drawn prior (test_formhp_layerslots_1026) with formb31's card capacities: no layout makes a layer
    CPU-light at 8 rows -- one needs >= 391 GPU experts (the cards' 18859 expert-layers spread over 48 layers give ~393
    on average, 22069 for all), so the planner says so instead of promising a placement gain."""
    heat = _heat20()
    units = {TIER_HOST: 5349, TIER_PEER1: 6755, TIER_PEER2: 6755}
    plan = ls.allocate_layer_slots(heat, units, num_experts=512, uniform_slots={TIER_HOST: 111, TIER_PEER1: 140,
                                   TIER_PEER2: 140}, top_k=10, costs=FORMB31)
    m = plan.metrics
    assert m["after_max_branch_us"] <= m["before_max_branch_us"]
    assert int(m["cpu_light_need_min"]) == 391 and int(m["cpu_light_need_sum"]) == 22069 and int(m["gpu_placed"]) == 18859
    assert int(m["cpu_light_layers"]) == 0 and int(m["after_cpu_critical_layers"]) == 48
    text = "\n".join(ls.plan_lines(plan))
    assert "CPU critical in 47 -> 48 of 48 layers" in text and "capacity at these costs, not placement" in text


# ------------------------------------------------------------------------------------------------------------------------------
# the start value from a boot log
# ------------------------------------------------------------------------------------------------------------------------------
def test_fit_from_log_decomposes_by_the_instruments(tmp_path):
    L, E = 4, 32
    heat = np.tile(np.linspace(10.0, 0.1, E), (L, 1))
    counts = {"host": [8] * L, "peer1": [6] * L, "peer2": [6] * L, "cpu": [12] * L}
    log = tmp_path / "boot.D.log"
    lines = [f"[t TP0] FORMHP-PLAN layer-slots {t}: {','.join(map(str, v))}" for t, v in counts.items()]
    lines.append("[t TP1] FORMHP-PEERGRAPH ON rank 1 seat 0 tier peer1: rows=1,2,3 graphs=3")
    for i in range(3):
        lines += [f"[t TP0] FORMHP-ROUND round={10 * i + j} layers={L} cold_total=8 cold_max=2 cold_mean=2.0 "
                  f"cold_counts=2,2,2,2 verdict=OK" for j in range(4)]
        lines.append("[t TP0] FORMHP-ROUND round=99 layers=4 cold_total=400 cold_max=100 cold_mean=100 "
                     "cold_counts=100,100,100,100 verdict=COLD_KILL")  # a prefill round: excluded
        lines.append("[t TP1] FORMHP-PEERGRAPH rank=1 seat=0 rounds=128 rows=2 turn_layer_us=60.0/90 compute_layer_us=40.0/70")
        lines.append(f"[t TP0] FORMHP-GRAPHCLOCK rank=0 samples=8 host_tier_ms={0.4 + 0.0 * i}/1 peer_rtt_layer_us=70.0/99 "
                     f"cpu_rtt_ms={L * 0.33}/1 door_tier_us=200.0/900")
    log.write_text("\n".join(lines) + "\n")
    ent = tc.fit_from_log(str(log), heat, top_k=2)
    assert ent["rows"] == 2
    assert ent["cpu"]["per_expert_us"] == pytest.approx(100.0)  # door_tier 200 / 2 cold experts
    assert ent["cpu"]["fixed_us"] == pytest.approx(130.0)  # cpu_rtt 330 per layer - door_tier 200
    assert ent["peer"]["fixed_us"] == pytest.approx(30.0)  # peer_rtt 70 - compute 40
    wc = ls.WindowCurves(-np.sort(-heat, axis=1), top_k=2, rows=2)
    d_host = float(wc.touch[np.arange(L), np.full(L, 8)].mean())
    assert ent["host"]["fixed_us"] == 0.0 and ent["host"]["per_expert_us"] == pytest.approx(100.0 / d_host, rel=1e-3)
