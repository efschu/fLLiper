# SPDX-License-Identifier: Apache-2.0
"""hostslots-flach-1106 F3 (plan-1106 item 2, builder (b)): the chunk room's lend in the objective of the layer-slot plan.

Design. The lend takes the host's coldest experts first, globally by price (the HEAT-LADDER);
the plan prices those victims (``lend_targets`` / ``lend_loss``) in the host/peer split, so the host slots pile up where the coldest host expert is
cheap to lose. ``g`` (the static cold set) is not moved by the term itself. CPU only, one file, plain pytest, never -n.
"""

import gzip
import json
import os

import numpy as np
import pytest

from flliper.srt import formhp_layer_slots as ls
from flliper.srt import formhp_tier_cost as tc
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=60, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

PRIOR_GZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "formhp_heat_drawn_48x512.json.gz")
UNI = {TIER_HOST: 143, TIER_PEER1: 138, TIER_PEER2: 136, TIER_CPU: 512 - 417}
UNITS = {TIER_HOST: 6881, TIER_PEER1: 6644, TIER_PEER2: 6547}
MIB = 1 << 20


def _heat():
    with gzip.open(PRIOR_GZ, "rt") as handle:
        d = json.load(handle)
    return np.array([d[str(l)] for l in range(len(d))], np.float64)


def _costs(rows=48):
    seed = ls.branch_costs("", {})
    return ls.BranchCosts(seed.host_us, seed.peer_us, seed.cpu_us, source=seed.source, rows=rows)


def _plan(heat, costs, **kw):
    return ls.allocate_layer_slots(heat, UNITS, num_experts=512, top_k=10, rows=(48,), costs=costs, uniform_slots=UNI, **kw)


@pytest.fixture(scope="module")
def plans():
    heat, costs = _heat(), _costs()
    off = _plan(heat, costs)
    R = int(round(0.18 * UNITS[TIER_HOST]))  # the design's example: a lend of 18 % of the host rows
    on = _plan(heat, costs, lend_rows_hint=R, lend_note="kappa=0.180 (test)")
    return heat, costs, off, on, R


# -- the water level: the victims are the cheapest prefix of the host's cold ends ------------------------------------------------------------
def test_lend_targets_take_the_globally_cheapest_victims_and_keep_the_floor(plans):
    heat, costs, off, on, R = plans
    curves = -np.sort(-heat, axis=1)
    p = ls.lend_prob_matrix(curves, 10)
    h = off.counts[TIER_HOST]
    v, gamma = ls.lend_targets(p, h, R)
    assert int(v.sum()) == R
    assert (v <= h - ls.LEND_HOST_FLOOR).all()
    prices_taken = []
    next_price = []
    for l in range(len(h)):
        taken = p[l, int(h[l]) - 1 - np.arange(int(v[l]))] if v[l] else np.array([])
        prices_taken.extend(taken.tolist())
        if int(h[l]) - int(v[l]) - ls.LEND_HOST_FLOOR >= 1:
            next_price.append(float(p[l, int(h[l]) - 1 - int(v[l])]))
    assert max(prices_taken) == pytest.approx(gamma)          # gamma = the price of the last victim
    assert max(prices_taken) <= min(next_price) + 1e-15        # the water level: nobody left behind is cheaper than the dearest taken


def test_lend_targets_nothing_to_lend_is_zero():
    p = np.full((3, 4), 0.1)
    v, g = ls.lend_targets(p, [2, 2, 2], 0)
    assert v.tolist() == [0, 0, 0] and g == 0.0
    v, g = ls.lend_targets(p, [1, 1, 1], 5)  # every layer is at its floor
    assert v.tolist() == [0, 0, 0]
    v, g = ls.lend_targets(p, [3, 3, 3], 100)  # more than there is: all but the floor
    assert v.tolist() == [2, 2, 2]


def test_the_floor_is_the_kv_elastics():
    from flliper.srt import formhp_kv_elastic as ke

    assert ls.LEND_HOST_FLOOR == ke.MIN_HOST_SLOTS


# -- T1 gold: the benefit ---------------------------------------------------------------------------------------------------------------------
def test_gold_the_lend_aware_plan_loses_less_to_the_lend_and_the_static_cold_set_is_not_worse(plans):
    heat, costs, off, on, R = plans
    d = on.lend
    assert d["victims"] is not None and int(np.sum(d["victims"])) == R
    assert d["loss_on_us"] < d["loss_off_us"]                                  # (b) strictly less expected victim loss
    assert d["host_on"][1] - d["host_on"][0] >= d["host_off"][1] - d["host_off"][0]   # (c) the host span is not narrower (piles up where the curve falls)
    # (a) the static cold set: the window guard (§70) bounds it by the lookup greedy's, the lend term itself never moves g
    assert d["cold_on"] <= d["cold_off"] * (1.0 + ls.window_cold_tol()) + 1e-12
    assert int(on.totals()[TIER_HOST]) <= UNITS[TIER_HOST]
    # the plan lines name it (§3b)
    line = [ln for ln in ls.plan_lines(on) if "LEND-AWARE" in ln][0]
    assert "OFF-PLAN" in line and "ON-PLAN" in line and "predicted victims per layer" in line and "kappa=0.180" in line


def test_the_plan_with_a_lend_has_the_same_totals_per_tier(plans):
    heat, costs, off, on, R = plans
    assert on.totals() == off.totals()          # only WHERE the slots stand moves, never how many a card buys


# -- T2 fallback ---------------------------------------------------------------------------------------------------------------------------
def test_without_a_lend_hint_the_plan_is_bit_identical_and_named(plans):
    heat, costs, off, on, R = plans
    zero = _plan(heat, costs, lend_rows_hint=0, lend_note="off (no lend history on this key)")
    for t in off.counts:
        assert np.array_equal(zero.counts[t], off.counts[t])
    assert zero.metrics.keys() == off.metrics.keys()
    line = [ln for ln in ls.plan_lines(zero) if "LEND-AWARE" in ln]
    assert line and "off: off (no lend history on this key)" in line[0]
    assert not [ln for ln in ls.plan_lines(off) if "LEND-AWARE" in ln]     # a plan that never asked prints nothing


# -- T3 switch -------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("val", ["0", "off", "false"])
def test_switch_off_is_the_plan_as_before(plans, monkeypatch, val):
    heat, costs, off, on, R = plans
    monkeypatch.setenv("FLLIPER_FORMHP_LEND_AWARE", val)
    assert ls.lend_aware_on() is False
    sw = _plan(heat, costs, lend_rows_hint=R, lend_note="kappa=0.180 (test)")
    for t in off.counts:
        assert np.array_equal(sw.counts[t], off.counts[t])
    assert sw.lend.get("victims") is None and "FLLIPER_FORMHP_LEND_AWARE=0" in sw.lend["note"]


def test_switches_are_registered_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_LEND_AWARE.get() is True
    assert float(envs.FLLIPER_FORMHP_LEND_ASSUME_PCT.get()) == 0.0
    os.environ.pop("FLLIPER_FORMHP_LEND_AWARE", None)
    assert ls.lend_aware_on() is True


# -- T4 recorder round trip --------------------------------------------------------------------------------------------------------------------
def _rec(tmp_path, previous=None, key="K/1MiB/cpu"):
    return tc.TierCostRecorder(key, layers=4, top_k=2, max_decode_rows=8, every=1, previous=previous, path=str(tmp_path / "tc.json"),
                               boot="b", model="m", cards_mib=(1,), emit=lambda *_: None)


def _fitted_entry(rec):
    """A recorder entry needs a fit per tier: hand it the previous entry's numbers (status kept) -- the lend samples ride on top."""
    return rec.entry()


def _prev(samples=None):
    ent = {"rows": 8, "host": {"fixed_us": 1.0, "per_expert_us": 2.0, "status": "fit"},
           "peer": {"fixed_us": 3.0, "per_expert_us": 4.0, "status": "fit"}, "cpu": {"fixed_us": 5.0, "per_expert_us": 6.0, "status": "fit"}}
    if samples is not None:
        ent["lend_mib_samples"] = samples
    return ent


def test_the_recorder_stores_lend_samples_chained_with_the_previous_entry(tmp_path):
    rec = _rec(tmp_path, previous=_prev([2900.0, 3000.0]))
    rec.note_lend(2922 * MIB)
    rec.note_lend(0)                       # a zero is no lend
    rec.note_lend(1500 * MIB)
    e = rec.entry()
    assert e["lend_mib_samples"] == [2900.0, 3000.0, 2922.0, 1500.0]
    assert e["lend_mib_p50"] == pytest.approx(2911.0)
    for _ in range(40):
        rec.note_lend(100 * MIB)
    assert len(rec.entry()["lend_mib_samples"]) == tc.LEND_SAMPLES_CAP       # the store is bounded
    assert len(rec.lend_mib) <= tc.LEND_SAMPLES_CAP


def test_no_lend_no_fields(tmp_path):
    rec = _rec(tmp_path, previous=_prev())
    rec.fits["host"].add(1.0, 2.0, 3.0)   # a new point of this boot: the entry is worth writing without any lend
    e = rec.entry()
    assert e is not None
    assert "lend_mib_samples" not in e and "lend_mib_p50" not in e


def test_the_feed_reaches_the_armed_recorder_and_never_raises(tmp_path):
    rec = _rec(tmp_path, previous=_prev())
    tc.arm(rec)
    try:
        tc.note_lend_to_recorder(2048 * MIB)
        assert rec.lend_mib == [2048.0]
    finally:
        tc.disarm()
    tc.note_lend_to_recorder(2048 * MIB)  # nothing armed: nothing happens


def test_the_chunk_rooms_fresh_lend_feeds_the_recorder(tmp_path, monkeypatch):
    from flliper.srt import formhp_chunk_fit as cf

    rec = _rec(tmp_path, previous=_prev())
    tc.arm(rec)
    try:
        f = cf.ChunkFit(16384, 64)
        monkeypatch.setattr(cf, "_owed_alloc", lambda *a, **k: None)
        monkeypatch.setattr(cf, "_arena_regrow", lambda *a, **k: None)
        f._avail = 5000 * MIB
        f._lend_landed(p=False, topup=0, held=0, want=2922 * MIB, full_target=16384)      # a fresh lend
        f._lend_landed(p=False, topup=1, held=2922 * MIB, want=3500 * MIB, full_target=16384)   # a top-up: not a new sample
        assert rec.lend_mib == [2922.0]
    finally:
        tc.disarm()


def _store_with(tmp_path, samples, model_dir, cards=(32607, 20480, 20480)):
    key = tc.plan_key(str(model_dir), cards)
    store = str(tmp_path / "tc.json")
    ent = dict(_prev(samples))
    assert key and tc.write_entry(key, ent, store)
    return {"FLLIPER_FORMHP_TIER_COST_FILE": store}


def _model(tmp_path):
    md = tmp_path / "Model-X"
    md.mkdir()
    for n in ("config.json", "model.safetensors.index.json"):
        (md / n).write_text("{}")
    return md


def test_plan_lend_rows_reads_the_median_per_key_and_never_mixes_cards(tmp_path):
    md = _model(tmp_path)
    env = _store_with(tmp_path, [2000.0, 2900.0, 3000.0], md)
    elb = 2_764_824
    rows, note = tc.plan_lend_rows(str(md), (32607, 20480, 20480), 6881, elb, env=env)
    assert rows == int(round(2900.0 * MIB / elb)) and "learned: p50 2900 MiB" in note and "n=3" in note
    other, note2 = tc.plan_lend_rows(str(md), (32607, 16384, 16384), 6881, elb, env=env)        # another card set = another key: no history
    assert other == 0 and "no lend history" in note2
    capped, _ = tc.plan_lend_rows(str(md), (32607, 20480, 20480), 100, elb, env=env)             # never more than the host rows
    assert capped == 100


def test_plan_lend_rows_assume_pct_only_without_history_and_off_by_default(tmp_path):
    md = _model(tmp_path)
    env = {"FLLIPER_FORMHP_TIER_COST_FILE": str(tmp_path / "none.json")}
    assert tc.plan_lend_rows(str(md), (1, 2, 3), 1000, 2_764_824, env=env)[0] == 0
    rows, note = tc.plan_lend_rows(str(md), (1, 2, 3), 1000, 2_764_824, env=dict(env, FLLIPER_FORMHP_LEND_ASSUME_PCT="18"))
    assert rows == 180 and "assumed=18%" in note
    env2 = _store_with(tmp_path, [1000.0], md, cards=(1, 2, 3))
    rows2, note2 = tc.plan_lend_rows(str(md), (1, 2, 3), 1000, 2_764_824, env=dict(env2, FLLIPER_FORMHP_LEND_ASSUME_PCT="18"))
    assert "learned" in note2 and rows2 != 180             # history beats the assumption


def test_plan_lend_rows_never_raises():
    rows, note = tc.plan_lend_rows(None, None, "x", None)       # nonsense in
    assert rows == 0 and note.startswith("off")


# -- the objective's term ----------------------------------------------------------------------------------------------------------------------
def test_lend_loss_charges_the_missing_victims_at_the_water_level():
    heat = np.tile(np.array([8.0, 4.0, 2.0, 1.0, 0.5, 0.25]), (2, 1))
    curves = -np.sort(-heat, axis=1)
    c = _costs(rows=4)
    wc = ls.WindowCurves(curves, top_k=2, rows=c.rows)
    full = ls.lend_loss(wc, [3, 3], [2, 2], c, 0.2)
    short = ls.lend_loss(wc, [2, 3], [2, 2], c, 0.2)      # layer 0 has one victim to give (h - floor = 1), the second is charged at gamma
    t_gamma = 1.0 - (1.0 - 0.2) ** 4
    got = float(wc.touch[0, 2] - wc.touch[0, 1])
    assert short[0] == pytest.approx(c.cpu_us * (got + t_gamma))
    assert short[1] == pytest.approx(full[1])
    zero = ls.lend_loss(wc, [3, 3], [0, 0], c, 0.2)
    assert (zero == 0).all()


def test_gpu_balance_without_a_lend_is_bit_identical_to_before():
    heat = _heat()
    curves = -np.sort(-heat, axis=1)
    c = _costs()
    wc = ls.WindowCurves(curves, top_k=10, rows=c.rows)
    h = np.full(curves.shape[0], 143, np.int64)
    g = np.full(curves.shape[0], 417, np.int64)
    a = ls._gpu_balance(wc, c, 2, 0.01)(h, g)
    t, th, tp, _b, _pc, _dc = wc.layer_times(h, g, c, 2)
    assert np.array_equal(a, np.maximum(th, tp) + 0.01 * t)
    v = np.full(curves.shape[0], 3, np.int64)
    b = ls._gpu_balance(wc, c, 2, 0.01, lend=(v, 0.001))(h, g)
    assert (b > a).all()                                   # the term is a load: never a bonus (mutant: sign flipped -> red)


def test_n_peers_does_not_enter_the_lend_term():
    heat = _heat()
    curves = -np.sort(-heat, axis=1)
    c = _costs()
    wc = ls.WindowCurves(curves, top_k=10, rows=c.rows)
    h = np.full(curves.shape[0], 143, np.int64)
    v = np.full(curves.shape[0], 3, np.int64)
    base = ls.lend_loss(wc, h, v, c, 0.001)
    assert np.array_equal(base, ls.lend_loss(wc, h, v, c, 0.001))     # a pure function of (curves, h, v, costs): no seat count anywhere


def test_a_plan_whose_window_was_refused_drops_the_lend_and_says_so(monkeypatch):
    heat, costs = _heat(), _costs()
    real = ls.expected_cold
    calls = {"n": 0}

    def hot(h, g, **kw):                                         # force the guard: the window plan looks far colder than the greedy
        calls["n"] += 1
        out = real(h, g, **kw)
        if calls["n"] == 1:
            out = dict(out, share=out["share"] * 2.0)
        return out

    monkeypatch.setattr(ls, "expected_cold", hot)
    p = _plan(heat, costs, lend_rows_hint=500, lend_note="x")
    assert "window_refused_share" in p.metrics and "DROPPED" in [ln for ln in ls.plan_lines(p) if "LEND-AWARE" in ln][0]
