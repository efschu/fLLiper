# SPDX-License-Identifier: Apache-2.0
"""hostslots-flach-1106 F1 + F2 (§70 / §71) and the two switches registered in environ (item 4).

F1: the tier-cost SEED carried rows = 1 (dataclass default) -- 230dz priced every layer at ONE decode row ("cpu-light 48 of 48 layers") while its own
tier-cost fits ran at 8-24 rows, where the CPU tier is critical in every layer. The seed is now priced at the boot's decode rows (``rows_hint`` =
``inputs.instrument_rows[0]``); measured entries / explicit costs keep their rows.
F2: the window objective's refusal guard compares against the lookup GREEDY (cold-minimal for these bytes), not only the uniform counts (230dz: the plan
was +0.0079 pp colder than the greedy and "window plan REFUSED" stood 0 times in both logs).
"""

import gzip
import inspect
import json
import os

import numpy as np
import pytest

from flliper.srt import formhp_layer_slots as ls
from flliper.srt import formhp_tier_cost as tc
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

PRIOR_GZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "formhp_heat_drawn_48x512.json.gz")
UNI = {TIER_HOST: 143, TIER_PEER1: 138, TIER_PEER2: 136, TIER_CPU: 512 - 417}
UNITS = {TIER_HOST: 6881, TIER_PEER1: 6644, TIER_PEER2: 6547}


def _heat():
    with gzip.open(PRIOR_GZ, "rt") as handle:
        d = json.load(handle)
    return np.array([d[str(l)] for l in range(len(d))], np.float64)


def _plan(heat, costs, uniform=UNI, rows=(48,)):
    return ls.allocate_layer_slots(heat, UNITS, num_experts=512, top_k=10, rows=rows, costs=costs, uniform_slots=uniform)


# -- F1 ----------------------------------------------------------------------------------------------------------------------------------
def test_the_seed_is_priced_at_the_boots_decode_rows_and_nothing_else_moves(tmp_path):
    env = {"FLLIPER_FORMHP_TIER_COST_FILE": str(tmp_path / "none.json")}
    seed = tc.plan_costs("", "", (32607, 20480, 20480), env=env)
    assert seed.source.startswith("seed") and seed.rows == 1                   # no hint: as before
    hinted = tc.plan_costs("", "", (32607, 20480, 20480), env=env, rows_hint=48)
    assert hinted.rows == 48 and "priced at 48 rows" in hinted.source and hinted.source.startswith("seed")
    assert (hinted.host_us, hinted.peer_us, hinted.cpu_us) == (seed.host_us, seed.peer_us, seed.cpu_us)   # the per-expert / fixed numbers stay the seed's
    assert (hinted.host_fixed_us, hinted.peer_fixed_us, hinted.cpu_fixed_us) == (0.0, 0.0, 0.0)
    over = tc.plan_costs("", "", (32607, 20480, 20480), env=dict(env, FLLIPER_FORMHP_TIER_COST_US="1,2,3,0,10,20,16"), rows_hint=48)
    assert over.rows == 16                                                      # an explicit override keeps its rows
    one = tc.plan_costs("", "", (32607, 20480, 20480), env=env, rows_hint=1)
    assert one.rows == 1 and "priced at" not in one.source                      # a hint that is not above the seed's rows changes nothing


def test_a_measured_entry_is_priced_at_the_boots_rows_not_at_its_writers(tmp_path):
    """nemochonk-1220 (v16): before, a measured entry KEPT its rows -- the last writer's median decode rows, so the same
    measurements gave another plan after a quiet boot (4) than after a busier one (8). The boot's rows price it now; no hint: as before."""
    md = tmp_path / "Model-X"
    md.mkdir()
    for n, body in (("config.json", "{}"), ("model.safetensors.index.json", "{}")):
        (md / n).write_text(body)
    store = str(tmp_path / "tc.json")
    key = tc.plan_key(str(md), (32607, 20480, 20480))
    ent = {"rows": 8, "host": {"fixed_us": 1.0, "per_expert_us": 2.0, "status": "fit"}, "peer": {"fixed_us": 3.0, "per_expert_us": 4.0, "status": "fit"},
           "cpu": {"fixed_us": 5.0, "per_expert_us": 6.0, "status": "fit"}}
    assert key and tc.write_entry(key, ent, store)
    c = tc.plan_costs("", str(md), (32607, 20480, 20480), env={"FLLIPER_FORMHP_TIER_COST_FILE": store}, rows_hint=48)
    assert c.rows == 48 and c.source.startswith("measured") and "not at the 8 rows the source carried" in c.source
    assert tc.plan_costs("", str(md), (32607, 20480, 20480), env={"FLLIPER_FORMHP_TIER_COST_FILE": store}).rows == 8


def test_the_plan_at_the_boots_rows_does_not_claim_cpu_light_layers_it_cannot_have():
    heat = _heat()
    seed1 = ls.branch_costs("", {})
    seed48 = ls.BranchCosts(seed1.host_us, seed1.peer_us, seed1.cpu_us, source=seed1.source, rows=48)
    lp1, lp48 = _plan(heat, seed1), _plan(heat, seed48)
    # at ONE row the seed claims (almost) every layer CPU-light; at the boot's 48 rows the claim shrinks -- the plan no longer reports a state it cannot reach
    assert lp1.metrics["cpu_light_layers"] > lp48.metrics["cpu_light_layers"]
    assert lp48.metrics["cpu_light_need_sum"] > lp1.metrics["cpu_light_need_sum"]


def test_the_construct_hands_the_decode_rows_to_the_costs():
    from flliper.srt import formhp_construct as fc

    src = inspect.getsource(fc._layer_slot_plan)
    # nemochonk-1220 (v16): the hint is the launch's decode window (BootInputs.plan_rows), instrument_rows[0] only without a launch
    assert "_pr, _pr_how = _plan_rows(inputs)" in src and "rows_hint=_pr, rows_how=_pr_how" in src
    assert "rows_hint" in inspect.signature(tc.plan_costs).parameters and "rows_how" in inspect.signature(tc.plan_costs).parameters


# -- F2 ----------------------------------------------------------------------------------------------------------------------------------
COST = ls.BranchCosts(3.536, 44.84, 93.11, 3.5, 44.84, 93.11, "log", 8)


def test_a_window_plan_colder_than_the_greedy_is_refused_and_the_line_names_both(monkeypatch):
    heat = _heat()
    g_uni = np.full(48, 417, np.int64)
    h_uni = np.full(48, 143, np.int64)

    def fake(cur, h, g, costs, **kw):
        return fake.out

    monkeypatch.setattr(ls, "optimise_window", fake)
    # a plan EXACTLY at the uniform cold set: kept by the old guard (not colder than uniform), colder than the greedy (which is cold-minimal) -> refused now
    fake.out = (h_uni, g_uni)
    lp = _plan(heat, COST)
    m = lp.metrics
    assert "window_refused_share" in m and m["window_refused_share"] > m["window_refused_greedy_share"]
    assert m["window_refused_greedy_share"] <= m["window_refused_uniform_share"] + 1e-12
    line = [ln for ln in ls.plan_lines(lp) if "REFUSED" in ln]
    assert line and "reference = the lookup greedy" in line[0] and "pp against the lookup greedy" in line[0]
    # the guard's switch: off = the formhp-pffp4decode-1030 guard as it was (uniform reference: kept)
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERSLOTS_GUARD_GREEDY", "0")
    lp0 = _plan(heat, COST)
    assert "window_refused_share" not in lp0.metrics and np.array_equal(lp0.counts[TIER_HOST], h_uni)


def test_a_window_plan_that_is_as_cold_as_the_greedy_stands(monkeypatch):
    heat = _heat()
    seen = {}
    real = ls.optimise_window

    def same(cur, h, g, costs, **kw):
        seen["in"] = (h.copy(), g.copy())
        return h, g                                # the window objective moved nothing: exactly the greedy

    monkeypatch.setattr(ls, "optimise_window", same)
    lp = _plan(heat, COST)
    assert "window_refused_share" not in lp.metrics and "window_trade_share" not in lp.metrics
    assert real is not same and np.array_equal(lp.counts[TIER_HOST], seen["in"][0])


def test_a_trade_inside_the_tolerance_stands_but_is_named_never_silent(monkeypatch):
    heat = _heat()

    def one_colder(cur, h, g, costs, **kw):
        g2 = g.copy()
        g2[0] -= 1                                 # one more cold expert than the greedy, in layer 0
        return np.minimum(h, g2), g2

    monkeypatch.setattr(ls, "optimise_window", one_colder)
    lp = _plan(heat, COST)                         # default tolerance 5 % of the greedy's cold share: stands, named
    assert "window_refused_share" not in lp.metrics and lp.metrics["window_trade_share"] > lp.metrics["window_trade_greedy_share"]
    assert [ln for ln in ls.plan_lines(lp) if "TRADES cold lookups" in ln]
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERSLOTS_WINDOW_COLD_TOL", "0")        # the greedy exactly: refused
    strict = _plan(heat, COST)
    assert "window_refused_share" in strict.metrics and "window_trade_share" not in strict.metrics
    assert ls.window_cold_tol() == 0.0
    monkeypatch.delenv("FLLIPER_FORMHP_LAYERSLOTS_WINDOW_COLD_TOL")
    assert ls.window_cold_tol() == 0.05


def test_the_real_objective_on_the_heat_prior_stays_within_the_tolerance_of_the_greedy():
    heat = _heat()
    for c in (COST, ls.BranchCosts(18.66, 6.065, 58.27, 18.66, 55.2, 211.4, "log", 24)):
        lp = _plan(heat, c)
        greedy = ls.allocate_layer_slots(heat, UNITS, num_experts=512, top_k=10, rows=(48,), costs=None, uniform_slots=UNI)
        cw = ls.expected_cold(heat, 512 - lp.counts[TIER_CPU], top_k=10)["share"]
        cg = ls.expected_cold(heat, 512 - greedy.counts[TIER_CPU], top_k=10)["share"]
        assert cw <= cg * 1.05 + 1e-12, (cw, cg)
        if cw > cg + 1e-12:
            assert "window_trade_share" in lp.metrics          # never silent
