# SPDX-License-Identifier: Apache-2.0
"""formhp-tiercost-class-1107: the host_peer route is priced PER PARTNER TIER by its card class, from the planner's class fits.

230v6b (5 cards): ``FORMHP-SWAP-GAPS`` flickered between host_peer 11.5(seed) -> margin -6.4..-44.5 and measured 584 / 4585 / 38764 /
160239 (margins 3.9e4-1.6e5) while ``FORMHP-SWAP-TUNE`` read cost_marg_host_us == cost_marg_peer_us on 10 of 12 lines (1.53-1.87 us). The host
(one point per line, n=3..8) and the 3080 class (the only class ``tier_cost_marginal`` knew, for EVERY partner) cost the same per expert within
noise; the isotonic pooling made the difference exactly 0 (-> seed -> fallback 3.0) or a few 0.01 us (-> gap = swap cost / 1e-8). The V100
classes' kernel and link never entered. CPU only."""

from __future__ import annotations

import dataclasses
import logging
import math
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_tier_cost as tc  # noqa: E402
from flliper.srt.layers.moe import formhp_plan_cpp as pc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_tune as st  # noqa: E402
from flliper.srt.layers.moe.expert_heat_migration import tier_class_table  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

from test_formhp_p1_cascade_1107 import _drive, _driver, _recorder  # noqa: E402
from test_formhp_v100_bpfix_1106 import RATES, T4, T5, _rows  # noqa: E402
from test_formhp_swap_lfu_1026 import lexec, tables  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

M, X16, X4 = "marlin/bf16", "sm70_nvfp4_fp16/fp16", "sm70_nvfp4_fp16/fp16/slowlink"


def _tuner(host, ref, tiers, swap_cost_s=2.4e-3):
    """A SwapTuner whose class fits are fed by hand: host / ref = (us, se, src, df); tiers = {tier: (class, us, se, src, df)}."""
    t = st.SwapTuner(sc.CascadeSettings(), layers=4)
    t.commit_s, t.commit_pairs = swap_cost_s * 10, 10
    t.partner_fn = lambda: {"host": host, "ref": ref, "tiers": tiers}
    return t


def test_stderr_b_counts_lines_not_points_and_falls_with_more_lines():
    rng = np.random.default_rng(1)

    def fit(n):
        f = tc.Fit2()
        for _ in range(n):
            p, d = 1.0, float(rng.integers(1, 20))
            f.add(p, d, 60.0 + 6.0 * d + rng.normal(0, 8.0))
        return f

    a, b = fit(20), fit(400)
    (sa, da), (sb, db) = a.stderr_b(), b.stderr_b()
    assert sb < sa and da == 18.0 and db == 398.0
    assert abs(b.solve()[1] - 6.0) < 4 * sb + 0.3
    s48, d48 = b.stderr_b(per_line=48.0)                                  # 48 correlated points per line: the evidence is 400 / 48 lines
    assert abs(s48 / sb - math.sqrt(48.0)) < 1e-9 and abs(d48 - (400 / 48.0 - 2.0)) < 1e-9
    assert tc.Fit2().stderr_b() is None and fit(2).stderr_b() is None
    assert fit(60).stderr_b(per_line=48.0) is None                         # 1.25 lines: no standard error at all


def test_the_band_widens_with_few_lines_the_t_quantile():
    assert st.t_quantile(1) > 12 and st.t_quantile(3) > 3 and abs(st.t_quantile(500) - 1.96) < 0.03 and st.t_quantile(None) == 1.96
    assert st.t_quantile(1) > st.t_quantile(2) > st.t_quantile(10) > st.t_quantile(1000)


def test_noise_sized_difference_is_a_stable_finite_gap_not_seed_or_1e5():
    """The 230v6b picture: host 1.8 +- 0.9 us, the 3080 class 1.7 +- 0.1 -- the same within noise, whichever way the point estimates fall."""
    gaps, states = [], []
    for ref_us in (1.2, 1.7, 1.8, 1.9, 2.4):          # the raw order flips with the noise (old: dc <= 0 -> seed 11.5; dc ~ 1e-8 -> gap 1e5..1e8)
        t = _tuner((1.8, 0.9, "fit", 6.0), (ref_us, 0.1, "fit", 60.0), {1: (M, ref_us, 0.1, "fit", 60.0)})
        gaps.append(t.gap("host_peer").value)
        states.append(t.partner_gaps()[1].state)
    assert all(math.isfinite(x) and x > 0 for x in gaps) and set(states) == {"floor"}
    lim = st.t_quantile(6.0) * math.hypot(0.9, 0.1) * 1e-6                 # the weaker fit's degrees of freedom
    assert all(abs(x - 2.4e-3 / lim) < 1e-6 * x for x in gaps)       # one band edge, the same value on every refit: no flicker


def test_the_floor_gap_is_a_lower_bound_that_grows_while_the_difference_stays_unresolved():
    """Review F2: the same unresolved difference with more lines: se falls, the band edge falls, the gap RISES (it is a lower bound)."""
    g = []
    for se, df in ((0.9, 6.0), (0.45, 24.0), (0.2, 100.0)):
        t = _tuner((1.8, se, "fit", df), (1.8, se, "fit", df), {1: (M, 1.8, se, "fit", df)})
        pg = t.partner_gaps()[1]
        assert pg.state == "floor"
        g.append(pg.gap.value)
    assert g[0] < g[1] < g[2]
    assert "LOWER bound" in st.PartnerGap.__doc__ and "GROWS" in st.PartnerGap.__doc__ and "LOWER bound" in st.SwapTuner._resolved_gap.__doc__


def test_the_v100_classes_see_their_own_per_expert_cost_and_the_slower_link_leaves_first():
    tiers = {1: (M, 1.7, 0.1, "fit", 60.0), 2: (M, 1.7, 0.1, "fit", 60.0), 4: (X16, 5.0, 0.4, "fit", 60.0), 5: (X4, 16.0, 1.0, "fit", 60.0)}
    t = _tuner((1.8, 0.3, "fit", 60.0), (1.7, 0.1, "fit", 60.0), tiers)
    g = t.partner_gaps()
    assert set(g) == {1, 2, 4, 5} and g[4].state == "resolved" and g[5].state == "resolved" and g[1].state == "floor"
    assert g[5].gap.value < g[4].gap.value < g[1].gap.value            # the dearer the class per expert, the fewer lookups a pair needs
    assert abs(g[5].gap.value - 2.4e-3 / ((16.0 - 1.8) * 1e-6)) < 1e-6 * g[5].gap.value
    assert g[5].cls == X4 and "fit" in g[5].src and g[5].df == 60.0


def test_a_young_fit_no_pair_cost_or_no_standard_error_keeps_the_seed_not_a_guess():
    ok = ((1.8, 0.3, "fit", 60.0), (1.7, 0.1, "fit", 60.0), {1: (M, 1.7, 0.1, "fit", 60.0)})
    t = _tuner(*ok)
    t.commit_pairs = 0                                                    # no pair cost measured yet
    assert t.partner_gaps()[1].gap.source == "seed" and t.partner_gaps()[1].state == "seed"
    young = _tuner((1.8, None, "young", None), (1.7, 0.1, "fit", 60.0), {1: (M, 1.7, 0.1, "fit", 60.0)})   # review F3: below the entry's evidence
    assert young.partner_gaps()[1].state == "seed" and young.gap("host_peer").source in ("seed", "measured")
    young2 = _tuner((1.8, 0.3, "fit", 60.0), (9.0, None, "young", None), {1: (M, 9.0, None, "young", None)})
    assert young2.partner_gaps()[1].state == "seed"                       # even with a big raw difference
    t2 = _tuner((1.8, None, "kept", None), (1.7, None, "kept", None), {1: (M, 1.7, None, "kept", None)})
    assert t2.partner_gaps()[1].state == "seed" and t2.partner_gaps()[1].gap.source == "seed"      # a stored number: dc <= 0 -> no price
    t3 = _tuner((1.8, None, "kept", None), (6.0, None, "kept", None), {1: (M, 6.0, None, "kept", None)})
    assert t3.partner_gaps()[1].state == "resolved"                       # a stored number with a positive difference prices as before


def test_marginals_carry_se_and_df_from_lines_and_young_below_the_entrys_evidence():
    rec = _drive(_recorder(), np.random.default_rng(5), lines=12)
    m = rec.marginals()
    assert set(m) >= {"host", "peer", f"peer:{X16}", f"peer:{X4}"}
    assert all(v[2] in ("fit", "young", "kept") for v in m.values())
    se, df = m["peer"][1], m["peer"][3]
    assert m["peer"][2] == "fit" and se is not None and df == pytest_approx_lines(rec) and se < 5.0      # 12 lines x 6 layers: df = 12 - 2
    assert m[f"peer:{X4}"][0] > m[f"peer:{X16}"][0] > m["peer"][0]       # each class its own per-expert cost
    young = _drive(_recorder(), np.random.default_rng(5), lines=3).marginals()      # 3 lines < MIN_LINES (8): identified, not enough
    assert young["peer"][2] == "young" and young["peer"][1] is None and young["peer"][3] is None
    prev = {"host": {"fixed_us": 1.0, "per_expert_us": 1.5}, "peer": {"fixed_us": 1.0, "per_expert_us": 2.5},
            "cpu": {"fixed_us": 1.0, "per_expert_us": 50.0}}
    held = _recorder(prev=prev)                                             # no points yet: the stored numbers, without a standard error
    assert held.marginals()["host"] == (1.5, None, "kept", None) and held.marginals()["peer"] == (2.5, None, "kept", None)
    assert st.tier_cost_marginal() is None                                  # no recorder armed
    yrec = _drive(_recorder(prev={"cpu": {"fixed_us": 1.0, "per_expert_us": 50.0}}), np.random.default_rng(5), lines=3)
    assert yrec.marginals()["host"][2] == "young"
    tc.arm(yrec)
    try:
        assert st.tier_cost_marginal()[0][1] == "fit" and st.tier_cost_marginal()[2][1] == "kept"   # a young fit counts there as before
    finally:
        tc.disarm()


def pytest_approx_lines(rec):
    return rec.fits["peer"].n / rec.per_line["peer"] - 2.0


def test_the_rule_takes_a_tiers_own_margin_and_the_cpp_array_agrees():
    tcl = tier_class_table(4, ())
    tier_row = [TIER_HOST, TIER_HOST, 1, 4, 5, TIER_CPU]
    u = np.array([1.0, 2.0, 40.0, 40.0, 40.0, 0.0])                       # one equally hot expert on a 3080, the x16 and the x4
    s = sc.CascadeSettings()
    plans = sc.plan_lfu_layer(u, tier_row, s, tier_class=tcl, class_pairs=sc.ALL_CLASS_PAIRS, step="host",
                              margin_abs={1: 500.0, 4: 500.0, 5: 0.5})
    got = {int(p.promote) for p in plans if hasattr(p, "promote")}
    assert 4 in got                                                        # the x4 expert (id 4, margin 0.5) is promoted
    assert 3 not in got and 2 not in got                                   # the 3080 / x16 experts at margin 500 stay
    flat = {int(p.promote) for p in sc.plan_lfu_layer(u, tier_row, s, tier_class=tcl, class_pairs=sc.ALL_CLASS_PAIRS, step="host")
            if hasattr(p, "promote")}
    assert {2, 3, 4} & flat and not ({2, 3} <= got)                        # without margin_abs the scalar margin treats them alike
    mt = pc.margin_by_tier(tcl, 1.5, {5: 0.5}, {4: 7.0, 5: 0.25})
    assert mt[4] == 7.0 and mt[5] == 0.25 and mt[1] == 1.5                  # the absolute margin replaces the scaled one; the others are as before
    assert pc.margin_by_tier(tcl, 1.5, None, None) is None
    assert pc.margin_by_tier(tcl, 1.5, {5: 0.5})[5] == 0.75                  # the old form is untouched


@pytest.mark.parametrize("seed", range(6))
def test_cpp_rule_with_a_margin_abs_per_tier_is_the_python_rule_bit_for_bit(seed):
    """Review F7: plan_layers_cpp(margin_abs=) against plan_lfu_layer(margin_abs=) on the real library, with a scale and negative margins mixed in."""
    if not pc.enabled():
        pytest.skip("plan library not buildable here")
    rng = np.random.default_rng(seed)
    L, E = 8, 96
    cap = {0: 20, 1: 18, 2: 18, T4: 14, T5: 10, 3: 16}
    rows = _rows(rng, L, E, cap)
    H = np.round(rng.gamma(0.7, 5.0, size=(L, E)), 2)
    H[np.isin(rows, (T4, T5))] *= float(rng.choice([1.0, 3.0]))
    tcl = tier_class_table(4)
    pts = sc.peer_tiers_of(tcl)
    rates = {t: RATES[t] for t in pts}
    ms = {t: v / max(rates.values()) for t, v in rates.items()}
    mabs = {1: float(rng.choice([300.0, 1.0])), 2: 45.0, T4: float(rng.choice([-6.5, 3.0])), T5: float(rng.choice([0.25, 20.0]))}
    s = dataclasses.replace(sc.CascadeSettings(), peer_margin=float(rng.choice([0.5, 2.0, 7.25])))
    keep = np.ones((L, E), np.uint8)
    keep[rng.random((L, E)) < 0.05] = 0
    rup = np.zeros((L, E), np.uint8)
    rdn = (rng.random((L, E)) < 0.1).astype(np.uint8)
    for step in ("host", "peers"):
        touched = np.zeros((L, E), np.uint8)
        if step == "peers":
            touched[rng.random((L, E)) < 0.1] = 1
        g_c: dict = {}
        b = pc.plan_layers_cpp(H, rows, s, busy=np.ones(L, bool), keep=keep, touched=touched, rev_up=rup, rev_dn=rdn, tier_class=tcl,
                               class_pairs=sc.ALL_CLASS_PAIRS, gap_boost=1.5, gated=g_c, peer_bw=rates, step=step, margin_scale=ms, margin_abs=mabs)
        cpp = [(int(b.layer[i]), repr(b.item(i))) for i in range(b.n)]
        g_p: dict = {}
        py = []
        for l in range(L):
            pinned = frozenset(np.flatnonzero(keep[l] == 0).tolist())
            rv = lambda e, d, l=l: bool(rdn[l][e]) if d < 0 else bool(rup[l][e])  # noqa: E731
            for it in sc.plan_lfu_layer(H[l], rows[l], s, tier_class=tcl, class_pairs=sc.ALL_CLASS_PAIRS, pinned=pinned, reversing=rv,
                                        gap_boost=1.5, gated=g_p, peer_tiers=pts, peer_bw=rates, step=step,
                                        exclude=touched[l].astype(bool), margin_scale=ms, margin_abs=mabs):
                py.append((l, repr(it)))
        assert cpp == py, step
        if step == "host":
            assert cpp, "the scenario plans nothing - the equivalence would be empty"


def test_busy_layers_counts_a_layer_whose_only_passing_move_is_a_v100_promotion():
    """Review F1: the scalar 3080 margin (290-1100) hid a V100 -> host promotion with margin_abs ~20-110: the layer was skipped."""
    ex = lexec(tables(1))
    E_ = ex.E
    ex.cfg.tier_class = tier_class_table(4, ())
    tier_of = np.full((1, E_), TIER_HOST, np.int32)
    tier_of[0, 0], tier_of[0, 1], tier_of[0, 2] = 1, T4, T5
    ex.tables.tier_of[:] = tier_of
    ex.heat[:] = 0.0
    host_ids = np.flatnonzero(tier_of[0] == TIER_HOST)
    ex.heat[0, host_ids] = 1.0
    ex.heat[0, 0], ex.heat[0, 1], ex.heat[0, 2] = 200.0, 200.0, 200.0
    s = dataclasses.replace(sc.CascadeSettings(), peer_margin=500.0, min_gap=1.5)
    old_busy, _ = ex._busy_layers(s, s)                                    # the scalar margin 500 on every partner: 200 - 500 < 1 + 1.5
    assert not bool(old_busy[0])
    mt = pc.margin_by_tier(ex.cfg.tier_class, 500.0, None, {T5: 20.0})        # the x4's own margin
    new_busy, _ = ex._busy_layers(s, s, mt)
    assert bool(new_busy[0])
    mt2 = pc.margin_by_tier(ex.cfg.tier_class, 500.0, None, {T4: 450.0, T5: 450.0})
    assert not bool(ex._busy_layers(s, s, mt2)[0][0])                          # every partner margin above its heat: still idle
    src = open(sc.__file__).read()                                           # the plan hands the per-tier margin over (mutant: the call without it -> red)
    assert "self._busy_layers(\n            s_host, s_peers, _pcm.margin_by_tier(" in src and "_mabs))" in src


def test_the_executor_margins_are_gap_minus_host_cpu_gap_and_the_line_names_state_source_and_lines(caplog):
    tiers = {1: (M, 1.7, 0.1, "fit", 60.0), 4: (X16, 5.0, 0.4, "fit", 60.0), 5: (X4, 16.0, 1.0, "fit", 60.0)}
    tn = _tuner((1.8, 0.3, "fit", 60.0), (1.7, 0.1, "fit", 60.0), tiers)
    shell = types.SimpleNamespace()
    s_host = dataclasses.replace(sc.CascadeSettings(), min_gap=20.0)
    caplog.set_level(logging.INFO)
    out = sc.CascadeExecutor._partner_margins(shell, tn, s_host, True)
    g = tn.partner_gaps()
    assert set(out) == {1, 4, 5} and all(abs(out[t] - (g[t].gap.value - 20.0)) < 1e-9 for t in out)
    assert out[5] < out[4] < out[1]
    assert set(shell._tier_gap) == {1, 4, 5} and abs(shell._tier_gap[5] - g[5].gap.value) < 1e-9
    msg = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-GAPS-CLASS" in r.getMessage()]
    assert len(msg) == 1 and X4 in msg[0] and "resolved" in msg[0] and "floor" in msg[0] and "src=fit" in msg[0] and "margin" in msg[0]
    assert "lines 62" in msg[0] and "+-1" in msg[0] and "LOWER bound" in msg[0] and "GROWS" in msg[0]       # n and se are in the line (review F2)
    sc.CascadeExecutor._partner_margins(shell, tn, s_host, True)
    assert len([r for r in caplog.records if "FORMHP-SWAP-GAPS-CLASS" in r.getMessage()]) == 1     # an event on change, not every plan
    sh2 = types.SimpleNamespace(_gap_partner={9: {}}, _tier_gap={9: 1.0})
    assert sc.CascadeExecutor._partner_margins(sh2, tn, s_host, False) is None and sh2._gap_partner == {} and sh2._tier_gap == {}   # no cost fit: the scalar rule
    tn2 = _tuner((1.8, 0.3, "fit", 60.0), (1.7, 0.1, "fit", 60.0), {})
    assert sc.CascadeExecutor._partner_margins(types.SimpleNamespace(), tn2, s_host, True) is None   # one class: the one route as before


def test_the_tables_are_assigned_once_not_built_in_place():
    """Review F6: _p1_effect (scheduler thread) must never see a half-built table."""
    src = open(sc.__file__).read()
    body = src[src.index("    def _partner_margins("):src.index("    def plan_lfu(self, admit")]
    assert body.count("self._gap_partner, self._tier_gap =") == 3 and ".update(" not in body and "self._gap_partner[" not in body


def test_gap_route_off_keeps_the_seeds_for_the_plan_the_reversal_protection_and_gap_host_peer(monkeypatch):
    tn = _tuner((1.8, 0.3, "fit", 60.0), (1.7, 0.1, "fit", 60.0), {5: (X4, 16.0, 1.0, "fit", 60.0)})
    on = tn.gap("host_peer")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_GAP_ROUTE", "0")
    assert sc.CascadeExecutor._partner_margins(types.SimpleNamespace(), tn, sc.CascadeSettings(), True) is None
    off = tn.gap("host_peer")                                               # review F4: the old gap (pooled prices), not the resolved one
    assert off.value != on.value or off.source != on.source
    assert tn.partner_gaps()[5].state == "resolved"                           # the per-tier table itself is the cascade's to switch off (above)


def test_a_v100_promotion_is_protected_with_its_own_tiers_gap():
    """Review F4: the reversal protection of a host_peer promotion from the x4 uses the x4's gap, not the 3080 route's."""
    ex = lexec(tables(1))
    ex.cfg.tier_class = tier_class_table(4, ())
    e = 3
    ex.last_dir[0, e], ex.last_route[0, e], ex.last_from[0, e] = 1, 0, T5
    ex.since_move[0, e] = 30.0
    gaps = {"host_peer": 20.0, "host_cpu": 20.0, "peer_cpu": 20.0}       # the 3080 route: half 10 < 30 moves since -> a demotion is no ping-pong
    assert ex.reversing_fn(0, gaps)(e, -1) is False and ex.reversing_arrays(0, gaps)[1][e] == 0
    ex._tier_gap = {T5: 100.0}                                             # the x4's own gap 100: half 50 > 30 -> the promotion has not paid yet
    assert ex.reversing_fn(0, gaps)(e, -1) is True and ex.reversing_arrays(0, gaps)[1][e] == 1
    ex._tier_gap = {T5: 40.0}                                              # half 20 < 30: the x4 move has paid
    assert ex.reversing_fn(0, gaps)(e, -1) is False and ex.reversing_arrays(0, gaps)[1][e] == 0
    ex._tier_gap = {T5: 100.0}
    ex.last_from[0, e] = 1                                                 # a promotion from another tier keeps the route gap
    assert ex.reversing_fn(0, gaps)(e, -1) is False and ex.reversing_arrays(0, gaps)[1][e] == 0


def test_the_tune_line_and_the_effect_carry_the_per_class_gap(monkeypatch):
    from flliper.srt import feature_effect as fe

    tn = _tuner((1.8, 0.3, "fit", 60.0), (1.7, 0.1, "fit", 60.0), {4: (X16, 5.0, 0.4, "fit", 60.0), 5: (X4, 16.0, 1.0, "fit", 60.0)})
    line = tn.line()
    assert "gap_host_peer_by_class" in line and f"t5[{X4}]" in line and ":resolved:" in line
    seen = {}
    monkeypatch.setattr(fe, "count", lambda name, key, v: seen.__setitem__(key, v))
    d = _driver(tier_class_table(4, ()))
    d.executor._gap_partner = {4: {"gap": 50.0}, 5: {"gap": 15.0}, 1: {"gap": float("nan")}}
    d.skips = {}
    d.partner_free_homes = lambda: {}
    d.jobs_done = 0
    d._p1_effect(60.0, 0)
    assert seen["host_peer_gap_min_now"] == 15.0 and seen["host_peer_gap_max_now"] == 50.0 and seen["host_peer_gap_classes_now"] == 2.0
    assert "PER partner" in sc.p1_on_line() and "FORMHP-SWAP-GAPS-CLASS" in sc.p1_on_line()


def test_reversing_arrays_equal_reversing_fn_with_tier_gaps():
    """The C++ plan takes the arrays, the Python rule the callable: with per-tier gaps they must say the same for every expert."""
    from flliper.srt.layers.moe.formhp_swap_tune import ROUTES

    rng = np.random.default_rng(4)
    E_ = 80
    ex = types.SimpleNamespace(last_dir=[rng.integers(-1, 2, size=E_)], last_route=[rng.integers(-1, len(ROUTES), size=E_)],
                               last_from=[rng.integers(-1, 6, size=E_)], since_move=[rng.random(E_) * 60.0],
                               _tier_gap={4: float(rng.random() * 90), 5: float(rng.random() * 90)})
    gaps = {r: float(rng.random() * 40.0) for r in ROUTES}
    fn = sc.CascadeExecutor.reversing_fn(ex, 0, gaps)
    up, dn = sc.CascadeExecutor.reversing_arrays(ex, 0, gaps)
    assert dn.tolist() == [int(fn(e, -1)) for e in range(E_)] and not up.any()
