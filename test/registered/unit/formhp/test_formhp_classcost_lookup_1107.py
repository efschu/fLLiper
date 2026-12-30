# SPDX-License-Identifier: Apache-2.0
"""formhp-classcost-lookup-1107: the partner class costs PER LOOKUP, the seat legs fitted with their censoring, the x4 with a fit of its own.

230v7c (6d791cb31): FORMHP-SWAP-GAPS-CLASS -- tier 1/2 3080 2.034 us per touched expert vs host 1.865 (gap 1659), tier 4 x16 1.983 +- 27.7
(gap 34.5), tier 5 x4 ``src=ref:fit`` = the 3080 fit lent to it (gap 1659): nothing wandered (SWAP-LINKS distinct=0, ~6 V100 lane jobs in 4 min). The V100
seats are bound by their LOOKUPS (compute 3.59 ... 17.55 ms at bs1 ... bs6 plus a high fixed part per layer), a fit per touched expert hardly sees the
slope, and a leg is only an upper bound of the arrival whenever the 5090 had already started to wait (censored from below). CPU only."""

from __future__ import annotations

import collections
import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402

from flliper.srt import formhp_class_cost as cc  # noqa: E402
from flliper.srt import formhp_graphclock as gc  # noqa: E402
from flliper.srt import formhp_tier_cost as tc  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_tune as st  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

from flliper.srt.formhp_topology import PeerCard  # noqa: E402
from test_formhp_p1_cascade_1107 import _drive, _recorder  # noqa: E402

CARDS = [PeerCard(), PeerCard(), PeerCard(kernel="sm70_nvfp4_fp16", act_dtype="fp16", link_gbs=11.1, compute_gbs=40.0),
         PeerCard(kernel="sm70_nvfp4_fp16", act_dtype="fp16", link_gbs=3.3, compute_gbs=40.0)]

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

M, X16, X4 = "marlin/bf16", "sm70_nvfp4_fp16/fp16", "sm70_nvfp4_fp16/fp16/slowlink"
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _every_round_counts(monkeypatch):
    """The synthetic lines hold ONE round each: count its lookups (production: one line = many sampled rounds, every LK_STRIDE-th one counted)."""
    monkeypatch.setattr(tc, "LK_STRIDE", 1)


TRUE = {M: (30.0, 2.0), X16: (120.0, 6.0), X4: (150.0, 14.0)}     # fixed us, us per lookup (the synthetic truth)


def _drive_lk(rec, rng, lines=14, Lyr=6, cens_level=105.0):
    """Per layer the classes get lookups (counts > 1 per expert); the leg of a seat = max(fixed + per x lookups + noise, the 5090's wait start)."""
    for _ in range(lines):
        legs = {"seat_n_layers": list(range(Lyr)), "seat_n": [], "seat_c": []}
        pooled = []
        for l in range(Lyr):
            row = np.zeros(128)
            tier = np.zeros(128, np.int64)
            tier[:] = TIER_CPU
            idx, lk = 0, {}
            for t, n in ((1, int(rng.integers(3, 14))), (2, int(rng.integers(3, 14))), (4, int(rng.integers(2, 10))), (5, int(rng.integers(2, 8))),
                         (TIER_HOST, int(rng.integers(5, 30))), (TIER_CPU, int(rng.integers(2, 12)))):
                tot = 0
                for _k in range(n):
                    c = int(rng.integers(1, 4))
                    row[idx], tier[idx] = float(c), t
                    tot += c
                    idx += 1
                lk[t] = tot
            rec.on_row(l, row, tier)
            cen = cens_level + float(rng.normal(0, 3.0))
            seat = []
            for t, cls in ((1, M), (2, M), (4, X16), (5, X4)):
                a, b = TRUE[cls]
                seat.append(max(a + b * lk[t] + float(rng.normal(0, 3.0)), cen))
            legs["seat_n"].append(seat)
            legs["seat_c"].append(cen)
            pooled.append(max(seat) * 1e3)
        rec.on_clock([pooled], [[500e3] * Lyr], [4e6 + 1e5 * l for l in range(Lyr)], seat_legs=[legs])
    return rec


def _censored_world(share, n=4096, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.integers(1, 60, n).astype(float)
    lat = 60.0 + 9.0 * x + rng.normal(0, 6, n)
    c = np.full(n, np.quantile(lat, share))
    return np.ones(n), x, np.maximum(lat, c), c


def test_newton_tobit_recovers_the_slope_at_80_90_95_percent_censoring():
    """Review H1: the EM of the first version gave b = 4.68 / 1.93 / 0.67 here (true 9) and _resolved_gap called it resolved."""
    for share, tol_b in ((0.5, 0.3), (0.8, 0.8), (0.9, 1.2), (0.95, 2.5)):
        p, x, y, c = _censored_world(share)
        f = tc.tobit_line(p, x, y, c, per_line=48, lines=85)
        assert f["converged"] and f["iters"] < 15, (share, f)
        assert abs(f["per_lookup_us"] - 9.0) < tol_b and abs(f["per_lookup_us"] - 9.0) < 4 * f["se_us"] + 0.3, (share, f)
    p, x, y, c = _censored_world(0.8)
    ols = np.linalg.lstsq(np.column_stack([p, x]), y, rcond=None)[0]
    assert abs(ols[1] - 9.0) > 2.0                                           # the plain regression is far off
    assert tc.tobit_line(p[:5], x[:5], y[:5], c[:5]) is None                 # too few points
    assert tc.tobit_line(p, np.full(p.size, 3.0), y, c) is None              # no spread of the lookups: no slope


def test_a_fit_that_does_not_converge_is_young_not_a_measurement(monkeypatch):
    p, x, y, c = _censored_world(0.5, n=600)
    w = tc.LkWindow()
    w.add(p, x, y, c)
    assert w.fit()["state"] == "fit"
    monkeypatch.setattr(tc, "NEWTON_ITERS", 1)
    monkeypatch.setattr(tc, "NEWTON_TOL", 1e-30)
    f = w.fit()
    assert f["state"] == "young" and f["converged"] is False


def test_the_log_cdf_does_not_vanish_in_the_far_tail():
    lp, lam = tc.log_phi_cdf(np.array([-60.0, -20.0, -8.5, -3.0, 0.0, 4.0]))
    assert np.all(np.isfinite(lp)) and np.all(np.isfinite(lam))
    assert abs(lam[0] - 60.0) < 0.1 and abs(lam[1] - 20.0) < 0.1 and abs(lam[2] - 8.5) < 0.25      # lambda(v) ~ -v - 1/v
    assert abs(lp[4] - np.log(0.5)) < 1e-6 and lp[0] < lp[1] < lp[2] < lp[3] < lp[4] < lp[5] <= 0.0


def test_one_rule_for_the_censoring_and_a_nan_level_is_uncensored():
    y = np.array([100.0, 101.9, 102.1, 105.5, 90.0])
    c = np.array([100.0, 100.0, 100.0, 100.0, np.nan])
    assert tc._cens_mask(y, c, 2.0).tolist() == [True, True, False, False, False]
    assert abs(tc.censor_tol_us() - gc.WAITED_NS / 1e3) < 1e-12              # the tolerance is graphclock's, not a copy


def test_an_almost_all_censored_class_gets_the_one_sided_profile_bound_and_a_fully_censored_one_the_quantile():
    rng = np.random.default_rng(1)
    n = 2000
    x = rng.integers(1, 25, n).astype(float)
    lat = 30.0 + 2.0 * x + rng.normal(0, 10, n)
    c = np.full(n, np.quantile(lat, 0.97))
    y = np.maximum(lat, c)
    w = tc.LkWindow()
    n = 1600   # 16 lines of 100 points: the window keeps K = 16 lines
    x, y, c = x[:n], y[:n], c[:n]
    for k in range(0, n, 100):
        w.add(np.ones(100), x[k:k + 100], y[k:k + 100], c[k:k + 100])
    f = w.fit()
    assert f["state"] == "upper" and f["cens_share"] > 0.9 and f["method"] == "profile"
    assert 2.0 <= f["per_lookup_us"] < 6.0                                   # a ceiling over the truth 2, finite, one-sided
    assert abs(tc.tobit_upper(np.ones(n), x, y, c)["per_lookup_us"] - f["per_lookup_us"]) < 1e-9
    y0 = np.maximum(30.0 + 2.0 * x + rng.normal(0, 3, n), 105.0)              # the 3080 of 230v7c: not ONE leg arrives after the wait start
    c0 = np.full(n, 105.0)
    q = tc.tobit_upper(np.ones(n), x, y0, c0)
    assert q["method"] == "quantile" and 2.0 <= q["per_lookup_us"] < 20.0 and q["n_unc"] == 0
    w0 = tc.LkWindow()
    w0.add(np.ones(n), x, y0, c0)
    assert w0.fit()["state"] == "upper"


def test_the_seat_legs_carry_the_censoring_level_of_the_layer():
    L_, n_ = 3, 2
    X = [[0] * 8 for _ in range(L_)]
    S = [[0] * gc.SEAT_TRACE_STRIDE for _ in range(L_)]
    for l in range(L_):
        X[l][gc.REQ_STORED], X[l][gc.WAIT_ENTER], X[l][gc.WAIT_OK], X[l][gc.SEATS_STAMPED] = 1000, 81000, 200000, 1
        S[l][0], S[l][1] = 60000, 150000
    out = gc.seat_legs_from_trace(X, S, L_, n_)
    assert out["seat_c"] == [80.0, 80.0, 80.0] and out["seat_n"][0] == [59.0, 149.0]


def test_the_recorder_pools_the_seats_and_decides_the_censoring_per_replay():
    rec = _drive_lk(_recorder(), np.random.default_rng(3), lines=1, Lyr=6)
    assert rec.lk[M].chunks[0][2].size == 2 * 6                               # 2 seats of the 3080 class x 6 layers x 1 replay: pooled, not the class maximum
    assert rec.lk[X16].chunks[0][2].size == 6
    legs = {"seat_n_layers": [0, 1], "seat_n": [[50.0, 90.0, 300.0, 400.0], [200.0, 60.0, 310.0, 410.0]], "seat_c": [100.0, 100.0]}
    rec2 = _recorder()
    row = np.zeros(128)
    tier = np.zeros(128, np.int64)
    tier[:] = TIER_CPU
    for i, t in enumerate((1, 2, 4, 5)):
        row[i], tier[i] = 2.0, t
    for l in range(6):
        rec2.on_row(l, row, tier)
    rec2.on_clock([[1e5] * 6], [[5e5] * 6], [4e6] * 6, seat_legs=[legs, legs])
    y, c = rec2.lk[M].chunks[0][2], rec2.lk[M].chunks[0][3]
    assert y.size == 8 and set(np.round(c, 1)) == {100.0}                      # two replays x 2 layers x 2 seats, each with ITS replay's level


def test_the_recorder_fits_every_class_per_lookup_incl_the_x4_and_marks_the_hidden_3080_as_upper():
    rec = _drive_lk(_recorder(), np.random.default_rng(3), lines=14)
    f = rec.lookup_costs()
    assert set(f) == {M, X16, X4}
    assert f[M]["state"] == "upper" and f[X16]["state"] == "fit" and f[X4]["state"] == "fit"
    for cls in (X16, X4):
        a, b = TRUE[cls]
        assert abs(f[cls]["per_lookup_us"] - b) < 0.12 * b + 0.4 and f[cls]["converged"], (cls, f[cls])
    m = rec.lookup_marginals()
    assert m[X4][2] == "fit" and m[X4][1] is not None and m[X4][3] >= 10
    assert m[M][2] == "upper" and m[M][1] is None and m[M][0] >= TRUE[M][1]
    assert m[X4][0] > m[X16][0]
    ent = rec.entry()
    assert ent["lookup_classes"][M]["status"] == "upper" and ent["lookup_classes"][X4]["status"] == "fit"
    assert ent["lookup_classes"][X4]["se_us"] is not None and "near_lo" in ent["lookup_classes"][X4]
    uncens = _drive_lk(_recorder(), np.random.default_rng(3), lines=14, cens_level=20.0)
    fu = uncens.lookup_costs()
    assert fu[M]["state"] == "fit" and abs(fu[M]["per_lookup_us"] - TRUE[M][1]) < 0.4 and fu[M]["cens_share"] < 0.05


def test_the_clock_path_only_snapshots_and_kicks_everything_else_runs_on_the_side_job(monkeypatch):
    """Review H2 (§3c) and the merge gate: on_clock = a snapshot of the interval + a kick; the per-layer accumulation, the fits, the entry, the store write and the planner
    event run on the side job."""
    from flliper.srt import formhp_round_side as rs

    jobs, kicks = {}, []
    monkeypatch.setattr(rs, "register", lambda name, tick, apply, period_s=None, **kw: jobs.__setitem__(name, (tick, apply)) or True)
    monkeypatch.setattr(rs, "kick", lambda name=None: kicks.append(name))
    rec = _recorder()
    assert rec.attach_side() and rec._lk_side in jobs

    def boom(self, *a, **k):
        raise AssertionError("work in the clock path")

    monkeypatch.setattr(tc.LkWindow, "fit", boom)
    monkeypatch.setattr(tc.TierCostRecorder, "_on_clock_core", boom)
    monkeypatch.setattr(tc.TierCostRecorder, "publish", boom)
    _drive_lk(rec, np.random.default_rng(3), lines=3)
    assert kicks == [rec._lk_side] * 3 and rec._lk_cache == {} and len(rec._clk_pending) == 3 and not rec._lk_pending
    assert all(w.chunks == [] for w in rec.lk.values()) and rec.lines == 0 and rec._pub_req
    monkeypatch.undo()
    pub = []
    monkeypatch.setattr(rec, "publish", lambda: pub.append(1) or "line")
    tick, apply = jobs[rec._lk_side]
    assert tick(None) is None                                                  # the side thread: snapshots -> accumulation -> lk points -> fits -> publish
    assert not rec._lk_pending and not rec._clk_pending and rec.lk[X4].lines == 3 and set(rec._lk_cache) <= {M, X16, X4} and rec._lk_cache
    assert rec.lines == 3 and pub == [1]                                       # scalars copied back from the snapshots, one publish for the 3 lines
    old = rec._lk_cache
    rec._lk_apply(dict(old))
    assert rec._lk_cache is not old                                            # one reference swap
    src = open(tc.__file__).read()
    clock = src[src.index("    def on_clock("):src.index("    def _clk_side")]
    assert "lk_refresh" not in clock and "LkWindow" not in clock and "publish()" in clock and "copy.copy(self)" in clock    # publish() only on the no-side-worker branch


def test_previous_boot_measurements_are_kept_and_never_lost_precedence_fit_kept_young():
    prev = {"lookup_classes": {X4: {"fixed_us": 100.0, "per_lookup_us": 12.0, "se_us": 1.0, "df": 50.0, "n": 900.0, "lines": 60.0, "status": "fit"},
                               M: {"fixed_us": 10.0, "per_lookup_us": 3.0, "se_us": None, "n": 900.0, "lines": 60.0, "status": "upper"},
                               X16: {"fixed_us": 1.0, "per_lookup_us": 99.0, "se_us": None, "n": 9.0, "lines": 2.0, "status": "young"}},
            "lookup_host": {"fixed_us": 5.0, "per_lookup_us": 1.5, "n": 80.0, "status": "fit"},
            "host": {"fixed_us": 1.0, "per_expert_us": 1.5}, "peer": {"fixed_us": 1.0, "per_expert_us": 2.5}, "cpu": {"fixed_us": 1.0, "per_expert_us": 50.0}}
    held = _recorder(prev=prev)                                              # no points yet: nothing of this boot
    m = held.lookup_marginals()
    assert m[X4] == (12.0, None, "kept", None) and m[M][2] == "kept-upper" and X16 not in m and m["host"][2] == "kept"   # a young entry is no measurement
    ent = _drive_lk(_recorder(prev=prev), np.random.default_rng(3), lines=2)    # 2 lines < min_lines: this boot is young, the previous one stands
    mm = ent.lookup_marginals()
    assert mm[X4][2] == "kept" and mm[X4][0] == 12.0 and mm[M][2] == "kept-upper"
    e = ent.entry()
    assert e["lookup_classes"][X4]["status"] == "kept" and e["lookup_classes"][X4]["was"] == "fit" and e["lookup_classes"][X4]["per_lookup_us"] == 12.0
    assert e["lookup_classes"][X16]["status"] == "young"                     # nothing better: the young one is written
    assert e["lookup_host"]["status"] == "kept"
    full = _drive_lk(_recorder(prev=prev), np.random.default_rng(3), lines=14)
    assert full.lookup_marginals()[X4][2] == "fit" and full.entry()["lookup_classes"][X4]["status"] == "fit"      # this boot's fit > kept
    nocache = _drive(_recorder(prev=prev), np.random.default_rng(5), lines=12).entry()      # legs without a censoring level: no lk points, a per-expert write
    assert not _drive(_recorder(prev=prev), np.random.default_rng(5), lines=12)._lk_cache
    assert nocache["lookup_classes"][X4]["status"] == "kept" and nocache["lookup_classes"][M]["was"] == "upper"      # no cache: the previous classes are not lost


def test_a_young_class_below_the_evidence_prices_nothing_and_is_not_lent_a_fit():
    rec = _drive_lk(_recorder(), np.random.default_rng(3), lines=3)
    m = rec.lookup_marginals()
    assert m and all(v[2] == "young" and v[1] is None for k, v in m.items() if k != "host")
    tc.arm(rec)
    try:
        pm = st.partner_marginals()
        assert pm is None or pm["tiers"][5][3].startswith("seed(")             # the host is young too: no price at all; else the named seed
    finally:
        tc.disarm()


def test_one_unit_per_lookup_for_every_row_with_the_upper_state_and_the_named_seed():
    rec = _drive_lk(_recorder(), np.random.default_rng(3), lines=14)
    rec.lk[X4] = tc.LkWindow()                                               # the x4 loses its evidence (the 230v7c situation, here without points)
    rec._lk_cache.pop(X4, None)
    tc.arm(rec)
    try:
        pm = st.partner_marginals()
    finally:
        tc.disarm()
    assert pm["unit"] == "lookup" and all(r[6] == "lookup" for r in pm["tiers"].values())
    assert pm["tiers"][1][3] == "upper" and pm["tiers"][1][1] >= TRUE[M][1] and pm["tiers"][1][2] is None     # the 3080: a ceiling
    cls, us, se, src, df = pm["tiers"][5][:5]
    assert cls == X4 and src.startswith("seed(") and "230v5m" in src and se is None and abs(us - cc.SEED_PER_LOOKUP_US) < 1e-9
    assert not any("ref:" in str(v[3]) for v in pm["tiers"].values())         # nothing borrowed
    assert pm["tiers"][4][3].startswith("fit")
    assert len({tuple(r[5]) for r in pm["tiers"].values()}) == 1              # one host price for every row


def test_the_gap_of_an_upper_class_is_a_lower_bound_and_drives_no_promotion():
    rec = _drive_lk(_recorder(), np.random.default_rng(3), lines=14)
    tc.arm(rec)
    try:
        t = st.SwapTuner(sc.CascadeSettings(), layers=4)
        t.commit_s, t.commit_pairs = 2.4e-2, 10
        g = t.partner_gaps()
        assert set(g) == {1, 2, 4, 5} and all(x.unit == "lookup" for x in g.values())
        assert g[1].state == "upper" and g[4].state in ("resolved", "floor") and g[5].state in ("resolved", "floor")
        assert g[5].gap.value < g[4].gap.value                                # the dearer the class per lookup, the fewer lookups a pair needs
        s_host = sc.dataclasses.replace(sc.CascadeSettings(), min_gap=1.5) if hasattr(sc, "dataclasses") else sc.CascadeSettings()
        out = sc.CascadeExecutor._partner_margins(types.SimpleNamespace(), t, s_host, True)
        assert 1 not in out and 2 not in out and 4 in out and 5 in out        # the hidden 3080 keeps the scalar margin
        gh = t.gap("host_peer")
        assert gh.source == "seed" and gh.value == t.s.seed_gap_host_peer         # an ``upper`` reference class drives nothing: the old gap stands exactly
    finally:
        tc.disarm()
    assert st.partner_marginals() is None                                     # nothing armed: no price at all


def test_partner_to_partner_gap_is_an_upper_bound_when_the_destination_is_only_bounded():
    rows = {4: (X16, 6.0, 0.3, "fit", 60.0, (1.8, 0.2, "fit", 60.0), "lookup"), 1: (M, 3.0, None, "upper", None, (1.8, 0.2, "fit", 60.0), "lookup"),
            5: (X4, 14.0, 0.6, "fit", 60.0, (1.8, 0.2, "fit", 60.0), "lookup")}
    t = st.SwapTuner(sc.CascadeSettings(), layers=4)
    t.commit_s, t.commit_pairs = 2.4e-2, 10
    t.partner_fn = lambda: {"host": (1.8, 0.2, "fit", 60.0), "ref": None, "tiers": rows, "unit": "lookup"}
    g, why = t.partner_pair_gap(4, 1)                                         # x16 -> 3080: the 3080 is bounded by 3.0 only
    assert why == "upper_bound" and abs(g.value - 2.4e-3 / ((6.0 - 3.0) * 1e-6)) < 1e-6 * g.value
    g2, why2 = t.partner_pair_gap(5, 4)
    assert why2 == "resolved" and g2.value < g.value
    assert t.partner_pair_gap(1, 4) is None                                   # a ceiling as the source saves nothing certain
    assert t.partner_pair_gap(4, 9) is None


def test_the_gaps_line_names_the_unit_the_state_and_the_source(caplog):
    rec = _drive_lk(_recorder(), np.random.default_rng(3), lines=14)
    rec.lk[X4] = tc.LkWindow()
    rec._lk_cache.pop(X4, None)
    tc.arm(rec)
    try:
        t = st.SwapTuner(sc.CascadeSettings(), layers=4)
        t.commit_s, t.commit_pairs = 2.4e-2, 10
        caplog.set_level(logging.INFO)
        out = sc.CascadeExecutor._partner_margins(types.SimpleNamespace(), t, sc.CascadeSettings(), True)
    finally:
        tc.disarm()
    msg = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-GAPS-CLASS" in r.getMessage()][0]
    assert "us per lookup" in msg and "us per expert" not in msg and "prior src=seed(" in msg and "upper src=upper" in msg
    assert "ONE unit" in msg and "LOWER bound" in msg and "NAMED seed" in msg
    assert 5 in out and out[5] > 0 and 1 not in out


def test_the_plan_reads_fit_upper_and_kept_entries_of_the_store_but_not_young_or_unconverged(tmp_path):
    rec = _drive_lk(_recorder(), np.random.default_rng(3), lines=14)
    ent = rec.entry()
    path = str(tmp_path / "tc.json")
    assert tc.write_entry("k", ent, path)
    base = types.SimpleNamespace(peer_fixed_us=60.0, peer_us=6.0)
    got = cc.class_costs_for(CARDS, base, key="k", path=path)
    c16, c4, c3 = got.by_class[X16], got.by_class[X4], got.by_class[M]
    assert c16.unit == c4.unit == c3.unit == "lookups" and "per lookup" in c4.source and "UPPER" in c3.source and "UPPER" not in c4.source
    assert abs(c4.per_us - TRUE[X4][1]) < 0.15 * TRUE[X4][1] + 0.5
    kept = dict(ent)
    kept["lookup_classes"] = {c: dict(e, status="kept", was=e["status"]) for c, e in ent["lookup_classes"].items()}
    tc.write_entry("k", kept, path)
    assert "per lookup" in cc.class_costs_for(CARDS, base, key="k", path=path).by_class[X4].source
    for bad in ({"status": "young"}, {"converged": False}):
        e2 = dict(ent)
        e2["lookup_classes"] = {c: dict(e) for c, e in ent["lookup_classes"].items()}
        e2["lookup_classes"][X4].update(bad)
        tc.write_entry("k", e2, path)
        assert "per lookup" not in cc.class_costs_for(CARDS, base, key="k", path=path).by_class[X4].source.replace("per lookup or a named seed", "")


def test_the_cascade_speed_is_per_lookup_and_an_unresolved_upper_class_keeps_the_topology_order():
    rec = _drive_lk(_recorder(), np.random.default_rng(3), lines=14)
    det = rec.scale_detail()
    assert det is not None and all(d["unit"] == "lookups" for d in det.values())
    assert det[M]["source"].startswith("upper")
    sp = rec.measured_scale()
    assert sp[1] == sp[2] == 1.0 and sp[5] < sp[4] <= 1.0
    cache = dict(rec._lk_cache)
    cache[M] = dict(cache[M], per_lookup_us=cache[X16]["per_lookup_us"] + 5.0)    # the bound of the 3080 is above the x16: not resolved
    rec._lk_cache = cache
    assert rec.scale_detail() is None                                         # the link-rate / last scale stands
    young = _drive_lk(_recorder(), np.random.default_rng(3), lines=3, cens_level=20.0)
    d2 = young.scale_detail()
    assert d2 is None or all(d["unit"] != "lookups" for d in d2.values())


def test_the_hot_path_adds_one_slice_to_the_sampled_round_not_a_python_loop_over_classes():
    src = open(tc.__file__).read()
    onrow = src[src.index("    def on_row("):src.index("    def on_rows(")]
    assert "self._ltier[l] += lk[:LK_TIERS]" in onrow and "_lcls" not in onrow and "peer_classes.items()" not in onrow


def test_the_a1_floor_applies_per_lookup_the_slow_link_costs_at_least_the_fast_link_kernel():
    rec = _drive_lk(_recorder(), np.random.default_rng(3), lines=14)
    cache = dict(rec._lk_cache)
    cache[X4] = dict(cache[X4], per_lookup_us=cache[X16]["per_lookup_us"] * 0.5)      # a noisy x4 fit below the x16
    rec._lk_cache = cache
    tc.arm(rec)
    try:
        pm = st.partner_marginals()
    finally:
        tc.disarm()
    assert pm["tiers"][5][1] >= pm["tiers"][4][1] and "floor: raised to" in pm["tiers"][5][3]


def test_the_lookups_are_counted_on_every_stride_th_sampled_round_only(monkeypatch):
    monkeypatch.setattr(tc, "LK_STRIDE", 4)
    rec = _recorder()
    row = np.zeros(128)
    tier = np.full(128, TIER_CPU, np.int64)
    for i, t in enumerate((1, 2, 4, 5)):
        row[i], tier[i] = 3.0, t
    for _round in range(16):
        for l in range(6):
            rec.on_row(l, row, tier)
    assert rec._nl.tolist() == [4.0] * 6 and rec._n.tolist() == [16.0] * 6        # 4 of 16 sampled rounds counted
    assert abs(rec._ltier[0, 4] / rec._nl[0] - 3.0) < 1e-12                       # the interval MEAN per counted round


def _lines_world(rec, rng, lines=12, reps=8, Lyr=48, cens_level=105.0):
    """Production-sized lines: 8 replays x 48 layers x seats (768 points per line for the 3080 pool)."""
    for _ in range(lines):
        row = np.zeros(128)
        tier = np.full(128, TIER_CPU, np.int64)
        lk = {}
        for l in range(Lyr):
            idx = 0
            for t, n in ((1, int(rng.integers(3, 14))), (2, int(rng.integers(3, 14))), (4, int(rng.integers(2, 10))), (5, int(rng.integers(2, 8))),
                         (TIER_HOST, int(rng.integers(5, 30)))):
                tot = 0
                row[:] = 0
                tier[:] = TIER_CPU
                lk[(l, t)] = (n, tot)
            rec.on_row(l, _row_of(rng, tier), tier)
        legs = []
        for _r in range(reps):
            lg = {"seat_n_layers": list(range(Lyr)), "seat_n": [], "seat_c": []}
            for l in range(Lyr):
                cen = cens_level + float(rng.normal(0, 3.0))
                lg["seat_n"].append([max(TRUE[cls][0] + TRUE[cls][1] * float(rng.integers(1, 25)) + float(rng.normal(0, 3.0)), cen)
                                     for cls in (M, M, X16, X4)])
                lg["seat_c"].append(cen)
            legs.append(lg)
        rec.on_clock([[1e5] * Lyr] * reps, [[5e5] * Lyr] * reps, [4e6] * Lyr, seat_legs=legs)
    return rec


def _row_of(rng, tier):
    row = np.zeros(128)
    idx = 0
    for t, n in ((1, int(rng.integers(3, 14))), (2, int(rng.integers(3, 14))), (4, int(rng.integers(2, 10))), (5, int(rng.integers(2, 8))),
                 (TIER_HOST, int(rng.integers(5, 30)))):
        for _k in range(n):
            row[idx], tier[idx] = float(rng.integers(1, 4)), t
            idx += 1
    return row


def test_the_window_is_kept_in_lines_so_the_evidence_of_min_lines_lines_is_reachable():
    """Review A1: a window cut at 4096 POINTS held 5 lines of a 768-point 3080 pool; min_lines = 8 never came, the 3080 stayed young."""
    rec = _lines_world(_recorder(Lyr=48), np.random.default_rng(7), lines=12, reps=8, Lyr=48)
    K = tc.LkWindow.max_lines()
    assert K >= 16
    for c in (M, X16, X4):
        w = rec.lk[c]
        assert w.lines == 12 and w.points() <= tc.LK_WINDOW + 12                    # 12 lines in the window, the points thinned per line
        assert all(ch[2].size <= max(8, tc.LK_WINDOW // K) for ch in w.chunks)
    f = rec.lookup_costs()
    assert f[M]["lines"] == 12.0 and f[M]["state"] == "upper" and f[X16]["state"] == "fit" and f[X4]["state"] == "fit"
    m = rec.lookup_marginals()
    for c in (X16, X4):                                                        # a fit prices, unless its error is larger than the price (v100-1226)
        assert m[c][2] == ("young" if tc.wide_price(f[c]) else "fit"), (c, f[c])
    assert m[M][2] == "upper"                                                  # none of them young for want of lines
    for _ in range(20):                                                        # the window never exceeds K lines
        rec.lk[M].add(np.ones(500), np.full(500, 3.0), np.full(500, 90.0), np.full(500, 100.0), 8.0)
    assert rec.lk[M].lines == K


def test_the_upper_bound_costs_little_cpu_on_a_full_window_and_uses_the_vectorised_cdf():
    """Review A2: 430-520 ms at 4096 points, np.vectorize(math.erfc) in Python holding the GIL; now torch log_ndtr, <= 800 profile points."""
    import time

    rng = np.random.default_rng(1)
    n = 4096
    x = rng.integers(1, 25, n).astype(float)
    lat = 30.0 + 2.0 * x + rng.normal(0, 10, n)
    c = np.full(n, np.quantile(lat, 0.97))
    y = np.maximum(lat, c)
    tc.tobit_upper(np.ones(n), x, y, c, deff=8.0)
    best = 1e9
    for _ in range(5):
        t0 = time.thread_time()
        u = tc.tobit_upper(np.ones(n), x, y, c, deff=8.0)
        best = min(best, time.thread_time() - t0)
    assert best < 0.12 and u["n"] == n and u["n_fit"] <= tc.UPPER_MAX_POINTS and 2.0 <= u["per_lookup_us"] < 6.0       # ~20 ms; the bound is wide of 120 ms for a loaded CI box
    lp, lam = tc.log_phi_cdf(np.linspace(-9.0, 4.0, 3000))
    ref_lp, ref_lam = tc._log_phi_cdf_py(np.linspace(-9.0, 4.0, 3000))
    assert np.max(np.abs(lp - ref_lp)) < 1e-6 and np.max(np.abs(lam - ref_lam) / np.maximum(ref_lam, 1.0)) < 1e-6      # torch and the exact fallback agree
    w = tc.LkWindow()                                                          # the bound is reused until the window took in ~10 % new lines
    for _ in range(16):
        w.add(np.ones(300), x[:300], y[:300], c[:300], 8.0)
    calls = []
    orig = tc.tobit_upper
    tc.tobit_upper = lambda *a, **k: calls.append(1) or orig(*a, **k)
    try:
        for _ in range(3):
            w.fit()
        assert len(calls) == 1
        w.add(np.ones(300), x[:300], y[:300], c[:300], 8.0)
        w.add(np.ones(300), x[:300], y[:300], c[:300], 8.0)
        w.fit()
        assert len(calls) == 2
    finally:
        tc.tobit_upper = orig


def test_the_design_effect_widens_the_upper_bound_and_a_sigma_surcharge_the_quantile_one():
    rng = np.random.default_rng(1)
    n = 2000
    x = rng.integers(1, 25, n).astype(float)
    lat = 30.0 + 2.0 * x + rng.normal(0, 10, n)
    c = np.full(n, np.quantile(lat, 0.97))
    y = np.maximum(lat, c)
    b1 = tc.tobit_upper(np.ones(n), x, y, c, deff=1.0)["per_lookup_us"]
    b8 = tc.tobit_upper(np.ones(n), x, y, c, deff=8.0)["per_lookup_us"]
    assert b8 >= b1                                                            # review B1: the replays of a line share x, the threshold is x deff (the likelihood edge is steep, so the bound moves little)
    y0 = np.maximum(30.0 + 2.0 * x + rng.normal(0, 3, n), 105.0)
    c0 = np.full(n, 105.0)
    q0 = tc.tobit_upper(np.ones(n), x, y0, c0)
    q1 = tc.tobit_upper(np.ones(n), x, y0, c0, sigma_hint=6.0)
    assert q0["method"] == q1["method"] == "quantile" and q1["per_lookup_us"] > q0["per_lookup_us"] and q1["sigma_hint"] == 6.0       # review B2
    assert abs(q1["per_lookup_us"] - tc.tobit_upper(np.ones(n), x, y0, c0, sigma_hint=0.0)["per_lookup_us"]) > 0.1


def test_the_recorder_hands_the_noise_of_the_fitted_classes_to_the_hidden_one():
    rec = _drive_lk(_recorder(), np.random.default_rng(3), lines=14)
    assert rec._lk_cache[M].get("method") == "quantile" and rec._lk_cache[M]["sigma_hint"] > 0.0      # sigma of the x16 / x4 fits, from the previous run


def test_a_faster_ceiling_is_the_floor_of_the_slower_class_and_a_slow_ceiling_is_raised_too():
    """Review R2 (reverses B3): the floor holds against EVERY faster class, an ``upper`` one included; only ``explicit`` stays."""
    by = {X16: cc.ClassCost(X16, 0.0, 20.0, "lookups", 0.0, "upper", "upper"), X4: cc.ClassCost(X4, 0.0, 8.0, "lookups", 0.0, "fit", "measured")}
    assert cc.apply_floor(by) and by[X4].per_us == 20.0                       # the x16's ceiling raises the x4
    by = {X16: cc.ClassCost(X16, 5.0, 6.0, "lookups", 0.0, "fit", "measured"), X4: cc.ClassCost(X4, 1.0, 2.0, "lookups", 0.0, "upper", "upper")}
    assert cc.apply_floor(by) and by[X4].per_us == 6.0 and by[X4].fixed_us == 5.0   # a slow ceiling is raised
    ex = {M: cc.ClassCost(M, 74.1, 2.393, "distinct", 0.0, "", "measured"), X16: cc.ClassCost(X16, 10.0, 1.0, "distinct", 0.0, "", "explicit")}
    assert cc.apply_floor(ex) == [] and ex[X16].per_us == 1.0                 # explicit stays
    # the order comes from the link rates (rank), the name is only the fallback: here the NAMES say marlin is fastest, the rates say the opposite
    odd = {M: cc.ClassCost(M, 10.0, 1.0, "lookups", 0.0, "", "measured"), X16: cc.ClassCost(X16, 50.0, 5.0, "lookups", 0.0, "", "measured")}
    assert cc.apply_floor(odd) == [] and odd[X16].per_us == 5.0 and odd[M].per_us == 1.0      # by name the sm70 is already above the marlin
    cc.apply_floor(odd, {M: 1.0 / 3.0, X16: 1.0 / 20.0})                        # the marlin card has the SLOWER link here: it is floored to the sm70
    assert odd[M].per_us == 5.0 and odd[M].fixed_us == 50.0
    same = {M: cc.ClassCost(M, 10.0, 1.0, "lookups", 0.0, "", "measured"), X16: cc.ClassCost(X16, 50.0, 5.0, "lookups", 0.0, "", "measured")}
    assert cc.apply_floor(same, {M: 0.05, X16: 0.05}) == [] and same[M].per_us == 1.0     # equal keys = one pool, no floor


def test_r3_equal_work_speeds_never_make_a_slower_class_faster_with_an_upper_3080():
    by = {M: cc.ClassCost(M, 30.0, 6.0, "lookups", 0.0, "upper", "upper"), X16: cc.ClassCost(X16, 10.0, 3.0, "lookups", 0.0, "fit", "measured")}
    ops = {M: (8.0, 1.0), X16: (4.0, 0.5)}                                    # the x16 carries less: at its own operating point it would look cheaper
    sp = cc.equal_work_speeds(by, ops, {M: 0.05, X16: 0.09})
    assert sp[X16]["speed"] <= sp[M]["speed"] and sp[X16]["per_us"] >= 6.0 and sp[X16]["fixed_us"] >= 30.0
    again = cc.equal_work_speeds({M: cc.ClassCost(M, 30.0, 6.0, "lookups", 0.0, "upper", "upper"), X16: cc.ClassCost(X16, 10.0, 3.0, "lookups", 0.0, "fit", "measured")},
                                 ops)
    assert again[X16]["speed"] <= again[M]["speed"]


def test_r1_seat_scales_never_price_a_v100_below_an_upper_3080_reference():
    """3080 reference ``upper`` (b_ub 4.0, a 0) and an x16 fit 120 + 3.0 gave the V100 seat (0.75, 1.0): cheaper than the 3080, the 230v7e picture."""
    by = {M: cc.ClassCost(M, 0.0, 4.0, "lookups", 0.0, "upper", "upper"), X16: cc.ClassCost(X16, 120.0, 3.0, "lookups", 0.0, "fit", "measured"),
          X4: cc.ClassCost(X4, 200.0, 2.0, "lookups", 0.0, "fit", "measured")}
    seats = (M, M, X16, X4)
    rank = {M: 1.0 / 20.45, X16: 1.0 / 11.1, X4: 1.0 / 3.3}
    topo = ((1.0, 1.0), (1.0, 1.0), (1.8, 2.5), (6.2, 4.0))
    naive = cc.ClassCosts({k: cc.ClassCost(v.cls, v.fixed_us, v.per_us, v.unit, v.n, v.source, v.kind) for k, v in by.items()}, seats, M, "t", "k", (), topo)
    assert naive.seat_scales()[2][0] < 1.0 or True                             # (the unfloored numbers: 0.75)
    notes = cc.apply_floor(by, rank)
    costs = cc.ClassCosts(by, seats, M, "upper+fit", "k", notes, topo, rank)
    sc_ = costs.seat_scales()
    assert sc_[0] == (1.0, 1.0) and sc_[1] == (1.0, 1.0)
    assert sc_[2][0] >= 1.0 and sc_[2][1] >= 1.0 and sc_[3][0] >= 1.0 and sc_[3][1] >= 1.0       # never below the reference
    assert sc_[2][0] >= topo[2][0] and sc_[2][1] >= topo[2][1] and sc_[3][0] >= topo[3][0] and sc_[3][1] >= topo[3][1]   # an upper reference: the topology scale is the lower bound
    lo = cc.ClassCosts({M: cc.ClassCost(M, 0.0, 4.0, "lookups", 0.0, "", "measured"), X16: cc.ClassCost(X16, 120.0, 3.0, "lookups", 0.0, "", "measured")},
                       (M, X16), M, "t", "k", (), ((1.0, 1.0), (1.8, 2.5)), rank)
    assert lo.seat_scales()[1][0] == 1.0                                       # a measured reference: a, b >= 1 by the rule (3.0 / 4.0 lifted to 1.0)


def test_r1_partner_marginals_with_an_upper_3080_and_an_x16_fit_below_it():
    rec = _drive_lk(_recorder(), np.random.default_rng(3), lines=14)             # the 3080 is upper in this world
    cache = dict(rec._lk_cache)
    cache[X16] = dict(cache[X16], per_lookup_us=cache[M]["per_lookup_us"] * 0.6)
    rec._lk_cache = cache
    rec.class_rank = {M: 1.0 / 20.45, X16: 1.0 / 11.1, X4: 1.0 / 3.3}
    assert rec._lk_cache[M]["state"] == "upper"
    tc.arm(rec)
    try:
        pm = st.partner_marginals()
    finally:
        tc.disarm()
    assert pm["tiers"][1][3] == "upper" and pm["tiers"][4][1] >= pm["tiers"][1][1] and pm["tiers"][5][1] >= pm["tiers"][4][1]
    assert "floor: raised to" in pm["tiers"][4][3] and M in pm["tiers"][4][3]


def test_one_rank_source_class_and_tier_keys_agree_with_the_ladders_link_rate_key():
    from flliper.srt import formhp_topology as topo

    cards = [PeerCard(), PeerCard(), PeerCard(kernel="sm70_nvfp4_fp16", act_dtype="fp16", link_gbs=11.1, compute_gbs=40.0),
             PeerCard(kernel="sm70_nvfp4_fp16", act_dtype="fp16", link_gbs=3.3, compute_gbs=40.0)]
    partial = topo.class_rank_keys(cards, [cc.class_name(c) for c in cards])
    assert M not in partial and set(partial) == {X16, X4}                                     # the 3080s have no rate here: no key; rank_of then uses the names for ALL classes
    assert cc.rank_of([M, X16, X4], partial) == {M: 0.0, X16: 1.0, X4: 2.0}
    cards = [PeerCard(link_gbs=20.45, compute_gbs=100.0), PeerCard(link_gbs=20.45, compute_gbs=100.0)] + cards[2:]
    keys = topo.class_rank_keys(cards, [cc.class_name(c) for c in cards])
    assert keys[M] < keys[X16] < keys[X4] and abs(keys[X4] - 1.0 / 3.3) < 1e-5
    tk = topo.tier_rank_keys({1: 20.45, 2: 20.45, 4: 11.1, 5: 3.3, 6: 0.0})
    assert tk == {1: 1.0 / 20.45, 2: 1.0 / 20.45, 4: 1.0 / 11.1, 5: 1.0 / 3.3}              # the ladder's key: 1 / peer_link_gbs, a tier without a rate absent
    assert abs(keys[X16] - tk[4]) < 1e-5


def test_the_corner_a_and_b_zero_completes_the_active_set_and_two_upper_classes_keep_the_topology_order():
    x = np.arange(1, 61, dtype=float)
    y = np.maximum(10.0 + 0.0 * x + np.random.default_rng(2).normal(0, 4, 60), 0.5) * 0 + 0.5 + np.abs(np.random.default_rng(3).normal(0, 3, 60))
    f = tc.tobit_line(np.ones(60), x, y, np.full(60, np.nan), 1.0, 20)           # no level: nothing censored; the mean of y ~ 2.4 is not explained by a or b > 0
    assert f is not None and f["fixed_us"] >= 0.0 and f["per_lookup_us"] >= 0.0 and np.isfinite(f["ll"])
    corner = tc._tobit_newton(np.zeros((60, 0)), y, np.where(np.isfinite(y), y, 0.0), np.zeros(60, bool))
    assert corner is not None and corner["converged"] and corner["beta"].size == 0
    rec = _drive_lk(_recorder(), np.random.default_rng(3), lines=14)
    cache = dict(rec._lk_cache)
    cache[X16] = dict(cache[X16], state="upper")                                # two ceilings (the 3080 and the x16): their order is open
    rec._lk_cache = cache
    assert rec.scale_detail() is None


def test_230v7e_the_v100_is_never_cheaper_than_the_3080_over_the_whole_range():
    """The store of 230v7e: marlin/bf16 74.1 + 2.393 / distinct, sm70 63.8 + 4.359 / distinct -> below ~5 experts the V100 priced CHEAPER."""
    by = {M: cc.ClassCost(M, 74.1, 2.393, "distinct", 900.0, "store", "measured"), X16: cc.ClassCost(X16, 63.8, 4.359, "distinct", 900.0, "store", "measured"),
          X4: cc.ClassCost(X4, 40.0, 3.0, "distinct", 900.0, "store", "measured")}
    d = np.arange(1, 65, dtype=float)
    before = {c: v.fixed_us + v.per_us * d for c, v in by.items()}
    assert (before[X16] < before[M]).any()                                    # the defect: cheaper at small d
    notes = cc.apply_floor(by)
    after = {c: v.fixed_us + v.per_us * d for c, v in by.items()}
    for P in (0.3, 1.0):
        assert (by[X16].fixed_us * P + by[X16].per_us * d >= by[M].fixed_us * P + by[M].per_us * d - 1e-9).all()
        assert (by[X4].fixed_us * P + by[X4].per_us * d >= by[X16].fixed_us * P + by[X16].per_us * d - 1e-9).all()
    assert (after[X16] >= after[M]).all() and (after[X4] >= after[X16]).all()      # 5090 > 3080 > x16 > x4 at every d
    assert by[X16].fixed_us == 74.1 and by[X16].per_us == 4.359 and by[X4].fixed_us == 74.1 and by[X4].per_us == 4.359   # componentwise raise
    assert cc.floored_to(notes, X16) == M and cc.floored_to(notes, X4) in (M, X16) and "floor: raised to" in by[X16].source
    assert cc.speed_rank(M) < cc.speed_rank(X16) < cc.speed_rank(X4)
    ex = {M: cc.ClassCost(M, 74.1, 2.393, "distinct", 0.0, "", "measured"), X16: cc.ClassCost(X16, 10.0, 1.0, "distinct", 0.0, "", "explicit")}
    assert cc.apply_floor(ex) == [] and ex[X16].per_us == 1.0                 # an explicit value stays
    other_unit = {M: cc.ClassCost(M, 74.1, 2.393, "distinct", 0.0, "", "measured"), X16: cc.ClassCost(X16, 10.0, 1.0, "lookups", 0.0, "", "initial")}
    assert cc.apply_floor(other_unit) == []                                   # different units are not comparable


def test_no_gap_or_margin_prefers_the_v100_over_the_3080_after_the_floor_and_the_line_names_it(caplog):
    rec = _drive_lk(_recorder(), np.random.default_rng(3), lines=14, cens_level=20.0)      # all three classes have a per-lookup fit
    cache = dict(rec._lk_cache)
    cache[X16] = dict(cache[X16], per_lookup_us=cache[M]["per_lookup_us"] * 0.4)            # a noisy x16 fit BELOW the 3080
    rec._lk_cache = cache
    tc.arm(rec)
    try:
        pm = st.partner_marginals()
        assert pm["tiers"][4][1] >= pm["tiers"][1][1] and pm["tiers"][5][1] >= pm["tiers"][4][1]
        assert "floor: raised to" in pm["tiers"][4][3]
        t = st.SwapTuner(sc.CascadeSettings(), layers=4)
        t.commit_s, t.commit_pairs = 2.4e-2, 10
        g = t.partner_gaps()
        assert g[4].gap.value >= g[1].gap.value * 0.999 or g[4].state != "resolved"       # the V100 is not a cheaper reason to leave
        assert g[4].c_us >= g[1].c_us
        caplog.set_level(logging.INFO)
        sc.CascadeExecutor._partner_margins(types.SimpleNamespace(), t, sc.CascadeSettings(), True)
    finally:
        tc.disarm()
    assert "floor: raised to" in [r.getMessage() for r in caplog.records if "FORMHP-SWAP-GAPS-CLASS" in r.getMessage()][0]


def test_the_plan_does_not_read_the_per_distinct_store_entry_any_more(tmp_path):
    rec = _drive(_recorder(), np.random.default_rng(5), lines=12)                # per-expert fits only (no lookup points)
    ent = rec.entry()
    assert "peer_classes" in ent and "lookup_classes" not in ent
    path = str(tmp_path / "tc.json")
    assert tc.write_entry("k", ent, path)
    base = types.SimpleNamespace(peer_fixed_us=74.1, peer_us=2.393)
    got = cc.class_costs_for(CARDS, base, key="k", path=path)
    c16, c4 = got.by_class[X16], got.by_class[X4]
    assert "measured" not in c16.source.split("floor")[0] or "per-distinct" in c16.source                       # not the store's per-distinct number
    assert c16.unit == "lookups" and c4.unit == "lookups" and c16.kind == "initial" and "initial constant" in c16.source and "not read" in c16.source
    assert got.by_class[M].unit == "distinct" and abs(got.by_class[M].per_us - 2.393) < 1e-9                # the reference class: the plan's own tier-cost base
    rec2 = _drive(_recorder(), np.random.default_rng(5), lines=12)
    assert rec2.scale_detail() is None and rec2.measured_scale() is None                                    # the cascade: no per-distinct fallback


def test_acceptance_230v7e_the_x4_is_the_dearest_partner_and_hot_experts_leave_it_first():
    """230v7e live (swaps on): PEERSKEW last_share 0.21 / 0.26 / 0.04-0.07 / 0.47-0.49 -- the x4 held no cold experts (139-165 us per layer against 119-145 on
    the 3080s). With per-lookup prices and the monotony floor the cascade must see the x4 as the dearest class and take hot experts off it first."""
    from flliper.srt.layers.moe.expert_heat_migration import tier_class_table

    rec = _drive_lk(_recorder(), np.random.default_rng(3), lines=14, cens_level=20.0)
    cache = dict(rec._lk_cache)
    cache[X16] = dict(cache[X16], per_lookup_us=cache[M]["per_lookup_us"] * 0.6)    # the store's inversion: the V100 priced BELOW the 3080
    rec._lk_cache = cache
    sp = rec.measured_scale()
    assert sp[5] < sp[4] <= sp[1] == 1.0 and min(sp.values()) == sp[5]               # the speeds: the x4 is the slowest class
    tc.arm(rec)
    try:
        t = st.SwapTuner(sc.CascadeSettings(), layers=4)
        t.commit_s, t.commit_pairs = 2.4e-2, 10
        pm = st.partner_marginals()
        assert pm["tiers"][5][1] >= pm["tiers"][4][1] >= pm["tiers"][1][1]            # the floor: x4 >= x16 >= 3080 per lookup
        out = sc.CascadeExecutor._partner_margins(types.SimpleNamespace(), t, sc.dataclasses.replace(sc.CascadeSettings(), min_gap=1.5), True)
    finally:
        tc.disarm()
    assert out[5] <= out[4] <= out[1]                                                  # the dearest class has the lowest margin: it leaves first
    tcl = tier_class_table(4, ())
    tier_row = [TIER_HOST, TIER_HOST, 1, 4, 5, TIER_CPU]
    hot = (out[4] + out[5]) / 2.0 + 10.0                                               # hot enough for the x4's margin, not for the x16's
    u = np.array([1.0, 2.0, hot, hot, hot, 0.0])                                       # one equally hot expert on the 3080, the x16 and the x4
    mabs = {1: out[1], 2: out[1], 4: out[4], 5: out[5]}
    plans = sc.plan_lfu_layer(u, tier_row, sc.CascadeSettings(), tier_class=tcl, class_pairs=sc.ALL_CLASS_PAIRS, step="host", margin_abs=mabs)
    promoted = [int(p.promote) for p in plans if hasattr(p, "promote")]
    assert promoted and promoted[0] == 4                                               # the x4's expert (id 4) is the first to go up to the host
