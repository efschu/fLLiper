# SPDX-License-Identifier: Apache-2.0
"""formhp-p1v100class-1107 (P1 hebel (3), V100 part): FORMHP-CLASS-COST -- the per-class costs of FORMHP-TIER-COST (part B's store
protocol: ``peer`` = the reference class, ``peer_classes/<class>``, ``peer_ref_class``, ``peer_class_of_tier``) adapted for the planner,
the hits per seat (FORMHP-SEAT-HITS) and the offline seed writer. CPU only.

230v5m: TIER-COST priced every partner with ONE ``peer=98+6.1/expert``; per seat the arrival is another function of the experts (3080:
tracks the measured active experts, r2 .80; x4: flat, link bound) and nothing logged the hits of the V100 seats. Pinned: the class of a
card; the vectorised hits per seat; the REAL 230v5m 3080 windows give 96 + 3.2 us / expert through the seed writer; a synthetic
three-class boot is recovered and written in the store protocol; the source order (explicit > measured store > seed); the planner's
consumer (``with_peer_cards(seat_scale=..)``, byte-identical without it); the recorder's line, its FEATURE-EFFECT and its absence on the
three-card form (mutant: no line -> red).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_class_cost as cc  # noqa: E402
from flliper.srt import formhp_layer_slots as ls  # noqa: E402
from flliper.srt import formhp_tier_cost as tc  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

#: the 230v5m partner cards (FLLIPER_FORMHP_PEER_CARDS of the boot)
CARDS_TXT = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;"
             "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=0,vram=14500,bdf=0000:14:00.0;"
             "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=0,vram=14500,bdf=0000:11:00.0")
L, E = 48, 512


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    for k in (cc.ENV, cc.ENV_US, cc.ENV_STEP, cc.ENV_HITS):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_TIER_COST_FILE", str(tmp_path / "tier-cost.json"))
    monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", str(tmp_path))   # the seed store follows the evidence dir (formhp-cost-store-1107)
    fe.reset_for_tests()
    yield
    fe.reset_for_tests()


def _cards():
    return topo.parse_peer_cards(CARDS_TXT, 4)


REAL_3080 = (  # 230v5m D.log FORMHP-PEERSKEW rank=0: (rows, seat0_med_us, count1_med) of three windows
    (48,
     [500.2, 263.1, 246.6, 210.6, 200.6, 217.6, 223.0, 220.7, 196.3, 183.9, 222.5, 190.6, 198.2, 216.4, 204.7, 159.4, 170.7, 182.0, 210.2, 190.0, 189.5, 196.9, 227.9, 210.9, 203.4, 192.9, 202.9, 189.7, 196.6, 201.2, 199.2, 168.4, 170.5, 184.6, 194.2, 189.7, 200.9, 182.1, 219.2, 187.3, 194.2, 195.6, 203.4, 206.4, 199.8, 206.1, 184.6, 220.8],
     [49.5, 43.5, 39.5, 36.0, 32.5, 37.0, 34.0, 38.3, 35.5, 30.0, 38.5, 31.5, 31.5, 32.0, 34.5, 19.0, 18.5, 27.0, 32.3, 30.0, 31.0, 35.0, 36.7, 35.3, 34.0, 28.5, 31.0, 28.0, 30.5, 31.5, 31.5, 18.5, 23.0, 29.5, 30.5, 27.3, 30.0, 27.0, 40.7, 29.0, 29.0, 27.7, 30.7, 34.7, 28.7, 32.3, 31.0, 33.0]),
    (48,
     [413.8, 271.0, 263.2, 224.4, 226.0, 241.1, 247.4, 238.8, 225.7, 188.5, 229.3, 193.1, 205.9, 225.8, 223.4, 163.8, 166.8, 189.9, 212.5, 199.6, 188.2, 194.0, 232.0, 211.0, 205.1, 199.9, 204.0, 198.0, 203.1, 202.1, 202.1, 171.6, 169.9, 181.4, 190.4, 179.5, 191.4, 172.1, 205.2, 193.2, 197.1, 199.4, 195.1, 211.6, 203.5, 208.5, 190.1, 221.7],
     [59.0, 49.5, 46.0, 41.0, 39.0, 41.0, 44.0, 39.0, 37.5, 33.0, 42.5, 30.0, 31.5, 42.5, 35.0, 23.0, 25.0, 35.5, 32.0, 33.5, 30.0, 34.0, 43.5, 37.5, 33.0, 32.0, 35.0, 33.0, 35.5, 33.0, 32.0, 16.5, 26.0, 30.0, 29.0, 26.5, 32.0, 23.5, 36.0, 32.0, 32.5, 35.0, 33.5, 37.0, 29.0, 32.0, 31.0, 32.0]),
    (40,
     [369.3, 254.2, 238.5, 204.5, 204.6, 212.7, 222.6, 221.8, 203.8, 170.4, 208.4, 172.9, 190.0, 203.8, 208.6, 156.2, 159.5, 171.3, 196.1, 172.0, 177.4, 180.0, 215.0, 193.8, 189.5, 173.3, 192.7, 176.5, 179.5, 188.4, 180.7, 163.2, 159.6, 171.0, 177.4, 174.2, 190.2, 169.2, 202.6, 160.1, 184.6, 182.8, 186.8, 195.1, 183.3, 193.8, 175.4, 194.1],
     [51.0, 46.0, 40.0, 37.0, 36.0, 34.0, 33.0, 37.0, 37.0, 22.0, 35.0, 24.0, 30.5, 33.3, 33.0, 15.0, 19.5, 28.0, 32.0, 29.0, 25.5, 29.3, 33.5, 28.5, 34.5, 26.0, 36.0, 30.0, 28.0, 25.5, 30.0, 17.0, 22.0, 25.0, 25.0, 26.7, 28.3, 24.5, 32.0, 22.0, 24.0, 24.0, 25.0, 27.0, 24.0, 34.0, 29.0, 34.0]),
)


M, V16, V4 = "marlin/bf16", "sm70_nvfp4_fp16/fp16", "sm70_nvfp4_fp16/fp16/slowlink"


def test_class_name_names_kernel_dtype_and_a_slow_link_and_the_two_3080s_share_one():
    c = _cards()
    assert [cc.class_name(x) for x in c] == [M, M, V16, V4]
    assert cc.class_name(topo.PeerCard()) == M
    assert cc.reference_seat(c) == 0


def test_touched_by_seat_counts_distinct_and_lookups_per_tier_and_layer():
    rng = np.random.default_rng(1)
    heat = rng.integers(0, 4, size=(L, E))
    tier = rng.integers(0, 6, size=(L, E))
    d, k = cc.touched_by_seat(heat, tier, (0, 1, 2, 4, 5))
    for j, t in enumerate((0, 1, 2, 4, 5)):
        for l in (0, 7, 47):
            m = tier[l] == t
            assert d[l, j] == int((heat[l][m] > 0).sum()) and k[l, j] == int(heat[l][m].sum())
    assert d.shape == (L, 5) and (d <= k).all()


def _hits_line(ts, rows, d, k):
    S = d.shape[1]
    parts = [f"[{ts} TP0] FORMHP-SEAT-HITS rank=0 samples=64 every=16 rows_med={rows:.1f} seats={S} tiers=1,2,4,5"]
    for j in range(S):
        parts.append(f"seat{j}_distinct_med=" + ",".join(f"{x:.2f}" for x in d[:, j]))
    for j in range(S):
        parts.append(f"seat{j}_lookups_med=" + ",".join(f"{x:.2f}" for x in k[:, j]))
    return " ".join(parts)


def _skew_line(ts, arr):
    parts = [f"[{ts} TP0] FORMHP-PEERSKEW rank=0 layers=48 lines=8 samples_med=64 seats={len(arr)}"]
    for j, a in enumerate(arr):
        parts.append(f"seat{j}_med_us=" + ",".join(f"{x:.1f}" for x in a))
    parts.append("last_share=0.02,0.02,0.65,0.31 last_n=3072")
    return " ".join(parts)


def test_the_real_230v5m_3080_windows_give_fixed_and_per_expert_cost_through_the_seed_writer():
    """Three real PEERSKEW windows of the 3080 seats (arrival per layer, layer 0 = the round's start left out) against their MEASURED active
    experts (count1): ~96 + 3.2 us per distinct expert (230v5m; two of the windows alone gave 73 + 3.5)."""
    lines = []
    for w, (rows, arr, cnt) in enumerate(REAL_3080):
        d = np.tile(np.asarray(cnt)[:, None], (1, 4))
        ts = f"2026-11-07 08:{10 + w:02d}:00"
        lines += [_hits_line(ts, rows, d, d), _skew_line(ts, [arr, arr, [300.0] * L, [300.0] * L])]
    fits = cc.fit_from_logs(lines, _cards())
    f = fits[M]
    assert 70 <= f["fixed_us"] <= 120 and 2.5 <= f["per_expert_us"] <= 4.2 and f["n"] == 2 * 3 * (L - 1)
    assert f["rms_us"] < 20


def _truth():
    """The synthetic three-class boot: arrival(layer) = fixed + per x distinct experts of the class (+ a little noise); the x16 tracks
    its LOOKUPS instead (the sm70 per-route kernel)."""
    return {M: (73.0, 3.5, "distinct"), V16: (120.0, 9.0, "lookups"), V4: (262.0, 0.0, "distinct")}


def _boot_lines(n_win=6, seed=3, x16_unit="lookups"):
    rng = np.random.default_rng(seed)
    lines = []
    truth = dict(_truth())
    truth[V16] = (120.0, 9.0, x16_unit)
    classes = [cc.class_name(c) for c in _cards()]
    for w in range(n_win):
        rows = 8.0 * (1 + w)
        d = np.stack([rng.uniform(3, 40 + 6 * w, L) for _ in range(4)], axis=1)
        k = d * rng.uniform(1.0, 2.5, (L, 4))
        arr = []
        for j, cls in enumerate(classes):
            f, p, u = truth[cls]
            x = d[:, j] if u == "distinct" else k[:, j]
            arr.append(f + p * x + rng.normal(0, 2.0, L))
        ts = f"2026-11-07 08:{10 + w:02d}:00"
        lines += [_hits_line(ts, rows, d, k), _skew_line(ts, arr)]
    return lines


def test_a_three_class_boot_is_recovered_and_the_better_unit_is_shown():
    fits = cc.fit_from_logs(_boot_lines(x16_unit="distinct"), _cards())
    assert set(fits) == {M, V16, V4}
    assert abs(fits[M]["fixed_us"] - 73) < 6 and abs(fits[M]["per_expert_us"] - 3.5) < 0.2
    assert abs(fits[V16]["fixed_us"] - 120) < 8 and abs(fits[V16]["per_expert_us"] - 9.0) < 0.3
    assert abs(fits[V4]["fixed_us"] - 262) < 4                                          # the link-bound x4: flat arrival ...
    assert fits[V4]["status"] == "rejected" and "r2" in fits[V4]["why"]                  # ... its per-expert slope is noise: A1 rejects it, never 'free'
    assert fits[M]["status"] == "fit" and fits[V16]["status"] == "fit" and fits[M]["r2"] > 0.9
    lk = cc.fit_from_logs(_boot_lines(x16_unit="lookups"), _cards())
    assert lk[V16]["sse"]["lookups"] < 0.2 * lk[V16]["sse"]["distinct"]                  # the sm70 card tracks lookups: the residual says so
    assert fits[M]["sse"]["distinct"] < 0.2 * fits[M]["sse"]["lookups"]                  # the Marlin card tracks distinct experts


def test_the_fit_is_written_in_the_tier_cost_store_protocol_and_read_back_as_class_costs():
    cards = _cards()
    fits = cc.fit_from_logs(_boot_lines(x16_unit="distinct"), cards)
    base_entry = {"host": {"fixed_us": 20.0, "per_expert_us": 2.0, "status": "fit", "n": 9}, "peer": {"fixed_us": 98.0, "per_expert_us": 6.1},
                  "cpu": {"fixed_us": 250.0, "per_expert_us": 78.0}, "rows": 48, "boot": "230v5m"}
    ent = cc.merge_into_entry(base_entry, fits, cards)
    assert ent["host"] == base_entry["host"] and ent["cpu"] == base_entry["cpu"]            # the other tiers untouched
    assert ent["peer_ref_class"] == M and ent["peer"]["fixed_us"] == fits[M]["fixed_us"]
    assert set(ent["peer_classes"]) == {V16} and ent["peer_class_of_tier"] == {"1": M, "2": M, "4": V16, "5": V4}   # the rejected x4 is not written
    got = cc._entry_class_costs(ent)
    assert got[M][:2] == (fits[M]["fixed_us"], fits[M]["per_expert_us"]) and V4 not in got and got[V16][3]["ok"]
    assert tc.Fit2.from_list(ent["peer"]["sums"]) is not None                                 # the sums carry like any tier-cost fit


def _base():
    return ls.BranchCosts(0.9, 5.65, 54.0, 0.0, 0.0, 0.0, "seed", 48)


def _store(tmp_path, key="k", boot="230v5m"):
    """A tier-cost store entry in part B's multi-class form (``peer`` = the 3080 class, ``peer_classes`` the V100s)."""
    cards = _cards()
    fits = cc.fit_from_logs(_boot_lines(x16_unit="distinct"), cards)
    ent = cc.merge_into_entry({"host": {"fixed_us": 20.0, "per_expert_us": 2.0}, "peer": {"fixed_us": 98.0, "per_expert_us": 6.1},
                               "cpu": {"fixed_us": 250.0, "per_expert_us": 78.0}, "rows": 48, "boot": boot, "t": 1.0}, fits, cards)
    assert tc.write_entry(key, ent, str(tmp_path / "tier-cost.json"))
    return fits


def test_the_source_order_is_explicit_then_gated_store_then_initial_then_seed(monkeypatch, tmp_path):
    cards = _cards()
    none = cc.class_costs_for(cards, _base(), key="k")
    assert none.reference == M and not none.measured and none.scales_ready
    assert none.by_class[M].kind == "seed" and none.by_class[M].source.startswith("seed")
    for v in (V16, V4):                                      # the V100 classes: the ROUNDCLOCK constants of the seed boot, in ONE unit
        c = none.by_class[v]
        assert c.kind == "initial" and c.unit == "lookups" and c.per_us == cc.SEED_PER_LOOKUP_US and "230v5m" in c.source
    # x16: (17.31 + 1.21) ms / 48 layers - 8.5 x 19.31 lookups = 221.7 us; x4: (9.31 + 3.99) / 48 - 8.5 x 1.86 = 261.3 us
    assert none.by_class[V16].fixed_us == pytest.approx(221.7, abs=0.2) and none.by_class[V4].fixed_us == pytest.approx(261.3, abs=0.2)
    fits = _store(tmp_path)                      # the store: M and V16 pass the per-DISTINCT gate, the flat x4 does not
    meas = cc.class_costs_for(cards, _base(), key="k")
    # formhp-classcost-lookup-1107 (230v7e): the per-DISTINCT class entry is NOT read any more (it priced the V100 below the 3080 at d <= 5): the plan takes the
    # per-lookup entry, else the named initial constant / the topology seed -- the same result with or without such a store entry
    assert not meas.measured and meas.by_class[M].kind == "seed" and meas.by_class[V16].kind == "initial" and meas.by_class[V16].unit == "lookups"
    assert "per-distinct store entry not read" in meas.by_class[V16].source and meas.by_class[V16].per_us == cc.SEED_PER_LOOKUP_US != fits[V16]["per_expert_us"]
    assert meas.by_class[V4].kind == "initial" and meas.by_class[V4].unit == "lookups"
    other = cc.class_costs_for(cards, _base(), key="other")                      # another key: no measurement
    assert not other.measured and other.by_class[M].kind == "seed"
    monkeypatch.setenv(cc.ENV_US, f"{V16}=50,7.5,lookups")                      # explicit beats the store, class by class
    ex = cc.class_costs_for(cards, _base(), key="k")
    c = ex.by_class[V16]
    assert (c.fixed_us, c.per_us, c.unit, c.kind) == (50.0, 7.5, "lookups", "explicit")
    assert ex.by_class[M].kind == "seed"
    with pytest.raises(ValueError):
        cc.parse_override("x16=1")


def _entry_with(sums_by_class):
    ent = {"host": {"fixed_us": 20.0, "per_expert_us": 2.0}, "peer": {"fixed_us": 98.0, "per_expert_us": 3.5, "n": 99}, "cpu": {"fixed_us": 1, "per_expert_us": 1},
           "rows": 48, "boot": "t", "peer_ref_class": M, "peer_classes": {}}
    for cls, (f, p, sums) in sums_by_class.items():
        ent["peer_classes"][cls] = {"fixed_us": f, "per_expert_us": p, "n": sums[0], "sums": sums, "status": "fit"}
    return ent


def _sums(rng, n, fixed, per, noise, dspan):
    f = tc.Fit2()
    for _ in range(n):
        d = rng.uniform(*dspan)
        f.add(1.0, d, fixed + per * d + rng.normal(0, noise))
    return f.to_list()


def test_a1_a_store_fit_without_a_shown_slope_or_spread_is_rejected_and_the_same_kernel_class_floors_the_rest(tmp_path):
    rng = np.random.default_rng(2)
    flat = _sums(rng, 400, 270.0, 0.0, 6.0, (3, 40))                       # the x4: a flat arrival, per ~ 0 (noise)
    good = _sums(rng, 400, 150.0, 9.0, 6.0, (3, 40))
    narrow = _sums(rng, 400, 150.0, 9.0, 6.0, (20.0, 20.5))                # no spread of the experts: fixed and per cannot be told apart
    q_flat, q_good, q_narrow = cc.fit_quality(flat), cc.fit_quality(good), cc.fit_quality(narrow)
    assert q_good["ok"] and not q_flat["ok"] and "slope" in q_flat["why"] and not q_narrow["ok"] and "spread" in q_narrow["why"]
    assert not cc.fit_quality(_sums(rng, 10, 150.0, 9.0, 1.0, (3, 40)))["ok"]       # n too small
    fx = {V16: (150.0, 9.0, good), V4: (270.0, 0.2, flat)}
    assert tc.write_entry("k", _entry_with(fx), str(tmp_path / "tier-cost.json"))
    c = cc.class_costs_for(_cards(), _base(), key="k")
    assert c.by_class[V16].kind == "initial" and c.by_class[V4].kind == "initial"                  # neither per-distinct entry is read now
    assert "not read" in c.by_class[V4].source
    assert c.by_class[V4].per_us > 0.2                                     # the free x4 does not come back


def test_a1_the_slow_link_class_never_costs_less_per_unit_than_the_same_kernel_on_the_fast_link(tmp_path):
    rng = np.random.default_rng(3)
    # BOTH pass the gate, but the x4's slope (3.0) is below the x16's (9.0): the floor raises it, the note names it
    by = {V16: cc.ClassCost(V16, 150.0, 9.0, "distinct", 400.0, "measured", "measured"), V4: cc.ClassCost(V4, 200.0, 3.0, "distinct", 400.0, "measured", "measured")}
    notes = cc.apply_floor(by)                                              # (the per-distinct STORE entry is not read any more: the floor is tested on the classes)
    assert by[V4].per_us == pytest.approx(by[V16].per_us) and by[V4].per_us > 3.0
    assert "floor: raised to " + V16 in by[V4].source and any(V4 in n for n in notes) and "floor:" in cc.ClassCosts(by, [V16, V4], V16, "t", notes=notes).describe()
    # an explicit value was set by hand and stays
    ex = cc.apply_floor({V16: cc.ClassCost(V16, 1, 9.0), V4: cc.ClassCost(V4, 1, 1.0, "distinct", 0.0, "x", "explicit")})
    assert ex == []
    # another unit: no comparison
    assert cc.apply_floor({V16: cc.ClassCost(V16, 1, 9.0, "distinct"), V4: cc.ClassCost(V4, 1, 1.0, "lookups")}) == []


def test_a1_the_offline_fit_marks_a_class_rejected_with_the_reason_and_writes_none_of_them():
    cards = _cards()
    lines = _boot_lines(x16_unit="distinct")
    fits = cc.fit_from_logs(lines, cards)
    assert fits[V4]["status"] == "rejected" and fits[V4]["why"].startswith("r2") and fits[M]["status"] == "fit"
    assert fits[M]["span"] > 0.1 and fits[M]["r2"] > 0.9 and fits[V16]["status"] == "fit"
    ent = cc.merge_into_entry({"peer": {"fixed_us": 1, "per_expert_us": 1}}, fits, cards)
    assert V4 not in (ent.get("peer_classes") or {}) and M == ent["peer_ref_class"]
    short = cc.fit_from_logs(_boot_lines(n_win=1), cards)                            # one window: n < 30 per class? (47 layers x seats)
    assert all(e["status"] in ("fit", "rejected") for e in short.values())


def test_a_pooled_store_entry_without_classes_is_no_measurement(tmp_path):
    """The store of before (no ``peer_ref_class``): no class evidence -- the seed, not a mis-read of the pooled ``peer``."""
    assert tc.write_entry("k", {"host": {"fixed_us": 1, "per_expert_us": 1}, "peer": {"fixed_us": 98.0, "per_expert_us": 6.1},
                                "cpu": {"fixed_us": 1, "per_expert_us": 1}, "rows": 48}, str(tmp_path / "tier-cost.json"))
    got = cc.class_costs_for(_cards(), _base(), key="k")
    assert not got.measured and got.by_class[M].kind == "seed" and got.by_class[V16].kind == got.by_class[V4].kind == "initial"


def test_seat_scales_are_the_branchcosts_form_and_the_planner_consumes_them():
    cards = _cards()
    costs = cc.ClassCosts({M: cc.ClassCost(M, 80.0, 4.0, "distinct", 9, "measured x", True), V16: cc.ClassCost(V16, 120.0, 9.0, "distinct", 9, "m", True),
                           V4: cc.ClassCost(V4, 260.0, 1.0, "lookups", 9, "m", True)},
                          [cc.class_name(c) for c in cards], M, "test")
    sc = costs.seat_scales()
    assert len(sc) == 4 and sc[0] == (1.0, 1.0) and sc[1] == (1.0, 1.0)
    assert sc[2] == (pytest.approx(2.25), pytest.approx(1.5))
    # another unit than the reference: NEITHER scale is formed (the fit's intercept depends on the unit): the seat keeps its TOPOLOGY scale
    # ((1, 1) would price a V100 like a 3080); without topology scales handed in the default is (1, 1)
    assert sc[3] == (1.0, 1.0)
    topo_sc = ((1.0, 1.0), (1.0, 1.0), (1.0, 20.45 / 11.1), (1.0, 20.45 / 3.3))
    withtopo = cc.ClassCosts(costs.by_class, costs.seat_class, M, "test", topo_scales=topo_sc)
    assert withtopo.seat_scales()[3] == pytest.approx((1.0, 20.45 / 3.3)) and withtopo.seat_scales()[2] == sc[2]   # same unit: the measured ratio
    assert "marlin/bf16 80+4/distinct" in costs.describe()
    base = ls.BranchCosts(0.9, 5.65, 54.0, 0.0, 80.0, 0.0, "seed", 48)
    topo_scales = ls.with_peer_cards(base, cards)                                   # the link-rate guess of before
    assert topo_scales.seat_scale[2] == pytest.approx((1.0, 20.45 / 11.1))
    mine = ls.with_peer_cards(base, cards, seat_scale=sc)                           # the measured classes replace it
    assert mine.seat_scale == sc and mine.seat_cold == topo_scales.seat_cold        # the cold seats (compact x4) are the topology's
    assert (mine.peer_us, mine.peer_fixed_us, mine.host_us) == (5.65, 80.0, 0.9)    # the reference costs are the base's
    assert ls.with_peer_cards(base, cards, seat_scale=None) == topo_scales          # None = byte for byte the topology form
    with pytest.raises(ls.LayerSlotError):
        ls.with_peer_cards(base, cards, seat_scale=sc[:3])
    same = ls.with_peer_cards(base, _cards()[:2], seat_scale=((1.0, 1.0), (1.0, 1.0)))
    assert same is base                                                             # identical classes: the very same object (the v2 plan)


def _rec(**kw):
    out = []
    r = cc.SeatHits((1, 2, 4, 5), layers=L, top_k=10, every=2, per_line=3, emit=out.append, **kw)
    r.side = False
    return r, out


def test_the_recorder_samples_every_nth_round_and_writes_one_line_per_window():
    rng = np.random.default_rng(5)
    tier = rng.integers(0, 6, size=(L, E))
    tier[tier == 3] = 0
    r, out = _rec()
    heat = np.zeros((L, E), np.int64)
    for l in range(L):                     # 48 rows x top-10 lookups per layer
        heat[l] = rng.multinomial(480, np.full(E, 1.0 / E))
    got = [r.on_rows(heat, tier) for _ in range(6)]
    assert [g is None for g in got] == [True, True, True, True, True, False]   # 3 samples (every 2nd) -> a line at the 6th call
    line = out[0]
    assert line.startswith("FORMHP-SEAT-HITS rank=0 samples=3 every=2 rows_med=48.0 seats=4 tiers=1,2,4,5")
    d, k = cc.touched_by_seat(heat, tier, (1, 2, 4, 5))
    parsed = cc.parse_seat_hits("[2026-11-07 08:00:00 TP0] " + line)
    assert np.allclose(np.asarray(parsed["distinct"]).T, d, atol=0.01) and np.allclose(np.asarray(parsed["lookups"]).T, k, atol=0.01)
    assert "host_distinct_med=" in line and "seat_sum_lookups=" in line
    assert r.lines == 1 and r.window() is None                                # the window is emptied (disjoint windows)


def test_the_effect_compares_the_modelled_slowest_seat_with_the_host(monkeypatch):
    cards = _cards()
    costs = cc.class_costs_for(cards, _base(), key="")
    seen = []
    monkeypatch.setattr(fe, "observe", lambda name, v, key="metric": seen.append((name, key, float(v))))
    rng = np.random.default_rng(6)
    tier = rng.integers(0, 6, size=(L, E))
    tier[tier == 3] = 0
    heat = rng.multinomial(480, np.full(E, 1.0 / E), size=L)
    r, _out = _rec(costs=costs, host_costs=(0.0, 0.9))
    for _ in range(6):
        r.on_rows(heat, tier)
    names = {(n, k) for n, k, _v in seen}
    assert ("class-balance", "metric") in names and ("class-balance", "host_model_ms") in names
    assert all(("class-balance", f"seat{j}_model_ms") in names for j in range(4))
    w = {k: v for n, k, v in seen}
    assert w["metric"] == pytest.approx(max(w[f"seat{j}_model_ms"] for j in range(4)) - w["host_model_ms"])


def test_the_instrument_is_absent_without_external_cards_mutant_no_line_is_red(monkeypatch, caplog):
    """attach_seat_hits: a boot WITH external cards attaches the recorder and logs its ON line; the three-card form attaches nothing."""
    import types

    from flliper.srt import formhp_construct as fc

    monkeypatch.setenv(topo.PEER_CARDS_ENV, CARDS_TXT)
    obs = types.SimpleNamespace(seat_hits=None)
    boot3 = types.SimpleNamespace(inputs=types.SimpleNamespace(external_cards=0, budgets_mib=(1, 2, 3)))
    assert fc.attach_seat_hits(obs, boot3) is None and obs.seat_hits is None
    ins = types.SimpleNamespace(external_cards=2, budgets_mib=(32607, 20480, 20480, 14500, 14500), model_dir="", top_k=10, hidden_size=2560)
    boot5 = types.SimpleNamespace(inputs=ins, layer_plan=None, num_layers=L)
    with caplog.at_level("INFO"):
        rec = fc.attach_seat_hits(obs, boot5)
    assert rec is obs.seat_hits and rec.tiers == (1, 2, 4, 5)
    assert any("FORMHP-SEAT-HITS ON" in r.getMessage() for r in caplog.records)
    monkeypatch.setenv(cc.ENV_HITS, "0")
    obs2 = types.SimpleNamespace(seat_hits=None)
    assert fc.attach_seat_hits(obs2, boot5) is None and obs2.seat_hits is None   # 0 = off, named


def test_both_observer_sites_attach_the_recorder_and_the_drain_feeds_it_source_pin():
    """The wiring is a name pin like the door_rows one: every ``rt.observe = ExecutorObserver(executor, ...)`` of formhp_construct is followed
    by ``attach_seat_hits`` and ``counts_all`` hands the matrix to ``seat_hits.on_rows`` -- a path without them writes no FORMHP-SEAT-HITS."""
    import inspect

    from flliper.srt import formhp_construct as fc

    src = inspect.getsource(fc)
    sites = [i for i in range(len(src)) if src.startswith("rt.observe = ExecutorObserver(executor,", i)]
    assert len(sites) == 2
    for i in sites:
        assert "attach_seat_hits(rt.observe, boot)" in src[i: src.index("\n", src.index("\n", i) + 1) + 1]
    body = inspect.getsource(fc.ExecutorObserver.counts_all)
    # (nemochonk-1222: a take over several rounds is no sample of one -- the matrix only when it is one round, test_formhp_take_rounds_1222)
    assert "seat_hits" in body and "sh.on_rows(mn if one_round else None, tables.tier_of, rnd)" in body
    assert "self.seat_hits = None" in inspect.getsource(fc.ExecutorObserver.__init__)
