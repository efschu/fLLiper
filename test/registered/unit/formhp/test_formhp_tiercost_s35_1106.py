# SPDX-License-Identifier: Apache-2.0
"""§35 FORMHP-TIER-COST evidence / age / outliers (230dn: the next boot's layer slots were priced with the last write of a 4-line boot --
host [92..140] -> [60..153], bs1 19.0 -> 23.1 ms)."""

import time
import types

import numpy as np
import pytest

from flliper.srt import formhp_tier_cost as tc


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("MIN_LINES", "HALF_LIFE_H", "CARRY_LINES", "OUTLIER_X"):
        monkeypatch.delenv(f"FLLIPER_FORMHP_TIER_COST_{k}", raising=False)
    yield


# -- §35 ------------------------------------------------------------------------------------------------------------------------------
def _rec(prev=None, L=4, path="/nonexistent/tc.json"):
    return tc.TierCostRecorder("k", layers=L, top_k=1, max_decode_rows=8, every=1, previous=prev, path=path)


def _prev(host=(35.6, 4.05), peer=(80.0, 7.0), cpu=(93.5, 23.9), t=None, sums=None):
    def e(ab, k):
        d = {"fixed_us": ab[0], "per_expert_us": ab[1], "status": "fit", "n": 48}
        if sums is not None:
            d["sums"] = sums[k]
        return d

    out = {"host": e(host, "host"), "peer": e(peer, "peer"), "cpu": e(cpu, "cpu"), "rows": 8}
    if t is not None:
        out["t"] = t
    return out


def _sums(a, b, n, rng, noise=0.0):
    f = tc.Fit2()
    for _ in range(n):
        d = float(rng.uniform(5, 40))
        f.add(1.0, d, a + b * d + rng.normal(0, noise))
    return f.to_list()


def test_a_short_boot_does_not_replace_the_stored_numbers():
    rec = _rec(_prev())
    for d, y in ((9.0, 80.0), (12.0, 95.0), (30.0, 200.0), (7.0, 60.0)):   # 4 host lines of another operating point
        rec.fits["host"].add(1.0, d, y)
    ent = rec.entry()
    assert ent["host"]["status"] == "kept" and ent["host"]["fixed_us"] == 35.6 and ent["host"]["per_expert_us"] == 4.05
    assert ent["host"]["sums"][0] == 4                                  # the points stay for the next boot


def test_the_stored_sums_carry_into_the_next_boot_weighted_by_age():
    rng = np.random.default_rng(3)
    sums = {t: _sums(a, b, 64 if t == "host" else 64 * 4, rng, 0.5) for t, (a, b) in
            {"host": (35.0, 4.0), "peer": (80.0, 7.0), "cpu": (90.0, 24.0)}.items()}
    rec = _rec(_prev(t=time.time(), sums=sums))
    assert rec.carry_w == pytest.approx(1.0, abs=1e-3) and rec.carried["host"] == pytest.approx(64, rel=1e-3)
    for d, y in ((9.0, 300.0), (12.0, 320.0), (30.0, 340.0), (7.0, 310.0)):  # a short noisy boot (no model gate: OUTLIER_X off below)
        rec._add("host", 1.0, d, y, None, 0.0)
    ent = rec.entry()
    fresh = tc.Fit2()
    for d, y in ((9.0, 300.0), (12.0, 320.0), (30.0, 340.0), (7.0, 310.0)):
        fresh.add(1.0, d, y)
    alone = fresh.solve()                                               # what the old rule handed on: the short boot alone
    assert alone[0] > 250.0
    # §51b (review s35 M1): 4 own lines < MIN_LINES -- the carry no longer opens the evidence bound; the points still ride on in the sums
    assert ent["host"]["status"] == "kept" and ent["host"]["fixed_us"] == 35.6 and ent["host"]["sums"][0] == pytest.approx(68, rel=1e-3)
    for d, y in ((10.0, 305.0), (14.0, 322.0), (25.0, 335.0), (8.0, 312.0)):  # 8 own lines: the fit replaces, weighted by the carry
        rec._add("host", 1.0, d, y, None, 0.0)
    ent = rec.entry()
    assert ent["host"]["status"] == "fit" and ent["host"]["fixed_us"] < 0.4 * alone[0]    # the store's 64 lines outweigh 8 new ones
    old = _rec(_prev(t=time.time() - 10 * 12 * 3600, sums=sums))        # ten half-lives old: ~0.1 % weight
    assert old.carry_w == pytest.approx(2 ** -10, rel=1e-3) and old.carried["host"] < 0.1


def test_the_carry_is_capped_at_carry_lines(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_TIER_COST_CARRY_LINES", "10")
    rng = np.random.default_rng(4)
    sums = {t: _sums(10.0, 2.0, 500, rng) for t in ("host", "peer", "cpu")}
    rec = _rec(_prev(t=time.time(), sums=sums), L=4)
    assert rec.carried["host"] == pytest.approx(10.0, rel=1e-6) and rec.carried["cpu"] == pytest.approx(40.0, rel=1e-6)
    ab = rec.fits["host"].solve()
    assert ab[0] == pytest.approx(10.0, rel=0.05) and ab[1] == pytest.approx(2.0, rel=0.05)   # scaled, not distorted


def test_a_contended_point_is_left_out_and_counted():
    rec = _rec(_prev())
    model = rec._model("host")
    assert model == (35.6, 4.05)                                        # no evidence yet: the stored numbers judge
    rec._add("host", 1.0, 10.0, 37_000.0 / 48, model, 3.0)             # 06:15-06:17: host_tier 37 ms per window
    rec._add("host", 1.0, 10.0, 80.0, model, 3.0)
    assert rec.rejected["host"] == 1 and rec.fits["host"].n == 1


def test_on_clock_gates_peer_cpu_points_per_layer_and_needs_valid_host_windows():
    L = 2
    rec = _rec(_prev(), L=L)
    tier = np.array([0, 0, 1, 2, 3, 3, 3, 3])
    for l in range(L):
        rec.on_row(l, np.ones(8), tier)
    rec.on_clock([[100e3, 100e3]] * 4, [[200e3, 50_000e3]] * 4, [0.0, 0.0, 0.0, 5e6])   # cpu layer 1 contended, 3 of 4 host windows unstamped
    assert rec.rejected["cpu"] == 1 and rec.fits["cpu"].n == 1
    assert rec.host_invalid == 1 and rec.fits["host"].n == 0


def test_entry_writes_the_sums_and_the_publish_line_names_carried_and_rejected(tmp_path):
    lines = []
    rec = tc.TierCostRecorder("k", layers=2, top_k=1, max_decode_rows=8, every=1, previous=_prev(), path=str(tmp_path / "s.json"),
                              emit=lines.append)
    rng = np.random.default_rng(1)
    for _ in range(16):
        d = float(rng.uniform(1, 9))
        rec._add("cpu", 1.0, d, 90 + 24 * d, None, 0.0)
    line = rec.publish()
    ent = tc.lookup("k", str(tmp_path / "s.json"))
    assert ent["cpu"]["status"] == "fit" and len(ent["cpu"]["sums"]) == 7 and ent["host"]["status"] == "kept"
    assert "fresh=16 carried=0 rejected=0/16" in line and "host_invalid=0" in line and "carry_reset=-" in line


def test_plan_line_names_the_costs_and_the_layer_slot_span():
    from flliper.srt.formhp_layer_slots import BranchCosts

    lp = types.SimpleNamespace(costs=BranchCosts(4.05, 7.0, 23.9, 35.6, 80.0, 93.5, "measured: store", 8),
                               counts={0: np.array([92, 140, 120]), 3: np.array([10, 30, 20])})
    s = tc.plan_line(lp, _rec(_prev()))
    assert s.startswith(f"{tc.MARK}-PLAN costs=host 35.6+4.05/expert") and "host [92..140] cpu [10..30]" in s and "weight=0.000" in s
