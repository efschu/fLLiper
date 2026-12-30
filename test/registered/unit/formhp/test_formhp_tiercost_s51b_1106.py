# SPDX-License-Identifier: Apache-2.0
"""§51b (review s35): H1 -- a uniform shift >= OUTLIER_X rejected 100 % of a boot's points
against the stored model, entry() went on writing the old numbers as "fit", for good across boots (the §25 step 226 -> 36 could never have
landed); M1 -- the evidence bound counted the carry, so a 4-line boot replaced; M2 -- CARRY_LINES 64 < a long boot's 292 lines.
Now: an escape door per boot and tier (>= REGIME_SHARE of >= MIN_LINES lines rejected -> the boot's unfiltered points, status regime_change),
the gate judges against this boot's own accepted points, the bound counts only those, a stored entry of another code revision carries
nothing, CARRY_LINES 256."""

import time

import numpy as np
import pytest

from flliper.srt import formhp_tier_cost as tc


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("MIN_LINES", "HALF_LIFE_H", "CARRY_LINES", "OUTLIER_X", "REGIME_SHARE"):
        monkeypatch.delenv(f"FLLIPER_FORMHP_TIER_COST_{k}", raising=False)
    monkeypatch.delenv("FLLIPER_REV", raising=False)
    monkeypatch.delenv("REV_NF", raising=False)
    yield


def _sums(a, b, n, rng):
    f = tc.Fit2()
    for _ in range(n):
        d = float(rng.uniform(5, 40))
        f.add(1.0, d, a + b * d)
    return f.to_list()


def _prev(a=40.0, b=2.0, n=64, rev=None, rng=None):
    rng = rng or np.random.default_rng(7)
    e = {"fixed_us": a, "per_expert_us": b, "status": "fit", "n": n, "sums": _sums(a, b, n, rng)}
    out = {"host": dict(e), "peer": dict(e, sums=_sums(a, b, n * 4, rng)), "cpu": dict(e, sums=_sums(a, b, n * 4, rng)), "rows": 8,
           "t": time.time()}
    if rev is not None:
        out["rev"] = rev
    return out


def _rec(prev, L=4):
    return tc.TierCostRecorder("k", layers=L, top_k=1, max_decode_rows=8, every=1, previous=prev, path="/nonexistent/tc.json")


def _host_lines(rec, a, b, n, rng):
    for _ in range(n):
        d = float(rng.uniform(5, 40))
        rec._add("host", 1.0, d, a + b * d, rec._model("host"), tc.outlier_x())
        rec._regime_check("host")


def test_a_uniform_4x_shift_changes_the_regime_instead_of_freezing():
    rng = np.random.default_rng(1)
    rec = _rec(_prev())
    _host_lines(rec, 160.0, 8.0, 30, rng)                              # the review's scenario: y = 4 (40 + 2 d) over 30 lines
    assert rec.regime["host"] and rec.carried["host"] == 0.0
    assert rec.rejected["host"] == 8                                   # the first 8 lines against the old model, then judged by the new
    ent = rec.entry()
    assert ent["host"]["status"] == "regime_change"
    assert ent["host"]["fixed_us"] == pytest.approx(160.0, rel=1e-3) and ent["host"]["per_expert_us"] == pytest.approx(8.0, rel=1e-3)
    assert ent["host"]["n"] == pytest.approx(30.0)                     # all 30 points, none of the old regime's carry


def test_before_the_door_the_same_boot_froze_the_model():
    rng = np.random.default_rng(1)
    rec = _rec(_prev())
    for _ in range(30):
        d = float(rng.uniform(5, 40))
        rec._add("host", 1.0, d, 160.0 + 8.0 * d, rec._model("host"), tc.outlier_x())   # no door: every point rejected
    assert rec.rejected["host"] == 30 and rec.fresh["host"].n == 0
    assert rec.entry() is None                                         # nothing to write: the store keeps the old numbers for good


def test_a_contended_minute_is_no_regime_change():
    rng = np.random.default_rng(2)
    rec = _rec(_prev())
    _host_lines(rec, 40.0, 2.0, 20, rng)
    for _ in range(3):
        rec._add("host", 1.0, 10.0, 37_000.0 / 48, rec._model("host"), tc.outlier_x())
        rec._regime_check("host")
    assert not rec.regime["host"] and rec.rejected["host"] == 3
    assert rec.entry()["host"]["status"] == "fit"


def test_the_gate_judges_against_the_boots_own_points_and_the_bound_counts_only_them():
    rng = np.random.default_rng(3)
    rec = _rec(_prev())
    assert rec.carried["host"] == pytest.approx(64.0, rel=1e-3) and not rec._enough("host")   # M1: the carry does not open the bound
    _host_lines(rec, 90.0, 4.5, 8, rng)                                # a 2.25x shift: accepted against the old model
    assert rec._enough("host") and rec.rejected["host"] == 0
    a, b = rec._model("host")
    assert a == pytest.approx(90.0, rel=1e-3) and b == pytest.approx(4.5, rel=1e-3)           # the fresh fit, not the carry-mixed one
    mixed = rec.fits["host"].solve()
    assert mixed[0] < 70.0                                             # what the gate judged against before (64 old + 8 new lines)


def test_another_code_revision_carries_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_REV", "bbbb")
    rec = _rec(_prev(rev="aaaa"))
    assert rec.carried["host"] == 0.0 and rec.carry_reset == "rev aaaa->bbbb"
    rec = _rec(_prev(rev="bbbb"))
    assert rec.carried["host"] == pytest.approx(64.0, rel=1e-3) and rec.carry_reset is None
    rec = _rec(_prev())                                                # an entry without a revision (before §51b): carried
    assert rec.carried["host"] == pytest.approx(64.0, rel=1e-3)
    _host_lines(rec, 40.0, 2.0, 8, np.random.default_rng(4))
    assert rec.entry()["rev"] == "bbbb"


def test_the_carry_cap_default_is_256_lines():
    assert tc.carry_lines() == 256.0 and tc.regime_share() == pytest.approx(0.9)
    rec = _rec(_prev(n=400))
    assert rec.carried["host"] == pytest.approx(256.0, rel=1e-6)
