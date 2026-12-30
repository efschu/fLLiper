"""qwen-uebertrag-1223 (q15): a short boot does not take away what a long one measured of the cards' costs.

Device, 23.12.2026: the Qwen's cost store of 19.12. (host 45.4 us + 0.2926 us an expert, 266 lines) went through ONE boot of 11 minutes (4ced88539f). The numbers stayed ("kept"), their evidence
did not: the sums aged by four days (x0.003) plus 5 new lines = 5.85 lines. The next plan (2639e5248a) read "tier host has no measured slope (45.4+0.2926/expert, n=5.85 ...)" and
laid 109..110 experts on every layer of the 5090 instead of 77..138.

  * a tier kept for want of own lines keeps the sums its numbers were measured with, and the time they were measured;
  * they still age: a boot with enough lines of its own replaces them, however many short boots lay between;
  * a tier whose own sums grew beyond the stored ones takes the larger evidence, as before;
  * counter-check: the aged sums alone fail the plan's own slope test.
"""

from __future__ import annotations

import time

import pytest

from flliper.srt import formhp_tier_cost as tc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-test-cpu")

LAYERS = 48
FOUR_DAYS = 1798031538 - 1797672992          # between the two writes of that store
HOST = {"fixed_us": 45.399, "per_expert_us": 0.2926, "status": "fit", "n": 266.0, "carried": 256.0, "rejected": 0,
        "sums": [266.0, 264.649103, 11903.200543, 587811.801771, 15497.531248, 712380.286043, 982220.054417]}
PEER = {"fixed_us": 65.447, "per_expert_us": 0.5545, "status": "fit", "n": 12766.0, "carried": 12288.0, "rejected": 2,
        "sums": [12766.0, 12752.187946, 284903.3932, 7984234.94889, 992556.117449, 23072914.160149, 86420655.91613]}
CPU = {"fixed_us": 118.351, "per_expert_us": 64.516, "status": "fit", "n": 12768.0, "carried": 12288.0, "rejected": 0,
       "sums": [12768.0, 251.284791, 1304.785674, 12245.588683, 113919.317112, 944458.64331, 242574557.497694]}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("MIN_LINES", "HALF_LIFE_H", "CARRY_LINES", "OUTLIER_X"):
        monkeypatch.delenv(f"FLLIPER_FORMHP_TIER_COST_{k}", raising=False)


def _store(t):
    return {"host": dict(HOST), "peer": dict(PEER), "cpu": dict(CPU), "rows": 24, "t": int(t)}


def _boot(prev, lines):
    """One boot over the store ``prev`` with ``lines`` measured lines (the costs of the device: 45 us + 0.29 an expert)."""
    rec = tc.TierCostRecorder("k", layers=LAYERS, top_k=10, max_decode_rows=64, every=1, previous=prev, path="/nonexistent/tc.json")
    for i in range(lines):
        d = 20.0 + 7.0 * (i % 9)
        rec._add("host", 1.0, d, 45.0 + 0.29 * d, None, 0.0)
        for layer in range(LAYERS):
            dp = 5.0 + (i + layer) % 23
            rec._add("peer", 1.0, dp, 65.0 + 0.55 * dp, None, 0.0)
    return rec, rec.entry()


def test_the_plan_after_a_short_boot_reads_the_same_measured_slopes():
    now = time.time()
    good = _store(now - FOUR_DAYS)
    assert tc.card_tiers_without_slope(good, LAYERS) == {}
    rec, ent = _boot(good, 5)
    assert rec.carry_w < 0.01                                                         # the recorder's own fits start from the aged sums, as before
    assert ent["host"]["status"] == ent["peer"]["status"] == "kept" and tc.card_tiers_without_slope(ent, LAYERS) == {}
    assert ent["host"]["sums"] == HOST["sums"] and ent["host"]["n"] == 266.0 and ent["peer"]["sums"] == PEER["sums"]
    assert ent["host"]["t_sums"] == good["t"] and ent["t"] >= int(now)
    ent2 = _boot(dict(ent, t=int(now)), 3)[1]                                         # ... and after a second one
    assert ent2["host"]["sums"] == HOST["sums"] and ent2["host"]["t_sums"] == good["t"] and tc.card_tiers_without_slope(ent2, LAYERS) == {}


def test_kept_evidence_ages_from_its_measurement_so_a_long_boot_still_replaces_it():
    now = time.time()
    ent = _boot(_store(now - FOUR_DAYS), 5)[1]                                        # written now, measured four days ago
    rec, long = _boot(dict(ent, t=int(now)), 40)
    assert rec.carried["host"] < 2.0                                                  # 266 lines x 0.003, not 256: the last write does not make them young
    assert long["host"]["status"] == "fit" and "t_sums" not in long["host"] and long["host"]["n"] == pytest.approx(41, abs=1.0)


def test_a_tier_whose_own_sums_outgrow_the_stored_ones_takes_the_larger_evidence():
    now = time.time()
    small = _store(now)
    small["host"].update(n=4.0, sums=[4.0, 4.0, 180.0, 9000.0, 235.0, 10900.0, 14000.0])
    ent = _boot(small, 5)[1]
    assert ent["host"]["status"] == "kept" and ent["host"]["n"] == pytest.approx(9.0, rel=1e-3) and "t_sums" not in ent["host"]


def test_a_fit_that_says_nothing_about_the_slope_does_not_replace_one_that_does():
    """Boot 2639e5248a: enough lines of its own (9.7), but peer 83.56+1.22 with a standard error of 0.81."""
    now = time.time()
    good = _store(now - FOUR_DAYS)
    rec = tc.TierCostRecorder("k", layers=LAYERS, top_k=10, max_decode_rows=64, every=1, previous=good, path="/nonexistent/tc.json")
    for i in range(12):
        for layer in range(LAYERS):
            rec._add("peer", 1.0, 6.0 + (layer % 3), 84.0 + 25.0 * (1 if (i * 7 + layer * 5) % 11 > 5 else -1), None, 0.0)      # bs1 load: few experts a layer, a wide scatter
        rec._add("host", 1.0, 20.0 + 9.0 * (i % 9), 45.0 + 0.30 * (20.0 + 9.0 * (i % 9)), None, 0.0)
    ab = rec.fits["peer"].solve()
    assert rec._enough("peer") and tc.slope_unmeasured({"fixed_us": ab[0], "per_expert_us": ab[1], "n": rec.fits["peer"].n, "sums": rec.fits["peer"].to_list()}, float(LAYERS)) != ""
    ent = rec.entry()
    assert ent["peer"]["status"] == "kept" and ent["peer"]["per_expert_us"] == 0.5545 and ent["peer"]["sums"] == PEER["sums"] and tc.card_tiers_without_slope(ent, LAYERS) == {}
    assert ent["host"]["status"] == "fit" and ent["host"]["per_expert_us"] == pytest.approx(0.30, rel=0.05)      # the tier that did measure its slope moves on
    rec.regime["peer"] = True                                                        # nearly every point rejected by the stored model: that one is wrong now
    assert rec.entry()["peer"]["status"] == "regime_change"


def test_counter_check_the_aged_sums_alone_fail_the_plans_slope_test():
    rec, ent = _boot(_store(time.time() - FOUR_DAYS), 5)
    noisy = tc.Fit2.from_list(HOST["sums"], rec.carry_w)
    for d, y in ((22.0, 71.0), (34.0, 38.0), (51.0, 80.0), (43.0, 44.0), (29.0, 66.0)):    # five lines of a live server scatter by tens of us
        noisy.add(1.0, d, y)
    before = dict(ent, host=dict(ent["host"], n=noisy.n, sums=noisy.to_list()))
    assert "no" not in tc.card_tiers_without_slope(ent, LAYERS) and "not told apart from zero" in tc.card_tiers_without_slope(before, LAYERS)["host"]
