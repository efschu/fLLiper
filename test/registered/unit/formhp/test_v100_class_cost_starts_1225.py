# SPDX-License-Identifier: Apache-2.0
"""v100-1225 (FLLIPER_FORMHP_CLASS_COST_STARTS, formhp_tier_cost.slope_of_starts): what a lookup costs on a class of partner cards is the mean over the starts in the store, weighted by their errors; a start with
a poor fit no longer writes its own over a good one. CPU only."""
from __future__ import annotations

import json
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_class_cost as cc  # noqa: E402
from flliper.srt import formhp_tier_cost as tc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

from test_formhp_classcost_lookup_1107 import CARDS, M, X4, X16, _drive_lk  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

#: a V100 on the wide link in thirteen starts of one model: us a lookup and its error as the starts wrote them
SERIES = [(0.0, 1.1943), (1.36, 6.3027), (2.46, 3.2115), (0.0, 0.4603), (1.92, 2.6443), (11.74, 16.3156), (0.0, 5.1592), (2.08, 4.4369), (30.69, 7.7271), (0.16, 3.6217), (6.33, 11.9193), (27.63, 28.5113),
          (13.37, 28.3662)]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(tc, "LK_STRIDE", 1)      # a line of the test holds one round
    for k in ("FLLIPER_FORMHP_CLASS_COST_STARTS", "FLLIPER_REV", "REV_NF", "FLLIPER_FORMHP_CLASS_COST_US"):
        monkeypatch.delenv(k, raising=False)


def _fit(us, se, lines=16.0, boot="b", t=0.0, **kw):
    return {"free_us": us, "se_us": se, "lines": lines, "boot": boot, "t": t, "status": "fit", "rev": "", **kw}


def _start(seed, previous=None, lines=14, boot="", noise=1.0):
    """One start of a server: a recorder of the real class over the lines of :func:`_drive_lk`; the legs' noise made larger by ``noise``."""
    rec = tc.TierCostRecorder("k", layers=6, top_k=1, max_decode_rows=200, every=1, previous=previous, path="/nonexistent/tc.json", boot=boot or f"start{seed}", peer_classes=tc.peer_classes_of(CARDS))
    rng = np.random.default_rng(seed)
    if noise != 1.0:
        real = rng
        rng = types.SimpleNamespace(integers=real.integers, normal=lambda mu, sd: real.normal(mu, sd * noise))
    return _drive_lk(rec, rng, lines=lines)


def _stored(rec):
    """What the next start reads: the entry through JSON, as the file has it."""
    return json.loads(json.dumps(rec.entry()))


def test_a_poor_start_hardly_moves_the_mean_and_thirteen_of_them_do_not_let_it_wander():
    got = [tc.slope_of_starts([_fit(b, se) for b, se in SERIES[:k]]) for k in range(1, len(SERIES) + 1)]
    assert max(b for b, _ in SERIES) > 30 and max(g["us"] for g in got) < 0.5, "a start's own went up to 30.7"
    before, after = got[7], got[8]
    assert abs(after["us"] - before["us"]) < 0.12, "30.7 +- 7.7 against a mean known to 0.4"
    assert after["se_us"] > before["se_us"], "a start that does not fit the others makes the mean less sure, not surer"
    assert got[-1]["starts"] == 13 and got[-1]["df"] == 13 * 14 and got[-1]["lines"] == 13 * 16


def test_two_starts_that_agree_make_the_error_smaller_and_equal_ones_count_the_same():
    s = tc.slope_of_starts([_fit(2.0, 1.0), _fit(3.0, 1.0)])
    assert s["us"] == pytest.approx(2.5) and s["se_us"] == pytest.approx(2 ** -0.5)
    far = tc.slope_of_starts([_fit(0.0, 1.0), _fit(6.0, 1.0)])
    assert far["us"] == pytest.approx(3.0) and far["se_us"] == pytest.approx(3.0), "each three errors away from the mean"
    assert tc.slope_of_starts([]) is None
    assert tc.slope_of_starts([_fit(-2.0, 1.0), _fit(1.0, 1.0)])["us"] == pytest.approx(-0.5), "not cut off at zero before the mean"


def test_the_starts_agree_on_the_slope_better_and_better_and_each_keeps_its_own_fixed_part():
    own, mean, prev = {c: [] for c in (X16, X4)}, {c: [] for c in (X16, X4)}, None
    for k in range(8):
        rec = _start(k, prev, lines=8, noise=9.0)
        for c in own:
            f = rec._lk_cache[c]
            own[c].append((f.get("own") or f)["per_lookup_us"])
            mean[c].append(f["per_lookup_us"])
        prev = _stored(rec)
    for c, true in ((X16, 6.0), (X4, 14.0)):
        assert np.std(mean[c][3:]) < 0.5 * np.std(own[c]), (c, own[c], mean[c])
        assert abs(mean[c][-1] - true) < np.std(own[c]), (c, mean[c][-1], own[c])
        assert prev["lookup_classes"][c]["starts"] == 8 and len(prev["lookup_seen"][c]) == 8
        assert [e["boot"] for e in prev["lookup_seen"][c]] == [f"start{k}" for k in range(8)]


def test_a_start_whose_slope_came_out_below_zero_goes_into_the_mean_as_it_is(monkeypatch):
    """Of a cost near zero every second start measures less than nothing. Its own cost is cut off at zero; a mean of cut-off values would never come down to the truth."""
    import test_formhp_classcost_lookup_1107 as lookup

    monkeypatch.setitem(lookup.TRUE, X4, (150.0, 0.0))
    prev, own = None, []
    for k in range(8):
        rec = _start(k, prev, lines=8, noise=9.0)
        f = rec._lk_cache[X4]
        own.append(((f.get("own") or f)["per_lookup_us"], f["free_us"]))
        prev = _stored(rec)
    below = [(cut, free) for cut, free in own if free < 0.0]
    assert 2 <= len(below) <= 6 and all(cut == 0.0 for cut, _free in below), own
    assert [e["free_us"] for e in prev["lookup_seen"][X4]] == pytest.approx([free for _cut, free in own], abs=1e-3)
    assert prev["lookup_classes"][X4]["per_lookup_us"] < 0.5 * np.mean([cut for cut, _free in own]), own


def test_the_fixed_part_is_what_this_starts_points_give_at_the_held_slope():
    rec = _start(1, None, lines=14)
    w = rec.lk[X16]
    f = w.fit()
    assert w.level(f["per_lookup_us"]) == pytest.approx(f["fixed_us"], abs=0.05), "held at its own slope the fixed part is its own"
    x = np.concatenate([k[1] for k in w.chunks])
    higher = w.level(f["per_lookup_us"] - 2.0)
    assert higher == pytest.approx(f["fixed_us"] + 2.0 * x.mean(), rel=0.03), "less a lookup, more ahead of them: the time at this start's load stays"
    assert tc.LkWindow().level(1.0) is None


def test_a_mean_of_another_slope_keeps_the_time_this_start_saw():
    rec = _start(1, None, lines=14)
    prev = _stored(rec)
    prev["lookup_seen"][X16] = [_fit(12.0, 0.01, boot="long ago", t=1.0)]
    now = _start(2, prev, lines=14)
    f, x = now._lk_cache[X16], np.concatenate([k[1] for k in now.lk[X16].chunks]).mean()
    assert f["per_lookup_us"] == pytest.approx(12.0, abs=0.1) and f["own"]["per_lookup_us"] == pytest.approx(6.0, abs=1.5)
    assert f["fixed_us"] + f["per_lookup_us"] * x == pytest.approx(f["own"]["fixed_us"] + f["own"]["per_lookup_us"] * x, rel=0.04)


def test_the_same_start_counts_once_however_often_it_writes():
    prev = _stored(_start(1))
    rec = _start(2, prev, lines=14, boot="two")
    one = _stored(rec)
    _drive_lk(rec, np.random.default_rng(5), lines=8)
    two = _stored(rec)
    for e in (one, two):
        assert [x["boot"] for x in e["lookup_seen"][X16]] == ["start1", "two"] and e["lookup_classes"][X16]["starts"] == 2
    again = _start(3, two, lines=14, boot="two")
    assert [x["boot"] for x in _stored(again)["lookup_seen"][X16]] == ["start1", "two"], "a start that reads what it wrote itself does not take it for another one"


def test_a_short_start_hands_the_fits_on_and_leaves_the_stored_cost():
    prev = _stored(_start(2, _stored(_start(1))))
    short = _start(3, prev, lines=3)
    e = _stored(short)
    assert e["lookup_classes"][X16]["status"] == "kept" and e["lookup_classes"][X16]["per_lookup_us"] == prev["lookup_classes"][X16]["per_lookup_us"]
    assert e["lookup_seen"] == prev["lookup_seen"], "three lines are no fit"


def test_a_store_of_before_gives_what_is_left_in_it_once():
    e = {"boot": "late", "t": 300, "lookup_classes": {X16: {"fixed_us": 82.5, "per_lookup_us": 4.652, "se_us": 15.7, "lines": 9.0, "status": "fit"},
                                                     X4: {"fixed_us": 85.2, "per_lookup_us": 5.1, "se_us": 15.4, "lines": 16.0, "status": "kept", "was": "fit"},
                                                     M: {"fixed_us": 0.0, "per_lookup_us": 9.0, "se_us": None, "lines": 16.0, "status": "upper"}},
         "by_rows": {"4": {"lookup_classes": {X16: {"fixed_us": 117.1, "per_lookup_us": 1.36, "se_us": 39.8, "lines": 16.0, "status": "fit", "boot": "early", "t": 100},
                                              X4: {"fixed_us": 85.2, "per_lookup_us": 5.1, "se_us": 15.4, "lines": 16.0, "status": "fit", "boot": "early", "t": 100}}},
                     "8": {"lookup_classes": {X16: {"fixed_us": 82.5, "per_lookup_us": 4.652, "se_us": 15.7, "lines": 9.0, "status": "fit", "boot": "late", "t": 300}}}}}
    assert [(f["boot"], f["free_us"]) for f in tc.fits_of_starts(e, X16)] == [("early", 1.36), ("late", 4.652)]
    assert [(f["boot"], f["free_us"]) for f in tc.fits_of_starts(e, X4)] == [("early", 5.1)], "a kept entry is the early start's fit, not one more"
    assert tc.fits_of_starts(e, M) == [], "a bound is no fit"
    assert tc.fits_of_starts(None, X16) == [] and tc.fits_of_starts({}, X16) == []
    for lines, why in ((6.0, "too few lines"), (16.0, "enough of them, but the fit did not reach its optimum")):
        young = {"boot": "x", "t": 1, "lookup_classes": {X16: {"per_lookup_us": 1.0, "se_us": 1.0, "lines": lines, "status": "young", "converged": False}}}
        assert tc.fits_of_starts(young, X16) == [], why


def test_the_store_keeps_the_newest_starts_only():
    e = {"lookup_seen": {X16: [_fit(float(k), 1.0, boot=f"s{k}", t=float(k)) for k in range(tc.LK_SEEN_KEEP + 5)]}}
    got = tc.fits_of_starts(e, X16)
    assert len(got) == tc.LK_SEEN_KEEP and got[-1]["boot"] == f"s{tc.LK_SEEN_KEEP + 4}"
    rec = _start(1, dict(_stored(_start(9)), **e))
    seen = _stored(rec)["lookup_seen"][X16]
    assert len(seen) == tc.LK_SEEN_KEEP and seen[-1]["boot"] == "start1" and seen[0]["boot"] == "s6"


def test_off_it_is_this_starts_own_fit_and_the_fits_are_kept_all_the_same(monkeypatch):
    prev = _stored(_start(1, noise=9.0, lines=8))
    on = _start(2, prev, noise=9.0, lines=8)._lk_cache[X16]
    monkeypatch.setenv("FLLIPER_FORMHP_CLASS_COST_STARTS", "0")
    rec = _start(2, prev, noise=9.0, lines=8)
    off = rec._lk_cache[X16]
    assert "own" not in off and off["per_lookup_us"] == on["own"]["per_lookup_us"] != on["per_lookup_us"]
    e = _stored(rec)
    assert "starts" not in e["lookup_classes"][X16] and [x["boot"] for x in e["lookup_seen"][X16]] == ["start1", "start2"]
    monkeypatch.setenv("FLLIPER_FORMHP_CLASS_COST_STARTS", "1")
    rec._lk_apply(rec.lk_refresh())
    assert rec._lk_cache[X16]["starts"] == 2, "read at every fit: the switch file can turn it"
    from flliper.srt import environ
    from flliper.srt.formhp_pf2b_switches import NAMES

    assert "FLLIPER_FORMHP_CLASS_COST_STARTS" in NAMES and environ.envs.FLLIPER_FORMHP_CLASS_COST_STARTS.default is True


def test_another_code_revision_does_not_count(monkeypatch):
    prev = _stored(_start(1))
    monkeypatch.setenv("FLLIPER_REV", "aaaa")
    a = _start(2, prev)
    assert a._lk_cache[X16]["starts"] == 2, "an earlier start that names no revision counts, as for the tiers' sums"
    e = _stored(a)
    monkeypatch.setenv("FLLIPER_REV", "bbbb")
    b = _start(3, e)
    assert b._lk_cache[X16]["starts"] == 2, "start1 names none, start2 is of another one"
    assert [x["boot"] for x in _stored(b)["lookup_seen"][X16]] == ["start1", "start2", "start3"], "handed on for the revision they are of"


def test_the_width_records_hold_what_the_start_itself_measured():
    rec = _start(2, _stored(_start(1, noise=9.0, lines=8)), noise=9.0, lines=8)
    e = _stored(rec)
    own = rec._lk_cache[X16]["own"]
    by = next(r["lookup_classes"][X16] for r in e["by_rows"].values() if r["lookup_classes"][X16]["boot"] == "start2")
    assert by["per_lookup_us"] == pytest.approx(own["per_lookup_us"], abs=1e-3) and by["se_us"] == pytest.approx(own["se_us"], abs=1e-3)
    assert e["lookup_classes"][X16]["per_lookup_us"] != by["per_lookup_us"]
    kept = e["lookup_seen"][X16][-1]
    assert kept["boot"] == "start2" and kept["se_us"] == pytest.approx(own["se_us"], abs=1e-3) and kept["fixed_us"] == pytest.approx(own["fixed_us"], abs=1e-3), "with the mean's error it would weigh too much next time"


def test_the_plan_reads_the_mean_and_says_over_how_many_starts(tmp_path):
    path, key = str(tmp_path / "formhp-tier-cost.json"), "k"
    prev = None
    for k in range(3):
        rec = _start(k, prev, noise=3.0)
        prev = _stored(rec)
    assert tc.write_entry(key, prev, path)
    base = types.SimpleNamespace(peer_fixed_us=65.0, peer_us=0.5)
    costs = cc.class_costs_for(CARDS, base, key=key, path=path)
    c = costs.by_class[X4] if hasattr(costs, "by_class") else next(costs.seat_cost(s) for s in range(4) if costs.seat_cost(s).cls == X4)
    assert c.per_us == pytest.approx(prev["lookup_classes"][X4]["per_lookup_us"]) and "slope over 3 starts" in c.source


def test_the_line_names_the_starts_and_this_ones_own_fit(tmp_path):
    said = []
    rec = _start(2, _stored(_start(1)), noise=3.0)
    rec.path, rec.emit = str(tmp_path / "c.json"), said.append
    assert rec.publish()
    assert "slope over 2 starts, this one's own " in said[0] and f"lk[{X16}]=" in said[0]
