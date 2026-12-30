# SPDX-License-Identifier: Apache-2.0
"""v100-1226 (formhp_tier_cost.wide_price): what a lookup costs on a class of partner cards is not used where its error is larger than the price: neither by the exchange of the running server nor by the next
plan; the class then has its named start value, and the log says so. CPU only."""
from __future__ import annotations

import json
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_class_cost as cc  # noqa: E402
from flliper.srt import formhp_tier_cost as tc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_tune as tune  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

from test_formhp_classcost_lookup_1107 import CARDS, M, X4, X16, _drive_lk  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

#: the store of the Qwen's five cards: 3080, V100 x16, V100 x4 (us a lookup, its error)
STORE = {M: (53.293, 3.696, 20.9412), X16: (117.117, 1.3603, 39.782), X4: (85.242, 5.1092, 15.4258)}
BASE = types.SimpleNamespace(peer_fixed_us=65.0, peer_us=0.5)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(tc, "LK_STRIDE", 1)
    for k in ("FLLIPER_FORMHP_CLASS_COST_STARTS", "FLLIPER_REV", "REV_NF", "FLLIPER_FORMHP_CLASS_COST_US"):
        monkeypatch.delenv(k, raising=False)


def _entry(prices=STORE, status="kept"):
    e = {c: dict(fixed_us=f, per_lookup_us=b, se_us=se, lines=16.0, n=2401.0, cens_share=0.0, converged=True, status=status, **({"was": "fit"} if status == "kept" else {})) for c, (f, b, se) in prices.items()}
    return {"boot": "old", "t": 1, "lookup_classes": e, "lookup_host": {"fixed_us": 34.6, "per_lookup_us": 0.4546, "n": 36, "status": "fit"}}


def _file(tmp_path, entry):
    """A store as a start leaves it (the tiers' own fits are in it, too), with ``entry``'s prices a lookup."""
    path = str(tmp_path / "formhp-tier-cost.json")
    assert tc.write_entry("k", dict(json.loads(json.dumps(_measured(1.0).entry())), **entry), path)
    return path


def _recorder(previous=None):
    return tc.TierCostRecorder("k", layers=6, top_k=1, max_decode_rows=200, every=1, previous=previous, path="/nonexistent/tc.json", boot="now", peer_classes=tc.peer_classes_of(CARDS))


def _measured(noise, seed=2, previous=None):
    real = np.random.default_rng(seed)
    return _drive_lk(_recorder(previous), types.SimpleNamespace(integers=real.integers, normal=lambda mu, sd: real.normal(mu, sd * noise)), lines=14)


@pytest.mark.parametrize("us,se,wide", [(3.696, 20.94, True), (2.33, 0.03, False), (0.0, 0.2, True), (2.0, 2.0, False), (-1.0, 0.5, True), (3.0, float("nan"), False), (3.0, None, False)])
def test_what_is_wide(us, se, wide):
    assert tc.wide_price({"per_lookup_us": us, "se_us": se}) is wide


def test_a_stored_price_wider_than_itself_prices_nothing_and_a_good_one_does():
    m = _recorder(_entry()).lookup_marginals()
    assert "host" in m and not {M, X16, X4} & set(m), m
    good = dict(STORE, **{X16: (26.6, 3.704, 0.071)})
    m = _recorder(_entry(good)).lookup_marginals()
    assert m[X16][0] == pytest.approx(3.704) and m[X16][2] == "kept" and M not in m and X4 not in m


def test_the_exchange_then_goes_by_the_named_start_value(monkeypatch):
    rec = _recorder(_entry())
    monkeypatch.setattr(tc, "active", lambda: rec)
    got = tune._partner_marginals()["tiers"]
    of = {c: (us, src) for c, us, _se, src, *_ in got.values()}
    assert of[X16][0] == pytest.approx(cc.SEED_PER_LOOKUP_US) and of[X16][1].startswith("seed("), of
    assert M not in of, "a class without a named one keeps the margin it had"


def test_a_start_that_measures_badly_does_not_hand_its_price_on():
    bad, good = _measured(400.0), _measured(1.0)
    f = bad._lk_cache[X16]
    assert f["state"] == "fit" and f["se_us"] > f["per_lookup_us"], f
    assert bad.lookup_marginals()[X16][2] == "young" and good.lookup_marginals()[X16][2] == "fit"
    e = json.loads(json.dumps(bad.entry()))
    assert e["lookup_classes"][X16]["status"] == "young" and e["lookup_seen"][X16][-1]["boot"] == "now", "its own fit still counts in the mean over the starts, by its error"
    before = json.loads(json.dumps(good.entry()))
    e = json.loads(json.dumps(_measured(400.0, previous=dict(before, lookup_seen={})).entry()))
    assert e["lookup_classes"][X16]["status"] == "kept" and e["lookup_classes"][X16]["per_lookup_us"] == before["lookup_classes"][X16]["per_lookup_us"], "what an earlier start measured well stands"


def test_the_plan_takes_the_named_start_value_and_says_why(tmp_path):
    path = _file(tmp_path, _entry())
    by = cc.class_costs_for(CARDS, BASE, key="k", path=path).by_class
    for c in (X16, X4):
        want = cc.initial_cost(c)
        assert by[c].per_us == pytest.approx(want.per_us) and by[c].kind == "initial" and "error is larger than itself" in by[c].source, by[c]
    assert by[M].kind == "seed" and "3.7 +- 20.9" in by[M].source, by[M]
    path = _file(tmp_path, _entry(dict(STORE, **{X16: (26.6, 3.704, 0.071)}), status="fit"))
    by = cc.class_costs_for(CARDS, BASE, key="k", path=path).by_class
    assert by[X16].per_us == pytest.approx(3.704) and by[X16].kind == "measured"


def test_an_upper_bound_has_no_error_to_be_wider_than(tmp_path):
    e = _entry()
    e["lookup_classes"][X16].update(status="upper", per_lookup_us=2.0, se_us=5.0)
    e["lookup_classes"][X16].pop("was")
    assert _recorder(e).lookup_marginals()[X16][2] == "kept-upper"
    assert cc.class_costs_for(CARDS, BASE, key="k", path=_file(tmp_path, e)).by_class[X16].kind == "upper"


def test_the_line_says_which_price_is_not_used(tmp_path):
    said = []
    rec = _measured(400.0)
    rec.path, rec.emit = str(tmp_path / "c.json"), said.append
    assert rec.publish()
    part = said[0].split(f"lk[{X16}]=")[1].split(" lk[")[0]
    assert "NOT USED, the error is larger than the price" in part, part
    good = _measured(1.0)
    good.path, good.emit = str(tmp_path / "d.json"), said.append
    assert good.publish() and "NOT USED" not in said[1]
