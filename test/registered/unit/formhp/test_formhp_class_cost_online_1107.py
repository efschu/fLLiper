# SPDX-License-Identifier: Apache-2.0
"""formhp-p1v100class-1107: the offline seed writer as EVENTS -- ``LayerSkew`` window listeners (PEERSKEW) x the SEAT-HITS window ->
``OnlineClassFit``: the online seed (first paired window of every external card), the running fit (both units, A1 quality), the measured
FEATURE-EFFECT keys of ``class-balance``. CPU only. Pinned: no subscriber = the PEERSKEW line byte for byte; a subscriber gets
``(meds, info)``; the seed is ``mean arrival - per x mean lookups`` per class, once; it is merged into the tier-cost entry's
``peer_classes`` as ``status: seed`` only where no passing fit stands, and read back as an initial cost in the lookups unit."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_class_cost as cc  # noqa: E402
from flliper.srt import formhp_layer_slots as ls  # noqa: E402
from flliper.srt import formhp_peerskew as ps  # noqa: E402
from flliper.srt import formhp_tier_cost as tc  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

L = 48
M, V16, V4 = "marlin/bf16", "sm70_nvfp4_fp16/fp16", "sm70_nvfp4_fp16/fp16/slowlink"
CARDS = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;"
         "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=0,vram=14500,bdf=0000:14:00.0;"
         "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=0,vram=14500,bdf=0000:11:00.0")


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("FLLIPER_FORMHP_TIER_COST_FILE", str(tmp_path / "tier-cost.json"))
    monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", str(tmp_path))   # the seed store follows the evidence dir (formhp-cost-store-1107)
    monkeypatch.delenv(cc.ENV_SEED_FILE, raising=False)
    del ps.WINDOW_LISTENERS[:]
    fe.reset_for_tests()
    yield
    del ps.WINDOW_LISTENERS[:]
    fe.reset_for_tests()


def _rec(seat_vals, n=L):
    lay = list(range(n))
    sv = [[float(v) for v in seat_vals] for _ in lay]
    return {"legs": {"seat_layers": lay, "seat0": [r[0] for r in sv], "seat1": [max(r[1:]) for r in sv], "seat_n_layers": lay, "seat_n": sv}}


def _skew(out):
    sk = ps.LayerSkew(L, every_lines=1, emit=out.append)
    sk.feed([_rec([190.0, 190.0, 350.0, 290.0]) for _ in range(5)], None)
    return sk


def test_without_a_subscriber_the_peerskew_line_is_what_it_was_and_a_listener_gets_the_window():
    out = []
    _skew(out).note_line()
    base = out[-1]
    got = []
    ps.subscribe_window(lambda meds, info: got.append((meds, info)))
    out2 = []
    _skew(out2).note_line()
    assert out2[-1] == base                                                    # the listener changes nothing in the line
    meds, info = got[0]
    assert len(meds) == 4 and meds[2][0] == 350.0 and len(meds[0]) == L
    assert info["last_share"][2] == 1.0 and info["seat_sum_med_ms"][2] == pytest.approx(350.0 * L / 1e3) and info["samples"] == 5
    inst = []
    sk = _skew([])
    sk.on_window.append(lambda m, i: inst.append(i["samples"]))
    sk.note_line()
    assert inst == [5]                                                        # the instance's own list too
    ps.unsubscribe_window(ps.WINDOW_LISTENERS[0])
    got.clear()
    _skew([]).note_line()
    assert got == []
    boom = []
    ps.subscribe_window(lambda m, i: (_ for _ in ()).throw(RuntimeError("x")))   # a consumer never breaks the instrument
    ps.subscribe_window(lambda m, i: boom.append(1))
    out3 = []
    _skew(out3).note_line()
    assert out3[-1] == base and boom == [1]


def _hits(rows=48.0):
    """A SEAT-HITS window: seats 0, 1 (3080s) 30 distinct / 40 lookups per layer, the x16 12 / 20, the x4 2 / 2."""
    d = [[30.0] * L, [30.0] * L, [12.0] * L, [2.0] * L]
    k = [[40.0] * L, [40.0] * L, [20.0] * L, [2.0] * L]
    host = [[90.0] * L] + d
    hostk = [[200.0] * L] + k
    return {"rows": rows, "samples": 64, "distinct": host, "lookups": hostk}


def _fit(tmp_path, persist=True, key="k"):
    cards = topo.parse_peer_cards(CARDS, 4)
    out = []
    rec = cc.SeatHits((1, 2, 4, 5), layers=L, every=2, per_line=3, emit=lambda s: None)
    fit = cc.OnlineClassFit(cards, key, rec, n_external=2, emit=out.append, path=None, persist=persist, fit_every=1)
    return fit, rec, out


def _meds(arr=(190.0, 190.0, 350.0, 290.0), n=L):
    return [[a] * n for a in arr]


def test_the_first_paired_window_of_both_external_cards_sets_the_online_seed_once(tmp_path):
    fit, rec, out = _fit(tmp_path, persist=False)
    fit.on_skew(_meds(), {"last_share": [0.0, 0.0, 0.7, 0.3], "seat_sum_med_ms": [9.0, 9.0, 16.8, 13.9]})
    assert fit.seed == {} and fit.windows == 0                                 # no hits window yet: no pairing, no seed
    fit._on_hits(_hits())
    fit.on_skew(_meds(), {"last_share": [0.0, 0.0, 0.7, 0.3], "seat_sum_med_ms": [9.0, 9.0, 16.8, 13.9]})
    assert set(fit.seed) == {V16, V4}
    assert fit.seed[V16].fixed_us == pytest.approx(350.0 - 8.5 * 20.0) and fit.seed[V16].unit == "lookups"
    assert fit.seed[V4].fixed_us == pytest.approx(290.0 - 8.5 * 2.0) and fit.seed[V4].per_us == cc.SEED_PER_LOOKUP_US
    seed_lines = [l for l in out if l.startswith(cc.MARK_SEED)]
    assert len(seed_lines) == 1 and "event" in seed_lines[0] and "NEXT plan" in seed_lines[0] and "the cascade is not fed" in seed_lines[0]
    fit._on_hits(_hits())
    fit.on_skew(_meds((190, 190, 400, 300)), {})                               # a later window does not re-seed (an event, once)
    assert len([l for l in out if l.startswith(cc.MARK_SEED)]) == 1 and fit.seed[V16].fixed_us == pytest.approx(180.0)
    assert any(l.startswith(cc.MARK_FIT) and "marlin/bf16" in l and "distinct=" in l and "lookups=" in l for l in out)


def test_the_measured_keys_reach_the_feature_effect(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(fe, "observe", lambda name, v, key="metric": seen.append((name, key, float(v))))
    fit, rec, out = _fit(tmp_path, persist=False)
    fit.on_skew(_meds(), {"last_share": [0.01, 0.02, 0.8, 0.17], "seat_sum_med_ms": [9.0, 9.1, 16.0, 14.1]})
    got = {k: v for n, k, v in seen if n == "class-balance"}
    assert got["late_seat_last_share"] == pytest.approx(0.8) and got["seat_sum_max_ms"] == pytest.approx(16.0)
    assert got["seat_sum_gap_ms"] == pytest.approx(16.0 - 9.0)


def test_the_seed_lives_in_its_own_file_and_survives_b_publishing_its_entry(tmp_path):
    """The REAL sequence: the seed is written once; B's recorder then publishes its tier-cost entry (rebuilt from its own fits, replacing the
    key) -- the seed is untouched and the next plan reads it after B's passing fit and before the initial constants."""
    key = "k"
    path = str(tmp_path / "tier-cost.json")
    fit, rec, out = _fit(tmp_path)
    fit._on_hits(_hits())
    fit.on_skew(_meds(), {})
    sp = cc.seed_path()
    assert sp == str(tmp_path / "formhp-class-seed.json") and set(cc.read_seed(key)) == {V16, V4}
    assert cc.read_seed(key)[V4]["unit"] == "lookups" and cc.read_seed(key)[V4]["fixed_us"] == pytest.approx(290.0 - 17.0)
    assert tc.lookup(key, path) is None                                       # B's store was never written by us
    # B publishes (no class fit yet): the key is replaced by B's own entry, our seed file is not in it and not touched
    base = {"host": {"fixed_us": 20.0, "per_expert_us": 2.0}, "peer": {"fixed_us": 98.0, "per_expert_us": 3.5, "n": 99}, "cpu": {"fixed_us": 1, "per_expert_us": 1},
            "rows": 48, "boot": "t", "peer_ref_class": M, "peer_class_of_tier": {"1": M, "2": M, "4": V16, "5": V4}}
    assert tc.write_entry(key, dict(base), path)
    assert set(cc.read_seed(key)) == {V16, V4}
    costs = cc.class_costs_for(topo.parse_peer_cards(CARDS, 4), ls.BranchCosts(0.9, 5.65, 54.0, 0.0, 80.0, 0.0, "seed", 48), key=key, path=path)
    assert costs.by_class[V16].kind == "initial" and costs.by_class[V16].unit == "lookups" and "online seed" in costs.by_class[V16].source
    assert costs.by_class[V16].fixed_us == pytest.approx(350.0 - 8.5 * 20.0) and costs.by_class[V4].fixed_us == pytest.approx(273.0)
    # B then publishes a per-DISTINCT class fit that passes the gate for the x16: formhp-classcost-lookup-1107 -- the per-distinct entry is NOT read any more,
    # the online seed (per lookup) stays (230v7e: that entry priced the V100 below the 3080 at d <= 5)
    rng = np.random.default_rng(1)
    f = tc.Fit2()
    for _ in range(400):
        d = rng.uniform(3, 40)
        f.add(1.0, d, 150.0 + 9.0 * d + rng.normal(0, 5))
    ent = dict(base, peer_classes={V16: {"fixed_us": 150.0, "per_expert_us": 9.0, "status": "fit", "n": 400, "sums": f.to_list()}})
    assert tc.write_entry(key, ent, path)
    costs = cc.class_costs_for(topo.parse_peer_cards(CARDS, 4), ls.BranchCosts(0.9, 5.65, 54.0, 0.0, 80.0, 0.0, "seed", 48), key=key, path=path)
    assert costs.by_class[V16].kind == "initial" and costs.by_class[V16].unit == "lookups" and costs.by_class[V4].unit == "lookups"
    assert "not read" in costs.by_class[V16].source and "online seed" in costs.by_class[V16].source
    # B's fit that FAILS the gate (flat arrival): the seed, not B's number
    g = tc.Fit2()
    for _ in range(400):
        d = rng.uniform(3, 40)
        g.add(1.0, d, 270.0 + rng.normal(0, 6))
    ent = dict(base, peer_classes={V16: {"fixed_us": 270.0, "per_expert_us": 0.1, "status": "fit", "n": 400, "sums": g.to_list()}})
    assert tc.write_entry(key, ent, path)
    costs = cc.class_costs_for(topo.parse_peer_cards(CARDS, 4), ls.BranchCosts(0.9, 5.65, 54.0, 0.0, 80.0, 0.0, "seed", 48), key=key, path=path)
    assert "not read" in costs.by_class[V16].source and "online seed" in costs.by_class[V16].source and costs.by_class[V16].per_us == 8.5
    # a seed written once is not rewritten by later windows
    mtime = os.stat(sp).st_mtime_ns
    fit._on_hits(_hits())
    fit.on_skew(_meds((190, 190, 500, 400)), {})
    assert os.stat(sp).st_mtime_ns == mtime and cc.read_seed(key)[V16]["fixed_us"] == pytest.approx(350.0 - 170.0)


def test_each_hits_window_pairs_once_and_a_class_without_a_valid_window_is_tried_again(tmp_path):
    fit, rec, out = _fit(tmp_path, persist=False)
    fit._on_hits(_hits())
    fit.on_skew(_meds(), {})
    n = fit.fits[M]["distinct"].n
    fit.on_skew(_meds(), {})                                                  # no NEW hits window: nothing is paired again
    assert fit.fits[M]["distinct"].n == n and fit.windows == 1
    # the x4 stamped no layer in the first window: the x16 is seeded alone, the x4 at the next valid window; the line comes when both are set
    fit2, _r, out2 = _fit(tmp_path, persist=False)
    nan = float("nan")
    fit2._on_hits(_hits())
    fit2.on_skew([[190.0] * L, [190.0] * L, [350.0] * L, [nan] * L], {})
    assert set(fit2.seed) == {V16} and not [l for l in out2 if l.startswith(cc.MARK_SEED)]
    fit2._on_hits(_hits())
    fit2.on_skew(_meds(), {})
    assert set(fit2.seed) == {V16, V4} and len([l for l in out2 if l.startswith(cc.MARK_SEED)]) == 1
    assert fit2.seed[V16].fixed_us == pytest.approx(350.0 - 170.0)             # the x16's first seed stands


def test_attach_seat_hits_subscribes_the_online_fit_to_peerskew(monkeypatch, caplog):
    import types

    from flliper.srt import formhp_construct as fc

    monkeypatch.setenv(topo.PEER_CARDS_ENV, CARDS)
    obs = types.SimpleNamespace(seat_hits=None, class_fit=None)
    ins = types.SimpleNamespace(external_cards=2, budgets_mib=(32607, 20480, 20480, 14500, 14500), model_dir="", top_k=10, hidden_size=2560)
    boot = types.SimpleNamespace(inputs=ins, layer_plan=None, num_layers=L)
    with caplog.at_level("INFO"):
        rec = fc.attach_seat_hits(obs, boot)
    assert rec is obs.seat_hits and obs.class_fit is not None and obs.class_fit.on_skew in ps.WINDOW_LISTENERS
    assert any("FORMHP-CLASS-SEED ON" in r.getMessage() for r in caplog.records)
    obs3 = types.SimpleNamespace(seat_hits=None, class_fit=None)
    assert fc.attach_seat_hits(obs3, types.SimpleNamespace(inputs=types.SimpleNamespace(external_cards=0, budgets_mib=(1, 2, 3)))) is None
    assert obs3.class_fit is None                                             # the three-card form: nothing subscribed
