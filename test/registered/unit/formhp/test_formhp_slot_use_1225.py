# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225: how many places on cards a layer needs, by what its rounds used -- counted while serving (formhp_ram_rule.Recent), written beside the heat, read by the next boot's plan
(formhp_layer_slots.read_slot_use, formhp_construct._layer_slot_plan)."""

from __future__ import annotations

import itertools
import json
import os
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt import formhp_boot_window as BW
from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_layer_slots as ls
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_ram_rule as RR
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

CARDS = (32607, 20480, 20480)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(ls.SLOT_USE_ENV, raising=False)
    monkeypatch.setattr(ls, "_SLOT_USE_OWN", set())
    monkeypatch.setattr(BW, "host_booting", lambda: False)


# ------------------------------------------------------------------------------------------------------------------------------------- counting
def test_a_round_is_counted_by_the_ranks_its_experts_had_before_it(monkeypatch):
    monkeypatch.setattr(RR, "USE_EVERY", 3)
    rng, L, E = np.random.default_rng(0), 3, 12
    r, use, looked, takes = RR.Recent(L, E), np.zeros((L, E), int), np.zeros(L, int), 0
    r.asked = True
    for i in range(200):
        R = np.zeros((L, E))
        for l in range(L - (i % 5 == 0)):                       # every fifth round says nothing about the last layer
            R[l, rng.choice(E, 4, replace=False, p=np.arange(E, 0, -1) / np.arange(E, 0, -1).sum())] = rng.integers(1, 4)
        if r.rows > 0.0:
            takes += 1
            if takes % 3 == 0:
                s = r.score()
                for l in range(L):
                    ranks = sorted(sorted(range(E), key=lambda e: -s[l, e]).index(e) for e in np.flatnonzero(R[l]))
                    looked[l] += bool(ranks)
                    for k in ranks[:-1]:                        # the lowest ranked one is the first to lie in RAM: it costs nothing
                        use[l, k] += 1
        r.observe(R, 4.0)
    assert np.array_equal(r.looked, looked) and looked[0] > looked[2] > 0
    assert np.abs(np.cumsum(r.use, axis=1) - np.cumsum(use, axis=1)).max() <= 3 and r.use.sum() == use.sum()      # (equal scores: the order among them is anybody's)


def test_warm_phases_takes_of_several_rounds_and_a_model_that_exchanges_nothing_are_not_counted(monkeypatch):
    monkeypatch.setattr(RR, "USE_EVERY", 1)
    r, R = RR.Recent(1, 4), np.array([[1.0, 1.0, 0.0, 0.0]])
    r.observe(R, 4.0)
    r.observe(R, 4.0)
    assert r.looked[0] == 0                                      # nobody has asked for the ranks: no exchange with the RAM, the long heat says who lies where
    for rule in ("looks", "mix"):                                # either rule: these ranks are the measure of the places
        monkeypatch.setenv(RR.RULE_ENV, rule)
        r.asked = False
        assert RR.rank(NS(_ram_recent=r), np.zeros((1, 4)), np.zeros((1, 4)), 2.0).name == rule and r.asked
    r.observe(np.array([[2.0, 3.0, 0.0, 0.0]]), 16.0, windows=4)
    assert r.looked[0] == 0
    monkeypatch.setattr(BW, "host_booting", lambda: True)
    r.observe(R, 4.0)
    assert r.looked[0] == 0
    monkeypatch.setattr(BW, "host_booting", lambda: False)
    r.observe(R, 4.0)
    assert r.looked[0] == 1 and r.use.tolist() == [[1, 0, 0, 0]]


# ------------------------------------------------------------------------------------------------------------------------------------- the curve
def test_the_curve_never_rises_and_is_the_nearest_such():
    rng = np.random.default_rng(1)
    v = np.concatenate([rng.poisson(5.0, (20, 24)).astype(float), -np.sort(-rng.random((3, 24)), axis=1), np.zeros((1, 24))])
    got = ls.falling(v)
    assert (np.diff(got, axis=1) <= 1e-12).all() and np.allclose(got.sum(axis=1), v.sum(axis=1)) and np.allclose(got[20:23], v[20:23])
    for x, g in zip(v, got):                                     # the closed form: the least over a <= i of the greatest over b >= i of the mean of a..b
        want = [min(max(x[a:b + 1].mean() for b in range(i, x.size)) for a in range(i + 1)) for i in range(x.size)]
        assert np.allclose(g, want)


# ------------------------------------------------------------------------------------------------------------------------------------- the file
def _rows(n, L=2, E=6, fill=1):
    return np.full((L, E), fill, np.int64), np.full(L, n, np.int64)


def test_the_file_waits_for_enough_and_a_boot_that_knows_less_keeps_the_last_ones(tmp_path):
    p = ls.slot_use_path(str(tmp_path / "formhp-heat-decode.json"))
    assert os.path.dirname(p) == str(tmp_path) and ls.read_slot_use(p, 2, 6) == (None, f"{p}: no file yet")
    assert ls.write_slot_use(p, *_rows(ls.SLOT_USE_ENOUGH - 1)) == "" and not os.path.exists(p)
    assert ls.write_slot_use(p, *_rows(400, fill=8)) == p
    use, said = ls.read_slot_use(p, 2, 6)
    assert np.allclose(use, 8 / 400) and "400 rounds looked at" in said
    assert ls.write_slot_use(p, *_rows(201)) == p                # its own file: every minute anew
    assert ls.write_slot_use(p, *_rows(5000, fill=8)) == p
    ls._SLOT_USE_OWN.clear()                                     # the next boot
    assert ls.write_slot_use(p, *_rows(ls.SLOT_USE_PLENTY - 1)) == "" and json.load(open(p))["rounds"] == [5000.0, 5000.0]
    assert ls.write_slot_use(p, *_rows(ls.SLOT_USE_PLENTY)) == p
    ls._SLOT_USE_OWN.clear()
    assert ls.write_slot_use(p, *_rows(250, L=3)) == p            # another model's: nothing to keep
    assert [f for f in os.listdir(tmp_path)] == [ls.SLOT_USE_FILE]


@pytest.mark.parametrize("bad", ["torn", "schema", "shape", "thin", "table", "negative"])
def test_a_file_that_cannot_be_believed_leaves_the_plan_to_the_heat(tmp_path, bad):
    p = str(tmp_path / ls.SLOT_USE_FILE)
    ls.write_slot_use(p, *_rows(300))
    d = json.load(open(p))
    if bad == "schema":
        d["schema"] = "formhp.heat.live/1"
    if bad == "thin":
        d["rounds"][1] = 20.0
    if bad == "table":
        d["use"][1].pop()
    if bad == "negative":
        d["use"][1][2] = -1
    with open(p, "w") as fh:
        fh.write(json.dumps(d)[: 40 if bad == "torn" else None])
    use, said = ls.read_slot_use(p, 3 if bad == "shape" else 2, 6)
    assert use is None and p in said


def test_without_scipys_function_the_heat_decides(tmp_path, monkeypatch):
    p = str(tmp_path / ls.SLOT_USE_FILE)
    ls.write_slot_use(p, *_rows(300))
    monkeypatch.setitem(__import__("sys").modules, "scipy.optimize", NS())      # (SciPy < 1.12)
    use, said = ls.read_slot_use(p, 2, 6)
    assert use is None and "isotonic_regression" in said


# ------------------------------------------------------------------------------------------------------------------------------------- the rows
def test_the_rows_follow_the_use_and_every_card_keeps_its_total():
    rng, L, E = np.random.default_rng(2), 4, 9
    for _ in range(20):
        heat, use = rng.random((L, E)) + 0.01, ls.falling(rng.random((L, E)) ** 3)
        units = {TIER_HOST: 6, TIER_PEER1: 7, TIER_PEER2: 7}
        a = ls.allocate_layer_slots(heat, units, num_experts=E, top_k=2)
        b = ls.allocate_layer_slots(heat, units, num_experts=E, top_k=2, cold_use=use)
        assert a.totals() == b.totals() and np.array_equal(a.counts[TIER_HOST], b.counts[TIER_HOST])
        g, lo = E - b.counts[TIER_CPU], b.counts[TIER_HOST] + 2
        assert (g >= lo).all() and (g < E).all()
        best = min(sum(use[l, c[l]:].sum() for l in range(L)) for c in itertools.product(*[range(int(lo[l]), E) for l in range(L)]) if sum(c) == 20)
        assert sum(use[l, int(g[l]):].sum() for l in range(L)) == pytest.approx(best) == pytest.approx(b.metrics["slot_use_after"]) and best <= a_use(a, use) + 1e-12
        assert b.metrics["slot_use_before"] == pytest.approx(a_use(a, use)) and "slot_use_after" not in a.metrics
    with pytest.raises(ls.LayerSlotError, match="slot use"):
        ls.allocate_layer_slots(heat, units, num_experts=E, top_k=2, cold_use=use[:2])


def a_use(plan, use):
    return sum(use[l, use.shape[1] - int(plan.counts[TIER_CPU][l]):].sum() for l in range(use.shape[0]))


def _boot(tmp_path, monkeypatch=None, buf=0):
    if monkeypatch is not None and buf:
        monkeypatch.setattr(fc, "plan_buffer_rows", lambda inputs, cards: (buf, "the buffer swap attaches (test)"))
    return fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, heat_prior=str(tmp_path / "formhp-heat-decode.json")))


def test_the_boot_plan_reads_the_file_beside_the_heat(tmp_path, monkeypatch):
    geo = fc.BootInputs(budgets_mib=CARDS).geometry
    L, E = geo.num_layers, geo.num_experts
    rng = np.random.default_rng(3)
    heat = np.stack([rng.permutation(1.0 / (np.arange(E) + 20.0)) for _ in range(L)])
    heat *= 1e6 / heat.sum(axis=1, keepdims=True)                # routed counts: every layer the same sum, the same curve -> every layer (nearly) the same rows
    (tmp_path / "formhp-heat-decode.json").write_text(json.dumps({str(l): heat[l].tolist() for l in range(L)}))
    before = _boot(tmp_path)
    on = lambda b, l: E - int(b.tables.layer_counts(TIER_CPU)[l])
    assert before.layer_plan.slot_use.endswith("no file yet") and any("by use: not asked, the heat decides" in x for x in fc.plan_lines(before))
    # odd layers use few experts all the time, even ones many now and then
    use = np.stack([np.where(np.arange(E) < 60, 900, 2) if l % 2 else np.linspace(300, 40, E).astype(int) for l in range(L)])
    p = ls.write_slot_use(ls.slot_use_path(str(tmp_path / "formhp-heat-decode.json")), use, np.full(L, 1000))
    after = _boot(tmp_path)
    assert all(on(after, l) < on(before, l) < on(after, l + 1) for l in range(1, L - 1, 2)) and p in after.layer_plan.slot_use
    line = [x for x in fc.plan_lines(after) if "layer-slots by use" in x]
    m = after.layer_plan.metrics
    assert len(line) == 1 and m["slot_use_after"] < 0.8 * m["slot_use_before"] and f"{m['slot_use_after']:.1f}" in line[0]
    for t in (TIER_HOST, TIER_PEER1, TIER_PEER2):                # the same bytes a card
        assert after.tables.layer_counts(t).sum() == before.tables.layer_counts(t).sum()
    # a buffer row holds no expert: the plan asks the curve one place a card lower down, the places it leaves are those of the plain plan's use
    asked = {}
    real = ls.allocate_layer_slots
    monkeypatch.setattr(ls, "allocate_layer_slots", lambda *a, **k: (asked.update(k), real(*a, **k))[1])
    _boot(tmp_path)
    plain = asked["cold_use"]
    _boot(tmp_path, monkeypatch, buf=1)
    assert np.array_equal(asked["cold_use"][:, 3:], plain[:, :-3]) and (asked["cold_use"][:, :3] == plain[:, :1]).all()
    monkeypatch.setenv(ls.SLOT_USE_ENV, "0")
    off = _boot(tmp_path)
    assert asked["cold_use"] is None and off.layer_plan.slot_use == f"{ls.SLOT_USE_ENV}=0"


def test_layers_of_different_bytes_stay_with_the_heat(tmp_path, monkeypatch):
    got = {}
    monkeypatch.setattr(ls, "allocate_layer_slots", lambda *a, **k: (got.update(k), NS(slot_use=""))[1])
    monkeypatch.setattr(ls, "prior_is_counts", lambda *a, **k: (True, "test"))
    monkeypatch.setattr(ls, "read_slot_use", lambda *a: pytest.fail("not asked"))
    from flliper.srt import formhp_tier_cost as tc

    monkeypatch.setattr(tc, "plan_costs", lambda *a, **k: None)
    inputs = NS(layer_slots=True, capacity_override=None, heat_prior=str(tmp_path / "h.json"), external_cards=0, model_dir="", budgets_mib=CARDS, top_k=2, instrument_rows=(), spec_rows=None)
    monkeypatch.setattr(fc, "_plan_rows", lambda i: (8, "test"))
    plan = NS(expert_layers=(4, 4, 4), expert_bytes=(40, 40, 40), geometry=NS(uniform_bytes=False, layer_bytes=(1, 2)))
    lp, _ = fc._layer_slot_plan(inputs, plan, (2, 2, 2), np.ones((2, 8)), 8, 2)
    assert got["cold_use"] is None and "different bytes" in lp.slot_use and got["layer_bytes"] == (1, 2)
    plan = NS(expert_layers=(8, 4, 4), expert_bytes=(), geometry=NS(uniform_bytes=True))
    lp, _ = fc._layer_slot_plan(inputs, plan, (4, 2, 2), np.ones((2, 8)), 8, 2)
    assert got["cold_use"] is None and lp.slot_use == ""          # every expert has a row on a card: nothing to say


# ------------------------------------------------------------------------------------------------------------------------------------- from the server to the next boot
def test_the_heat_dumps_thread_writes_it(tmp_path, monkeypatch, caplog):
    caplog.set_level("INFO")
    monkeypatch.setattr(RR, "USE_EVERY", 1)
    monkeypatch.setattr(SC, "_pin_bg", lambda *_a, **_k: None)
    L, E = 2, 8
    ex = NS(L=L, E=E, tables=NS(tier_of=np.where(np.arange(E)[None, :] < 3, 0, TIER_CPU).repeat(L, 0).astype(np.uint8)))
    rec = SC.HeatRecorder(L, E, path=str(tmp_path / "formhp-heat-live.json"), every_s=1e-9)
    f = tmp_path / ls.SLOT_USE_FILE

    def dump():
        rec.maybe_dump(ex)
        t = time.monotonic()
        while rec._writing or any(x.name == "formhp-heat-dump" for x in __import__("threading").enumerate()):
            assert time.monotonic() - t < 20.0
            time.sleep(0.005)

    dump()
    assert not f.exists()                                        # no ranks yet
    r, rng = RR.of(ex, make=True), np.random.default_rng(4)
    r.asked = True
    for i in range(ls.SLOT_USE_ENOUGH + 1):
        R = np.zeros((L, E))
        for l in range(L):
            R[l, rng.choice(E, 3, replace=False, p=np.array([8, 8, 8, 1, 1, 1, 1, 1]) / 29.0)] = 1.0
        r.observe(R, 4.0)
        if i == 20:
            dump()
            assert not f.exists() and "this one has seen too little" in caplog.text
    monkeypatch.setenv(ls.SLOT_USE_ENV, "0")
    dump()
    assert not f.exists()
    monkeypatch.delenv(ls.SLOT_USE_ENV)
    dump()
    use, _said = ls.read_slot_use(str(f), L, E)
    assert use is not None and np.allclose(use.sum(axis=1), 2.0)  # three used a round, the lowest ranked one left out
    assert f"written for the next boot's plan: {f}" in caplog.text and "with this boot's places a layer [3..3]" in caplog.text
    ex.tables = None
    assert RR.dump_use(ex, str(f)) == ""                          # an instrument beside the heat's dump: it never raises
