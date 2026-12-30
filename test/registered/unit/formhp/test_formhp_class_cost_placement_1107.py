# SPDX-License-Identifier: Apache-2.0
"""formhp-p1v100class-1107 (P1 hebel (3), V100 part): the boot placement per card class -- ``fill_external`` with an
``ExternalBalance`` lets the external cards (the cold end: x16 the warmer block, x4 the coldest) share the rest of the experts so that
their modelled layer time is level, instead of "the first external card up to its capacity". CPU only.

230v5m (5 cards, swaps=0): the TP cards buy host 5343 + 2 x 6766 expert-layers, the rest 5701 went x16 4401 (its capacity) + x4 1300;
from bs3 on the x16 was the LATEST seat in 68-82 % of the layers. Pinned:
  * without a balance (and with a mirror pair) ``fill_external`` is the capacity fill of before, byte for byte;
  * the balance conserves the total, never beats a capacity, leaves the TP cards alone, keeps >= 1 expert per layer on a card, honours the
    step limit, and with the step open levels the modelled card times; the slower class per unit gets the SMALLER cold share;
  * the whole boot plan: ON moves expert-layers from the x16 to the x4 and prints the ON line with the plan-time FEATURE-EFFECT, OFF
    (FLLIPER_FORMHP_CLASS_COST=0) is the plan of before; the THREE-card form is byte-identical ON vs OFF (tables, capacity, notes).
"""

from __future__ import annotations

import json
import math
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_class_cost as cc  # noqa: E402
from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_kvstream_stage as kss  # noqa: E402
from flliper.srt import formhp_tier_cost as tc  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

L, E = 48, 512
#: 230v5m: host 5343, 3080s 6766 each (expert-layers), the V100s buy 4401 each; need = every expert-layer once
PER_CARD = (5343, 6766, 6766, 4401, 4401)
CARDS = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;"
         "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,swaps=0,lane_d=0,pull=0,vram=14500,bdf=0000:14:00.0;"
         "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,swaps=0,lane_d=0,pull=0,vram=14500,bdf=0000:11:00.0")


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    for k in (cc.ENV, cc.ENV_US, cc.ENV_STEP, cc.ENV_HITS, fc.KV_TOP_AT_PLAN_ENV, kss.ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_TIER_COST_FILE", str(tmp_path / "tier-cost.json"))
    monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", str(tmp_path))   # the seed store follows the evidence dir (formhp-cost-store-1107)
    kss.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.set_plan_top(None)
    fe.reset_for_tests()
    yield
    kss.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.set_plan_top(None)
    fe.reset_for_tests()


def _heat(seed=7):
    """Counts-like heat: a pareto-distributed tail per layer, every layer the same sum (a routed-counts prior)."""
    rng = np.random.default_rng(seed)
    alpha = np.linspace(0.8, 2.0, L)[rng.permutation(L)]
    h = np.stack([rng.pareto(a, size=E) for a in alpha]) + 1e-3
    return h / h.sum(axis=1, keepdims=True) * 1e6


def _bal(c16=(42.0, 25.0, "lookups"), c4=(93.0, 24.0, "lookups"), step=1.0, rows=48):
    return cc.ExternalBalance(cc.WindowModel(_heat(), top_k=10, rows=rows),
                              [cc.ClassCost("x16", *c16), cc.ClassCost("x4", *c4)], step=step)


def test_without_a_balance_the_split_is_by_capacity_whatever_the_prefill_role():
    """formhp-v100prefdec-1107: the decode split of the external cards no longer depends on how a card is served in prefill. Without a mirror
    pair the base is the by-capacity split (the one a mirror pair already used); the sequential fill (x16 up to what it buys, the x4 the
    rest: 230v5m x4 22-27 per layer next to the x16's 86-96, 4401 / 1300 here) is gone."""
    for per, need in ((PER_CARD, E * L), ((109, 134, 134, 117, 117), E), ((100, 100, 100, 90, 90), E), ((5000, 6000, 6000, 800, 900), E * L)):
        got = fc.fill_external(per, 2, need)
        assert got == fc.fill_external(per, 2, need, (), balance=None) == fc.fill_external(per, 2, need, ((3, 4),))   # = the mirror-pair split
        assert got[:3] == per[:3] and sum(got) == min(need, sum(per[:3]) + per[3] + per[4]) and got[3] <= per[3] and got[4] <= per[4]
    assert fc.fill_external((10, 20, 20), 0, 99, balance=_bal()) == (10, 20, 20)      # no external card: nothing
    assert fc.fill_external(PER_CARD, 2, E * L)[3:] == (2851, 2850)                    # the 230v5m numbers: both V100s buy 4401, 5701 to place


def test_a_mirror_pair_keeps_the_capacity_by_capacity_split_even_with_a_balance():
    same = fc.fill_external(PER_CARD, 2, E * L, ((3, 4),))
    assert fc.fill_external(PER_CARD, 2, E * L, ((3, 4),), balance=_bal()) == same


def test_the_balance_levels_the_cards_conserves_the_total_and_respects_the_capacities():
    bal = _bal(step=1.0)
    out = fc.fill_external(PER_CARD, 2, E * L, (), balance=bal)
    old = fc.fill_external(PER_CARD, 2, E * L)                  # the base: by capacity, whatever the prefill role
    assert out[:3] == old[:3]                                  # the TP cards keep what they buy
    assert sum(out) == sum(old) == E * L                       # the total is conserved
    assert out[3] <= 4401 and out[4] <= 4401                   # nobody beats what it buys
    assert out[3] >= L and out[4] >= L                         # at least one expert per layer on a card
    assert out[3] < old[3] and out[4] > old[4]                 # the x16 gives, the x4 takes (the x16 is the slower per lookup AND warmer)
    c = bal.last_calls[L]
    assert c["seq"] == [2851, 2850] and c["shares"] == [out[3], out[4]] and c["take"] == 5701 and c["start"] == 5343 + 2 * 6766
    t_old = bal.times_us((5343 + 2 * 6766) / L, [x / L for x in c["seq"]])
    t_new = bal.times_us((5343 + 2 * 6766) / L, [x / L for x in c["shares"]])
    assert max(t_new) < 0.9 * max(t_old)                       # the slowest card gets >= 10 % faster in the model
    assert abs(t_new[0] - t_new[1]) <= 0.01 * max(t_new)       # step open: the two card times are level
    assert "level" in bal.note and "capacity fill [2851, 2850]" in bal.note


def test_the_step_limit_moves_at_most_that_share_of_the_first_cards_count_of_the_neutral_split():
    base = fc.fill_external(PER_CARD, 2, E * L)[3]
    for step in (0.0, 0.1, 0.25, 0.5):
        out = fc.fill_external(PER_CARD, 2, E * L, (), balance=_bal(step=step))
        assert out[3] >= int(np.floor(base * (1.0 - step))) - 1 and sum(out) == E * L
    assert fc.fill_external(PER_CARD, 2, E * L, (), balance=_bal(step=0.0)) == fc.fill_external(PER_CARD, 2, E * L)   # 0 = the base split
    shares = [fc.fill_external(PER_CARD, 2, E * L, (), balance=_bal(step=s))[3] for s in (0.0, 0.25, 0.5, 1.0)]
    assert shares == sorted(shares, reverse=True)              # a wider step never moves less


def test_the_slower_class_per_unit_gets_the_smaller_cold_share():
    fast = fc.fill_external(PER_CARD, 2, E * L, (), balance=_bal(c4=(93.0, 24.0, "lookups")))
    slow = fc.fill_external(PER_CARD, 2, E * L, (), balance=_bal(c4=(93.0, 240.0, "lookups")))   # the x4 ten times dearer per lookup
    assert slow[4] < fast[4] and slow[3] > fast[3]


def test_a_capacity_binds_and_the_rest_goes_to_the_other_card():
    per = (5343, 6766, 6766, 4401, 1000)                        # the x4 buys only 1000
    out = fc.fill_external(per, 2, E * L, (), balance=_bal())
    assert out[4] <= 1000 and out[3] <= 4401 and sum(out) == sum(per[:3]) + min(E * L - sum(per[:3]), 4401 + 1000)


def test_less_than_a_full_need_leaves_the_rest_to_the_cpu_tier_as_before():
    per = (5343, 6766, 6766, 2000, 1000)                       # the external cards cannot hold what is left
    out = fc.fill_external(per, 2, E * L, (), balance=_bal())
    assert out == fc.fill_external(per, 2, E * L) == (5343, 6766, 6766, 2000, 1000)


# ---------------------------------------------------------------------------------------------------------------------------------
# the whole boot plan (the real solver)
# ---------------------------------------------------------------------------------------------------------------------------------
def _prior(tmp_path, name="heat.json"):
    h = _heat()
    path = os.path.join(str(tmp_path), name)
    with open(path, "w") as fh:
        json.dump({str(l): h[l].tolist() for l in range(L)}, fh)
    return path


def _plan5(tmp_path):
    ext = topo.external_cards(2)
    return fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480) + tuple(c.vram_mib for c in ext), external_cards=2,
                                            prefill_mirror=fc._mirror_cards(3, ext), heat_prior=_prior(tmp_path)))


def _env5(monkeypatch):
    for k, v in {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D", topo.PEER_CARDS_ENV: CARDS, topo.EXTERNAL_PEERS_ENV: "2"}.items():
        monkeypatch.setenv(k, v)


def test_the_five_card_plan_moves_expert_layers_from_the_x16_to_the_x4_and_prints_the_on_line(monkeypatch, tmp_path):
    _env5(monkeypatch)
    monkeypatch.setenv(cc.ENV_STEP, "1.0")
    on = _plan5(tmp_path)
    monkeypatch.setenv(cc.ENV, "0")
    off = _plan5(tmp_path)
    t_on, t_off = on.tables.tier_totals(), off.tables.tier_totals()
    assert sum(t_on.values()) == sum(t_off.values()) == E * L
    for t in (0, 1, 2):
        assert t_on[t] == t_off[t]                               # the TP cards: unchanged
    assert t_on[4] < t_off[4] and t_on[5] > t_off[5]             # tier 4 = x16, tier 5 = x4
    assert t_on[4] + t_on[5] == t_off[4] + t_off[5]
    # the per-layer slot counts of the plan (``capacity``) and the layer plan's expert-layers are ONE split (both fill_external calls balanced)
    assert on.capacity[4] < off.capacity[4] and on.capacity[5] > off.capacity[5]
    assert on.capacity[4] + on.capacity[5] == off.capacity[4] + off.capacity[5]
    for t in (4, 5):
        assert int(on.tables.layer_counts(t).max()) <= 128      # the V100's 128 per layer
    lines_on = [n for n in on.notes if n.startswith("FORMHP-CLASS-COST ON")]
    assert len(lines_on) == 1 and "FEATURE-EFFECT name=class-balance metric=seat_excess_ms" in lines_on[0]
    assert "marlin/bf16" in lines_on[0] and "seed: tier-cost peer" in lines_on[0] and "before(=neutral capacity split)=" in lines_on[0] and "after=" in lines_on[0]
    assert "initial constant 230v5m" in lines_on[0] and "sources initial+seed" in lines_on[0] and "UNMEASURED" not in lines_on[0]
    assert "release of the step to 0.5 only after that" in lines_on[0] and "PREFILLCLOCK" in lines_on[0] and "(x16 < ~0.4)" in lines_on[0]
    assert "BOOT PLACEMENT (fill_external) is built before the first window" in lines_on[0] and "NEXT plan" in lines_on[0]
    assert not any("FORMHP-CLASS-COST" in n for n in off.notes)  # OFF: the plan of before, no line
    assert on.heat is not None and off.heat is not None


def test_measured_classes_in_the_tier_cost_store_reach_the_planner_and_the_balance(monkeypatch, tmp_path):
    """A tier-cost entry in part B's multi-class form (reference ``peer`` = the 3080 class, ``peer_classes`` the V100s) is read as the
    class costs: the plan's per-seat scales ARE the measured classes' (not the link-rate guess), the ON line says ``measured``, and the
    balance moves experts with those numbers."""
    _env5(monkeypatch)
    monkeypatch.setenv(cc.ENV_STEP, "1.0")
    monkeypatch.setattr(tc, "plan_key", lambda *a, **k: "k")
    M, V16, V4 = "marlin/bf16", "sm70_nvfp4_fp16/fp16", "sm70_nvfp4_fp16/fp16/slowlink"
    ent = {"host": {"fixed_us": 20.0, "per_expert_us": 2.0, "status": "fit", "n": 9}, "peer": {"fixed_us": 90.0, "per_expert_us": 3.5, "status": "fit", "n": 99},
           "cpu": {"fixed_us": 250.0, "per_expert_us": 78.0, "status": "fit", "n": 99}, "rows": 48, "boot": "230v5m", "t": 1.0,
           "peer_classes": {V16: {"fixed_us": 130.0, "per_expert_us": 9.0, "status": "fit", "n": 99},
                            V4: {"fixed_us": 280.0, "per_expert_us": 1.0, "status": "fit", "n": 99}},
           # formhp-classcost-lookup-1107: the PER-LOOKUP fits are what the plan reads (the per-distinct numbers above are not read any more)
           "lookup_classes": {V16: {"fixed_us": 130.0, "per_lookup_us": 9.0, "se_us": 0.5, "df": 60.0, "n": 900.0, "lines": 60.0, "status": "fit", "converged": True},
                              V4: {"fixed_us": 280.0, "per_lookup_us": 1.0, "se_us": 0.5, "df": 60.0, "n": 900.0, "lines": 60.0, "status": "fit", "converged": True}},
           "peer_class_of_tier": {"1": M, "2": M, "4": V16, "5": V4}, "peer_ref_class": M}
    assert tc.write_entry("k", ent, str(tmp_path / "tier-cost.json"))
    on = _plan5(tmp_path)
    sc = on.layer_plan.costs.seat_scale
    assert sc[0] == (1.0, 1.0) and sc[1] == (1.0, 1.0)
    line = [n for n in on.notes if n.startswith("FORMHP-CLASS-COST ON")][0]
    assert "measured per lookup" in line and "measured" in line
    # the x4's measured slope (1.0 / lookup) is below the x16's (9.0): the monotony floor raises it to the x16's, named
    assert f"{V16} 130+9/lookups" in line and f"{V4} 280+9/lookups" in line and "floor: raised to " + V16 in line
    monkeypatch.setenv(cc.ENV, "0")                                  # OFF: the link-rate scales of before, the capacity fill
    off = _plan5(tmp_path)
    assert off.layer_plan.costs.seat_scale[2][0] == 1.0 and off.layer_plan.costs.seat_scale[2][1] == pytest.approx(20.45 / 11.1)
    assert on.tables.tier_totals()[4] > off.tables.tier_totals()[4]   # the measured x4 (280 us fixed, 9 per expert) is the dearer card: it takes less


def test_the_three_card_plan_is_byte_identical_on_and_off(monkeypatch, tmp_path):
    for k in ("FLLIPER_FORMHP", "FLLIPER_PDFLIP_GROUP"):
        monkeypatch.setenv(k, "1" if k == "FLLIPER_FORMHP" else "D")
    prior = _prior(tmp_path)

    def plan():
        return fc.solve_boot_plan(fc.BootInputs((32607, 20480, 20480), host_only_heads=True, heat_prior=prior))

    on = plan()
    monkeypatch.setenv(cc.ENV, "0")
    off = plan()
    assert np.array_equal(on.tables.tier_of, off.tables.tier_of) and np.array_equal(on.tables.slot_of, off.tables.slot_of)
    assert np.array_equal(on.tables.cpu_row, off.tables.cpu_row)
    assert on.capacity == off.capacity and on.notes == off.notes and fc.plan_lines(on) == fc.plan_lines(off)
    assert not any("CLASS-COST" in ln or "SEAT-HITS" in ln for ln in fc.plan_lines(on))


def test_a_boot_without_heat_or_with_one_external_card_keeps_the_neutral_split(monkeypatch, tmp_path):
    _env5(monkeypatch)
    ext = topo.external_cards(2)
    inp = fc.BootInputs(budgets_mib=(32607, 20480, 20480) + tuple(c.vram_mib for c in ext), external_cards=2,
                        prefill_mirror=fc._mirror_cards(3, ext))
    noheat = fc.solve_boot_plan(inp)
    note = [n for n in noheat.notes if n.startswith("FORMHP-CLASS-COST ON")]
    assert len(note) == 1 and "neutral capacity split kept (no heat prior)" in note[0]
    bal, costs, why = fc._external_balance(fc.BootInputs(budgets_mib=inp.budgets_mib, external_cards=2, prefill_mirror=((3, 4),)), _heat())
    assert bal is None and costs is not None and "prefill-mirror" in why
    assert fc._external_balance(fc.BootInputs((32607, 20480, 20480)), _heat()) == (None, None, "")


def test_a3_the_on_line_says_when_there_is_no_seed_and_no_measurement(monkeypatch, tmp_path):
    """Classes without a store fit and without an initial constant (here: every card a Marlin card) are priced by the tier-cost link guess
    alone: the ON line says UNMEASURED and, when the balance changes nothing, NO EFFECT (before = after)."""
    for k, v in {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D", topo.PEER_CARDS_ENV: CARDS.replace("kernel=sm70_nvfp4_fp16,dtype=fp16,", ""),
                 topo.EXTERNAL_PEERS_ENV: "2"}.items():
        monkeypatch.setenv(k, v)
    on = _plan5(tmp_path)
    line = [n for n in on.notes if n.startswith("FORMHP-CLASS-COST ON")][0]
    assert "sources seed" in line and "UNMEASURED: no store fit and no initial constant" in line
    # two equal-priced partners at the same load: nothing to level -> before = after is named
    costs = cc.ClassCosts({"a": cc.ClassCost("a", 0.0, 5.0), "b": cc.ClassCost("b", 0.0, 5.0)}, ["a", "b"], "a", "seed")
    bal = cc.ExternalBalance(cc.WindowModel(_heat(), top_k=10, rows=48), [costs.by_class["a"], costs.by_class["b"]], step=0.0)
    fc.fill_external(PER_CARD, 2, E * L, (), balance=bal)
    eff = cc.plan_effect(bal, 5343 + 2 * 6766, [4401, 4401], 5701, L)
    assert "NO EFFECT (before = after)" in cc.on_line(costs, eff)


def test_the_counterfactual_kv_top_call_does_not_overwrite_the_real_calls_numbers():
    bal = _bal(step=1.0)
    real = fc.fill_external(PER_CARD, 2, E * L, (), balance=bal)
    first = dict(bal.last_calls[L])
    bal.record = False                                   # what solve_boot_plan sets around the kv-top counterfactual
    fc.fill_external((6000, 6766, 6766, 4401, 4401), 2, E * L, (), balance=bal)
    assert bal.last_calls[L] == first and first["shares"] == [real[3], real[4]]
    bal.record = True
    fc.fill_external((6000, 6766, 6766, 4401, 4401), 2, E * L, (), balance=bal)
    assert bal.last_calls[L] != first


def test_the_default_step_is_a_quarter_and_the_registry_agrees(monkeypatch):
    from flliper.srt.environ import envs

    assert cc.step_limit() == 0.25 and envs.FLLIPER_FORMHP_CLASS_COST_STEP.get() == 0.25 and envs.FLLIPER_FORMHP_CLASS_COST_MIN_R2.get() == 0.3
    monkeypatch.setenv(cc.ENV_STEP, "0.5")
    assert cc.step_limit() == 0.5


def test_b2_the_default_boot_keeps_the_topology_scales_of_the_v100_seats(monkeypatch, tmp_path):
    """No store entry: the V100 classes carry the initial constants (lookups), the reference 3080 the distinct seed -- the planner's per-seat
    scales must stay the topology's (x16 (1, 1.84), x4 (1, 6.20)), not (1, 1) which would price a V100 like a 3080."""
    _env5(monkeypatch)
    on = _plan5(tmp_path)
    cards = topo.parse_peer_cards(CARDS, 4)
    want = tuple(topo.seat_scales(cards))
    assert want[2] == pytest.approx((1.0, 20.45 / 11.1)) and want[3] == pytest.approx((1.0, 20.45 / 3.3))
    got = on.layer_plan.costs.seat_scale
    assert len(got) == 4 and all(g == pytest.approx(w) for g, w in zip(got, want))
    line = [n for n in on.notes if n.startswith("FORMHP-CLASS-COST ON")][0]
    assert "initial constant 230v5m" in line and "the cascade takes tc.measured_scale from B's in-process fits alone" in line
    assert "act on the cascade" not in line


def _plan_cards(monkeypatch, tmp_path, cards, heat=True):
    for k, v in {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D", topo.PEER_CARDS_ENV: cards, topo.EXTERNAL_PEERS_ENV: "2"}.items():
        monkeypatch.setenv(k, v)
    ext = topo.external_cards(2)
    return fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480) + tuple(c.vram_mib for c in ext), external_cards=2,
                                            prefill_mirror=fc._mirror_cards(3, ext), heat_prior=_prior(tmp_path) if heat else ""))


def test_a_compact_prefill_card_keeps_its_decode_places_in_the_order_of_a_decode_only_card(monkeypatch, tmp_path):
    """Plan probe with the production card string (x4 = ``prefill=1,rows=compact``): the solver buys the SAME slots for the x4 whatever its prefill
    role (no VRAM booking separates compact / full / decode-only), and the decode places of the x4 are those of the decode-only card -- the old
    sequential fill gave the x4 only the remainder after the x16 (here the x16 at 106 slots: x4 31 of 68)."""
    monkeypatch.setenv(cc.ENV, "0")                                   # the split alone, no class balance
    for vram in (14500, 16384):
        cmp = CARDS.replace("vram=14500", f"vram={vram}")
        assert "rows=compact" in cmp
        res = {}
        for name, cards in (("compact", cmp), ("full", cmp.replace(",rows=compact", ",rows=full")), ("decode-only", cmp.replace("prefill=1,rows=compact", "prefill=0"))):
            b = _plan_cards(monkeypatch, tmp_path, cards, heat=False)
            res[name] = (tuple(b.plan.slots), [int(b.tables.layer_counts(t).max()) for t in (4, 5)], b.tables.tier_totals())
        assert res["compact"][0] == res["full"][0] == res["decode-only"][0]                       # no VRAM booking differs
        assert res["compact"][1] == res["full"][1] == res["decode-only"][1]                       # the same decode places per layer
        x16, x4 = res["compact"][1]
        assert x4 >= 0.9 * x16                                                                    # the x4 is not the remainder: ~ the x16's places
        # what the old sequential fill gave (pinned as a number, not as a switch): the x16 up to its 91 / 106, the x4 the remainder 46 / 31
        assert x4 >= 1.25 * {14500: 46, 16384: 31}[vram]


def test_the_three_card_plan_does_not_touch_the_external_split(monkeypatch, tmp_path):
    """No external card: fill_external is not in the plan at all -- tables, capacity and notes are the same with the class balance on and off."""
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    prior = _prior(tmp_path)

    def plan():
        return fc.solve_boot_plan(fc.BootInputs((32607, 20480, 20480), host_only_heads=True, heat_prior=prior))

    on = plan()
    monkeypatch.setenv(cc.ENV, "0")
    off = plan()
    assert np.array_equal(on.tables.tier_of, off.tables.tier_of) and on.capacity == off.capacity and on.notes == off.notes
    assert fc.fill_external((140, 130, 128), 0, 512) == (140, 130, 128)


def test_the_class_balance_levels_from_the_capacity_base_and_the_step_reaches_the_level(monkeypatch, tmp_path):
    """With the capacity base (x16 / x4 about 69 / 68) the level solution of the initial constants lies within the 0.25 step: the balance is no
    longer pinned to the step floor of a 91 / 46 start (x16 -25 % of 91 = 68 was all the old base allowed). The x4 keeps more places than the
    decode-only card -- bounded by the step -- and no expert is lost or placed twice."""
    monkeypatch.setenv(cc.ENV, "0")
    off = _plan_cards(monkeypatch, tmp_path, CARDS, heat=True)
    monkeypatch.setenv(cc.ENV, "1")
    on = _plan_cards(monkeypatch, tmp_path, CARDS, heat=True)
    to, tf = on.tables.tier_totals(), off.tables.tier_totals()
    assert sum(to.values()) == sum(tf.values()) == L * E and to[4] < tf[4] and to[5] > tf[5]                    # every expert has one place
    assert [to.get(t, 0) for t in (1, 2, 3)] == [tf.get(t, 0) for t in (1, 2, 3)]
    # the V100s take what the host leaves, and that follows what the host's arena maps beyond ITS rows (FORMHP-ARENA-ENDS): other costs, other rows a layer, another end of theirs
    ends = [int(b.vram_ledger.cards[0].side_mib.get(vl.ARENA_ENDS_ITEM) or 0) for b in (on, off)]
    assert (to[4] + to[5]) - (tf[4] + tf[5]) == tf[0] - to[0]
    assert abs(tf[0] - to[0]) <= math.ceil(abs(ends[0] - ends[1]) / (2_764_800 / 2 ** 20)), ends
    for b, n in ((on, to), (off, tf)):                                                        # .. and each of them lies within what its card has bought, which is what the card's book has
        assert all(n[t] <= int(b.plan.expert_layers[i]) for i, t in enumerate((0, 1, 2, 4, 5))), (n, b.plan.expert_layers)
    assert tuple(on.plan.expert_layers[3:]) == tuple(off.plan.expert_layers[3:])
    assert to[4] >= int(0.75 * tf[4]) - L                              # step 0.25 from the capacity base


def test_the_on_line_names_the_new_meaning_of_the_step_and_the_first_boot_acceptance(monkeypatch, tmp_path):
    _env5(monkeypatch)
    line = [n for n in _plan5(tmp_path).notes if n.startswith("FORMHP-CLASS-COST ON")][0]
    assert "NEUTRAL CAPACITY SPLIT" in line and "the sequential x16-first fill of the boots before is gone" in line
    assert "step limit 0.25: at most that share of each external card's count of the neutral split leaves it per plan, both directions" in line   # v11
    assert "ACCEPTANCE of the first boot" in line and "PREFILLCLOCK tok/s" in line and "PFCOMPACT rows share of the x4" in line and "PEERSKEW last_share per seat" in line
    assert "before(=neutral capacity split)=" in line and "prefill_hit_share" in line and "compact_seat<k>_row_share" in line
    assert "emergency brake" in line and "capacity fill of before" not in line
    assert "capacity order" not in line


def test_the_modelled_prefill_hit_share_moves_to_the_x4_and_the_measured_compact_share_reaches_the_feature_effect(monkeypatch):
    bal = _bal(step=1.0)
    out = fc.fill_external(PER_CARD, 2, E * L, (), balance=bal)
    c = bal.last_calls[L]
    eff = cc.plan_effect(bal, c["start"], c["caps"], c["take"], L, seq=c["seq"])
    assert len(eff["before_hit"]) == len(eff["after_hit"]) == 2 and abs(sum(eff["after_hit"]) - sum(eff["before_hit"])) < 1e-9
    assert eff["after_hit"][1] > eff["before_hit"][1] and eff["after_hit"][0] < eff["before_hit"][0]      # the x4 takes more of the hits
    from flliper.srt.layers.moe import formhp_prefill_compact as pfc

    seen = []
    monkeypatch.setattr(fe, "observe", lambda name, v, key="metric": seen.append((name, key, float(v))))
    st = pfc.CompactStats(2560, 10)
    st.note(3, 4096, 655, 4)                       # seat 3: 655 of 4096 rows hit (16 %)
    st._effect()
    assert ("class-balance", "compact_seat3_row_share", pytest.approx(655 / 4096)) in [(n, k, pytest.approx(v)) for n, k, v in seen] or \
        any(n == "class-balance" and k == "compact_seat3_row_share" and abs(v - 655 / 4096) < 1e-9 for n, k, v in seen)


# ---------------------------------------------------------------------------------------------------------------------------------
# the prefill price of the external cards (compact rows over a slow link)
# ---------------------------------------------------------------------------------------------------------------------------------
H_, K_ = 2560, 10
BYTES_ROW = 2 * H_ + 8 * K_ + 4 * H_


def _bal_pf(share, link=3.3, step=1.0, rows=48):
    pp = cc.PrefillPrice([None, BYTES_ROW / (link * 1e3)], 4096, share) if share > 0 else None
    return cc.ExternalBalance(cc.WindowModel(_heat(), top_k=10, rows=rows),
                              [cc.ClassCost("x16", 221.7, 8.5, "lookups"), cc.ClassCost("x4", 261.3, 8.5, "lookups")], step=step, prefill=pp)


def test_a_higher_prefill_share_or_a_slower_link_moves_less_to_the_x4_pure_decode_is_as_before():
    x4 = {}
    for share in (0.0, 0.15, 0.4, 0.7):
        x4[share] = fc.fill_external(PER_CARD, 2, E * L, (), balance=_bal_pf(share))[4]
    assert x4[0.0] == fc.fill_external(PER_CARD, 2, E * L, (), balance=_bal_pf(0.0, link=11.1))[4]   # no prefill share: the link is no input
    assert x4[0.0] > x4[0.15] > x4[0.4] > x4[0.7]                                                     # the more prefill, the fewer cold experts to the x4
    assert fc.fill_external(PER_CARD, 2, E * L, (), balance=_bal_pf(0.4, link=3.3))[4] < fc.fill_external(PER_CARD, 2, E * L, (), balance=_bal_pf(0.4, link=11.1))[4]
    # no card with a compact role (all None): the decode-only balance, unchanged
    nopf = cc.ExternalBalance(cc.WindowModel(_heat(), top_k=10, rows=48), _bal_pf(0.0).seat_costs, step=1.0, prefill=cc.PrefillPrice([None, None], 4096, 0.4))
    assert nopf.prefill is None and fc.fill_external(PER_CARD, 2, E * L, (), balance=nopf) == fc.fill_external(PER_CARD, 2, E * L, (), balance=_bal_pf(0.0))
    bal = _bal_pf(0.4)
    fc.fill_external(PER_CARD, 2, E * L, (), balance=bal)
    c = bal.last_calls[L]
    eff = cc.plan_effect(bal, c["start"], c["caps"], c["take"], L, seq=c["seq"])
    assert eff["after_parts"][1][1] > 0 and eff["after_parts"][0][1] == 0 and "prefill price: share 0.4" in eff["prefill"]
    assert eff["chosen"] == [int(x) for x in c["shares"]] and eff["neutral"] == [int(x) for x in c["seq"]]


def test_the_prefill_price_is_bytes_per_hit_row_over_the_link_weighted_by_the_share():
    pp = cc.PrefillPrice([None, BYTES_ROW / (3.3 * 1e3)], 4096, 0.15)
    assert BYTES_ROW == 15440 and pp.us_per_row[1] == pytest.approx(15440 / 3300.0)               # 4.68 us per hit row and layer
    assert pp.weight() == pytest.approx(0.15 / 0.85 * 42500.0 / (4096 / 6648.0 * 1e6))
    wm = cc.WindowModel(_heat(), top_k=10, rows=48)
    hl = wm.hit_layers(393.0, 512.0)
    assert 0.0 < hl <= L and wm.hit_layers(0.0, 512.0) == pytest.approx(L, abs=1e-2) and wm.hit_layers(400, 400) == 0.0
    assert pp.seat_us(1, hl) == pytest.approx(pp.weight() * 4096 * hl * pp.us_per_row[1]) and pp.seat_us(0, hl) == 0.0


def test_the_price_is_generic_only_a_compact_card_with_a_measured_round_surcharge_is_priced(monkeypatch, tmp_path):
    """nemochonk-1220 v11: a compact card is priced by its MEASURED round surcharge (shown, not weighed), no longer per hit row over its
    link -- unmeasured it has no price, its link seed stays shown."""
    cards = topo.parse_peer_cards(CARDS, 4)
    assert cc.prefill_price_for(cards, 2, hidden=H_, top_k=K_, chunk_tokens=4096) is None                          # compact x4, nothing measured: no price
    path = str(tmp_path / "seed.json")
    assert cc.write_prefill("k", {"round_surcharge": {cc.class_name(cards[3]): {"marg_ms": 100.1, "rounds": 16, "tokens": 3459.0, "hit_rows": 152.0}}}, path)
    pp = cc.prefill_price_for(cards, 2, hidden=H_, top_k=K_, chunk_tokens=4096, key="k", path=path)
    assert pp is not None and pp.us_per_row == [None, None] and pp.surcharge_ms[0] is None and pp.surcharge_ms[1] == pytest.approx(100.1)   # x16 full, x4 compact
    assert pp.seed_us_per_row[1] == pytest.approx(BYTES_ROW / 3300.0)                                              # the link seed shown
    full = topo.parse_peer_cards(CARDS.replace(",rows=compact", ",rows=full"), 4)
    assert cc.prefill_price_for(full, 2, hidden=H_, top_k=K_, chunk_tokens=4096, key="k", path=path) is None       # nobody compact: no price
    monkeypatch.setenv(cc.ENV_PF_SHARE, "0")
    assert cc.prefill_price_for(cards, 2, hidden=H_, top_k=K_, chunk_tokens=4096, key="k", path=path) is None      # share 0: no price


def test_the_five_card_plan_without_a_measured_round_surcharge_has_no_prefill_price_and_the_share_moves_nothing(monkeypatch, tmp_path):
    """nemochonk-1220 v11: the compact x4 is no longer priced per hit row over its link -- without a measured round surcharge the plan has
    no prefill price, and a prefill share alone moves no expert (before: share 0.4 put fewer expert-layers on the x4)."""
    _env5(monkeypatch)
    monkeypatch.setenv(cc.ENV_STEP, "1.0")
    monkeypatch.setenv(cc.ENV_PF_SHARE, "0.4")
    on = _plan5(tmp_path)
    line = [n for n in on.notes if n.startswith("FORMHP-CLASS-COST ON")][0]
    assert "prefill price: none" in line and "modelled cost per card = decode + prefill-equivalent ms" in line and "chosen expert-layers" in line
    monkeypatch.setenv(cc.ENV_PF_SHARE, "0")
    nopf = _plan5(tmp_path)
    assert "prefill price: none" in [n for n in nopf.notes if n.startswith("FORMHP-CLASS-COST ON")][0]
    assert on.tables.tier_totals()[5] == nopf.tables.tier_totals()[5]


def test_the_three_card_form_has_no_prefill_price_and_no_class_cost_line(monkeypatch, tmp_path):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    plan = fc.solve_boot_plan(fc.BootInputs((32607, 20480, 20480), host_only_heads=True, heat_prior=_prior(tmp_path)))
    assert not any("CLASS-COST" in n or "prefill price" in n for n in plan.notes)


def test_a_full_seats_measured_constant_is_shown_but_not_weighed_in_the_minimax():
    """formhp-cost-store-1107 (review F2): a placement-independent constant per chunk changes no argmin (prefill and decode run one after the
    other) and would only push the full seat to its minimum at the decode's cost -- the plan is the one WITHOUT it; the lines show it."""
    price = BYTES_ROW / (3.3 * 1e3)

    def bal(full_us):
        pp = cc.PrefillPrice([full_us, price], 4096, 0.4, full=[full_us is not None, False])
        return cc.ExternalBalance(cc.WindowModel(_heat(), top_k=10, rows=48),
                                  [cc.ClassCost("x16", 221.7, 8.5, "lookups"), cc.ClassCost("x4", 261.3, 8.5, "lookups")], step=1.0, prefill=pp)

    with_full, without = bal(2.5), bal(None)
    assert fc.fill_external(PER_CARD, 2, E * L, (), balance=with_full) == fc.fill_external(PER_CARD, 2, E * L, (), balance=without)
    assert with_full.prefill_us(0, 0.0, 100.0) == 0.0 and with_full.prefill_modelled_us(0, 0.0, 100.0) > 0.0
    assert with_full.prefill_us(1, 300.0, 100.0) == with_full.prefill_modelled_us(1, 300.0, 100.0) > 0.0     # the compact seat is weighed as before
    d, q = with_full.parts_us(0.0, [100.0, 100.0])[0]
    assert q == pytest.approx(with_full.prefill_modelled_us(0, 0.0, 100.0)) and q > 0.0                       # shown
    assert with_full.times_us(0.0, [100.0, 100.0])[0] == pytest.approx(with_full.decode_us(with_full.seat_costs[0], 0.0, 100.0))   # not weighed


def test_r1_an_upper_3080_reference_never_prices_the_v100_below_it_in_the_plan(monkeypatch, tmp_path):
    """Review R1: 3080 reference ``upper`` (b_ub 4.0, a 0), x16 fit 120 + 3.0, x4 fit 200 + 2.0 -> unfloored seat scales (0.75, ..) priced the V100 CHEAPER than the 3080
    (the 230v7e picture); now the monotony floor (card link rates) and the seat-scale net hold every V100 seat at or above the 3080's and the topology scale."""
    _env5(monkeypatch)
    monkeypatch.setenv(cc.ENV_STEP, "1.0")
    monkeypatch.setattr(tc, "plan_key", lambda *a, **k: "k")
    M, V16, V4 = "marlin/bf16", "sm70_nvfp4_fp16/fp16", "sm70_nvfp4_fp16/fp16/slowlink"
    ent = {"host": {"fixed_us": 20.0, "per_expert_us": 2.0, "status": "fit", "n": 9}, "peer": {"fixed_us": 90.0, "per_expert_us": 3.5, "status": "fit", "n": 99},
           "cpu": {"fixed_us": 250.0, "per_expert_us": 78.0, "status": "fit", "n": 99}, "rows": 48, "boot": "230v7e", "t": 1.0,
           "peer_class_of_tier": {"1": M, "2": M, "4": V16, "5": V4}, "peer_ref_class": M,
           "lookup_classes": {M: {"fixed_us": 0.0, "per_lookup_us": 4.0, "se_us": None, "df": None, "n": 900.0, "lines": 60.0, "status": "upper"},
                              V16: {"fixed_us": 120.0, "per_lookup_us": 3.0, "se_us": 0.5, "df": 60.0, "n": 900.0, "lines": 60.0, "status": "fit", "converged": True},
                              V4: {"fixed_us": 200.0, "per_lookup_us": 2.0, "se_us": 0.5, "df": 60.0, "n": 900.0, "lines": 60.0, "status": "fit", "converged": True}}}
    assert tc.write_entry("k", ent, str(tmp_path / "tier-cost.json"))
    on = _plan5(tmp_path)
    sc = on.layer_plan.costs.seat_scale
    topo_sc = topo.seat_scales(topo.peer_cards_from_env(4))
    assert sc[0] == (1.0, 1.0) and sc[1] == (1.0, 1.0)
    for i in (2, 3):
        assert sc[i][0] >= 1.0 and sc[i][1] >= 1.0, (i, sc[i])                            # never cheaper than the 3080
        assert sc[i][0] >= topo_sc[i][0] - 1e-9 and sc[i][1] >= topo_sc[i][1] - 1e-9, (i, sc[i], topo_sc[i])   # an upper reference: the topology scale is the lower bound
    assert sc[3][0] >= sc[2][0] - 1e-9                                                    # and the x4 is not cheaper than the x16
    line = [n for n in on.notes if n.startswith("FORMHP-CLASS-COST ON")][0]
    assert "UPPER bound" in line and "floor: raised to" in line
