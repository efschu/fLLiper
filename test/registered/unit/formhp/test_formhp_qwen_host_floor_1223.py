# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223: the plan leaves enough experts of EVERY layer on the 5090 (FLLIPER_FORMHP_HOST_LAYER_FLOOR).

A layer with one expert there (Qwen boot 23.12.) could not give the tail of its arena back at its birth, and every layer behind it was born without virtual headroom. The search over the
layers knew only "one expert at least"; more room on the V100s made it empty the last layer to 33. Pinned here: where the number comes from, that no start and no move goes below it, that the
totals stay, and that a plan which never went below is the plan of before."""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_layerslots_1026 as LS  # noqa: E402
from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_layer_slots as ls  # noqa: E402
from flliper.srt import formhp_va_head as vh  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

ENV = "FLLIPER_FORMHP_HOST_LAYER_FLOOR"
EXPERT = 3 * (640 * 2560 // 2 + 640 * 2560 // 16)                                            # an NVFP4 expert of the Qwen: three matrices, 4-bit codes + one scale byte for 16 of them


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (ENV, "FLLIPER_FORMHP_VA_HEADROOM", "FLLIPER_FORMHP_VA_HEADROOM_MIB", "FLLIPER_FORMHP_VA_HEADROOM_MAX_ROWS"):
        monkeypatch.delenv(k, raising=False)


# -- the number --------------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_floor_is_where_the_smallest_field_gets_a_segment_of_its_own(monkeypatch):
    assert EXPERT == 2764800 and vh.head_rows_wanted(48 * EXPERT) == 130                      # "born with 130 virtual rows behind the plan's slots", device
    f = vh.layer_floor(EXPERT, 48 * EXPERT)
    assert f == 75
    row = 640 * 2560 // 16                                                                  # w2's scales, the smallest of the four fields
    assert (f + 130) * row >= vh.SHARED_SEGMENT_BYTES > (f - 1 + 130) * row
    monkeypatch.setenv("FLLIPER_FORMHP_VA_HEADROOM_MIB", "32768")
    assert vh.layer_floor(EXPERT, 48 * EXPERT) == 1                                         # 260 virtual rows: every field is large enough by them
    monkeypatch.setenv("FLLIPER_FORMHP_VA_HEADROOM", "0")
    monkeypatch.delenv("FLLIPER_FORMHP_VA_HEADROOM_MIB")
    assert vh.layer_floor(EXPERT, 48 * EXPERT) == 1                                         # nothing to unmap


# -- lifting -------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_lifting_keeps_the_total_and_takes_where_it_costs_least():
    h, g = np.array([1, 90, 60, 200]), np.full(4, 400)
    price = np.array([1.0, 5.0, 1.0, 3.0])                                                  # what an expert less costs, per layer
    out = ls.lift_host(lambda hh: -price * hh, h, g, 75, n_peers=2)
    assert out.tolist() == [75, 90, 75, 111] and out.sum() == h.sum()                       # all from layer 3: cheaper than layer 1
    same = np.array([80, 90, 75, 200])
    assert ls.lift_host(lambda hh: -price * hh, same, g, 75, n_peers=2).tolist() == same.tolist()
    tight = np.array([400, 30, 400, 400])                                                   # a layer whose GPU total leaves 28 for the host
    assert ls.lift_host(lambda hh: -price * hh, np.array([90, 10, 90, 90]), tight, 75, n_peers=2).tolist()[1] == 28
    assert ls.host_floor_of(5395, 48, 75) == 75 == ls.host_floor_of(4800, 48, 75) and ls.host_floor_of(4799, 48, 75) == 1 == ls.host_floor_of(0, 48, 75) and ls.host_floor_of(5395, 48, 1) == 1


# -- the search ------------------------------------------------------------------------------------------------------------------------------------------------------------
def _heat(L=12, E=512, seed=0):
    """Layers of very different concentration; the last one nearly flat: the host's experts bring least there."""
    rng = np.random.default_rng(seed)
    out = np.stack([rng.permutation(1.0 / np.arange(1, E + 1) ** a) for a in np.linspace(1.3, 0.4, L)])
    out[-1] = 1.0 + 1e-3 * rng.random(E)
    return out / out.sum(axis=1, keepdims=True) * 1e6


COSTS = ls.BranchCosts(host_fixed_us=45.4, host_us=0.2926, peer_fixed_us=65.45, peer_us=0.5545, cpu_fixed_us=118.4, cpu_us=64.52, rows=24, source="test")


def _plan(floor, costs=COSTS, host=112, peers=(200, 200), lend=0):
    h = _heat()
    L, E = h.shape
    units = {TIER_HOST: host * L, TIER_PEER1: peers[0] * L, TIER_PEER2: peers[1] * L}
    return ls.allocate_layer_slots(h, units, num_experts=E, uniform_slots={TIER_HOST: host, TIER_PEER1: peers[0], TIER_PEER2: peers[1], TIER_CPU: E - host - sum(peers)}, costs=costs,
                                   lend_rows_hint=lend, host_floor=floor), units


@pytest.mark.parametrize("costs", [COSTS, None])
@pytest.mark.parametrize("lend", [0, 200])
def test_no_layer_goes_below_the_floor_and_every_card_keeps_its_total(costs, lend):
    free, units = _plan(1, costs, lend=lend)
    low = int(free.counts[TIER_HOST].min())
    assert low < 75 and free.host_floor == ""                                                # the plan of before empties a layer
    kept, _ = _plan(75, costs, lend=lend)
    assert int(kept.counts[TIER_HOST].min()) >= 75
    assert "at least 75 experts of every layer on the host" in kept.host_floor and any("layer-slots host bound: at least 75" in x for x in ls.plan_lines(kept))
    assert kept.totals() == free.totals() and all(kept.totals()[t] <= units[t] for t in units)
    assert (sum(np.asarray(c) for c in kept.counts.values()) == 512).all()
    if costs is not None:                                                                    # the bound costs a little of the modelled window, never a landslide
        a, b = free.metrics["after_max_branch_us"], kept.metrics["after_max_branch_us"]
        assert b <= a * 1.03, (a, b)


def test_a_plan_that_never_went_below_is_the_plan_of_before():
    free, _ = _plan(1)
    low = int(free.counts[TIER_HOST].min())
    kept, _ = _plan(low)
    assert all((np.asarray(kept.counts[t]) == np.asarray(free.counts[t])).all() for t in free.counts)


def test_a_card_too_small_for_the_floor_keeps_the_plan_of_before_and_says_so():
    free, _ = _plan(1, host=90, peers=(200, 200))
    kept, _ = _plan(75, host=90, peers=(200, 200))
    assert all((np.asarray(kept.counts[t]) == np.asarray(free.counts[t])).all() for t in free.counts)
    assert kept.host_floor.startswith("none: 75 a layer were asked, the card holds 1080 in 12 layers")


# -- the boot plan ---------------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_real_boot_plan_asks_for_it(monkeypatch, tmp_path):
    prior = LS._prior(tmp_path)
    asked, real = [], ls.allocate_layer_slots
    monkeypatch.setattr(ls, "allocate_layer_slots", lambda *a, **kw: asked.append(kw["host_floor"]) or real(*a, **kw))

    def host(cards, floor=None):
        with monkeypatch.context() as m:
            if floor is not None:
                m.setenv(ENV, str(floor))
            lp = fc.solve_boot_plan(fc.BootInputs(budgets_mib=cards, heat_prior=prior)).layer_plan
        return np.asarray(lp.counts[TIER_HOST]), lp.host_floor

    small, said = host(LS.CARDS)
    assert asked[-1] == 75 and said.startswith("none: 75 a layer were asked")                # the reference three cards hold 65 a layer here: the plan of before
    assert (small == host(LS.CARDS, 1)[0]).all() and asked[-1] == 1
    five = (32607, 20480, 20480, 16144, 16144)
    d = json.load(open(prior))
    d["47"] = [1.0 + 1e-3 * (i % 7) for i in range(512)]                                     # a last layer without hot experts: the search empties it on the host, as on 23.12.
    json.dump(d, open(prior, "w"))
    free, said = host(five, 1)
    assert said == "" and int(free.min()) == int(free[47]) < 50 <= 0.75 * free.mean()
    kept, said = host(five, 50)
    assert int(kept.min()) == 50 == int(kept[47]) and kept.sum() == free.sum() and said.startswith("at least 50 experts of every layer")
    geo = fc.solve_boot_plan(fc.BootInputs(budgets_mib=five, heat_prior=prior)).inputs.geometry
    with monkeypatch.context() as m:
        m.setenv(ENV, "viel")
        assert fc._host_layer_floor(geo, 48) == 75

    from flliper.srt import formhp_expert_format as ef

    monkeypatch.setattr(ef._entry, "current", lambda: type("F", (), {"name": "mxfp4"})())
    monkeypatch.setattr(ef, "current", lambda: type("F", (), {"name": "mxfp4"})())
    assert fc._host_layer_floor(geo, 48) == 1                                # another format's arena has no virtual headroom
    monkeypatch.setattr(ef, "current", lambda: (_ for _ in ()).throw(RuntimeError("x")))
    assert fc._host_layer_floor(geo, 48) == 1
