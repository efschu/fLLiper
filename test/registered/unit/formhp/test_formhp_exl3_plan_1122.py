# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (plan 1, CPU only): an external card at the class balance's floor holds nothing when the faster external cards have the room.

 Boots X3A19 .. X3A29: "peer3=1919/1919 [28..48] peer4=48/48 [1..1]".
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_layer_slots as ls  # noqa: E402
from flliper.srt.formhp_placement import TIER_HOST, peer_tier  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

E, L = 512, 48


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(fc.ENV_EXTERNAL_FLOOR_DROP, raising=False)


def test_a_card_at_the_floor_gives_its_experts_to_the_faster_card_with_room():
    # the boots' numbers in expert-layers: V100 x16 1919 of 5184 homes, V100 x4 at the floor (one per layer = 48)
    assert fc.drop_floor_shares([1919, 48], [5184, 5184], L) == [1967, 0]
    assert fc.drop_floor_shares([40, 1], [108, 108], 1) == [41, 0]                      # the same in experts per layer
    # above the floor: the balance wanted it there -- untouched
    assert fc.drop_floor_shares([1900, 67], [5184, 5184], L) == [1900, 67]
    assert fc.drop_floor_shares([2851, 2850], [4401, 4401], L) == [2851, 2850]            # the NVFP4 boots' split
    # no room on the faster card: the floor stands
    assert fc.drop_floor_shares([5184, 48], [5184, 5184], L) == [5184, 48]
    assert fc.drop_floor_shares([5150, 48], [5184, 5184], L) == [5150, 48]                # 34 free homes < 48
    # three external cards: the slowest gives to the next faster one, which then holds more than the floor and keeps it
    assert fc.drop_floor_shares([100, 48, 48], [400, 400, 400], L) == [100, 96, 0]
    assert fc.drop_floor_shares([390, 48, 400], [400, 400, 400], L) == [390, 48, 400]     # all or nothing: 10 free homes do not take 48 experts
    # the first external card has nobody faster beside it; a card that holds nothing stays empty; no balance ran (floor 0): nothing changes
    assert fc.drop_floor_shares([48, 1919], [5184, 5184], L) == [48, 1919]
    assert fc.drop_floor_shares([1967, 0], [5184, 5184], L) == [1967, 0]
    assert fc.drop_floor_shares([1919, 48], [5184, 5184], 0) == [1919, 48]


def test_the_switch_keeps_the_floor(monkeypatch):
    monkeypatch.setenv(fc.ENV_EXTERNAL_FLOOR_DROP, "0")
    assert fc.drop_floor_shares([1919, 48], [5184, 5184], L) == [1919, 48]


class _Balance:
    """An ``ExternalBalance`` that leaves the last card at the floor, as the EXL3 boots' class costs do."""

    def __init__(self):
        self.wm = SimpleNamespace(E=E)
        self.record = True
        self.last_calls = {}

    def split(self, caps, take, start, scale, seq=None):
        return (int(take) - int(scale), int(scale))


def test_fill_external_gives_the_floor_cards_share_to_the_x16_card_in_both_units():
    per_layers = (7725, 7442, 7442, 5184, 5184)                                           # expert-layers the five cards buy
    out = fc.fill_external(per_layers, 2, E * L, (), balance=_Balance())
    assert out == (7725, 7442, 7442, E * L - 22609, 0) and sum(out) == E * L             # 1967 on the x16 V100, none on the x4
    per_slots = (160, 155, 155, 108, 108)                                                 # experts per layer (the uniform counts)
    out = fc.fill_external(per_slots, 2, E, (), balance=_Balance())
    assert out == (160, 155, 155, 42, 0) and sum(out) == E
    # without a balance (the neutral capacity split) nothing is at a floor
    assert fc.fill_external(per_layers, 2, E * L)[3:] == (984, 983)


def test_the_layer_plan_carries_an_empty_external_tier():
    rng = np.random.default_rng(4)
    heat = rng.zipf(1.3, size=(L, E)).astype(np.float64)
    heat *= heat.sum(axis=1).max() / heat.sum(axis=1, keepdims=True)                      # routed counts: equal layer sums
    units = {TIER_HOST: 7725, peer_tier(0): 7442, peer_tier(1): 7442, peer_tier(2): 1967, peer_tier(3): 0}
    plan = ls.allocate_layer_slots(heat, units, num_experts=E, top_k=10, rows=(8,), source="test")
    c = plan.counts
    assert int(c[peer_tier(3)].sum()) == 0 and plan.metrics["zero_unit_tiers"] == 1.0
    assert int(c[peer_tier(2)].sum()) == 1967 and int(c[TIER_HOST].sum()) == 7725
    assert all(int(sum(int(c[t][l]) for t in units)) == E for l in range(L))             # every layer complete, nothing left for the CPU


# ---------------------------------------------------------------------------------------------------------------------------
# cost 1: the store's revision rule really fires, and an EXL3 boot without a store entry plans with its measured seed
# ---------------------------------------------------------------------------------------------------------------------------
def test_the_code_revision_is_read_from_what_the_boots_set(monkeypatch):
    """FINDING 22.11.: a served container sets neither FLLIPER_REV nor REV_NF -- every stored entry had ``rev: ""`` and "an entry of another
    revision carries nothing" never fired: the EXL3 store mixed 49 host lines of every image since the first boot into one fit."""
    from flliper.srt import formhp_tier_cost as tc

    for name in ("FLLIPER_REV", "REV_NF", "FLLIPER_FORMHP_VRAMLEDGER_REV", "HTSGLANG_REVISION_NF", "FLLIPER_REVISION_NF"):
        monkeypatch.delenv(name, raising=False)
    assert tc.code_rev() == ""
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_REV", "332b77a3d6")
    assert tc.code_rev() == "", "main-1224: the stores of the Qwen and the 95B were measured over many images, their starts set this name too: they keep them"
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_REV")
    monkeypatch.setattr(tc, "_exl3_boot", lambda: True)
    monkeypatch.setenv("FLLIPER_REVISION_NF", "d655d8f617b6aa1ba7dd88f6e7905735e406ddf4")      # another tree's revision in these containers: not read
    assert tc.code_rev() == ""
    monkeypatch.setenv("HTSGLANG_REVISION_NF", "332b77a3d6f9906bd5ee0f3e3d19f7a07dd0c057")
    assert tc.code_rev() == "332b77a3d6f9"
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_REV", "332b77a3d6")                          # what the start scripts set per boot
    assert tc.code_rev() == "332b77a3d6"
    monkeypatch.setenv("REV_NF", "abc")
    assert tc.code_rev() == "abc"
    monkeypatch.setenv("FLLIPER_REV", "def")
    assert tc.code_rev() == "def"


def test_an_exl3_boot_without_a_store_entry_plans_with_the_measured_seed(monkeypatch, tmp_path):
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt import formhp_tier_cost as tc

    monkeypatch.delenv("FLLIPER_FORMHP_TIER_COST_US", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_TIER_COST_FILE", str(tmp_path / "store.json"))        # a fresh store: no entry
    monkeypatch.setattr(ef, "current", lambda: SimpleNamespace(name="exl3"))
    c = ls.branch_costs("")
    assert (c.host_us, c.peer_us, c.cpu_us, c.host_fixed_us, c.peer_fixed_us, c.cpu_fixed_us, c.rows) == (2.3, 5.4, 400.0, 20.0, 52.0, 200.0, 8)
    assert c.source.startswith("seed: EXL3 kernels measured on this rig")
    p = tc.plan_costs("", str(tmp_path), (32607, 20480, 20480, 16144, 16144), rows_hint=24)
    assert (p.host_us, p.peer_us, p.host_fixed_us, p.peer_fixed_us) == (2.3, 5.4, 20.0, 52.0) and p.source.startswith("seed: EXL3")
    assert p.rows == 24, "the seed is priced at the boot's decode rows when they are known (the rule of every seed)"
    # an explicit override still comes first; every other format keeps the general seed
    monkeypatch.setenv("FLLIPER_FORMHP_TIER_COST_US", "1,2,3,4,5,6,8")
    assert ls.branch_costs("").source == "FLLIPER_FORMHP_TIER_COST_US"
    monkeypatch.delenv("FLLIPER_FORMHP_TIER_COST_US")
    monkeypatch.setattr(ef, "current", lambda: SimpleNamespace(name="nvfp4"))
    assert ls.branch_costs("").source.startswith("seed: formb21")

    def boom():
        raise RuntimeError("no boot format")

    monkeypatch.setattr(ef, "current", boom)
    assert ls.branch_costs("").source.startswith("seed: formb21")


# ---------------------------------------------------------------------------------------------------------------------------
# place 4: the boot's deal in the order of the head rule
# ---------------------------------------------------------------------------------------------------------------------------
def _deal(heat, caps, head, layer_caps=None, cold=()):
    from flliper.srt import formhp_placement as P

    heat = np.asarray(heat, np.float64).reshape(-1, len(heat[0]) if isinstance(heat[0], (list, tuple, np.ndarray)) else len(heat))
    L, E = heat.shape
    return P.deal_placement(heat, caps, E, L, heat_source="test", layer_capacity=layer_caps, cold_tiers=cold, head_share=head)


#: 12 experts, heat 400 200 100 80 60 50 40 30 20 10 6 4 (1000): the hotter ones of expert 1 carry 40 % < 50 %, those of expert 2 60 % -- the head is experts 0, 1
HEAT12 = [400, 200, 100, 80, 60, 50, 40, 30, 20, 10, 6, 4]


# ---------------------------------------------------------------------------------------------------------------------------
# cost 2: a store entry prices an EXL3 plan only when it is a measurement of this code's kernels
# ---------------------------------------------------------------------------------------------------------------------------
def _entry(host=(20.0, 2.5), peer=(60.0, 5.0), cpu=(200.0, 14.0), rev="abc123", rows=24):
    return {"boot": "541f89d15353", "rev": rev, "rows": rows,
            "host": {"fixed_us": host[0], "per_expert_us": host[1], "status": "fit"},
            "peer": {"fixed_us": peer[0], "per_expert_us": peer[1], "status": "fit"},
            "cpu": {"fixed_us": cpu[0], "per_expert_us": cpu[1], "status": "fit"}}


def _exl3_env(monkeypatch, rev="abc123"):
    from flliper.srt import formhp_expert_format as ef

    monkeypatch.setattr(ef, "current", lambda: SimpleNamespace(name="exl3"))
    for name in ("FLLIPER_REV", "REV_NF", "HTSGLANG_REVISION_NF", "FLLIPER_FORMHP_TIER_COST_US"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_REV", rev)


def test_the_entries_of_the_boots_of_this_morning_do_not_price_an_exl3_plan(monkeypatch):
    """X3A30's entry (X3A32's plan was priced with it) and X3A32's own."""
    from flliper.srt import formhp_tier_cost as tc

    _exl3_env(monkeypatch)
    why = tc.entry_unfit_for_plan(_entry(host=(93.74, 0.0), peer=(104.4, 0.8577), cpu=(212.3, 14.24)))
    assert why and "host fit 93.74+0/expert" in why and "2.3/expert" in why
    why = tc.entry_unfit_for_plan(_entry(host=(6.349, 4.1845), peer=(137.565, 0.0)))
    assert why and "peer fit 137.6+0/expert" in why, "a partner in before the 5090 looked reads as 'fixed, 0 an expert'"
    assert tc.entry_unfit_for_plan(_entry()) is None, "a fit near the kernels' curve prices the plan"
    assert tc.entry_unfit_for_plan(_entry(host=(20.0, 2.3 * 3.9), peer=(52.0, 5.4 / 3.9))) is None, "inside the factor"
    assert tc.entry_unfit_for_plan(_entry(host=(20.0, 2.3 * 4.2))) is not None


def test_an_entry_of_another_code_revision_prices_nothing(monkeypatch):
    from flliper.srt import formhp_tier_cost as tc

    _exl3_env(monkeypatch, rev="24212cf73d")
    why = tc.entry_unfit_for_plan(_entry(rev="e9d1672ae5"))
    assert why == "it is of code revision e9d1672ae5, this boot is 24212cf73d"
    assert tc.entry_unfit_for_plan(_entry(rev="24212cf73d")) is None
    assert tc.entry_unfit_for_plan(_entry(rev="")) is None, "an entry without a revision: the cost check alone (§51b's rule for unknown revisions)"


def test_every_other_format_plans_from_its_entry_as_before(monkeypatch):
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt import formhp_tier_cost as tc

    _exl3_env(monkeypatch, rev="24212cf73d")
    monkeypatch.setattr(ef, "current", lambda: SimpleNamespace(name="nvfp4"))
    assert tc.entry_unfit_for_plan(_entry(host=(93.74, 0.0), peer=(104.4, 0.0), rev="other")) is None


def test_the_plan_takes_the_seed_and_names_why_the_entry_was_left(monkeypatch, tmp_path):
    import json

    from flliper.srt import formhp_tier_cost as tc

    _exl3_env(monkeypatch)
    store = tmp_path / "store.json"
    monkeypatch.setenv("FLLIPER_FORMHP_TIER_COST_FILE", str(store))
    monkeypatch.setattr(tc, "plan_key", lambda model_dir, cards: "KEY")
    store.write_text(json.dumps({"KEY": _entry(host=(93.74, 0.0), peer=(104.4, 0.8577))}))
    c = tc.plan_costs("", "/model", (32607, 20480, 20480, 16144, 16144), rows_hint=24)
    assert (c.host_us, c.peer_us, c.host_fixed_us, c.peer_fixed_us, c.rows, c.key) == (2.3, 5.4, 20.0, 52.0, 24, "KEY")
    assert c.source.startswith("seed: EXL3 kernels measured on this rig") and "entry of boot 541f89d15353 NOT used" in c.source and "host fit 93.74+0/expert" in c.source
    store.write_text(json.dumps({"KEY": _entry()}))
    c = tc.plan_costs("", "/model", (32607, 20480, 20480, 16144, 16144), rows_hint=24)
    assert c.source.startswith("measured:") and (c.host_us, c.peer_us) == (2.5, 5.0), "a sound entry prices the plan"
