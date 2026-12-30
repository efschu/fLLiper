# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode LA11 (CPU only): the V100 world member's SIZE comes from the plan gather (NVML of its own process), vram= is never the budget of a member rank.

Linie B showed that the host's NVML does not see the V100 and the external
join's size arrives only after the reserve plan; in member mode the size is the rank's own ``_card_total_mib`` gathered at ``formhp_prepare_process``.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from flliper.srt import formhp_construct as fc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

MEASURED = 16144    # what the V100's own NVML says (RF5B3 boot 885b1c9dcd: 'NVML total 16144 MiB')
OVERRIDE = 15000    # the operator's vram= (the launcher's number)
CARDS = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;"
         "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=1,{vram}bdf=0000:14:00.0;"
         "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=1,{vram}bdf=0000:11:00.0")
MEMBERS = json.dumps([{"mode": "scheduler", "tp_rank": 3, "bdf": "0000:14:00.0"}, {"mode": "scheduler", "tp_rank": 4, "bdf": "0000:11:00.0"}])


def _prepare(monkeypatch, vram_field):
    import flliper.srt.distributed as dist_mod
    import flliper.srt.layers.moe.formhp_transport as ft
    import flliper.srt.runtime_context as rc

    monkeypatch.setenv("FLLIPER_FOREIGN_RANKS", MEMBERS)
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_CARDS", CARDS.format(vram=vram_field))
    monkeypatch.setenv("FLLIPER_FORMHP_EXTERNAL_PEERS", "0")
    monkeypatch.setattr(fc.fw, "formhp_active", lambda: True)
    monkeypatch.setattr(dist_mod, "get_tp_group", lambda: SimpleNamespace())
    # (total, user reserve, statecache ok, why, granule) of every rank: the two V100 ranks report THEIR OWN NVML total
    monkeypatch.setattr(ft, "bounded_gather_object", lambda g, o, label, **kw: [(32607, 0, False, "x", 0), (20480, 0, False, "x", 0), (20480, 0, False, "x", 0),
                                                                                  (MEASURED, 0, False, "x", 0), (MEASURED, 0, False, "x", 0)])
    monkeypatch.setattr(fc, "_card_total_mib", lambda mr: 32607)
    monkeypatch.setattr(rc, "get_server_args", lambda: SimpleNamespace(model_path="", max_total_tokens=131072, context_length=262144, enable_multimodal=False))
    monkeypatch.setattr(fc, "_plan_draft_kv_gib", lambda mr: None)
    runner = SimpleNamespace(tp_size=5, tp_rank=0, gpu_id=0, is_draft_worker=False, _formhp_user_reserve_mib=lambda: 0)
    fc.reset_join_static()
    try:
        return fc.formhp_prepare_process(runner)
    finally:
        fc.set_process_boot(None)


@pytest.mark.parametrize("vram_field", ["vram=%d," % OVERRIDE, ""], ids=["vram_override_given", "no_vram_at_all"])
def test_the_members_budget_is_the_gathered_nvml_total_never_vram(monkeypatch, vram_field):
    boot = _prepare(monkeypatch, vram_field)
    assert boot.inputs.budgets_mib[3] == boot.inputs.budgets_mib[4] == MEASURED, "the member's budget is its own NVML total from the gather"
    assert len(boot.inputs.budgets_mib) == 5 and boot.inputs.external_cards == 2
    assert OVERRIDE not in boot.inputs.budgets_mib


def test_the_plan_of_the_member_cards_has_no_vram_dependence(monkeypatch):
    a = _prepare(monkeypatch, "vram=%d," % OVERRIDE)
    b = _prepare(monkeypatch, "")
    assert a.plan.cards[3].budget_mib == b.plan.cards[3].budget_mib and a.plan.slots == b.plan.slots, "vram= changes nothing about the rank-side plan"


def test_the_member_seats_are_static_only_with_the_la11_switch(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_V100_MEMBER_SWAPS", "0")   # LA12: swaps ON is the default; =0 is the named LA11 state
    _prepare(monkeypatch, "")
    try:
        got = fc.join_static_seats()
        assert sorted(got) == [2, 3] and all("MEMBER_SWAPS=0" in v for v in got.values()), got   # seat = rank - 1: ranks 3 and 4
    finally:
        fc.reset_join_static()


# ---------------------------------------------------------------------------------------------------------------- E7: the 1cat tier experts
class _Lib:
    def __init__(self, rows):
        self.experts = {i: list(range(n)) for i, n in enumerate(rows)}


@pytest.fixture
def onecat(monkeypatch):
    saved = dict(fc._ONECAT)
    fc._ONECAT.clear()
    yield fc._ONECAT
    fc._ONECAT.clear()
    fc._ONECAT.update(saved)


def _boot(slots):
    return SimpleNamespace(num_layers=len(slots), slots_of=lambda role, o: slots[o])


def test_the_tier_experts_are_the_adapter_over_the_built_library_static_only_with_the_switch(onecat, monkeypatch):
    ad = SimpleNamespace()
    onecat["lib"], onecat["experts"] = _Lib([4, 4, 3]), ad
    got = fc._onecat_tier_experts(_boot([4, 4, 3]), "peer3", 3)
    assert got is ad and ad.swap_static is False, "LA12: the member takes the swaps by default"
    monkeypatch.setenv("FLLIPER_FORMHP_V100_MEMBER_SWAPS", "0")
    fc._onecat_tier_experts(_boot([4, 4, 3]), "peer3", 3)
    assert ad.swap_static is True


def test_a_missing_library_and_a_plan_mismatch_are_named_refusals(onecat):
    with pytest.raises(fc.FormhpConstructError, match="library is missing"):
        fc._onecat_tier_experts(_boot([4]), "peer3", 3)
    onecat["lib"], onecat["experts"] = _Lib([4, 5]), SimpleNamespace()
    with pytest.raises(fc.FormhpConstructError, match="layer ordinal 1: the 1cat library holds 5 expert rows, the plan gave this tier 4 slots"):
        fc._onecat_tier_experts(_boot([4, 4]), "peer4", 4)


def test_construct_rank_has_no_halt_any_more_and_a_marlin_card_keeps_its_arenas():
    src = open(fc.__file__).read()
    assert "LA10 ends here" not in src and "experts: Any = _onecat_tier_experts(boot, role, rank)" in src
    a = src.index("arenas = MarlinArenas.from_model_layers(moe_blocks)")
    b = src.rindex("if _prof_r is not None and _prof_r.kernel_lib != \"sglang\":", 0, a)
    assert 0 < a - b < 1800, "the Marlin arenas sit in the else branch of the 1cat test"


# ---------------------------------------------------------------------------------------------------------------- construct_peer without a Marlin data plane
def _peer_stubs(monkeypatch, experts, mailbox):
    seen = {}

    class _Ctl:
        def __init__(self, ex, tmap, cells, data=None):
            seen["data"] = data

    class _Rt:
        def __init__(self, *a, **k):
            pass

    monkeypatch.setattr(fc, "PeerControl", _Ctl)
    monkeypatch.setattr(fc.fw, "FormhpPeerRuntime", _Rt)
    ex = SimpleNamespace(rank=3, geometry=SimpleNamespace(seat_of=lambda r: r - 1))
    boot = SimpleNamespace(tier_map=lambda *a, **k: object())
    fc.construct_peer(boot, "peer3", experts, ex, tier_map=object(), swap_mailbox=mailbox)
    return seen


def test_a_static_1cat_seat_gets_no_swap_data_plane_instead_of_the_marlin_refusal(monkeypatch):
    seen = _peer_stubs(monkeypatch, SimpleNamespace(swap_static=True), object())
    assert seen["data"] is None


def test_a_non_static_tier_without_arenas_is_still_refused_by_name(monkeypatch):
    with pytest.raises(fc.FormhpConstructError, match="needs the tier's Marlin arenas"):
        _peer_stubs(monkeypatch, SimpleNamespace(), object())


# ---------------------------------------------------------------------------------------------------------------- E8 / E14 wiring
def test_the_peer_branch_attaches_no_marlin_scratch_no_zc_and_no_born_arena_to_a_1cat_card():
    src = open(fc.__file__).read()
    a = src.index("FORMHP-PEER-SCRATCH rank %d role=%s: none")
    seg = src[a - 700:a + 900]
    assert 'kernel_lib != "sglang"' in seg and "book_peer_scratch" not in seg[:seg.index("elif use_cuda")]
    assert "_onecat_rank = bool(" in src and "if role != \"host\" and use_cuda and not _onecat_rank:" in src


def test_the_peer_graph_builds_with_the_process_card_profile_only_where_the_profile_carries_a_build(monkeypatch):
    import torch

    from flliper.srt import formhp_card_profile as cp
    from flliper.srt import formhp_peer_graph as pg

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cp, "current", lambda device=None: cp.SM70)
    assert pg.process_build_profile() is cp.SM70
    monkeypatch.setattr(cp, "current", lambda device=None: cp.SM86)
    assert pg.process_build_profile() is None, "a 3080 / 5090 process keeps the default build"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cp, "current", lambda device=None: cp.SM70)
    assert pg.process_build_profile() is None
    assert "peer_lib(process_build_profile())" in open(pg.__file__).read()
