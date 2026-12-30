# SPDX-License-Identifier: Apache-2.0
"""A V100 that would keep the experts it is born with for as long as the server runs, although the exchange of experts is on, ends the start with the reason. RED before: a line in the log, and the server ran like
that (GGUF: ``note_join_static_seat``; an EXL3 model without a free row on its V100s: 577 427 moves in 81 minutes, none of or onto a V100)."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import test_formhp_einecode_la12b_plan_1114 as PLAN  # noqa: E402
import test_formhp_v100_formats_1107 as FT  # noqa: E402
import test_formhp_xchg_batch_five_1223 as F5  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_construct as FC  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_heat_order as HO  # noqa: E402
from flliper.srt.layers.moe import formhp_onecat_tier as OT  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
_world = pytest.fixture(autouse=True)(F5._world.__wrapped__ if hasattr(F5._world, "__wrapped__") else F5._world)
_ledger = pytest.fixture(autouse=True)(PLAN._no_ledger_leak.__wrapped__ if hasattr(PLAN._no_ledger_leak, "__wrapped__") else PLAN._no_ledger_leak)
VA, VB = F5.VA, F5.VB
SWITCHES = ("FLLIPER_FORMHP_V100_MEMBER_SWAPS", "FLLIPER_FORMHP_SWAPS", "FLLIPER_FORMHP_XCHG_V100")


# ---------------------------------------------------------------------------------------------------------------------------------- before a weight is read: the format
@pytest.mark.parametrize("rank", [0, 1, 3])
def test_a_format_a_v100_cannot_exchange_ends_the_start_on_every_rank(monkeypatch, rank):
    seen = []
    monkeypatch.setattr(OT, "member_swaps_refusal", lambda d: seen.append(d) or "format int4: no member swap data plane for it")
    monkeypatch.setattr(FC, "solve_boot_plan", lambda i: pytest.fail("the plan of a start that has ended"))
    with pytest.raises(FC.FormhpConstructError, match=r"FORMHP-V100-FIXED: .*seats \[2, 3\] would keep the ones they start with .*format int4: no member swap data plane.* FLLIPER_FORMHP_V100_MEMBER_SWAPS=0 is the word"):
        PLAN._prepare(monkeypatch, rank, PLAN._env_of_rank(rank))
    assert seen and FC.join_static_seats() == {}


@pytest.mark.parametrize("name", SWITCHES)
def test_a_start_that_asks_for_it_runs(monkeypatch, name):
    monkeypatch.setattr(OT, "member_swaps_refusal", lambda d: "format int4: no member swap data plane for it")
    monkeypatch.setenv(name, "0")
    assert FC.v100s_fixed_on_purpose() == f"{name}=0"
    env = {**PLAN.SERVER_ENV, name: "0"}
    assert PLAN._prepare(monkeypatch, 0, env).inputs.external_cards == 2 and sorted(FC.join_static_seats()) == [2, 3]


def test_the_formats_of_today(tmp_path):
    """GGUF and EXL3 give their V100s an exchange; int4 has none for them."""
    (tmp_path / "g").mkdir()
    d, _bank = FT._mk_dir(tmp_path / "g", [(FT.QT.Q4_K, FT.QT.Q4_K, FT.QT.Q6_K)], 256, 256, 4, 2)
    FT._int4_checkpoint(str(tmp_path / "i"), 128, 64, 4, 2, 1, 32, True, torch.Generator().manual_seed(1))
    assert {"nvfp4", "exl3", "gguf"} <= set(OT.MEMBER_SWAP_FORMATS)
    assert OT.member_static_note(d) is None and "int4" in OT.member_static_note(str(tmp_path / "i"))


def test_nobody_is_stopped_without_a_v100_or_a_reason():
    FC.no_fixed_v100((), "a reason")
    FC.no_fixed_v100((2, 3), None)
    FC.no_fixed_v100((2, 3), "")


def _start_of(monkeypatch, cards):
    """The first ``cards`` cards of the box as the whole world: nobody outside of it, no words about partner cards."""
    import flliper.srt.distributed as dist_mod
    import flliper.srt.layers.moe.formhp_transport as ft
    import flliper.srt.runtime_context as rc

    for name in PLAN.WATCHED:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(FC.fw, "formhp_active", lambda: True)
    monkeypatch.setattr(dist_mod, "get_tp_group", lambda: NS())
    monkeypatch.setattr(ft, "bounded_gather_object", lambda g, o, label, **kw: [(t, 0, False, "x", 0) for t in PLAN.TOTALS[:cards]])
    monkeypatch.setattr(FC, "_card_total_mib", lambda mr: PLAN.TOTALS[0])
    monkeypatch.setattr(rc, "get_server_args", lambda: NS(model_path="", max_total_tokens=131072, context_length=262144, enable_multimodal=False))
    monkeypatch.setattr(FC, "_plan_draft_kv_gib", lambda mr: None)
    FC.reset_join_static()
    try:
        return FC.formhp_prepare_process(NS(tp_size=cards, tp_rank=0, gpu_id=0, is_draft_worker=False, _formhp_user_reserve_mib=lambda: 0))
    finally:
        FC.set_process_boot(None)


def test_a_start_whose_v100s_are_left_out_is_as_before(rig, monkeypatch):
    """The 95B with its V100s switched off: the exchange is on, three cards are the world. What a V100 could not exchange is nobody's business there, neither before a weight is read nor behind the wiring."""
    monkeypatch.setattr(OT, "member_swaps_refusal", lambda d: "format int4: no member swap data plane for it")
    assert FC.v100s_fixed_on_purpose() == ""
    boot = _start_of(monkeypatch, 3)
    assert boot is not None and boot.inputs.external_cards == 0 and len(boot.inputs.budgets_mib) == 3 and FC.join_static_seats() == {}
    w, chain = rig
    chain()                                                                                   # (nobody names a V100 for the exchange)
    FC._no_v100_left_out(w.d, _cards()[:2])


def test_a_model_without_these_experts_is_not_asked(monkeypatch):
    """The 27B: no experts on several cards, no exchange, no V100."""
    monkeypatch.setattr(FC.fw, "formhp_active", lambda: False)
    for name in ("no_fixed_v100", "_no_v100_left_out"):
        monkeypatch.setattr(FC, name, lambda *a, _n=name, **k: pytest.fail(f"{_n} was asked"))
    one = NS(tp_size=2, tp_rank=0, gpu_id=0, is_draft_worker=False)
    assert FC.formhp_prepare_process(one) is None and FC.construct_for_model_runner(one) is None


# ---------------------------------------------------------------------------------------------------------------------------------- behind the wiring: who really takes part
V100 = dict(kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", vram_mib=16144)


def _cards(**first):
    return (topo.PeerCard(name="3080a", link_gbs=20.0), topo.PeerCard(name="3080b", link_gbs=20.0), topo.PeerCard(name="v100a", link_gbs=11.1, **{**V100, **first}), topo.PeerCard(name="v100b", link_gbs=3.3, **V100))


@pytest.fixture
def rig(monkeypatch):
    def chain(*v100):
        monkeypatch.setattr(SC.CascadeSwapDriver, "lend_chain", lambda self, drv_order=True: NS(t3080=(F5.P1, F5.P2), v100=tuple(v100)))

    chain(VA, VB)
    return F5.Five(monkeypatch, seed=1), chain


def test_with_the_whole_chain_the_start_goes_on(rig):
    FC._no_v100_left_out(rig[0].d, _cards())


def test_a_v100_nobody_names_ends_the_start(rig, monkeypatch):
    w, chain = rig
    chain(VB)
    with pytest.raises(FC.FormhpConstructError, match=r"the V100s at the seats \[2\] would keep .*seat 2: neither a room nor a free row of its own"):
        FC._no_v100_left_out(w.d, _cards())
    for own in ({"swaps": False}, {"prefill": False}):                                        # (the card's own words in FLLIPER_FORMHP_PEER_CARDS)
        FC._no_v100_left_out(w.d, _cards(**own))
    for name in SWITCHES:
        monkeypatch.setenv(name, "0")
        FC._no_v100_left_out(w.d, _cards())
        monkeypatch.delenv(name)
    monkeypatch.setattr(HO, "on", lambda: False)                                              # (with the RAM alone it does exchange)
    monkeypatch.setattr(BX.BufSwapHost, "_ram_only", lambda self, tiers: ([VA], []))
    FC._no_v100_left_out(w.d, _cards())


def test_a_v100_without_a_ring_of_records_ends_the_start(rig, monkeypatch):
    w, _ = rig
    monkeypatch.setattr(BX.BufSwapHost, "dst_refused", lambda self, t, v=None: "no record ring in this boot" if t == VB else None)
    with pytest.raises(FC.FormhpConstructError, match=r"seats \[3\] .*seat 3: no record ring in this boot"):
        FC._no_v100_left_out(w.d, _cards())


def test_a_v100_the_join_made_static_ends_the_start_with_the_joins_reason(rig, monkeypatch):
    w, _ = rig
    monkeypatch.setattr(SC, "static_partner_tiers", lambda drv: frozenset({VA}))
    FC.note_join_static_seat(2, "its payload is 7 B, the host's 8 B")
    try:
        with pytest.raises(FC.FormhpConstructError, match=r"seat 2: its payload is 7 B, the host's 8 B"):
            FC._no_v100_left_out(w.d, _cards())
    finally:
        FC.reset_join_static()


def test_a_card_without_experts_and_a_look_that_fails_end_nothing(rig, monkeypatch):
    w, chain = rig
    chain(VB)
    real = BX.takes_part
    monkeypatch.setattr(BX, "takes_part", lambda d: (lambda w_: (w_.n.update({VA: 0}), w_)[1])(real(d)))
    FC._no_v100_left_out(w.d, _cards())
    monkeypatch.setattr(BX, "takes_part", lambda d: 1 // 0)
    FC._no_v100_left_out(w.d, _cards())
    w.d._bufswap = None                                                                       # the cascade's place jobs move the experts
    FC._no_v100_left_out(w.d, _cards())
