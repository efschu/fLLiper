# SPDX-License-Identifier: Apache-2.0
"""S5a step 4 (ein Code): the STAGE BUILDER of the 1Cat card profile (formhp_pf2b_compute_1cat.build_stage) on the shared stage service, CPU with fakes.

Risk 1 (7xc4d, 10.11.): the V100 are region owners AND senders of every episode (all_owner_geometry), but no V100 code answered a foreign stage sender's
window -- every stage episode with a 3080 stage would have waited for a V100 partial that never comes. The V100 now runs THE SAME owner service as a 3080
(formhp_pf2b_sender.make_owner_service), over its own expert tier (the profile hook ``set_expert_tier``), through THE SAME stage service:

  (1) an ARM of a plan whose stage cards are other cards builds the owner service for them (named foreign senders, framed_to) -- no stage compute here;
  (2) the card's tier is the ONLY V100-specific part: without it the ARM is refused "owner channel not wired", never a hang; without the device-ordered
      ops the same;
  (3) a segment of THIS card is refused by name (a graph capture in a running server is forbidden);
  (4) a plan without foreign stage senders needs no owner service and no tier (the 3-card plans without the V100 keep running);
  (5) the CAPABILITY (handshake field ``pf2b_owner``): 0 without the running service, 0 without a tier, 1 with both -- the field every card reports;
  (6) the tier wrapper serialises its callers (the library's prefill scratch buffers are shared between the owner chains and the peer's own path).
Mutants (each caught): tier ignored (the owner answers with zeros) -> (1b); the missing tier passes silently -> (2); capability constant 1 -> (5)."""

from __future__ import annotations

import dataclasses
import threading
import time
import types

import pytest
import torch

from flliper.srt import formhp_devorder as DO
from flliper.srt import formhp_pf2b_boot as BT
from flliper.srt import formhp_pf2b_compute_1cat as C1
from flliper.srt import formhp_pf2b_order as OR
from flliper.srt import formhp_pf2b_stagesvc as SV
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _geometry():
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry

    g0 = FormhpExchangeGeometry(host_rank=0, peers=(1, 2, 3, 4), hidden_size=64, top_k=2, dtype_bytes=2, max_decode_rows=8,
                                prefill_sub_chunk_rows=16, buffer_depth=2, layers_per_round=48, window_bytes=1 << 22,
                                prefill_partial_bytes=2, decode_partial_bytes=2, partial_slot_bytes=2)
    return dataclasses.replace(g0, window_bytes=int(max(g0.required_peer_window_bytes, g0.required_host_window_bytes)))


class _Boot:
    """BootWindows double: every route view / own window is a zero tensor of the asked size (the geometry's real sizes)."""

    tp_world = 3

    def __init__(self, ms):
        self.ms = ms

    def view(self, route, side):
        return torch.zeros(int(route.nbytes), dtype=torch.uint8)

    def own(self, kind):
        return torch.zeros(max(int(self.ms.required_owner_window_bytes(o)) for o in self.ms.owners) + 4096, dtype=torch.uint8)

    def zero_own(self, rank=None, *, sync=True):
        return 0


def _order(plan, episode=5):
    o = OR.order_from_plan(plan, 16, 2, episode=episode)
    # the V100 ranks are owners of this episode's regions (the ARM's part cells name them)
    parts = tuple(OR.PartCell(0, r, 0, 4096) for r in (3, 4))
    return dataclasses.replace(o, parts=parts)


def _svc(monkeypatch, rank=3, card="v100a", with_tier=True, devorder=True):
    ms = BT.all_owner_geometry(_geometry())
    bw = _Boot(ms)
    rt = types.SimpleNamespace(device=torch.device("cpu"), exchange=None)
    monkeypatch.setattr(DO, "available", lambda kind="cuda": bool(devorder))
    monkeypatch.setattr(BT, "get", lambda: bw)
    C1.set_expert_tier(None)
    calls = []
    if with_tier:
        C1.set_expert_tier(lambda layer, h, ids, w: calls.append((layer, h.clone(), ids.clone(), w.clone())) or torch.zeros(h.shape[0], 64, dtype=torch.float32))
    svc = SV.WorkerStageService(rt, rank=rank, card=card, host_rank=0, tp_world=3, build=C1.build_stage, windows_factory=lambda *a: bw)
    svc.arm_async = False
    svc.model_runner = types.SimpleNamespace()
    return svc, calls


@pytest.fixture(autouse=True)
def _clean():
    yield
    C1.set_expert_tier(None)
    SV.reset_for_tests()
    OR.reset_for_tests()


PLAN_3080 = [("5090", 0, 10), ("3080a", 10, 30), ("3080b", 30, 48)]            # no V100 stage: the V100 is only an owner of the 3080 senders' MoE
PLAN_V100 = [("5090", 0, 10), ("3080a", 10, 20), ("v100a", 20, 30), ("5090", 30, 48)]


def test_the_owner_service_of_the_card_is_built_for_the_foreign_stage_senders_and_answers_with_the_cards_tier(monkeypatch):
    from flliper.srt import formhp_pf2b_owner as OW
    from flliper.srt import formhp_pf2b_sender as SD

    svc, calls = _svc(monkeypatch)
    b = C1.build_stage(_order(PLAN_3080), svc)
    assert isinstance(b.owner, OW.OwnerService) and b.runner is None and b.sender is None
    assert sorted(b.sender_layers) == [1, 2] and b.owner.owner == 3 and sorted(b.owner.chains) == [0, 1, 2, 4]   # the foreign senders of rank 3
    assert b.owner_count == {1: 0, 2: 0} and b.host_layers == list(range(0, 10)) and b.ms is not None
    # (1b) a framed request of the 3080a (sender 1) lands in the owner window: the owner service hands it to THE CARD'S tier -- the hook the profile registered
    ms, ep = b.ms, 5
    h = torch.randn(3, 64).bfloat16()
    ids = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32)
    w = torch.rand(3, 2)
    SD.write_slot(b.owner.win, ms.owner_req_slot(3, 1, 0), SD.pack_request(12, 0, 0, h, ids, w), framed=True, round_=SD._round(ep, 0),
                  salt_=SD.req_salt(3, 1))
    win = OW.Window(sender=1, slot=0, use=1, rows=3, tag=(0, 12, 0, 0))
    b.owner.experts(win)
    assert len(calls) == 1 and calls[0][0] == 12
    assert torch.equal(calls[0][1], h) and torch.equal(calls[0][2], ids) and torch.equal(calls[0][3], w)
    b.owner.put_partial(win)                                         # the partial goes back through the same path as on a 3080 (no KeyError: the route exists)


def test_the_arm_through_the_shared_service_arms_and_names_the_owner_senders(monkeypatch):
    svc, _ = _svc(monkeypatch)
    why = svc.handler(OR.OP_ARM, 5, _order(PLAN_3080))
    assert why is None, why
    assert svc.armed and svc.built.owner is not None and sorted(svc.built.sender_layers) == [1, 2]


def test_without_the_cards_expert_tier_the_arm_is_refused_by_name_not_hung(monkeypatch):
    svc, _ = _svc(monkeypatch, with_tier=False)
    why = svc.handler(OR.OP_ARM, 5, _order(PLAN_3080))
    assert why is not None and "owner channel not wired" in why and "set_expert_tier" in why, why
    assert not svc.armed
    with pytest.raises(SV._ArmRefused, match="owner channel not wired"):
        C1.build_stage(_order(PLAN_3080), svc)


def test_without_the_device_ordered_ops_the_arm_is_refused_by_name(monkeypatch):
    svc, _ = _svc(monkeypatch, devorder=False)
    why = svc.handler(OR.OP_ARM, 5, _order(PLAN_3080))
    assert why is not None and "owner channel not wired" in why and "device-ordered" in why, why


def test_a_segment_of_this_card_is_refused_by_name_the_capture_rule(monkeypatch):
    svc, _ = _svc(monkeypatch)
    why = svc.handler(OR.OP_ARM, 5, _order(PLAN_V100))
    assert why is not None and "stage compute" in why and "no capture in a running server" in why and "boot only" in why, why
    assert not svc.armed
    assert "no capture in a running server" in C1.NO_STAGE_COMPUTE and "OWNER service" in C1.NO_STAGE_COMPUTE


def test_a_plan_without_foreign_stage_senders_needs_neither_owner_nor_tier(monkeypatch):
    svc, _ = _svc(monkeypatch, with_tier=False)
    b = C1.build_stage(_order([("5090", 0, 48)]), svc)
    assert b.owner is None and b.sender_layers == {} and b.runner is None


def test_the_owner_capability_is_the_running_service_plus_a_tier_plus_the_ops(monkeypatch):
    svc, _ = _svc(monkeypatch, with_tier=False)
    SV.reset_for_tests()
    assert C1.owner_capability() == 0                              # no running service in this process: never reported
    SV._SVC["svc"] = svc
    assert C1.owner_capability() == 0                              # a service but no expert tier: not an owner
    C1.set_expert_tier(lambda layer, h, ids, w: torch.zeros(1))
    assert C1.owner_capability() == 1 and C1.owner_capability(svc) == 1
    monkeypatch.setattr(DO, "available", lambda kind="cuda": False)
    assert C1.owner_capability() == 0                              # the stream ops are missing on this card
    SV.reset_for_tests()
    monkeypatch.setattr(DO, "available", lambda kind="cuda": True)
    assert C1.owner_capability() == 0                              # the service is gone again
    assert C1.OWNER_FIELD == "pf2b_owner"


def test_the_tier_wrapper_serialises_its_callers():
    state = {"in": 0, "max": 0}

    def slow(layer, h, ids, w):
        state["in"] += 1
        state["max"] = max(state["max"], state["in"])
        time.sleep(0.02)
        state["in"] -= 1
        return torch.zeros(1)

    C1.set_expert_tier(slow)
    t = C1.expert_tier()
    ths = [threading.Thread(target=lambda: t(0, torch.zeros(1), torch.zeros(1), torch.zeros(1))) for _ in range(6)]
    [x.start() for x in ths]
    [x.join() for x in ths]
    assert state["max"] == 1                                       # never two callers inside the library at once
    C1.set_expert_tier(None)
    assert C1.expert_tier() is None


def test_the_handshake_says_the_stage_compute_is_not_there_and_why():
    info = C1.stage_compute_info()
    assert info["stage_compute"] == 0 and "boot" in info["stage_compute_why"]


def test_the_card_profile_hands_this_builder_to_the_service_on_sm70():
    from flliper.srt import formhp_card_profile as CP

    assert CP.SM70.stage_builder() is C1.build_stage and CP.SM86.stage_builder() is SV.build_real


def test_the_v100_peer_reports_the_owner_capability_only_with_a_running_service_and_registers_its_library(monkeypatch):
    """The handshake field ``pf2b_owner`` of the V100 peer: from the SAME function every card uses; 0 when the service did not start (switched off / failed),
    0 without the stream ops, 1 with the service -- and the peer's expert library (``_partial`` with the prefill view) is the tier the owner service answers with."""
    from flliper.srt.layers.moe import formhp_v100_peer as vp

    seen = []
    fake_svc = types.SimpleNamespace(rt=types.SimpleNamespace(device=torch.device("cpu")), _end2_ready=lambda: False, reply_info=lambda: {"state": "listening"})
    cfg = dataclasses.asdict(_geometry())

    def stub():
        return types.SimpleNamespace(rank=3, dev=torch.device("cpu"), bdf="0000:41:00.0", reply={}, request_quiet=lambda r: None, g=_geometry(),
                                     _partial=lambda layer, h, ids, w, prefill: seen.append((layer, prefill)) or torch.zeros(1))

    monkeypatch.setattr(DO, "available", lambda kind="cuda": True)
    monkeypatch.setattr(SV, "install_seat", lambda **kw: fake_svc)
    p = stub()
    vp.V100Peer._start_stage(p, cfg)
    assert p.reply["pf2b_stage"] == 1 and p.reply["pf2b_owner"] == 1
    C1.expert_tier()(7, torch.zeros(1), torch.zeros(1), torch.zeros(1))
    assert seen == [(7, True)]                                      # the prefill view of the peer's library, as the peer's own prefill path
    monkeypatch.setattr(DO, "available", lambda kind="cuda": False)
    p = stub()
    vp.V100Peer._start_stage(p, cfg)
    assert p.reply["pf2b_stage"] == 1 and p.reply["pf2b_owner"] == 0
    monkeypatch.setattr(DO, "available", lambda kind="cuda": True)
    monkeypatch.setattr(SV, "install_seat", lambda **kw: None)       # FLLIPER_FORMHP_PF2B_STAGESVC=0: no service in this process
    p = stub()
    vp.V100Peer._start_stage(p, cfg)
    assert p.reply["pf2b_stage"] == 0 and p.reply["pf2b_owner"] == 0


def test_the_hosts_v100_weight_table_comes_from_the_compute_part_not_a_stale_proposal():
    """formhp_pf2b_v100w.load_table loads the table BY PATH: the shared compute part first (the old stage file goes in step 5 -- without this the host would fall back
    SILENTLY to the runner proposal and stream a table the V100 does not read)."""
    from flliper.srt import formhp_pf2b_v100w as W

    wt, src = W.load_table()
    assert src.startswith("v100-seat:") and src.endswith("formhp_pf2b_compute_1cat.py"), src
    assert [n for n, _s, _d in wt("gdn")][:2] and [n for n, _s, _d in wt("qsa")]
    assert [e[:2] for e in wt("gdn")] == [e[:2] for e in [(n, tuple(int(x) for x in sh)) for n, sh, _dt in C1.weight_table("gdn", C1.G)]]


def test_the_wire_names_of_the_compute_part_are_the_shared_objects_not_copies():
    """S5a step 4 (1.2 - 1.5): frame, program, exec, boot, link and kvint8 are IMPORTED -- one module instance, no by-path twin."""
    import sys

    from flliper.srt import formhp_kvint8 as KV
    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt import formhp_pf2b_frame as FR
    from flliper.srt import formhp_pf2b_link as LK
    from flliper.srt import formhp_pf2b_program as PG

    assert C1.Block is PG.ArgBlock and C1.Seg is PG.ReqSeg and C1.Layout is PG.HandoffLayout and C1.ARG_BYTES == PG.ARG_BYTES
    assert C1.framed_bytes is FR.framed_bytes and C1.frame_salt is FR.salt and C1.frame_round is FR.frame_round and C1.aux_salt is FR.aux_salt
    assert C1.load_frame() is FR and C1.load_program() is PG
    assert C1.framed_payload is LK._framed_payload and C1.kv_quantize_rows is KV.quantize_rows
    assert (C1.WB_K, C1.WB_QK, C1.WB_QS) == (PG.WB_K, PG.WB_QK, PG.WB_QS) and C1.HOST_CARD == EX.HOST and C1.BULK_BAND == BT.BULK_BAND
    assert not [k for k in sys.modules if k.endswith("_v100stage") and k.startswith("formhp_pf2b_")], "a by-path twin of a shared module is loaded"
    # the refusals keep the stage's type (the shared functions raise ValueError)
    with pytest.raises(C1.StageRefused):
        C1.credit_index("hand", 99)
    with pytest.raises(C1.StageRefused):
        C1.credit_index("nope", 1)
    with pytest.raises(C1.StageRefused):
        C1.bulk_credit_offset(99)
    with pytest.raises(C1.StageRefused):
        C1.link_segments([])
    with pytest.raises(C1.StageRefused):
        C1.byte_layout(8)
    with pytest.raises(C1.StageRefused):
        C1.kv_int8_row_bytes(2, 100)
    # the on-card argument bytes (a tensor) go through the shared payload builder
    L = C1.byte_layout(4096, framed=False)
    arg = torch.arange(C1.ARG_BYTES, dtype=torch.int64).to(torch.uint8)
    pay = C1.framed_payload(L, arg, torch.zeros(4, dtype=torch.uint8), None)
    assert torch.equal(pay[: C1.ARG_BYTES], arg)


def test_225c_the_v100_build_names_its_steps_with_their_time_like_the_3080_build(monkeypatch):
    """Z1D31 (c5a23000d2): "card=v100a episode=2 ARM total ms: build 945 | stream sync 0 (... named steps 0)" -- 0.9 s an episode on
    each V100 seat and no line said where (the 3080 build's steps stand in formhp_pf2b_stagesvc._ARM_MS). The V100 build writes the same table."""
    svc, _ = _svc(monkeypatch)
    SV._ARM_MS.clear()
    C1.build_stage(_order(PLAN_3080), svc)
    assert {"boot windows", "regions", "zero windows", "owner service"} <= set(SV._ARM_MS), sorted(SV._ARM_MS)
    assert all(v >= 0.0 for v in SV._ARM_MS.values())
    SV._ARM_MS.clear()
