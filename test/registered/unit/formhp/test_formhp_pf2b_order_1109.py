# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-runner-1108 REAL_RUNNER: the STAGE records (formhp_pf2b_order) over the control channel (formhp_control KIND_STAGE).

Pinned (CPU):
  * the order of a plan: src / dst = neighbour ranks, the host = input of the first / output of the last segment; a gap refuses;
  * ARM / GO / END cells round-trip exactly (incl. a prefix beyond 2^31); a torn ARM refuses;
  * the module's KIND_STAGE / CELL_WORDS / DEFAULT_MAX_CELLS ARE formhp_control's and its RANKS are formhp_pf2b_program's (imported, einecode S2); STAGE holds rounds;
  * peer_apply: no handler -> ARM refused, GO / END acked; a handler's refusal / exception is a NACK reason, never a raise;
  * in-process HostControl -> PeerControl: an ARM acked with the unchanged fingerprint (host_state "acked"), a refused ARM -> "nacked"
    (no divergence), GO reaches the handler with its pass;
  * v100_capable needs "pf2b_stage": 1 on every V100 handshake.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import importlib.util
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from flliper.srt import formhp_pf2b_order as O
from flliper.srt.layers.moe import formhp_control as ctl

SEGS = [("v100b", 0, 3), ("3080a", 3, 15), ("5090", 15, 36), ("v100a", 36, 37), ("3080b", 37, 48)]


def setup_function(_f):
    O.reset_for_tests()


def test_order_from_plan_neighbours_and_host_ends():
    o = O.order_from_plan(SEGS, 2048, 2, episode=7, prefix0=32768)
    assert [(s.card_rank, s.l0, s.l1, s.src_rank, s.dst_rank) for s in o.segments] == [
        (4, 0, 3, 0, 1), (1, 3, 15, 4, 0), (0, 15, 36, 1, 3), (3, 36, 37, 0, 2), (2, 37, 48, 3, 0)]
    assert o.host_layers() == [(15, 36)] and [s.idx for s in o.mine(3)] == [3]
    assert o.plan_segments() == SEGS
    with pytest.raises(O.OrderError, match="does not continue"):
        O.order_from_plan([("5090", 0, 10), ("3080a", 11, 48)], 2048, 2, episode=1)
    with pytest.raises(O.OrderError, match="no rank"):
        O.order_from_plan([("h100", 0, 48)], 2048, 2, episode=1)


def test_cells_round_trip_exactly():
    o = O.order_from_plan(SEGS, 4096, 2, episode=(1 << 30) - 3, prefix0=(1 << 33) + 5, kv_depth=4)
    c = O.arm_cells(o)
    assert c.dtype == np.int32 and c.shape == (7, 5)
    op, ep, back = O.decode(c, O.job_word(O.OP_ARM, o.episode))
    assert op == O.OP_ARM and ep == o.episode and back == o
    op, ep, go = O.decode(O.go_cells(5, 7, True), O.job_word(O.OP_GO, 9))
    assert (op, ep, go) == (O.OP_GO, 9, {"pass_no": 5, "n_blocks": 7, "last": True, "blocks": [], "logit_rows": {}})
    op, ep, end = O.decode(O.end_cells(O.END_BREAK), O.job_word(O.OP_END, 9))
    assert op == O.OP_END and end["reason_name"] == "break"
    torn = c[:-1]
    with pytest.raises(O.OrderError, match="segment cells"):
        O.decode(torn, O.job_word(O.OP_ARM, 1))
    with pytest.raises(O.OrderError, match="unknown"):
        O.job_word(7, 1)                                # op 0 is LEND since 09.11. (PF2b regions per episode)


def test_the_protocol_numbers_are_imported_not_restated_and_kind_matches():
    from flliper.srt import formhp_pf2b_program as PRG

    assert O.KIND_STAGE is ctl.KIND_STAGE and O.CELL_WORDS is ctl.CELL_WORDS and O.DEFAULT_MAX_CELLS is ctl.DEFAULT_MAX_CELLS
    assert O.RANKS is PRG.RANKS
    o = O.order_from_plan([("5090", 0, 8), ("v100a", 8, 16)], 1024, 2, episode=3)
    assert O.decode(O.arm_cells(o), O.job_word(O.OP_ARM, 3))[2] == o
    assert O.KIND_STAGE == 4 and "KIND_STAGE" in ctl.__all__
    assert ctl.kind_holds_rounds(ctl.KIND_STAGE)       # a GO is applied BEFORE the round it announces


def test_peer_apply_without_and_with_handler():
    arm = O.arm_cells(O.order_from_plan(SEGS, 2048, 2, episode=2))
    assert O.peer_apply(arm, O.job_word(O.OP_ARM, 2)) == "no stage service in this process"
    assert O.peer_apply(O.go_cells(0, 3, False), O.job_word(O.OP_GO, 2)) is None
    seen = []
    O.register_peer_handler(lambda op, ep, p: seen.append((op, ep, p)) or None)
    assert O.peer_apply(arm, O.job_word(O.OP_ARM, 2)) is None and seen[0][2].width == 2048
    O.register_peer_handler(lambda op, ep, p: "stage pool refused")
    assert O.peer_apply(arm, O.job_word(O.OP_ARM, 2)) == "stage pool refused"
    O.register_peer_handler(lambda op, ep, p: 1 / 0)
    assert "ZeroDivisionError" in O.peer_apply(arm, O.job_word(O.OP_ARM, 2))
    assert "malformed" in O.peer_apply(np.zeros((1, 5), np.int32), O.job_word(O.OP_ARM, 2))
    d = O.nack_detail(arm, O.job_word(O.OP_ARM, 2))
    assert d == (O.OP_ARM, 2, 0, arm.shape[0])


def _world():
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap
    from flliper.srt.layers.moe.formhp_transport import FabricTransport, InProcessFabric

    n_layers, n_exp = 2, 8
    base = dict(host_rank=0, peers=(1, 2), hidden_size=64, top_k=2, dtype_bytes=2, max_decode_rows=4,
                prefill_sub_chunk_rows=4, buffer_depth=2, layers_per_round=n_layers, window_bytes=1)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    geo = ctl.geometry_with_control(FormhpExchangeGeometry(**base), 64)
    fabric = InProcessFabric()
    ex = {r: FormhpExchangeV2(FabricTransport(fabric, r), geo, r, dtype=torch.bfloat16) for r in (0, 1, 2)}

    def tmap():
        return ExpertTierMap(torch.zeros((n_layers, n_exp), dtype=torch.uint8), torch.arange(n_exp, dtype=torch.int16).repeat(n_layers, 1),
                             torch.full((n_layers, n_exp), -1, dtype=torch.int32), device="cpu")

    host_map = tmap()
    host = ctl.HostControl(ex[0], 64)
    peers = {r: ctl.PeerControl(ex[r], tmap(), 64) for r in (1, 2)}
    return host, host_map, peers


def test_stage_records_over_the_control_channel():
    host, host_map, peers = _world()
    o = O.order_from_plan([("5090", 0, 1), ("3080a", 1, 2)], 4, 2, episode=11)
    got = []
    O.register_peer_handler(lambda op, ep, p: got.append((op, ep)) or None)
    why, job = O.host_send(host, host_map, O.OP_ARM, 11, O.arm_cells(o))
    assert why is None and job == O.job_word(O.OP_ARM, 11)
    assert O.host_state(host, job) == "pending"                      # nobody applied yet: never waits
    for p in peers.values():
        assert p.apply_pending() == 1
    assert O.host_state(host, job) == "acked" and got == [(O.OP_ARM, 11), (O.OP_ARM, 11)]
    why, job = O.host_send(host, host_map, O.OP_GO, 11, O.go_cells(0, 2, False))
    for p in peers.values():
        p.apply_pending()
    assert O.host_state(host, job) == "acked" and got[-1] == (O.OP_GO, 11)
    # a refusal: the peer NACKs, the host reads "nacked" -- no FormhpTierMapDivergence
    O.register_peer_handler(lambda op, ep, p: "no stage pool" if op == O.OP_ARM else None)
    why, job = O.host_send(host, host_map, O.OP_ARM, 12, O.arm_cells(o))
    for p in peers.values():
        p.apply_pending()
    assert O.host_state(host, job) == "nacked"
    # the channel carries the next record afterwards (END of the cancelled episode)
    why, job = O.host_send(host, host_map, O.OP_END, 12, O.end_cells(O.END_CANCEL))
    assert why is None
    for p in peers.values():
        p.apply_pending()
    assert O.host_state(host, job) == "acked"


def test_host_send_names_a_busy_channel():
    host, host_map, peers = _world()
    O.register_peer_handler(lambda op, ep, p: None)
    O.host_send(host, host_map, O.OP_GO, 1, O.go_cells(0, 1, False))
    why, job = O.host_send(host, host_map, O.OP_GO, 1, O.go_cells(1, 1, False))
    assert job == -1 and "not acked" in why


def test_v100_capable():
    assert O.v100_capable([{"pf2b_stage": 1}, {"pf2b_stage": 1}])[0]
    ok, why = O.v100_capable([{"pf2b_stage": 1}, {"rank": 4}])
    assert not ok and "4" in why and "v100 peer without stage" in why
    assert O.v100_capable([])[0]


def test_aux_cell_is_optional_and_round_trips():
    o = O.order_from_plan(SEGS, 2048, 2, episode=4, aux=True)
    c = O.arm_cells(o)
    assert c.shape == (8, 5) and int(c[-1, 0]) == -5
    assert O.decode(c, O.job_word(O.OP_ARM, 4))[2] == o and o.aux
    plain = O.order_from_plan(SEGS, 2048, 2, episode=4)
    assert O.arm_cells(plain).shape == (7, 5) and not O.decode(O.arm_cells(plain), O.job_word(O.OP_ARM, 4))[2].aux


def test_go_carries_the_manifest_and_logit_rows():
    from flliper.srt import formhp_pf2b_passes as PS

    ep = PS.EpisodePasses(1024, 48, episode=5)
    pb = ep.pass_blocks([PS.PassReq("a", 1500, 0, finishes=True), PS.PassReq("b", 700, 4096, finishes=True)], last=True)
    c = O.go_cells(pb.pass_no, len(pb.blocks), True, pb.blocks, pb.logit_rows)
    assert c.shape == (1 + O.BLOCK_CELLS * len(pb.blocks) + sum(len(v) for v in pb.logit_rows.values()), 5)
    op, e, go = O.decode(c, O.job_word(O.OP_GO, 5))
    assert go["blocks"] == pb.blocks and go["logit_rows"] == pb.logit_rows and go["last"] and go["n_blocks"] == len(pb.blocks)
    assert O.go_fits(c, 1024) and not O.go_fits(c, 2)
    bare = O.decode(O.go_cells(0, 3, False), O.job_word(O.OP_GO, 5))[2]
    assert bare["blocks"] == [] and bare["logit_rows"] == {}
    with pytest.raises(O.OrderError):
        O.decode(c[:-1], O.job_word(O.OP_GO, 5))


def test_arm_routes_and_length_round_trip():
    from flliper.srt import formhp_pf2b_program as P
    from flliper.srt import formhp_pf2b_regions as G
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry
    from flliper.srt.layers.moe.formhp_exchange_multi import MultiSenderGeometry

    assert O.KIND_CODES == G.KINDS
    base = FormhpExchangeGeometry(host_rank=0, peers=(1, 2, 3, 4), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=8,
                                  prefill_sub_chunk_rows=2048, buffer_depth=2, layers_per_round=48, window_bytes=256 << 20,
                                  prefill_partial_bytes=2, decode_partial_bytes=2, partial_slot_bytes=2)
    plan = G.plan_regions(MultiSenderGeometry(base=base, senders=(0, 1, 2, 3, 4)), SEGS, P.HandoffLayout(width=2048), ranks=O.RANKS,
                          tp_world=3, kv_rows=2048, requests=2)
    plan = G.plan_regions(MultiSenderGeometry(base=base, senders=(0, 1, 2, 3, 4)), SEGS, P.HandoffLayout(width=2048), ranks=O.RANKS,
                          tp_world=3, kv_rows=2048, requests=2, owners=(0, 1, 2, 3, 4))
    assert not hasattr(O, "routes_for_external") and not O.routes_for_v100(
        G.plan_regions(MultiSenderGeometry(base=base, senders=(0, 1, 2, 3, 4)), SEGS, P.HandoffLayout(width=2048), ranks=O.RANKS, tp_world=3,
                       kv_rows=2048, requests=2), 3)          # S5a: a V100 that is no owner has no route at all
    rts = O.routes_for_v100(plan, 3)
    assert rts and all(r.src >= 3 or r.dst >= 3 for r in rts)
    assert all(r.region_code == O.KIND_CODES.index(r.kind) >= 0 for r in rts)      # every route carries its kind code (the -1 of the external window is gone)
    assert any(r.region_code == O.KIND_CODES.index("hand") for r in rts)
    o = O.order_from_plan(SEGS, 2048, 2, episode=6, aux=True, routes=rts, rest_tokens=(1 << 32) + 7, max_ctx=262144)
    back = O.decode(O.arm_cells(o), O.job_word(O.OP_ARM, 6))[2]
    assert back == o and back.routes == rts and back.rest_tokens == (1 << 32) + 7 and back.max_ctx == 262144


def test_deferred_ack_of_a_stage_build():
    host, host_map, peers = _world()
    builds = []

    def handler(op, ep, p):
        if op == O.OP_ARM:
            b = O.StageBuild()
            builds.append(b)
            return b
        return None

    O.register_peer_handler(handler)
    o = O.order_from_plan([("5090", 0, 1), ("3080a", 1, 2)], 4, 2, episode=21)
    _w, job = O.host_send(host, host_map, O.OP_ARM, 21, O.arm_cells(o))
    for p in peers.values():
        assert p.apply_pending() == 1
    assert O.host_state(host, job) == "pending" and len(builds) == 2 and builds[0].job == job
    builds[0].finish()
    builds[1].finish()
    for p in peers.values():
        p.apply_pending()                                        # the next boundary acks
    assert O.host_state(host, job) == "acked"
    builds.clear()
    _w, job = O.host_send(host, host_map, O.OP_ARM, 22, O.arm_cells(o))
    for p in peers.values():
        p.apply_pending()
    builds[0].finish()
    builds[1].finish("stage pool refused", (1, 22, 0, 3))
    for p in peers.values():
        p.apply_pending()
    assert O.host_state(host, job) == "nacked"                  # a deferred refusal is a NACK, no divergence


def test_380_the_arm_carries_the_requests_yarn_stage_and_stage_1_is_the_wire_of_before():
    """(380) formhp-pf2b-yarnstage-1129, step 1: the staged-YaRN stage of the episode's request travels in the fifth word of the -9 cell. Stage 1
    writes 0 there -- byte for byte the ARM every stage card has read so far; a card that reads 0 (or no -9 cell) has stage 1."""
    kw = dict(episode=7, rest_tokens=262065, max_ctx=262080)
    o1 = O.order_from_plan(SEGS, 2048, 4, **kw)
    assert o1.rope_stage == 1
    row1 = [r for r in O.arm_cells(o1).tolist() if r[0] == O._H_LEN]
    assert row1 == [[O._H_LEN, 262065, 0, 262080, 0]]
    assert O.decode(O.arm_cells(o1), O.job_word(O.OP_ARM, 7))[2] == o1
    for stage in (2, 3, 4):
        o = O.order_from_plan(SEGS, 2048, 4, rope_stage=stage, **kw)
        row = [r for r in O.arm_cells(o).tolist() if r[0] == O._H_LEN]
        assert row == [[O._H_LEN, 262065, 0, 262080, stage]]
        back = O.decode(O.arm_cells(o), O.job_word(O.OP_ARM, 7))[2]
        assert back == o and back.rope_stage == stage
    # an order without a length still says its stage when it is not 1
    o = O.order_from_plan(SEGS, 2048, 4, episode=7, rope_stage=2)
    assert O.decode(O.arm_cells(o), O.job_word(O.OP_ARM, 7))[2].rope_stage == 2
    assert not [r for r in O.arm_cells(O.order_from_plan(SEGS, 2048, 4, episode=7)).tolist() if r[0] == O._H_LEN]
    with pytest.raises(O.OrderError):
        O.arm_cells(O.order_from_plan(SEGS, 2048, 4, episode=7, rope_stage=300))

