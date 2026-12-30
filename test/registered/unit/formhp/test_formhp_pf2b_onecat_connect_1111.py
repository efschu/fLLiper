# SPDX-License-Identifier: Apache-2.0
"""formhp-prefill-pf2b-1111 step A: the PURE CONNECTORS of the SM70 stage runner on today's types -- spec_from_order / specs_from_order (StageOrder +
RegionPlan -> the StageSpecs of this card), manifest_from_pb (PassBlocks -> Manifest), OneCatRunner (what StageBuild.runner is). One code for host,
3080 and V100: no fixed card counts / names / indices in the expectations -- every expected value is derived from the SAME order /
plan_regions the builder reads (OR.RANKS, order.mine, EX.link_segments, EX._qsa_layers). Pinned:
  (a) one foreign-card stage: layers, kinds by layer family, li = the padded index, inbox layout, out.last only on the last segment, kv_link only
      with a QSA layer, state_out_link only with a GDN layer, every region field the named-reference dict form over the rp routes;
  (b) the refusals by name: missing hand route, QSA without rest_tokens, prefix without STATE_IN route -- each naming its route in the text;
  (c) several own segments -> several specs in segment order;
  (d) the same checks on a 3-card and a 5-card form;
  (e) manifest_from_pb: last stage -> out_rows from logit_rows, else None; F_LAST_OF_EPISODE on pb.last; seq counts;
  (f) OneCatRunner.run on a CPU V100Stage: a two-block pass runs through; should_stop -> _PassEnded after the first block; a queue_block error
      passes through."""

from __future__ import annotations

import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_pf2b_compute_1cat_1110 as T          # noqa: E402  (the stage tests' CPU doubles: FakeOps, ToyParts, spec_dict, blk, _accept)
import test_formhp_pf2b_compute_1cat_boot_1110 as B     # noqa: E402  (B._boot / B._episode: the boot capture with the fake adapter)

from flliper.srt import formhp_pf2b_compute_1cat as C1   # noqa: E402
from flliper.srt import formhp_pf2b_exec as EX           # noqa: E402
from flliper.srt import formhp_pf2b_order as OR          # noqa: E402
from flliper.srt import formhp_pf2b_passes as PS         # noqa: E402
from flliper.srt import formhp_pf2b_program as P         # noqa: E402
from flliper.srt import formhp_pf2b_regions as RG        # noqa: E402
from flliper.srt import formhp_pf2b_stagesvc as SS       # noqa: E402
from flliper.srt import formhp_pf2b_boot as BT           # noqa: E402
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry   # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


# ----------------------------------------------------------------------------------------------------------------------------------
# the reality-built order + region plan (the way test_formhp_pf2bowner_1110 / test_formhp_pf2b_regions_1108 build them)
# ----------------------------------------------------------------------------------------------------------------------------------
def _base(peers=(1, 2, 3, 4)):
    return FormhpExchangeGeometry(host_rank=0, peers=peers, hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=8,
                                  prefill_sub_chunk_rows=2048, buffer_depth=2, layers_per_round=48, window_bytes=256 << 20,
                                  prefill_partial_bytes=2, decode_partial_bytes=2, partial_slot_bytes=2)


def _rp(order):
    """The episode's region plan over the order's PADDED segment chain -- the same call formhp_pf2b_compute_1cat.build_stage makes."""
    ms = BT.all_owner_geometry(_base())
    padded, _pad = EX.link_segments(order.plan_segments())
    owners = tuple(sorted({int(s.card_rank) for s in order.segments} | set(range(3))))
    return RG.plan_regions(ms, padded, P.HandoffLayout(width=int(order.width), depth=int(order.depth)), ranks=OR.RANKS, tp_world=3,
                           host=EX.HOST, kv_depth=4, requests=int(order.max_reqs),
                           qsa=EX._qsa_layers(max(b for _c, _a, b in order.plan_segments())), owners=owners)


def _padded_index(order, seg):
    _padded, pad_in = EX.link_segments(order.plan_segments())
    return int(seg.idx) + pad_in


FORM3 = [("3080b", 0, 13), ("v100a", 13, 27), ("5090", 27, 48)]                       # three cards, the V100 stage in the middle
FORM5 = [("3080a", 0, 8), ("v100a", 8, 11), ("3080b", 11, 12), ("v100b", 12, 16), ("5090", 16, 48)]   # five cards, two V100 stages


def _order(plan, episode=11):
    return OR.order_from_plan(plan, 2048, 2, episode=episode, max_reqs=2, prefix0=8, rest_tokens=4096)


# ----------------------------------------------------------------------------------------------------------------------------------
# (a) one foreign-card stage: the fields the stage needs, derived not hardcoded
# ----------------------------------------------------------------------------------------------------------------------------------
def test_spec_from_order_of_a_foreign_stage_carries_the_family_kinds_the_padded_li_and_named_refs():
    order = _order(FORM3)
    me = int(OR.RANKS["v100a"])
    rp = _rp(order)
    sp = C1.spec_from_order(order, me, rp)
    seg = order.mine(me)[0]
    assert tuple(sp.layers) == (seg.l0, seg.l1)
    fam = EX._qsa_layers(max(b for _c, _a, b in order.plan_segments()))
    assert sp.kinds == tuple("qsa" if fam[l] else "gdn" for l in range(seg.l0, seg.l1))
    assert sp.li == _padded_index(order, seg)
    assert sp.card == C1.card_kind(me) and sp.rank == me and sp.episode == order.episode
    assert sp.inbox.layout.width == order.width and sp.inbox.layout.depth == order.depth
    host = int(order.segments[0].src_rank)
    # out.last: only the LAST segment (this one is mid-chain) -> False; here only that it is a bool, (c) pins True for the last segment
    assert sp.out.last is False
    # the QSA / GDN links follow the segment's layer family
    assert (sp.kv_link is not None) == any(fam[l] for l in range(seg.l0, seg.l1))
    assert (sp.state_out_link is not None) == any(not fam[l] for l in range(seg.l0, seg.l1))
    assert sp.state_in_link is not None                       # the episode starts with prefix0 > 0 and the rp lays the STATE_IN route
    # region fields: the small named-reference dicts over the rp route keys
    assert sp.inbox.region == {"credit": ["hand", seg.src_rank, me, sp.li]}
    assert sp.out.region == {"route": ["hand", me, seg.dst_rank, sp.li + 1], "side": "src"}
    assert sp.kv_link["region"] == {"route": ["kv", me, host, sp.li], "side": "src"}
    assert sp.state_out_link["region"] == {"route": ["state", me, host, sp.li], "side": "src"}
    assert sp.state_in_link["credit_region"] == {"credit": ["state", host, me, sp.li]}
    # S2: the bulk credit is the BULK_BAND + li block (kind "bulk"), words at 4 * k from the BLOCK start (offset 0); the credit words the stage WAITS on
    # are its own outgoing links' blocks (credit_wait), the hand-in credit is written block-relative too (inbox.offset 0)
    assert sp.bulk_credit["region"] == {"credit": ["bulk", host, me, sp.li]} and sp.bulk_credit["offset"] == 0
    assert sp.inbox.offset == 0
    assert sp.credit_wait["hand_out"] == {"credit": ["hand", me, seg.dst_rank, sp.li + 1]}
    assert ("kv" in sp.credit_wait) == (sp.kv_link is not None) and ("state_out" in sp.credit_wait) == (sp.state_out_link is not None)
    # every ROUTE-form ref names a route that stands in the plan (build_stage resolves it later over BootWindows.view)
    for ref in (sp.out.region, sp.kv_link["region"], sp.state_out_link["region"]):
        assert tuple(ref["route"]) in rp.routes, ref


# ----------------------------------------------------------------------------------------------------------------------------------
# (b) the refusals, each naming its route in the text
# ----------------------------------------------------------------------------------------------------------------------------------
def test_a_missing_hand_route_is_refused_by_name():
    order = _order(FORM3, episode=12)
    me = int(OR.RANKS["v100a"])
    rp = _rp(order)
    seg = order.mine(me)[0]
    li = _padded_index(order, seg)
    rp.routes.pop(("hand", seg.src_rank, me, li))
    with pytest.raises(C1.StageRefused) as ei:
        C1.spec_from_order(order, me, rp)
    assert f"('hand', {seg.src_rank}, {me}, {li})" in str(ei.value)


def test_qsa_layers_without_the_episode_length_are_refused_by_name():
    order = OR.order_from_plan(FORM3, 2048, 2, episode=13, max_reqs=2)      # rest_tokens 0 (= not given)
    rp = _rp(order)
    with pytest.raises(C1.StageRefused, match="rest_tokens"):
        C1.spec_from_order(order, int(OR.RANKS["v100a"]), rp)


def test_a_prefix_without_a_state_in_route_is_refused_by_name():
    order = _order(FORM3, episode=14)
    me = int(OR.RANKS["v100a"])
    rp = _rp(order)
    seg = order.mine(me)[0]
    li = _padded_index(order, seg)
    host = int(order.segments[0].src_rank)
    rp.routes.pop(("state", host, me, li))
    with pytest.raises(C1.StageRefused) as ei:
        C1.spec_from_order(order, me, rp)
    assert "STATE_IN" in str(ei.value) and f"('state', {host}, {me}, {li})" in str(ei.value)


# ----------------------------------------------------------------------------------------------------------------------------------
# (c) several own segments -> several specs, lane per segment in segment order
# ----------------------------------------------------------------------------------------------------------------------------------
def test_several_own_segments_answer_with_one_spec_per_segment_in_segment_order():
    plan = [("v100a", 2, 12), ("5090", 12, 22), ("v100a", 22, 32)]     # the planner keeps the PLE layer (index 1) off the V100 -- the spec's ple_layers default says so
    order = _order(plan, episode=15)
    me = int(OR.RANKS["v100a"])
    sps = C1.specs_from_order(order, me, _rp(order))
    mine = order.mine(me)
    assert len(sps) == len(mine) > 1
    expected = [(s.l0, s.l1, _padded_index(order, s), s.dst_rank == int(order.segments[0].src_rank) and s.idx == len(order.segments) - 1)
                for s in mine]
    assert [(sp.layers[0], sp.layers[1], sp.li, bool(sp.out.last)) for sp in sps] == expected


# ----------------------------------------------------------------------------------------------------------------------------------
# (d) generic over two shapes: the same checks for a 3-card and a 5-card order
# ----------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("plan", [FORM3, FORM5], ids=["3cards", "5cards"])
def test_the_same_checks_hold_for_every_stage_card_of_two_shapes(plan):
    order = _order(plan, episode=16)
    host = int(order.segments[0].src_rank)
    fam = EX._qsa_layers(max(b for _c, _a, b in order.plan_segments()))
    rp = _rp(order)
    ranks = []
    for s in order.segments:
        if s.card_rank not in ranks:
            ranks.append(s.card_rank)
    for me in ranks:
        # the HOST's own segment is served by the runtime loop (build_stage: b.host_layers over rt.serve_layer, not over a stage spec);
        # behind the last padded cell stands no hand-out route -- by design there is nothing to hand to after the episode's output
        if me == host:
            continue
        sps = C1.specs_from_order(order, me, rp)
        mine = order.mine(me)
        assert len(sps) == len(mine) >= 1
        for sp, s in zip(sps, mine):                            # lane j per segment, segment order
            assert tuple(sp.layers) == (s.l0, s.l1)
            assert sp.li == _padded_index(order, s)
            assert sp.kinds == tuple("qsa" if fam[l] else "gdn" for l in range(s.l0, s.l1))
            assert sp.inbox.layout.width == order.width and sp.inbox.layout.depth == order.depth
            assert bool(sp.out.last) == (s.dst_rank == host and s.idx == len(order.segments) - 1)
            assert (sp.kv_link is not None) == any(fam[l] for l in range(s.l0, s.l1))
            assert (sp.state_out_link is not None) == any(not fam[l] for l in range(s.l0, s.l1))


# ----------------------------------------------------------------------------------------------------------------------------------
# (e) manifest_from_pb over REAL PassBlocks
# ----------------------------------------------------------------------------------------------------------------------------------
def _pbs():
    eps = PS.EpisodePasses(8, 4, episode=3, max_reqs=2)
    pb1 = eps.pass_blocks([PS.PassReq("a", rows=8, prefix=0)], last=False)
    pb2 = eps.pass_blocks([PS.PassReq("a", rows=4, prefix=8, finishes=True)], last=True)
    return pb1, pb2


def test_manifest_from_pb_takes_the_logit_rows_only_on_the_last_stage_and_counts_the_seq():
    plain = types.SimpleNamespace(spec=C1.StageSpec.from_dict(T.spec_dict()))
    pb1, pb2 = _pbs()
    m1 = C1.manifest_from_pb(pb1, plain)
    assert m1.seq == 1 and m1.episode == plain.spec.episode and m1.flags == 0
    assert m1.blocks == tuple(pb1.blocks) and all(o is None for o in m1.out_rows)      # not the last stage: all rows go
    m2 = C1.manifest_from_pb(pb2, plain)
    assert m2.seq == 2 and plain._pass_ctr == 2 and m2.flags == P.F_LAST_OF_EPISODE    # pb.last -> the episode-end flag


def test_manifest_from_pb_of_a_last_stage_selects_the_logit_rows():
    od = dict(T.spec_dict()["out"], last=True)                                          # THIS stage is the episode's last
    stage = types.SimpleNamespace(spec=C1.StageSpec.from_dict(T.spec_dict(out=od)))
    _pb1, pb2 = _pbs()
    man = C1.manifest_from_pb(pb2, stage)
    expected = tuple(tuple(rr for _o, rr in pb2.logit_rows.get(b.seq, ())) for b in pb2.blocks)
    assert man.out_rows == expected
    assert any(len(o) for o in expected), "the finishing request must leave a logit row"


# ----------------------------------------------------------------------------------------------------------------------------------
# (f) OneCatRunner on the CPU V100Stage (the boot-captured stage, the compute_1cat tests' fakes)
# ----------------------------------------------------------------------------------------------------------------------------------
def _consume(st):
    """The frame's downstream consumed its inbox slots (the pattern of the stage tests' credit words): a re-used slot may land."""
    lay = st.spec.out.layout
    for slot in range(lay.depth):
        off = st.out_credit_off + lay.consumed_flag(slot)
        st.inbox_win.t[off: off + 4].view(torch.int32)[0] = 16


def _runner():
    bs, ops, _ad, _fac, _logs = B._boot()
    st = B._episode(bs, T.spec_dict(episode=4))
    st.open_windows()
    st.land_bulk()
    st.accept()
    ops.phase = "queue"
    return bs, ops, st, C1.OneCatRunner(bs, st)


def _pb(seq0=0):
    return PS.PassBlocks(pass_no=seq0, blocks=[T.blk(seq0, [(0, 0, 8, 0, 0)], pass_no=seq0),
                                               T.blk(seq0 + 1, [(0, 0, 4, 8, 8), (1, 4, 4, 0, 0)], pass_no=seq0)],
                          logit_rows={seq0: [(0, 7)]}, last=False)


def test_onecat_runner_runs_a_two_block_pass_and_finishes_it():
    _bs, _ops, st, run = _runner()
    assert run.should_stop is None
    _consume(st)
    line = run.run(_pb(0))
    assert line.startswith(C1.LINE) and "pass=1" in line and st.stats["passes"] == 1 and st._pass_ctr == 1
    _consume(st)
    run.run(_pb(2))
    assert st.stats["passes"] == 2 and st._pass_ctr == 2                     # the seq counts like the template's


def test_onecat_runner_stops_at_a_block_edge_when_the_host_ended_the_episode():
    _bs, _ops, st, run = _runner()
    _consume(st)
    calls = []

    def chk():
        calls.append(1)
        return len(calls) > 1                                                # the END lands after the first block

    run.should_stop = chk
    with pytest.raises(SS._PassEnded, match="ended the episode"):
        run.run(_pb(0))
    assert calls == [1, 1] and st.stats["passes"] == 0                       # the second block never queued, the pass never finished


def test_onecat_runner_passes_a_failing_queue_block_through():
    _bs, _ops, st, run = _runner()

    def boom(ctx, b, outs):
        raise RuntimeError("queue boom (test)")

    st.queue_block = boom
    _consume(st)
    with pytest.raises(RuntimeError, match="queue boom"):
        run.run(_pb(0))
