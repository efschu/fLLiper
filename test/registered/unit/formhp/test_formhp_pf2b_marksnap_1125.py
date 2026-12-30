# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-marksnap-1125 (227): the state at a mark INSIDE a stage pass -- a copy per card at the block edge and a second send home.

no. The pass's
blocks are cut at the mark (the turn anchor's fork, an extra_buffer track cut inside the pass), the block that ends there carries ``F_SNAP``,
every card copies the request's GDN state behind that block and sends the copy home at the pass end behind the requests' own STATE_OUT."""

import types

import pytest
import torch


def test_227_a_block_ends_at_every_mark_and_carries_the_flag_every_rank_cuts_the_same():
    from flliper.srt import formhp_pf2b_passes as PS
    from flliper.srt import formhp_pf2b_program as PG

    ep = PS.EpisodePasses(2048, 48, episode=3)
    # the request's last pass: rows 67584..72584, the turn anchor's mark at 72000, the track cut at 72576
    pb = ep.pass_blocks([PS.PassReq("a", 5000, 67584, True)], last=False, cuts=[("a", 72000), ("a", 72576)])
    real = [(b.flags & PG.F_SNAP, [(s.length, s.pos0) for s in b.segs if s.req >= 0]) for b in pb.blocks]
    assert real == [(0, [(2048, 67584)]), (0, [(2048, 69632)]), (PG.F_SNAP, [(320, 71680)]), (PG.F_SNAP, [(576, 72000)]), (0, [(8, 72576)])]
    assert all(b.rows == 2048 for b in pb.blocks)                      # the short blocks are padded: no new form on a V100
    assert PG.snap_cuts(pb.blocks) == [(0, 72000), (0, 72576)] and PG.snap_request(pb.blocks[0]) is None
    assert pb.logit_rows == {pb.blocks[-1].seq: [(0, 7)]}             # the request's last row is still the logit row
    assert [PG.ArgBlock.unpack(b.pack()) for b in pb.blocks] == pb.blocks        # the flag travels in the block's header
    # a stage rank derives the pass from ITS batch (another rid) and the cuts of the host's manifest: the same bytes
    ep2 = PS.EpisodePasses(2048, 48, episode=3)
    pb2 = ep2.pass_blocks([PS.PassReq("slot-7", 5000, 67584, True)], last=False, cut_ordinals=PG.snap_cuts(pb.blocks))
    assert [b.pack() for b in pb2.blocks] == [b.pack() for b in pb.blocks]
    # no cut: the blocks of before
    ep3 = PS.EpisodePasses(2048, 48, episode=3)
    assert not any(b.flags & PG.F_SNAP for b in ep3.pass_blocks([PS.PassReq("a", 5000, 67584, True)], last=False).blocks)


def test_227_a_mark_at_a_whole_block_edge_only_flags_and_two_requests_cut_apart():
    from flliper.srt import formhp_pf2b_program as PG

    blocks = PG.micro_batch_blocks([[(0, 4096, 8192)]], 2048, 0, 48, grain=4, cuts=[[(0, 10240)]])
    assert [(b.rows, b.flags & PG.F_SNAP) for b in blocks] == [(2048, PG.F_SNAP), (2048, 0)]
    # two requests in one pass: the mark of the first cuts ITS rows; the block that ends there saves request 0, not request 1
    blocks = PG.micro_batch_blocks([[(0, 1000, 0), (1, 3000, 64)]], 2048, 0, 48, grain=4, cuts=[[(0, 640)]])
    assert [(b.rows, [s.req for s in b.segs], b.flags & PG.F_SNAP) for b in blocks] == [(640, [0], PG.F_SNAP), (2048, [0, 1], 0), (1312, [1], 0)]
    assert PG.snap_request(blocks[0]) == (0, 640)


def test_227_a_mark_outside_the_pass_or_off_the_grain_is_refused_by_name():
    from flliper.srt import formhp_pf2b_program as PG

    with pytest.raises(ValueError, match="outside its rows"):
        PG.micro_batch_blocks([[(0, 4096, 8192)]], 2048, 0, 48, grain=4, cuts=[[(0, 8192)]])        # the prefix itself: nothing to save
    with pytest.raises(ValueError, match="outside its rows"):
        PG.micro_batch_blocks([[(0, 4096, 8192)]], 2048, 0, 48, grain=4, cuts=[[(0, 12292)]])
    with pytest.raises(ValueError, match="QSA grain"):
        PG.micro_batch_blocks([[(0, 4096, 8192)]], 2048, 0, 48, grain=4, cuts=[[(0, 9001)]])
    with pytest.raises(ValueError, match="not in pass"):
        PG.micro_batch_blocks([[(0, 4096, 8192)]], 2048, 0, 48, grain=4, cuts=[[(5, 9000)]])


class _Pools:
    """Two GDN layers' state: per layer (conv, temporal), [slots, ...]."""

    def __init__(self, layers, slots=3):
        self.st = {l: (torch.zeros(slots, 4), torch.zeros(slots, 2, 2)) for l in layers}

    def state_of(self, l):
        return self.st[int(l)]

    def kv_of(self, l):
        raise AssertionError("no K/V in a state payload")


def test_227_the_3080_stage_copies_the_state_behind_the_flagged_block_and_sends_it_behind_the_requests_own():
    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt import formhp_pf2b_passes as PS
    from flliper.srt import formhp_pf2b_program as PG
    from flliper.srt import formhp_pf2b_stagesvc as SV

    pools = _Pools([28, 29])
    sent = []
    ep = PS.EpisodePasses(2048, 48, episode=1)
    pb = ep.pass_blocks([PS.PassReq("a", 5000, 67584, True)], last=False, cuts=[("a", 72000)])
    seg = types.SimpleNamespace(gdn=[28, 29], attn=[], li=2, l0=27, l1=30, first=False, last=False)

    def block(sg, blk, _pb):
        # the layers advance the request's state by the block's REAL rows (slot 1 = the request)
        n = sum(s.length for s in blk.segs if s.req >= 0)
        for l in sg.gdn:
            pools.st[l][0][1] += n
            pools.st[l][1][1] += n * (l - 27)

    st = types.SimpleNamespace(segs=[seg], pools=pools, should_stop=None, group=1, clock={"state_out": 0}, _state_in=lambda ords: None,
                               _state_idx=lambda o: torch.tensor([1]), _block=block,
                               _send_bytes=lambda kind, li, buf, arg=b"": sent.append((kind, li, buf.clone())))
    st._group_size = lambda: 1
    st._state_out = lambda ords: SV._RealStage._state_out(st, ords)
    SV._RealStage.run(st, pb)
    assert [(k, li) for k, li, _b in sent] == [("state", 2), ("state", 2)] and (st.clock["state_out"], st.clock["snap_out"]) == (1, 1)
    spec = EX.payload_spec([], [28, 29], pools.kv_of, pools.state_of, 0, 1, gdn_wb=True)
    own, snap = (EX.unpack_payload(b, spec) for _k, _li, b in sent)
    from flliper.srt.pdflip.p_layer_split import WB_SSM

    # the request's own payload: the state at the pass end (5000 rows); the second: the state at the mark (72000 - 67584 = 4416 rows)
    assert float(own[f"{WB_SSM}28.0"][0, 0]) == 5000.0 and float(snap[f"{WB_SSM}28.0"][0, 0]) == 4416.0
    assert float(own[f"{WB_SSM}29.1"][0, 0, 0]) == 10000.0 and float(snap[f"{WB_SSM}29.1"][0, 0, 0]) == 8832.0
    assert SV.manifest_cuts({"blocks": [b.pack() for b in pb.blocks]}) == [(0, 72000)] and SV.manifest_cuts({}) == []


def test_227_layer_by_layer_the_group_saves_each_layer_behind_its_own_run_of_the_flagged_block():
    from flliper.srt import formhp_pf2b_passes as PS
    from flliper.srt import formhp_pf2b_stagesvc as SV

    pools = _Pools([28, 29])
    ep = PS.EpisodePasses(2048, 48, episode=1)
    pb = ep.pass_blocks([PS.PassReq("a", 5000, 67584, True)], last=False, cuts=[("a", 72000)])
    seg = types.SimpleNamespace(gdn=[28, 29])
    st = types.SimpleNamespace(segs=[seg], pools=pools, _state_idx=lambda o: torch.tensor([1]))
    flagged = pb.blocks[2]
    # the group's order: layer 28 over every block, then layer 29 -- when 29 runs the flagged block, 28 stands at the group's end already
    for l in (28, 29):
        for blk in pb.blocks:
            pools.st[l][0][1] += sum(s.length for s in blk.segs if s.req >= 0)
            if blk is flagged:
                SV._RealStage._snap_take(st, blk, (l,))
    got = st._snaps[flagged.seq]
    assert sorted(got) == [28, 29] and float(got[28][0][0, 0]) == 4416.0 and float(got[29][0][0, 0]) == 4416.0
    assert float(pools.st[28][0][1, 0]) == 5000.0


def test_227_the_v100_stage_copies_behind_the_flagged_block_and_sends_the_copy_behind_the_requests_own():
    from flliper.srt import formhp_pf2b_compute_1cat as C1
    from flliper.srt import formhp_pf2b_passes as PS

    cls = next(c for c in vars(C1).values() if isinstance(c, type) and "_state_out" in vars(c) and "_bsend" in dir(c))
    st = cls.__new__(cls)
    sent = []
    st.spec = types.SimpleNamespace(state_out_link=object(), g={})
    st.gdn_layers = [36]
    st.pages = types.SimpleNamespace(slot_of=lambda o: 0 if o >= 0 else 1)
    st.pools = types.SimpleNamespace(conv={36: torch.zeros(2, 4, dtype=torch.float16)}, ssm={36: torch.zeros(2, 4, dtype=torch.float32)})
    st.stats = {"state_out": 0}
    st._bsend = lambda link, payload: sent.append(payload.clone())
    orig = C1.kv_payload_spec
    C1.kv_payload_spec = lambda *a, **k: [(f"{C1.WB_SSM}36.0", None, None), (f"{C1.WB_SSM}36.1", None, None)]
    try:
        ep = PS.EpisodePasses(2048, 48, episode=1)
        pb = ep.pass_blocks([PS.PassReq("a", 5000, 67584, True)], last=False, cuts=[("a", 72000)])
        ctx = {}
        for blk in pb.blocks:
            st.pools.ssm[36][0] += sum(s.length for s in blk.segs if s.req >= 0)
            if blk.flags & C1._PG.F_SNAP:
                st._snap_take(ctx, blk)
        st._state_out([0, -1], ctx.get("snaps"))
    finally:
        C1.kv_payload_spec = orig
    assert len(sent) == 2 and st.stats == {"state_out": 1, "snap_out": 1}
    tail = lambda b: b.view(-1)[-16:].view(torch.float32)          # noqa: E731 -- the temporal state behind the conv window
    assert float(tail(sent[0])[0]) == 5000.0 and float(tail(sent[1])[0]) == 4416.0
