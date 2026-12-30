# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-runner-1108 REAL_RUNNER F6: the host side of the V100 weights (formhp_pf2b_v100w) and its place in the swap builder.

Pinned (CPU):
  * the transforms (one source with realstage5): qgate = [q all | gate all | k | v] from per-head [q | gate] rows, gemma = 1 + w, hc_down =
    [down | inject | zero rows], reshape (C, 1, K) -> (C, K), A_log stays fp32; a quantized runtime weight is NAMED missing (its slot stays);
  * the layout = bulk_plan's weights part: table order, 256-B aligned offsets; params the table does not cover are listed;
  * ChunkPacker rebuilds the payload byte for byte from row ranges (alignment gaps zero), any chunk size;
  * BulkSender: chunk c framed into slot c % 2 with frame_round(episode, c) and BULK_SALT, arrive word = c // 2 + 1, a chunk of use u > 1 waits
    for the V100's credit u - 1; another episode's round does not verify (H2); BULK_SALT = formhp_pf2b_frame.salt(0, 0xB0);
  * the swap builder: a V100 segment gives a weights job (no refusal any more); start_v100_jobs streams it through the provider the V100 join
    registers, and refuses by name without one; the host's bulk credit words at BULK_BAND + li.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import types

import pytest
import torch
from torch import nn

from flliper.srt import formhp_pf2b_boot as BT
from flliper.srt import formhp_pf2b_frame as FR
from flliper.srt import formhp_pf2b_v100w as VW
from flliper.srt import formhp_pf2b_xfer as X

HQ, HD, H = 2, 4, 8          # tiny: 2 heads of 4, hidden 8
HKV = 2                      # pf2b-prefill-1111 hardening: more than one kv head (the qgate row count is exact now)


def small_table(kind):
    f16, f32 = "float16", "float32"
    if kind == "gdn":
        return [("gdn.qkvz", (6, H), f16), ("gdn.conv", (5, 3), f16), ("gdn.A_log", (3,), f32), ("hc_attn.down", (7, H), f16),
                ("hc_attn.norm", (H,), f16)]
    return [("qsa.qkv", (2 * HQ * HD + 2 * HKV * HD, H), f16), ("qsa.q_norm", (HD,), f16), ("router", (5, H), f16)]


def _mod(**params):
    m = nn.Module()
    for k, v in params.items():
        cur = m
        parts = k.split(".")
        for p in parts[:-1]:
            if not hasattr(cur, p):
                setattr(cur, p, nn.Module())
            cur = getattr(cur, p)
        setattr(cur, parts[-1], nn.Parameter(v, requires_grad=False))
    return m


def gdn_layer(seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)   # noqa: E731
    L = _mod(**{"linear_attn.in_proj_qkvz.weight": r(6, H).bfloat16(), "linear_attn.conv1d.weight": r(5, 1, 3).bfloat16(),
                "linear_attn.A_log": r(3), "attn_hyper_connection.input_mix_weight_down.weight": r(4, H).bfloat16(),
                "attn_hyper_connection.block_inject_weight.weight": r(2, H).bfloat16(), "attn_hyper_connection.hc_norm.weight": r(H).bfloat16(),
                "linear_attn.out_proj.weight": r(H, 4).bfloat16()})
    return L


def qsa_layer(seed=1, quant=False):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)   # noqa: E731
    L = _mod(**{"self_attn.qkv_proj.weight": r(2 * HQ * HD + 2 * HKV * HD, H).bfloat16(), "self_attn.q_norm.weight": r(HD).bfloat16(),
                "mlp.gate.weight": (r(5, H) * 10).to(torch.int8) if quant else r(5, H).bfloat16()})
    L.self_attn.num_heads, L.self_attn.head_dim, L.self_attn.num_kv_heads = HQ, HD, HKV
    return L


def test_transforms_layout_and_named_gaps():
    layers = [gdn_layer(), qsa_layer(quant=True)]
    ents, kinds, missing, end, unused = VW.layer_entries(layers, 10, small_table)
    assert kinds == ["gdn", "qsa"] and all(e.offset % 256 == 0 for e in ents)
    by = {e.key: e for e in ents}
    t = VW.full_tensor
    assert torch.equal(t(by["10/gdn.qkvz"]), layers[0].linear_attn.in_proj_qkvz.weight.half())
    assert torch.equal(t(by["10/gdn.conv"]), layers[0].linear_attn.conv1d.weight.reshape(5, 3).half())
    assert t(by["10/gdn.A_log"]).dtype == torch.float32
    hc = layers[0].attn_hyper_connection
    want = torch.cat([hc.input_mix_weight_down.weight.float(), hc.block_inject_weight.weight.float(), torch.zeros(1, H)]).half()
    assert torch.equal(t(by["10/hc_attn.down"]), want)
    assert torch.equal(t(by["10/hc_attn.norm"]), (1.0 + hc.hc_norm.weight.float()).half())
    w = layers[1].self_attn.qkv_proj.weight.float()
    qg = w[: 2 * HQ * HD].reshape(HQ, 2, HD, H)
    ref = torch.cat([qg[:, 0].reshape(HQ * HD, H), qg[:, 1].reshape(HQ * HD, H), w[2 * HQ * HD:]]).half()
    assert torch.equal(t(by["11/qsa.qkv"]), ref)                                    # D's qgate formula, row ranges or whole
    assert torch.equal(by["11/qsa.qkv"].rows(3, 11), ref[3:11])
    assert any(m.startswith("11/router") and "int8" in m for m in missing) and "11/router" not in by
    offs = [e.offset for e in sorted(ents, key=lambda e: e.offset)]
    assert by["11/qsa.q_norm"].offset < end and "10/linear_attn.out_proj.weight (8, 4) bfloat16" in unused


@pytest.mark.parametrize("chunk", [256, 1000, 1 << 20])
def test_packer_rebuilds_the_payload(chunk):
    ents, _k, _m, end, _u = VW.layer_entries([gdn_layer(), qsa_layer()], 0, small_table)
    payload = -(-end // 256) * 256
    ref = torch.zeros(payload, dtype=torch.uint8)
    for e in ents:
        b = VW.full_tensor(e).contiguous().view(torch.uint8).reshape(-1)
        ref[e.offset: e.offset + b.numel()] = b
    pk = VW.ChunkPacker(ents, payload, chunk=chunk)
    got = torch.zeros(payload, dtype=torch.uint8)
    buf = torch.empty(chunk, dtype=torch.uint8)
    for c in range(pk.n_chunks):
        n = pk.chunk(c, buf.fill_(0xAA))
        got[c * chunk: c * chunk + n] = buf[:n]
    assert torch.equal(got, ref)


def test_bulk_sender_frames_rounds_and_credits():
    assert VW.BULK_SALT == FR.salt(0, 0xB0)
    nb = 3000
    slot = -(-FR.framed_bytes(nb) // 64) * 64
    lane = torch.zeros(64 + 2 * slot, dtype=torch.uint8)
    credit = torch.zeros(BT.CREDIT_BLOCKS * BT.CREDIT_STRIDE, dtype=torch.uint8)
    off = BT.bulk_credit_offset(3)
    s = VW.BulkSender(lane, slot, credit, off, episode=77, timeout_s=0.2)
    chunks = [torch.randint(0, 255, (nb,), dtype=torch.uint8) for _ in range(3)]
    s.send(0, chunks[0])
    s.send(1, chunks[1])
    words = lane[:16].view(torch.int32)
    assert words[0].item() == 1 and words[1].item() == 1
    out = torch.empty(nb, dtype=torch.uint8)
    win1 = lane[64 + slot: 64 + 2 * slot]
    assert FR.receive(win1, nb, FR.frame_round(77, 1), VW.BULK_SALT, out, deadline_s=0.01) == 0 and torch.equal(out, chunks[1])
    assert bool(FR.verify(win1, nb, FR.frame_round(76, 1), VW.BULK_SALT).any())     # a previous episode's round never verifies
    with pytest.raises(Exception):
        s.send(2, chunks[2])                                                         # slot 0 not consumed yet (credit 0 < 1)
    credit[off: off + 4].view(torch.int32)[0] = 1                                    # the V100 consumed use 1 of slot 0
    s2 = VW.BulkSender(lane, slot, credit, off, episode=77, timeout_s=0.2)
    s2.send(2, chunks[2])
    assert words[0].item() == 2
    win0 = lane[64: 64 + slot]
    assert FR.receive(win0, nb, FR.frame_round(77, 2), VW.BULK_SALT, out, deadline_s=0.01) == 0 and torch.equal(out, chunks[2])
    assert BT.bulk_credit_offset(0) == BT.BULK_BAND * BT.CREDIT_STRIDE and BT.BULK_BAND + 15 < BT.CREDIT_BLOCKS


def test_builder_turns_v100_segments_into_weight_jobs(monkeypatch):
    from flliper.srt import formhp_pf2b_swapbuild as SB

    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([gdn_layer(i) for i in range(3)])
            self.start_layer, self.end_layer, self.pp_group = 0, 3, None

    model = nn.Module()
    model.model = LM()
    SB.reset_for_tests()
    SB.register_ingredients(model=model, tp_world=3)
    monkeypatch.setattr(VW, "load_table", lambda path=None: (small_table, "test-table"))
    plan = types.SimpleNamespace(stages=[types.SimpleNamespace(card="5090", l0=0, l1=1), types.SimpleNamespace(card="v100a", l0=1, l1=3)])
    sw = SB.build(plan, None, None)
    assert isinstance(sw, SB.V100OnlySwap) and sw.ready and len(sw.v100_jobs) == 1
    job = sw.v100_jobs[0]
    assert job.card == "v100a" and job.layers == (1, 3) and job.ok and job.table_source == "test-table"
    slot = -(-FR.framed_bytes(VW.BULK_CHUNK) // 64) * 64
    assert SB.bulk_lane_bytes() == 64 + 2 * slot
    lane = torch.zeros(64 + 2 * slot, dtype=torch.uint8)
    views = []

    def view(route, side):      # S5a: the lane is the V100 owner's ``bulk`` PART, viewed through the host's mapping of its region
        views.append((route.kind, route.src, route.dst, route.region, route.offset, route.nbytes, side))
        if not have_bulk:
            raise KeyError("bulk")
        return lane[route.offset: route.offset + route.nbytes]

    have_bulk = False
    bw = types.SimpleNamespace(view=view, own=lambda k: torch.zeros(BT.CREDIT_BLOCKS * BT.CREDIT_STRIDE, dtype=torch.uint8))
    with pytest.raises(X.XferRefused, match="no bulk part for v100a"):
        SB.start_v100_jobs(sw, bw, 5, {"v100a": 1})
    have_bulk = True
    assert SB.start_v100_jobs(sw, bw, 5, {"v100a": 1}) == 1
    assert views[-1] == ("bulk", 0, 3, "formhp-pf2b-bulk", 0, 64 + 2 * slot, "src")       # host -> the V100 owner (rank 3), lane 0 of its bulk part
    got = torch.empty(job.payload_bytes, dtype=torch.uint8)
    assert FR.receive(lane[64: 64 + slot], job.payload_bytes, FR.frame_round(5, 0), VW.BULK_SALT, got, deadline_s=0.01) == 0
    e = job.entries[0]
    assert torch.equal(got[e.offset: e.offset + e.nbytes], VW.full_tensor(e).contiguous().view(torch.uint8).reshape(-1))
    # a weight the table cannot carry refuses the episode by name
    model.model.layers[2].linear_attn.A_log = nn.Parameter(torch.zeros(3, dtype=torch.int8), requires_grad=False)
    with pytest.raises(X.XferRefused, match="not writable fp16"):
        SB.build(plan, None, None)
    sw.request_end()
    assert not sw.step()


def test_indexer_norms_in_the_table_r3_3():
    """R3-3 (V100 seat, round 3): qsa.idx_q_norm / qsa.idx_k_norm -- the indexer's GemmaRMSNorm weights as the effective 1 + w in fp16, from
    the decoder layer's ``indexer`` (and the proposal table carries them with the index head dim)."""
    g = torch.Generator().manual_seed(7)
    wq, wk = torch.randn(HD, generator=g).bfloat16(), torch.randn(HD, generator=g).bfloat16()
    L = _mod(**{"indexer.q_layernorm.weight": wq, "indexer.k_layernorm.weight": wk})

    def table(kind):
        return [("qsa.idx_q_norm", (HD,), "float16"), ("qsa.idx_k_norm", (HD,), "float16")]
    ents, _k, missing, _end, _u = VW.layer_entries([L], 0, table)
    assert not missing, missing
    got = {e.key.split("/", 1)[1]: VW.full_tensor(e) for e in ents}
    assert torch.equal(got["qsa.idx_q_norm"], (1.0 + wq.float()).half()) and torch.equal(got["qsa.idx_k_norm"], (1.0 + wk.float()).half())
    prop = dict((n, (s, d)) for n, s, d in VW.weight_table_proposal("qsa"))
    assert prop["qsa.idx_q_norm"] == ((VW.G_PROPOSAL["idx_dim"],), "float16") and prop["qsa.idx_k_norm"][0] == (128,)
