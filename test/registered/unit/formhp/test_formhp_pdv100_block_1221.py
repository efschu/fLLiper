"""pd-v100 (21.12.2026): the V100 block program in 16 bit (formhp_pdv100_block) against the plain reference ``nc_ref.py`` (the Orakel).

Contract (W4A16, activations 16 bit; GDP hand-off = S float32 + conv window, anchors at the chunk's cuts):
* the card's GDP rule (the torch form of the sm_70 scan) IS the reference rule (fp32, token by token) on l2-normed q / k;
* a GDP mixer in fp16 (fp16 GEMM outputs, fp32 conv sum, fp32 rule) is within the fp16 rounding of the fp32 reference -- and closer to it
  than the model's own bfloat16 module;
* the state carries over chunks (up to the GEMMs' float32 order by row count), the anchor snapshots ARE the states after those tokens,
  the final state is the reference's;
* the MoE update in W4A16 (experts decoded exactly to fp16) is within fp16 rounding of the reference, with the reference's routing;
* a whole block (residual read / write in the model dtype) follows the reference; the pool's form of the state has the pool's layout and
  the Nano's 27.09 MiB a seat over 32 GDP blocks;
* variant S: the sparse-MQA mixer is the model's pool path over RowsPool (K / V int8 rows by position = the host copy,
  index keys fp8 = the card); RowsPool's rows are byte for byte the real pool's; without a selection (T <= top-k) the fp16 mixer is within
  fp16 rounding of the same rows path in fp32 and closer to it than the operation's bf16; with a selection it deviates less than bf16 (picks
  of near-tied fp8 keys flip under any precision change); a second chunk reads the first's rows (the chunks equal one pass); a whole
  attention + MoE block follows the reference.
Mutants: the decay on every Householder step, a snapshot one part early, a second chunk without the first's rows -- caught.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
import nc_ref as R  # noqa: E402

from flliper.srt import formhp_pdv100_block as B  # noqa: E402
from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

TOKENS = 23


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


@pytest.fixture(scope="module")
def world():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    params = R.small_params()
    rcfg = R.Cfg.from_params(params)
    w = R.random_weights(params, seed=11)
    cfg = mistral_large_5_config_from_params(params)
    m32 = M.MistralLarge5TextModel(cfg, dtype=torch.float32)
    M.load_checkpoint(m32, w.items())
    m16 = M.MistralLarge5TextModel(cfg, dtype=torch.bfloat16)
    M.load_checkpoint(m16, w.items())
    ids = torch.randint(0, rcfg.vocab_size, (TOKENS,))
    tr = {}
    R.forward(R.P("fp32"), rcfg, w.__getitem__, ids, on_block=lambda i, s, t: tr.__setitem__(i, (s.clone(), t)))
    return dict(params=params, rcfg=rcfg, w=w, cfg=cfg, m32=m32, m16=m16, tr=tr)


def gdp_blocks(world):
    return [b for b in world["rcfg"].blocks if b.mixer == "gdp"]


def _rand_rule(seed=3, t=17, h=4, r=3, kd=8, vd=4):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(t, h, kd, generator=g)
    k = torch.randn(t, h, r, kd, generator=g)
    v = torch.randn(t, h, r, vd, generator=g)
    gl = -torch.rand(t, h, generator=g) * 0.5
    gl[::5] = 0.0
    beta = torch.sigmoid(torch.randn(t, h, r, generator=g))
    s0 = torch.randn(h, vd, kd, generator=g) * 0.1
    return q, k, v, gl, beta, s0


def _check_rule(delta_fn):
    q, k, v, gl, beta, s0 = _rand_rule()
    want_o, want_s = R.gdp_recurrence_naive(q, k, v, gl, beta, s0)
    o, s = delta_fn(B.l2n(q), B.l2n(k), v, torch.exp(gl), beta, s0)
    assert rel(o, want_o) < 1e-6 and rel(s, want_s) < 1e-6


def test_card_rule_is_the_reference_rule():
    _check_rule(B.Kernels().delta)


def test_gdp_mixer_fp16_within_rounding(world):
    for b in gdp_blocks(world):
        tr = world["tr"][b.idx][1]
        x = tr["mixer_in"]
        mixer16 = world["m16"].blocks[str(b.idx)].mixer
        st = B.new_gdp_state(mixer16, x.device)
        upd, _ = B.gdp_mixer(mixer16, x.to(torch.float16), st, B.Kernels())
        e16 = rel(upd, tr["mixer_out"])
        e_bf16 = rel(mixer16(x.to(torch.bfloat16)), tr["mixer_out"])
        assert upd.dtype == torch.float16
        assert e16 < 5e-3, f"block {b.idx}: fp16 program {e16:.2e} from the fp32 reference"
        assert e16 < e_bf16, f"block {b.idx}: fp16 ({e16:.2e}) not closer to fp32 than the bf16 module ({e_bf16:.2e})"


def _check_chunks_and_cuts(world, mixer_fn):
    b = gdp_blocks(world)[0]
    x = world["tr"][b.idx][1]["mixer_in"].to(torch.float16)
    mixer = world["m16"].blocks[str(b.idx)].mixer
    k = B.Kernels()
    st_a = B.new_gdp_state(mixer, x.device)
    full, snaps = mixer_fn(mixer, x, st_a, k, cuts=(5, 9))
    st_b = B.new_gdp_state(mixer, x.device)
    p1, _ = mixer_fn(mixer, x[:5], st_b, k)
    s5 = B.GdpState(st_b.S.clone(), st_b.conv.clone())
    p2, _ = mixer_fn(mixer, x[5:9], st_b, k)
    s9 = B.GdpState(st_b.S.clone(), st_b.conv.clone())
    p3, _ = mixer_fn(mixer, x[9:], st_b, k)
    # the same recurrence in the same parts; only the GEMMs' float32 order may differ with the row count (CPU BLAS / cuBLAS block by M)
    assert rel(torch.cat((p1, p2, p3)), full) < 1e-3, "the chunks carry the state"
    assert rel(st_a.S, st_b.S) < 1e-5 and rel(st_a.conv, st_b.conv) < 1e-3
    assert len(snaps) == 2
    assert rel(snaps[0].S, s5.S) < 1e-5 and rel(snaps[0].conv, s5.conv) < 1e-3
    assert rel(snaps[1].S, s9.S) < 1e-5 and rel(snaps[1].conv, s9.conv) < 1e-3
    # a snapshot is not the final state (else the test is blind to a cut taken at the wrong place)
    assert rel(snaps[0].S, st_a.S) > 1e-2
    # the final state is the reference's (fp32 rule on the fp16-rounded projections)
    rst = {}
    R.gdp_mixer(R.P("fp32"), world["rcfg"], world["w"].__getitem__, f"layers.{b.mixer_sub}.", world["tr"][b.idx][1]["mixer_in"], rst)
    assert rel(st_a.S, rst["S"]) < 5e-3


def test_state_carries_over_chunks_and_cuts(world):
    _check_chunks_and_cuts(world, B.gdp_mixer)


def test_moe_update_w4a16(world):
    mb = [b for b in gdp_blocks(world) if b.ffn == "moe"]
    assert mb, "the small pattern has a GDP block with MoE"
    for b in mb:
        tr = world["tr"][b.idx][1]
        streams_in = world["tr"][b.idx - 1][0]
        moe16 = world["m16"].blocks[str(b.idx)].moe
        moe32 = world["m32"].blocks[str(b.idx)].moe
        shortcut = M._read_rms(streams_in, moe32.shortcut_read_logit, moe32.shortcut_norm, moe32.eps, torch.float32, moe32, "_t")
        ids, _w = moe16.route(shortcut.to(torch.float16))
        same = (ids.sort(-1).values == tr["router_ids"].sort(-1).values).all(-1).float().mean().item()
        assert same >= 0.95, f"block {b.idx}: only {same:.0%} of the rows route as the reference"
        upd = B.moe_update(moe16, shortcut.to(torch.float16), tr["ffn_in"].to(torch.float16), B.Kernels())
        assert rel(upd, tr["ffn_out"]) < 1e-2, f"block {b.idx}: {rel(upd, tr['ffn_out']):.2e}"


def test_block_forward_follows_the_reference(world):
    for b in gdp_blocks(world):
        blk = world["m16"].blocks[str(b.idx)]
        streams_in = world["tr"][b.idx - 1][0].to(torch.bfloat16)
        st = B.new_gdp_state(blk.mixer, streams_in.device)
        out, _ = B.block_forward(blk, streams_in, st, B.Kernels())
        assert out.dtype == torch.bfloat16
        assert rel(out, world["tr"][b.idx][0]) < 1e-2, f"block {b.idx}: {rel(out, world['tr'][b.idx][0]):.2e}"


def test_pool_form_and_nano_bytes(world):
    b = gdp_blocks(world)[0]
    mixer = world["m16"].blocks[str(b.idx)].mixer
    x = world["tr"][b.idx][1]["mixer_in"].to(torch.float16)
    st = B.new_gdp_state(mixer, x.device)
    B.gdp_mixer(mixer, x, st, B.Kernels())
    S, conv = B.state_for_pool(st, torch.bfloat16, 3, int(st.conv.shape[1]))
    assert S.dtype == torch.float32 and tuple(S.shape) == (mixer.h, mixer.vd, mixer.kd)
    assert conv.dtype == torch.bfloat16 and tuple(conv.shape) == (st.conv.shape[1], 3)
    assert torch.equal(conv, st.conv.transpose(0, 1).to(torch.bfloat16))
    # the Nano's geometry (params of the checkpoint, built on meta: no memory): 27.09 MiB a seat over its 32 GDP blocks
    params = dict(R.small_params(pattern="M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-", dim=3072))
    params["gdp"] = {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4,
                     "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3}
    cfg = mistral_large_5_config_from_params(params)
    with torch.device("meta"):
        gm = M.GDPMixer(cfg, torch.bfloat16)
    per = B.state_bytes(gm, torch.bfloat16)
    assert per == 24 * 64 * 128 * 4 + 16896 * 3 * 2
    n_gdp = sum(1 for blk in cfg.blocks if blk.mixer == "gdp")
    assert n_gdp == 32 and per * n_gdp == 28409856


# ---------------------------------------------------------------------------------------------------------------------------------------
# mutants
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_weight_form_fp16_as_is_mxfp8_exact_no_stale_ids():
    """Kernels.weight: an fp16 weight is returned as is (a streamed block's tensors change every time: no cache); an MXFP8 projection is
    its exact dequant rounded once to fp16; a cast is cached per tensor -- a freed tensor's id never serves the old entry."""
    from flliper.srt.models import ml5_mxfp8 as MX

    k = B.Kernels()
    w16 = torch.randn(8, 16).half()
    assert k.weight(w16) is w16
    g = torch.Generator().manual_seed(5)
    wb = (torch.randn(128, 128, generator=g) * 0.02).bfloat16()
    codes, sb = MX.pack_mxfp8(wb)
    wq = torch.nn.Parameter(codes, requires_grad=False)
    wq.mx = MX.MxView(codes, MX.swizzle_128x4(sb), "own", "t")
    want = MX.dequant_mxfp8(codes, sb, torch.float32).half()
    assert torch.equal(k.weight(wq), want) and k.weight(wq) is k.weight(wq)
    seen = {}
    for i in range(50):                                   # ids are reused once a tensor is freed: never the old cast
        t = torch.full((4, 4), float(i), dtype=torch.float32)
        got = k.weight(t)
        assert float(got[0, 0]) == float(i)
        seen.setdefault(id(t), 0)
        seen[id(t)] += 1
        del t
    assert max(seen.values()) > 1                         # the id reuse actually happened in this run


def test_mutant_decay_on_every_step_is_caught():
    def mutant(q, k, v, decay, beta, state):
        t_n, h_n, r_n, kd = k.shape
        s = state.float().clone()
        out = torch.empty(t_n, h_n, v.shape[-1])
        for t in range(t_n):
            for j in range(r_n):
                s = s * decay[t][:, None, None]                    # WRONG: once per token, not per Householder step
                kj = k[t, :, j]
                u = (v[t, :, j] - torch.einsum("hvk,hk->hv", s, kj)) * beta[t, :, j][:, None]
                s = s + u[:, :, None] * kj[:, None, :]
            out[t] = torch.einsum("hvk,hk->hv", s, q[t] * kd ** -0.5)
        return out, s

    with pytest.raises(AssertionError):
        _check_rule(mutant)


def test_mutant_snapshot_one_part_early_is_caught(world):
    def mutant(mixer, x, st, kernels, cuts=()):
        if not cuts:
            return B.gdp_mixer(mixer, x, st, kernels)
        out, snaps = B.gdp_mixer(mixer, x, st, kernels, cuts=tuple(c - 1 for c in cuts))
        return out, snaps

    with pytest.raises(AssertionError):
        _check_chunks_and_cuts(world, mutant)


# ---------------------------------------------------------------------------------------------------------------------------------------
# variant S: the sparse-MQA blocks
# ---------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def world8():
    """The small model with whole int8 groups (head_dim 64, index dim 16 -- test_ml5_kv8_reader_1220's form): fp32 + fp16 modules, the
    fp32 reference's traces."""
    torch.manual_seed(1)
    torch.set_num_threads(2)
    params = R.small_params()
    params["head_dim"] = 64
    params["dsa"] = dict(params["dsa"], head_dim=16)
    rcfg = R.Cfg.from_params(params)
    w = R.random_weights(params, seed=13)
    cfg = mistral_large_5_config_from_params(params)
    m32 = M.MistralLarge5TextModel(cfg, dtype=torch.float32)
    M.load_checkpoint(m32, w.items())
    mh = M.MistralLarge5TextModel(cfg, dtype=torch.float16)
    M.load_checkpoint(mh, w.items())
    mb = M.MistralLarge5TextModel(cfg, dtype=torch.bfloat16)
    M.load_checkpoint(mb, w.items())
    ids = torch.randint(0, rcfg.vocab_size, (TOKENS,))
    tr = {}
    R.forward(R.P("fp32"), rcfg, w.__getitem__, ids, on_block=lambda i, s, t: tr.__setitem__(i, (s.clone(), t)))
    return dict(rcfg=rcfg, cfg=cfg, m32=m32, mh=mh, mb=mb, tr=tr)


def _rows(cfg, layers, n=TOKENS):
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import KV_ROW_ALIGN

    return B.RowsPool(n, layers, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"))


def attn_blocks(w8):
    return [b for b in w8["rcfg"].blocks if b.mixer == "attn"]


def test_rows_pool_bytes_are_the_real_pools(world8):
    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import KV_ROW_ALIGN, SparseMqaTokenToKVPool

    cfg = world8["cfg"]
    L = cfg.full_attention_layer_ids[0]
    plan = ki.pool_plan(1, cfg.head_dim, align=KV_ROW_ALIGN, force=True)
    real = SparseMqaTokenToKVPool(dtype=plan.dtype, head_num=1, head_dim=plan.head_dim, full_kv_pool_class=plan.pool_class,
                                  sparse_mqa_index_head_dim=cfg.index_head_dim, sparse_mqa_index_fp8=True, size=64, page_size=1,
                                  full_attention_layer_ids=cfg.full_attention_layer_ids, device="cpu", mamba_pool=None)
    mine = _rows(cfg, cfg.full_attention_layer_ids, 64)
    g = torch.Generator().manual_seed(5)
    k = torch.randn(9, 1, cfg.head_dim, generator=g)
    v = torch.randn(9, 1, cfg.head_dim, generator=g)
    ik = torch.randn(9, cfg.index_head_dim, generator=g)
    loc = torch.tensor([3, 7, 8, 20, 21, 22, 40, 41, 63])
    mx = world8["m32"].blocks[str(L)].mixer
    for p in (real, mine):
        p.set_kv_buffer(mx, loc, k, v)
        p.set_index_k_buffer(L, loc, ik)
    rb = mine.kv_int8_geometry.row_bytes
    assert torch.equal(real.get_key_buffer(L)[loc].reshape(9, -1)[:, :rb], mine.get_key_buffer(L)[loc].reshape(9, -1))
    assert torch.equal(real.get_value_buffer(L)[loc].reshape(9, -1)[:, :rb], mine.get_value_buffer(L)[loc].reshape(9, -1))
    assert torch.equal(real.get_index_k_buffer(L)[loc], mine.get_index_k_buffer(L)[loc])


def _sdsa_three(w8, b, x):
    cfg = w8["cfg"]
    up16 = B.sdsa_mixer(w8["mh"].blocks[str(b.idx)].mixer, x.to(torch.float16), _rows(cfg, [b.idx]), 0)
    up32 = B.sdsa_mixer(w8["m32"].blocks[str(b.idx)].mixer, x.float(), _rows(cfg, [b.idx]), 0)
    upbf = B.sdsa_mixer(w8["mb"].blocks[str(b.idx)].mixer, x.to(torch.bfloat16), _rows(cfg, [b.idx]), 0)
    return up16, up32, upbf


def test_sdsa_mixer_fp16_without_selection(world8):
    """T <= top-k: every query reads all its causal keys -- no pick can flip, the comparison is the arithmetic alone: fp16 against the SAME
    rows path (int8 K / V, fp8 index) in fp32 within fp16 rounding, closer than the operation's bf16."""
    topk = int(world8["cfg"].index_topk)
    for b in attn_blocks(world8):
        up16, up32, upbf = _sdsa_three(world8, b, world8["tr"][b.idx][1]["mixer_in"][:topk])
        assert up16.dtype == torch.float16
        e16, ebf = rel(up16, up32), rel(upbf, up32)
        assert e16 < 5e-3, f"block {b.idx}: {e16:.2e}"
        assert e16 < ebf, f"block {b.idx}: fp16 {e16:.2e} not closer than bf16 {ebf:.2e}"


def test_sdsa_mixer_fp16_with_selection(world8):
    """T > top-k: a precision change flips near-tied picks of the fp8 index (measured on this tiny random model: fp16 3.3e-3 / 1.0e-1 against
    bf16 1.0e-1 / 1.4e-1 for its two attention blocks) -- the V100's fp16 deviates less than the operation's bf16."""
    for b in attn_blocks(world8):
        up16, up32, upbf = _sdsa_three(world8, b, world8["tr"][b.idx][1]["mixer_in"])
        e16, ebf = rel(up16, up32), rel(upbf, up32)
        assert e16 <= ebf, f"block {b.idx}: fp16 {e16:.2e} against bf16 {ebf:.2e}"
        assert e16 < 0.15


def _v100_vs_pool(w8, b, x, first=0):
    cfg = w8["cfg"]
    mh = w8["mh"].blocks[str(b.idx)].mixer
    rv, rp = _rows(cfg, [b.idx]), _rows(cfg, [b.idx])
    up32 = B.sdsa_mixer(w8["m32"].blocks[str(b.idx)].mixer, x.float(), _rows(cfg, [b.idx]), first)
    return B.sdsa_mixer_v100(mh, x.to(torch.float16), rv, first, B.Kernels()), B.sdsa_mixer(mh, x.to(torch.float16), rp, first), up32


def test_sdsa_v100_without_selection_follows_the_pool_path(world8):
    """The V100 mixer (the indexer GEMM + epilogue + top-k, the WMMA attention -- their torch forms off the card) without a selection: the
    pool path's arithmetic within fp16 rounding, against the fp32 rows path as close as the pool path in fp16 is."""
    topk = int(world8["cfg"].index_topk)
    for b in attn_blocks(world8):
        v1, pool16, up32 = _v100_vs_pool(world8, b, world8["tr"][b.idx][1]["mixer_in"][:topk])
        assert v1.dtype == torch.float16 and v1.shape == pool16.shape
        assert rel(v1, up32) < 5e-3 and rel(v1, pool16) < 5e-3, f"block {b.idx}: {rel(v1, up32):.2e} / {rel(v1, pool16):.2e}"


def test_sdsa_v100_with_selection_within_the_pool_paths_spread(world8):
    """T > top-k: near-tied picks of the fp8 index may flip between precisions (the pool path's own fp16 lies 3.3e-3 / 1.0e-1 from fp32 on
    this tiny model) -- the V100 mixer stays within the fp16 pool path's distance to fp32 (+ its fp16 GEMM's rounding)."""
    for b in attn_blocks(world8):
        v1, pool16, up32 = _v100_vs_pool(world8, b, world8["tr"][b.idx][1]["mixer_in"])
        assert rel(v1, up32) <= max(2.0 * rel(pool16, up32), 5e-3), f"block {b.idx}: {rel(v1, up32):.2e} vs pool {rel(pool16, up32):.2e}"


def test_sdsa_v100_second_chunk_reads_the_first(world8):
    b = attn_blocks(world8)[0]
    cfg = world8["cfg"]
    mh = world8["mh"].blocks[str(b.idx)].mixer
    x = world8["tr"][b.idx][1]["mixer_in"].to(torch.float16)
    one = B.sdsa_mixer_v100(mh, x, _rows(cfg, [b.idx]), 0, B.Kernels())
    rows = _rows(cfg, [b.idx])
    p1 = B.sdsa_mixer_v100(mh, x[:9], rows, 0, B.Kernels())
    p2 = B.sdsa_mixer_v100(mh, x[9:], rows, 9, B.Kernels())
    assert rel(torch.cat((p1, p2)), one) < 1e-3


def test_sdsa_v100_on_the_host_copys_slots(world8):
    """Variant S: K / V in a host copy addressed by token SLOT (a permutation of the positions into a larger copy, rank 0's req_to_token):
    the mixer writes the request's rows at its slots and reads them there -- the result is the position-addressed one, and the copy's
    rows at the slots are the position pool's rows."""
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import KV_ROW_ALIGN

    b = attn_blocks(world8)[0]
    cfg = world8["cfg"]
    mh = world8["mh"].blocks[str(b.idx)].mixer
    x = world8["tr"][b.idx][1]["mixer_in"].to(torch.float16)
    t_n = int(x.shape[0])
    plain = _rows(cfg, [b.idx])
    want = torch.cat((B.sdsa_mixer_v100(mh, x[:9], plain, 0, B.Kernels()), B.sdsa_mixer_v100(mh, x[9:], plain, 9, B.Kernels())))
    rb = plain.kv_int8_geometry.row_bytes
    host_k = torch.zeros(5 * t_n, 1, rb, dtype=torch.uint8)
    host_v = torch.zeros_like(host_k)
    page = torch.randperm(5 * t_n, generator=torch.Generator().manual_seed(3))[:t_n]
    slotted = B.RowsPool(t_n, [b.idx], 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"),
                         kv_bufs={b.idx: (host_k, host_v)}, kv_page=page)
    got = torch.cat((B.sdsa_mixer_v100(mh, x[:9], slotted, 0, B.Kernels()), B.sdsa_mixer_v100(mh, x[9:], slotted, 9, B.Kernels())))
    assert torch.equal(got, want)
    assert torch.equal(host_k[page], plain.k[b.idx][:t_n]) and torch.equal(host_v[page], plain.v[b.idx][:t_n])
    rest = torch.ones(5 * t_n, dtype=torch.bool)
    rest[page] = False
    assert not bool(host_k[rest].any())


def test_stage_picks_is_the_same_attention():
    """Variant S: the picked rows gathered once (stage_picks) give the attention over the full rows, -1 kept; the renumbered picks name the
    gathered rows."""
    from flliper.srt import formhp_kvint8 as KI
    from flliper.srt import formhp_pdv100_kern as K
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import KV_ROW_ALIGN

    g = torch.Generator().manual_seed(8)
    n = 70
    kb = KI.quantize_rows(torch.randn(n, 1, 64, generator=g), KV_ROW_ALIGN).view(n, 1, -1)
    vb = KI.quantize_rows(torch.randn(n, 1, 64, generator=g), KV_ROW_ALIGN).view(n, 1, -1)
    geo = KI.geometry(1, 64, KV_ROW_ALIGN)
    picks = torch.randint(0, n, (6, 12), generator=g).to(torch.int32)
    picks[2, 5:] = -1
    q = (torch.randn(6, 4, 64, generator=g) * 0.3).half()
    ks, vs, ren = B.stage_picks(kb, vb, picks, "cpu")
    assert int(ks.shape[0]) == int(torch.unique(picks[picks >= 0]).numel()) and bool((ren[2, 5:] == -1).all())
    assert torch.equal(K.sparse_attn(q, ks, vs, ren, 0.125, geo), K.sparse_attn(q, kb, vb, picks, 0.125, geo))


def test_mutant_stage_picks_without_renumbering_is_caught(monkeypatch):
    import inspect

    src = inspect.getsource(B.stage_picks)
    old = "picks[a:a + PICK_PIECE_ROWS] = inv[idx].to(picks.dtype)"
    assert old in src
    ns = dict(B.__dict__)
    exec(compile(src.replace(old, "picks[a:a + PICK_PIECE_ROWS] = (idx % max(1, int(u_pos.numel()))).to(picks.dtype)", 1),
                 "<mutant stage_picks>", "exec"), ns)
    monkeypatch.setattr(B, "stage_picks", ns["stage_picks"])
    with pytest.raises(AssertionError):
        test_stage_picks_is_the_same_attention()


def test_mtp_prompt_rows_are_the_heads_pool_rows(world8):
    """The MTP head's own rows of a prompt (K / V int8, index fp8) from the attention input alone = what the head's pool path writes
    (``_mqa_pool_attend`` with save, on attn_norm(fuse(embed(next), hidden)))."""
    cfg = world8["cfg"]
    head = M.MistralLarge5MTPHead(cfg, torch.float16)
    g = torch.Generator().manual_seed(9)
    for n_, p_ in head.named_parameters():
        if p_.dtype == torch.uint8:
            p_.data.copy_(torch.randint(118, 124, p_.shape, generator=g, dtype=torch.uint8))
        else:
            p_.data.copy_((torch.randn(p_.shape, generator=g) * (1.0 if p_.dim() == 1 else p_.shape[-1] ** -0.5)).to(p_.dtype))
    head.mixer.layer_id = 99
    t_n, d = 11, cfg.hidden_size
    emb, hid = (torch.randn(t_n, d, generator=g) * 0.5).half(), (torch.randn(t_n, d, generator=g) * 0.5).half()
    mine, ref = _rows(cfg, [99], 32), _rows(cfg, [99], 32)
    B.mtp_prompt_rows(head, hid[5:], emb[5:], mine, 5, B.Kernels())
    B.mtp_prompt_rows(head, hid[:5], emb[:5], mine, 0, B.Kernels())
    xn = M._rms(head.fuse(emb, hid), head.attn_norm, head.eps, torch.float16)
    loc = torch.arange(t_n)
    M._mqa_pool_attend(head.mixer, xn, ref, loc, torch.arange(t_n, dtype=torch.int32)[None], [0, t_n], loc, [t_n], save=True)
    rb = mine.kv_int8_geometry.row_bytes
    for a, b in ((mine.k[99], ref.k[99]), (mine.v[99], ref.v[99])):
        x, y = a[:t_n].reshape(t_n, -1).float(), b[:t_n].reshape(t_n, -1).float()
        assert (x != y).float().mean() < 0.02, "K / V rows differ beyond the GEMM's last bit"   # Kernels.gemm (fp32) vs the model's F.linear
    assert torch.equal(mine.ik[99][:t_n], ref.ik[99][:t_n])


def _check_chunks_rows(w8, rows_for_chunk):
    b = attn_blocks(w8)[0]
    cfg = w8["cfg"]
    mh = w8["mh"].blocks[str(b.idx)].mixer
    x = w8["tr"][b.idx][1]["mixer_in"].to(torch.float16)
    one = B.sdsa_mixer(mh, x, _rows(cfg, [b.idx]), 0)
    rows = _rows(cfg, [b.idx])
    p1 = B.sdsa_mixer(mh, x[:9], rows_for_chunk(rows, 0), 0)
    p2 = B.sdsa_mixer(mh, x[9:], rows_for_chunk(rows, 1), 9)
    assert rel(torch.cat((p1, p2)), one) < 1e-3, "the second chunk reads the first chunk's rows"


def test_second_chunk_reads_the_first_chunks_rows(world8):
    _check_chunks_rows(world8, lambda rows, i: rows)


def test_attention_block_follows_the_reference(world8):
    for b in attn_blocks(world8):
        blk = world8["mh"].blocks[str(b.idx)]
        streams_in = world8["tr"][b.idx - 1][0].to(torch.bfloat16)
        out, snaps = B.block_forward(blk, streams_in, None, B.Kernels(), rows=_rows(world8["cfg"], [b.idx]), first_pos=0)
        assert snaps == []
        assert out.dtype == torch.bfloat16
        assert rel(out, world8["tr"][b.idx][0]) < 3e-2, f"block {b.idx}: {rel(out, world8['tr'][b.idx][0]):.2e}"
    with pytest.raises(ValueError, match="RowsPool"):
        B.block_forward(world8["mh"].blocks[str(attn_blocks(world8)[0].idx)], world8["tr"][2][0].to(torch.bfloat16), None, B.Kernels())


def test_mutant_second_chunk_without_the_first_rows_is_caught(world8):
    def fresh(rows, i):
        return rows if i == 0 else _rows(world8["cfg"], list(rows.k))     # WRONG: the second chunk gets an empty host copy

    with pytest.raises(AssertionError):
        _check_chunks_rows(world8, fresh)


def test_mutant_weight_cache_without_its_weak_reference_is_caught(monkeypatch):
    import inspect

    src = inspect.getsource(B.Kernels.weight)
    old = "hit[0]() is w and "
    assert old in src
    ns = dict(B.__dict__)
    exec(compile("class _K:\n" + src.replace(old, "", 1), "<mutant weight>", "exec"), ns)
    monkeypatch.setattr(B.Kernels, "weight", ns["_K"].weight)
    with pytest.raises(AssertionError):
        test_weight_form_fp16_as_is_mxfp8_exact_no_stale_ids()


def _old_stage_picks(kb, vb, picks_rows):
    """The staging before 21.12. (picks already mapped to rows, every pick sorted): the reference of the rows each pick names."""
    rb = int(kb.shape[-1])
    live = picks_rows >= 0
    uniq = torch.unique(picks_rows[live].to(torch.int64))
    ks = kb.reshape(-1, rb).index_select(0, uniq)
    vs = vb.reshape(-1, rb).index_select(0, uniq)
    ren = torch.searchsorted(uniq, picks_rows.clamp_min(0).to(torch.int64)).to(torch.int32)
    return ks, vs, torch.where(live, ren, torch.full_like(ren, -1))


@pytest.mark.parametrize("piece", [3, 2048])
def test_staging_by_position_names_the_same_rows_in_the_same_order(monkeypatch, piece):
    """Candidate aaeae2c6f2 21.12.: the variant-S staging mapped every pick through the page and sorted them (int64 copies of the
    whole picks: ~66 KB a chunk row, unbooked -> OOM at 32k rows). Now the distinct picked POSITIONS are marked piece by piece, only their
    rows cross, the picks are renumbered in place: every pick (i, j) names the same K / V bytes as before (kb[page[pos]]), -1 stays -1, a
    row's picks keep their order -- the attention reads the same bytes in the same order."""
    monkeypatch.setattr(B, "PICK_PIECE_ROWS", piece)
    g = torch.Generator().manual_seed(3)
    n_host, rb, ctx, t_n, k = 500, 32, 97, 11, 16
    kb = torch.randint(0, 255, (n_host, 1, rb), generator=g, dtype=torch.uint8)
    vb = torch.randint(0, 255, (n_host, 1, rb), generator=g, dtype=torch.uint8)
    page = torch.randperm(n_host, generator=g)[:ctx].to(torch.int64)
    picks = torch.randint(0, ctx, (t_n, k), generator=g).to(torch.int32)
    picks[torch.rand(t_n, k, generator=g) < 0.2] = -1
    pos = picks.clone()
    old_ks, old_vs, old_ren = _old_stage_picks(kb, vb, torch.where(pos >= 0, page[pos.clamp_min(0).long()].to(torch.int32), pos))
    ks, vs, ren = B.stage_picks(kb, vb, picks, torch.device("cpu"), page=page, ctx=ctx)
    assert ren.dtype == torch.int32 and torch.equal(ren < 0, pos < 0)
    live = pos >= 0
    want_k = kb.reshape(-1, rb)[page[pos[live].long()]]
    assert torch.equal(ks.reshape(-1, rb)[ren[live].long()], want_k)
    assert torch.equal(vs.reshape(-1, rb)[ren[live].long()], vb.reshape(-1, rb)[page[pos[live].long()]])
    assert torch.equal(old_ks[old_ren[live].long()], want_k)                     # the old staging names the same bytes
    assert int(ks.shape[0]) == int(torch.unique(pos[live]).numel())              # each picked position's row crosses once


def test_depth_posts_grow_with_the_depth():
    """The planner books what a sparse-MQA layer holds at depth ctx (fp16 index keys, staged rows, maps) -- linear in ctx, plus the pieces."""
    a, b = B.sdsa_depth_bytes(0, 128, 272), B.sdsa_depth_bytes(1 << 20, 128, 272)
    assert a == B.PICK_PIECE_ROWS * 2048 * 12 and b - a == (1 << 20) * (2 * 128 + 2 * 272 + 21)
