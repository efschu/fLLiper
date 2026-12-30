"""Form B formhp-n (25.10.): conversion block default 256 + the compact Marlin tier call (CPU only).

Pinned:
  * conversion block: per direction (Marlin->native weights 256, all else 1024; 25.10. window), env knob
    ``FLLIPER_FORMHP_LAYOUT_BLOCK`` forces one value, an explicit argument beats the env, invalid values are refused
    by name; the launcher really passes the resolved block to the kernels; results are bit-identical for block
    128 / 256 / 1024 (interpreter, small geometry);
  * ``compact_align`` == a python-loop reference of vLLM's ``moe_align_block_size`` with invalid lanes ignored
    (experts without lanes and lanes with id < 0 get no block), over shapes / block sizes / slot counts, incl.
    all-dead, one-expert, out-of-range ids, static output shapes (graph safety), block-multiple lengths;
  * the REAL ``fused_marlin_moe`` (its CUDA-only imports replaced by torch emulations of the sgl align op with
    the EP -1 bucket, the Marlin GEMM that walks ``sorted_token_ids / expert_ids / num_tokens_post_padded``, the
    activation and the reduce, unwritten GEMM rows poisoned with NaN): compact call == masked (filtered-lane)
    call BIT FOR BIT on every tier of a classified window, and == the dense MoE within bf16 tolerance;
  * ``marlin_masked_moe`` default mode is compact, env knob, mode names.

The real kernel's behaviour is the GPU-window script tools/formhp_marlin_call_bench.py.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import flliper.srt.layers.moe.formhp_marlin_grouped as G
import flliper.srt.layers.quantization.nvfp4_expert_layout_kernels as K
import flliper.srt.layers.quantization.nvfp4_expert_layouts as L
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import filtered_lanes
from flliper.srt.layers.moe.formhp_classify_kernel import classify_triton
from flliper.srt.layers.moe.formhp_compact_align import compact_align, compact_sorted_len
from flliper.test.ci.ci_register import register_cpu_ci

import test_formhp_marlin_grouped_wp15 as T0  # helpers: rand_native, dequant_native, _setup, _inputs, _dense

register_cpu_ci(est_time=120, suite="base-a-test-cpu")


# ---------------------------------------------------------------------------------------------
# 1. conversion block default
# ---------------------------------------------------------------------------------------------
def test_block_default_is_per_direction_and_env_knob(monkeypatch):
    """25.10. window: Marlin->native weights 256, every other direction 1024, scales 1024 (flat)."""
    monkeypatch.delenv(K.LAYOUT_BLOCK_ENV, raising=False)
    assert K.DEFAULT_BLOCK == 1024 and K.DIRECTION_WEIGHT_BLOCK == {(L.MARLIN, L.NATIVE): 256}
    assert K.resolve_block(None, L.MARLIN, L.NATIVE, "weights") == 256
    assert K.resolve_block(None, L.MARLIN, L.NATIVE, "scales") == 1024
    for src, dst in [(L.NATIVE, L.MARLIN), (L.NATIVE, L.GGML), (L.GGML, L.NATIVE), (L.MARLIN, L.GGML), (L.GGML, L.MARLIN)]:
        assert K.resolve_block(None, src, dst, "weights") == 1024, (src, dst)
        assert K.resolve_block(None, src, dst, "scales") == 1024
    assert K.resolve_block() == 1024
    monkeypatch.setenv(K.LAYOUT_BLOCK_ENV, "512")
    assert K.resolve_block(None, L.MARLIN, L.NATIVE, "weights") == 512 and K.resolve_block(None, L.NATIVE, L.MARLIN, "scales") == 512
    assert K.resolve_block(1024, L.MARLIN, L.NATIVE, "weights") == 1024, "an explicit argument beats the env"
    for bad in ("100", "0", "8192", "64", "abc"):
        monkeypatch.setenv(K.LAYOUT_BLOCK_ENV, bad)
        with pytest.raises(ValueError):
            K.resolve_block()
    monkeypatch.setenv(K.LAYOUT_BLOCK_ENV, "")
    assert K.resolve_block(None, L.MARLIN, L.NATIVE, "weights") == 256, "empty env = unset"
    with pytest.raises(ValueError, match="power of two"):
        K.resolve_block(300)


def test_launchers_use_the_resolved_block(monkeypatch):
    seen = []

    class Spy:
        def __init__(self, real, tag):
            self.real, self.tag = real, tag

        def __getitem__(self, grid):
            def run(*a, **kw):
                seen.append((self.tag, kw["SRC"], kw["DST"], kw["BLOCK"]))
                return self.real[grid](*a, **kw)

            return run

    monkeypatch.setattr(K, "_convert_weight_kernel", Spy(K._convert_weight_kernel, "w"))
    monkeypatch.setattr(K, "_convert_scale_kernel", Spy(K._convert_scale_kernel, "s"))
    monkeypatch.delenv(K.LAYOUT_BLOCK_ENV, raising=False)
    nb = T0.rand_native(2, 128, 64, seed=3)
    mb = L.native_to_marlin(nb)
    M, N = K.MARLIN_C, K.NATIVE_C
    K.convert_block(mb, L.NATIVE)  # Marlin -> native: weights 256, scales 1024
    assert {(t, b) for t, src, dst, b in seen} == {("w", 256), ("s", 1024)}, seen
    seen.clear()
    K.convert_block(nb, L.MARLIN)  # native -> Marlin: 1024 everywhere
    assert {b for *_, b in seen} == {1024} and all((src, dst) == (N, M) for _, src, dst, _ in seen)
    seen.clear()
    monkeypatch.setenv(K.LAYOUT_BLOCK_ENV, "128")
    K.convert_block(mb, L.NATIVE)
    assert {b for *_, b in seen} == {128}
    seen.clear()
    K.convert_block(mb, L.NATIVE, block=512)
    assert {b for *_, b in seen} == {512}


def test_conversion_is_bit_identical_across_blocks(monkeypatch):
    monkeypatch.delenv(K.LAYOUT_BLOCK_ENV, raising=False)
    nb = T0.rand_native(3, 128, 64, seed=9)
    mb = L.native_to_marlin(nb)
    ref_n = K.marlin_to_native_gpu(mb)  # default (weights 256)
    ref_m = K.native_to_marlin_gpu(nb)
    for blk in (128, 1024):
        n2 = K.convert_block(mb, L.NATIVE, block=blk)
        m2 = K.convert_block(nb, L.MARLIN, block=blk)
        for f in ("w13", "w2", "s13", "s2"):
            assert torch.equal(getattr(n2, f).contiguous().view(torch.uint8), getattr(ref_n, f).contiguous().view(torch.uint8)), (blk, f)
            assert torch.equal(getattr(m2, f).contiguous().view(torch.uint8), getattr(ref_m, f).contiguous().view(torch.uint8)), (blk, f)
    # and the default equals the reference of the layouts module
    for f in ("w13", "w2"):
        assert torch.equal(getattr(ref_n, f), getattr(nb, f))
        assert torch.equal(getattr(ref_m, f), getattr(L.native_to_marlin(nb), f))


# ---------------------------------------------------------------------------------------------
# 2. compact_align vs the python reference
# ---------------------------------------------------------------------------------------------
def align_reference(ids: torch.Tensor, bs: int, s: int):
    """vLLM moe_align_block_size semantics, invalid lanes ignored: experts without a live lane get no block."""
    flat = ids.reshape(-1)
    n = flat.numel()
    srt, eid = [], []
    for e in range(s):
        lanes = torch.nonzero(flat == e).flatten().tolist()
        if not lanes:
            continue
        pad = (-len(lanes)) % bs
        srt += lanes + [n] * pad
        eid += [e] * ((len(lanes) + pad) // bs)
    return srt, eid


@pytest.mark.parametrize("t,k", [(1, 10), (4, 10), (9, 3), (40, 4)])
@pytest.mark.parametrize("bs", [8, 16, 48, 64])
@pytest.mark.parametrize("s", [1, 3, 92])
def test_compact_align_matches_reference(t, k, bs, s):
    g = torch.Generator().manual_seed(t * 1000 + k * 100 + bs + s)
    for dead_frac in (0.0, 0.7):
        ids = torch.randint(0, s, (t, k), generator=g)
        ids = torch.where(torch.rand(t, k, generator=g) < dead_frac, torch.full_like(ids, -1), ids).to(torch.int32)
        srt, eid, post = compact_align(ids, bs, s)
        want_s, want_e = align_reference(ids, bs, s)
        n = int(post)
        assert srt.dtype == eid.dtype == post.dtype == torch.int32 and tuple(post.shape) == (1,)
        assert n == len(want_s) and n % bs == 0
        assert srt[:n].tolist() == want_s and eid[: n // bs].tolist() == want_e
        assert bool((srt[n:] == t * k).all()), "tail of sorted_token_ids is the sentinel"
        # static shapes: length depends on (lanes, slots, block) only, a block multiple, <= the upstream bound
        assert srt.numel() == compact_sorted_len(t * k, s, bs) and srt.numel() % bs == 0
        assert eid.numel() == srt.numel() // bs
        assert srt.numel() <= t * k + (s + 1) * (bs - 1) + bs or t * k < s + 1
        assert n <= srt.numel()


def test_compact_align_edge_cases():
    ids = torch.full((4, 10), -1, dtype=torch.int32)
    srt, eid, post = compact_align(ids, 8, 92)
    assert int(post) == 0 and bool((srt == 40).all())
    ids = torch.full((4, 10), 5, dtype=torch.int32)  # one expert, all lanes: 40 lanes -> 5 blocks of 8
    srt, eid, post = compact_align(ids, 8, 92)
    assert int(post) == 40 and srt[:40].tolist() == list(range(40)) and eid[:5].tolist() == [5] * 5
    # out-of-range ids (>= S) cannot raise on a device: dropped like -1
    ids = torch.tensor([[0, 7, 1, -1]], dtype=torch.int32)
    srt, eid, post = compact_align(ids, 4, 3)
    assert int(post) == 8 and srt[:8].tolist() == [0, 4, 4, 4, 2, 4, 4, 4] and eid[:2].tolist() == [0, 1]
    # int64 ids work as well
    s2 = compact_align(ids.long(), 4, 3)
    assert torch.equal(s2[0], srt) and torch.equal(s2[1], eid)
    # same output shapes for different data (graph safety)
    a = compact_align(torch.randint(-1, 5, (6, 3), dtype=torch.int32), 8, 5)
    b = compact_align(torch.full((6, 3), -1, dtype=torch.int32), 8, 5)
    assert [x.shape for x in a] == [x.shape for x in b]
    with pytest.raises(ValueError):
        compact_align(ids, 0, 3)


def test_compact_is_never_longer_than_the_ep_form():
    """The EP (-1 bucket) form pads one more bucket; the compact form's static length is not above it."""
    for n, s, bs in [(40, 92, 8), (3000, 92, 64), (3000, 134, 16), (8, 92, 8)]:
        ep = n * bs if n < s + 1 else n + (s + 1) * (bs - 1)
        assert compact_sorted_len(n, s, bs) <= -(-ep // bs) * bs


# ---------------------------------------------------------------------------------------------
# 3. the real fused_marlin_moe, masked vs compact, on emulated CUDA ops
# ---------------------------------------------------------------------------------------------
import flliper.srt.layers.moe.fused_moe_triton as FM  # noqa: E402
import flliper.srt.layers.moe.fused_moe_triton.fused_marlin_moe as FMM_REGISTERED  # noqa: E402,F401
import flliper.srt.utils.custom_op as custom_op  # noqa: E402


def _load_raw_fused_module():
    """``fused_marlin_moe`` is a registered torch custom op (CUDA dispatch only; the python function is gone from
    the module). Execute the very same source file once more with the registration decorator replaced by the
    identity, to get the plain function this test can drive on the CPU. Same file, same code path."""
    import importlib.util

    path = FMM_REGISTERED.__file__
    spec = importlib.util.spec_from_file_location("fused_marlin_moe_raw_for_test", path)
    mod = importlib.util.module_from_spec(spec)
    orig = custom_op.register_custom_op
    custom_op.register_custom_op = lambda *a, **kw: (lambda f: f)
    try:
        spec.loader.exec_module(mod)
    finally:
        custom_op.register_custom_op = orig
    return mod


FMM = _load_raw_fused_module()


def sgl_align_ep(topk_ids: torch.Tensor, block_size: int, num_experts: int):
    """Torch emulation of the in-tree moe_align_block_size (sgl op, num_experts + 1 buckets, ids shifted by one):
    the -1 lanes form bucket 0 and become blocks with expert id -1, FIRST; experts without lanes get no block."""
    flat = topk_ids.reshape(-1).long()
    n = flat.numel()
    max_len = n * block_size if n < num_experts + 1 else n + (num_experts + 1) * (block_size - 1)
    srt, eid = [], []
    for bucket in range(num_experts + 1):
        lanes = torch.nonzero(flat + 1 == bucket).flatten().tolist()
        if not lanes:
            continue
        pad = (-len(lanes)) % block_size
        srt += lanes + [n] * pad
        eid += [bucket - 1] * ((len(lanes) + pad) // block_size)
    post = len(srt)
    srt = srt + [n] * (max_len - len(srt))
    eid = eid + [0] * (-(-max_len // block_size) - len(eid))
    return (torch.tensor(srt, dtype=torch.int32), torch.tensor(eid, dtype=torch.int32),
            torch.tensor([post], dtype=torch.int32))


class EmulatedMarlinOps:
    """Torch stand-ins for the CUDA-only names of fused_marlin_moe. The GEMM walks the aligned structure exactly as
    the Marlin kernel does (blocks < num_tokens_post_padded / moe_block_size, expert from expert_ids[block], lanes
    from sorted_token_ids with the ``size_m * top_k`` sentinel; -1 blocks skipped under is_ep) and POISONS the
    output rows it does not write with NaN, so a consumer of an unwritten row cannot hide."""

    def __init__(self, arena: L.MarlinExpertBlock):
        nb = L.marlin_to_native(arena, impl="ref")
        w13, w2 = T0.dequant_native(nb)  # native order [up, gate]
        i = arena.inter
        w13_marlin = torch.cat((w13[:, i:], w13[:, :i]), dim=1)  # Marlin order [gate, up]
        self.dense = {arena.w13.data_ptr(): w13_marlin, arena.w2.data_ptr(): w2}
        self.calls = []

    def gemm(self, a, c, b_q_weight, b_bias, b_scales, global_scale, b_zeros, g_idx, perm, workspace,
             sorted_token_ids, expert_ids, num_tokens_post_padded, topk_weights, moe_block_size, top_k,
             mul_topk_weights, is_ep, b_q_type, size_m, size_n, size_k, is_k_full, use_atomic_add, use_fp32_reduce,
             is_zp_float):
        w = self.dense[b_q_weight.data_ptr()]
        assert w.shape[1] == size_n and w.shape[2] == size_k
        n_lanes = size_m * top_k
        self.calls.append(dict(post=int(num_tokens_post_padded), bs=moe_block_size, is_ep=is_ep,
                               blocks=[int(x) for x in expert_ids[: int(num_tokens_post_padded) // moe_block_size]]))
        if not mul_topk_weights:
            # GEMM1 writes the shared cache13 arena (cache3 is a view of it): poison all of it. Rows no block writes
            # stay NaN; the function's own zero_() of cache3 (EP form) must clean the GEMM2 output rows.
            c.fill_(float("nan"))
        flat_w = topk_weights.reshape(-1)
        for b in range(int(num_tokens_post_padded) // moe_block_size):
            e = int(expert_ids[b])
            if is_ep and e == -1:
                continue
            for lane in sorted_token_ids[b * moe_block_size:(b + 1) * moe_block_size].tolist():
                if lane >= n_lanes:
                    continue
                row = lane // top_k
                v = w[e] @ a[row].float()
                if mul_topk_weights:
                    v = v * float(flat_w[lane])
                c[lane] = v.to(c.dtype)
        return c

    @staticmethod
    def silu_and_mul(x, out):
        n = out.shape[-1]
        out.copy_((F.silu(x[:, :n].float()) * x[:, n:].float()).to(out.dtype))

    @staticmethod
    def moe_sum_reduce(x, out, scale):
        acc = torch.zeros(out.shape, dtype=torch.float32)
        for j in range(x.shape[1]):  # fixed order: the same adds as the dense reference
            acc += x[:, j].float()
        out.copy_((acc * scale).to(out.dtype))


@pytest.fixture
def real_fused(monkeypatch):
    """Patch the CUDA-only parts and return (callable, emulation-registry)."""
    state = {}

    def install(arena):
        ops = EmulatedMarlinOps(arena)
        state["ops"] = ops
        monkeypatch.setattr(FMM, "moe_wna16_marlin_gemm", ops.gemm, raising=False)
        monkeypatch.setattr(FMM, "get_scalar_type", lambda *a, **k: "float4_e2m1f")  # sgl_kernel is not importable
        monkeypatch.setattr(FMM, "silu_and_mul", ops.silu_and_mul, raising=False)
        monkeypatch.setattr(FMM, "moe_sum_reduce", ops.moe_sum_reduce, raising=False)
        monkeypatch.setattr(FM, "moe_align_block_size", sgl_align_ep)
        monkeypatch.setattr(G, "FUSED_MARLIN_MOE", FMM.fused_marlin_moe)
        return ops

    return install


def _call(x, arena, ids, w, mode):
    ws = torch.zeros(64, dtype=torch.int32)  # a supplied workspace: no torch.cuda query
    return G.marlin_masked_moe(x, arena, ids, w, mode=mode, workspace=ws)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_real_fused_marlin_moe_compact_equals_masked_on_every_tier(real_fused, seed):
    nb, tmap, arenas, experts_of = T0._setup(seed)
    x, ids, w = T0._inputs(seed)
    win = classify_triton(tmap, 0, ids)
    tot_c = torch.zeros(T0.T, T0.H)
    tot_f = torch.zeros(T0.T, T0.H)
    nonempty = 0
    for t in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU):
        local = win.ids_by_tier[t]
        if arenas[t].num_experts == 0:
            continue
        nonempty += int((local >= 0).any())
        ops = real_fused(arenas[t])
        oc = _call(x, arenas[t], local, w, "compact")
        call_c = ops.calls[-2:]
        of = _call(x, arenas[t], local, w, "filtered")
        call_f = ops.calls[-2:]
        assert torch.equal(oc, of), f"tier {t}: compact != masked (bit-exact required)"
        assert not torch.isnan(oc).any(), "an unwritten (poisoned) row leaked into the output"
        # structure: the compact call walks only present experts, the masked one also steps over -1 blocks
        assert all(e >= 0 for c in call_c for e in c["blocks"]), "compact structure has no -1 block"
        live_blocks_f = [e for c in call_f for e in c["blocks"] if e >= 0]
        assert [e for c in call_c for e in c["blocks"]] == live_blocks_f
        assert all(c["is_ep"] for c in call_c + call_f)
        if bool((local < 0).any()):
            assert any(e == -1 for c in call_f for e in c["blocks"])
            assert sum(c["post"] for c in call_c) < sum(c["post"] for c in call_f)
        tot_c += oc.float()
        tot_f += of.float()
    assert nonempty >= 3
    ref = T0._dense(nb, x, ids, w)
    torch.testing.assert_close(tot_c, ref, rtol=3e-2, atol=3e-2 * float(ref.abs().max()))
    assert torch.equal(tot_c, tot_f)


def test_real_fused_all_dead_is_exact_zero_and_no_work(real_fused):
    nb, tmap, arenas, experts_of = T0._setup(5)
    arena = arenas[TIER_HOST]
    ops = real_fused(arena)
    x, ids, w = T0._inputs(5)
    dead = torch.full((T0.T, T0.K), -1, dtype=torch.int32)
    out = _call(x, arena, dead, w, "compact")
    assert float(out.abs().max()) == 0.0 and not torch.isnan(out).any()
    assert [c["post"] for c in ops.calls] == [0, 0], "no block at all for an all-dead tier"


def test_real_fused_bigger_window_block_sizes(real_fused):
    """T=40 x k=4 over 12 slots picks block_size_m > 8: padding paths of the align must agree as well."""
    nb = T0.rand_native(12, T0.H, T0.I, seed=21)
    arena = L.native_to_marlin(nb)
    ops = real_fused(arena)
    g = torch.Generator().manual_seed(7)
    t, k = 40, 4
    x = torch.randn(t, T0.H, generator=g).to(torch.bfloat16)
    ids = torch.randint(0, 12, (t, k), generator=g)
    ids = torch.where(torch.rand(t, k, generator=g) < 0.5, torch.full_like(ids, -1), ids).to(torch.int32)
    w = torch.rand(t, k, generator=g)
    oc = _call(x, arena, ids, w, "compact")
    of = _call(x, arena, ids, w, "filtered")
    bs = {c["bs"] for c in ops.calls}
    assert bs != {8}, bs
    assert torch.equal(oc, of)
    ref = T0._moe(x, *T0.dequant_native(nb), ids, w, gate_first=False)
    torch.testing.assert_close(oc.float(), ref, rtol=3e-2, atol=3e-2 * float(ref.abs().max()))


# ---------------------------------------------------------------------------------------------
# 4. wrapper defaults
# ---------------------------------------------------------------------------------------------
def test_wrapper_default_mode_is_filtered_everywhere(monkeypatch):
    """26.10.: the 25.10. Form B window measured compact losing to filtered at decode (2.0-3.7x in a graph) and never winning
    at prefill, so the DEFAULT is the fast one at every size; ``auto`` (compact <= 8 tokens) stays an opt-in via the env."""
    monkeypatch.delenv(G.MARLIN_CALL_ENV, raising=False)
    monkeypatch.delenv(G.COMPACT_MAX_TOKENS_ENV, raising=False)
    assert G.DEFAULT_MODE == "filtered" and G.MODES == ("auto", "compact", "filtered", "zero_row")
    assert G.DEFAULT_COMPACT_MAX_TOKENS == 8  # formhp-s GPU window: compact ties filtered at T<=8, loses from T=32
    for t in (None, 1, 4, 8, 9, 32, 64, 65, 512, 2048, 8192):
        assert G.resolve_mode(None, t) == "filtered", t
    assert G.resolve_mode(None, 4, 92) == "filtered"
    # an empty env value is the default too
    monkeypatch.setenv(G.MARLIN_CALL_ENV, "")
    assert G.resolve_mode(None, 1) == "filtered"
    # explicit forms are never rewritten
    assert G.resolve_mode("compact", 8192) == "compact" and G.resolve_mode("filtered", 1) == "filtered"
    assert G.resolve_mode("zero_row", 1) == "zero_row"
    # through the plan (meta tensors)
    for t in (8, 8192):
        assert G.check_marlin_call(*(lambda x, ids, w: (x, T0.meta_arena(), ids, w))(*T0.meta_call(t=t))).mode == "filtered"


def test_wrapper_env_override_keeps_working(monkeypatch):
    monkeypatch.delenv(G.COMPACT_MAX_TOKENS_ENV, raising=False)
    monkeypatch.setenv(G.MARLIN_CALL_ENV, "auto")  # the old default, opt-in
    for t in (1, 4, 8):
        assert G.resolve_mode(None, t) == "compact", t
    for t in (9, 32, 64, 65, 512, 2048, 8192):
        assert G.resolve_mode(None, t) == "filtered", t
    assert G.resolve_mode(None, None) == "compact"
    assert G.check_marlin_call(*(lambda x, ids, w: (x, T0.meta_arena(), ids, w))(*T0.meta_call(t=8))).mode == "compact"
    assert G.check_marlin_call(*(lambda x, ids, w: (x, T0.meta_arena(), ids, w))(*T0.meta_call(t=8192))).mode == "filtered"
    monkeypatch.setenv(G.COMPACT_MAX_TOKENS_ENV, "2048")
    assert G.resolve_mode(None, 2048) == "compact" and G.resolve_mode(None, 2049) == "filtered"
    monkeypatch.setenv(G.MARLIN_CALL_ENV, "filtered")
    assert G.resolve_mode(None, 1) == "filtered" and G.resolve_mode("zero_row", 1) == "zero_row"
    monkeypatch.setenv(G.MARLIN_CALL_ENV, "compact")
    assert G.resolve_mode(None, 8192) == "compact"
    monkeypatch.setenv(G.MARLIN_CALL_ENV, "fast")
    with pytest.raises(G.MarlinCallError, match="mode"):
        G.resolve_mode(None, 1)


def test_live_tier_experts_follow_the_module_default_and_the_env(monkeypatch):
    """MarlinTierExperts used to hard-wire mode="filtered" (the env knob never reached the live path); None now defers to
    marlin_masked_moe, i.e. FLLIPER_FORMHP_MARLIN_CALL else filtered."""
    import inspect

    from flliper.srt.formhp_construct import MarlinTierExperts

    assert inspect.signature(MarlinTierExperts.__init__).parameters["mode"].default is None
    monkeypatch.delenv(G.MARLIN_CALL_ENV, raising=False)
    assert MarlinTierExperts(arenas=None).mode is None  # resolved per call by the module: filtered
    assert G.resolve_mode(MarlinTierExperts(arenas=None).mode, 1) == "filtered"
    monkeypatch.setenv(G.MARLIN_CALL_ENV, "zero_row")
    assert G.resolve_mode(MarlinTierExperts(arenas=None).mode, 1) == "zero_row"


def test_prefill_window_goes_through_the_filtered_runner_form(monkeypatch):
    seen = {}

    def stub(**kw):
        seen.update(kw, active=filtered_lanes.is_active())
        return torch.empty_like(kw["hidden_states"])

    monkeypatch.setattr(G, "FUSED_MARLIN_MOE", stub)
    monkeypatch.delenv(G.MARLIN_CALL_ENV, raising=False)
    monkeypatch.delenv(G.COMPACT_MAX_TOKENS_ENV, raising=False)
    x, ids, w = T0.meta_call(t=512)
    G.marlin_masked_moe(x, T0.meta_arena(), ids, w)
    assert "compact_lanes" not in seen and seen["active"] is True, "prefill chunk: filtered-lane (-1 skip) form"
    seen.clear()
    x, ids, w = T0.meta_call(t=4)  # 26.10.: the default is filtered at decode too; compact needs FLLIPER_FORMHP_MARLIN_CALL=auto
    G.marlin_masked_moe(x, T0.meta_arena(), ids, w)
    assert "compact_lanes" not in seen and seen["active"] is True
    seen.clear()
    monkeypatch.setenv(G.MARLIN_CALL_ENV, "auto")
    G.marlin_masked_moe(x, T0.meta_arena(), ids, w)
    assert seen["compact_lanes"] is True and seen["active"] is False


def test_wrapper_compact_passes_the_flag_and_not_the_mask(monkeypatch):
    seen = {}

    def stub(**kw):
        seen.update(kw, active=filtered_lanes.is_active())
        return torch.empty_like(kw["hidden_states"])

    monkeypatch.setattr(G, "FUSED_MARLIN_MOE", stub)
    monkeypatch.delenv(G.MARLIN_CALL_ENV, raising=False)
    x, ids, w = T0.meta_call()
    G.marlin_masked_moe(x, T0.meta_arena(), ids, w, mode="compact")  # explicit: compact is not the default since 26.10.
    assert seen["compact_lanes"] is True and seen["active"] is False and seen["expert_map"] is None
    assert seen["topk_weights"] is w, "compact mode does not rebuild the weights (dead lanes are in no block)"
    seen.clear()
    G.marlin_masked_moe(x, T0.meta_arena(), ids, w, mode="filtered")
    assert "compact_lanes" not in seen and seen["active"] is True


# ---------------------------------------------------------------------------------------------
# 5. W4A4 prefill scratch: ONE batched launch per tensor over the whole wave (not one per expert)
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("wave", [1, 3, 12])
def test_scratch_conversion_is_four_launches_whatever_the_wave_size(monkeypatch, wave):
    """The 25.10. GatherOnGpu finding (176 us/expert) is the torch gather fallback. The production dispatch
    (``convert_for_prefill(impl='auto')`` on CUDA tensors) runs the fused Triton kernel: grid (blocks, n_experts),
    so the launch count is 4 (w13/w2 weights + scales) for ANY wave, and per-expert cost has no launch term."""
    import flliper.srt.layers.moe.formhp_host_prefill_arith as A

    launches = []

    class Spy:
        def __init__(self, real):
            self.real = real

        def __getitem__(self, grid):
            def run(*a, **kw):
                launches.append(grid)
                return self.real[grid](*a, **kw)

            return run

    monkeypatch.setattr(K, "_convert_weight_kernel", Spy(K._convert_weight_kernel))
    monkeypatch.setattr(K, "_convert_scale_kernel", Spy(K._convert_scale_kernel))
    nb = T0.rand_native(12, 128, 64, seed=41)
    mb = L.native_to_marlin(nb)
    ids = [(5 * i + 2) % 12 for i in range(wave)]
    monkeypatch.setattr(A, "_fused_usable", lambda block: True)  # what the dispatch answers for CUDA tensors
    out = A.convert_for_prefill(mb, ids=ids, impl="auto")
    assert len(launches) == 4, launches
    assert all(g[1] == wave for g in launches), "grid dim 1 = n_experts: the whole wave in one launch"
    ref = L.marlin_to_native(mb, ids=ids, impl="ref")
    for f in ("w13", "w2"):
        assert torch.equal(getattr(out, f), getattr(ref, f)), f
    for f in ("s13", "s2"):
        assert torch.equal(getattr(out, f).contiguous().view(torch.uint8), getattr(ref, f).contiguous().view(torch.uint8)), f


def test_scratch_dispatch_never_picks_gather_for_cuda_blocks(monkeypatch):
    import flliper.srt.layers.moe.formhp_host_prefill_arith as A
    import flliper.srt.layers.moe.formhp_host_prefill_moe as M

    class FakeBlock:
        class w13:
            is_cuda = True

    monkeypatch.delenv(A.FUSED_LAYOUT_ENV, raising=False)
    assert A._fused_usable(FakeBlock) is True and M.conversion_impl(FakeBlock) == "fused"
    FakeBlock.w13.is_cuda = False
    assert M.conversion_impl(FakeBlock) == "gather"
    FakeBlock.w13.is_cuda = True
    monkeypatch.setenv(A.FUSED_LAYOUT_ENV, "0")
    assert M.conversion_impl(FakeBlock) == "gather", "the off-switch still works"
