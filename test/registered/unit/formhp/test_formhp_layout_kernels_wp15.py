"""Form B WP15 part B2: fused NVFP4 layout-conversion kernels vs the torch reference (bit-exact).

CPU only (``TRITON_INTERPRET=1`` executes the Triton source that the GPU window compiles). Oracle =
``nvfp4_expert_layouts`` reference conversions (pinned against the production Marlin preparation in
test_formhp_nvfp4_layouts_wp16.py), so the chain is: production Marlin == torch reference == kernel.

Pinned:
  * all six directed conversions (native<->Marlin, native<->ggml, Marlin<->ggml) over random codes and
    random representable block scales, at three geometries incl. a padded 128x4 swizzle (rows 192) and
    the real NF geometry (hidden 2560, inter 640; one expert, slow);
  * subsets ``ids`` (wave: permuted, repeated order) equal the reference's ``select``;
  * Marlin<->ggml in one pass equals the two-step chain (w13 [up, gate] <-> [gate, up] included);
  * round trips native -> Marlin -> native and native -> ggml -> Marlin -> ggml -> native are identity;
  * the kernel tables ARE the reference's (inverse of the weight permutation etc.);
  * global scales follow the reference (fp32 sidecar / bf16-rounded);
  * shape and layout refusals by name;
  * every kernel cross-compiles to cubin for sm_86 and sm_120 (subprocess, no GPU).
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

import flliper.srt.layers.quantization.nvfp4_expert_layouts as L
import flliper.srt.layers.quantization.nvfp4_expert_layout_kernels as K
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=400, suite="base-a-test-cpu")

DEV = "cuda" if (torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1") else "cpu"


def rand_native(e: int, h: int, i: int, seed: int = 0) -> L.NativeExpertBlock:
    g = torch.Generator().manual_seed(seed)
    w13 = torch.randint(0, 256, (e, 2 * i, h // 2), dtype=torch.uint8, generator=g)
    w2 = torch.randint(0, 256, (e, h, i // 2), dtype=torch.uint8, generator=g)
    # finite non-negative E4M3 codes only (the representable set of the Marlin byte trick)
    s13 = torch.randint(0, 0x7F, (e, 2 * i, h // 16), dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn)
    s2 = torch.randint(0, 0x7F, (e, h, i // 16), dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn)
    gs13 = torch.rand(e, generator=g) + 0.5
    gs2 = torch.rand(e, generator=g) + 0.5
    blk = L.native_block_from_checkpoint(w13, w2, s13, s2, gs13, gs2)
    return _to(blk)


def _to(b):
    for f in b.__dataclass_fields__:
        v = getattr(b, f)
        if isinstance(v, torch.Tensor):
            setattr(b, f, v.to(DEV))
    return b


def _bytes(t):
    return t.contiguous().view(torch.uint8).cpu()


def ref_ggml(nb: L.NativeExpertBlock, ids=None) -> K.GgmlExpertBlock:
    """Reference ggml block: per expert, per matrix ``native_to_ggml`` on the unswizzled row-major scales."""
    sel = list(range(nb.num_experts)) if ids is None else list(ids)
    h, i = nb.hidden, nb.inter
    s13 = L.unswizzle_blockscale_batched(nb.s13, 2 * i, h // 16)
    s2 = L.unswizzle_blockscale_batched(nb.s2, h, i // 16)
    w13 = torch.stack([L.native_to_ggml(nb.w13[e], s13[e]) for e in sel])
    w2 = torch.stack([L.native_to_ggml(nb.w2[e], s2[e]) for e in sel])
    ix = torch.tensor(sel, dtype=torch.long, device=nb.gs13.device)
    return K.GgmlExpertBlock(w13, w2, nb.gs13.index_select(0, ix), nb.gs2.index_select(0, ix))


def assert_native_eq(a: L.NativeExpertBlock, b: L.NativeExpertBlock, ctx=""):
    for f in ("w13", "w2", "s13", "s2"):
        x, y = getattr(a, f), getattr(b, f)
        assert x.shape == y.shape and x.dtype == y.dtype, f"{ctx}{f}: {x.shape}/{x.dtype} vs {y.shape}/{y.dtype}"
        assert torch.equal(_bytes(x), _bytes(y)), f"{ctx}{f}: bytes differ"
    assert torch.equal(a.gs13.cpu(), b.gs13.cpu()) and torch.equal(a.gs2.cpu(), b.gs2.cpu()), f"{ctx}global scale"


def assert_marlin_eq(a: L.MarlinExpertBlock, b: L.MarlinExpertBlock, ctx=""):
    for f in ("w13", "w2", "s13", "s2"):
        x, y = getattr(a, f), getattr(b, f)
        assert x.shape == y.shape and x.dtype == y.dtype, f"{ctx}{f}: {x.shape}/{x.dtype} vs {y.shape}/{y.dtype}"
        assert torch.equal(_bytes(x), _bytes(y)), f"{ctx}{f}: bytes differ"
    assert torch.equal(a.gs13.cpu(), b.gs13.cpu()) and torch.equal(a.gs2.cpu(), b.gs2.cpu()), f"{ctx}bf16 global scale"
    assert torch.equal(a.gs13_f32.cpu(), b.gs13_f32.cpu()), f"{ctx}fp32 sidecar"


def assert_ggml_eq(a: K.GgmlExpertBlock, b: K.GgmlExpertBlock, ctx=""):
    for f in ("w13", "w2"):
        x, y = getattr(a, f), getattr(b, f)
        assert x.shape == y.shape and x.dtype == torch.uint8, f"{ctx}{f}: {x.shape} vs {y.shape}"
        assert torch.equal(x.cpu(), y.cpu()), f"{ctx}{f}: bytes differ"
    assert torch.equal(a.gs13.cpu(), b.gs13.cpu()) and torch.equal(a.gs2.cpu(), b.gs2.cpu())


GEOMETRIES = [(128, 64), (192, 64), (256, 128)]  # (hidden, inter); 192 -> padded swizzle (rows 192 of Mp 256)


@pytest.mark.parametrize("h,i", GEOMETRIES)
def test_native_marlin_native_bit_exact(h, i):
    nb = rand_native(3, h, i, seed=h + i)
    ref_m = L.native_to_marlin(nb)
    got_m = K.native_to_marlin_gpu(nb)
    assert_marlin_eq(got_m, ref_m, "n2m ")
    got_n = K.marlin_to_native_gpu(ref_m)
    assert_native_eq(got_n, L.marlin_to_native(ref_m, impl="ref"), "m2n vs ref ")
    assert_native_eq(got_n, nb, "m2n == original ")
    assert_native_eq(K.marlin_to_native_gpu(got_m), nb, "n2m->m2n round trip ")


@pytest.mark.parametrize("h,i", [(128, 64), (192, 64)])
def test_native_ggml_directions(h, i):
    nb = rand_native(2, h, i, seed=7 * h + i)
    rg = ref_ggml(nb)
    gg = K.native_to_ggml_gpu(nb)
    assert_ggml_eq(gg, rg, "n2g ")
    back = K.ggml_to_native_gpu(gg)
    assert_native_eq(back, nb, "g2n == original ")


@pytest.mark.parametrize("h,i", [(128, 64), (192, 64)])
def test_marlin_ggml_one_pass_equals_chain(h, i):
    nb = rand_native(2, h, i, seed=3 * h + i)
    mb = L.native_to_marlin(nb)
    # Marlin -> ggml in ONE pass == native_to_ggml(marlin_to_native(.)) (w13: [gate, up] -> [up, gate])
    assert_ggml_eq(K.marlin_to_ggml_gpu(mb), ref_ggml(L.marlin_to_native(mb, impl="ref")), "m2g ")
    # ggml -> Marlin in one pass == native_to_marlin(ggml_to_native(.))
    assert_marlin_eq(K.ggml_to_marlin_gpu(ref_ggml(nb)), mb, "g2m ")
    # full cycle through all three layouts returns the original
    cyc = K.ggml_to_native_gpu(K.marlin_to_ggml_gpu(K.native_to_marlin_gpu(nb)))
    assert_native_eq(cyc, nb, "n->m->g->n ")


def test_subset_wave_permuted_and_repeated():
    nb = rand_native(5, 128, 64, seed=99)
    mb = L.native_to_marlin(nb)
    ids = [4, 0, 4, 2]
    assert_native_eq(K.marlin_to_native_gpu(mb, ids=ids), L.marlin_to_native(mb, ids=ids, impl="ref"), "m2n subset ")
    assert_marlin_eq(K.native_to_marlin_gpu(nb, ids=ids), L.native_to_marlin(L.NativeExpertBlock(
        nb.w13[ids], nb.w2[ids], nb.s13[ids], nb.s2[ids], nb.gs13[ids], nb.gs2[ids])), "n2m subset ")
    assert_ggml_eq(K.native_to_ggml_gpu(nb, ids=ids), ref_ggml(nb, ids), "n2g subset ")
    assert K.marlin_to_native_gpu(mb, ids=[3]).num_experts == 1


def test_global_scale_follows_reference():
    nb = rand_native(2, 128, 64, seed=1)
    mb = K.native_to_marlin_gpu(nb)
    assert torch.equal(mb.gs13_f32, nb.gs13)  # exact sidecar
    assert torch.equal(mb.gs13, L.global_scale_f32_to_marlin(nb.gs13))  # processed bf16 x 2**119
    side = K.marlin_to_native_gpu(mb)
    assert torch.equal(side.gs13, nb.gs13)  # sidecar wins -> exact
    bare = L.MarlinExpertBlock(mb.w13, mb.w2, mb.s13, mb.s2, mb.gs13, mb.gs2)  # no sidecar
    rounded = K.marlin_to_native_gpu(bare)
    assert torch.equal(rounded.gs13, L.global_scale_marlin_to_f32(mb.gs13))


def test_kernel_tables_are_the_reference_tables():
    from flliper.srt.layers.quantization import nvfp4_marlin_inplace as mi

    inv_w, perm_w, inv_s, perm_s, e2m, m2e = K.kernel_tables("cpu")
    pw, iw = mi._weight_perms("cpu")
    ps, is_ = mi._scale_perms("cpu")
    assert torch.equal(inv_w.long(), iw) and torch.equal(perm_w.long(), pw)
    assert torch.equal(inv_s.long(), is_) and torch.equal(perm_s.long(), ps)
    assert torch.equal(e2m, L._scale_luts()[0]) and torch.equal(m2e, L._scale_luts()[1])
    assert sorted(inv_w.tolist()) == list(range(1024)) and sorted(inv_s.tolist()) == list(range(64))


def test_refusals_by_name():
    nb = rand_native(1, 128, 64)
    with pytest.raises(ValueError, match="same"):
        K.convert_block(nb, L.NATIVE)
    with pytest.raises(ValueError, match="multiples of 64"):
        K.convert_weights(torch.zeros(1, 48, 24, dtype=torch.uint8), L.NATIVE, L.MARLIN, 48, 48)
    with pytest.raises(ValueError, match="does not match"):
        K.convert_weights(torch.zeros(1, 64, 33, dtype=torch.uint8), L.NATIVE, L.MARLIN, 64, 64)
    with pytest.raises(TypeError):
        K.convert_block(object(), L.NATIVE)
    with pytest.raises(ValueError, match="unknown layout"):
        K.convert_weights(torch.zeros(1, 64, 32, dtype=torch.uint8), "fp8", L.MARLIN, 64, 64)


def test_real_nf_geometry_one_expert():
    """hidden 2560 / inter 640 (w13 N=1280 K=2560, w2 N=2560 K=640): bit-exact. Slow in the interpreter
    (~35 s per direction)."""
    nb = rand_native(1, 2560, 640, seed=2026)
    ref_m = L.native_to_marlin(nb)
    assert_marlin_eq(K.native_to_marlin_gpu(nb), ref_m, "real n2m ")
    assert_native_eq(K.marlin_to_native_gpu(ref_m), nb, "real m2n ")
    assert_ggml_eq(K.marlin_to_ggml_gpu(ref_m), ref_ggml(nb), "real m2g ")


def test_convert_for_prefill_fused_dispatch_matches_gather():
    """The WP16 dispatch (formhp_host_prefill_arith.convert_for_prefill) reaches this kernel with impl='fused'."""
    from flliper.srt.layers.moe import formhp_host_prefill_arith as A

    nb = rand_native(4, 128, 64, seed=17)
    mb = L.native_to_marlin(nb)
    assert A.fused_kernel_available()
    for ids in (None, [3, 1]):
        fused = A.convert_for_prefill(mb, ids=ids, impl="fused")
        gather = A.convert_for_prefill(mb, ids=ids, impl="gather")
        assert_native_eq(fused, gather, f"ids={ids} ")


def test_cross_compile_sm86_sm120_no_gpu():
    code = textwrap.dedent(
        """
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ.pop("TRITON_INTERPRET", None)
        import itertools, triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        import flliper.srt.layers.quantization.nvfp4_expert_layout_kernels as K
        i = "i32"
        w_sig = {"src_ptr":"*u8","dst_ptr":"*u8","ids_ptr":"*i32","inv_ptr":"*i32","perm_ptr":"*i32","N":i,"K":i,
                 "src_stride":"i64","dst_stride":"i64","SRC":"constexpr","DST":"constexpr","SWAP":"constexpr",
                 "HAS_IDS":"constexpr","BLOCK":"constexpr","GB":"constexpr","GH":"constexpr"}
        s_sig = {"src_ptr":"*u8","dst_ptr":"*u8","ids_ptr":"*i32","invs_ptr":"*i32","perms_ptr":"*i32",
                 "luts_ptr":"*u8","rows":i,"kb":i,"kp4":i,"dst_count":i,"src_stride":"i64","dst_stride":"i64",
                 "SRC":"constexpr","DST":"constexpr","SWAP":"constexpr","HAS_IDS":"constexpr","BLOCK":"constexpr",
                 "SCALE_KIND":"constexpr"}
        n = 0
        for src, dst in itertools.permutations((0, 1, 2), 2):
            for cc in (86, 120):
                for fn, sig in ((K._convert_weight_kernel, w_sig), (K._convert_scale_kernel, s_sig)):
                    cx = {"SRC":src,"DST":dst,"SWAP":src == 1 or dst == 1,"HAS_IDS":True,"BLOCK":256 if (src, dst) == (1, 0) else 1024}
                    # the NVFP4 instances: the 36-byte ggml block (formhp-awqway-1031 GB / GH), the NVFP4 scale kind (formhp-i4layout-1031)
                    cx.update({"GB": 36, "GH": 4} if fn is K._convert_weight_kernel else {"SCALE_KIND": 0})
                    k = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=cx), target=GPUTarget("cuda", cc, 32))
                    assert len(k.asm["cubin"]) > 1000, (fn, src, dst, cc)
                    n += 1
        print("COMPILED-OK", n)
        """
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("TRITON_INTERPRET", None)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=1200)
    assert "COMPILED-OK 24" in r.stdout, r.stdout[-2000:] + r.stderr[-3000:]
