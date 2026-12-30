"""formhp-gdnout-1028: the GDN block's gated RMSNorm folded into its out_proj W8A16 GEMV (FORMHP-GDN-OUT) -- bit-identical to the pair.

FORMHP-DENSECLOCK-FINE on formb159 (bs6 = 48 rows, per GDN layer x 36): gnorm 4.1 us, out_proj 18.4 us on the tuned lane gemv:32,128,4,4,3
(HBM floor of its 15.7 MB: 8.8 us). The pair writes the normed activation and re-reads it in every N-tile CTA; the fused kernel runs the
1-pass norm's ops per K tile (one head) as the GEMV's prologue and the GEMV's own tile step / split-K fold after it.

Pinned (CPU, kernels under TRITON_INTERPRET=1): (1) fused vs the pair (``_layer_norm_fwd`` then ``formhp_fp8_gemv``) bit-identical for split
1 / 2 / 4, rows 17..64 at the lane's BLOCK_N, swish and sigmoid gates; wider BLOCK_N right to rounding (the interpreter's np.matmul rounds by
tile width -- 467 of 2048 fp32 outputs of [64,128]@[128,64] differ from the [:, :32] product -- while the GPU's mma chain fixes each output's K
order; the boot self-test compares the wider tile bitwise on the card); the arrival counters back at 0; (2) it declines where the
pair is not its reference (BLOCK_K != head dim, the norm's one-row tile, an unvalidated split-K, > 64 rows, strided input); (3) the self-test
passes against the module's own norm + out_proj and fails on a differing variant; a module or a lane the kernel does not fit is no failed test
but NOT APPLICABLE with the reason; (4) the switch; (5) the call site sits on the decode /
verify branch only, before the pair; (6) every launch ``gdn_out`` makes for the lanes' configs COMPILES for sm_120 (``triton.compile``, no GPU --
formb164 lost DFAST to a kernel the interpreter ran and the compiler refused), with no reduce over a whole head left to the compiler's layout
(the first version used tl.sum there: sm_120 laid it out [1, 16] x [4, 8] in some configs, another tree than the 1-pass kernel's) and the
squares as the 1-pass kernel's fma(x, x, acc) chain; (7) ``_row_ssq_1pass``'s column map and butterfly equal a model of the 1-pass kernel's
tree (8 ascending terms per 16-lane group, then 8 / 4 / 2 / 1).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=300, suite="base-a-test-cpu")

import ast
import os
import subprocess
import sys
import textwrap

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))

_MK = textwrap.dedent(
    """
    import os, types, torch
    from flliper.srt.layers import gdn_out_fused as gof
    from flliper.srt.layers.quantization import formhp_fp8_gemv as g
    from flliper.srt.layers.attention.fla import layernorm_gated as lg
    from flliper.srt.layers.quantization.formhp_dense_fp8 import FormhpDenseFp8LinearMethod
    DT = torch.bfloat16
    g.SplitKState.ok = True   # the one-launch split-K the boot validates (its own self-test needs a GPU)
    RPB = [4]
    lg.calc_rows_per_block = lambda M, dev: RPB[0]   # the GPU value for >= 15 tokens x 48 heads
    import contextlib
    lg.device_context = lambda d: contextlib.nullcontext()   # torch.cpu has no device context
    def mk(H=8, D=128, N=320, seed=1):
        gen = torch.Generator().manual_seed(seed)
        w = torch.randn(N, H * D, generator=gen) * 0.02
        s = (w.abs().amax(1) / 448.0).float().contiguous()
        w8 = (w / s[:, None]).to(torch.float8_e4m3fn).contiguous()
        nw = (1.0 + torch.randn(D, generator=gen) * 0.1).to(DT)
        return dict(H=H, D=D, N=N, w8=w8, s=s, nw=nw)
    def data(W, T, seed):
        gen = torch.Generator().manual_seed(seed)
        c = (torch.randn(T * W["H"], W["D"], generator=gen) * 0.7).to(DT)
        z = (torch.randn(T * W["H"], W["D"], generator=gen) * 1.3).to(DT)
        return c, z
    def pair(W, c, z, cfg, act="swish"):
        T = c.shape[0] // W["H"]
        x = lg._layer_norm_fwd(c, W["nw"], None, 1e-6, z=z, group_size=None, norm_before_gate=True, is_rms_norm=True, activation=act)[0]
        return g.formhp_fp8_gemv(x.view(T, -1), W["w8"], W["s"], DT, cfg=cfg, sk=True, max_rows=64, native=False)
    def fuse(W, c, z, cfg, act="swish", **kw):
        T = c.shape[0] // W["H"]
        return gof.gdn_out(c.view(T, -1), z.view(T, -1), W["nw"], 1e-6, act != "sigmoid", W["w8"], W["s"], cfg, native=False,
                           sk_ready=True, **kw)
    def same(a, b):
        return a is not None and b is not None and a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))
    class Lin(torch.nn.Module):
        def __init__(s, W, cfg):
            super().__init__()
            s.weight = W["w8"].t(); s.weight_scale = W["s"]; s.tp_size = 1; s.bias = None; s.cfg = cfg
            s.quant_method = FormhpDenseFp8LinearMethod()
        def forward(s, x):
            return g.formhp_fp8_gemv(x, s.weight.t(), s.weight_scale, x.dtype, cfg=s.cfg, sk=True, max_rows=64, native=False), None
    class Nrm(torch.nn.Module):
        def __init__(s, W, act="swish"):
            super().__init__()
            s.weight = W["nw"]; s.eps = 1e-6; s.bias = None; s.norm_before_gate = True; s.group_size = None; s.activation = act
        def forward(s, x, z):
            return lg._layer_norm_fwd(x, s.weight, None, s.eps, z=z, group_size=None, norm_before_gate=True, is_rms_norm=True,
                                      activation=s.activation)[0]
    def module(W, cfg):
        return types.SimpleNamespace(out_proj=Lin(W, cfg), norm=Nrm(W), local_num_v_heads=W["H"])
    """
)


def _run(code: str, **env_extra):
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY, **env_extra)
    p = subprocess.run([sys.executable, "-c", _MK + textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=1500)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return ast.literal_eval(out[0][4:])


def test_fused_is_bit_identical_to_the_pair():
    r = _run("""
        W = mk()
        res = []
        seed = 10
        for cfg in ((32, 128, 4, 4, 3), (16, 128, 1, 4, 3), (64, 128, 2, 4, 3)):
            for T in (17, 48, 64):
                seed += 1
                c, z = data(W, T, seed)
                ref = pair(W, c, z, cfg)
                res.append(same(ref, fuse(W, c, z, cfg)))     # the lane's BLOCK_N (kernel_block_n on 170 SMs for N = 320)
                for bn in (64, 128):
                    # a wider BLOCK_N: tiles / masks / counters right (the interpreter's np.matmul rounds by tile width, the GPU's mma
                    # chain does not -- the boot self-test pins those bits on the card)
                    y = fuse(W, c, z, cfg, bn=bn)
                    res.append(y is not None and bool(torch.allclose(y.float(), ref.float(), rtol=2e-2, atol=2e-2)))
        c, z = data(W, 24, 99)
        res.append(same(pair(W, c, z, (32, 128, 4, 4, 3), act="sigmoid"), fuse(W, c, z, (32, 128, 4, 4, 3), act="sigmoid")))
        res.append(all(int(b[1].count_nonzero()) == 0 for b in gof.GdnOutState.buffers.values()))
        print("RES", res)
    """)
    assert r and all(r), r


def test_declines_where_the_pair_is_not_its_reference():
    r = _run("""
        W = mk()
        c, z = data(W, 24, 3)
        T = 24
        out = [fuse(W, c, z, (32, 256, 4, 4, 3)) is None]                                        # BLOCK_K != head dim
        out.append(gof.gdn_out(c.view(T, -1), z.view(T, -1), W["nw"], 1e-6, True, W["w8"], W["s"], (32, 128, 4, 4, 3),
                               native=False, sk_ready=False) is None)                            # the three-launch split-K
        c65, z65 = data(W, 65, 4)
        out.append(fuse(W, c65, z65, (32, 128, 4, 4, 3)) is None)                                # > 64 rows
        cs = torch.empty(T, W["H"] * W["D"] * 2, dtype=DT)[:, ::2]
        out.append(gof.gdn_out(cs, z.view(T, -1), W["nw"], 1e-6, True, W["w8"], W["s"], (32, 128, 4, 4, 3),
                               native=False, sk_ready=True) is None)                             # strided rows
        m = module(W, (32, 128, 4, 4, 3))
        out.append(gof.fused(m, c, z, cfg=(32, 128, 4, 4, 3)) is not None)
        RPB[0] = 1
        out.append(gof.fused(m, c, z, cfg=(32, 128, 4, 4, 3)) is None)                           # the norm's one-row tile
        RPB[0] = 4
        m.norm.norm_before_gate = False
        out.append(gof.fused(m, c, z, cfg=(32, 128, 4, 4, 3)) is None)                           # another norm form
        print("RES", out)
    """)
    assert r == [True] * 7, r


def test_selftest_passes_and_fails_on_a_differing_variant():
    r = _run("""
        W = mk()
        cfg = (32, 128, 4, 4, 3)
        m = module(W, cfg)
        gof.lane_config = lambda method, layer, rows, x: cfg
        ok, why = gof.selftest(m, rows=(17, 48))
        real = gof.gdn_out
        def bad(*a, **k):
            y = real(*a, **k)
            y = y.clone(); y[0, 0] = -y[0, 0] if float(y[0, 0]) != 0.0 else 1.0
            return y
        gof.gdn_out = bad
        ok2, why2 = gof.selftest(m, rows=(17,))
        gof.gdn_out = real
        gof.lane_config = lambda method, layer, rows, x: None
        ok3, why3 = gof.selftest(m, rows=(17,))
        c, z = data(W, 17, 5)
        print("RES", [ok, "within the tolerance" in why, ok2, "differ from the pair" in why2, ok3, gof.maybe(m, c, z) is None])
    """)
    assert r == [True, True, False, True, None, True], r


def test_the_line_says_failed_only_where_something_was_wrong():
    """The first call on a card, five ways: the word FAILED belongs to a wrong result and to a test that broke off. A weight format the kernel does not read (the 27B's) and a lane it does not
    take are NOT APPLICABLE, and the tally of a start's self-tests (formhp_selftest_report) counts neither as a way that went off."""
    r = _run("""
        import logging
        from flliper.srt import formhp_selftest_report as rep
        from flliper.srt.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsLinearMethod
        W, cfg, said = mk(), (32, 128, 4, 4, 3), []
        class Note(logging.Handler):
            def emit(s, rec):
                said.append((rec.levelname, rec.getMessage(), rep.verdict(rec.getMessage(), rec.levelno)))
        gof.logger.addHandler(Note()); gof.logger.setLevel(logging.INFO)
        on_card = types.SimpleNamespace(is_cuda=True, dtype=None)            # what comes behind the verdict needs a card: here the first call ends with it
        real, lane = gof.gdn_out, lambda method, layer, rows, x: cfg
        def bad(*a, **k):
            y = real(*a, **k).clone(); y[0, 0] = 1.0 - y[0, 0]
            return y
        def broken(*a, **k):
            raise RuntimeError("no kernel")
        def first_call(mod, kernel=real, lane=lane):
            gof.GdnOutState.ok, gof.gdn_out, gof.lane_config = None, kernel, lane
            st = gof.selftest
            gof.selftest = lambda m: st(m, rows=(17,))
            try:
                left = gof.maybe(mod, on_card, on_card)
                assert gof.maybe(mod, on_card, on_card) is None                # said once
            finally:
                gof.selftest = st
            return left is None, gof.GdnOutState.ok
        other = module(W, cfg)
        other.out_proj.quant_method = CompressedTensorsLinearMethod.__new__(CompressedTensorsLinearMethod)
        res = [first_call(module(W, cfg)), first_call(other), first_call(module(W, cfg), lane=lambda *a: None), first_call(module(W, cfg), kernel=bad),
               first_call(module(W, cfg), kernel=broken)]
        print("RES", [res, said])
    """)
    res, said = r
    assert res == [(True, True), (True, False), (True, False), (True, False), (True, False)], res     # only a pass lets the kernel run
    assert [(lv, v) for lv, _m, v in said] == [("INFO", True), ("INFO", None), ("INFO", None), ("ERROR", False), ("ERROR", False)], said
    good, form, lane, wrong, broke = (m for _lv, m, _v in said)
    assert good.startswith("FORMHP-GDN-OUT self-test PASSED (")
    assert form == "FORMHP-GDN-OUT NOT APPLICABLE -> gnorm + out_proj (module is not the fusable pair: out_proj quant method CompressedTensorsLinearMethod)"
    assert lane == "FORMHP-GDN-OUT NOT APPLICABLE -> gnorm + out_proj (no self-test row count runs the fusable GEMV lane)"
    assert wrong.startswith("FORMHP-GDN-OUT self-test FAILED -> gnorm + out_proj (rows=17 ") and "outputs differ from the pair" in wrong
    assert broke == "FORMHP-GDN-OUT self-test FAILED -> gnorm + out_proj (RuntimeError: no kernel)"


def test_switch_default_on():
    r = _run("""
        out = [gof.gdn_out_on()]
        os.environ["FLLIPER_FORMHP_GDN_OUT"] = "0"
        out.append(gof.gdn_out_on())
        print("RES", out)
    """)
    assert r == [True, False], r


def test_call_site_on_the_decode_verify_branch_before_the_pair():
    src = open(os.path.join(_PY, "flliper", "srt", "models", "qwen3_5.py")).read()
    i_call = src.index("gdn_out_fused.maybe(self, core_attn_out, z)")
    i_guard = src.rindex("if not use_strided_prefill_z and len(z_shape_og) == 3:", 0, i_call)
    i_pair = src.index("core_attn_out = self.norm(core_attn_out, z)", i_call)
    assert i_guard < i_call < i_pair
    assert 'dense_mark("~gdnout")' in src[i_call:i_pair]


_COMPILE = textwrap.dedent(
    """
    import re, torch, triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from flliper.srt.layers import gdn_out_fused as gof
    from flliper.test import triton_compile_check as tcc
    gof._interpreting = lambda: False   # the card's form (GPU_TREE)
    DT = torch.bfloat16
    H, D, N = 48, 128, 2560                   # the NF GDN out_proj: 48 v-heads x 128 -> 2560
    w8 = (torch.randn(N, H * D) * 0.02).to(torch.float8_e4m3fn)
    s = torch.rand(N) * 1e-3 + 1e-4
    nw = torch.ones(D, dtype=DT)
    with tcc.capture(gof, "_gdn_out_kernel") as rec:
        for T, cfg in ((17, (16, 128, 4, 4, 3)), (24, (64, 128, 2, 4, 3)), (48, (32, 128, 4, 4, 3)), (64, (32, 128, 1, 8, 3))):
            for swish in (True, False):
                c = torch.randn(T, H * D).to(DT); z = torch.randn(T, H * D).to(DT)
                gof.gdn_out(c, z, nw, 1e-6, swish, w8, s, cfg, native=True, sk_ready=True)
    res = tcc.compile_all(rec, cc=120)
    bad = [k + " -> " + e for k, e in res if e is not None]
    lay = []
    for ln in rec:
        sig, cx, attrs, opts, key = tcc._signature(ln)
        k = triton.compile(ASTSource(fn=ln.fn, signature=sig, constexprs=cx, attrs=attrs), target=GPUTarget("cuda", 120, 32), options=opts)
        wide = re.search(r"\\}\\) : \\(tensor<\\d+x128xf32", k.asm["ttgir"])       # a reduce over a whole head: the compiler's tree
        sq = len(re.findall(r"fma\\.rn\\.f32(?:x2)?\\s+%\\w+, (%\\w+), \\1,", k.asm["ptx"]))   # fma(x, x, acc), scalar or f32x2: the 1-pass chain
        lay.append("none over 128" if (wide is None and sq > 0) else f"wide={wide is not None} sq_fma={sq}")
    ok_lay = all(l == "none over 128" for l in lay)
    print("RES", [len(rec), len(res), bad[:3], ok_lay, sorted(set(lay))[:3]])
    """
)


def test_every_launch_compiles_for_sm120_with_the_reference_row_sum_tree():
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _COMPILE], env=env, capture_output=True, text=True, timeout=1800)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    n_launch, n_variants, bad, ok_lay, lays = ast.literal_eval(out[0][4:])
    assert n_launch == 8 and n_variants >= 6, (n_launch, n_variants)
    assert bad == [], bad
    assert ok_lay, lays


def test_row_sum_tree_matches_the_1pass_kernels():
    r = _run("""
        import numpy as np
        gen = torch.Generator().manual_seed(9)
        res = []
        for M in (1, 7, 16, 48):
            BM = 16
            while BM < M:
                BM *= 2
            x = (torch.randn(M, 128, generator=gen) * 3).to(DT)
            out = torch.empty(M, dtype=torch.float32)
            gof._row_ssq_probe[(1,)](x, out, x.stride(0), M, BLOCK_M=BM)
            xf = x.float().numpy()
            lane = np.zeros((M, 16), dtype=np.float32)
            for l in range(16):                      # lane l holds columns 8l .. 8l+7, summed in order
                acc = xf[:, 8 * l] * xf[:, 8 * l]
                for j in range(1, 8):
                    acc = (acc + xf[:, 8 * l + j] * xf[:, 8 * l + j]).astype(np.float32)
                lane[:, l] = acc
            for half in (8, 4, 2, 1):                # shfl.bfly 8 / 4 / 2 / 1
                lane = (lane[:, :half] + lane[:, half:2 * half]).astype(np.float32)
            res.append(bool(np.array_equal(out.numpy().view(np.int32), lane[:, 0].view(np.int32))))
        print("RES", res)
    """)
    assert r == [True] * 4, r
