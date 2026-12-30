"""formhp-gdnin-1028: the GDN block's in_proj (qkvz) as one W8A16 kernel that writes mixed_qkv / z where the split kernel put them and copies
b / a out of the ba projection (FORMHP-GDN-IN) -- bit-identical to ``formhp_fp8_gemv(cfg)`` + ``fused_qkvzba_split_reshape_cat_contiguous``.

FORMHP-DENSECLOCK-FINE on formb159 (bs6 = 48 rows, per GDN layer x 36): in_proj 37-45 us + split 4-5 us; the qkvz weight's HBM floor 23.4 us.

Pinned (CPU, kernels under TRITON_INTERPRET=1): (1) fused vs the pair bit-identical (all four outputs) for split 1 / 2 / 4, BLOCK_K 128 / 256,
rows 1..64, a row-strided ba, the arrival counters back at 0; (2) it declines where the pair is not its reference (an unvalidated split-K,
> 64 rows, a column-strided input, a wrong N1); (3) the self-test passes against the module's own projections and fails on a differing
variant; (4) the switch; (5) the call site sits on the decode / verify branch before the in_proj + split; (6) every launch the wrapper makes
for the NF geometry COMPILES for sm_120 (``triton.compile``, no GPU -- the rule after formb164's DFAST).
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
    from flliper.srt.layers import gdn_in_fused as gif
    from flliper.srt.layers.quantization import formhp_fp8_gemv as g
    from flliper.jit_kernel.triton.gdn_fused_proj import fused_qkvzba_split_reshape_cat_contiguous as split
    from flliper.srt.layers.quantization.formhp_dense_fp8 import FormhpDenseFp8LinearMethod
    DT = torch.bfloat16
    g.SplitKState.ok = True   # the one-launch split-K the boot validates (its own self-test needs a GPU)
    HK, DK, HV, DV, K = 2, 32, 4, 32, 256
    N1 = 2 * HK * DK + HV * DV
    N = N1 + HV * DV
    def mk(seed=1):
        gen = torch.Generator().manual_seed(seed)
        w = torch.randn(N, K, generator=gen) * 0.02
        s = (w.abs().amax(1) / 448.0).float().contiguous()
        w8 = (w / s[:, None]).to(torch.float8_e4m3fn).contiguous()
        wba = (torch.randn(2 * HV, K, generator=gen) * 0.05).to(DT)
        return dict(w8=w8, s=s, wba=wba)
    def data(T, seed, strided_ba=False):
        gen = torch.Generator().manual_seed(seed)
        h = torch.randn(T, K, generator=gen).to(DT)
        ba = torch.randn(T, 2 * HV * (2 if strided_ba else 1), generator=gen).to(DT)
        return h, (ba[:, : 2 * HV] if strided_ba else ba)
    def pair(W, h, ba, cfg):
        y = g.formhp_fp8_gemv(h, W["w8"], W["s"], DT, cfg=cfg, sk=True, max_rows=64, native=False)
        return split(y, ba, HK, HV, DK, DV)
    def fuse(W, h, ba, cfg, **kw):
        out = gif.gdn_in(h, W["w8"], W["s"], N1, ba, cfg, native=False, **dict(dict(sk_ready=True), **kw))
        if out is None:
            return None
        y1, y2, b, a = out
        return y1, y2.view(y2.shape[0], HV, DV), b, a
    def same(x, y):
        return x is not None and y is not None and all(
            p.shape == q.shape and torch.equal(p.reshape(-1).view(torch.int16), q.reshape(-1).view(torch.int16)) for p, q in zip(x, y))
    class Lin(torch.nn.Module):
        def __init__(s, W, cfg):
            super().__init__()
            s.weight = W["w8"].t(); s.weight_scale = W["s"]; s.tp_size = 1; s.bias = None; s.cfg = cfg
            s.quant_method = FormhpDenseFp8LinearMethod()
        def forward(s, x):
            return g.formhp_fp8_gemv(x, s.weight.t(), s.weight_scale, x.dtype, cfg=s.cfg, sk=True, max_rows=64, native=False), None
    class Ba(torch.nn.Module):
        def __init__(s, W):
            super().__init__(); s.w = W["wba"]
        def forward(s, x):
            return x @ s.w.t(), None
    def module(W, cfg):
        return types.SimpleNamespace(in_proj_qkvz=Lin(W, cfg), in_proj_ba=Ba(W), local_num_k_heads=HK, local_num_v_heads=HV,
                                     head_k_dim=DK, head_v_dim=DV)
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
        for cfg in ((32, 128, 2, 4, 3), (16, 256, 1, 4, 3), (64, 128, 1, 4, 3), (32, 64, 4, 4, 3)):
            for T in (1, 6, 17, 48, 64):
                seed += 1
                h, ba = data(T, seed, strided_ba=(T == 17))
                res.append(same(pair(W, h, ba, cfg), fuse(W, h, ba, cfg)))
        res.append(all(int(b[1].count_nonzero()) == 0 for b in gif.GdnInState.buffers.values()))
        print("RES", res)
    """)
    assert r and all(r), r


def test_declines_where_the_pair_is_not_its_reference():
    r = _run("""
        W = mk()
        h, ba = data(24, 3)
        out = [fuse(W, h, ba, (32, 128, 2, 4, 3), sk_ready=False) is None]                       # the three-launch split-K
        h65, ba65 = data(65, 4)
        out.append(fuse(W, h65, ba65, (32, 128, 2, 4, 3)) is None)                               # > 64 rows
        hs = torch.empty(24, 2 * K, dtype=DT)[:, ::2]
        out.append(gif.gdn_in(hs, W["w8"], W["s"], N1, ba, (32, 128, 2, 4, 3), native=False, sk_ready=True) is None)
        out.append(gif.gdn_in(h, W["w8"], W["s"], N, ba, (32, 128, 2, 4, 3), native=False, sk_ready=True) is None)   # N1 = N
        out.append(gif.gdn_in(h, W["w8"], W["s"], N1, ba, (32, 128, 1, 4, 3), native=False, sk_ready=True) is not None)
        print("RES", out)
    """)
    assert r == [True] * 5, r


def test_selftest_passes_and_fails_on_a_differing_variant():
    r = _run("""
        W = mk()
        cfg = (32, 128, 2, 4, 3)
        m = module(W, cfg)
        gif._tile = lambda method, layer, rows, x: cfg
        ok, why = gif.selftest(m, rows=(6, 48))
        real = gif.gdn_in
        def bad(*a, **k):
            y1, y2, b, a_ = real(*a, **k)
            a_ = a_.clone(); a_[0, 0] = -a_[0, 0] if float(a_[0, 0]) != 0.0 else 1.0
            return y1, y2, b, a_
        gif.gdn_in = bad
        ok2, why2 = gif.selftest(m, rows=(6,))
        gif.gdn_in = real
        gif._tile = lambda method, layer, rows, x: None
        ok3, why3 = gif.selftest(m, rows=(6,))
        h, _ = data(6, 5)
        print("RES", [ok, "within the tolerance" in why, ok2, "a differs from the pair" in why2, ok3, gif.maybe(m, h) is None])
    """)
    assert r == [True, True, False, True, False, True], r


def test_switch_default_on():
    r = _run("""
        out = [gif.gdn_in_on()]
        os.environ["FLLIPER_FORMHP_GDN_IN"] = "0"
        out.append(gif.gdn_in_on())
        print("RES", out)
    """)
    assert r == [True, False], r


def test_call_site_on_the_decode_verify_branch_before_the_pair():
    src = open(os.path.join(_PY, "flliper", "srt", "models", "qwen3_5.py")).read()
    i_call = src.index("gdn_in_fused.maybe(self, hidden_states)")
    i_guard = src.rindex("not forward_batch.forward_mode.is_extend_without_speculative()", 0, i_call)
    i_pair = src.index("self._forward_input_proj(", i_call)
    assert i_guard < i_call < i_pair
    assert 'dense_mark("~gdnin")' in src[i_pair:src.index("\n    def ", i_pair)]


_COMPILE = textwrap.dedent(
    """
    import torch
    from flliper.srt.layers import gdn_in_fused as gif
    from flliper.test import triton_compile_check as tcc
    DT = torch.bfloat16
    K, N1, HV, DV = 2560, 10240, 48, 128          # the NF GDN in_proj: [q|k|v] 10240 + z 6144 over hidden 2560; ba 2 x 48
    N = N1 + HV * DV
    w8 = (torch.randn(N, K) * 0.02).to(torch.float8_e4m3fn)
    s = torch.rand(N) * 1e-3 + 1e-4
    with tcc.capture(gif, "_gdn_in_kernel") as rec:
        for T, cfg in ((1, (16, 256, 1, 4, 3)), (6, (16, 256, 2, 4, 3)), (24, (64, 128, 2, 4, 3)), (48, (64, 128, 1, 4, 3)),
                       (48, (32, 128, 4, 4, 3)), (64, (128, 128, 2, 8, 3))):
            h = torch.randn(T, K).to(DT)
            ba = torch.randn(T, 2 * HV).to(DT)
            gif.gdn_in(h, w8, s, N1, ba, cfg, native=True, sk_ready=True)
    res = tcc.compile_all(rec, cc=120)
    print("RES", [len(rec), len(res), [k + " -> " + e for k, e in res if e is not None][:3]])
    """
)


def test_every_launch_compiles_for_sm120():
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _COMPILE], env=env, capture_output=True, text=True, timeout=1800)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    n_launch, n_variants, bad = ast.literal_eval(out[0][4:])
    assert n_launch == 6 and n_variants >= 5, (n_launch, n_variants)
    assert bad == [], bad
