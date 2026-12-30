# SPDX-License-Identifier: Apache-2.0
"""formhp-hcint8-1101: INT8 group-quantized hyper-connection mixers (int4 AutoRound ships them as symmetric int8 g64) take the SAME fused
HC read as the BF16 / FP8 mixers (WI8 decode: bf16(q * s), the W8A16 GEMM's values) instead of the unfused Marlin chain.

Pinned (CPU only):
(1) interpreter: the WI8 read of codes q and power-of-two group scales s (q * s exact in the activation dtype, so no rounding mode can
    differ) is within the tolerance of to the BF16 read of the dequantized weights -- every output, rows 1 / 8 / 48, pending, attention and FFN read
    (router K splits 1 / 2), csplit / bgroup / rowchunk;
(2) the loader: ``hc_to_rowmajor`` turns compressed-tensors pack-quantized 8-bit codes (unsigned + 128, little-endian, 4 per int32) into
    int8 codes [N, K] IN THE SAME STORAGE, keeps the scales, ``hc_rowmajor_apply`` = x @ bf16(q * s)^T, the precision label names it, and
    ``hc_rowmajor_ok`` refuses act-order / asymmetric / channel schemes and the switch-off;
(3) sm_120: the WI8 read compiles through ptxas (attention / FFN, csplit / bgroup, rows 1 / 48).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ast
import subprocess
import sys
import textwrap
import types

import torch

from flliper.srt.layers import hc_read_fused as hr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=600, suite="base-a-test-cpu")

_PY = hr.__file__.rsplit("/flliper/", 1)[0]

_MK = """
import torch
from flliper.srt.layers import hc_read_fused as hr
def mk(DT, hc=4, h=512, L=64, NE=64, G=64, seed=1):
    g = torch.Generator().manual_seed(seed)
    d = hc * h
    qd = torch.randint(-127, 128, (L, d), generator=g, dtype=torch.int32).to(torch.int8)
    qu = torch.randint(-127, 128, (d, L), generator=g, dtype=torch.int32).to(torch.int8)
    sd = torch.pow(2.0, -torch.randint(9, 13, (L, d // G), generator=g).float()).to(DT)   # powers of two: q * s exact in DT
    su = torch.pow(2.0, -torch.randint(7, 11, (d, L // G), generator=g).float()).to(DT)
    wd = (qd.float() * sd.float().repeat_interleave(G, 1)).to(DT)
    wu = (qu.float() * su.float().repeat_interleave(G, 1)).to(DT)
    nw = (torch.randn(d, generator=g) * 0.1).to(DT)
    wi = (torch.randn(hc, d, generator=g) * 0.02).to(DT)
    wr = (torch.randn(NE, h, generator=g) * 0.05).to(DT)
    wg = (torch.randn(1, h, generator=g) * 0.05).to(DT)
    return dict(hc=hc, h=h, L=L, qd=qd, qu=qu, sd=sd, su=su, wd=wd, wu=wu, nw=nw, wi=wi, wr=wr, wg=wg)
"""


def _run(code: str, interpret: bool = True) -> str:
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    if interpret:
        env["TRITON_INTERPRET"] = "1"
    p = subprocess.run([sys.executable, "-c", _MK + textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=1800)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


def test_int8_read_matches_the_bf16_read_of_the_dequantized_weights_within_tolerance():
    res = _run("""
        DT = torch.bfloat16
        W = mk(DT)
        hc, h = W["hc"], W["h"]
        g = torch.Generator().manual_seed(11)
        F = ("x", "mixed", "inj", "ids", "weights", "gate_sh", "logits")
        bad, n = [], 0
        combos = [(T, pend, False, 1, cs, bg, rc) for T in (1, 8, 48) for pend in (False, True)
                  for cs, bg, rc in ((False, False, False), (True, True, True))]
        combos += [(T, True, True, rs, cs, cs, rc) for T in (1, 48) for rs in (1, 2) for cs, rc in ((True, True), (False, False))]
        for T, pend, router, rs, cs, bg, rc in combos:
            x = torch.randn(T, hc * h, generator=g).to(DT)
            p = hr.HcPending(torch.randn(T, h, generator=g).to(DT), torch.randn(T, hc, generator=g) * 2) if pend else None
            kw = dict(router_w=W["wr"], gate_w=W["wg"], top_k=10, renormalize=True, router_splits=rs) if router else {}
            var = dict(csplit=cs, bgroup=bg, rowchunk=rc, native=True)
            oi = hr.hc_read(x, p, W["nw"], W["qd"], W["sd"], W["qu"], W["su"], W["wi"], hc, h, 1e-6, **var, **kw)
            assert oi is not None, "WI8 declined"
            oi = [None if t is None else t.clone() for t in oi]
            ob = hr.hc_read(x, p, W["nw"], W["wd"], None, W["wu"], None, W["wi"], hc, h, 1e-6, **var, **kw)
            n += 1
            ok_t, why_t, _w = hr.tol_named(F, oi, ob)   # ids + weights as one fact (review F4)
            if not ok_t:
                    bad.append((T, pend, router, rs, cs, bg, rc, why_t))
        print("RES", [n, bad[:6]])
    """)
    n, bad = ast.literal_eval(res)
    assert n >= 16 and bad == [], bad


def test_hc_read_declines_mismatched_int8_scales():
    W = None
    DT = torch.bfloat16
    hc, h, L, G = 4, 512, 64, 64
    d = hc * h
    qd = torch.zeros(L, d, dtype=torch.int8)
    qu = torch.zeros(d, L, dtype=torch.int8)
    x = torch.zeros(1, d, dtype=DT)
    wi = torch.zeros(hc, d, dtype=DT)
    nw = torch.zeros(d, dtype=DT)
    good_sd, good_su = torch.ones(L, d // G, dtype=DT), torch.ones(d, L // G, dtype=DT)
    hr_interp = hr._interpreting
    try:
        hr._interpreting = lambda: True
        # a different group along up than along down: refused (one G per launch)
        assert hr.hc_read(x, None, nw, qd, good_sd, qu, torch.ones(d, L // 32, dtype=DT), wi, hc, h, 1e-6) is None
        # fp32 scales (not the activation dtype): refused
        assert hr.hc_read(x, None, nw, qd, good_sd.float(), qu, good_su, wi, hc, h, 1e-6) is None
    finally:
        hr._interpreting = hr_interp


def _pack8(codes: torch.Tensor) -> torch.Tensor:
    """compressed-tensors pack-quantized 8 bit: unsigned (q + 128), 4 per int32, little-endian along the row."""
    u = (codes.to(torch.int64) + 128).reshape(codes.shape[0], -1, 4)
    p = u[..., 0] | (u[..., 1] << 8) | (u[..., 2] << 16) | (u[..., 3] << 24)
    return torch.where(p >= 2**31, p - 2**32, p).to(torch.int32)


def test_loader_unpacks_8bit_codes_fresh_and_the_apply_is_w8a16():
    from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_wNa16 as m

    g = torch.Generator().manual_seed(3)
    n, k, G = 64, 256, 64
    codes = torch.randint(-128, 128, (n, k), generator=g, dtype=torch.int32).to(torch.int8)
    scales = (torch.rand(n, k // G, generator=g) * 0.01 + 1e-4).to(torch.bfloat16)
    layer = torch.nn.Module()
    layer.weight_packed = torch.nn.Parameter(_pack8(codes), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scales.clone(), requires_grad=False)
    scheme = types.SimpleNamespace(src_num_bits=8, group_size=G, symmetric=True, has_g_idx=False, strategy="group")
    assert m.hc_rowmajor_ok(scheme)
    m.hc_to_rowmajor(scheme, layer)
    assert torch.equal(layer.hc_codes, codes) and layer.hc_codes.data_ptr() == layer.weight_packed.data_ptr()  # one storage: the codes ARE the parameter
    assert layer.weight_packed.dtype == torch.int8 and layer.hc_scales.data_ptr() == layer.weight_scale.data_ptr()
    assert torch.equal(layer.hc_scales, scales) and layer.hc_group == G and scheme._hc_rowmajor
    x = torch.randn(3, k, generator=g).to(torch.bfloat16)
    w = (codes.float() * scales.float().repeat_interleave(G, 1)).to(torch.bfloat16)
    assert torch.equal(m.hc_rowmajor_apply(layer, x, None), torch.nn.functional.linear(x, w))
    lab = m.CompressedTensorsWNA16.precision_label(scheme, layer) if hasattr(m.CompressedTensorsWNA16, "precision_label") else None
    if lab is not None:
        assert lab == "w8a16-hcread(g64)"


def test_fp16_scales_become_the_activation_dtype_at_load():
    # formb230e int4: up mixers ship fp16 scales, down bf16; the read takes the activation dtype (variant A: fp16 -> bf16 once at load)
    from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_wNa16 as m

    n, k, G = 64, 128, 64
    codes = torch.randint(-128, 128, (n, k), dtype=torch.int32).to(torch.int8)
    sc16 = (torch.rand(n, k // G) * 0.01 + 1e-4).to(torch.float16)
    layer = torch.nn.Module()
    layer.params_dtype = torch.bfloat16
    layer.weight_packed = torch.nn.Parameter(_pack8(codes), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(sc16.clone(), requires_grad=False)
    scheme = types.SimpleNamespace(src_num_bits=8, group_size=G, symmetric=True, has_g_idx=False, strategy="group")
    m.hc_to_rowmajor(scheme, layer)
    assert layer.hc_scales.dtype == torch.bfloat16 and torch.equal(layer.hc_scales, sc16.to(torch.bfloat16))


def test_rowmajor_refuses_act_order_asymmetric_channel_and_the_switch_off(monkeypatch):
    from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_wNa16 as m

    base = dict(src_num_bits=8, group_size=64, symmetric=True, has_g_idx=False, strategy="group")
    assert m.hc_rowmajor_ok(types.SimpleNamespace(**base))
    for k, v in (("has_g_idx", True), ("symmetric", False), ("strategy", "channel"), ("group_size", -1), ("src_num_bits", 16)):
        assert not m.hc_rowmajor_ok(types.SimpleNamespace(**{**base, k: v})), k
    monkeypatch.setenv("FLLIPER_FORMHP_HC_INT8_ROWMAJOR", "0")
    assert not m.hc_rowmajor_ok(types.SimpleNamespace(**base))


def test_mixer_operands_hand_the_codes_to_the_read():
    down = types.SimpleNamespace(hc_codes="cd", hc_scales="sd", weight=None)
    up = types.SimpleNamespace(hc_codes="cu", hc_scales="su", weight=None)
    gr = types.SimpleNamespace(input_mix_weight_down=down, input_mix_weight_up=up)
    assert hr.mixer_operands(gr) == ("cd", "sd", "cu", "su")


def test_int8_read_compiles_for_sm120():
    res = _run("""
        from flliper.test import triton_compile_check as tcc
        DT = torch.bfloat16
        W = mk(DT, h=2560, L=320, NE=256)
        hc, h = W["hc"], W["h"]
        g = torch.Generator().manual_seed(5)
        hr._interpreting = lambda: True
        hr._pf_launch = lambda x: True
        with tcc.capture(hr, "_hc_read_kernel") as rec:
            for T in (1, 48):
                for router in (False, True):
                    for cs in (False, True):
                        if T == 1 and cs:
                            continue
                        x = torch.randn(T, hc * h, generator=g).to(DT)
                        kw = dict(router_w=W["wr"], gate_w=W["wg"], top_k=10, renormalize=True, router_splits=5) if router else {}
                        try:
                            hr.hc_read(x, None, W["nw"], W["qd"], W["sd"], W["qu"], W["su"], W["wi"], hc, h, 1e-6, native=True,
                                       csplit=cs, bgroup=cs, **kw)
                        except Exception:
                            pass
        for ln in rec:
            ln.kwargs["GT"] = True
        wi8 = sorted({bool(ln.kwargs.get("WI8")) for ln in rec})
        res = tcc.compile_all(rec, cc=120)
        bad = [(k, e) for k, e in res if e is not None]
        print("RES", [len(rec), wi8, [k + " -> " + e for k, e in bad][:4]])
    """, interpret=False)
    n, wi8, bad = ast.literal_eval(res)
    assert n > 0 and wi8 == [True] and bad == [], (n, wi8, bad)


def test_reference_mix_dequantises_int8_group_scales():
    # formb230g int4: the self-test oracle multiplied the [N, K/G] group scales as a per-row vector and raised (320 vs 51200) on every
    # int4 boot -- the oracle now dequantises bf16(q * s) like the WI8 decode, the same values as BF16 mixers holding those weights
    import torch

    from flliper.srt.layers import hc_mix_fp8_fused as fm

    g = torch.Generator().manual_seed(3)
    hc, hs, L, G = 4, 64, 32, 16
    dt = torch.bfloat16
    qd = torch.randint(-128, 128, (L, hc * hs), generator=g, dtype=torch.int8)
    sd = (torch.rand(L, hc * hs // G, generator=g) * 0.01).to(dt)
    qu = torch.randint(-128, 128, (hc * hs, L), generator=g, dtype=torch.int8)
    su = (torch.rand(hc * hs, L // G, generator=g) * 0.01).to(dt)
    xn = torch.randn(3, hc * hs, generator=g).to(dt)
    got = fm.reference_mix(xn, qd, sd, qu, su, hc, hs)
    wd = (qd.float() * sd.float().repeat_interleave(G, dim=1)).to(dt)
    wu = (qu.float() * su.float().repeat_interleave(G, dim=1)).to(dt)
    want = fm.reference_mix(xn, wd, None, wu, None, hc, hs)
    assert torch.equal(got, want)
    # per-row scales (FP8 mixers) still pass through untouched
    w8, s8 = fm._group_dequant(wd, torch.ones(L), dt)
    assert w8 is wd and s8 is not None
