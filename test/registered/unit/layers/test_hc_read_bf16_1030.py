# SPDX-License-Identifier: Apache-2.0
"""formhp-hcbf16-1030: the fused HC read (layers/hc_read_fused.py) and the fused mix (hc_mix_fp8_fused) for BF16 mixers.

Why. formhp-sharedhc-1030 keeps the HC mixers in BF16; the fused read and the
fused mix were FP8-only and declined, so every decode read ran today's chain again (combine kernel, hc_norm, down GEMM, div, silu, up GEMM,
sigmoid, mul, mean, router GEMM, top-k, shared-gate linear + sigmoid) instead of ONE kernel. The port: the same kernels with ``WQ=False`` --
the weight tiles loaded in the activation dtype and widened instead of e4m3-decoded, scale 1.0, nothing else changed (the read's phase-B K
loops with fewer pipeline stages: same tiles, same order).

Pinned (CPU only):
(1) interpreter, bf16: the BF16 read with e4m3-representable weights is within the tolerance of to the FP8 read of the same weights with unit scales
    -- every output (x, mixed, inj, ids, weights, gate_sh, logits) over rows 1 / 8 / 20 / 48, with / without a pending combine, the FFN read
    with the router (K splits 1 / 2, shared gate) and every variant flag (csplit, bgroup, dfast, rowchunk); the same for the fused mix's K2;
(2) interpreter, fp16 (the interpreter truncates fp32 -> bf16, the card rounds to nearest even: as the FP8 tests, fp16 here, bf16 by the boot
    self-test): the BF16 read with ordinary fp16 weights against today's unfused chain -- the combine arithmetic, the grouped RMS norm, the
    module's own unfused mix code (``GatedResidual._mix_quantized_unfused`` over F.linear), the inject dots, the router logits / top-k / the
    shared gate -- and the fp64 oracle, under the E8 term-scale contract; the fused BF16 mix likewise; ``hr.selftest`` and ``fm.selftest``
    pass the BF16 kernels and refuse a mix without the gate;
(3) the integration: ``GatedResidual._read_fused`` / ``_mix_fused`` with BF16 mixers call the kernels with the BF16 weights (nn.Linear
    layout, no scales) while FLLIPER_FORMHP_HC_FUSED_BF16 is on (default) with ONE ``FORMHP-HC-BF16`` line per path, and decline with the
    named ``FORMHP-SHARED-HC ... FLLIPER_FORMHP_HC_FUSED_BF16=0`` line when it is 0; the FORMHP-SHARED-HC load line names the BF16 port;
(4) sm_120 (no interpreter, subprocess, rule triton-kernel-compile-test-sm120): every launch the wrappers make for BF16 mixers -- the read
    over rows 1 / 16 / 20 / 48 / 64 x pending x csplit x bgroup x rowchunk x the clock stamps, the FFN read with 256 / 512 experts, router
    K splits 1 / 5 / 10, dfast, with / without the shared gate; the fused mix's K2 for bf16 and fp16 -- compiles through ptxas for cuda:120,
    and every row-chunked BF16 read variant keeps the peak shared memory <= 48 KB (two CTAs per SM; with the default B-loop stages it
    would be 64 KB, asserted as the control).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ast
import logging
import subprocess
import sys
import textwrap
import types

import torch

from flliper.srt.layers import hc_read_fused as hr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=900, suite="base-a-test-cpu")

_PY = hr.__file__.rsplit("/flliper/", 1)[0]

_MK = """
import torch, types
from flliper.srt.layers import hc_read_fused as hr
from flliper.srt.layers import hc_mix_fp8_fused as fm
from flliper.srt.layers.moe.topk import TopKConfig
def q(w):
    s = (w.abs().amax(1) / 448.0).float()
    return (w / s[:, None]).to(torch.float8_e4m3fn), s
def mk(DT, hc=4, h=512, L=64, NE=64, seed=1, representable=False):
    g = torch.Generator().manual_seed(seed)
    if representable:   # e4m3 values (exact in bf16 / fp16) with unit scales: the FP8 read and the BF16 read see the same operands
        wd8 = q(torch.randn(L, hc * h, generator=g) * 0.02)[0]
        wu8 = q(torch.randn(hc * h, L, generator=g) * 0.3)[0]
        wd, wu = wd8.to(DT), wu8.to(DT)
    else:
        wd8 = wu8 = None
        wd = (torch.randn(L, hc * h, generator=g) * 0.02).to(DT)
        wu = (torch.randn(hc * h, L, generator=g) * 0.3).to(DT)
    nw = (torch.randn(hc * h, generator=g) * 0.1).to(DT)
    wi = (torch.randn(hc, hc * h, generator=g) * 0.02).to(DT)
    wr = (torch.randn(NE, h, generator=g) * 0.05).to(DT)
    wg = (torch.randn(1, h, generator=g) * 0.05).to(DT)
    return dict(hc=hc, h=h, L=L, wd=wd, wu=wu, wd8=wd8, wu8=wu8, nw=nw, wi=wi, wr=wr, wg=wg,
                one_d=torch.ones(L), one_u=torch.ones(hc * h))
def norm(R, nw, hc, h, eps=1e-6):
    Rg = R.float().unflatten(-1, (hc, h))
    rs = torch.rsqrt(Rg.pow(2).sum(-1, keepdim=True) / h + eps)
    return (Rg * rs * (1 + nw.float().unflatten(-1, (hc, h)))).flatten(-2).to(R.dtype)
def topk_ref(m, lg, k=10, renorm=True):
    p = torch.softmax(lg.float(), -1)
    v, i = p.topk(k, -1)
    if renorm:
        v = v / v.sum(-1, keepdim=True)
    return i.int(), v
class _Norm:
    def __init__(s, w, hc, h):
        s.weight, s.variance_epsilon, s.hc, s.h = w, 1e-6, hc, h
    def __call__(s, x):
        return norm(x, s.weight, s.hc, s.h)
class _Lin:   # an unquantized ReplicatedLinear: nn.Linear layout, (out, bias) like the module
    def __init__(s, w):
        s.weight, s.bias, s.output_size = w, None, w.shape[0]
    def __call__(s, x):
        return torch.nn.functional.linear(x, s.weight), None
def chain(W):
    # today's BF16 mix: the module's own unfused code over the BF16 mixers (GatedResidual._mix_quantized_unfused, row blocks)
    from flliper.srt.layers.hyperconnection import GatedResidual
    st = types.SimpleNamespace(hc_count=W["hc"], hidden_size=W["h"], input_mix_weight_down=_Lin(W["wd"]), input_mix_weight_up=_Lin(W["wu"]),
                               params_dtype=W["wd"].dtype, config=types.SimpleNamespace(hc_lowrank=W["L"]))
    st._mix_quantized_rows = types.MethodType(GatedResidual._mix_quantized_rows, st)
    return types.MethodType(GatedResidual._mix_quantized_unfused, st), st
def stub(W):
    hc, h = W["hc"], W["h"]
    gr = types.SimpleNamespace(hc_count=hc, hidden_size=h, input_mix_weight_down=_Lin(W["wd"]), input_mix_weight_up=_Lin(W["wu"]),
                               hc_norm=_Norm(W["nw"], hc, h), block_inject_weight=types.SimpleNamespace(weight=W["wi"]))
    moe = types.SimpleNamespace(gate=types.SimpleNamespace(weight=W["wr"], bias=None, quant_method=None),
                                topk=types.SimpleNamespace(topk_config=TopKConfig(top_k=10, renormalize=True), layer_id=3),
                                shared_expert=object(), shared_expert_gate=types.SimpleNamespace(weight=W["wg"], bias=None, quant_method=None))
    return gr, moe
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


def test_bf16_read_matches_the_fp8_read_with_unit_scales_within_tolerance():
    res = _run("""
        DT = torch.bfloat16
        W = mk(DT, representable=True)
        hc, h = W["hc"], W["h"]
        g = torch.Generator().manual_seed(11)
        F = ("x", "mixed", "inj", "ids", "weights", "gate_sh", "logits")
        bad, n = [], 0
        combos = [(T, pend, False, 1, cs, bg, False, rc) for T in (1, 8, 20, 48) for pend in (False, True)
                  for cs, bg, rc in ((False, False, False), (True, True, True), (True, False, True), (False, True, False))]
        combos += [(T, pend, True, rs, cs, True, df, rc) for T in (1, 20, 48) for pend in (False, True) for rs in (1, 2)
                   for cs, df, rc in ((True, True, True), (False, False, False))]
        for T, pend, router, rs, cs, bg, df, rc in combos:
            x = torch.randn(T, hc * h, generator=g).to(DT)
            p = hr.HcPending(torch.randn(T, h, generator=g).to(DT), torch.randn(T, hc, generator=g) * 2) if pend else None
            kw = dict(router_w=W["wr"], gate_w=W["wg"], top_k=10, renormalize=True, router_splits=rs) if router else {}
            var = dict(csplit=cs, bgroup=bg, dfast=df, rowchunk=rc, native=True)
            o8 = hr.hc_read(x, p, W["nw"], W["wd8"], W["one_d"], W["wu8"], W["one_u"], W["wi"], hc, h, 1e-6, **var, **kw)
            o8 = [None if t is None else t.clone() for t in o8]
            ob = hr.hc_read(x, p, W["nw"], W["wd"], None, W["wu"], None, W["wi"], hc, h, 1e-6, **var, **kw)
            n += 1
            ok_t, why_t, _w = hr.tol_named(F, o8, ob)   # ids + weights as one fact (review F4)
            if not ok_t:
                    bad.append((T, pend, router, rs, cs, bg, df, rc, why_t))
            if not hr.counters_clean(torch.device("cpu"))[0]:
                bad.append((T, "counters"))
        # the fused mix's K2: WQ=False on the BF16 tiles vs WQ=True on the e4m3 tiles with unit scales, the same down
        from flliper.srt.layers.quantization import formhp_fp8_gemv as fg
        for T in (1, 16, 40):
            nrm = (torch.randn(T, hc * h, generator=g) * 1.5).to(DT)
            down = (torch.randn(T, W["L"], generator=g) * 2).to(DT)
            real = fg.formhp_fp8_gemv
            fg.formhp_fp8_gemv = lambda *a, **k: down
            try:
                m8 = fm.fused_hc_mix_fp8(nrm, W["wd8"], W["one_d"], W["wu8"], W["one_u"], hc, h, native=True)
            finally:
                fg.formhp_fp8_gemv = real
            mb = fm.fused_hc_mix_bf16(nrm, W["wd"], W["wu"], hc, h, down_fn=lambda _n: down)
            n += 1
            if m8 is None or mb is None or not hr.tol_pair(m8, mb)[0]:
                bad.append((T, "mix K2"))
        print("RES", [n, bad[:6]])
    """)
    n, bad = ast.literal_eval(res)
    assert n == 59 and bad == [], (n, bad)


def test_bf16_read_and_mix_equal_todays_bf16_chain():
    res = _run("""
        DT = torch.float16
        bad = []
        W = mk(DT)
        hc, h = W["hc"], W["h"]
        today, _ = chain(W)
        gr, moe = stub(W)
        g = torch.Generator().manual_seed(7)
        worst = 0.0
        for T in (1, 5, 16, 48):
            for pend in (True, False):
                for router in (True, False):
                    x = torch.randn(T, hc * h, generator=g).to(DT)
                    bo = torch.randn(T, h, generator=g).to(DT)
                    injp = torch.randn(T, hc, generator=g) * 2
                    kw = dict(router_w=W["wr"], gate_w=W["wg"], top_k=10, renormalize=True) if router else {}
                    o = hr.hc_read(x, hr.HcPending(bo, injp) if pend else None, W["nw"], W["wd"], None, W["wu"], None, W["wi"],
                                   hc, h, 1e-6, **kw)
                    R = hr.apply_pending(x, bo, injp) if pend else x
                    a = 2 / (1 + torch.exp(-injp / hc))
                    sc = (x.float().abs().unflatten(-1, (hc, h)) + (a[..., None] * bo.float().abs()[:, None, :] if pend else 0)).flatten(-2)
                    ok1, w1 = fm.compare(o.x, R, scale=sc)
                    # each stage against today's stage ON THE KERNEL'S OWN INPUT (E9, as the boot self-test): the norm on the read's
                    # stream, the mix on the read's xn (chained, one ulp of xn upstream legitimately moves many mix outputs)
                    xn = hr.HcReadState.work[("cpu", hr._p2(T), hc * h, W["L"], W["wr"].shape[0] if router else 0, DT)]["xn"][:T].clone()
                    okn, wn = fm.compare(xn, norm(o.x, W["nw"], hc, h))
                    mref, msc = fm.reference_mix(xn, W["wd"], None, W["wu"], None, hc, h, return_scale=True)
                    ok2, w2 = fm.compare(o.mixed, mref, scale=msc)
                    ok3, w3 = fm.compare(o.mixed, today(xn), scale=msc)   # vs the module's unfused BF16 chain
                    ok1 = ok1 and okn
                    worst = max(worst, fm._use(w3))
                    inj_ref = xn.double() @ W["wi"].double().t()
                    e4 = float(((o.inj.double() - inj_ref).abs() / ((xn.double().abs() @ W["wi"].double().abs().t()) * 2.0 ** -9 + 1e-12)).max())
                    ok = ok1 and ok2 and ok3 and e4 <= 1.0
                    if router:
                        ids, w = topk_ref(o.mixed, o.logits)
                        ok = ok and hr._same_topk(o.ids, o.weights, ids, w, o.logits)[0]
                        lref = (o.mixed.double() @ W["wr"].double().t()).float().to(DT).float()
                        ok = ok and float((o.logits - lref).abs().max()) <= 2 ** -10 * float(lref.abs().max())
                        gref = torch.sigmoid((o.mixed.double() @ W["wg"].double().t()).float().to(DT).float()).to(DT)
                        ok = ok and fm.compare(o.gate_sh, gref, min_equal=0.0)[0]
                    ok = ok and hr.counters_clean(torch.device("cpu"))[0]
                    if not ok:
                        bad.append((T, pend, router, w1, w2, w3, e4))
            # the fused BF16 mix (K1 = the module's down GEMM, K2 = WQ False) vs the oracle and the unfused chain
            nrm = (torch.randn(T, hc * h, generator=g) * 1.5).to(DT)
            got = fm.fused_hc_mix_bf16(nrm, W["wd"], W["wu"], hc, h, down_fn=lambda n: gr.input_mix_weight_down(n)[0])
            want, sc = fm.reference_mix(nrm, W["wd"], None, W["wu"], None, hc, h, return_scale=True)
            okm = fm.compare(got, want, scale=sc)[0] and fm.compare(got, today(nrm), scale=sc)[0]
            if not okm:
                bad.append((T, "fused mix", fm.compare(got, want, scale=sc)[1], fm.compare(got, today(nrm), scale=sc)[1]))
        # the boot self-tests pass the BF16 kernels (layer stub with BF16 mixers; today's mix = the module's unfused chain)
        ok, rok, why = hr.selftest(gr, moe, rows=(1, 8, 16, 48), mix_today=today, topk_today=lambda m, lg: topk_ref(m, lg), native=True)
        okm, whym = fm.selftest(W["wd"], None, W["wu"], None, hc, h, dtype=DT, unfused=today,
                                down_fn=lambda n: gr.input_mix_weight_down(n)[0])
        # teeth: a fused BF16 mix without the gate (mean of the normed branches) is refused
        real = fm.fused_hc_mix_bf16
        fm.fused_hc_mix_bf16 = lambda n, *a, **k: n.float().unflatten(-1, (hc, h)).mean(-2).to(n.dtype)
        try:
            okb, whyb = fm.selftest(W["wd"], None, W["wu"], None, hc, h, dtype=DT, unfused=today)
        finally:
            fm.fused_hc_mix_bf16 = real
        print("RES", [bad[:4], ok, rok, okm, okb, round(worst, 3), why[:60], whym[:60]])
    """)
    bad, ok, rok, okm, okb, worst, why, whym = ast.literal_eval(res)
    assert bad == [], bad
    assert ok is True and rok is True, why
    assert okm is True, whym
    assert okb is False
    assert worst <= 1.0, worst


class _FakeX:
    """Stands for a CUDA activation in the routing test (the kernels are replaced; nothing reads its data)."""

    def __init__(self, rows, d, dtype=torch.bfloat16):
        self.shape, self.dtype, self.device, self.is_cuda = (rows, d), dtype, torch.device("cpu"), True

    def dim(self):
        return 2


def _bf16_gr(hc=4, h=256, L=64):
    from flliper.srt.layers.hyperconnection import GatedResidual

    lin = lambda w: types.SimpleNamespace(weight=w, bias=None, output_size=w.shape[0])  # noqa: E731
    gr = GatedResidual.__new__(GatedResidual)
    torch.nn.Module.__init__(gr)
    object.__setattr__(gr, "input_mix_weight_down", lin(torch.zeros(L, hc * h, dtype=torch.bfloat16)))
    object.__setattr__(gr, "input_mix_weight_up", lin(torch.zeros(hc * h, L, dtype=torch.bfloat16)))
    object.__setattr__(gr, "block_inject_weight", types.SimpleNamespace(weight=torch.zeros(hc, hc * h, dtype=torch.bfloat16)))
    object.__setattr__(gr, "hc_norm", types.SimpleNamespace(weight=torch.zeros(hc * h, dtype=torch.bfloat16), variance_epsilon=1e-6))
    gr.hc_count, gr.hidden_size, gr._mix_quantized, gr._hc_clock_key = hc, h, True, "model.layers.3.self_attn_hyper_connection"
    return gr


def test_gated_residual_routes_bf16_mixers_to_the_fused_kernels(monkeypatch, caplog):
    from flliper.srt.environ import envs
    from flliper.srt.layers import hc_mix_fp8_fused as fm
    from flliper.srt.layers import hyperconnection as hcm

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    from flliper.srt.layers import hc_read_decode

    monkeypatch.setattr(hc_read_decode.QueueState, "ok", {"attn": False, "ffn": False})  # this test is about the Triton read (the queued one: test_formhp_qwen_hc_queue_1223)
    st = hr.HcReadState
    for k, v in dict(ok=True, router_ok=None, csplit_ok=True, bgroup_ok=True, dfast_ok=True, rowchunk_ok=True, rowchunk_router_ok=True,
                     tuned=True).items():
        monkeypatch.setattr(st, k, v)
    monkeypatch.setattr(fm.FusedMixState, "ok_bf16", True)
    monkeypatch.setattr(hr, "prealloc", lambda *a, **k: None)
    monkeypatch.setattr(hr, "clock_slot", lambda *a, **k: None)
    monkeypatch.setattr(hr, "available", lambda: True)
    calls = []

    def fake_read(x, pending, nw, wd, sd, wu, su, wi, hc, h, eps, **kw):
        calls.append(("read", wd, sd, wu, su))
        return hr.HcReadOut(x, "mixed", "inj")

    def fake_mix(n, wd, wu, hc, hs, *, down_fn=None):
        calls.append(("mix", wd, wu, down_fn))
        return "mixed-bf16"

    monkeypatch.setattr(hr, "hc_read", fake_read)
    monkeypatch.setattr(fm, "fused_hc_mix_bf16", fake_mix)
    gr = _bf16_gr()
    hcm._BF16_MIXER_NOTED.clear()
    x = _FakeX(8, 4 * 256)
    monkeypatch.setattr(envs.FLLIPER_FORMHP_HC_FUSED_BF16, "get", lambda: True)
    with caplog.at_level(logging.INFO, logger=hcm.__name__):
        r = gr._read_fused(x, None, None)
        assert r is not None and r[0] == "mixed"
        _, wd, sd, wu, su = calls[-1]
        assert wd is gr.input_mix_weight_down.weight and wu is gr.input_mix_weight_up.weight and sd is None and su is None
        assert gr._mix_fused(x) == "mixed-bf16"
        assert calls[-1][0] == "mix" and calls[-1][1] is gr.input_mix_weight_down.weight and calls[-1][3] is not None
        hcm.note_bf16_mixer_fused("read")   # the read's line comes with its self-test verdict (set above); named once per path
        hcm.note_bf16_mixer_fused("read")
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-HC-BF16")]
    assert len(lines) == 1 and "fused read ON for BF16 mixers" in lines[0]
    # the self-test path of the mix names its line once (ok_bf16 None -> the self-test runs; replaced here by a pass)
    monkeypatch.setattr(fm.FusedMixState, "ok_bf16", None)
    monkeypatch.setattr(fm, "selftest", lambda *a, **k: (True, "ok: stub"))
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=hcm.__name__):
        gr._mix_fused(x)
        gr._mix_fused(x)
    msgs = [r.getMessage() for r in caplog.records]
    assert sum("FORMHP-HC-MIX BF16 self-test PASSED" in m for m in msgs) == 1
    assert sum(m.startswith("FORMHP-HC-BF16") and "fused mix ON" in m for m in msgs) == 1
    # Notaus: FLLIPER_FORMHP_HC_FUSED_BF16=0 -> the unfused chains, one named decline line per path
    monkeypatch.setattr(envs.FLLIPER_FORMHP_HC_FUSED_BF16, "get", lambda: False)
    n_calls = len(calls)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=hcm.__name__):
        assert gr._read_fused(x, None, None) is None
        assert gr._mix_fused(x) is None
        assert gr._mix_fused(x) is None
    assert len(calls) == n_calls
    off = [r.getMessage() for r in caplog.records if "FLLIPER_FORMHP_HC_FUSED_BF16=0" in r.getMessage()]
    assert len(off) == 2 and any("FORMHP-HC-READ" in m for m in off) and any("FORMHP-HC-MIX" in m for m in off)
    assert envs.FLLIPER_FORMHP_HC_FUSED_BF16.default is True and hcm.hc_fused_bf16_on() is False


def test_mixer_operands_follow_the_mixer_dtype():
    w8 = torch.zeros(64, 32).to(torch.float8_e4m3fn)   # the FP8 dense method stores [K, N]
    s = torch.ones(32, 1)
    fp8 = types.SimpleNamespace(input_mix_weight_down=types.SimpleNamespace(weight=w8, weight_scale=s),
                                input_mix_weight_up=types.SimpleNamespace(weight=w8.t(), weight_scale=s))
    wd, sd, wu, su = hr.mixer_operands(fp8)
    assert wd.shape == (32, 64) and sd is s and su is s
    b = torch.zeros(32, 64, dtype=torch.bfloat16)
    bf = types.SimpleNamespace(input_mix_weight_down=types.SimpleNamespace(weight=b), input_mix_weight_up=types.SimpleNamespace(weight=b.t()))
    wd, sd, wu, su = hr.mixer_operands(bf)
    assert wd is b and sd is None and su is None and wu.shape == (64, 32)


def test_every_bf16_launch_compiles_for_sm120_within_48k():
    r = _run("""
        from flliper.test import triton_compile_check as tcc
        DT = torch.bfloat16
        hc, h, L = 4, 2560, 320                  # the card's geometry: 4 branches, hidden 2560, hc_lowrank 320
        g = torch.Generator().manual_seed(1)
        wd = (torch.randn(L, hc * h, generator=g) * 0.02).to(DT)
        wu = (torch.randn(hc * h, L, generator=g) * 0.3).to(DT)
        nw = (torch.randn(hc * h, generator=g) * 0.1).to(DT)
        wi = (torch.randn(hc, hc * h, generator=g) * 0.02).to(DT)
        wrs = {ne: (torch.randn(ne, h, generator=g) * 0.05).to(DT) for ne in (256, 512)}
        wg = (torch.randn(1, h, generator=g) * 0.05).to(DT)
        hr._interpreting = lambda: True          # lets the wrappers take CPU tensors; the launches get the card's GT=True below
        fm._interpreting = lambda: True
        hr.HcClock.stamps = torch.zeros(hr.HcClock.MAX_SLOTS, 8, dtype=torch.int64)
        hr.HcClock.flag = torch.zeros(1, dtype=torch.int32)
        # (rows, router, NE, RS, gate, pending, csplit, bgroup, dfast, clock slot, rowchunk): every flag on and off at each row tile
        # (1 -> RP 16 / BKD 256, 20 -> RP 32 / BKD 128, 48 / 64 -> RP 64); the clock stamps are on on the card (slot 0), None = off
        att = [(False, False, False, None, False), (True, True, True, 0, True), (True, False, True, 0, True), (False, True, False, 0, True),
               (True, True, True, 0, False), (False, False, False, None, True), (True, False, False, 0, False), (False, True, True, None, False)]
        combos = [(T, False, 0, 1, False, p, cs, bg, False, sl, rc) for T in (1, 20, 48, 64) for p, cs, bg, sl, rc in att]
        ffn = [(256, 10, True, True, True, True, False, 0), (256, 10, True, False, False, False, False, 0), (256, 1, True, True, False, True, True, 0),
               (512, 5, True, True, True, True, False, 0), (256, 10, False, True, True, True, True, None), (256, 1, False, False, True, False, False, 0),
               (512, 5, True, False, False, True, True, None), (256, 10, True, True, True, False, True, 0)]
        combos += [(T, True, ne, rs, gate, pend, cs, True, df, sl, rc) for T in (1, 20, 48, 64) for ne, rs, gate, cs, df, rc, pend, sl in ffn
                   if not (T == 1 and ne == 512)]
        with tcc.capture(hr, "_hc_read_kernel") as rec:
            for T, router, ne, rs, gate, pend, cs, bg, df, slot, rc in combos:
                x = torch.randn(T, hc * h, generator=g).to(DT)
                p = hr.HcPending(torch.randn(T, h, generator=g).to(DT), torch.randn(T, hc, generator=g)) if pend else None
                kw = dict(router_w=wrs[ne], gate_w=wg if gate else None, top_k=10, renormalize=True, router_splits=rs) if router else {}
                try:
                    hr.hc_read(x, p, nw, wd, None, wu, None, wi, hc, h, 1e-6, csplit=cs, bgroup=bg, dfast=df, clock_slot=slot,
                               rowchunk=rc, **kw)
                except Exception:
                    pass   # the recorder returns nothing; what follows the launch may trip on the empty outputs
        for ln in rec:
            ln.kwargs["GT"] = True
        # the control: the same BF16 FFN read with the default B-loop stages (the FP8 form) needs 64 KB
        stages = hr.BF16_B_STAGES
        hr.BF16_B_STAGES = None
        with tcc.capture(hr, "_hc_read_kernel") as ctl:
            x = torch.randn(48, hc * h, generator=g).to(DT)
            try:
                hr.hc_read(x, None, nw, wd, None, wu, None, wi, hc, h, 1e-6, csplit=True, bgroup=True, dfast=True, clock_slot=0, rowchunk=True,
                           router_w=wrs[256], gate_w=wg, top_k=10, renormalize=True, router_splits=10)
            except Exception:
                pass
        hr.BF16_B_STAGES = stages
        for ln in ctl:
            ln.kwargs["GT"] = True
        with tcc.capture(fm, "_hc_up_mix_kernel") as mrec:
            for dt in (torch.bfloat16, torch.float16):
                for T in (1, 16, 48, 64):
                    n = torch.randn(T, hc * h, generator=g).to(dt)
                    try:
                        fm.fused_hc_mix_bf16(n, wd.to(dt), wu.to(dt), hc, h, down_fn=lambda m: torch.zeros(m.shape[0], L, dtype=m.dtype))
                    except Exception:
                        pass
        shared, cshared = [], []
        res = tcc.compile_all(rec, cc=120, shared_out=shared)
        cres = tcc.compile_all(ctl, cc=120, shared_out=cshared)
        mres = tcc.compile_all(mrec, cc=120)
        bad = [(k, e) for k, e in res + cres + mres if e is not None]
        wq = all(ln.kwargs.get("WQ") is False and ln.kwargs.get("BNS") == stages for ln in rec)
        rc_sh = [s for k, s in shared if "RC=True" in k]
        print("RES", [len(rec), len(res), len(mrec), len(mres), [k[-90:] + " -> " + e for k, e in bad][:4], wq, max(rc_sh), len(rc_sh),
                      max(s for _, s in shared), [s for _, s in cshared]])
    """, interpret=False)
    n_launch, n_var, n_mlaunch, n_mvar, bad, wq, rc_max, n_rc, all_max, ctl = ast.literal_eval(r)
    assert bad == [], bad
    assert wq, "every recorded read launch must be the BF16 form (WQ=False, BNS=BF16_B_STAGES)"
    assert n_launch >= 60 and n_var >= 40, (n_launch, n_var)   # 48 and 64 rows share one variant (RP 64)
    assert n_mlaunch == 8 and n_mvar == 2, (n_mlaunch, n_mvar)
    assert n_rc >= 20 and rc_max <= 49152, (n_rc, rc_max)   # two CTAs per SM on sm_120: 2 x (48 KB + 1 KB reserved) <= 100 KB
    assert ctl and min(ctl) > 49152, ctl                     # the default stages: one CTA per SM (the reason for BF16_B_STAGES)
    print(f"sm_120 BF16 read variants={n_var} (launches {n_launch}), rowchunk peak shared={rc_max} B, any-variant peak={all_max} B, "
          f"default-stage control={ctl}; mix K2 variants={n_mvar}")


def test_load_line_names_the_bf16_port(monkeypatch, caplog):
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_dense_quant as fdq
    from flliper.srt.environ import envs

    a = fdq.arm("fp8", "fp8")
    try:
        monkeypatch.setattr(envs.FLLIPER_FORMHP_HC_FUSED_BF16, "get", lambda: True)
        line = fc._log_shared_hc(types.SimpleNamespace(tp_rank=0), a)
        assert "run their BF16 port (FLLIPER_FORMHP_HC_FUSED_BF16=1" in line and "HC fused read" in line and "HC fused mix" in line
        monkeypatch.setattr(envs.FLLIPER_FORMHP_HC_FUSED_BF16, "get", lambda: False)
        line = fc._log_shared_hc(types.SimpleNamespace(tp_rank=0), a)
        assert "OFF (FLLIPER_FORMHP_HC_FUSED_BF16=0)" in line and "unfused read chain" in line
    finally:
        fdq.disarm()
