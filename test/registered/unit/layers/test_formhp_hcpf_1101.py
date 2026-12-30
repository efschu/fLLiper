# SPDX-License-Identifier: Apache-2.0
"""formhp-hcpf-1101: the BF16 prefill-size fused mix (K2, 32 x 32 tiles) was refused by a criterion that refuses the unfused chain itself.

formb229c NVFP4 (f8a23d8ad), boot_weg2_dkrnfnvfp4bbar1sw311010206_f8a23d8ad4_1101_020648.D.log:
  FORMHP-HC-MIX BF16 prefill self-test FAILED -> unfused prefill mix (fused mix less accurate than the unfused chain rows=300: fused tol_use
  1.551 > 1 (FUSED max_abs=1.562e-02 mean_abs=3.343e-04 max_ulp=512.00 tol_use=1.551 equal=0.7773 | UNFUSED max_abs=1.562e-02
  mean_abs=3.343e-04 max_ulp=512.00 tol_use=1.551 equal=0.7773))
(1) ``as_good_as`` demanded tol_use <= 1 although today's cuBLAS chain itself is at 1.551 there (3.339 at decode rows, HC-READ):
    the bound is now that chain -- inside the contract, or no worse than an unfused chain that is itself outside.
(2) FUSED == UNFUSED to the last digit: K2 rounds every intermediate exactly as the unfused chain (down/hc, silu, up, sigmoid, product, fp32
    mean), only the K = lowrank up dot's fp32 order and fast exp differ, and a bf16 rounding absorbs almost all of that -- a near bit-equal
    result is what the fused chain should give. To tell that from "the same chain twice", the self-test now requires a K2 launch per fused
    call (``K2_LAUNCHES``) and reports the fused == unfused bit-equal share.

CPU only (Triton interpreter in fp16, a subprocess as test_hc_read_bf16_1030), one file, plain pytest, never -n.
"""

from __future__ import annotations

import ast
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.layers import hc_mix_fp8_fused as fm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_hc_fused_noisematched_1031 import _go, _st  # noqa: E402

register_cpu_ci(est_time=300, suite="base-a-test-cpu")


def test_repro_boot_line_identical_figures_outside_the_contract_now_pass():
    f = _st(1.562e-02, 3.343e-04, 512.0, 1.551, eq=0.7773)
    u = _st(1.562e-02, 3.343e-04, 512.0, 1.551, eq=0.7773)
    ok, why = fm.as_good_as(f, u)
    assert ok is True, why                                   # was: "fused tol_use 1.551 > 1"
    assert not fm.as_good_as(_st(1.562e-02, 3.343e-04, 512.0, 1.551), _st(1.562e-02, 3.343e-04, 512.0, 0.9))[0]   # chain inside: refused


def test_prefill_selftest_accepts_a_k2_as_good_as_an_out_of_contract_chain_and_proves_the_launch():
    res = _go("""
        DT = torch.float16
        W = mk(DT)
        hc, h = W["hc"], W["h"]
        # a K1 off by 2^-6 relative (the stand-in for the card's cuBLAS BF16 chain, which is outside the 4-ulp contract at prefill rows:
        # tol_use 1.551 on formb229c) -- both the chain and K2 take it, so K2 is as good as the chain and both miss the contract
        noisy_down = lambda n: (torch.nn.functional.linear(n, W["wd"]).float() * (1.0 + 2.0 ** -6)).to(DT)
        def chain(n):                                         # today's chain on that K1: the unfused nodes, fp32 mean
            d = noisy_down(n)
            a = (d.float() / hc).to(DT)
            w = torch.nn.functional.silu(a.float()).to(DT)
            up = (w.double() @ W["wu"].double().t()).float().to(DT)
            sg = torch.sigmoid(up.float()).to(DT)
            prod = (sg.float() * n.float()).to(DT).float()
            return prod.unflatten(-1, (hc, h)).sum(-2).div(hc).to(DT)
        g = torch.Generator().manual_seed(3)
        nrm = (torch.randn(65, hc * h, generator=g) * 1.5).to(DT)
        want, sc = fm.reference_mix(nrm, W["wd"], None, W["wu"], None, hc, h, return_scale=True)
        u_use = fm.ErrStats(chain(nrm), want, sc).use
        k0 = dict(fm.K2_LAUNCHES)
        ok, why = fm.selftest(W["wd"], None, W["wu"], None, hc, h, dtype=DT, unfused=chain, down_fn=noisy_down, rows=(65,), seeds=(0,))
        k1 = dict(fm.K2_LAUNCHES)
        real = fm.fused_hc_mix_bf16
        fm.fused_hc_mix_bf16 = lambda n, *a, **k: chain(n)   # a "fused" result that is the unfused chain: no K2 launch
        try:
            ok2, why2 = fm.selftest(W["wd"], None, W["wu"], None, hc, h, dtype=DT, unfused=chain, down_fn=noisy_down, rows=(65,), seeds=(0,))
        finally:
            fm.fused_hc_mix_bf16 = real
        print("RES", [round(u_use, 3), ok, why[:400], k1["prefill"] - k0["prefill"], ok2, why2[:120]])
    """)
    u_use, ok, why, launched, ok2, why2 = ast.literal_eval(res)
    assert u_use > 1.0, u_use                                 # the chain itself is outside the contract (as on the card at prefill rows)
    assert ok is True, why                                    # the old criterion refused this ("fused tol_use ... > 1")
    assert launched >= 1 and "K2 launches 1" in why and "bit-equal >=" in why, why
    assert ok2 is False and "did not run" in why2, why2


def test_k2_launch_counter_by_tile_family():
    res = _go("""
        DT = torch.float16
        W = mk(DT)
        hc, h = W["hc"], W["h"]
        exact = lambda n: torch.nn.functional.linear(n, W["wd"])
        k0 = dict(fm.K2_LAUNCHES)
        fm.fused_hc_mix_bf16(torch.randn(8, hc * h).to(DT), W["wd"], W["wu"], hc, h, down_fn=exact)
        fm.fused_hc_mix_bf16(torch.randn(65, hc * h).to(DT), W["wd"], W["wu"], hc, h, down_fn=exact)
        k1 = dict(fm.K2_LAUNCHES)
        print("RES", [k1["decode"] - k0["decode"], k1["prefill"] - k0["prefill"]])
    """)
    assert ast.literal_eval(res) == [1, 1]


def test_formb230n_the_blocked_baseline_runs_its_gemm_at_another_m_the_same_m_baseline_judges_the_kernel():
    """formb230n (NVFP4, both boots the same figures), rows=2048 only (65 and 300 passed, FUSED == UNFUSED to the last
    digit there): the unfused baseline of the prefill self-test is row-blocked (hc_mix_transient: 2 x 1024 rows), so its down GEMM runs at M = 1024
    and the fused read's K1 at M = 2048 -- cuBLAS's algorithm (and its reduced-precision BF16 output) depends on M. Stand-in: a K1 whose rounding
    depends on M (exact below 100 rows, off by 2^-6 above). Against the blocked baseline the fused mix looks less accurate (the shared stage's
    noise); against the same-M baseline -- what hyperconnection now passes (``_mix_quantized_rows``) -- it is judged on its own stage and passes."""
    res = _go("""
        DT = torch.float16
        W = mk(DT)
        hc, h = W["hc"], W["h"]
        def down_m(n):                                        # the card's GEMM: another M, another rounding
            eps = 2.0 ** -6 if n.shape[0] > 100 else 0.0
            return (torch.nn.functional.linear(n, W["wd"]).float() * (1.0 + eps)).to(DT)
        def chain_on(n, down):
            a = (down.float() / hc).to(DT)
            w = torch.nn.functional.silu(a.float()).to(DT)
            up = (w.double() @ W["wu"].double().t()).float().to(DT)
            sg = torch.sigmoid(up.float()).to(DT)
            prod = (sg.float() * n.float()).to(DT).float()
            return prod.unflatten(-1, (hc, h)).sum(-2).div(hc).to(DT)
        same_m = lambda n: chain_on(n, down_m(n))              # ONE block, the fused read's M
        def blocked(n):                                        # two half blocks, each its own M (60 rows: exact K1)
            half = n.shape[0] // 2
            return torch.cat([chain_on(n[:half], down_m(n[:half])), chain_on(n[half:], down_m(n[half:]))])
        rows = (130,)
        ok_b, why_b = fm.selftest(W["wd"], None, W["wu"], None, hc, h, dtype=DT, unfused=blocked, down_fn=down_m, rows=rows, seeds=(0,))
        ok_s, why_s = fm.selftest(W["wd"], None, W["wu"], None, hc, h, dtype=DT, unfused=same_m, down_fn=down_m, rows=rows, seeds=(0,))
        print("RES", [ok_b, why_b[:900], ok_s, why_s[:200]])
    """)
    ok_b, why_b, ok_s, why_s = ast.literal_eval(res)
    assert ok_b is False and "less accurate than the unfused chain" in why_b and "bit-equal" in why_b, why_b
    assert ok_s is True, why_s


def test_the_prefill_self_test_takes_the_same_m_baseline(monkeypatch):
    """hyperconnection passes ``_mix_quantized_rows`` (one block) as the prefill baseline, never the row-blocked ``_mix_quantized_unfused``."""
    import types

    import torch

    from flliper.srt.layers import hc_mix_fp8_fused as fm2
    from flliper.srt.layers.hyperconnection import GatedResidual

    seen = {}

    def fake_selftest(*a, **kw):
        seen.update(kw)
        return True, "ok"

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)   # no card in the CPU test
    monkeypatch.setattr(fm2, "selftest", fake_selftest)
    monkeypatch.setattr(fm2, "fused_hc_mix_bf16", lambda *a, **k: "FUSED")
    monkeypatch.setattr(fm2.FusedMixState, "ok_bf16", None)
    monkeypatch.setattr(fm2.FusedMixState, "ok_bf16_prefill", None)
    lin = lambda: types.SimpleNamespace(weight=torch.zeros(4, 4, dtype=torch.bfloat16), bias=None)
    me = types.SimpleNamespace(input_mix_weight_down=lin(), input_mix_weight_up=lin(), hc_count=4, hidden_size=4,
                               _mix_quantized_rows=lambda n: "same-m", _mix_quantized_unfused=lambda n: "blocked", _mix_down_rows=lambda n: n)
    x = torch.zeros(2048, 16, dtype=torch.bfloat16)
    assert GatedResidual._mix_fused_bf16(me, x) == "FUSED"
    assert seen["unfused"](x) == "same-m" and seen["rows"] == fm2.NM_ROWS_PREFILL

def test_formb230n_rows2048_the_outside_case_keeps_explained_bounds_only():
    """formhp-hcmixc2-1102 (review v2): outside the contract the mean keeps a bound -- the relative slack PLUS what the row flips can
    explain (deficit x max_abs) -- and tol_use keeps its comparison. Small oracle deficit with a mean inside the explained bound: accepted
    (the rows=2048 PASSED signature of the 01.11. boots: identical figures on both chains). Same worst element, small deficit, clearly worse
    mean: refused. Same share, worse tol_use: refused. Share far down despite equal max figures: refused."""
    u = _st(1e-2, 1e-3, 1.0, 1.2, eq=0.9)
    assert fm.as_good_as(_st(1e-2, 1.03e-3, 1.0, 1.2, eq=0.898), u)[0]          # deficit 0.002 x 1e-2 = the mean slack the flips explain
    assert not fm.as_good_as(_st(1e-2, 1.06e-3, 1.0, 1.2, eq=0.898), u)[0]      # same worst element, same deficit, mean beyond it: refused
    assert not fm.as_good_as(_st(1e-2, 1e-3, 1.0, 1.4, eq=0.9), u)[0]           # same share, worse tol_use: refused
    assert fm.as_good_as(_st(1.562e-02, 3.351e-04, 512.0, 1.300, eq=0.7732),    # the PASSED signature (identical figures): accepted
                         _st(1.562e-02, 3.351e-04, 512.0, 1.300, eq=0.7732))[0]
