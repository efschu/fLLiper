# SPDX-License-Identifier: Apache-2.0
"""formhp-dense-1026 lever B: the hyper-connection MIX over the Form B host's FP8 mixers as two kernels (after hc_norm). CPU only.

Pinned:
  * K1 is the FP8 GEMV (<= 64 rows), K2 the fused silu / up-dot / sigmoid / gate / mean; together they equal the unfused chain's arithmetic -- the fp32/fp64 oracle with every activation-dtype
    rounding of the chain -- at rows 1 / 5 / 16 / 48 and both e4m3 decodes (hardware-native and arithmetic), full size (hc 4 x 2560, lowrank
    320 -- the model's hc_lowrank) included. fp16 here: the INTERPRETER truncates fp32 -> bf16 (the GPU rounds to nearest even), so bf16 is the boot self-test's job;
  * the oracle IS the module's unfused arithmetic: ``GatedResidual._mix_quantized_unfused`` with the two linears stubbed to the GEMV's math
    (bf16, on CPU) agrees with ``reference_mix`` -- so "kernels == oracle" is not "kernels == a second copy of one mistake";
  * the numerical contract (``compare``) accepts a one-ulp flip and refuses a wrong gate / a dropped /hc / a swapped branch;
  * the self-test has teeth for each kernel stage (wrong scale, dropped silu, dropped sigmoid, branch order) and stays green for the real thing;
  * ``GatedResidual.mix`` keeps the unfused path on CPU, with the switch off, above the row cap, for mixers that are not the online-FP8 method and
    after a failed self-test; it returns the fused tensor with the SAME residual tuple otherwise.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import subprocess
import sys
import textwrap
import types

import pytest
import torch

from flliper.srt.layers import hc_mix_fp8_fused as fm
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

_PY = fm.__file__.rsplit("/flliper/", 1)[0]

_MK = """
import torch
def mk(hs, hc=4, low=320, seed=1):
    g = torch.Generator().manual_seed(seed)
    wd = torch.randn(low, hc * hs, generator=g) * 0.5
    wu = torch.randn(hc * hs, low, generator=g) * 0.5
    def q(w):
        s = w.abs().amax(1) / 448.0
        return (w / s[:, None]).to(torch.float8_e4m3fn), s.float()
    (wd8, sd), (wu8, su) = q(wd), q(wu)
    return wd8, sd, wu8, su
"""


def _run(code: str) -> str:
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _MK + textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=1500)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


def test_kernels_equal_the_oracle_under_the_triton_interpreter():
    res = _run("""
        from flliper.srt.layers import hc_mix_fp8_fused as fm
        bad = []
        for hs in (512, 2560):
            wd, sd, wu, su = mk(hs)
            for native in (False, True):
                for T in (1, 5, 16, 48):
                    if hs == 2560 and T in (16, 48):
                        continue  # the interpreter is slow at full size: 1 and 5 rows
                    g = torch.Generator().manual_seed(T)
                    x = (torch.randn(T, 4 * hs, generator=g) * 1.5).to(torch.float16)
                    got = fm.fused_hc_mix_fp8(x, wd, sd, wu, su, 4, hs, native=native)
                    ok, why = fm.compare(got, fm.reference_mix(x, wd, sd, wu, su, 4, hs))
                    if not ok:
                        bad.append((hs, native, T, why))
        print("RES", bad)
    """)
    assert res == "[]", res


def test_the_self_test_runs_on_the_interpreter_and_has_teeth():
    res = _run("""
        from flliper.srt.layers import hc_mix_fp8_fused as fm
        wd, sd, wu, su = mk(512)
        real = fm.fused_hc_mix_fp8

        def mutant(kind):
            def fn(x, wd_, sd_, wu_, su_, hc, hs, **kw):
                if kind == "scale":
                    sd_ = sd_ * 1.25
                out = real(x, wd_, sd_, wu_, su_, hc, hs, **kw)
                if kind == "no_gate":      # the mean of the raw stream: gate dropped
                    out = x.unflatten(-1, (hc, hs)).float().mean(dim=-2).to(x.dtype)
                elif kind == "branch":     # branches summed in the wrong order (a roll of the hc axis in the weights)
                    out = real(x, wd_, sd_, wu_.unflatten(0, (hc, hs)).roll(1, 0).flatten(0, 1).contiguous(), su_.unflatten(0, (hc, hs)).roll(1, 0).flatten(), hc, hs, **kw)
                elif kind == "no_div":     # the mean without /hc
                    out = (out.float() * hc).to(x.dtype)
                return out
            return fn

        verdicts = {}
        for kind in ("none", "scale", "no_gate", "branch", "no_div"):
            fm.fused_hc_mix_fp8 = mutant(kind)
            verdicts[kind] = fm.selftest(wd, sd, wu, su, 4, 512, dtype=torch.float16, rows=(1, 5, 16))[0]
        print("RES", verdicts)
    """)
    assert res == "{'none': True, 'scale': False, 'no_gate': False, 'branch': False, 'no_div': False}", res


def test_the_oracle_is_the_modules_unfused_arithmetic():
    from flliper.srt.layers.hyperconnection import GatedResidual

    hs, hc, low = 256, 4, 320
    ns = {}
    exec(_MK, ns)
    wd, sd, wu, su = ns["mk"](hs, hc, low)
    gr = object.__new__(GatedResidual)
    gr.hc_count, gr.hidden_size, gr.params_dtype = hc, hs, torch.bfloat16

    def gemv(w, s):
        # the FP8 GEMV's arithmetic: bf16 x e4m3 products accumulated in fp32, times the row scale, rounded to the activation dtype
        return lambda x: (((x.double() @ w.double().t()) * s.reshape(1, -1).double()).float().to(x.dtype), None)

    gr.input_mix_weight_down, gr.input_mix_weight_up = gemv(wd, sd), gemv(wu, su)
    g = torch.Generator().manual_seed(7)
    for T in (1, 8, 24):
        x = (torch.randn(T, hc * hs, generator=g) * 1.5).to(torch.bfloat16)
        ok, why = fm.compare(fm.reference_mix(x, wd, sd, wu, su, hc, hs), gr._mix_quantized_unfused(x))
        assert ok, (T, why)


def test_the_numerical_contract():
    a = (torch.randn(8, 512) * 3).to(torch.bfloat16)
    assert fm.compare(a, a.clone())[0]
    one = a.clone()
    one[0, 0] = (one[0, 0].float() * (1 + 2.0 ** -8)).to(torch.bfloat16)   # a single one-ulp flip
    assert fm.compare(a, one)[0]
    for bad in (a * 1.05, a + 0.5, a.flip(-1)):
        assert not fm.compare(a, bad.to(torch.bfloat16))[0]
    nan = a.clone()
    nan[1, 1] = float("nan")
    assert not fm.compare(a, nan)[0]
    assert not fm.compare(a, a.to(torch.float16))[0]


def _gr():
    from flliper.srt.layers.hyperconnection import GatedResidual

    gr = object.__new__(GatedResidual)
    gr.hc_count, gr.hidden_size, gr.params_dtype = 4, 8, torch.bfloat16
    return gr


def test_mix_keeps_the_unfused_path_off_cuda_and_after_a_failed_selftest(monkeypatch):
    gr = _gr()
    x = torch.zeros(2, 32, dtype=torch.bfloat16)
    monkeypatch.setattr(fm.FusedMixState, "ok", None, raising=False)
    assert gr._mix_fused(x) is None                       # CPU
    monkeypatch.setattr(fm.FusedMixState, "ok", False, raising=False)
    assert gr._mix_fused(x) is None                       # a failed self-test is sticky


def test_mix_returns_the_fused_tensor_with_the_same_residual_tuple(monkeypatch):
    gr = _gr()
    gr._mix_quantized = True
    gr.config = types.SimpleNamespace(hc_per_branch_norm=True)
    gr.hc_norm = lambda t: t * 2
    hi = torch.ones(3, 32, dtype=torch.bfloat16)
    sentinel = torch.full((3, 8), 5.0, dtype=torch.bfloat16)
    gr._mix_fused = lambda normed: sentinel
    mixed, (a, b) = gr.mix(hi)
    assert mixed is sentinel and a is hi and torch.equal(b, hi * 2)
    gr._mix_fused = lambda normed: None
    gr._mix_quantized_unfused = lambda normed: sentinel + 1
    mixed, (a, b) = gr.mix(hi)
    assert torch.equal(mixed, sentinel + 1) and a is hi


def test_mix_fused_gates(monkeypatch):
    """Switch off, rows over the cap, a mixer that is not the online-FP8 method: the unfused path (CUDA stand-in: the gates are checked
    before any device work, so a CPU tensor reports as 'cuda' to the first guard)."""
    from flliper.srt.environ import envs

    gr = _gr()

    class FakeX:
        is_cuda = True
        shape = (4, 32)
        dtype = torch.bfloat16

    monkeypatch.setattr(fm.FusedMixState, "ok", None, raising=False)
    monkeypatch.setattr(fm, "_HAS_TRITON", True)
    monkeypatch.setattr(envs.FLLIPER_FORMHP_HC_FUSED_MIX, "get", lambda: False)
    assert gr._mix_fused(FakeX()) is None
    monkeypatch.setattr(envs.FLLIPER_FORMHP_HC_FUSED_MIX, "get", lambda: True)
    monkeypatch.setattr(envs.FLLIPER_FORMHP_HC_FUSED_MAX_ROWS, "get", lambda: 2)
    assert gr._mix_fused(FakeX()) is None                 # 4 rows over the cap of 2
    monkeypatch.setattr(envs.FLLIPER_FORMHP_HC_FUSED_MAX_ROWS, "get", lambda: 64)
    gr.input_mix_weight_down = types.SimpleNamespace(bias=None)      # not the online-FP8 dense method
    gr.input_mix_weight_up = types.SimpleNamespace(bias=None)
    assert gr._mix_fused(FakeX()) is None


# ------------------------------------------------------------------------------------------------ E8 (formhp-densefix-1026): the term scale
def _case(T=48, hs=2560, hc=4, seed=3):
    ns = {}
    exec(_MK, ns)
    wd, sd, wu, su = ns["mk"](hs, hc, 320)
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(T, hc * hs, generator=g) * 1.5).to(torch.bfloat16)
    return x, wd, sd * 0.02, wu, su * 0.4, hc, hs   # post-norm-like magnitudes: down/hc ~ O(1), up ~ O(1)


def test_reference_scale_is_the_term_magnitude():
    x, wd, sd, wu, su, hc, hs = _case(T=4, hs=256)
    out, scale = fm.reference_mix(x, wd, sd, wu, su, hc, hs, return_scale=True)
    assert torch.equal(out, fm.reference_mix(x, wd, sd, wu, su, hc, hs))
    assert scale.shape == out.shape and scale.dtype == torch.float32
    assert bool((scale * (1 + 2.0 ** -7) >= out.float().abs()).all())   # |mean| <= mean of |terms| (+ the output rounding)
    assert float(scale.min()) > 0.0


def test_one_product_flip_at_a_cancelled_element_is_one_ulp_of_the_terms():
    """The boot failure class of the fused mix: a single one-ulp flip of ONE rounded product (sigmoid via ex2.approx vs expf, dot order) at
    the element whose branches cancel most is refused by a bound relative to |out| and accepted with the term scale; wrong arithmetic (a
    two-percent product error on that element, a dropped /hc, a dropped branch) stays refused with the scale."""
    x, wd, sd, wu, su, hc, hs = _case()
    out, scale = fm.reference_mix(x, wd, sd, wu, su, hc, hs, return_scale=True)
    i = int((out.float().abs() / scale).flatten().argmin())
    t, h = divmod(i, hs)
    # recompute the element with one product moved by one bf16 ulp
    dt = torch.bfloat16
    xd = x.double()
    down = ((xd @ wd.double().t()) * sd.reshape(1, -1).double()).float().to(dt)
    w = torch.nn.functional.silu((down.float() / hc).to(dt).float()).to(dt)
    up = ((w.double() @ wu.double().t()) * su.reshape(1, -1).double()).float().to(dt)
    sg = torch.sigmoid(up.float()).to(dt)
    prod = (sg.float() * x.float()).to(dt).float().unflatten(-1, (hc, hs))
    p = prod[t, :, h].clone()
    assert torch.equal(p.sum().div(hc).to(dt), out[t, h])

    j = int(p.abs().argmax())

    def with_prod(p0):
        flipped = out.clone()
        q = p.clone()
        q[j] = p0
        flipped[t, h] = q.sum().div(hc).to(dt)
        return flipped

    one_ulp = with_prod((p[j].to(dt).reshape(1).view(torch.int16) + 1).view(dt).float()[0])   # one bf16 ulp of the product's magnitude
    assert not torch.equal(one_ulp, out)
    assert not fm.compare(one_ulp, out)[0]                    # the pre-E8 contract refuses the single flip
    assert fm.compare(one_ulp, out, scale=scale)[0]            # one ulp of the terms: accepted
    for bad in (with_prod(p[j] * 1.1), with_prod(torch.tensor(0.0))):
        assert not fm.compare(bad, out, scale=scale)[0]
    assert not fm.compare((out.float() * hc).to(dt), out, scale=scale)[0]


def test_selftest_reports_both_paths():
    """The PASS reason names the fused and the unfused path's worst tol_use (the slow path is the yardstick); an unfused path that misses the
    oracle contract is reported as such (contract / oracle fault), not as a kernel verdict."""
    x, wd, sd, wu, su, hc, hs = _case(T=2, hs=64)
    real = fm.fused_hc_mix_fp8
    try:
        fm.fused_hc_mix_fp8 = lambda n, a, b, c, d, hc_, hs_, **k: fm.reference_mix(n, a, b, c, d, hc_, hs_)
        unf = lambda n: fm.reference_mix(n, wd, sd, wu, su, hc, hs)
        ok, why = fm.selftest(wd, sd, wu, su, hc, hs, rows=(1, 8), unfused=unf)
        assert ok and why.startswith("ok: vs oracle worst tol_use fused=0.000 unfused=0.000"), why
        bad_unf = lambda n: (fm.reference_mix(n, wd, sd, wu, su, hc, hs).float() * 1.5).to(n.dtype)
        ok, why = fm.selftest(wd, sd, wu, su, hc, hs, rows=(1,), unfused=bad_unf)
        assert not ok and "unfused module path itself" in why, why
    finally:
        fm.fused_hc_mix_fp8 = real
