"""The GDP mixer's q / k / v of a prompt slice through ONE kernel a part
(kernels.ops.mamba.gdp_prompt.conv_prep, the row form of Basalt's gdp_conv_prep_rows_kernel) and the gate + head norm through the decode step's own
output kernel -- instead of the model's torch chain (39.4 + 8.1 + ~3 of a GDP + MoE block's 239 ms at 19 624 rows on a V100).

Pinned: the kernels against their torch form (Triton's interpreter, a process of its own), a row count over a program's edge, fewer rows than taps, a
window that is a column slice; the build for sm_70 (offline); the mixer with them against the model's chain, in one piece and cut (the window
and the state carry over); the start's check puts the chain back by name. Mutants: the window before the slice ignored; a window one row off."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_formhp_pdv100_worker_1221 import CpuKernels, _model, ckpt  # noqa: E402,F401  (the fixture)

from flliper.kernels.ops.mamba import gdp_prompt as GP  # noqa: E402
from flliper.srt import formhp_pdv100_block as B  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
_ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="")

INTERP = r'''
import sys, torch
from flliper.kernels.ops.mamba import gdp_prompt as GP
from flliper.srt.layers.formhp_tolerance import tol_pair
mutant = sys.argv[1]
if mutant != "-":          # a module file of its own: Triton reads a kernel's source
    import importlib.util, tempfile
    src = open(GP.__file__).read()
    a, b = {"window": ("x1 = tl.load(tail + TS + cols, mask=m, other=0).to(tl.float32)", "x1 = tl.load(tail + TS + cols, mask=m, other=0).to(tl.float32) * 0.0"),
            "shift": ("x0 = tl.load(raw + (first - 3) * C + cols", "x0 = tl.load(raw + (first - 2) * C + cols")}[mutant]
    assert src.count(a) == 1
    path = tempfile.mkdtemp() + "/gdp_prompt_mutant.py"
    open(path, "w").write(src.replace(a, b))
    spec = importlib.util.spec_from_file_location("gdp_prompt_mutant", path)
    K = importlib.util.module_from_spec(spec); spec.loader.exec_module(K)
else:
    K = GP
g = torch.Generator().manual_seed(5)
for n, c, vec, dt in ((37, 128, 64, torch.float16), (2, 64, 32, torch.float16), (33, 96, 0, torch.float16), (5, 160, 0, torch.float32)):
    raw = (torch.randn(n, c, generator=g) * 1.5).to(dt)
    wide = (torch.randn(3, c + 40, generator=g) * 1.5).to(dt)          # the window of all parts: this one's columns are a slice
    tail, taps = wide[:, 24:24 + c], torch.randn(c, 4, generator=g) * 0.5
    ok, why, worst = tol_pair(GP.conv_prep_ref(raw, tail, taps, vec), K.conv_prep(raw, tail, taps, vec))
    print(f"conv {n}x{c} vec {vec}: {worst:.2e}")
    if not ok:
        print("GDPPROMPT DIFFERS", n, c, vec, why); sys.exit(3)
o, gate, on = torch.randn(9, 96, generator=g), torch.randn(9, 96, generator=g).to(torch.float16), 1.0 + 0.2 * torch.randn(96, generator=g)
ok, why, worst = tol_pair(GP.gate_norm_ref(o, gate, on, 1e-6, 3, torch.float16), GP.gate_norm(o, gate, on, 1e-6, 3, torch.float16))
print(f"gate + norm: {worst:.2e}")
if not ok:
    print("GDPPROMPT DIFFERS gate", why); sys.exit(3)
print("GDPPROMPT OK")
'''


@pytest.mark.parametrize("mutant", ["-", "window", "shift"])
def test_the_kernels_are_their_torch_form(mutant):
    pytest.importorskip("triton")
    r = subprocess.run([sys.executable, "-c", INTERP, mutant], env=dict(_ENV, TRITON_INTERPRET="1"), capture_output=True, text=True, timeout=600)
    out = (r.stdout or "") + (r.stderr or "")
    if mutant == "-":
        assert r.returncode == 0 and "GDPPROMPT OK" in out, out[-1500:]
    else:
        assert r.returncode == 3 and "GDPPROMPT DIFFERS" in out, out[-1500:]


COMPILE = r'''
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from flliper.kernels.ops.mamba import gdp_prompt as GP, gdp_step as GS
def one(fn, sig, cx, warps):
    k = triton.compile(ASTSource(fn=fn, signature=dict(sig, **{e: "constexpr" for e in cx}), constexprs=cx), target=GPUTarget("cuda", 70, 32),
                       options={"num_warps": warps})
    assert len(k.asm["cubin"]) > 1000 and "sm_70" in k.asm["ptx"], fn
sig = {"raw": "*fp16", "tail": "*fp16", "taps": "*fp32", "out": "*fp32", "N": "i32"}
for c, norm in ((3072, True), (9216, True), (4608, False)):                 # q, k, v of the 95B: 24 heads x 128, x 3, x 3 x 64
    one(GP._conv_prep_kernel, sig, {"C": c, "TS": 16896, "BK": 128, "R": GP.ROWS, "NORM": norm}, 4)
one(GS._gdp_out_kernel, {"o": "*fp32", "lin": "*fp16", "o_norm": "*bf16", "y": "*fp16", "eps": "fp32"},
    {"H": 24, "V": 64, "LIN_STRIDE": 1536, "GATE_OFF": 0, "BV": 64}, 1)
print("COMPILED sm_70 OK")
'''


def test_the_kernels_compile_for_the_v100_without_one():
    pytest.importorskip("triton")
    env = {k: v for k, v in _ENV.items() if k != "TRITON_INTERPRET"}
    r = subprocess.run([sys.executable, "-c", COMPILE], env=env, capture_output=True, text=True, timeout=600)
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 0 and "COMPILED sm_70 OK" in out, out[-1500:]


def _gdp(ckpt):
    m = _model(ckpt)
    b = next(i for i in m.block_ids if m.blocks[str(i)].spec.mixer == M.MIXER_GDP)
    return m.blocks[str(b)].mixer, int(ckpt[2].hidden_size)


def _mix(mixer, x, prep, cuts, pieces):
    kern = CpuKernels()
    kern.prompt_prep = prep
    st, outs, snaps, a = B.new_gdp_state(mixer, "cpu"), [], [], 0
    for n in pieces:
        y, sn = B.gdp_mixer(mixer, x[a:a + n], st, kern, [c - a for c in cuts if a < c <= a + n])
        outs.append(y)
        snaps += sn
        a += n
    return torch.cat(outs), st, snaps


def _near(a, b, tol):
    d = float((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-30))
    assert d <= tol, d


def test_the_mixer_with_the_kernels_follows_the_models_chain(ckpt):
    mixer, d = _gdp(ckpt)
    x = (torch.randn(29, d, generator=torch.Generator().manual_seed(3)) * 0.8).to(torch.float16)
    want, st0, sn0 = _mix(mixer, x, False, (11, 29), (29,))
    got, st1, sn1 = _mix(mixer, x, True, (11, 29), (29,))
    _near(want, got, 5e-3)                                                   # the chain rounds the conv to fp16 before the norm, the kernel does not
    _near(st0.S, st1.S, 5e-3)
    assert torch.equal(st0.conv, st1.conv) and len(sn0) == len(sn1) == 2 and torch.equal(sn0[0].conv, sn1[0].conv)


def test_pieces_and_cuts_carry_the_window_and_the_state(ckpt):
    mixer, d = _gdp(ckpt)
    x = (torch.randn(29, d, generator=torch.Generator().manual_seed(4)) * 0.8).to(torch.float16)
    whole, st0, _ = _mix(mixer, x, True, (), (29,))
    for pieces in ((16, 13), (1, 1, 27), (2, 26, 1)):                        # also fewer rows than the window has
        got, st1, _ = _mix(mixer, x, True, (), pieces)
        _near(whole, got, 1e-4)
        _near(st0.S, st1.S, 1e-4)
        assert torch.equal(st0.conv, st1.conv), pieces


def test_the_switch_and_the_starts_check(monkeypatch):
    assert B.V100Kernels().prompt_prep is True and B.Kernels().prompt_prep is False      # the V100's form ON, the reference keeps the chain
    monkeypatch.setattr(B, "PROMPT_PREP", False)
    assert B.V100Kernels().prompt_prep is False
    monkeypatch.setattr(B, "PROMPT_PREP", True)
    said, kern = [], B.V100Kernels()
    line = B.prompt_prep_check(kern, "cpu", log=said.append)
    assert "in one kernel OK on cpu" in line and said == [line] and kern.prompt_prep
    kern.conv_prep = lambda raw, tail, taps, vec=0: GP.conv_prep_ref(raw, torch.zeros_like(tail), taps, vec)          # the window lost
    line = B.prompt_prep_check(kern, "cpu", log=said.append)
    assert "FALLBACK to the torch chain" in line and "q: off by" in line and kern.prompt_prep is False, line
    assert "switched off" in B.prompt_prep_check(kern, "cpu")
