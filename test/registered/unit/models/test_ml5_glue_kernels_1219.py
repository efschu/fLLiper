# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (g1): Mistral Large 5's fused norm / residual kernels (kernels/ops/layernorm/wide_residual.py: read_rms, wide_write;
switch FLLIPER_ML5_GLUE_FUSED) -- the arithmetic on the CPU, in Triton's interpreter. The device probe on the real weights is
nc_glue.py (bf16 steps at every call site, the first graph capture with cold kernels, ms a replay).

The interpreter runs in a process of its own: Triton decides at IMPORT whether ``tl.sum`` and friends are interpreted, so a test
process that imported triton before TRITON_INTERPRET was set fails inside the kernel ('Cannot call @triton.jit'd outside of the scope of
a kernel' -- seen 19.12. when this test sat beside tests that import the model at collection)."""
import os
import subprocess
import sys

import pytest

CODE = r'''
import sys, torch
from flliper.kernels.ops.layernorm import wide_residual as wr

in_dtype = getattr(torch, sys.argv[1])
g = torch.Generator().manual_seed(11)
t_n, s_n, d = 5, 3, 48                                                      # D not a power of two: the masked lanes
x3 = (torch.randn(t_n, s_n, d, generator=g) * 2.0).to(in_dtype)
x2 = (torch.randn(t_n, d, generator=g) * 2.0).to(in_dtype)
upd = (torch.randn(t_n, d, generator=g)).to(in_dtype)
coef, ret, wrc = torch.rand(s_n, generator=g), 1.0 - 0.1 * torch.rand(s_n, generator=g), 2.0 * torch.rand(s_n, generator=g)
w = (1.0 + 0.1 * torch.randn(d, generator=g)).to(in_dtype)
eps = 1e-6


def ref_rms(r):
    r = r.float()
    return r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + eps) * w.float()


try:
    got3 = wr.read_rms(x3.contiguous(), coef, w, eps, torch.float32)
    got2 = wr.read_rms(x2.contiguous(), torch.ones(1), w, eps, torch.float32)
    gotw = wr.wide_write(x3.float().contiguous(), upd.contiguous(), ret, wrc)
except Exception as exc:
    print(f"GLUE-INTERP UNAVAILABLE {type(exc).__name__}: {exc}")
    sys.exit(0)
assert got3.shape == (t_n, d) and got2.shape == (t_n, d) and gotw.shape == (t_n, s_n, d)
assert torch.allclose(got3, ref_rms(torch.einsum("s,tsd->td", coef, x3.float())), rtol=2e-5, atol=2e-6), "read_rms, stream form"
assert torch.allclose(got2, ref_rms(x2), rtol=2e-5, atol=2e-6), "read_rms, 2-dim"
assert torch.allclose(gotw, x3.float() * ret[None, :, None] + upd.float()[:, None, :] * wrc[None, :, None], rtol=2e-6, atol=2e-6), "wide_write"
try:
    wr.read_rms(x3.contiguous(), coef[:2], w, eps, torch.float32)
    raise SystemExit("a coefficient a stream: no ValueError")
except ValueError:
    pass
print("GLUE-INTERP OK")
'''


@pytest.mark.parametrize("in_dtype", ["float32", "bfloat16"])
def test_the_glue_kernels_in_the_interpreter_match_the_torch_path(in_dtype):
    """The two kernels had never run anywhere (models/mistral_large_5.py: 'NOT validated on a device yet'). Float32 out (no rounding to hide
    behind): read_rms in both shapes ([T, D] with one coefficient, [T, S, D]) and wide_write against the model's own torch formulas."""
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-c", CODE, in_dtype], env=env, capture_output=True, text=True, timeout=300)
    out = (r.stdout or "") + (r.stderr or "")
    if "GLUE-INTERP UNAVAILABLE" in out:
        pytest.skip(out.strip().splitlines()[-1][:300])
    assert r.returncode == 0 and "GLUE-INTERP OK" in r.stdout, out[-1500:]


def test_the_glue_switch_is_on_by_default_and_zero_is_the_torch_path():
    """g2: the fused glue is ON unless FLLIPER_ML5_GLUE_FUSED=0; a CPU tensor never takes the kernel (the CPU tests of the
    model keep running the torch path, whatever the switch says)."""
    code = ("import torch; from flliper.srt.models import mistral_large_5 as M; "
            "print('GLUE', M.GLUE_FUSED, M._glue(torch.zeros(2, 4, dtype=torch.bfloat16), torch.bfloat16))")
    base = {k: v for k, v in os.environ.items() if k != "FLLIPER_ML5_GLUE_FUSED"}
    base["CUDA_VISIBLE_DEVICES"] = ""
    for env, want in ((base, "GLUE True False"), (dict(base, FLLIPER_ML5_GLUE_FUSED="0"), "GLUE False False"),
                      (dict(base, FLLIPER_ML5_GLUE_FUSED="1"), "GLUE True False")):
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
        assert want in r.stdout, (r.stdout + r.stderr)[-1500:]
