"""(first what exists): the residual reads with their norms and the residual write
run on the V100s through the tree's own Triton kernels (kernels.ops.layernorm.wide_residual) in fp16 -- they knew bf16 results only, the group fell
back to the torch chain (34.6 of a GDP + MoE block's 239 ms at 19 624 rows).

Pinned: the arithmetic in fp16 against the torch chains (Triton's interpreter, a process of its own); the kernels compile for sm_70 (offline, no card);
the real block program takes them (fake card tensors: every read, norm and write counted) and with FLLIPER_ML5_GLUE_FP16=0 none; the start's check
puts the chain back, by name, when a kernel computes something else. The CPU block tests keep the chain's results."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_pdv100_h2dwatch_1222 as HW  # noqa: E402
from test_formhp_pdv100_worker_1221 import ckpt  # noqa: E402,F401  (the fixture)

from flliper.kernels.ops.layernorm import wide_residual as WR  # noqa: E402
from flliper.srt import formhp_pdv100_block as B  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

_ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="")

INTERP = r'''
import sys, torch
from flliper.kernels.ops.layernorm import wide_residual as wr
from flliper.srt.layers.formhp_tolerance import tol_pair
mutant = sys.argv[1] == "mutant"
g = torch.Generator().manual_seed(12)
T, S, D = 6, 3, 96
f16 = torch.float16
x = (torch.randn(T, S, D, generator=g) * 0.7).to(torch.bfloat16)
f1, f2 = (torch.sigmoid(torch.randn(S, generator=g)).to(torch.bfloat16).float() for _ in range(2))
w1, w2 = ((1.0 + 0.2 * torch.randn(D, generator=g)).to(torch.bfloat16) for _ in range(2))
ret, wrc, eps = torch.rand(S, generator=g), torch.rand(S, generator=g), 1e-6
u16, u32 = (torch.randn(T, D, generator=g) * 0.3).to(f16), torch.randn(T, D, generator=g) * 0.3

def rms(r, w):
    r = r.to(f16).float()
    return (r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(f16)

def read(f, w):
    return rms(torch.einsum("s,tsd->td", f, x.float()), w)

a, b = wr.read_rms2(x, f1, w1, f2, w2, eps, f16)
xs = x.float()
own = xs.clone()
wr.wide_write(own, u16, ret, wrc, out=own)
want_w = xs * ret[None, :, None] + u16.float()[:, None, :] * wrc[None, :, None]
if mutant:                                    # the norm without its eps rounded the other way round: the read NOT normed
    a = torch.einsum("s,tsd->td", f1, x.float()).to(f16)
for name, want, have in (("read", read(f1, w1), wr.read_rms(x, f1, w1, eps, f16)), ("read2a", read(f1, w1), a), ("read2b", read(f2, w2), b),
                         ("norm fp32", rms(u32, w1), wr.read_rms(u32, torch.ones(1), w1, eps, f16)), ("write", want_w, wr.wide_write(xs, u16, ret, wrc)),
                         ("in place", want_w, own)):
    ok, why, worst = tol_pair(want, have)
    print(f"{name}: {worst:.2e}")
    if not ok:
        print("GLUE16 DIFFERS", name, why); sys.exit(3)
print("GLUE16 OK")
'''


@pytest.mark.parametrize("mutant", [False, True])
def test_the_kernels_in_fp16_are_the_torch_chain(mutant):
    pytest.importorskip("triton")
    r = subprocess.run([sys.executable, "-c", INTERP, "mutant" if mutant else "-"], env=dict(_ENV, TRITON_INTERPRET="1"), capture_output=True, text=True,
                       timeout=300)
    out = (r.stdout or "") + (r.stderr or "")
    if mutant:
        assert r.returncode == 3 and "GLUE16 DIFFERS read2a" in out, out[-1200:]
    else:
        assert r.returncode == 0 and "GLUE16 OK" in out, out[-1500:]


COMPILE = r'''
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from flliper.kernels.ops.layernorm import wide_residual as W
C = {"S": 3, "D": 4096, "BD": 4096}
cx = {k: "constexpr" for k in C}
bf, f16, f32 = "*bf16", "*fp16", "*fp32"
def one(fn, sig, extra=None):
    k = triton.compile(ASTSource(fn=fn, signature=dict(sig, **cx, **{e: "constexpr" for e in (extra or {})}), constexprs=dict(C, **(extra or {}))),
                       target=GPUTarget("cuda", 70, 32), options={"num_warps": 4})
    assert len(k.asm["cubin"]) > 1000 and "sm_70" in k.asm["ptx"], fn
for x in (bf, f32):
    one(W._read_rms_kernel, {"x": x, "coef": f32, "weight": bf, "out": f16, "eps": "fp32"})
one(W._read_rms2_kernel, {"x": bf, "coef_a": f32, "weight_a": bf, "coef_b": f32, "weight_b": bf, "out_a": f16, "out_b": f16, "eps": "fp32"})
for u in (f16, f32):
    one(W._wide_write_kernel, {"x": bf, "update": u, "ret": f32, "wr": f32, "out": bf})
print("COMPILED sm_70 OK")
'''


def test_the_kernels_compile_for_the_v100_without_one():
    pytest.importorskip("triton")
    env = {k: v for k, v in _ENV.items() if k != "TRITON_INTERPRET"}
    r = subprocess.run([sys.executable, "-c", COMPILE], env=env, capture_output=True, text=True, timeout=600)
    out = (r.stdout or "") + (r.stderr or "")
    if "sm_70" in out and ("Unknown" in out or "not supported" in out or "invalid" in out.lower()):
        pytest.skip("this toolchain builds no sm_70: " + out.strip().splitlines()[-1][:200])
    assert r.returncode == 0 and "COMPILED sm_70 OK" in out, out[-1500:]


def _count(monkeypatch, fp16=True):
    n = {"read_rms": 0, "read_rms2": 0, "wide_write": 0, "in place": 0, "norm": 0}

    def read_rms(x, coef, weight, eps, out_dtype):
        n["norm" if x.dim() == 2 else "read_rms"] += 1
        return torch.empty(x.shape[0], x.shape[-1], dtype=out_dtype, device=x.device)

    def read_rms2(x, ca, wa, cb, wb, eps, out_dtype):
        n["read_rms2"] += 1
        return tuple(torch.empty(x.shape[0], x.shape[-1], dtype=out_dtype, device=x.device) for _ in range(2))

    def wide_write(x, update, ret, wr, out=None):
        n["wide_write"] += 1
        n["in place"] += int(out is x)
        return out if out is not None else torch.empty_like(x)

    for f in (read_rms, read_rms2, wide_write):
        monkeypatch.setattr(WR, f.__name__, f)
    real = HW._fake_card

    def fake(mp):
        real(mp)
        mp.setattr(M, "GLUE_FUSED", True)
        mp.setattr(M, "GLUE_FP16", fp16)
        from flliper.kernels.ops.activation import clamped_relu2 as CR

        mp.setattr(CR, "clamped_relu2_new", lambda x, clamp, first: torch.empty_like(x))

    monkeypatch.setattr(HW, "_fake_card", fake)
    return n


def test_the_v100s_block_program_takes_the_kernels(ckpt, monkeypatch):
    n = _count(monkeypatch)
    monkeypatch.setattr(B, "MIX_ROWS", 8)
    orig = B.V100Kernels.__init__
    monkeypatch.setattr(B.V100Kernels, "__init__", lambda self, *a, **k: orig(self, *a, **dict(k, mix_rows=8, ffn_rows=16)))      # pieces, as a big job
    watch, stage, _n_attn, _page = HW._run(ckpt, monkeypatch, passes=1)
    kinds = [stage.blocks[b].spec for b in stage.order]
    moe, dense = sum(s.ffn == M.FFN_MOE for s in kinds), sum(s.ffn == M.FFN_DENSE for s in kinds)
    pieces, ffn = 3, 2                                                       # 24 rows: mixer pieces of 8, feed-forward pieces of 16
    assert n["read_rms2"] == moe * pieces, n                                 # the mixer's read and the shortcut's in one launch
    assert n["read_rms"] == (len(kinds) - moe) * pieces + (moe + dense) * ffn, n
    assert n["norm"] >= moe * ffn, n                                         # the latent norm
    assert n["wide_write"] == n["in place"] == len(kinds) * pieces + (moe + dense) * ffn, n
    assert watch.seen == [], watch.text()                                    # still nothing crosses beside open fetches


def test_the_switch_keeps_the_chain(ckpt, monkeypatch):
    n = _count(monkeypatch, fp16=False)
    HW._run(ckpt, monkeypatch, passes=1)
    assert n["read_rms"] == n["read_rms2"] == n["norm"] == 0, n              # fp16 results: the chain, as before
    assert n["wide_write"] >= 1 and n["wide_write"] < 2 * len(M.__dict__), n  # the fp32 updates of the feed-forward halves had the kernel already


def _emulate(monkeypatch, wrong=False):
    """The kernels' contract in torch (the check runs without a card here)."""
    def rms(r, w, eps, dt):
        r = r.to(dt).float()
        return (r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + (1.0 if wrong else eps)) * w.float()).to(dt)

    def read_rms(x, coef, w, eps, dt):
        return rms(x.float() * coef[0] if x.dim() == 2 else torch.einsum("s,tsd->td", coef, x.float()), w, eps, dt)

    monkeypatch.setattr(WR, "read_rms", read_rms)
    monkeypatch.setattr(WR, "read_rms2", lambda x, ca, wa, cb, wb, eps, dt: (read_rms(x, ca, wa, eps, dt), read_rms(x, cb, wb, eps, dt)))

    def wide_write(x, u, ret, wr, out=None):
        y = (x.float() * ret[None, :, None] + u.float()[:, None, :] * wr[None, :, None]).to(x.dtype)
        return y if out is None else out.copy_(y)

    monkeypatch.setattr(WR, "wide_write", wide_write)
    monkeypatch.setattr(M, "GLUE_FUSED", True)
    monkeypatch.setattr(M, "GLUE_FP16", True)


def test_the_starts_check_passes_and_a_wrong_kernel_puts_the_chain_back(monkeypatch):
    said = []
    _emulate(monkeypatch)
    line = B.glue_fp16_check("cpu", d=128, log=said.append)
    assert " kernels OK on cpu" in line and said == [line] and M.GLUE_FP16 is True
    _emulate(monkeypatch, wrong=True)
    line = B.glue_fp16_check("cpu", d=128, log=said.append)
    assert "FALLBACK to the torch chain" in line and "read: off by" in line and M.GLUE_FP16 is False, line
    monkeypatch.setattr(WR, "read_rms2", lambda *a: (_ for _ in ()).throw(RuntimeError("no such target")))
    monkeypatch.setattr(M, "GLUE_FP16", True)
    assert "FALLBACK" in B.glue_fp16_check("cpu", d=128) and M.GLUE_FP16 is False        # a failing build never stops the group
    assert "switched off" in B.glue_fp16_check("cpu", d=128)
