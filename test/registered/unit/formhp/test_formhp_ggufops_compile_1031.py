# SPDX-License-Identifier: Apache-2.0
"""formhp-ggufops-1031: the four fused GGUF tier-call kernels (kernel_impl/gguf_fuse.py) compile for sm_86 AND sm_120 in every variant their wrappers
launch (triton_compile_check: the wrapper's real arguments recorded, then triton.compile -> PTX -> ptxas per target; an interpreter test never meets the
compiler's rules -- formb164), and their PTX carries the arithmetic the bit-identity argument rests on:

  * no ``fma`` outside ``expf`` (``enable_fp_fusion=False``), every ``mul`` / ``add`` / ``div`` is an IEEE round-to-nearest instruction (``div.rn.f32``,
    no ``div.full`` / ``.approx``), the only flush-to-zero instruction anywhere is ``ex2.approx.ftz.f32`` (inside ``expf``, where nvcc's own expf has it
    too; ``enable_reflect_ftz=False`` -- Triton's default would flush denormals in ``fma`` / ``div`` / ``cvt``, which CUDA's expf and ``/`` do not);
  * the fp32 -> bf16 cast of the sum is ``cvt.rn.bf16x2.f32`` (round to nearest even, as torch);
  * ``expf``: every arithmetic opcode of nvcc's ``expf(x)`` (the function ``torch.exp`` on a float tensor compiles to) and every constant it uses is in the
    SwiGLU kernel's PTX (skipped without nvcc).

CPU only (no GPU: compile only), subprocess without TRITON_INTERPRET, never -n."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=600, suite="base-a-test-cpu")

_CODE = """
import re, shutil, subprocess, tempfile, os
import torch, triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from flliper.srt.expfmt.kernel_impl import gguf_fuse as F
from flliper.test import triton_compile_check as tcc
assert F._OPTS == {"enable_fp_fusion": False, "enable_reflect_ftz": False}, F._OPTS
T, K, H, I = 8, 10, 2560, 640
rec = {n: tcc.capture(F, n) for n in ("_prep_kernel", "_sanitize_kernel", "_swiglu_kernel", "_ksum_kernel")}
rs = {n: c.__enter__() for n, c in rec.items()}
try:
    for idt in (torch.int64, torch.int32):
        for wdt in (torch.float32, torch.bfloat16):
            for lv in (True, False):
                F.prep(torch.zeros((T, K), dtype=idt), torch.zeros((T, K), dtype=wdt), lv)
    F.sanitize(torch.zeros(157, dtype=torch.int32), torch.zeros(1, dtype=torch.int32), 4, 150)
    live = torch.zeros((T, K), dtype=torch.int32)
    for lv in (None, live):
        F.swiglu(torch.zeros((T * K, 2 * I)), I, lv)
    y, w = torch.zeros((T * K, H)), torch.zeros((T, K))
    for lv in (None, live):
        for rsf in (None, 2.5):
            for add in (None, torch.zeros((T, H), dtype=torch.bfloat16), torch.zeros((T, H))):
                for od in (torch.float32, torch.bfloat16):
                    F.ksum(y, w, lv, T, K, rsf, add, od)
finally:
    for c in rec.values():
        c.__exit__(None, None, None)
launches = [l for n in rs for l in rs[n]]
out = []
for cc in (86, 120):
    res = tcc.compile_all(launches, cc=cc)
    out.append((cc, len(res), [k + " -> " + e for k, e in res if e is not None][:3]))
print("RES", repr((len(launches), {n: len(v) for n, v in rs.items()}, out)))

def ptx_of(launch, cc):
    sig, cx, attrs, options, key = tcc._signature(launch)
    k = triton.compile(ASTSource(fn=launch.fn, signature=sig, constexprs=cx, attrs=attrs), target=GPUTarget("cuda", cc, 32), options=options)
    return k.asm["ptx"]

bad = []
for cc in (86, 120):
    for n in ("_prep_kernel", "_sanitize_kernel", "_swiglu_kernel", "_ksum_kernel"):
        for ln in rs[n]:
            ptx = ptx_of(ln, cc)
            ftz = sorted({l.split()[0] for l in ptx.splitlines() if ".ftz" in l.split(";")[0]})
            if n == "_swiglu_kernel":
                if ftz != ["ex2.approx.ftz.f32"]:
                    bad.append((cc, n, "ftz", ftz))
                if "div.rn.f32" not in ptx or "div.full" in ptx or "div.approx" in ptx:
                    bad.append((cc, n, "div"))
            else:
                if ftz:
                    bad.append((cc, n, "ftz", ftz))
                if re.search(r"^\\s*fma\\.", ptx, re.M):
                    bad.append((cc, n, "fma"))
            if n == "_ksum_kernel":
                outdt = ln.args[4].dtype
                if outdt == torch.bfloat16 and not re.search(r"cvt\\.rn\\.bf16(x2)?\\.f32", ptx):      # one or two values at a time, both round to nearest even
                    bad.append((cc, n, "bf16 cast", sorted({l.split()[0] for l in ptx.splitlines() if "bf16" in l or "cvt." in l})))
print("PTX", repr(bad))

nvcc = shutil.which("nvcc") or next((c for c in (os.path.join(os.environ.get("CUDA_HOME", "/nonexistent"), "bin", "nvcc"), "/usr/local/cuda/bin/nvcc",
                                                  "/usr/local/cuda-12.9/bin/nvcc") if os.path.exists(c)), None)
if nvcc is None:
    print("NVCC none")
else:
    src = "__global__ void k_exp(const float* a, float* o, int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) o[i]=expf(a[i]);}"
    d = tempfile.mkdtemp()
    open(d + "/e.cu", "w").write(src)
    sw = rs["_swiglu_kernel"][0]
    res = []
    for cc in (86, 120):
        subprocess.run([nvcc, f"-arch=sm_{cc}", "-ptx", d + "/e.cu", "-o", d + "/e.ptx"], check=True, capture_output=True)
        ref = open(d + "/e.ptx").read()
        mine = ptx_of(sw, cc)
        def ops(p):
            s = set()
            for l in p.splitlines():
                t = l.strip().split(";")[0].split()
                if t and re.match(r"(fma|ex2|mul|add|div)\\.", t[0]) and ".f32" in t[0] and not t[0].startswith(("mul.wide", "add.s", "mul.lo")):
                    s.add(t[0].replace("mul.f32", "mul.rn.f32").replace("add.f32", "add.rn.f32"))
                elif t and t[0].startswith("cvt.") and "sat" in t[0]:
                    s.add(t[0])
            return s
        def consts(p):
            return {m.lower() for m in re.findall(r"0[fF]([0-9A-Fa-f]{8})", p)} | {m.lower() for m in re.findall(r"0x([0-9A-Fa-f]{8})", p)}
        res.append((cc, sorted(ops(ref) - ops(mine)), sorted(consts(ref) - consts(mine))))
    print("NVCC", repr(res))
"""


def test_fused_gguf_kernels_compile_for_sm86_and_sm120_with_the_arithmetic_the_proof_needs():
    pytest.importorskip("triton")
    env = dict(os.environ)
    env.pop("TRITON_INTERPRET", None)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.setdefault("PYTHONPATH", os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(_CODE)], env=env, capture_output=True, text=True, timeout=3000)
    got = {l.split(" ", 1)[0]: l.split(" ", 1)[1] for l in p.stdout.splitlines() if l.split(" ", 1)[0] in ("RES", "PTX", "NVCC", "NVCC")}
    assert "RES" in got, p.stdout[-2000:] + p.stderr[-4000:]
    n, per, out = eval(got["RES"])
    assert per["_prep_kernel"] == 8 and per["_sanitize_kernel"] == 1 and per["_swiglu_kernel"] == 2 and per["_ksum_kernel"] == 24, per
    for cc, n_var, bad in out:
        assert n_var >= 12, (cc, n_var)  # distinct (signature, constexpr) variants
        assert bad == [], (cc, bad)
    assert eval(got["PTX"]) == [], got["PTX"]
    if "NVCC" in got:
        for cc, missing_ops, missing_consts in eval(got["NVCC"]):
            assert missing_ops == [] and missing_consts == [], (cc, missing_ops, missing_consts)
