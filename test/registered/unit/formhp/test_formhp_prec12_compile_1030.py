# SPDX-License-Identifier: Apache-2.0
"""formhp-prec12-1030: the Triton kernels the two measurement kernels launch, compiled for the cards WITHOUT a GPU, plus the wave
conversion checked bit for bit under the interpreter.

* ``formhp_exp_measure.native_wave`` (the per-wave Marlin -> native scratch of w4a4_cutlass and w4a8_marlin) calls the layout
  conversion passes one by one (not the lru_cached ``_convert_matrix``); it must equal the torch reference ``marlin_to_native`` for
  a subset of experts, bit for bit (TRITON_INTERPRET=1, subprocess);
* every variant those passes launch at the Form B geometry (hidden 2560, inter 640; whole tier and a wave), and the int8 activation
  quantiser of the Marlin W4A8 wrapper (``per_token_quant_int8``, rows of 2560 and 640), compile with ``triton.compile`` for sm_120
  AND sm_86 (rule triton-kernel-compile-test-sm120: subprocess without TRITON_INTERPRET, CUDA_VISIBLE_DEVICES="").
The CUDA sources (vendored Marlin W4A8 moe + repack; flashinfer's sm_120 CUTLASS MoE) are compiled by
``devtools/formhp_expprec_bench_1030.py --prebuild-only`` in the image (nvcc 13), not here.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=600, suite="base-a-test-cpu")

_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "python")
_PY = os.path.abspath(_PY)

_INTERP = textwrap.dedent(
    """
    import torch
    from flliper.srt.layers.moe import formhp_exp_measure as M
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as L
    H, I, E = 128, 64, 5
    g = torch.Generator().manual_seed(4)
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), generator=g, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, H, I // 2), generator=g, dtype=torch.uint8)
    s13 = (torch.rand(E, 2 * I, H // 16, generator=g) * 2 + 0.05).to(torch.float8_e4m3fn)
    s2 = (torch.rand(E, H, I // 16, generator=g) * 2 + 0.05).to(torch.float8_e4m3fn)
    gs13, gs2 = torch.rand(E, generator=g) * 0.01 + 0.002, torch.rand(E, generator=g) * 0.01 + 0.002
    mb = L.native_to_marlin(L.native_block_from_checkpoint(w13, w2, s13, s2, gs13, gs2))
    bad = []
    for wave in ([3, 0], [4], [0, 1, 2, 3, 4]):
        got = M.native_wave(mb, wave)
        ref = L.marlin_to_native(mb, ids=wave, impl="ref")
        for f in ("w13", "w2", "s13", "s2", "gs13", "gs2"):
            a, b = getattr(got, f), getattr(ref, f)
            a = a.view(torch.uint8) if a.dtype == torch.float8_e4m3fn else a
            b = b.view(torch.uint8) if b.dtype == torch.float8_e4m3fn else b
            if a.shape != b.shape or not torch.equal(a, b):
                bad.append((tuple(wave), f))
    print("RES", bad)
    """
)

_COMPILE = textwrap.dedent(
    """
    import torch
    from flliper.srt.layers.moe import formhp_exp_measure as M
    from flliper.srt.layers.quantization import int8_kernel as q8
    from flliper.srt.layers.quantization import nvfp4_expert_layout_kernels as kx
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl
    from flliper.test import triton_compile_check as tcc
    H, I = 2560, 640
    with tcc.capture(kx, "_convert_weight_kernel") as rw, tcc.capture(kx, "_convert_scale_kernel") as rs:
        for E in (6, 160):
            mb = nl.MarlinExpertBlock(torch.zeros(E, H // 16, 4 * I, dtype=torch.int32), torch.zeros(E, I // 16, 2 * H, dtype=torch.int32),
                                      torch.zeros(E, H // 16, 2 * I, dtype=torch.uint8).view(torch.float8_e4m3fn),
                                      torch.zeros(E, I // 16, H, dtype=torch.uint8).view(torch.float8_e4m3fn),
                                      torch.ones(E, 1, dtype=torch.bfloat16), torch.ones(E, 1, dtype=torch.bfloat16))
            for wave in (list(range(min(E, 32))), [E - 1], list(range(E))):
                M.native_wave(mb, wave)
    with tcc.capture(q8, "_per_token_quant_int8") as rq:
        for n in (1, 37, 2048):
            for k in (H, I):
                q8.per_token_quant_int8(torch.zeros(n, k, dtype=torch.bfloat16))
    rec = rw + rs + rq
    res = []
    for cc in (120, 86):
        res += [(cc, k, e) for k, e in tcc.compile_all(rec, cc=cc)]
    print("RES", [len(rw), len(rs), len(rq), len(res), [f"{cc}:{k} -> {e}" for cc, k, e in res if e is not None][:4]])
    """
)


def _run(code: str, interp: bool) -> str:
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    if interp:
        env["TRITON_INTERPRET"] = "1"
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=1800)
    out = [ln for ln in p.stdout.splitlines() if ln.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


def test_native_wave_is_bit_exact_under_the_interpreter():
    assert ast.literal_eval(_run(_INTERP, True)) == []


def test_conversion_and_int8_quant_kernels_compile_for_sm120_and_sm86():
    nw, ns, nq, nres, bad = ast.literal_eval(_run(_COMPILE, False))
    assert nw == 12 and ns == 12 and nq == 6, (nw, ns, nq)   # 2 tiers x 3 waves x (w13, w2); 3 row counts x 2 widths
    assert nres >= 2 * 3 and bad == [], (nres, bad)
