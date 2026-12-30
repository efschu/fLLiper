# SPDX-License-Identifier: Apache-2.0
"""formhp-densegemv-1101: every candidate tile the BF16 GEMV race can time compiles for sm_86 (RTX 3080) and sm_120 (RTX 5090) without a card.

The interpreter never meets the compiler's rules; this compiles (triton_compile_check, frontend through ptxas) the launches ``formhp_bf16_gemv.launch`` makes
for the dense shapes of the NF host (out_proj 2560 x 6144, in_proj / qkv, o_proj, shared experts, router) at both row buckets, with the candidate lists
for the 5090's 170 and the 3080's 68 SMs, bf16 operands as in production. One file, plain pytest, never -n.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap

from flliper.srt.layers.quantization import formhp_bf16_gemv as bg
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=900, suite="base-a-test-cpu")

_PY = bg.__file__.rsplit("/flliper/", 1)[0]

_COMPILE = textwrap.dedent(
    """
    import torch
    from flliper.srt.layers.quantization import formhp_bf16_gemv as bg
    from flliper.test import triton_compile_check as tcc
    shapes = ((2560, 6144), (12288, 2560), (2560, 4096), (8192, 2560), (256, 2560), (2560, 1024))
    seen = set()
    with tcc.capture(bg, "_bf16_gemv_kernel") as rec:
        for (n, k) in shapes:
            w = torch.empty(n, k, dtype=torch.bfloat16)
            for sm in (170, 68):
                for (maxr, bm, rows) in bg.BUCKETS:
                    for cfg in bg.candidates(n, k, bm, sm):
                        key = (cfg, k if cfg[3] == 1 else 0, n % cfg[1])
                        x = torch.empty(rows, k, dtype=torch.bfloat16)
                        out = torch.empty(rows, n, dtype=torch.bfloat16)
                        bufs = (torch.empty(cfg[3] * cfg[0] * n, dtype=torch.float32), torch.zeros(-(-n // cfg[1]), dtype=torch.int32)) if cfg[3] > 1 else (out, out)
                        bg.launch(x, w, out, cfg, bufs)
    bad = []
    for cc_ in (86, 120):
        res = tcc.compile_all(rec, cc=cc_)
        bad += [str(cc_) + " " + kk + " -> " + e for kk, e in res if e is not None]
    print("RES", [len(rec), bad[:3]])
    """
)


def test_every_candidate_tile_compiles_for_sm86_and_sm120():
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _COMPILE], env=env, capture_output=True, text=True, timeout=7200)
    out = [ln for ln in p.stdout.splitlines() if ln.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    n_launch, bad = ast.literal_eval(out[0][4:])
    assert n_launch >= 40, n_launch
    assert bad == [], bad
