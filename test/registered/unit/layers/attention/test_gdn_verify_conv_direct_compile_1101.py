# SPDX-License-Identifier: Apache-2.0
"""formhp-gdnfuse-1101: the conv-update kernel with the WRITE_STATE constexpr compiles for sm_86 (RTX 3080) and sm_120 (RTX 5090) without a card.

An interpreter test (test_gdn_verify_conv_direct_1101.py) never meets the compiler's rules (a name bound inside a static ``if`` block is fine for
the interpreter and a NameError for the compiler -- formb164); this one compiles every launch the wrapper makes (``triton_compile_check``,
frontend through ptxas): the verify forms (write_state False / True, intermediate windows, strided output) and the decode form, kernel widths
3 / 4, bf16 and fp32, for cc 86 and 120. One file, plain pytest, never -n.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap

from flliper.srt.layers.attention.linear import verify_conv_direct as vcd
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=300, suite="base-a-test-cpu")

_PY = vcd.__file__.rsplit("/flliper/", 1)[0]

_COMPILE = textwrap.dedent(
    """
    import torch
    from flliper.srt.layers.attention.mamba import causal_conv1d_triton as cc
    from flliper.test import triton_compile_check as tcc
    out_rows = []
    with tcc.capture(cc, "_causal_conv1d_update_kernel") as rec:
        for dt in (torch.bfloat16, torch.float32):
            for width in (3, 4):
                for steps in (1, 8):
                    B, dim, pool = 2, 10240, 8
                    x = torch.empty(B, steps, dim, dtype=dt).transpose(1, 2)
                    w = torch.empty(dim, width, dtype=dt); bias = torch.empty(dim, dtype=dt)
                    st = torch.empty(pool, dim, width - 1, dtype=dt)
                    idx = torch.zeros(B, dtype=torch.int32)
                    inter = torch.empty(B, steps, dim, width - 1, dtype=dt)
                    o = torch.empty(B, steps, dim, dtype=dt).transpose(1, 2)
                    for ws in (False, True):
                        cc.causal_conv1d_update(x, st, w, bias, "silu", out=o, conv_state_indices=idx, intermediate_conv_window=inter,
                                                intermediate_state_indices=idx, write_state=ws)
                    cc.causal_conv1d_update(x, st, w, bias, "silu", conv_state_indices=idx)          # the decode form (default write_state)
    bad = []
    for cc_ in (86, 120):
        res = tcc.compile_all(rec, cc=cc_)
        bad += [str(cc_) + " " + k + " -> " + e for k, e in res if e is not None]
    print("RES", [len(rec), bad[:3]])
    """
)


def test_every_conv_update_variant_compiles_for_sm86_and_sm120():
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _COMPILE], env=env, capture_output=True, text=True, timeout=3600)
    out = [ln for ln in p.stdout.splitlines() if ln.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    n_launch, bad = ast.literal_eval(out[0][4:])
    assert n_launch == 2 * 2 * 2 * 3, n_launch
    assert bad == [], bad
