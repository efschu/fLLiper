# SPDX-License-Identifier: Apache-2.0
"""formhp-qsa-ckbound-1102: the two packed-K/V prefill kernels treat a top-k position >= the sequence length as no row.

230z5/230z6 (02.11.) died with Xid 13 on the 5090; all three GPU cores (gpucore.833/.717/.726)
fault in _sparse_gqa_chunk_prefill. With the streamed pool every prefix extend runs that kernel on a staging buffer of exactly
kv_len rows; the kernel masked only token >= 0, so a position >= kv_len read past the buffer. The rows path already masks
`logical < row_length` (_logical_to_physical_graph). Here K/V are a view of a larger buffer whose tail is loud: reading past
the end changes the output; with the bound the output equals the same call with those positions set to -1."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

import ast
import os
import subprocess
import sys
import textwrap

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "python"))

_MK = textwrap.dedent(
    """
    import torch
    from flliper.srt.layers.attention.qsa import sparse_attn as sa
    DT = torch.float16
    g = torch.Generator().manual_seed(7)
    n, Hq, Hkv, D, topk, scale = 24, 8, 2, 64, 16, 0.125
    def views():
        bk = torch.full((n + 64, Hkv, D), 40.0).to(DT); bv = torch.full((n + 64, Hkv, D), 30.0).to(DT)
        bk[:n] = torch.randn(n, Hkv, D, generator=g).to(DT); bv[:n] = torch.randn(n, Hkv, D, generator=g).to(DT)
        return bk[:n], bv[:n]
    k, v = views()
    q = torch.randn(n, Hq, D, generator=g).to(DT)
    clean = torch.full((n, topk), -1, dtype=torch.int32)
    for t in range(n):
        m = min(t + 1, topk)
        clean[t, :m] = torch.arange(t + 1 - m, t + 1, dtype=torch.int32)
    bad = clean.clone()
    for t in range(n):  # the free tail of every row names positions past the sequence (n .. n+topk)
        bad[t][bad[t] < 0] = torch.arange(n, n + int((bad[t] < 0).sum()), dtype=torch.int32)
    bad[n - 1, -1] = n + 5  # a full row too: one position past the end inside the visible count
    clean = torch.where(bad >= n, torch.full_like(bad, -1), bad)  # the reference: every position past the end = no row
    sa._get_prefill_config = lambda total_q: (16, 4, 2)
    sa._get_best_config = lambda total_q: (16, 4, 2)
    """
)


def _res(code: str):
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _MK + textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=900)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return ast.literal_eval(out[0][4:])


def test_chunk_prefill_ignores_positions_past_kv_len():
    r = _res("""
        cu_q = torch.tensor([0, n], dtype=torch.int32); cu_k = torch.tensor([0, n], dtype=torch.int32)
        kl = torch.tensor([n], dtype=torch.int32)
        ref = sa.sparse_gqa_fwd_interface_triton_ck(q, k, v, clean, cu_q, cu_k, kl, scale)
        out = sa.sparse_gqa_fwd_interface_triton_ck(q, k, v, bad, cu_q, cu_k, kl, scale)
        print("RES", [bool(torch.equal(ref, out)), bool(torch.isfinite(out.float()).all())])
    """)
    assert r == [True, True], r


def test_prefix_free_prefill_ignores_positions_past_the_sequence():
    r = _res("""
        cu = torch.tensor([0, n], dtype=torch.int32)
        ref = sa.sparse_gqa_fwd_interface_triton(q, k, v, n, clean, cu, scale)
        out = sa.sparse_gqa_fwd_interface_triton(q, k, v, n, bad, cu, scale)
        print("RES", [bool(torch.equal(ref, out)), bool(torch.isfinite(out.float()).all())])
    """)
    assert r == [True, True], r
