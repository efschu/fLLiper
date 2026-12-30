"""formhp-attnsel-1029, ON THE CARD (skipped without CUDA; runs in a GPU window, sm_120 for the xqa parts): the same
Q/K/V through each phase's kernel, bf16 query, fp8 e4m3 pool, NF geometry (24 q heads, 2 kv heads, head dim 256, top-k 2051).

Prints one ``QSA-PHASE-GPU`` line per comparison (max_abs / mean_abs / bit_equal) and asserts what the switch promises:
  * rows kernel, PINNED config: a query row has the same bits alone, in an 8-row verify call and in a 4096-row prefill call;
  * prefix-free prefill kernel vs rows kernel at the same config on the same bf16 K/V: bit-equal (the kernels are
    interchangeable; today's difference is the chunk's bf16 K/V vs the pool's fp8);
  * xqa (FlashInfer trtllm decode, fp8 pack) with XQA_NB_SUB_SEQ pinned: a row's bits do not depend on the call's row
    count (8 verify rows vs the same rows inside a 48-row slice);
  * xqa vs rows: reported, not asserted equal (xqa scales the fp32 QK^T, the Triton kernels round q*scale*log2e to bf16).
"""

from flliper.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b", runner_config="1-gpu-small")

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU window")

Hq, Hkv, D, K = 24, 2, 256, 2051


def _line(name, a, b):
    d = (a.float() - b.float()).abs()
    eq = bool(torch.equal(a, b))
    print(f"QSA-PHASE-GPU {name} max_abs={float(d.max()):.4g} mean_abs={float(d.mean()):.4g} bit_equal={eq}")
    return eq


def _inputs(rows, ctx=8192, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(rows, Hq, D, device="cuda", generator=g).bfloat16()
    k = (torch.randn(ctx, Hkv, D, device="cuda", generator=g) * 2).to(torch.float8_e4m3fn)
    v = (torch.randn(ctx, Hkv, D, device="cuda", generator=g) * 2).to(torch.float8_e4m3fn)
    pos = ctx - rows + torch.arange(rows, device="cuda")
    idx = torch.full((rows, K), -1, dtype=torch.int32, device="cuda")
    for r in range(rows):
        n = min(int(pos[r]) + 1, K)
        idx[r, :n] = torch.randperm(int(pos[r]) + 1, device="cuda", generator=g)[:n].sort().values.to(torch.int32)
    return q, k, v, idx


def test_rows_pinned_is_batch_invariant_on_the_card():
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    q, k, v, idx = _inputs(4096)
    sa.pin_rows_config(sa._get_rows_config(1 << 62))
    try:
        big, _ = sa.sparse_attn_rows_triton(q, k, v, idx, D**-0.5)
        small, _ = sa.sparse_attn_rows_triton(q[-8:].contiguous(), k, v, idx[-8:].contiguous(), D**-0.5)
        one, _ = sa.sparse_attn_rows_triton(q[-1:].contiguous(), k, v, idx[-1:].contiguous(), D**-0.5)
    finally:
        sa.pin_rows_config(None)
    assert _line("rows-pinned 8-of-4096 vs 8", big[-8:], small)
    assert _line("rows-pinned 1-of-4096 vs 1", big[-1:], one)
    small_t, _ = sa.sparse_attn_rows_triton(q[-8:].contiguous(), k, v, idx[-8:].contiguous(), D**-0.5)
    _line("rows-TABLE 8-of-4096 vs 8 (today)", big[-8:], small_t)


def test_prefill_kernel_equals_rows_kernel_on_the_same_bf16_kv():
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    n = 4096
    g = torch.Generator(device="cuda").manual_seed(1)
    q = torch.randn(n, Hq, D, device="cuda", generator=g).bfloat16()
    kb = torch.randn(n, Hkv, D, device="cuda", generator=g).bfloat16()
    vb = torch.randn(n, Hkv, D, device="cuda", generator=g).bfloat16()
    idx = torch.full((n, K), -1, dtype=torch.int32, device="cuda")
    for r in range(n):
        lo = max(0, r - K + 1)
        idx[r, : r + 1 - lo] = torch.arange(lo, r + 1, device="cuda", dtype=torch.int32)
    cfg = sa._get_rows_config(1 << 62)
    old = sa._get_prefill_config
    sa._get_prefill_config = lambda total_q: cfg
    sa.pin_rows_config(cfg)
    try:
        pre = sa.sparse_gqa_fwd_interface_triton(q, kb, vb, n, idx, torch.tensor([0, n], dtype=torch.int32, device="cuda"), D**-0.5)
        rows_b, _ = sa.sparse_attn_rows_triton(q, kb, vb, idx, D**-0.5)
        rows_8, _ = sa.sparse_attn_rows_triton(q, kb.to(torch.float8_e4m3fn), vb.to(torch.float8_e4m3fn), idx, D**-0.5)
    finally:
        sa._get_prefill_config = old
        sa.pin_rows_config(None)
    assert _line("prefill-kernel vs rows (same bf16 KV, same cfg)", pre, rows_b)
    _line("prefill-kernel bf16 KV vs rows fp8 pool (today's first chunk vs decode)", pre, rows_8)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12, reason="xqa on sm120")
def test_xqa_with_pinned_split_is_row_count_invariant_and_vs_rows():
    from flliper.srt.layers.attention import qwen_sparse_attn_backend as qb
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    dec = qb._resolve_trtllm_sparse_decode()
    if dec is None:
        pytest.skip("no flashinfer trtllm decode")
    q, k, v, idx = _inputs(48)
    rows = q.shape[0]
    r2t = torch.arange(k.shape[0], dtype=torch.int32, device="cuda").repeat(rows, 1)
    seq = torch.full((rows,), k.shape[0], dtype=torch.int32, device="cuda")
    page = 64
    stride = ((K + page - 1) // page) * page
    ws = torch.zeros(128 << 20, dtype=torch.uint8, device="cuda")

    def run(lo, hi):
        n = hi - lo
        cu = torch.arange(n + 1, dtype=torch.int32, device="cuda") * stride
        bt = (torch.arange(n, dtype=torch.int32, device="cuda")[:, None] * (stride // page)
              + torch.arange(stride // page, dtype=torch.int32, device="cuda")[None, :]).contiguous()
        pk_ = torch.empty(n * stride, Hkv, D, dtype=torch.float8_e4m3fn, device="cuda")
        out = qb._trtllm_sparse_pack_decode(q[lo:hi].contiguous(), k, v, r2t, torch.arange(lo, hi, dtype=torch.int32, device="cuda"),
                                            idx[lo:hi].contiguous(), seq[lo:hi].contiguous(), torch.empty(n, dtype=torch.int32, device="cuda"),
                                            cu, bt, pk_, torch.empty_like(pk_), D**-0.5, page, stride, ws, dec)
        torch.cuda.synchronize()
        return out

    old = os.environ.get("XQA_NB_SUB_SEQ")
    try:
        os.environ.pop("XQA_NB_SUB_SEQ", None)
        h48, h8 = run(0, 48), run(40, 48)
        _line("xqa HEURISTIC split rows 40..47: in 48 vs alone (today)", h48[40:], h8)
        os.environ["XQA_NB_SUB_SEQ"] = "4"
        p48, p8 = run(0, 48), run(40, 48)
        assert _line("xqa PINNED split 4 rows 40..47: in 48 vs alone", p48[40:], p8)
    finally:
        if old is None:
            os.environ.pop("XQA_NB_SUB_SEQ", None)
        else:
            os.environ["XQA_NB_SUB_SEQ"] = old
    sa.pin_rows_config(sa._get_rows_config(1 << 62))
    try:
        rows_out, _ = sa.sparse_attn_rows_triton(q, k, v, idx, D**-0.5)
    finally:
        sa.pin_rows_config(None)
    _line("xqa vs rows (q rounding + tiling)", h48.reshape(rows_out.shape), rows_out)
