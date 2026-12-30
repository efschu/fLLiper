"""qwen-v100-1223: the sparse attention of a prompt's rows over the packed int8 K/V cells on the FP16 tensor cores, through Basalt's prompt kernel (MIT, after Infernix, Apache-2.0).

Every row attends to its own list of cells. The CUDA source is ``csrc/attention/qsa_prompt_rows.cuh`` (origin, adaptations and notices in its head); same contract as
``layers/attention/qsa/sparse_attn.sparse_attn_rows_triton`` over ``formhp_kvint8`` cells.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HEAD_DIM = 256
MAX_ROWS = 65535          # rows a launch (a grid's x)


def blocks(heads: int, kv_heads: int) -> int:
    """Blocks that share out the query heads of a K/V head: a block multiplies 9 .. 16 of them (one 16-row product). 0 = these do not divide so."""
    each = int(heads) // int(kv_heads) if int(kv_heads) > 0 and int(heads) % int(kv_heads) == 0 else 0
    return next((n for n in (1, 2, 4) if each % n == 0 and 8 < each // n <= 16), 0)


@cache_once_per_arch
def _jit_qsa_prompt_rows_module(heads: int, kv_heads: int) -> Module:
    n = blocks(heads, kv_heads)
    return load_jit(
        "qsa_prompt_rows", str(int(heads)), str(int(kv_heads)),
        cuda_files=["attention/qsa_prompt_rows.cuh"],
        cuda_wrappers=[("qsa_prompt_rows", "qsa_prompt_rows")],
        extra_cuda_cflags=[f"-DQPR_G={int(heads) // int(kv_heads) // n}", f"-DQPR_KV={int(kv_heads)}"] + ([f"-DQPR_SPLIT={n}"] if n > 1 else []),
    )


def unfit(device: torch.device, heads: int, kv_heads: int, head_dim: int, row_bytes: int) -> Optional[str]:
    """Why the kernel cannot serve this attention on ``device`` (None = it can)."""
    if device.type != "cuda":
        return f"device {device} (CUDA only)"
    if int(head_dim) != HEAD_DIM or not blocks(heads, kv_heads):
        return f"{heads} heads over {kv_heads} of {head_dim} (9 .. 16 query heads a K/V head, or two or four times as many, of {HEAD_DIM})"
    if int(row_bytes) % 16 or int(row_bytes) < int(kv_heads) * (HEAD_DIM + 8):
        return f"cells of {row_bytes} bytes"
    major, _minor = torch.cuda.get_device_capability(device)
    if major < 8:
        return f"compute capability {major}.x (cp.async needs 8.0+)"
    return None


def prompt_rows(q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor, row_bytes: int, kv_heads: int, rows: torch.Tensor, scale: float,
                row_counts: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """(out [n, heads, 256] bf16, lse [n, heads] fp32): each row's softmax attention over the cells ``rows`` [n, cap] int32 names (-1: none), or their first ``row_counts``."""
    n, heads = int(q.shape[0]), int(q.shape[1])
    out = torch.empty_like(q)
    lse = torch.empty((n, heads), dtype=torch.float32, device=q.device)
    mod = _jit_qsa_prompt_rows_module(heads, int(kv_heads))
    for a in range(0, n, MAX_ROWS):
        s = slice(a, min(n, a + MAX_ROWS))
        mod.qsa_prompt_rows(q[s], k_pool, v_pool, int(row_bytes), rows[s], row_counts[s] if row_counts is not None else rows[s], row_counts is not None, float(scale), out[s], lse[s])
    return out, lse


# ------------------------------------------------------------------------------------------------------------- the same arithmetic in torch
def cells(pool: torch.Tensor, row_bytes: int, kv_heads: int, dt: torch.dtype = torch.float64) -> torch.Tensor:
    """[cells, kv_heads, 256] values of packed cells: code x scale of its 64."""
    p = pool.reshape(-1, int(row_bytes))
    n = int(p.shape[0])
    codes = p[:, :kv_heads * HEAD_DIM].contiguous().view(torch.int8).reshape(n, kv_heads, 4, 64).to(dt)
    scales = p[:, kv_heads * HEAD_DIM:kv_heads * (HEAD_DIM + 8)].contiguous().view(torch.float16).reshape(n, kv_heads, 4, 1).to(dt)
    return (codes * scales).reshape(n, kv_heads, HEAD_DIM)


def reference(q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor, row_bytes: int, kv_heads: int, rows: torch.Tensor, scale: float,
              row_counts: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP64: (out bf16, lse fp32, what an output value's rounding errors are relative to: the sum of |p v| over its cells, and 2^-18 |v| of each beside it -- the kernel holds p in FP16, whose last
    place is 2^-24 however small p is, and a contract of 2^-6 of this sum then grants exactly that)."""
    outs, lses, terms = [], [], []
    g = int(q.shape[1]) // int(kv_heads)
    for i in range(int(q.shape[0])):
        r = rows[i] if row_counts is None else rows[i, :int(row_counts[i])]
        r = r[r >= 0].long()
        if not r.numel():
            outs.append(torch.zeros_like(q[i], dtype=torch.float64))
            lses.append(torch.full((int(q.shape[1]),), -float("inf"), dtype=torch.float64, device=q.device))
            terms.append(torch.zeros_like(outs[-1]))
            continue
        k, v = cells(k_pool.reshape(-1, int(row_bytes))[r], row_bytes, kv_heads), cells(v_pool.reshape(-1, int(row_bytes))[r], row_bytes, kv_heads)
        s = torch.einsum("hgd,chd->hgc", q[i].double().reshape(kv_heads, g, HEAD_DIM), k) * float(scale)
        p = torch.softmax(s, -1)
        outs.append(torch.einsum("hgc,chd->hgd", p, v).reshape(-1, HEAD_DIM))
        terms.append(torch.einsum("hgc,chd->hgd", p + 2.0 ** -18, v.abs()).reshape(-1, HEAD_DIM))
        lses.append(torch.logsumexp(s, -1).reshape(-1))
    return torch.stack(outs).to(q.dtype), torch.stack(lses).float(), torch.stack(terms).float()
