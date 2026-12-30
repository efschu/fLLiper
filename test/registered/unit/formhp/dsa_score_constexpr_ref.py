# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (p9), TEST REFERENCE ONLY: the DSA index score kernel as it was up to p8 -- the row stride of ``out`` a
``tl.constexpr`` (``OUT_STRIDE=int(n_ctx)``), so every new context length is a new Triton kernel. Kept verbatim from
``kernels/ops/attention/dsa_index_score.py`` at e6028b07f5 (names suffixed) for two witnesses of
``test_formhp_ml5_onekernel_1219.py``: Triton's own cache key counts one kernel a length for it, and the run-time-stride
kernel gives its values bit for bit (Triton interpreter). Nothing of the runtime imports this."""
import torch
import triton
import triton.language as tl

_BN = 64          # keys a program
_HP = 16          # head columns of the tile product (tl.dot wants >= 16; the surplus heads are zero)


@triton.jit
def _dsa_score_kernel_constexpr_stride(q, w, keys, page, out, pos, n_ctx,
                      OUT_STRIDE: tl.constexpr, H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, BN: tl.constexpr,
                      MASK: tl.constexpr):
    i_n, i_t = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    offs_n = i_n * BN + tl.arange(0, BN).to(tl.int64)
    m_n = offs_n < n_ctx
    if MASK:
        # a tile wholly behind the row's position: nothing to load, nothing to multiply -- a captured pass scores the page table's
        # whole width (the context length) whatever the sequence holds, so its cost follows the sequence, not the width
        if i_n * BN > tl.load(pos + i_t).to(tl.int64):
            tl.store(out + i_t * OUT_STRIDE + offs_n, tl.full([BN], float("-inf"), tl.float32), mask=m_n)
            return
    slot = tl.load(page + offs_n, mask=m_n, other=0).to(tl.int64)
    offs_d = tl.arange(0, D).to(tl.int64)
    k = tl.load(keys + slot[:, None] * D + offs_d[None, :], mask=m_n[:, None], other=0.0)                 # [BN, D]
    offs_h = tl.arange(0, HP).to(tl.int64)
    m_h = offs_h < H
    qt = tl.load(q + (i_t * H + offs_h[None, :]) * D + offs_d[:, None], mask=m_h[None, :], other=0.0)     # [D, HP]
    s = tl.dot(k, qt, out_dtype=tl.float32)                                                               # [BN, HP]
    wv = tl.load(w + i_t * H + offs_h, mask=m_h, other=0.0)
    sc = tl.sum(tl.maximum(s, 0.0) * wv[None, :], axis=1)
    if MASK:                                                 # what lies behind the row's position never wins a top-k
        sc = tl.where(offs_n > tl.load(pos + i_t).to(tl.int64), float("-inf"), sc)
    tl.store(out + i_t * OUT_STRIDE + offs_n, sc, mask=m_n)


def dsa_index_scores_constexpr_stride(q: torch.Tensor, w: torch.Tensor, keys: torch.Tensor, page: torch.Tensor, n_ctx: int,
                     pos: torch.Tensor = None) -> torch.Tensor:
    """``q`` [T, H, D] (the index queries of T rows of one request), ``w`` float32 [T, H] (their head weights), ``keys`` [slots, D]
    (the pool's index buffer, the dtype of ``q``), ``page`` int32 [>= n_ctx] (position -> slot). -> float32 [T, n_ctx] scores.
    ``pos`` int32 [T] (each row's position): the scores behind it are -inf (for an exact ``topk``); without it they are the
    caller's to ignore (the fast top-k takes a length a row). Contiguous CUDA tensors."""
    t_n, h, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if q.dtype != keys.dtype or q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"dsa_index_scores: queries {q.dtype} and keys {keys.dtype} must both be bf16 (or fp16)")
    if h > _HP or d < 16 or int(keys.shape[1]) != d or w.dtype != torch.float32 or tuple(w.shape) != (t_n, h):
        raise ValueError(f"dsa_index_scores: q {tuple(q.shape)}, w {tuple(w.shape)} {w.dtype}, keys {tuple(keys.shape)} "
                         f"(at most {_HP} heads, keys of the queries' width, float32 weights)")
    if page.dtype != torch.int32 or int(page.shape[0]) < int(n_ctx):
        raise ValueError(f"dsa_index_scores: page {page.dtype} {tuple(page.shape)} for {n_ctx} positions (int32, one slot a position)")
    if pos is not None and (pos.dtype != torch.int32 or int(pos.shape[0]) != t_n):
        raise ValueError(f"dsa_index_scores: pos {pos.dtype} {tuple(pos.shape)} for {t_n} rows (int32, one position a row)")
    out = torch.empty(t_n, int(n_ctx), dtype=torch.float32, device=q.device)
    _dsa_score_kernel_constexpr_stride[(triton.cdiv(int(n_ctx), _BN), t_n)](
        q, w, keys, page, out, page if pos is None else pos, int(n_ctx), OUT_STRIDE=int(n_ctx), H=h, HP=_HP, D=d, BN=_BN,
        MASK=pos is not None, num_warps=4)
    return out
