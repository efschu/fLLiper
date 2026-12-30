# SPDX-License-Identifier: Apache-2.0
"""FORMHP-GDN-WIDE (nemochonk-1224): a verify window of MANY rows of one request on the GDN layers (speculative/formhp_wide_round: 64 rows), token by token instead of as one block.

WHY. The ring's verify kernel (gdn_replayssm_spec_decode) is made for a drafter's window: it builds the window's rows x rows matrices, inverts one of them and takes their columns out one by one, each a sum over
the whole tile across the program's warps. Its work grows with the square of the window: 29 us a layer at 8 rows, 195 us at 64 (probe on the 5090, 23.12.) -- 7 of ~36 ms of a round on the Qwen's 36
layers --, its two unrolled loops cost the compiler 80 s, and with the shape of the narrow window it asks for more shared memory than the card gives a program.

WHAT. The recurrence itself, as it is defined: per row the state decays, the delta of the value against it is taken, scaled by beta and added, the query reads it. The tile is Basalt's (a warp per value row of
the state, eight a program: the form ``kernels/ops/mamba/gdp_step`` has for the 95B's mixer): nothing crosses a warp. The records the commit folds -- delta and key as bf16 with their rest, the decay -- are
the same ones at the same places, the committed state is only read. The conv in front is gdp_step's (one token a program); it leaves the windows where the pool keeps them overlapped. The gated norm behind it
is the model's own node.

Assumes what holds at every verify on this line: the ring is empty (the commit folds every window, the metadata re-states the cursors). ``FLLIPER_FORMHP_GDN_WIDE=0`` = the ring's kernel for such windows, too.

Fremdprojekte: Basalt ``gdp_scan_kernel`` (MIT, src/models/mistral5/kernels/ops.cu: the tile), FLA / vLLM ReplaySSM (MIT: the records); the arithmetic is the reference's (gdn_replayssm_exact_fold_kernel)."""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

ENV, FROM_ROWS, TILE = "FLLIPER_FORMHP_GDN_WIDE", 17, 8
_SAID: list = []


@triton.jit
def _gdn_wide_kernel(mixed, a, b, a_log, dt_bias, h0, o, d_hi, d_lo, k_hi, k_lo, g_out, slots, rows, base, scale,
                     stride_a, stride_b, stride_state, stride_d, stride_dl, stride_k, stride_kl, stride_g,
                     H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr, W: tl.constexpr, L: tl.constexpr, C: tl.constexpr, BV: tl.constexpr, REST: tl.constexpr):
    i_v, i_n = tl.program_id(0), tl.program_id(1)
    i_b, i_hv = (i_n // HV).to(tl.int64), (i_n % HV).to(tl.int64)
    i_h = i_hv // (HV // H)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_v = o_v < V
    slot = tl.load(slots + i_b).to(tl.int64)
    p_o = o + (i_b * W * HV + i_hv) * V + o_v
    if slot < 0:                                               # a padded request: its rows are nobody's
        for j in range(0, W):
            tl.store(p_o + j * (HV * V), 0.0, mask=mask_v)
        return
    row = tl.load(rows + i_b).to(tl.int64)
    at = tl.load(base + row).to(tl.int64)
    decay_log, bias = tl.load(a_log + i_hv).to(tl.float32), tl.load(dt_bias + i_hv).to(tl.float32)
    b_h = tl.load(h0 + slot * stride_state + (i_hv * V + o_v[:, None]) * K + o_k[None, :], mask=mask_v[:, None], other=0.0).to(tl.float32)
    p_d, p_dl = d_hi + row * stride_d + i_hv * L * V + o_v, d_lo + row * stride_dl + i_hv * L * V + o_v
    p_k, p_kl = k_hi + row * stride_k + i_h * L * K + o_k, k_lo + row * stride_kl + i_h * L * K + o_k
    p_g = g_out + row * stride_g + i_hv * L
    first = i_v == 0
    key_is_mine = first & (i_hv == i_h * (HV // H))
    for j in range(0, W):
        t = i_b * W + j
        x = tl.load(a + t * stride_a + i_hv).to(tl.float32) + bias
        g = -tl.exp(decay_log) * tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        beta = 1.0 / (1.0 + tl.exp(-tl.load(b + t * stride_b + i_hv).to(tl.float32)))
        b_q = tl.load(mixed + t * C + i_h * K + o_k).to(tl.float32)
        b_q = b_q * (scale / tl.sqrt(tl.sum(b_q * b_q) + 1e-6))
        b_k = tl.load(mixed + t * C + (H + i_h) * K + o_k).to(tl.float32)
        b_k = b_k * (1.0 / tl.sqrt(tl.sum(b_k * b_k) + 1e-6))
        b_v = tl.load(mixed + t * C + 2 * H * K + i_hv * V + o_v, mask=mask_v, other=0.0).to(tl.float32)
        b_h = b_h * tl.exp(g)
        b_v = (b_v - tl.sum(b_h * b_k[None, :], 1)) * beta
        b_h = b_h + b_v[:, None] * b_k[None, :]
        tl.store(p_o + j * (HV * V), tl.sum(b_h * b_q[None, :], 1).to(o.dtype.element_ty), mask=mask_v)
        s = (at + j) & (L - 1)
        hi = b_v.to(d_hi.dtype.element_ty)
        tl.store(p_d + s * V, hi, mask=mask_v)
        khi = b_k.to(k_hi.dtype.element_ty)
        tl.store(p_k + s * K, khi, mask=key_is_mine)
        if REST:
            tl.store(p_dl + s * V, (b_v - hi.to(tl.float32)).to(d_lo.dtype.element_ty), mask=mask_v)
            tl.store(p_kl + s * K, (b_k - khi.to(tl.float32)).to(k_lo.dtype.element_ty), mask=key_is_mine)
        tl.store(p_g + s, g, mask=first)


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def fits(layer: Any, x: torch.Tensor, conv_states: torch.Tensor, cache: Any, phys: Optional[torch.Tensor], w: int) -> bool:
    """A long window, on shapes and layouts these two kernels read; everything else goes to the ring's kernel as before."""
    from flliper.kernels.ops.mamba.gdp_step import GDP_TAPS

    if int(w) < FROM_ROWS or not on() or not (x.is_cuda or os.environ.get("TRITON_INTERPRET", "0") == "1"):
        return False
    H, K, HV, V = int(layer.num_k_heads), int(layer.head_k_dim), int(layer.num_v_heads), int(layer.head_v_dim)
    C, L = 2 * H * K + HV * V, int(cache.replayssm_d.shape[-2])
    rest = cache.replayssm_rawv is not None and cache.replayssm_rawk is not None
    return (K == triton.next_power_of_2(K) and HV % H == 0 and x.dim() == 2 and int(x.shape[1]) == C and x.stride(1) == 1 and int(x.shape[0]) % int(w) == 0
            and layer.bias is None and layer.activation in (True, "silu", "swish") and tuple(layer.conv_weights.shape) == (C, GDP_TAPS) and layer.conv_weights.is_contiguous()
            and tuple(conv_states.shape[1:]) == (C, GDP_TAPS - 1) and tuple(conv_states.stride()[1:]) == (GDP_TAPS - 1, 1) and cache.temporal.stride(-1) == 1 and cache.temporal.stride(-2) == K
            and phys is not None and phys.dim() == 3 and int(phys.shape[1]) == C and int(phys.shape[2]) >= int(w) + GDP_TAPS - 2 and phys.stride(2) == 1 and phys.stride(1) == int(phys.shape[2])
            and L >= int(w) and L & (L - 1) == 0 and (rest or x.dtype == torch.float32) and x.dtype == conv_states.dtype == layer.conv_weights.dtype)


def run(layer: Any, x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, conv_states: torch.Tensor, cache: Any, phys: Optional[torch.Tensor], places: torch.Tensor, slots: torch.Tensor, rows: torch.Tensor,
        base: torch.Tensor, w: int) -> Optional[torch.Tensor]:
    """``x`` [requests x w, 2 H K + HV V] the rows in front of the conv, ``a`` / ``b`` [.., HV] their gates; ``slots`` / ``rows`` / ``places`` the requests' state slots, ring rows and places in the round (whose
    conv windows ``phys`` holds). -> [requests x w, HV, V] in front of the norm; None = not such a window."""
    HV = int(layer.num_v_heads)
    if not fits(layer, x, conv_states, cache, phys, w) or int(a.shape[-1]) != HV or a.stride(-1) != 1 or b.stride(-1) != 1:
        if int(w) >= FROM_ROWS and on() and not _SAID and x.is_cuda:         # (right either way, and slower: nobody would see it otherwise)
            _SAID.append(True)
            logger.warning("a window of %d rows of one request goes through the ring's kernel, these do not read its shapes: rows %s, conv %s / %s, window %s / %s, state %s / %s (said once)", int(w), tuple(x.shape),
                           tuple(conv_states.shape), tuple(conv_states.stride()), None if phys is None else tuple(phys.shape), None if phys is None else tuple(phys.stride()), tuple(cache.temporal.shape),
                           tuple(cache.temporal.stride()))
        return None
    a, b = a.reshape(-1, HV), b.reshape(-1, HV)                # (the model hands them over with or without a batch dimension; views, the row stride stays)
    from flliper.kernels.ops.mamba.gdp_step import _gdp_conv_tok_kernel

    H, K, HV, V = int(layer.num_k_heads), int(layer.head_k_dim), int(layer.num_v_heads), int(layer.head_v_dim)
    T, C, w = int(x.shape[0]), int(x.shape[1]), int(w)
    n = T // w
    mixed = torch.empty((T, C), dtype=x.dtype, device=x.device)
    out = torch.empty((T, HV, V), dtype=x.dtype, device=x.device)
    bc = 256
    _gdp_conv_tok_kernel[(triton.cdiv(C, bc), n, w)](x, layer.conv_weights, conv_states, mixed, slots, phys, places, places, C=C, RAW_STRIDE=x.stride(0), W=w, BC=bc, CS=3, TS=1, IWIN=int(phys.shape[2]),
                                                          SLOT=conv_states.stride(0), ROW=phys.stride(0), num_warps=1)
    d, k, g = cache.replayssm_d, cache.replayssm_k, cache.replayssm_g
    rest = cache.replayssm_rawv is not None
    dl, kl = (cache.replayssm_rawv, cache.replayssm_rawk) if rest else (d, k)
    bv = min(triton.next_power_of_2(V), TILE)
    _gdn_wide_kernel[(triton.cdiv(V, bv), n * HV)](
        mixed, a, b, layer.A_log, layer.dt_bias, cache.temporal, out, d, dl, k, kl, g, slots, rows, base, float(K) ** -0.5, a.stride(0), b.stride(0), cache.temporal.stride(0), d.stride(0), dl.stride(0),
        k.stride(0), kl.stride(0), g.stride(0), H=H, HV=HV, K=K, V=V, W=w, L=int(d.shape[-2]), C=C, BV=bv, REST=rest, num_warps=bv)
    return out
