# SPDX-License-Identifier: Apache-2.0
"""The gated DeltaProduct's inputs of a PROMPT slice made ready in one pass over the rows -- the causal 4-tap convolution, SiLU
and (q, k) the L2 norm of each head's 128 values, one kernel, in Triton (the V100 prefill group's process has Triton and no compiler of its own).

Why. The group ran the model's written-out torch chain in steps of 1024 rows (four float32 [rows, 16 896] temporaries, thirteen launches) and a
torch L2 norm behind it: 39.4 + 8.1 of a GDP + MoE block's 239 ms at 19 624 rows (profile 22.12.), where the bytes are worth ~3 ms.

The form is Basalt's (v0.10.0, MIT, Copyright (c) 2026 Jesus Gulfo): src/models/mistral5/kernels/ops.cu:293-357 gdp_conv_prep_rows_kernel, which
the 5090's prompt path runs as C++ (jit_kernel/csrc/mamba/gdp_prompt_basalt.cuh). A program takes one 128-column vector of ROWS consecutive rows, the
taps sliding in registers: a row is loaded once (three rows more a program), the vector's norm closes in the same registers. As there, nothing is
rounded between the SiLU and the norm (the torch chain rounded to the activation dtype); the terms' order and eps are the chain's.
"""
import torch
import triton
import triton.language as tl

__all__ = ["conv_prep", "conv_prep_ref", "gate_norm", "gate_norm_ref", "GDP_TAPS"]

GDP_TAPS = 4
#: columns a program without a norm (with one: a vector's width, the DeltaProduct's 128 keys)
COLS = 128
#: rows a program walks (three more are loaded for the window before them)
ROWS = 32


@triton.jit
def _conv_prep_kernel(raw, tail, taps, out, N, C: tl.constexpr, TS: tl.constexpr, BK: tl.constexpr, R: tl.constexpr, NORM: tl.constexpr):
    """raw [N, C], tail [3, TS >= C] (the rows before row 0), taps float32 [C, 4] -> out float32 [N, C]."""
    rb, vec = tl.program_id(0), tl.program_id(1)
    cols = (vec * BK + tl.arange(0, BK)).to(tl.int64)
    m = cols < C
    first = (rb * R).to(tl.int64)
    w0 = tl.load(taps + cols * 4, mask=m, other=0)
    w1 = tl.load(taps + cols * 4 + 1, mask=m, other=0)
    w2 = tl.load(taps + cols * 4 + 2, mask=m, other=0)
    w3 = tl.load(taps + cols * 4 + 3, mask=m, other=0)
    if rb == 0:
        x0 = tl.load(tail + cols, mask=m, other=0).to(tl.float32)
        x1 = tl.load(tail + TS + cols, mask=m, other=0).to(tl.float32)
        x2 = tl.load(tail + 2 * TS + cols, mask=m, other=0).to(tl.float32)
    else:
        x0 = tl.load(raw + (first - 3) * C + cols, mask=m, other=0).to(tl.float32)
        x1 = tl.load(raw + (first - 2) * C + cols, mask=m, other=0).to(tl.float32)
        x2 = tl.load(raw + (first - 1) * C + cols, mask=m, other=0).to(tl.float32)
    for j in range(0, R):
        row = first + j
        here = m & (row < N)
        x3 = tl.load(raw + row * C + cols, mask=here, other=0).to(tl.float32)
        acc = x0 * w0
        acc = acc + x1 * w1
        acc = acc + x2 * w2
        acc = acc + x3 * w3
        y = acc * tl.sigmoid(acc)
        if NORM:
            y = y * tl.rsqrt(tl.sum(y * y) + 1e-6)
        tl.store(out + row * C + cols, y, mask=here)
        x0 = x1
        x1 = x2
        x2 = x3


def _check(raw: torch.Tensor, tail: torch.Tensor, taps: torch.Tensor, vec: int) -> None:
    n, c = int(raw.shape[0]), int(raw.shape[1])
    if not (raw.dim() == 2 and raw.is_contiguous() and tuple(tail.shape) == (GDP_TAPS - 1, c) and tail.stride(1) == 1 and tail.stride(0) >= c
            and tuple(taps.shape) == (c, GDP_TAPS) and taps.dtype == torch.float32 and taps.is_contiguous()
            and (vec == 0 or (vec > 0 and vec & (vec - 1) == 0 and c % vec == 0))):
        raise ValueError(f"conv_prep: raw {tuple(raw.shape)} contiguous={raw.is_contiguous()}, tail {tuple(tail.shape)} strides {tuple(tail.stride())}, "
                         f"taps {tuple(taps.shape)} {taps.dtype}, vec {vec}: wants raw [N, C], tail [3, C] row-major, taps float32 [C, 4], vec 0 or a "
                         f"power of two dividing C")


def conv_prep(raw: torch.Tensor, tail: torch.Tensor, taps: torch.Tensor, vec: int = 0) -> torch.Tensor:
    """raw [N, C] (any float dtype) after the rows ``tail`` [3, C] (a column slice of a wider window: its row stride may be larger) -> float32
    [N, C]: SiLU of the causal 4-tap convolution, with ``vec`` > 0 every ``vec`` consecutive columns L2-normed (eps 1e-6 inside the root)."""
    vec = int(vec)
    _check(raw, tail, taps, vec)
    n, c = int(raw.shape[0]), int(raw.shape[1])
    out = torch.empty(n, c, dtype=torch.float32, device=raw.device)
    if n:
        bk = vec or COLS
        _conv_prep_kernel[((n + ROWS - 1) // ROWS, (c + bk - 1) // bk)](raw, tail, taps, out, n, C=c, TS=int(tail.stride(0)), BK=bk, R=ROWS,
                                                                        NORM=vec > 0, num_warps=4)
    return out


def gate_norm(o: torch.Tensor, gate: torch.Tensor, o_norm: torch.Tensor, eps: float, heads: int, out_dtype: torch.dtype) -> torch.Tensor:
    """o float32 [N, heads * V] (the scan's output), gate [N, heads * V], o_norm [heads * V] -> ``o * silu(gate)``, each head RMS-normed, times the
    output scale, in ``out_dtype``: the decode step's own output kernel (``gdp_step._gdp_out_kernel``) over the rows of a prompt."""
    from flliper.kernels.ops.mamba.gdp_step import _gdp_out_kernel

    n, hv = int(o.shape[0]), int(o.shape[1])
    v = hv // int(heads)
    if tuple(gate.shape) != (n, hv) or not (o.is_contiguous() and gate.is_contiguous()) or int(o_norm.numel()) != hv or v * int(heads) != hv:
        raise ValueError(f"gate_norm: o {tuple(o.shape)}, gate {tuple(gate.shape)}, o_norm {tuple(o_norm.shape)}, {heads} heads")
    y = torch.empty(n, hv, dtype=out_dtype, device=o.device)
    if n:
        _gdp_out_kernel[(n, int(heads))](o, gate, o_norm, y, float(eps), H=int(heads), V=v, LIN_STRIDE=hv, GATE_OFF=0,
                                         BV=triton.next_power_of_2(v), num_warps=1)
    return y


def gate_norm_ref(o: torch.Tensor, gate: torch.Tensor, o_norm: torch.Tensor, eps: float, heads: int, out_dtype: torch.dtype) -> torch.Tensor:
    """:func:`gate_norm` in torch (the reference; what runs off the card)."""
    n, hv = int(o.shape[0]), int(o.shape[1])
    y = (o.float() * torch.nn.functional.silu(gate.float())).reshape(n, int(heads), -1)
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return (y.reshape(n, hv) * o_norm.float()).to(out_dtype)


def conv_prep_ref(raw: torch.Tensor, tail: torch.Tensor, taps: torch.Tensor, vec: int = 0) -> torch.Tensor:
    """:func:`conv_prep` in torch (the reference; what runs off the card)."""
    vec = int(vec)
    _check(raw, tail, taps, vec)
    n, c = int(raw.shape[0]), int(raw.shape[1])
    seq = torch.cat((tail.float(), raw.float()), dim=0)
    acc = seq[0:n] * taps[:, 0]
    for j in range(1, GDP_TAPS):
        acc = acc + seq[j:j + n] * taps[:, j]
    y = torch.nn.functional.silu(acc)
    if vec:
        v = y.reshape(n, c // vec, vec)
        y = (v * torch.rsqrt(v.pow(2).sum(-1, keepdim=True) + 1e-6)).reshape(n, c)
    return y
