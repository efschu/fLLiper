# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219: Mistral Large 5's wide-residual glue as two kernels -- the READ of a sublayer's input from the S residual streams
with the RMS norm that always follows it, and the WRITE of an update back into the streams.

Why. Measured 19.12.2026 (``karte/nc_graph.py``, the trunk's verify pass as a CUDA graph on the 5090): the RMS norms are 1161 and
the residual reads / writes 1340 of the pass's 6349 kernel launches (2.6 ms of 17.0): casts, an einsum, pow / mean / rsqrt and
three multiplies each time, with float32 temporaries of streams' size ([T, 3, 4096] float32 in a prefill chunk). Here a read + norm
is one launch a call, a write one, and nothing but the result is allocated.

The arithmetic is the torch path's (``models.mistral_large_5._rms`` / ``WideConnection``):
``read_rms``:  r = sum_s coef[s] x[t, s, :] in float32, ROUNDED to the output dtype (the reference rounds the read to the model dtype
               before the norm), then  y = r * rsqrt(mean(r^2) + eps) * weight, rounded to the output dtype;
``wide_write``: out[t, s, :] = x[t, s, :] * ret[s] + update[t, :] * wr[s] in float32, rounded to the streams' dtype.
One reduction instead of torch's mean kernel and possible FMA contraction: not bit-identical, measured against the torch path
(``karte/nc_gdpf.py``).
"""
import torch
import triton
import triton.language as tl

__all__ = ["read_rms", "wide_write", "write_read_rms", "read_rms2", "stream_step"]


@triton.jit
def _read_rms_kernel(x, coef, weight, out, eps, S: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BD).to(tl.int64)
    m = offs < D
    acc = tl.zeros([BD], dtype=tl.float32)
    for s in range(0, S):
        acc += tl.load(coef + s) * tl.load(x + (t * S + s) * D + offs, mask=m, other=0).to(tl.float32)
    r = acc.to(out.dtype.element_ty).to(tl.float32)
    y = r * tl.rsqrt(tl.sum(r * r) / D + eps) * tl.load(weight + offs, mask=m, other=0).to(tl.float32)
    tl.store(out + t * D + offs, y.to(out.dtype.element_ty), mask=m)


@triton.jit
def _wide_write_kernel(x, update, ret, wr, out, S: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
    t, s = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, BD).to(tl.int64)
    m = offs < D
    a = tl.load(x + (t * S + s) * D + offs, mask=m, other=0).to(tl.float32) * tl.load(ret + s)
    b = tl.load(update + t * D + offs, mask=m, other=0).to(tl.float32) * tl.load(wr + s)
    tl.store(out + (t * S + s) * D + offs, (a + b).to(out.dtype.element_ty), mask=m)


@triton.jit
def _write_read_rms_kernel(x, update, ret, wr, coef, weight, streams_out, out, eps, S: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
    """v100 p3 (d): ``_wide_write_kernel`` then ``_read_rms_kernel`` of the streams it wrote, in ONE program a token -- the same
    expressions in the same order (the write's ``x * ret + update * wr`` in float32 rounded to the streams' dtype; the read sums the
    ROUNDED streams), so the same bits as the two launches."""
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BD).to(tl.int64)
    m = offs < D
    acc = tl.zeros([BD], dtype=tl.float32)
    for s in range(0, S):
        a = tl.load(x + (t * S + s) * D + offs, mask=m, other=0).to(tl.float32) * tl.load(ret + s)
        b = tl.load(update + t * D + offs, mask=m, other=0).to(tl.float32) * tl.load(wr + s)
        ns = (a + b).to(streams_out.dtype.element_ty)
        tl.store(streams_out + (t * S + s) * D + offs, ns, mask=m)
        acc += tl.load(coef + s) * ns.to(tl.float32)
    r = acc.to(out.dtype.element_ty).to(tl.float32)
    y = r * tl.rsqrt(tl.sum(r * r) / D + eps) * tl.load(weight + offs, mask=m, other=0).to(tl.float32)
    tl.store(out + t * D + offs, y.to(out.dtype.element_ty), mask=m)


@triton.jit
def _read_rms2_kernel(x, coef_a, weight_a, coef_b, weight_b, out_a, out_b, eps, S: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
    """v100 p3 (d): two ``_read_rms_kernel`` reads of the same streams (a block's mixer input and its MoE shortcut) in ONE program a
    token -- each read the same expressions in the same order as alone (its own coefficients, its own norm), the streams loaded once."""
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BD).to(tl.int64)
    m = offs < D
    acc_a = tl.zeros([BD], dtype=tl.float32)
    acc_b = tl.zeros([BD], dtype=tl.float32)
    for s in range(0, S):
        v = tl.load(x + (t * S + s) * D + offs, mask=m, other=0).to(tl.float32)
        acc_a += tl.load(coef_a + s) * v
        acc_b += tl.load(coef_b + s) * v
    ra = acc_a.to(out_a.dtype.element_ty).to(tl.float32)
    ya = ra * tl.rsqrt(tl.sum(ra * ra) / D + eps) * tl.load(weight_a + offs, mask=m, other=0).to(tl.float32)
    tl.store(out_a + t * D + offs, ya.to(out_a.dtype.element_ty), mask=m)
    rb = acc_b.to(out_b.dtype.element_ty).to(tl.float32)
    yb = rb * tl.rsqrt(tl.sum(rb * rb) / D + eps) * tl.load(weight_b + offs, mask=m, other=0).to(tl.float32)
    tl.store(out_b + t * D + offs, yb.to(out_b.dtype.element_ty), mask=m)


@triton.jit
def _stream_step_kernel(x, update, update2, ret, wr, coef_a, weight_a, coef_b, weight_b, streams_out, out_a, out_b, eps,
                        S: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, U2: tl.constexpr, TWO: tl.constexpr):
    """nemochonk-1222 (v100 c): Basalt's stream step (src/models/mistral5/kernels/streams.cu:139-232, step_rows_kernel, MIT) for a block
    boundary, ONE program a token:
    - the finished block's write. ``update`` (+ ``update2`` when U2: the routed and the shared expert, summed in float32 as add_f32 did) goes
      into the streams with the write's ``x * ret + u * wr`` in float32, rounded to the streams' dtype;
    - the NEXT block's read(s) of the rounded streams with their RMS norms: its mixer read, and with TWO also its MoE shortcut read.
    These are the expressions of add_f32 + _wide_write_kernel + _read_rms(2)_kernel, in their order."""
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BD).to(tl.int64)
    m = offs < D
    u = tl.load(update + t * D + offs, mask=m, other=0).to(tl.float32)
    if U2:
        u = u + tl.load(update2 + t * D + offs, mask=m, other=0).to(tl.float32)
    acc_a = tl.zeros([BD], dtype=tl.float32)
    acc_b = tl.zeros([BD], dtype=tl.float32)
    for s in range(0, S):
        a = tl.load(x + (t * S + s) * D + offs, mask=m, other=0).to(tl.float32) * tl.load(ret + s)
        b = u * tl.load(wr + s)
        ns = (a + b).to(streams_out.dtype.element_ty)
        tl.store(streams_out + (t * S + s) * D + offs, ns, mask=m)
        v = ns.to(tl.float32)
        acc_a = acc_a + tl.load(coef_a + s) * v
        if TWO:
            acc_b = acc_b + tl.load(coef_b + s) * v
    ra = acc_a.to(out_a.dtype.element_ty).to(tl.float32)
    ya = ra * tl.rsqrt(tl.sum(ra * ra) / D + eps) * tl.load(weight_a + offs, mask=m, other=0).to(tl.float32)
    tl.store(out_a + t * D + offs, ya.to(out_a.dtype.element_ty), mask=m)
    if TWO:
        rb = acc_b.to(out_b.dtype.element_ty).to(tl.float32)
        yb = rb * tl.rsqrt(tl.sum(rb * rb) / D + eps) * tl.load(weight_b + offs, mask=m, other=0).to(tl.float32)
        tl.store(out_b + t * D + offs, yb.to(out_b.dtype.element_ty), mask=m)


def stream_step(x: torch.Tensor, update: torch.Tensor, update2, ret: torch.Tensor, wr: torch.Tensor, coef_a: torch.Tensor,
                weight_a: torch.Tensor, coef_b, weight_b, eps: float, out_dtype: torch.dtype):
    """nemochonk-1222 (v100 c): a block boundary in ONE launch. x [T, S, D] are the streams; ``update`` [T, D] (+ ``update2`` [T, D] or None)
    is the finished block's update; ret / wr float32 [S] are its write coefficients; ``coef_a`` / ``weight_a`` are the next block's mixer read
    (``coef_b`` / ``weight_b`` its MoE shortcut read, or None). Returns (the new streams, read a, read b or None), the values of
    ``wide_write(x, update [+ update2 as add_f32], ret, wr)`` followed by ``read_rms`` / ``read_rms2`` of the result."""
    t_n, s_n, d = (int(v) for v in x.shape)
    two = coef_b is not None
    if tuple(update.shape) != (t_n, d) or not (x.is_contiguous() and update.is_contiguous()) or int(coef_a.numel()) != s_n \
            or int(weight_a.numel()) != d or (update2 is not None and (tuple(update2.shape) != (t_n, d) or not update2.is_contiguous())) \
            or (two and (weight_b is None or int(coef_b.numel()) != s_n or int(weight_b.numel()) != d)):
        raise ValueError(f"stream_step: x {tuple(x.shape)} contiguous={x.is_contiguous()}, update {tuple(update.shape)}, update2 "
                         f"{None if update2 is None else tuple(update2.shape)}, coef {tuple(coef_a.shape)} / "
                         f"{None if coef_b is None else tuple(coef_b.shape)}")
    streams = torch.empty_like(x)
    out_a = torch.empty(t_n, d, dtype=out_dtype, device=x.device)
    out_b = torch.empty(t_n, d, dtype=out_dtype, device=x.device) if two else None
    if t_n:
        _stream_step_kernel[(t_n,)](x, update, update if update2 is None else update2, ret, wr, coef_a, weight_a,
                                    coef_a if coef_b is None else coef_b, weight_a if weight_b is None else weight_b, streams, out_a,
                                    out_a if out_b is None else out_b, float(eps), S=s_n, D=d, BD=triton.next_power_of_2(d),
                                    U2=update2 is not None, TWO=two, num_warps=4)
    return streams, out_a, out_b


def read_rms(x: torch.Tensor, coef: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """x [T, S, D] (or [T, D] with ``coef`` of one element) -> [T, D] ``out_dtype``: the weighted read over the streams, rounded,
    RMS-normed with ``weight`` [D]. ``coef`` float32 [S]. Contiguous inputs on one CUDA device."""
    if x.dim() == 2:
        t_n, s_n, d = int(x.shape[0]), 1, int(x.shape[1])
    else:
        t_n, s_n, d = (int(v) for v in x.shape)
    if int(coef.numel()) != s_n or int(weight.numel()) != d or not x.is_contiguous():
        raise ValueError(f"read_rms: x {tuple(x.shape)} contiguous={x.is_contiguous()}, coef {tuple(coef.shape)}, weight {tuple(weight.shape)}")
    out = torch.empty(t_n, d, dtype=out_dtype, device=x.device)
    if t_n:
        _read_rms_kernel[(t_n,)](x, coef, weight, out, float(eps), S=s_n, D=d, BD=triton.next_power_of_2(d), num_warps=4)
    return out


def wide_write(x: torch.Tensor, update: torch.Tensor, ret: torch.Tensor, wr: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
    """x [T, S, D], update [T, D] (any float dtype), ret / wr float32 [S] -> x * ret + update * wr, [T, S, D] in x's dtype. ``out`` = where it
    goes (x's shape, dtype and device, contiguous); it may be ``x`` itself: a program reads its row before it stores it."""
    t_n, s_n, d = (int(v) for v in x.shape)
    if tuple(update.shape) != (t_n, d) or not (x.is_contiguous() and update.is_contiguous()):
        raise ValueError(f"wide_write: x {tuple(x.shape)} contiguous={x.is_contiguous()}, update {tuple(update.shape)} "
                         f"contiguous={update.is_contiguous()}")
    if out is None:
        out = torch.empty_like(x)
    elif tuple(out.shape) != tuple(x.shape) or out.dtype != x.dtype or out.device != x.device or not out.is_contiguous():
        raise ValueError(f"wide_write: out {tuple(out.shape)} {out.dtype} contiguous={out.is_contiguous()} for x {tuple(x.shape)} {x.dtype}")
    if t_n:
        _wide_write_kernel[(t_n, s_n)](x, update, ret, wr, out, S=s_n, D=d, BD=triton.next_power_of_2(d), num_warps=4)
    return out


def write_read_rms(x: torch.Tensor, update: torch.Tensor, ret: torch.Tensor, wr: torch.Tensor, coef: torch.Tensor, weight: torch.Tensor,
                   eps: float, out_dtype: torch.dtype):
    """v100 p3 (d): ``wide_write(x, update, ret, wr)`` and ``read_rms`` of its result (``coef``, ``weight``) in ONE launch -> (the new
    streams [T, S, D] in x's dtype, the normed read [T, D] ``out_dtype``), the same bits as the two calls (bs8 round: 36 launches less)."""
    t_n, s_n, d = (int(v) for v in x.shape)
    if tuple(update.shape) != (t_n, d) or not (x.is_contiguous() and update.is_contiguous()) or int(coef.numel()) != s_n \
            or int(weight.numel()) != d:
        raise ValueError(f"write_read_rms: x {tuple(x.shape)} contiguous={x.is_contiguous()}, update {tuple(update.shape)} "
                         f"contiguous={update.is_contiguous()}, coef {tuple(coef.shape)}, weight {tuple(weight.shape)}")
    streams = torch.empty_like(x)
    out = torch.empty(t_n, d, dtype=out_dtype, device=x.device)
    if t_n:
        _write_read_rms_kernel[(t_n,)](x, update, ret, wr, coef, weight, streams, out, float(eps), S=s_n, D=d,
                                       BD=triton.next_power_of_2(d), num_warps=4)
    return streams, out


def read_rms2(x: torch.Tensor, coef_a: torch.Tensor, weight_a: torch.Tensor, coef_b: torch.Tensor, weight_b: torch.Tensor, eps: float,
              out_dtype: torch.dtype):
    """v100 p3 (d): ``read_rms(x, coef_a, weight_a)`` and ``read_rms(x, coef_b, weight_b)`` (one eps, one dtype) in ONE launch -> (a, b),
    the same bits as the two calls."""
    t_n, s_n, d = (int(v) for v in x.shape)
    if not x.is_contiguous() or int(coef_a.numel()) != s_n or int(coef_b.numel()) != s_n or int(weight_a.numel()) != d \
            or int(weight_b.numel()) != d:
        raise ValueError(f"read_rms2: x {tuple(x.shape)} contiguous={x.is_contiguous()}, coef {tuple(coef_a.shape)} / {tuple(coef_b.shape)}, "
                         f"weight {tuple(weight_a.shape)} / {tuple(weight_b.shape)}")
    out_a = torch.empty(t_n, d, dtype=out_dtype, device=x.device)
    out_b = torch.empty(t_n, d, dtype=out_dtype, device=x.device)
    if t_n:
        _read_rms2_kernel[(t_n,)](x, coef_a, weight_a, coef_b, weight_b, out_a, out_b, float(eps), S=s_n, D=d,
                                  BD=triton.next_power_of_2(d), num_warps=4)
    return out_a, out_b
