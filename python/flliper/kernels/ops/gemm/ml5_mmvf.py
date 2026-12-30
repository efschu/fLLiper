# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (v100 mmvf, main):
the BF16 projections of Mistral Large 5's decode round that cuBLAS runs on a handful of one-warp blocks.

Measured (main's decode profile of the Betrieb 105d88e0f8, prof_0625, 22 rounds, M = 4 rows): ``cutlass_80_wmma_tensorop_bf16_s161616gemm
_bf16_16x16_128x{1,2}_tn_align8`` -- the GDP mixer's decay | beta rows (96 x 3072, 32 a round, 18.6 us each: 8 blocks of ONE warp, ~40 GB/s),
the indexer's wk (128 x 3072, 8 a round, 18.0 us) and weights_proj (4 x 3072, split-K + reduce), the latent down_proj (768 x 3072, split-K 8
+ reduce) and up_proj (3072 x 768, 13.2 us), the router (512 x 3072 -> float32, split-K 8 + reduce): 1.32 ms of the 13.8 ms GPU round for
~0.3 GB of weights (0.17 ms at the card's bandwidth).

The kernel: ``y[M, NA + NB] = x[M, K] @ [wa; wb]^T`` -- each program a few OUTPUT COLUMNS (weight rows, ``BN``), its warps over K, the
products in float32 (bf16 widened through its bits: exact, and the same on the card and in Triton's interpreter), a float32 sum per
column (no split-K, no second kernel), the epilogue rounds to BF16 (round to nearest even, as torch) or stores float32. Two weight segments
in ONE launch (the indexer's wk + weights_proj, Basalt's ``idx_kw``), segment B optionally times ``scale_b`` exactly as torch's
``F.linear(x, wb) * scale_b`` rounds it (the product rounded to BF16, then the scaled value rounded again). ``out`` may be a column slice
of a wider buffer (``ld_y`` = its row stride).

VALUES: BF16 weights and activations as before (none of these is in the MXFP8 grant -- Basalt keeps gdp_ab, idx_kw, router and
lat_down / lat_up BF16 too). Only the SUMMATION ORDER differs from cuBLAS (its k-tiles and split-K partials vs. this kernel's
per-column chunks), named: a BF16 result can move by one unit in the last place where the float32 sum sits next to a rounding boundary.

Template: Basalt 0.10.0 ``bf16_f32_mmvf_multi_kernel`` (src/kernels/cuda/native_bf16.cu, after ggml's mmvf.cu; MIT) -- one block an
output row, warps striding K, 1..8 rows a launch; here in Triton (our kernels' language, testable in the interpreter, capturable).
``FLLIPER_ML5_MMVF`` (default 1) switches it; above ``ROWS_MAX`` rows (prefill, chunks) the callers keep their old path."""
import os
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:  # pragma: no cover - CPU images without triton
    _HAVE_TRITON = False

__all__ = ["ROWS_MAX", "mmvf_wanted", "mmvf_fits", "mmvf", "block_n", "config", "linear_small"]

#: nemochonk-1221 (mmvf2, main): the bs1 verify pass's 4 rows. The window bench
#: out_1221_081948 (cold weights, CUDA graphs): above 4 rows the row groups re-read the weights a group -- 8 / 16 rows 1.5-6.5x cuBLAS,
#: which stays flat (lat_up 6.2 -> 22.3 / 41.7 us); at 1 row cuBLAS's GEMV-shaped kernels are as quick. 1..4 rows here, cuBLAS above.
ROWS_MAX = 4
#: rows a group inside a program (the decode's verify width): the kernel loops the groups, so M is never a compile-time constant
BM = 4


def mmvf_wanted() -> bool:
    """``FLLIPER_ML5_MMVF``: 1 (default) = the projections above run through :func:`mmvf` up to :data:`ROWS_MAX` rows; 0 = cuBLAS."""
    return str(os.environ.get("FLLIPER_ML5_MMVF", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _interp() -> bool:
    return str(os.environ.get("TRITON_INTERPRET", "") or "") not in ("", "0")


def mmvf_fits(x: torch.Tensor, *weights: torch.Tensor) -> bool:
    """True when :func:`mmvf` takes this product: the switch on, BF16 rows ``x`` [M, K] (1 <= M <= ROWS_MAX, unit inner stride) and
    BF16 weights [N, K] (contiguous) on the card (or under Triton's interpreter), Triton present."""
    if not (_HAVE_TRITON and mmvf_wanted()):
        return False
    if x.dtype != torch.bfloat16 or x.dim() != 2 or x.stride(-1) != 1:
        return False
    m, k = int(x.shape[0]), int(x.shape[1])
    if not (1 <= m <= ROWS_MAX) or k <= 0:
        return False
    if not (x.is_cuda or _interp()):
        return False
    for w in weights:
        if w is None:
            continue
        if w.dtype != torch.bfloat16 or w.dim() != 2 or int(w.shape[1]) != k or not w.is_contiguous() or w.device != x.device:
            return False
    return True


def block_n(n: int) -> int:
    """Output columns a program: one (main) until the grid would hold more than ~2 programs an SM of the
    5090 (170), then 2 / 4 / 8 -- the rows of x are read once a program, so a wide output shares them across a few columns."""
    if n <= 512:
        return 1
    if n <= 1024:
        return 2
    if n <= 2048:
        return 4
    return 8


def config(m: int, nt: int, k: int):
    """(BN, BK, num_warps) for an [m, k] x [nt, k]^T product. nemochonk-1221 (mmvf2): the window bench's sweep at 4 rows
    (out_1221_081948, bn 1/2/4/8 x bk 256..2048 x warps 4/8): ONE output column a program, the K chunk the next power of two of K up to
    2048, 4 warps -- best or within 2 % of it on every form (gdp_ab 3.69 us, idx_kw 3.88, lat_down 6.62 (best 6.50 at bn 2), lat_up
    5.82, router 5.05; the first defaults: 4.43 / 4.59 / 8.14 / 13.00 / 5.96). ``FLLIPER_ML5_MMVF_CFG="bn,bk,warps"`` overrides."""
    import triton as _t

    env = str(os.environ.get("FLLIPER_ML5_MMVF_CFG", "") or "").strip()
    if env:
        bn, bk, nw = (int(v) for v in env.split(","))
        return bn, bk, nw
    return 1, min(_t.next_power_of_2(k), 2048), 4


if _HAVE_TRITON:

    @triton.jit
    def _bits_to_f32(bits):
        """BF16 bits (int16) -> float32: the exact widening."""
        return (bits.to(tl.int32) << 16).to(tl.float32, bitcast=True)

    @triton.jit
    def _f32_to_bits(v):
        """float32 -> BF16 bits (int16), round to nearest even (torch's .to(bfloat16)); a NaN stays a quiet NaN."""
        b = v.to(tl.int32, bitcast=True)
        r = (b + 0x7FFF + ((b >> 16) & 1)) >> 16
        r = tl.where(v != v, 0x7FC0, r)
        return r.to(tl.int16)

    @triton.jit(do_not_specialize=["M"])
    def _mmvf_kernel(x_ptr, wa_ptr, wb_ptr, y_ptr, yb_ptr, M, K, NA, NT, stride_x, stride_y, stride_yb, scale_b,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, OUT_F32: tl.constexpr, SCALE_B: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        on = pid * BN + tl.arange(0, BN).to(tl.int64)            # this program's output columns
        nm = on < NT
        in_b = on >= NA
        row = tl.where(in_b, on - NA, on)                         # the weight row of its segment
        ma = nm & (on < NA)
        mb = nm & in_b
        ok = tl.arange(0, BK).to(tl.int64)
        x16 = x_ptr.to(tl.pointer_type(tl.int16))
        a16 = wa_ptr.to(tl.pointer_type(tl.int16))
        b16 = wb_ptr.to(tl.pointer_type(tl.int16))
        # the rows a group of BM at a time (ONE compiled variant for every M <= ROWS_MAX: the row count is a run-time loop bound, never a
        # constexpr -- test_formhp_ml5_onekernel_1219's rule, no kernel a length); the decode's 4 rows are one group
        for m0 in range(0, M, BM):
            om = m0 + tl.arange(0, BM).to(tl.int64)
            mm = om < M
            acc = tl.zeros([BM, BN], tl.float32)
            for k0 in range(0, K, BK):
                kk = k0 + ok
                km = kk < K
                xv = _bits_to_f32(tl.load(x16 + om[:, None] * stride_x + kk[None, :], mask=mm[:, None] & km[None, :], other=0))
                wbits = (tl.load(a16 + row[:, None] * K + kk[None, :], mask=ma[:, None] & km[None, :], other=0)
                         | tl.load(b16 + row[:, None] * K + kk[None, :], mask=mb[:, None] & km[None, :], other=0))
                wv = _bits_to_f32(wbits)
                acc += tl.sum(xv[:, None, :] * wv[None, :, :], axis=2)
            # segment A to y (columns 0 .. NA-1), segment B to yb (its own columns 0 .. NB-1, its own row stride): one output when the
            # caller hands yb = y + NA with y's stride, two contiguous ones when it wants them apart (the indexer's k and head weights)
            ya_m = mm[:, None] & ma[None, :]
            yb_m = mm[:, None] & mb[None, :]
            if OUT_F32:
                tl.store(y_ptr + om[:, None] * stride_y + on[None, :], acc, mask=ya_m)
                tl.store(yb_ptr + om[:, None] * stride_yb + row[None, :], acc, mask=yb_m)
            else:
                r = _f32_to_bits(acc)
                if SCALE_B:
                    r = tl.where(in_b[None, :], _f32_to_bits(_bits_to_f32(r) * scale_b), r)
                tl.store(y_ptr.to(tl.pointer_type(tl.int16)) + om[:, None] * stride_y + on[None, :], r, mask=ya_m)
                tl.store(yb_ptr.to(tl.pointer_type(tl.int16)) + om[:, None] * stride_yb + row[None, :], r, mask=yb_m)


def mmvf(x: torch.Tensor, wa: torch.Tensor, wb: Optional[torch.Tensor] = None, *, out: Optional[torch.Tensor] = None,
         out_dtype: torch.dtype = torch.bfloat16, scale_b: Optional[float] = None, split: bool = False):
    """``x`` [M, K] BF16 (M <= ROWS_MAX) times ``wa`` [NA, K] (and ``wb`` [NB, K]) BF16, transposed, in ``out_dtype`` (BF16 or float32);
    segment B times ``scale_b`` as torch rounds ``F.linear(x, wb) * scale_b`` (BF16 output only). Returns ``y`` [M, NA + NB] -- into
    ``out`` when given (a [M, NA + NB] view, unit column stride; its row stride is the kernel's ``ld_y``) -- or, with ``split``, the two
    segments as two contiguous tensors ``(y_a [M, NA], y_b [M, NB])``. Check :func:`mmvf_fits` first -- this raises on anything else."""
    if not mmvf_fits(x, wa, wb):
        raise ValueError(f"mmvf: x {tuple(x.shape)} {x.dtype} stride {tuple(x.stride())}, wa {tuple(wa.shape)} {wa.dtype}"
                         + ("" if wb is None else f", wb {tuple(wb.shape)} {wb.dtype}") + f" (switch {mmvf_wanted()})")
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"mmvf: out_dtype {out_dtype} (bfloat16 or float32)")
    if scale_b is not None and (wb is None or out_dtype != torch.bfloat16):
        raise ValueError("mmvf: scale_b needs segment B and a BF16 output")
    if split and (wb is None or out is not None):
        raise ValueError("mmvf: split needs segment B and no out")
    m, k = int(x.shape[0]), int(x.shape[1])
    na = int(wa.shape[0])
    nb = 0 if wb is None else int(wb.shape[0])
    nt = na + nb
    if split:
        y = torch.empty((m, na), dtype=out_dtype, device=x.device)
        yb = torch.empty((m, nb), dtype=out_dtype, device=x.device)
    else:
        if out is None:
            out = torch.empty((m, nt), dtype=out_dtype, device=x.device)
        elif (out.dtype != out_dtype or out.dim() != 2 or tuple(out.shape) != (m, nt) or out.stride(1) != 1
              or out.device != x.device):
            raise ValueError(f"mmvf: out {tuple(out.shape)} {out.dtype} stride {tuple(out.stride())} for [{m}, {nt}] {out_dtype}")
        y, yb = out, out[:, na:]
    bn, bk, nw = config(m, nt, k)
    _mmvf_kernel[(triton.cdiv(nt, bn),)](
        x, wa, wa if wb is None else wb, y, yb, m, k, na, nt, x.stride(0), y.stride(0), yb.stride(0),
        float(scale_b) if scale_b is not None else 1.0,
        BM=BM, BN=bn, BK=bk, OUT_F32=out_dtype == torch.float32, SCALE_B=scale_b is not None, num_warps=nw)
    return (y, yb) if split else out


def linear_small(x: torch.Tensor, w: torch.Tensor, *, out_dtype: torch.dtype = torch.bfloat16) -> Optional[torch.Tensor]:
    """``x`` [..., K] times ``w`` [N, K]^T through :func:`mmvf` when it fits (the switch on, at most :data:`ROWS_MAX` rows, BF16 on the
    card) -- else None: the caller keeps its own path (cuBLAS for a prefill / chunk, the CPU, the switch off)."""
    k = int(x.shape[-1])
    lead = tuple(x.shape[:-1])
    x2 = x if x.dim() == 2 else x.reshape(-1, k)
    if not mmvf_fits(x2, w):
        return None
    y = mmvf(x2, w, out_dtype=out_dtype)
    return y if x.dim() == 2 else y.reshape(*lead, int(w.shape[0]))
