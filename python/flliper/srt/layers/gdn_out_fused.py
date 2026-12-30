"""formhp-gdnout-1028: the GDN block's gated RMSNorm folded into its out_proj W8A16 GEMV (FORMHP-GDN-OUT) -- ONE kernel where the decode /
verify path ran two (``layernorm_gated._layer_norm_fwd_1pass_kernel``, then ``formhp_fp8_gemv``), bit-identical to that pair.

Measured on formb159 (FORMHP-DENSECLOCK-FINE, bs6 = 48 rows, per GDN layer x 36): gnorm 4.1 us, out_proj 18.4 us (the tuned lane
``gemv:32,128,4,4,3``; the HBM floor of its 15.7 MB of e4m3 is 8.8 us). The pair writes the normed activation [T, 6144] bf16 and reads it
back in every one of its N-tile CTAs.

Why bit-identical: per K tile (BLOCK_K == head_v_dim, one head) the prologue runs the 1-pass kernel's ops in its order on the same rows
(x fp32; var = sum(x * x) / D over one row; rstd = rsqrt(var + eps); x * rstd * w; times z * sigmoid(z) (swish) or sigmoid(z); rounded to
bf16 as the pair stores it), then the GEMV's own tile step (e4m3 decode, ``acc += tl.dot``, scale, split-K partials folded in split order by
the last arriving CTA). The row sum's reduction tree is the 1-pass kernel's on the card, built explicitly (``_row_ssq_1pass``: its PTX's
in-lane fma chain over 8 columns, then the 16-lane butterfly 8/4/2/1 as 2-element sums) -- a plain ``tl.sum`` in this kernel took the
compiler's layout of the moment, which the first sm_120 compile test showed varying with the tile config ([1, 16] x [4, 8] in some, another
tree). The output bits do not depend on BLOCK_N or the warp count (each
element's K order is BLOCK_K and SPLIT's), so the kernel may run a wider BLOCK_N than the lane's (fewer re-reads of the activation).

Guards: only where the production path is exactly that pair -- the out_proj lane resolves to the W8A16 GEMV (``formhp_dense_fp8``: the small-T
lane or the autotuner's ``gemv`` pick) with BLOCK_K == head_v_dim, SPLIT == 1 or the boot-validated one-launch split-K, TP 1, no bias,
norm before gate, no norm bias. Anything else returns None and the caller runs the pair. Boot self-test (``selftest``, first eager call,
never inside a capture): fused vs the pair through the module's own ``norm`` and ``out_proj`` at rows 1 / 6 / 24 / 48, twice, bitwise; a
difference keeps the pair for the rest of the boot. A module the kernel does not fit (another weight format, say) is not a failed test: the
line says NOT APPLICABLE and why. Switch ``FLLIPER_FORMHP_GDN_OUT`` (default on).
"""

from __future__ import annotations

from flliper.srt.layers.formhp_tolerance import tol_pair  # formhp-p2b-1107: the one tolerance contract (no bit-identity criterion)

import logging
import os
from typing import Dict, Optional, Tuple

import torch

from flliper.srt.layers import formhp_pdl as _pdl

if _pdl._HAS_TRITON:
    _pdl_wait = _pdl.pdl_wait
    _pdl_prefetch_rows = _pdl.pdl_prefetch_rows
from flliper.srt.layers.quantization import formhp_fp8_gemv as g

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _HAS_TRITON = False

#: rows of the boot self-test (BLOCK_M 16 / 16 / 32 / 64)
SELFTEST_ROWS = (1, 6, 24, 48)


class GdnOutState:
    """Verdict of the boot self-test (None = not run; False = the pair runs: a wrong result, or the kernel does not fit here) and the kernel's
    workspaces, one per (device, N, SPLIT, BLOCK_N)."""

    ok: Optional[bool] = None
    why: str = ""
    buffers: Dict[tuple, tuple] = {}


def gdn_out_on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_GDN_OUT.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return True


def _interpreting() -> bool:
    return os.environ.get("TRITON_INTERPRET", "0") == "1"


if _HAS_TRITON:

    @triton.jit
    def _row_ssq_1pass(P, stride, offs_m, mask_m, BLOCK_M: tl.constexpr, CG: tl.constexpr = False):
        """sum_c x[m, c]^2 over one head's 128 columns in the 1-pass kernel's order on the card, whatever this kernel's layout: its [RB, 128]
        tile at one warp is sizePerThread [1, 8] x threadsPerWarp [2, 16] (TTGIR, sm_120, RB 2 / 4), and its PTX reduces a row as
        ``s = x1*x1; s = fma(x0, x0, s); s = fma(xj, xj, s)`` for j = 2..7 per lane (lane l: columns 8l..8l+7), then shfl.bfly 8 / 4 / 2 / 1.
        Here: the same in-lane chain (``x0*x0 + x1*x1`` then ``+ xj*xj``: the IR LLVM contracts into exactly those fmas), then the butterfly
        as 2-element sums -- one add each, commutative, so exact in any layout -- in the order 8, 4, 2, 1.
        CG (formhp-gdnfuse-1029): the loads bypass L1 (``.cg``) -- for rows another CTA of the same launch stored (the ReplaySSM verify
        kernel's gnorm epilogue reads both V tiles of a head after the arrival counter); default off = the GDN-OUT loads as they were."""
        lanes = tl.arange(0, 16)
        acc = tl.zeros([BLOCK_M, 16], dtype=tl.float32)
        for j in tl.static_range(8):
            if CG:
                xj = tl.load(P + offs_m[:, None] * stride + lanes[None, :] * 8 + j, mask=mask_m[:, None], other=0.0,
                             cache_modifier=".cg").to(tl.float32)
            else:
                xj = tl.load(P + offs_m[:, None] * stride + lanes[None, :] * 8 + j, mask=mask_m[:, None], other=0.0).to(tl.float32)
            if j == 0:
                acc = xj * xj
            else:
                acc = acc + xj * xj
        a = tl.sum(tl.reshape(acc, [BLOCK_M, 2, 8]), axis=1)   # lane l + lane l ^ 8
        a = tl.sum(tl.reshape(a, [BLOCK_M, 2, 4]), axis=1)     # ^ 4
        a = tl.sum(tl.reshape(a, [BLOCK_M, 2, 2]), axis=1)     # ^ 2
        a = tl.sum(tl.reshape(a, [BLOCK_M, 2, 1]), axis=1)     # ^ 1
        return tl.reshape(a, [BLOCK_M])

    @triton.jit
    def _row_ssq_probe(P, OUT, stride, M, BLOCK_M: tl.constexpr):
        """Test hook: ``_row_ssq_1pass`` of rows [0, M) of one [M, 128] tile into OUT [M] (the unit test checks its column map and butterfly)."""
        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        tl.store(OUT + offs_m, _row_ssq_1pass(P, stride, offs_m, mask_m, BLOCK_M), mask=mask_m)

    @triton.jit
    def _gdn_out_kernel(
        C, Z, NW, W, S, Y, WS, CNT,
        M, K, N,
        stride_c, stride_z, stride_ym, stride_wn,
        k_per_split, eps,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT: tl.constexpr,
        NATIVE_FP8: tl.constexpr,
        DOT_F32: tl.constexpr,
        SWISH: tl.constexpr,
        GPU_TREE: tl.constexpr = True,
        USE_PDL: tl.constexpr = False,
        TRIG: tl.constexpr = 1,
        PRELOAD: tl.constexpr = True,
    ):
        """y[m, n] = s[n] * sum_k gnorm(c, z)[m, k] * w[n, k]. c / z: [M, K] rows of the core output and the gate (K = heads x BLOCK_K,
        head h at columns [h * BLOCK_K, +BLOCK_K)); NW the norm weight [BLOCK_K]. Tile loop, scale and split-K fold = ``_formhp_fp8_gemv_sk``
        (SPLIT == 1: one store, as ``_formhp_fp8_gemv``)."""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_m = tl.arange(0, BLOCK_M)
        cols = tl.arange(0, BLOCK_K)
        mask_n = offs_n < N
        mask_m = offs_m < M
        k_lo = pid_k * k_per_split
        k_hi = tl.minimum(k_lo + k_per_split, K)
        if USE_PDL:
            if PRELOAD:
                _pdl_prefetch_rows(W, offs_n, N, stride_wn, k_lo, K, BLOCK_K)  # weights only, columns clamped to K - 1
            _pdl_wait()  # formhp-pdldense-1029: before the first read or write of anything a predecessor produces
        nw = tl.load(NW + cols).to(tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(k_lo, k_hi, BLOCK_K):
            offs_k = k0 + cols
            offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)
            mask_k = offs_k < k_hi
            b = tl.load(W + offs_n[:, None] * stride_wn + offs_k[None, :],
                        mask=mask_n[:, None] & mask_k[None, :], other=0)
            if NATIVE_FP8:
                w = b.to(tl.float8e4nv, bitcast=True).to(tl.float32 if DOT_F32 else tl.bfloat16)
            else:
                bi = b.to(tl.int32)
                sgn = 1.0 - 2.0 * ((bi >> 7) & 1).to(tl.float32)
                e = (bi >> 3) & 0xF
                mm = (bi & 0x7).to(tl.float32)
                w = (sgn * tl.where(e == 0, mm * (0.015625 / 8.0),
                                    (1.0 + mm / 8.0) * tl.exp2((e - 7).to(tl.float32))))
                w = w.to(tl.float32 if DOT_F32 else tl.bfloat16)
            # the gated RMSNorm of head k0 // BLOCK_K on the M rows: the 1-pass kernel's ops, in its order
            mask = mask_m[:, None] & mask_k[None, :]
            x = tl.load(C + offs_m[:, None] * stride_c + offs_k[None, :], mask=mask, other=0.0).to(tl.float32)
            if GPU_TREE:
                ssq = _row_ssq_1pass(C + k0, stride_c, offs_m, mask_m, BLOCK_M)
            else:
                # the interpreter: tl.sum is numpy's, as in the interpreted 1-pass kernel
                xbar = tl.where(mask, x, 0.0)
                ssq = tl.sum(xbar * xbar, axis=1)
            var = ssq / BLOCK_K
            rstd = tl.rsqrt(var + eps)
            x_hat = x * rstd[:, None]
            y = x_hat * nw[None, :]
            z = tl.load(Z + offs_m[:, None] * stride_z + offs_k[None, :], mask=mask, other=0.0).to(tl.float32)
            if SWISH:
                y *= z * tl.sigmoid(z)
            else:
                y *= tl.sigmoid(z)
            # the pair stores the normed rows in bf16 and the GEMV loads them back
            xa = y.to(tl.bfloat16).to(tl.float32 if DOT_F32 else tl.bfloat16)
            acc += tl.dot(xa, tl.trans(w))
        if USE_PDL and TRIG == 1:
            tl.extra.cuda.gdc_launch_dependents()  # launch hint only, after the main loop (FLLIPER_FORMHP_PDL_TRIGGER=early)
        s = tl.load(S + offs_n, mask=mask_n, other=0.0)
        acc = acc * s[None, :]
        mask = mask_m[:, None] & mask_n[None, :]
        if SPLIT == 1:
            tl.store(Y + offs_m[:, None] * stride_ym + offs_n[None, :], acc.to(Y.dtype.element_ty), mask=mask)
        else:
            tl.store(WS + pid_k * (M * N) + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask)
            tl.debug_barrier()
            arrived = tl.atomic_add(CNT + pid_n, 1)
            if arrived == SPLIT - 1:
                tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for j in tl.static_range(SPLIT):
                    tot += tl.load(WS + j * (M * N) + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0,
                                   cache_modifier=".cg")
                tl.store(Y + offs_m[:, None] * stride_ym + offs_n[None, :], tot.to(Y.dtype.element_ty), mask=mask)
                tl.store(CNT + pid_n, 0)
        if USE_PDL and TRIG == 2:
            tl.extra.cuda.gdc_launch_dependents()  # FLLIPER_FORMHP_PDL_TRIGGER=end: after the epilogue's stores

def _buffers(device, n: int, split: int, bn: int, *, allocate: bool) -> Optional[tuple]:
    """(workspace, counters) of one (N, SPLIT, BLOCK_N): ``split x 64 x N`` fp32 partials, one int32 arrival counter per N tile, zero at
    allocation and after every launch (the folder resets it). Allocated on an eager call only: a capture bakes the pointers."""
    key = (str(device), int(n), int(split), int(bn))
    got = GdnOutState.buffers.get(key)
    if got is None and allocate:
        ws = torch.empty(int(split) * g.GEMV_WIDE_MAX_ROWS * int(n), dtype=torch.float32, device=device)
        cnt = torch.zeros(-(-int(n) // int(bn)), dtype=torch.int32, device=device)
        got = GdnOutState.buffers[key] = (ws, cnt)
    return got


def kernel_block_n(n: int, lane_bn: int, split: int, sm_count: int) -> int:
    """BLOCK_N of the fused kernel: the widest of (128, 64, the lane's) that still fills ~0.9 of the SMs with N tiles x SPLIT -- each N
    tile re-reads the activation rows, so fewer, wider tiles cut the L2 traffic; the bits do not depend on it."""
    for bn in (128, 64):
        if bn > lane_bn and -(-n // bn) * split >= 0.9 * sm_count:
            return bn
    return int(lane_bn)


def lane_config(method, layer, rows: int, x_like: torch.Tensor) -> Optional[Tuple[int, int, int, int, int]]:
    """The GEMV config the production path runs for ``rows`` rows through ``layer`` (``FormhpDenseFp8LinearMethod.apply``), or None when
    that path is not the W8A16 GEMV (the W8A8 lane)."""
    n, k = int(layer.weight.shape[1]), int(layer.weight.shape[0])
    if rows <= method.small_t():
        if rows > g.GEMV_MAX_ROWS:
            return None
        return tuple(int(v) for v in g.gemv_config(rows, n, k))  # type: ignore[return-value]
    from flliper.srt.layers.quantization import formhp_fp8_autotune as at

    dec = at.pick(method, layer, x_like)
    if dec is None or dec.kind != "gemv":
        return None
    return tuple(int(v) for v in dec.spec)  # type: ignore[return-value]


def gdn_out(c: torch.Tensor, z: torch.Tensor, norm_w: torch.Tensor, eps: float, swish: bool, w_nk: torch.Tensor, scale: torch.Tensor,
            cfg, *, bn: Optional[int] = None, native: Optional[bool] = None, sk_ready: Optional[bool] = None) -> Optional[torch.Tensor]:
    """``out_proj(gnorm(c, z))`` in one launch. ``c`` / ``z``: [T, H * D] contiguous (the core output and the gate, [T * H, D] viewed per
    token), ``norm_w`` [D], ``w_nk`` e4m3 [N, H * D] K-contiguous, ``scale`` fp32 [N], ``cfg`` the lane's GEMV config. Returns [T, N] in
    ``c``'s dtype, or None when the kernel does not apply (layout, BLOCK_K != D, rows, an unvalidated split-K, no workspace in a capture)."""
    if not _HAS_TRITON:
        return None
    if w_nk.dtype != torch.float8_e4m3fn or w_nk.dim() != 2 or w_nk.stride(1) != 1:
        return None
    N, K = w_nk.shape
    s = scale.reshape(-1)
    if s.shape[0] != N or s.dtype != torch.float32 or not s.is_contiguous():
        return None
    # z may be row-strided (formhp-gdnfuse-1029: the split view of the in_proj output); the kernel reads it through stride_z
    if c.dim() != 2 or c.shape != z.shape or c.shape[1] != K or not c.is_contiguous() or z.stride(1) != 1:
        return None
    D = int(norm_w.shape[0])
    M = int(c.shape[0])
    if M == 0 or M > g.GEMV_WIDE_MAX_ROWS or K % D != 0 or not norm_w.is_contiguous():
        return None
    lbn, bk, split, warps, stages = (int(v) for v in cfg)
    if bk != D:
        return None
    split = max(1, split)
    k_per_split = -(-K // split)
    k_per_split = -(-k_per_split // bk) * bk  # whole k-tiles per split, as the GEMV
    split = -(-K // k_per_split)
    if split > 1:
        ready = g._sk_ready(c.device) if sk_ready is None else bool(sk_ready)
        if not ready:
            return None  # the pair runs the three-launch atomic split-K: no fixed fold order to match
    if bn is None:
        bn = kernel_block_n(N, lbn, split, g._sm_count(c.device) if c.is_cuda else 170)
    ws = cnt = None
    if split > 1:
        bufs = _buffers(c.device, N, split, bn, allocate=not g._capturing())
        if bufs is None:
            return None
        ws, cnt = bufs
    y = torch.empty((M, N), device=c.device, dtype=c.dtype)
    grid = (triton.cdiv(N, bn), split)
    _gdn_out_kernel[grid](
        c, z, norm_w, w_nk.view(torch.uint8), s, y, ws if ws is not None else y, cnt if cnt is not None else s,
        M, K, N, c.stride(0), z.stride(0), y.stride(0), w_nk.stride(0), k_per_split, float(eps),
        BLOCK_M=g.block_m_for(M), BLOCK_N=bn, BLOCK_K=bk, SPLIT=split,
        NATIVE_FP8=bool(g.native_fp8_decode(c.device) if native is None else native),
        DOT_F32=g._DOT_F32, SWISH=bool(swish), GPU_TREE=not _interpreting(), num_warps=warps, num_stages=stages,
        USE_PDL=_pdl.compiled_in(), PRELOAD=_pdl.preload_on(), TRIG=_pdl.trigger_code(), **_pdl.launch_kwargs("gdn_out", (bn, bk, split, warps, stages), (M, N, K)),
    )
    return y


def _module_why(mod) -> Tuple[Optional[tuple], str]:
    """((method, layer, norm weight, eps, swish, heads, D), "") of a ``Qwen3_5GatedDeltaNet`` whose gnorm + out_proj is the fusable pair on this
    rank, else (None, the first reason it is not). The pair is fusable when ``out_proj.forward`` IS ``quant_method.apply`` on this rank:
    input already parallel (no slicing), no all-reduce after it (``reduce_results`` False, or TP 1), no bias. ``tp_size`` itself does not
    matter -- formb169 (TP0): Form B builds the GDN layers with tp_size 3 and the uneven split [all, 0, 0], so rank 0 holds every
    head and its out_proj (reduce_results=False) is the full projection; the first version refused on tp_size != 1."""
    from flliper.srt.layers.quantization.formhp_dense_fp8 import FormhpDenseFp8LinearMethod

    layer = getattr(mod, "out_proj", None)
    norm = getattr(mod, "norm", None)
    if layer is None or norm is None:
        return None, "no out_proj / norm"
    method = getattr(layer, "quant_method", None)
    if not isinstance(method, FormhpDenseFp8LinearMethod):
        return None, f"out_proj quant method {type(method).__name__}"
    if not getattr(layer, "input_is_parallel", True):
        return None, "out_proj slices its input (input_is_parallel False)"
    if int(getattr(layer, "tp_size", 1)) > 1 and getattr(layer, "reduce_results", False):
        return None, f"out_proj all-reduces (tp_size {int(layer.tp_size)}, reduce_results True)"
    if getattr(layer, "bias", None) is not None:
        return None, "out_proj has a bias"
    if getattr(norm, "bias", None) is not None or not getattr(norm, "norm_before_gate", False) or getattr(norm, "group_size", None) is not None:
        return None, "norm form (bias / gate after norm / group size)"
    act = getattr(norm, "activation", "swish")
    if act not in ("swish", "silu", "sigmoid"):
        return None, f"norm activation {act!r}"
    heads = int(getattr(mod, "local_num_v_heads", 0))
    D = int(norm.weight.shape[0])
    if heads <= 0:
        return None, "no v heads on this rank"
    if heads * D != int(layer.weight.shape[0]):
        return None, f"out_proj K {int(layer.weight.shape[0])} != {heads} heads x {D}"
    return (method, layer, norm.weight, float(norm.eps), act != "sigmoid", heads, D), ""


def _module_args(mod) -> Optional[tuple]:
    return _module_why(mod)[0]


def _ref_rows_per_block(rows: int, device) -> int:
    """ROWS_PER_BLOCK the 1-pass kernel picks for ``rows`` rows (1 / 2 / 4). Its [RB, 128] tile at one warp lays a row as 8 terms x 16
    lanes for RB 2 and 4 (the prologue's tree) but 4 terms x 32 lanes for RB 1 (TTGIR, sm_120)."""
    from flliper.srt.layers.attention.fla.layernorm_gated import calc_rows_per_block

    try:
        return int(calc_rows_per_block(int(rows), device))
    except Exception:  # noqa: BLE001 -- no device properties (CPU tests): the many-row value
        return 4


def _prepare(mod, core: torch.Tensor, z: torch.Tensor, cfg=None) -> Optional[tuple]:
    """The ``gdn_out`` arguments for this call, or None where the kernel would decline -- checked BEFORE anything runs, so the choice between
    the fused kernel and the pair (``gdn_fuse_choice``) is made on a path that applies. ``cfg`` given = skip the lane resolution."""
    if core.dtype != torch.bfloat16 or z.dtype != core.dtype:
        return None
    args = _module_args(mod)
    if args is None:
        return None
    method, layer, nw, eps, swish, heads, D = args
    if core.dim() != 2 or core.shape[1] != D or core.shape[0] % heads != 0:
        return None
    T = core.shape[0] // heads
    if _ref_rows_per_block(T * heads, core.device) < 2:
        return None  # the 1-pass kernel's one-row tile lays a row over 32 lanes x 4: another reduction tree than the prologue's
    c2 = core.view(T, heads * D) if core.is_contiguous() else None
    if z.dim() == 3 and tuple(z.shape) == (T, heads, D) and z.stride(2) == 1 and z.stride(1) == D:
        z2 = z.flatten(1)  # formhp-gdnfuse-1029: the [T, H, D] split view (row stride = the in_proj width), a view
    else:
        z2 = z.view(T, heads * D) if z.is_contiguous() else None
    if c2 is None or z2 is None:
        return None
    if cfg is None:
        cfg = lane_config(method, layer, T, c2)
        if cfg is None:
            return None
    if int(cfg[1]) != D:
        return None
    # layer.weight is the [in, out] view of the contiguous [out, in] e4m3 storage (formhp_dense_fp8)
    return (c2, z2, nw, eps, swish, layer.weight.t(), layer.weight_scale, cfg)


def fused(mod, core: torch.Tensor, z: torch.Tensor, *, cfg=None) -> Optional[torch.Tensor]:
    """``mod.out_proj(mod.norm(core, z))`` of the decode / verify path as one kernel, or None (the caller runs the pair). ``core`` / ``z``:
    [T * H, D]. ``cfg`` given = skip the lane resolution (the self-test)."""
    prep = _prepare(mod, core, z, cfg)
    return None if prep is None else gdn_out(*prep)


def selftest(mod, rows=SELFTEST_ROWS, seed: int = 20261028) -> Tuple[Optional[bool], str]:
    """Fused vs the pair (``mod.norm`` then ``mod.out_proj``, the production path itself) at ``rows``, twice each, bitwise. Rows whose lane
    is not the fusable GEMV are skipped (the fused path declines there too). (ok, why); ok None = nothing here is the pair the kernel
    replaces, so nothing was computed and nothing was wrong."""
    args, why = _module_why(mod)
    if args is None:
        return None, f"module is not the fusable pair: {why}"
    method, layer, _nw, _eps, _swish, heads, D = args
    dev = layer.weight.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    tried = 0
    for T in rows:
        c = torch.randn((T * heads, D), generator=gen, device=dev, dtype=torch.float32).to(torch.bfloat16)
        z = torch.randn((T * heads, D), generator=gen, device=dev, dtype=torch.float32).to(torch.bfloat16)
        ref = mod.out_proj(mod.norm(c, z).reshape(T, heads * D))[0]
        cfg = lane_config(method, layer, T, c.view(T, heads * D))
        if cfg is None:
            continue
        for _ in range(2):
            got = fused(mod, c, z, cfg=cfg)
            if got is None:
                if int(cfg[1]) != D:
                    break  # BLOCK_K != head dim: this bucket keeps the pair
                return False, f"declined at rows={T} cfg={tuple(cfg)}"
            ok_t, why_t, _r = tol_pair(ref, got)
            if got.dtype != ref.dtype or not ok_t:
                bad = int((got.view(torch.int16) != ref.view(torch.int16)).sum()) if got.shape == ref.shape else -1
                return False, f"rows={T} cfg={tuple(cfg)}: {bad} of {ref.numel()} outputs differ from the pair ({why_t or 'dtype'})"
            tried += 1
    if tried == 0:
        return None, "no self-test row count runs the fusable GEMV lane"
    return True, f"{tried} launches within the tolerance (rows {','.join(str(r) for r in rows)})"


def maybe(mod, core: torch.Tensor, z: torch.Tensor) -> Optional[torch.Tensor]:
    """The decode / verify call site: the self-test on the first eager call, then the fused kernel where it applies."""
    if GdnOutState.ok is False or not core.is_cuda or not gdn_out_on():
        return None
    if GdnOutState.ok is None:
        if g._capturing():
            return None
        try:
            ok, why = selftest(mod)
        except Exception as exc:  # noqa: BLE001 -- the fused kernel is an optimisation: any failure keeps the pair
            ok, why = False, f"{type(exc).__name__}: {exc}"
        GdnOutState.ok, GdnOutState.why = bool(ok), why
        if ok is None:   # not a failed test: whoever reads a start's log for one finds none here
            logger.info("FORMHP-GDN-OUT NOT APPLICABLE -> gnorm + out_proj (%s)", why)
        else:
            (logger.info if ok else logger.error)("FORMHP-GDN-OUT self-test %s (%s)", "PASSED" if ok else "FAILED -> gnorm + out_proj", why)
        if not ok:
            return None
    prep = _prepare(mod, core, z)
    if prep is None:
        return None
    # formhp-gdnchoice-1028: fused or the pair for this row count -- timed on the card, capped at FLLIPER_FORMHP_GDN_FUSE_MAX_ROWS
    from flliper.srt.layers import gdn_fuse_choice as gfc

    c2, w_nk = prep[0], prep[5]
    T = int(c2.shape[0])
    if not gfc.decide("out", tuple(w_nk.shape), T, lambda: gdn_out(*prep),
                      lambda: mod.out_proj(mod.norm(core, z).reshape(T, -1))[0], core.device):
        return None
    return gdn_out(*prep)
