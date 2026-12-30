"""formhp-gdnin-1028: the GDN block's in_proj (qkvz) as ONE W8A16 kernel that writes ``mixed_qkv`` and ``z`` where the split kernel put
them and copies ``b`` / ``a`` out of the ba projection (FORMHP-GDN-IN) -- one launch for the (qkvz GEMM, qkvz/ba split) pair.

Measured on formb159 (FORMHP-DENSECLOCK-FINE, bs6 = 48 rows, per GDN layer x 36): in_proj 37-45 us, split 4-5 us. The qkvz weight is
16384 x 2560 e4m3 = 42 MB (HBM floor 23.4 us); at 17..64 rows the lane the boot autotuner picks is a W8A8 backend (dynamic per-token e4m3
activations; formb164: w8a8:triton 29.7 us cold) and the split kernel copies [all_q | all_k | all_v | all_z] into two contiguous buffers
plus b / a out of [all_b | all_a] -- a pure copy (``fused_qkvzba_split_reshape_cat_contiguous``).

The kernel is the W8A16 GEMV's own tile step (``formhp_fp8_gemv._formhp_fp8_gemv_sk``: e4m3 decode, ``acc += tl.dot``, scale, split-K partials
folded in split order by the last arriving CTA) with a split store: columns < N1 (q | k | v) to ``mixed_qkv``, the rest (z) to ``z``; program
(0, 0) copies the ba rows into ``b`` and ``a``. Bit-identical to ``formhp_fp8_gemv(cfg)`` + the split kernel for the same GEMV config -- the
self-test pins exactly that pair.

Lane: <= small-T rows keep the production W8A16 config (``gemv_config``: the numerics the image runs today). 17..64 rows take the W8A16 GEMV
instead of the W8A8 backend the autotuner picked for in_proj (approved 28.10.);
its tile is the autotuner's gemv pick for this (N, K, row tile) when it
picked one, else the best gemv candidate by the same cold timer (``formhp_fp8_autotune.tune`` with no W8A8 backends, FORMHP-GDN-IN-TUNE line).
The ba projection stays the bf16 GEMM it is (not part of the lane change). Switch ``FLLIPER_FORMHP_GDN_IN`` (default on); DENSECLOCK-FINE marks
``~gdnba`` (ba GEMM) and ``~gdnin`` (this kernel) so the stage shows apart from the gnorm + out_proj one (``~gdnout``).
"""

from __future__ import annotations

from flliper.srt.layers.formhp_tolerance import tol_pair  # formhp-p2b-1107: the one tolerance contract (no bit-identity criterion)

import logging
import time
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


class GdnInState:
    """Verdict of the boot self-test (None = not run), the workspaces per (device, N, SPLIT, BLOCK_N), the tuned tile per (N, K, BLOCK_M)."""

    ok: Optional[bool] = None
    why: str = ""
    buffers: Dict[tuple, tuple] = {}
    tiles: Dict[tuple, tuple] = {}


def gdn_in_on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_GDN_IN.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return True


if _HAS_TRITON:

    @triton.jit
    def _gdn_in_kernel(
        X, W, S, Y1, Y2, WS, CNT, BA, BO, AO,
        M, K, N, N1, HV,
        stride_xm, stride_y1, stride_y2, stride_wn, stride_ba, stride_bo,
        k_per_split,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT: tl.constexpr,
        NATIVE_FP8: tl.constexpr,
        DOT_F32: tl.constexpr,
        HVP: tl.constexpr,
        USE_PDL: tl.constexpr = False,
        TRIG: tl.constexpr = 1,
        PRELOAD: tl.constexpr = True,
    ):
        """y = s[n] * sum_k x[m, k] * w[n, k] (``_formhp_fp8_gemv_sk``'s tile loop, scale and fold); columns < N1 to Y1, the rest to Y2 at
        n - N1. Program (0, 0) also copies BA [M, 2 HV] into BO = BA[:, :HV] and AO = BA[:, HV:]."""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_m = tl.arange(0, BLOCK_M)
        mask_n = offs_n < N
        mask_m = offs_m < M
        k_lo = pid_k * k_per_split
        k_hi = tl.minimum(k_lo + k_per_split, K)
        if USE_PDL:
            if PRELOAD:
                _pdl_prefetch_rows(W, offs_n, N, stride_wn, k_lo, K, BLOCK_K)  # weights only, columns clamped to K - 1
            _pdl_wait()  # formhp-pdldense-1029: before the first read or write of anything a predecessor produces
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(k_lo, k_hi, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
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
            x = tl.load(X + offs_m[:, None] * stride_xm + offs_k[None, :],
                        mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            x = x.to(tl.float32 if DOT_F32 else tl.bfloat16)
            acc += tl.dot(x, tl.trans(w))
        if USE_PDL and TRIG == 1:
            tl.extra.cuda.gdc_launch_dependents()  # launch hint only, after the main loop (FLLIPER_FORMHP_PDL_TRIGGER=early)
        s = tl.load(S + offs_n, mask=mask_n, other=0.0)
        acc = acc * s[None, :]
        mask = mask_m[:, None] & mask_n[None, :]
        lo = mask & (offs_n[None, :] < N1)
        hi = mask & (offs_n[None, :] >= N1)
        if SPLIT == 1:
            v = acc.to(Y1.dtype.element_ty)
            tl.store(Y1 + offs_m[:, None] * stride_y1 + offs_n[None, :], v, mask=lo)
            tl.store(Y2 + offs_m[:, None] * stride_y2 + (offs_n[None, :] - N1), v, mask=hi)
        else:
            tl.store(WS + pid_k * (M * N) + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask)
            tl.debug_barrier()
            arrived = tl.atomic_add(CNT + pid_n, 1)
            if arrived == SPLIT - 1:
                tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for j in tl.static_range(SPLIT):
                    tot += tl.load(WS + j * (M * N) + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0,
                                   cache_modifier=".cg")
                v = tot.to(Y1.dtype.element_ty)
                tl.store(Y1 + offs_m[:, None] * stride_y1 + offs_n[None, :], v, mask=lo)
                tl.store(Y2 + offs_m[:, None] * stride_y2 + (offs_n[None, :] - N1), v, mask=hi)
                tl.store(CNT + pid_n, 0)
        if (pid_n == 0) & (pid_k == 0):
            offs_h = tl.arange(0, HVP)
            mba = mask_m[:, None] & (offs_h[None, :] < HV)
            bv = tl.load(BA + offs_m[:, None] * stride_ba + offs_h[None, :], mask=mba, other=0.0)
            av = tl.load(BA + offs_m[:, None] * stride_ba + HV + offs_h[None, :], mask=mba, other=0.0)
            tl.store(BO + offs_m[:, None] * stride_bo + offs_h[None, :], bv, mask=mba)
            tl.store(AO + offs_m[:, None] * stride_bo + offs_h[None, :], av, mask=mba)
        if USE_PDL and TRIG == 2:
            tl.extra.cuda.gdc_launch_dependents()  # FLLIPER_FORMHP_PDL_TRIGGER=end: after the epilogue's stores

def _buffers(device, n: int, split: int, bn: int, *, allocate: bool) -> Optional[tuple]:
    key = (str(device), int(n), int(split), int(bn))
    got = GdnInState.buffers.get(key)
    if got is None and allocate:
        ws = torch.empty(int(split) * g.GEMV_WIDE_MAX_ROWS * int(n), dtype=torch.float32, device=device)
        cnt = torch.zeros(-(-int(n) // int(bn)), dtype=torch.int32, device=device)
        got = GdnInState.buffers[key] = (ws, cnt)
    return got


def _plan(x: torch.Tensor, w_nk: torch.Tensor, scale: torch.Tensor, n1: int, cfg, sk_ready: Optional[bool] = None) -> Optional[dict]:
    """Every reason the kernel would not apply, checked before the ba projection runs (a decline after it would leave that GEMM in a captured
    graph twice): layout, rows, an unvalidated split-K, no workspace in a capture. The launch parameters, or None."""
    if not _HAS_TRITON:
        return None
    if w_nk.dtype != torch.float8_e4m3fn or w_nk.dim() != 2 or w_nk.stride(1) != 1:
        return None
    N, K = w_nk.shape
    s = scale.reshape(-1)
    if s.shape[0] != N or s.dtype != torch.float32 or not s.is_contiguous():
        return None
    if x.dim() != 2 or x.shape[1] != K or x.stride(1) != 1:
        return None
    M = int(x.shape[0])
    if M == 0 or M > g.GEMV_WIDE_MAX_ROWS or not 0 < n1 < N:
        return None
    bn, bk, split, warps, stages = (int(v) for v in cfg)
    split = max(1, split)
    k_per_split = -(-K // split)
    k_per_split = -(-k_per_split // bk) * bk  # whole k-tiles per split, as the GEMV
    split = -(-K // k_per_split)
    ws = cnt = None
    if split > 1:
        ready = g._sk_ready(x.device) if sk_ready is None else bool(sk_ready)
        if not ready:
            return None  # the pair runs the three-launch atomic split-K: no fixed fold order to match
        bufs = _buffers(x.device, N, split, bn, allocate=not g._capturing())
        if bufs is None:
            return None
        ws, cnt = bufs
    return dict(M=M, N=N, K=K, s=s, bn=bn, bk=bk, split=split, warps=warps, stages=stages, kps=k_per_split, ws=ws, cnt=cnt)


def gdn_in(x: torch.Tensor, w_nk: torch.Tensor, scale: torch.Tensor, n1: int, ba: torch.Tensor, cfg, *, native: Optional[bool] = None,
           sk_ready: Optional[bool] = None, plan: Optional[dict] = None) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """(``y[:, :n1]``, ``y[:, n1:]``, ``ba[:, :hv]``, ``ba[:, hv:]``) as four contiguous tensors, y = the W8A16 GEMV of ``x`` [M, K] through
    ``w_nk`` e4m3 [N, K] (K contiguous) / ``scale`` fp32 [N] with GEMV config ``cfg``; ba [M, 2 hv] row-strided ok. None when it does not apply
    (``_plan``, or a ba of another shape)."""
    p = plan if plan is not None else _plan(x, w_nk, scale, n1, cfg, sk_ready)
    if p is None:
        return None
    M, N, K = p["M"], p["N"], p["K"]
    if ba.dim() != 2 or ba.shape[0] != M or ba.shape[1] % 2 != 0 or ba.stride(1) != 1:
        return None
    hv = ba.shape[1] // 2
    y1 = torch.empty((M, n1), device=x.device, dtype=x.dtype)
    y2 = torch.empty((M, N - n1), device=x.device, dtype=x.dtype)
    bo = torch.empty((M, hv), device=x.device, dtype=ba.dtype)
    ao = torch.empty((M, hv), device=x.device, dtype=ba.dtype)
    hvp = 1
    while hvp < hv:
        hvp *= 2
    ws, cnt = p["ws"], p["cnt"]
    grid = (triton.cdiv(N, p["bn"]), p["split"])
    _gdn_in_kernel[grid](
        x, w_nk.view(torch.uint8), p["s"], y1, y2, ws if ws is not None else y1, cnt if cnt is not None else p["s"], ba, bo, ao,
        M, K, N, int(n1), hv, x.stride(0), y1.stride(0), y2.stride(0), w_nk.stride(0), ba.stride(0), bo.stride(0), p["kps"],
        BLOCK_M=g.block_m_for(M), BLOCK_N=p["bn"], BLOCK_K=p["bk"], SPLIT=p["split"],
        NATIVE_FP8=bool(g.native_fp8_decode(x.device) if native is None else native),
        DOT_F32=g._DOT_F32, HVP=hvp, num_warps=p["warps"], num_stages=p["stages"],
        USE_PDL=_pdl.compiled_in(), PRELOAD=_pdl.preload_on(), TRIG=_pdl.trigger_code(), **_pdl.launch_kwargs("gdn_in", (p["bn"], p["bk"], p["split"], p["warps"], p["stages"]), (M, N, K)),
    )
    return y1, y2, bo, ao


def _module_why(mod) -> Tuple[Optional[tuple], str]:
    """((method, qkvz layer, ba layer, N1 = q|k|v width, hv), "") of a ``Qwen3_5GatedDeltaNet`` whose decode / verify in_proj is the fusable
    pair on this rank, else (None, the first reason it is not): the FP8 qkvz projection in the contiguous [all_q | all_k | all_v | all_z]
    layout the split kernel reads, whose ``forward`` IS ``quant_method.apply`` here (no all-gather of its output, no bias). ``tp_size`` itself
    does not matter -- Form B builds the GDN layers with tp_size 3 and the split [all, 0, 0] (formb169), rank 0 holds every head."""
    from flliper.srt.layers.quantization.formhp_dense_fp8 import FormhpDenseFp8LinearMethod

    qkvz = getattr(mod, "in_proj_qkvz", None)
    ba = getattr(mod, "in_proj_ba", None)
    if qkvz is None or ba is None:
        return None, "no in_proj_qkvz / in_proj_ba"
    method = getattr(qkvz, "quant_method", None)
    if not isinstance(method, FormhpDenseFp8LinearMethod):
        return None, f"in_proj_qkvz quant method {type(method).__name__}"
    if int(getattr(qkvz, "tp_size", 1)) > 1 and getattr(qkvz, "gather_output", False):
        return None, f"in_proj_qkvz all-gathers (tp_size {int(qkvz.tp_size)})"
    if getattr(qkvz, "bias", None) is not None:
        return None, "in_proj_qkvz has a bias"
    hk, hv = int(mod.local_num_k_heads), int(mod.local_num_v_heads)
    dk, dv = int(mod.head_k_dim), int(mod.head_v_dim)
    if hk <= 0 or hv <= 0:
        return None, "no heads on this rank"
    n1 = 2 * hk * dk + hv * dv
    if n1 + hv * dv != int(qkvz.weight.shape[1]):
        return None, f"in_proj_qkvz N {int(qkvz.weight.shape[1])} != {n1} + {hv} x {dv}"
    return (method, qkvz, ba, n1, hv), ""


def _module_args(mod) -> Optional[tuple]:
    return _module_why(mod)[0]


def _tile(method, layer, rows: int, x_like: torch.Tensor) -> Optional[Tuple[int, int, int, int, int]]:
    """The W8A16 GEMV config for ``rows``: the production one at <= small-T rows; above, the autotuner's gemv pick for this (N, K, row tile)
    or -- where it picked a W8A8 backend -- the best gemv candidate by the same cold timer (once per key, FORMHP-GDN-IN-TUNE)."""
    n, k = int(layer.weight.shape[1]), int(layer.weight.shape[0])
    if rows <= method.small_t():
        if rows > g.GEMV_MAX_ROWS:
            return None
        return tuple(int(v) for v in g.gemv_config(rows, n, k))  # type: ignore[return-value]
    from flliper.srt.layers.quantization import formhp_fp8_autotune as at

    dec = at.pick(method, layer, x_like)
    if dec is not None and dec.kind == "gemv":
        return tuple(int(v) for v in dec.spec)  # type: ignore[return-value]
    bm = g.block_m_for(rows)
    key = (n, k, bm)
    got = GdnInState.tiles.get(key)
    if got is not None:
        return got
    if g._capturing() or not x_like.is_cuda:
        return None
    sm = g._sm_count(x_like.device)
    default = tuple(int(v) for v in g.default_gemv_config(bm, n, k, sm))
    xt = torch.randn((bm, k), device=x_like.device, dtype=x_like.dtype)

    def run(kind: str, spec):
        cfg = tuple(spec)
        if g.formhp_fp8_gemv(xt, layer.weight.t(), layer.weight_scale, x_like.dtype, cfg=cfg, max_rows=g.GEMV_WIDE_MAX_ROWS) is None:
            raise RuntimeError("gemv declines")
        return lambda: g.formhp_fp8_gemv(xt, layer.weight.t(), layer.weight_scale, x_like.dtype, cfg=cfg, max_rows=g.GEMV_WIDE_MAX_ROWS)

    t0 = time.perf_counter()
    try:
        timer, timing = at.timer_for(x_like.device)
        dec2, line = at.tune(n, k, bm, run, ("gemv", default), sm, timer=timer, timing=timing, backends=())
    except Exception as exc:  # noqa: BLE001 -- tuning is an optimisation: the default tile
        dec2, line = None, f"failed ({type(exc).__name__}: {exc})"
    got = tuple(int(v) for v in dec2.spec) if (dec2 is not None and dec2.kind == "gemv") else default
    GdnInState.tiles[key] = got
    logger.info("FORMHP-GDN-IN-TUNE N=%d K=%d bm=%d tile=%s (%.0f ms; %s)", n, k, bm, got, (time.perf_counter() - t0) * 1e3,
                line.replace("FORMHP-FP8-AUTOTUNE ", ""))
    return got


def fused(mod, h: torch.Tensor, ba: torch.Tensor, *, cfg=None):
    """(mixed_qkv [T, N1], z [T, hv, dv], b [T, hv], a [T, hv]) of the decode / verify path through one kernel, or None (the caller runs
    the pair). ``h`` the hidden rows [T, K], ``ba`` the bf16 ba projection [T, 2 hv]. ``cfg`` given = skip the tile resolution (the self-test)."""
    args = _module_args(mod)
    if args is None:
        return None
    method, layer, _ba_layer, n1, hv = args
    if h.dim() != 2 or h.dtype != torch.bfloat16:
        return None
    if cfg is None:
        cfg = _tile(method, layer, int(h.shape[0]), h)
        if cfg is None:
            return None
    # layer.weight is the [in, out] view of the contiguous [out, in] e4m3 storage (formhp_dense_fp8)
    got = gdn_in(h, layer.weight.t(), layer.weight_scale, n1, ba, cfg)
    if got is None:
        return None
    y1, y2, b, a = got
    return y1, y2.view(y2.shape[0], hv, int(mod.head_v_dim)), b, a


def _pair(mod, h: torch.Tensor, ba: torch.Tensor, cfg):
    """The unfused W8A16 path of the same lane: ``formhp_fp8_gemv(cfg)`` then the contiguous split kernel."""
    from flliper.jit_kernel.triton.gdn_fused_proj import fused_qkvzba_split_reshape_cat_contiguous

    layer = mod.in_proj_qkvz
    # sk=True: the one-launch split-K the production GEMV takes whenever it is validated -- the only case the fused kernel serves (it
    # declines on the three-launch atomic fold, whose order is not fixed)
    y = g.formhp_fp8_gemv(h, layer.weight.t(), layer.weight_scale, h.dtype, cfg=cfg, max_rows=g.GEMV_WIDE_MAX_ROWS, sk=True)
    if y is None:
        return None
    return fused_qkvzba_split_reshape_cat_contiguous(y, ba, int(mod.local_num_k_heads), int(mod.local_num_v_heads),
                                                     int(mod.head_k_dim), int(mod.head_v_dim))


def _pair_production(mod, h: torch.Tensor):
    """What the decode / verify path runs without this kernel: ``_forward_input_proj`` (the production qkvz lane + ba) then the split."""
    from flliper.jit_kernel.triton.gdn_fused_proj import fused_qkvzba_split_reshape_cat_contiguous

    qkvz, ba = mod._forward_input_proj(h)
    return fused_qkvzba_split_reshape_cat_contiguous(qkvz, ba, int(mod.local_num_k_heads), int(mod.local_num_v_heads),
                                                     int(mod.head_k_dim), int(mod.head_v_dim))


def selftest(mod, rows=SELFTEST_ROWS, seed: int = 20261028) -> Tuple[bool, str]:
    """Fused vs the unfused W8A16 pair of the same GEMV config at ``rows``, twice each, all four outputs bitwise. (ok, why)."""
    args, why = _module_why(mod)
    if args is None:
        return False, f"module is not the fusable pair: {why}"
    method, layer, ba_layer, _n1, _hv = args
    dev = layer.weight.device
    K = int(layer.weight.shape[0])
    gen = torch.Generator(device=dev).manual_seed(seed)
    tried = 0
    for T in rows:
        h = torch.randn((T, K), generator=gen, device=dev, dtype=torch.float32).to(torch.bfloat16)
        ba = ba_layer(h)[0]
        cfg = _tile(method, layer, T, h)
        if cfg is None:
            continue
        ref = _pair(mod, h, ba, cfg)
        if ref is None:
            return False, f"the unfused GEMV declines at rows={T} cfg={tuple(cfg)}"
        for _ in range(2):
            got = fused(mod, h, ba, cfg=cfg)
            if got is None:
                return False, f"declined at rows={T} cfg={tuple(cfg)}"
            for name, a, r in zip(("mixed_qkv", "z", "b", "a"), got, ref):
                ok_t, why_t, _r = tol_pair(r, a)
                if a.dtype != r.dtype or not ok_t:
                    return False, f"rows={T} cfg={tuple(cfg)}: {name} differs from the pair ({why_t or 'dtype'})"
            tried += 1
    if tried == 0:
        return False, "no self-test row count resolves a GEMV tile"
    return True, f"{tried} launches within the tolerance (rows {','.join(str(r) for r in rows)})"


def maybe(mod, h: torch.Tensor):
    """The decode / verify call site: ba through its own (bf16) projection, then the fused kernel; the self-test on the first eager call.
    Returns (mixed_qkv, z, b, a) or None (the caller runs its in_proj + split)."""
    if GdnInState.ok is False or not h.is_cuda or not gdn_in_on():
        return None
    if _module_args(mod) is None:
        return None
    if GdnInState.ok is None:
        if g._capturing():
            return None
        try:
            ok, why = selftest(mod)
        except Exception as exc:  # noqa: BLE001 -- the fused kernel is an optimisation: any failure keeps the pair
            ok, why = False, f"{type(exc).__name__}: {exc}"
        GdnInState.ok, GdnInState.why = bool(ok), why
        (logger.info if ok else logger.error)("FORMHP-GDN-IN self-test %s (%s)", "PASSED" if ok else "FAILED -> in_proj + split", why)
        if not ok:
            return None
    from flliper.srt.formhp_denseclock import dense_mark

    method, layer, ba_layer, n1, hv = _module_args(mod)
    if h.dim() != 2 or h.dtype != torch.bfloat16:
        return None
    cfg = _tile(method, layer, int(h.shape[0]), h)
    if cfg is None:
        return None
    plan = _plan(h, layer.weight.t(), layer.weight_scale, n1, cfg)
    if plan is None:
        return None
    # formhp-gdnchoice-1028: fused or the production in_proj + split for this row count -- timed on the card, capped at
    # FLLIPER_FORMHP_GDN_FUSE_MAX_ROWS (formb170: +2.7 ms dense at 48 rows with the W8A16 GEMV against the W8A8 lane)
    from flliper.srt.layers import gdn_fuse_choice as gfc

    if not gfc.decide("in", tuple(layer.weight.shape), int(h.shape[0]),
                      lambda: gdn_in(h, layer.weight.t(), layer.weight_scale, n1, ba_layer(h)[0], cfg, plan=plan),
                      lambda: _pair_production(mod, h), h.device):
        return None
    ba = ba_layer(h)[0]
    dense_mark("~gdnba")  # FORMHP-DENSECLOCK-FINE: the bf16 ba projection
    got = gdn_in(h, layer.weight.t(), layer.weight_scale, n1, ba, cfg, plan=plan)
    if got is None:  # pragma: no cover -- _plan covered every decline but a ba of another shape
        return None
    y1, y2, b, a = got
    return y1, y2.view(y2.shape[0], hv, int(mod.head_v_dim)), b, a
