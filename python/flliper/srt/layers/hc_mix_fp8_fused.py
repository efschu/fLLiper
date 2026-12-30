# SPDX-License-Identifier: Apache-2.0
"""FORMHP-HC-MIX (formhp-dense-1026, lever B): the Form B host's hyper-connection MIX over FP8 mixers as three kernels instead of ten to fifteen.

Why. On the 5090 (sm_120) the mixers are online-FP8 ``ReplicatedLinear`` layers (``hc_mixer_formhp_fp8_on``) and ``GatedResidual.mix`` runs the
UNFUSED quantized path (the CuTe mix is sm_100 only, ``fused_hc_mix`` needs BF16 weights)::

    hc_norm | down = FP8-GEMV [hc*H -> L] (zeros, split-K gemv, cast) | down / hc | silu | up = FP8-GEMV [L -> hc*H] | sigmoid | w * normed | mean

L = hc_lowrank = 320, hc = 4, H = 2560: ~10 graph nodes per mix, 2 mixes per layer, 48 layers (~1.3 us of launch + tail per node; formb21 dense
122 us per layer). Above 16 rows the two GEMVs become W8A8 (per-token activation quantiser + cutlass ``fp8_scaled_mm``, whose sm_120 dispatch has
one tile for every M): ~15 nodes. After ``hc_norm`` (kept: the existing JIT kernel):

  K1 the existing tunable FP8 GEMV for ``down`` (formhp_fp8_gemv, up to 64 rows, one launch with the split-K arrival counter of lever D)
  K2 ``_hc_up_mix_kernel`` : grid (row block of 16, H block of 16): ``w = silu(down / hc)`` on the register tile, ``up = w @ W_up^T`` per hc branch
                             (``tl.dot``, K = L padded to a power of two), scale, sigmoid, the product with ``normed`` and the mean over the hc
                             branches -- one store of ``[t, H]``.

NUMERICS. K1 IS the GEMV the unfused chain runs at <= 16 rows (bit-identical ``down``). Every other intermediate the unfused chain rounds to the
activation dtype (down / hc, silu, up, sigmoid, the product) is rounded the same way in K2 (``.to(DT).to(fp32)``); the weights are decoded
e4m3 -> fp32 exactly (bf16 x e4m3 products are exact in fp32). What is NOT bit-identical: (a) the fp32 accumulation order of the up dot (K tile order
vs the GEMV's), (b) ``tl.exp`` vs the CUDA ``expf`` inside sigmoid / silu -- both ~1e-7 relative before a bf16 rounding, so a result can differ by
ONE bf16 ulp in roughly 2^-16 of the elements; one such flip in ``up`` moves a minority of that row's outputs by at most an ulp (the test bounds it:
>= 99 % of the elements equal -- 99.99 % typical --, every element within 4 ulp); (c) ABOVE 16 ROWS the unfused path quantises the GEMV activations to
e4m3 per token (W8A8): K1 and K2 keep the activations in bf16 at every row count (= the W8A16 numerics the <= 16-row lane has always had), i.e. they
differ from the old >16-row mixers by that activation-quantisation error and are the more accurate side of it.
``FLLIPER_FORMHP_HC_FUSED_MAX_ROWS`` (default 64) caps the fused path (16 = keep the W8A8 mixers above 16 rows bit-for-bit as before). PREFILL chunks
(rows > 64) never take it: they run the unfused chain in row blocks (hc_mix_transient.py, bit-identical, bounded transient).

``selftest`` runs the kernels on the live device with the layer's own FP8 weights against the fp32 oracle (and, at <= 16 rows, against the
unfused module path) before the first capture; any failure keeps the unfused path with a log line.

Fremdprojekte: none adopted -- FlashInfer / vLLM have fused RMSNorm+quant and fused-add kernels but no kernel for this gated low-rank
hyper-connection mix (a model-specific op); the in-tree CuTe ``hc_mix`` is the BF16 / sm_100 twin of this fusion.
"""

from __future__ import annotations

import math
import os
from typing import Dict, Optional, Tuple

import torch

from flliper.srt.layers import formhp_pdl as _pdl_mod

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # noqa: BLE001
    _HAS_TRITON = False

__all__ = ["MAX_ROWS", "FusedMixState", "fused_hc_mix_fp8", "fused_hc_mix_bf16", "reference_mix", "selftest", "compare", "hc_fused_on",
           "ErrStats", "ErrWorst", "as_good_as", "NM_ROWS", "NM_ROWS_PREFILL", "hc_prefill_on", "PREFILL_BM", "PREFILL_BH"]

#: rows one fused mix serves (the captured decode windows carry <= 64 rows: formhp_rows.DOOR_ADAPTER_MAX_ROWS)
MAX_ROWS = 64
#: the up projection's K (hc_lowrank) is padded to a power of two inside one tile
LOWRANK_MAX = 512
#: tiles of the K2 kernel for prefill-size row counts (sw tile [BM, BL <= 512] + W tile [BH, BL] in shared memory: 32 + 32 KB at 512)
NM_ROWS_PREFILL = (65, 300, 2048)
PREFILL_BM = 32
PREFILL_BH = 32
#: rows of the BF16 noise-matched self-test (formhp-hcfuse-1031): the decode windows (1 / 2 / 4 / 6 / 8 rows per seat group) up to the cap
NM_ROWS = (1, 2, 4, 6, 8, 16, 48, 64)


class FusedMixState:
    """Process-wide self-test verdicts: ``ok`` (FP8 mixers) / ``ok_bf16`` (BF16 mixers, formhp-hcbf16-1030) None = not validated, True /
    False = verdict."""

    ok: Optional[bool] = None
    ok_bf16: Optional[bool] = None
    ok_bf16_prefill: Optional[bool] = None   # formhp-hcfuse-1031: the big-tile K2 at prefill-size rows (separate verdict: a failure keeps only prefill unfused)


if _HAS_TRITON:
    _pdl_wait = _pdl_mod.pdl_wait
    _pdl_prefetch_rows = _pdl_mod.pdl_prefetch_rows

    @triton.jit
    def _decode_e4m3(b, NATIVE_FP8: tl.constexpr):
        """e4m3 bytes (uint8) -> fp32, exactly (hardware convert on sm_89+, arithmetic decode elsewhere)."""
        if NATIVE_FP8:
            return b.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        bi = b.to(tl.int32)
        sgn = 1.0 - 2.0 * ((bi >> 7) & 1).to(tl.float32)
        e = (bi >> 3) & 0xF
        mm = (bi & 0x7).to(tl.float32)
        return sgn * tl.where(e == 0, mm * (0.015625 / 8.0), (1.0 + mm / 8.0) * tl.exp2((e - 7).to(tl.float32)))

    @triton.jit
    def _hc_up_mix_kernel(
        D, X, W, S, Y, T, H, L, stride_dm, stride_xm, stride_wn, stride_ym,
        HC: tl.constexpr, BM: tl.constexpr, BH: tl.constexpr, BL: tl.constexpr, NATIVE_FP8: tl.constexpr,
        DT: tl.constexpr, DOT_F32: tl.constexpr, WQ: tl.constexpr = True, USE_PDL: tl.constexpr = False, PRELOAD: tl.constexpr = True,
        TRIG: tl.constexpr = 1,
    ):
        # WQ (formhp-hcbf16-1030): W e4m3 with per-row scales S (the online-FP8 mixers) or, False, W in the activation dtype without a scale
        # (the BF16 mixers of FLLIPER_FORMHP_SHARED_HC_QUANT=bf16) -- the rest of the chain and every rounding identical
        pm = tl.program_id(0)
        ph = tl.program_id(1)
        offs_m = pm * BM + tl.arange(0, BM)
        mask_m = offs_m < T
        offs_l = tl.arange(0, BL)
        mask_l = offs_l < L
        if USE_PDL:
            if PRELOAD:
                _pdl_prefetch_rows(W, ph * BH + tl.arange(0, BH), HC * H, stride_wn, 0, L, 64)  # the first branch's rows of w_up (weights only)
            _pdl_wait()  # formhp-pdldense-1029: before the first read or write of anything a predecessor produces
        d = tl.load(D + offs_m[:, None] * stride_dm + offs_l[None, :], mask=mask_m[:, None] & mask_l[None, :], other=0.0).to(tl.float32)
        a = (d / HC).to(DT).to(tl.float32)                          # down / hc, rounded like the activation dtype
        sw = (a / (1.0 + tl.exp(-a))).to(DT)                         # silu, rounded (0 in the padding: silu(0) = 0)
        if DOT_F32:
            sw = sw.to(tl.float32)
        offs_h = ph * BH + tl.arange(0, BH)
        mask_h = offs_h < H
        macc = tl.zeros([BM, BH], dtype=tl.float32)
        for c in tl.static_range(HC):
            n = c * H + offs_h
            b = tl.load(W + n[:, None] * stride_wn + offs_l[None, :], mask=mask_h[:, None] & mask_l[None, :], other=0)
            if WQ:
                w = _decode_e4m3(b, NATIVE_FP8)
                if not DOT_F32:
                    w = w.to(DT)                                     # e4m3 -> bf16 / fp16 is exact
            else:
                w = b                                                # already the activation dtype
                if DOT_F32:
                    w = w.to(tl.float32)
            acc = tl.dot(sw, tl.trans(w))                           # [BM, BH], fp32 accumulate
            if WQ:
                s = tl.load(S + n, mask=mask_h, other=0.0)
                acc = acc * s[None, :]
            up = acc.to(DT).to(tl.float32)                           # the up GEMV's output, rounded
            sg = (1.0 / (1.0 + tl.exp(-up))).to(DT).to(tl.float32)    # sigmoid, rounded
            xn = tl.load(X + offs_m[:, None] * stride_xm + n[None, :], mask=mask_m[:, None] & mask_h[None, :], other=0.0).to(tl.float32)
            macc += (sg * xn).to(DT).to(tl.float32)                  # w * normed, rounded; the mean accumulates in fp32
        if USE_PDL and TRIG == 1:
            tl.extra.cuda.gdc_launch_dependents()  # launch hint only, after the main loop (FLLIPER_FORMHP_PDL_TRIGGER=early)
        tl.store(Y + offs_m[:, None] * stride_ym + offs_h[None, :], (macc / HC).to(DT), mask=mask_m[:, None] & mask_h[None, :])
        if USE_PDL and TRIG == 2:
            tl.extra.cuda.gdc_launch_dependents()  # FLLIPER_FORMHP_PDL_TRIGGER=end: after the epilogue's stores

def _interpreting() -> bool:
    return os.environ.get("TRITON_INTERPRET", "0") == "1"


#: fp32 dot operands only for the CPU interpreter tests (it mis-handles bf16 operands); the GPU dots in the activation dtype
_DOT_F32 = os.environ.get("TRITON_INTERPRET", "0") == "1"


def _native(device) -> bool:
    try:
        return torch.cuda.get_device_capability(device) >= (8, 9)
    except Exception:  # noqa: BLE001
        return False


def _tl_dtype(dt: torch.dtype):
    return {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16}.get(dt)


def fused_hc_mix_fp8(
    normed: torch.Tensor, w_down_nk: torch.Tensor, s_down: torch.Tensor, w_up_nk: torch.Tensor, s_up: torch.Tensor,
    hc: int, hs: int, *, native: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    """``[T, hs]`` mixed input from the normed hyper stream ``normed`` ``[T, hc * hs]`` and the two FP8 mixers (e4m3 ``[N, K]`` row-major with
    per-row fp32 scales: down ``[lowrank, hc * hs]``, up ``[hc * hs, lowrank]``), or ``None`` when the kernels do not apply."""
    if not _HAS_TRITON or (not normed.is_cuda and not _interpreting()):
        return None
    dt = _tl_dtype(normed.dtype)
    T = int(normed.shape[0])
    if dt is None or not 0 < T <= MAX_ROWS or normed.dim() != 2 or normed.shape[1] != hc * hs:
        return None
    if normed.stride(1) != 1:
        return None
    for w in (w_down_nk, w_up_nk):
        if w.dtype != torch.float8_e4m3fn or w.dim() != 2 or w.stride(1) != 1:
            return None
    lowrank = int(w_down_nk.shape[0])
    if tuple(w_down_nk.shape) != (lowrank, hc * hs) or tuple(w_up_nk.shape) != (hc * hs, lowrank) or not 16 <= lowrank <= LOWRANK_MAX:
        return None
    sd, su = s_down.reshape(-1), s_up.reshape(-1)
    if sd.dtype != torch.float32 or su.dtype != torch.float32 or not sd.is_contiguous() or not su.is_contiguous():
        return None
    if sd.shape[0] != lowrank or su.shape[0] != hc * hs:
        return None
    from flliper.srt.layers import formhp_pdl as _pdl
    from flliper.srt.layers.quantization import formhp_fp8_gemv as fg

    # K1: the unfused chain's own down GEMV (up to 64 rows: BLOCK_M 16 / 32 / 64; one launch with the arrival counter when validated)
    down = fg.formhp_fp8_gemv(normed, w_down_nk, sd, normed.dtype, native=native, max_rows=MAX_ROWS)
    if down is None:
        return None
    from flliper.srt.formhp_denseclock import dense_mark

    dense_mark("~down")  # FORMHP-DENSECLOCK-FINE (no-op unless the verify capture is armed): K1 ends here, K2 is the rest of the mix
    nat = _native(normed.device) if native is None else bool(native)
    out = torch.empty((T, hs), dtype=normed.dtype, device=normed.device)
    BM, BH = 16, 16
    BL = 16
    while BL < lowrank:
        BL *= 2
    _hc_up_mix_kernel[(triton.cdiv(T, BM), triton.cdiv(hs, BH))](
        down, normed, w_up_nk.view(torch.uint8), su, out, T, hs, lowrank, down.stride(0), normed.stride(0), w_up_nk.stride(0), out.stride(0),
        HC=hc, BM=BM, BH=BH, BL=BL, NATIVE_FP8=nat, DT=dt, DOT_F32=_DOT_F32, num_warps=4,
        USE_PDL=_pdl.compiled_in(), PRELOAD=_pdl.preload_on(), TRIG=_pdl.trigger_code(), **_pdl.launch_kwargs(),
    )
    return out


def fused_hc_mix_bf16(
    normed: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, hc: int, hs: int, *, down_fn=None,
) -> Optional[torch.Tensor]:
    """formhp-hcbf16-1030: the same fused mix over BF16 / FP16 mixers (FLLIPER_FORMHP_SHARED_HC_QUANT=bf16; nn.Linear layout: down
    ``[lowrank, hc * hs]``, up ``[hc * hs, lowrank]``, the activation dtype, no scale), or ``None`` when it does not apply.

    K1 = ``down_fn(normed)`` -- the mixer module's own linear (``GatedResidual`` passes ``input_mix_weight_down``; default ``F.linear``), i.e.
    THE down GEMM of the unfused chain: the same call, so the same ``down`` where the unfused chain's GEMM runs at the SAME row count
    (no W8A8 lane exists for BF16 mixers, so the fused mix keeps the unfused numerics there). NOT at another M: cuBLAS picks its algorithm per
    M and its BF16 output moves with it (formhp-hcmixm-1101: the row-blocked unfused chain at 2048 rows runs at M = 1024). K2 = ``_hc_up_mix_kernel`` with ``WQ=False``: silu(down / hc) + up dot + sigmoid +
    gate + mean in one kernel -- the unfused chain's div, silu, up GEMM, sigmoid, mul and mean nodes; it differs from them only in the fp32
    order of the K=lowrank up dot and in fast exp (one bf16 ulp in a small fraction of the elements, the same contract as the FP8 K2)."""
    if not _HAS_TRITON or (not normed.is_cuda and not _interpreting()):
        return None
    dt = _tl_dtype(normed.dtype)
    T = int(normed.shape[0]) if normed.dim() == 2 else -1
    big = T > MAX_ROWS   # formhp-hcfuse-1031: prefill-size rows -> bigger tiles (hc_prefill_on)
    if dt is None or T <= 0 or (big and not hc_prefill_on()) or normed.shape[1] != hc * hs or normed.stride(1) != 1:
        return None
    for w in (w_down, w_up):
        if w.dtype != normed.dtype or w.dim() != 2 or w.stride(1) != 1:
            return None
    lowrank = int(w_down.shape[0])
    if tuple(w_down.shape) != (lowrank, hc * hs) or tuple(w_up.shape) != (hc * hs, lowrank) or not 16 <= lowrank <= LOWRANK_MAX:
        return None
    down = down_fn(normed) if down_fn is not None else torch.nn.functional.linear(normed, w_down)
    if down is None or tuple(down.shape) != (T, lowrank) or down.stride(1) != 1:
        return None
    from flliper.srt.formhp_denseclock import dense_mark

    dense_mark("~down")  # FORMHP-DENSECLOCK-FINE: K1 (the module's down GEMM) ends here, K2 is the rest of the mix
    out = torch.empty((T, hs), dtype=normed.dtype, device=normed.device)
    BM, BH = (PREFILL_BM, PREFILL_BH) if big else (16, 16)
    BL = 16
    while BL < lowrank:
        BL *= 2
    _hc_up_mix_kernel[(triton.cdiv(T, BM), triton.cdiv(hs, BH))](
        down, normed, w_up, out, out, T, hs, lowrank, down.stride(0), normed.stride(0), w_up.stride(0), out.stride(0),
        HC=hc, BM=BM, BH=BH, BL=BL, NATIVE_FP8=False, DT=dt, DOT_F32=_DOT_F32, WQ=False, num_warps=4,
    )
    # formhp-hcpf-1101: the self-test's proof that THIS K2 ran (the prefill tiles or the decode tiles), not the unfused chain twice
    K2_LAUNCHES["prefill" if big else "decode"] += 1
    return out


#: formhp-hcpf-1101: BF16 K2 launches by tile family (the self-test reads them around each fused call)
K2_LAUNCHES: Dict[str, int] = {"prefill": 0, "decode": 0}


def _group_dequant(w: torch.Tensor, s: Optional[torch.Tensor], dt: torch.dtype):
    """formhp-hcint8-1101: int8 codes [N, K] with group scales [N, K / G] -> the weights as the fused read's WI8 decode makes them,
    ``bf16(q * s)`` (q * s exact in fp32, one rounding to the activation dtype), and no output scale. Per-row scales [N] (FP8 mixers) and
    no scale (BF16) pass through. formb230g int4: the self-test multiplied the [320, 160] group scales as a per-row vector (``size of
    tensor a (320) must match ... (51200)``) and refused the read on every int4 boot."""
    if s is None or s.dim() != 2 or w.dtype != torch.int8 or s.shape[0] != w.shape[0] or w.shape[1] % s.shape[1] != 0:
        return w, s
    g = w.shape[1] // s.shape[1]
    return (w.float() * s.float().repeat_interleave(g, dim=1)).to(dt), None


def reference_mix(
    normed: torch.Tensor, w_down_nk: torch.Tensor, s_down: torch.Tensor, w_up_nk: torch.Tensor, s_up: torch.Tensor, hc: int, hs: int,
    *, return_scale: bool = False,
):
    """The unfused chain's arithmetic in torch, fp32 / fp64 sums with the same activation-dtype roundings (the oracle of the test and of the
    self-test): the weights dequantised exactly, every rounded intermediate rounded. ``return_scale``: also the TERM scale of every output
    element, ``sum_c (|w_c * normed_c| + |normed_c| w_c (1 - w_c) |up_c|) / hc`` (fp32) -- the magnitude of the rounded products the mean
    adds, plus each product's sensitivity to one relative ulp of its ``up`` (see ``compare``)."""
    dt = normed.dtype
    x = normed.double()
    # formhp-hcint8-1101: INT8 group codes + group scales (int4 AutoRound's mixers, the read's WI8 decode) -- dequantised first
    w_down_nk, s_down = _group_dequant(w_down_nk, s_down, dt)
    w_up_nk, s_up = _group_dequant(w_up_nk, s_up, dt)
    # formhp-hcbf16-1030: ``s_down`` / ``s_up`` None = BF16 / FP16 mixers (no scale)
    down = x @ w_down_nk.double().t()
    if s_down is not None:
        down = down * s_down.reshape(1, -1).double()
    down = down.float().to(dt)
    a = (down.float() / hc).to(dt)
    w = torch.nn.functional.silu(a.float()).to(dt)
    up = w.double() @ w_up_nk.double().t()
    if s_up is not None:
        up = up * s_up.reshape(1, -1).double()
    up = up.float().to(dt)
    sg = torch.sigmoid(up.float()).to(dt)
    prod = (sg.float() * normed.float()).to(dt).float()
    out = prod.unflatten(-1, (hc, hs)).sum(dim=-2).div(hc).to(dt)
    if return_scale:
        # the term scale: |product| plus the product's sensitivity to the up GEMV's own rounding (E9, formb48): one ulp of ``up`` (~2^-8 |up|)
        # moves sigmoid(up) by sg (1 - sg) 2^-8 |up| -- relative to sg that is (1 - sg) 2^-8 |up|, i.e. |up| ulps of sg, not one: at
        # up = -3.2 one ulp of up is six ulps of sg (CPU repro test_mix_contract_covers_the_sigmoid_sensitivity_of_up). Counting it in
        # the scale lets the contract admit 4 ulp of up as it admits 4 ulp of every other rounded intermediate.
        upf = up.float()
        sgf = sg.float()
        sens = normed.float().abs() * sgf * (1.0 - sgf) * upf.abs()
        return out, (prod.abs() + sens).unflatten(-1, (hc, hs)).sum(dim=-2).div(hc)
    return out


def compare(a: torch.Tensor, b: torch.Tensor, *, min_equal: float = 0.99, max_ulp: float = 4.0,
            scale: Optional[torch.Tensor] = None) -> Tuple[bool, str]:
    """The numerical contract: >= ``min_equal`` of the elements equal, every element within ``max_ulp`` units in the last place of the
    activation dtype (relative 2^-8 / 2^-11 per ulp for bf16 / fp16, floored at the dtype's tiny-value spacing) of the larger of |a|, |b| and
    ``scale``. ``scale`` = the TERM scale of the element (``reference_mix(..., return_scale=True)``: sum_c |w_c * normed_c| / hc).

    Why the term scale (E8, formhp-densefix-1026): the output is the mean of hc ROUNDED products; a one-ulp flip of one product (a 1-ulp
    difference of sigmoid / silu / up upstream: ``tl.exp`` = ex2.approx vs the CUDA ``expf``, fp32 dot order) moves the output by ulp(product)
    / hc, whatever the output's own size. Where the branches cancel (|out| << the products) a bound relative to |out| refuses that single
    flip although every intermediate is within one ulp -- the unfused module path shows the same flips against the oracle. Without ``scale``
    the bound is relative to |a|, |b| only (the pre-E8 contract). Note the Triton INTERPRETER truncates fp32 -> bf16 (the GPU rounds to
    nearest even), so the CPU tests of this module run in fp16; bf16 is validated by the boot self-test on the card."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False, f"shape/dtype {tuple(a.shape)}/{a.dtype} vs {tuple(b.shape)}/{b.dtype}"
    af, bf = a.float(), b.float()
    eq = (af == bf).float().mean().item()
    ulp_rel = 2.0 ** (-8 if a.dtype == torch.bfloat16 else -11)
    floor = 2.0 ** (-24 if a.dtype == torch.bfloat16 else -14)
    mag = torch.maximum(af.abs(), bf.abs())
    if scale is not None:
        mag = torch.maximum(mag, scale.to(device=mag.device, dtype=torch.float32))
    tol = max_ulp * ulp_rel * mag + max_ulp * floor
    finite = bool(torch.isfinite(af).all()) and bool(torch.isfinite(bf).all())
    use = ((af - bf).abs() / tol).max().item() if finite else float("inf")
    ok = eq >= min_equal and use <= 1.0 and finite
    return ok, f"equal={eq:.5f} tol_use={use:.3f}"


def hc_fused_on() -> bool:
    """``FLLIPER_FORMHP_HC_FUSED`` (formhp-hcfuse-1031, default ON): the self-tests of the BF16-mixer fused paths (this module's K1/K2 mix and
    hc_read_fused's read) accept a fused path that is AS ACCURATE as today's unfused chain (:func:`as_good_as`). 0 = the old strict
    criterion (>= 99 % of the elements bit-equal), which today's own cuBLAS BF16 chain misses against the fp32 oracle (equal 0.785), so
    every BF16 boot kept the unfused chain."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_HC_FUSED.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): default ON
        v = os.environ.get("FLLIPER_FORMHP_HC_FUSED", "")
        return v.strip().lower() not in ("0", "false", "off", "no")


def hc_prefill_on() -> bool:
    """``FLLIPER_FORMHP_HC_PREFILL_FUSED`` (formhp-hcfuse-1031, default ON): the fused BF16 mix's K2 also serves prefill-size row counts
    (rows > :data:`MAX_ROWS`) with bigger tiles: silu + up GEMM + sigmoid + gate + mean in ONE kernel instead of the up GEMM (a [rows, hc*h]
    output written and read back), the in-place sigmoid, the in-place gate multiply and the mean. 0 = the unfused prefill mix as before."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_HC_PREFILL_FUSED.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): default ON
        v = os.environ.get("FLLIPER_FORMHP_HC_PREFILL_FUSED", "")
        return v.strip().lower() not in ("0", "false", "off", "no")


class ErrStats:
    """Error of one result against the fp32 / fp64 oracle: the largest and the mean absolute error, the largest error in ulps of the
    activation dtype (relative to the larger of |got|, |want|), the contract's ``tol_use`` (4 ulp of the term scale, <= 1 = inside) and the
    fraction of bit-equal elements (reported only)."""

    __slots__ = ("max_abs", "mean_abs", "max_ulp", "use", "eq", "n")

    def __init__(self, got: torch.Tensor, want: torch.Tensor, scale: Optional[torch.Tensor] = None):
        g, w = got.double(), want.double()
        d = (g - w).abs()
        ulp_rel = 2.0 ** (-8 if got.dtype == torch.bfloat16 else -11)
        floor = 2.0 ** (-24 if got.dtype == torch.bfloat16 else -14)
        mag = torch.maximum(g.abs(), w.abs()).clamp_min(floor / ulp_rel)
        self.max_abs = float(d.max()) if d.numel() else 0.0
        self.mean_abs = float(d.mean()) if d.numel() else 0.0
        self.max_ulp = float((d / (ulp_rel * mag)).max()) if d.numel() else 0.0
        _, why = compare(got, want, min_equal=0.0, scale=scale)
        self.use = _use(why)
        self.eq = float((g == w).double().mean()) if d.numel() else 1.0
        self.n = int(d.numel())   # formhp-routerfold-1101: the element count (the mean's one-flip granularity, as_good_as)

    def line(self) -> str:
        return f"max_abs={self.max_abs:.3e} mean_abs={self.mean_abs:.3e} max_ulp={self.max_ulp:.2f} tol_use={self.use:.3f} equal={self.eq:.4f}"


#: slack of :func:`as_good_as` (relative): the mean error, the maximal absolute error (one bf16 ulp), the ulp / tol_use figures
AS_GOOD_MEAN_SLACK = 1.02
AS_GOOD_MAX_SLACK = 1.0 + 2.0 ** -8
AS_GOOD_USE_SLACK = 1.05
#: absolute slack of the differing-elements comparison :func:`as_good_as` falls back to when the chain it replaces is itself outside the
#: contract (one percent of the elements may flip rounding and still count as the same accuracy; a K2 that loses real precision drops far more)
AS_GOOD_EQ_SLACK = 0.01


def as_good_as(fused: "ErrStats", unfused: "ErrStats") -> Tuple[bool, str]:
    """The BF16-mixer acceptance (formhp-hcfuse-1031): inside the contract (``tol_use`` <= 1) AND no worse than today's unfused chain against
    the same oracle on the same inputs -- mean absolute error, maximal absolute error, maximal error in ulps, ``tol_use`` -- each with a
    small slack (:data:`AS_GOOD_MEAN_SLACK` etc.: one bf16 ulp on the maximum). Not a looser threshold: a fused path that is less accurate
    than the chain it replaces fails."""
    tiny = 1e-30
    # formhp-hcpf-1101 (formb229c "FORMHP-HC-MIX BF16 prefill self-test FAILED ... fused tol_use 1.551 > 1 (FUSED ... tol_use=1.551 |
    # UNFUSED ... tol_use=1.551)"): the fixed bound refused the unfused chain itself -- at prefill rows today's cuBLAS chain misses the 4-ulp
    # contract against the fp32 oracle (tol_use 1.551; at decode rows 3.339, HC-READ). The bound is the chain it replaces: inside the
    # contract, OR -- where the unfused chain itself is outside -- no worse than it (the comparisons below); never a non-finite result.
    if not math.isfinite(fused.use):
        return False, f"fused tol_use {fused.use} not finite"
    if fused.use > 1.0 and unfused.use <= 1.0:
        return False, f"fused tol_use {fused.use:.3f} > 1 (the unfused chain is inside: {unfused.use:.3f})"
    # formhp-routerfold-1101 (formb229c "FORMHP-HC-READ router self-test FAILED ... mix less accurate than today's unfused chain rows=48:
    # fused mean_abs 4.922e-06 > unfused 4.810e-06" with max_abs, max_ulp, tol_use and equal=0.9958 IDENTICAL): at ~0.4 % differing elements the
    # mean moves by a few % with ONE rounding flip -- 2 % alone is finer than the mean's own granularity. Allowed beyond it: one element-flip of
    # today's worst size (unfused.max_abs / n), i.e. the fused path may differ from the chain's error by a single worst-sized element.
    if fused.max_abs > unfused.max_abs * AS_GOOD_MAX_SLACK + tiny:
        return False, f"fused max_abs {fused.max_abs:.3e} > unfused {unfused.max_abs:.3e}"
    if fused.max_ulp > unfused.max_ulp * AS_GOOD_USE_SLACK + 0.02:
        return False, f"fused max_ulp {fused.max_ulp:.2f} > unfused {unfused.max_ulp:.2f}"
    if unfused.use <= 1.0:
        n = int(getattr(fused, "n", 0) or getattr(unfused, "n", 0) or 0)
        flip = (unfused.max_abs / n) if n > 0 else 0.0
        if fused.mean_abs > unfused.mean_abs * AS_GOOD_MEAN_SLACK + flip + tiny:
            return False, f"fused mean_abs {fused.mean_abs:.3e} > unfused {unfused.mean_abs:.3e} (+ one flip {flip:.2e}; both inside)"
        if fused.use > unfused.use * AS_GOOD_USE_SLACK + 0.02:
            return False, f"fused tol_use {fused.use:.3f} > unfused {unfused.use:.3f}"
        return True, "ok"
    # The chain it replaces is itself OUTSIDE the contract (formb230n/o 01.11., rows=2048: max_abs AND max_ulp IDENTICAL on both chains --
    # 1.562e-02 / 512.00 -- equal-vs-oracle 0.7689 vs 0.7732, mean_abs moved 2.3 % while no single element moved further from the fp32
    # reference). Inside the contract the mean and tol_use figures judge how far an element sits from the oracle; outside it they are partly
    # bookkeeping about WHICH bf16 rows flip: a K2 that rounds other rows than the chain's shows a different mean at the same worst element.
    # Judge such a case per element on the SAME input: same worst element (the two branches above) PLUS the differing-elements share against
    # the oracle within AS_GOOD_EQ_SLACK -- and BOTH remaining figures stay bounded: the mean only gets the slack the flips can explain
    # (deficit x max_abs, the most the flipped rows can add to it), tol_use keeps its comparison against the chain's figure unchanged.
    # A K2 that loses real precision moves these figures together and beyond the explained part (compare formhp-routerfold-1101's rows=48
    # case above); a K2 that only rounds other rows stays inside every bound here.
    # Every figure keeps a bound here (formhp-hcmixc2-1102, review): the deficit only EXPLAINS the part of the mean that row-flip
    # bookkeeping can move -- the rest is judged as usual, and tol_use keeps its comparison on the deficit path too. Not a loosening:
    # this rejects what is worse against the fp32 reference beyond what the flips can carry.
    deficit = max(0.0, unfused.eq - fused.eq)
    if deficit > AS_GOOD_EQ_SLACK:
        return False, f"fused bit-equal-to-oracle share {fused.eq:.4f} below the chain's {unfused.eq:.4f} minus {AS_GOOD_EQ_SLACK:.2f}"
    mean_bound = unfused.mean_abs * AS_GOOD_MEAN_SLACK + deficit * unfused.max_abs
    if fused.mean_abs > mean_bound + tiny:
        return False, (f"fused mean_abs {fused.mean_abs:.3e} > unfused {unfused.mean_abs:.3e} x {AS_GOOD_MEAN_SLACK} "
                       f"+ deficit {deficit:.4f} x max_abs {unfused.max_abs:.3e} (outside-contract case)")
    if fused.use > unfused.use * AS_GOOD_USE_SLACK + 0.02:
        return False, f"fused tol_use {fused.use:.3f} > unfused {unfused.use:.3f} (outside-contract case)"
    return True, "ok"


class ErrWorst:
    """Worst figures over every (rows, seed) case of a self-test, for the log line."""

    def __init__(self):
        self.f = {"max_abs": 0.0, "mean_abs": 0.0, "max_ulp": 0.0, "use": 0.0}
        self.u = dict(self.f)
        self.n = 0
        self.strict = 0   # cases accepted on the older strict basis (>= 99 % bit-equal) rather than on the error comparison
        self.same = 1.0   # formhp-hcpf-1101: the smallest share of fused outputs bit-equal to the unfused chain's (reported)
        self.launches = 0  # formhp-hcpf-1101: K2 launches the fused calls made (each case must launch: the fused chain RAN)

    def add(self, f: "ErrStats", u: "ErrStats") -> None:
        for k in self.f:
            self.f[k] = max(self.f[k], getattr(f, k))
            self.u[k] = max(self.u[k], getattr(u, k))
        self.n += 1

    def line(self) -> str:
        fmt = lambda d: (f"max_abs={d['max_abs']:.3e} mean_abs={d['mean_abs']:.3e} max_ulp={d['max_ulp']:.2f} tol_use={d['use']:.3f}")  # noqa: E731
        return (f"{self.n} cases ({self.strict} on the strict bit-equal basis, {self.n - self.strict} on the error comparison; K2 launches "
                f"{self.launches}, fused == unfused bit-equal >= {self.same:.4f}), worst vs the fp32 oracle: FUSED {fmt(self.f)} | UNFUSED "
                f"{fmt(self.u)}")


def selftest(
    w_down_nk: torch.Tensor, s_down: torch.Tensor, w_up_nk: torch.Tensor, s_up: torch.Tensor, hc: int, hs: int, *,
    dtype: torch.dtype = torch.bfloat16, rows: Optional[Tuple[int, ...]] = None, unfused=None, seed: int = 20261026, down_fn=None,
    seeds: Optional[Tuple[int, ...]] = None,
) -> Tuple[bool, str]:
    """Fused kernels vs the fp32 oracle (and, at <= 16 rows, vs ``unfused(normed)`` = the module's own quantized path -- the slow path a failed
    self-test keeps) on the device of the weights, with post-norm-like random input, under ``compare`` with the oracle's term scale. "As good as
    the slow path": the unfused path is measured against the same oracle and contract and its worst tol_use is reported beside the fused one in
    the PASS reason; an unfused path that misses the contract is reported as a contract / oracle fault, not as a kernel verdict.
    Synchronises (never inside a capture).

    formhp-hcbf16-1030: ``s_down`` / ``s_up`` None = BF16 mixers -- the kernels are ``fused_hc_mix_bf16`` (K1 = ``down_fn``) and the unfused
    path is compared at EVERY row count (it has no W8A8 lane above 16 rows for BF16 mixers)."""
    dev = w_down_nk.device
    bf16 = s_down is None
    nm = bf16 and hc_fused_on() and unfused is not None   # formhp-hcfuse-1031: "as accurate as today's chain", measured, not a bit-equal quota
    seeds = seeds if seeds is not None else ((0, 1, 2) if nm else (0,))
    if rows is None:   # the production default: the decode windows up to the cap (noise-matched, BF16) or the FP8 rows of before
        rows = NM_ROWS if nm else (1, 8, 16, 48)
    g = torch.Generator(device="cpu").manual_seed(seed)
    worst_f = worst_u = 0.0
    wnm = ErrWorst()
    for T, _sd in [(T, sd) for sd in seeds for T in rows]:
        normed = (torch.randn((T, hc * hs), generator=g) * 1.5).to(dtype).to(dev)
        if bf16:
            k0 = sum(K2_LAUNCHES.values())
            got = fused_hc_mix_bf16(normed, w_down_nk, w_up_nk, hc, hs, down_fn=down_fn)
            if got is not None and sum(K2_LAUNCHES.values()) == k0:
                # formhp-hcpf-1101: a result without a K2 launch is not the fused chain (a fallback would compare the unfused chain to itself)
                return False, f"fused K2 did not run rows={T} (no launch recorded)"
            wnm.launches += sum(K2_LAUNCHES.values()) - k0
        else:
            got = fused_hc_mix_fp8(normed, w_down_nk, s_down, w_up_nk, s_up, hc, hs)
        if got is None:
            return False, f"fused kernels declined rows={T}"
        want, scale = reference_mix(normed, w_down_nk, s_down, w_up_nk, s_up, hc, hs, return_scale=True)
        if nm:
            slow_nm = unfused(normed)
            f_st, u_st = ErrStats(got, want, scale), ErrStats(slow_nm, want, scale)
            wnm.add(f_st, u_st)
            if got.shape == slow_nm.shape:
                wnm.same = min(wnm.same, float((got.view(-1) == slow_nm.view(-1).to(got.dtype)).double().mean()))
            ok_nm, why_nm = as_good_as(f_st, u_st)
            if not ok_nm:
                # the older strict basis stays valid where today's chain is itself exact: >= 99 % bit-equal to the oracle AND to the unfused chain
                if compare(got, want, scale=scale)[0] and compare(got, slow_nm, scale=scale)[0]:
                    wnm.strict += 1
                else:
                    same_now = float((got.view(-1) == slow_nm.view(-1).to(got.dtype)).double().mean()) if got.shape == slow_nm.shape else -1.0
                    return False, (f"fused mix less accurate than the unfused chain rows={T}: {why_nm} (FUSED {f_st.line()} | UNFUSED {u_st.line()}"
                                   f"; fused == unfused bit-equal {same_now:.4f} -- below 1 where both take the same K1 means K2 itself differs, a "
                                   f"share near 1 with different errors means the two chains' GEMMs ran at different M)")
            continue
        ok, why = compare(got, want, scale=scale)
        worst_f = max(worst_f, _use(why))
        slow = unfused(normed) if (unfused is not None and (T <= 16 or bf16)) else None
        if slow is not None:
            ok_u, why_u = compare(slow, want, scale=scale)
            worst_u = max(worst_u, _use(why_u))
            if not ok_u:
                return False, f"the unfused module path itself misses the oracle contract rows={T}: {why_u} (contract / oracle, not the kernels)"
        if not ok:
            return False, f"vs oracle rows={T}: {why}"
        if slow is not None:
            ok, why = compare(got, slow, scale=scale)
            if not ok:
                return False, f"vs the unfused module path rows={T}: {why}"
    if nm:
        return True, f"ok (as accurate as the unfused chain, FLLIPER_FORMHP_HC_FUSED): {wnm.line()}"
    return True, f"ok: vs oracle worst tol_use fused={worst_f:.3f} unfused={worst_u:.3f}"


def _use(why: str) -> float:
    try:
        return float(why.rsplit("tol_use=", 1)[1].split()[0])
    except (IndexError, ValueError):
        return float("inf")
