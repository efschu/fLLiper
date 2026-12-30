# SPDX-License-Identifier: Apache-2.0
"""Form B host: online BF16 -> INT8 with one scale per 32 weights (Q8_0 style) of the dense set and / or the lm_head,
served W8A16 by vLLM's GPTQ-Marlin kernel (formhp-int8g32-1030; a MEASUREMENT switch, never the default).

Selected only by
``FLLIPER_FORMHP_DENSE_QUANT=int8g32`` / ``FLLIPER_FORMHP_HEAD_QUANT=int8g32`` (launcher ``--formhp-dense-quant`` /
``--formhp-head-quant int8g32``, profile ``NF_FORMB_DENSE_QUANT`` / ``NF_FORMB_HEAD_QUANT``); the default is BF16 as
shipped (formhp-densebf16-1030; the FP8 method ``formhp_dense_fp8`` is the other measurement switch).

Scheme (per output row n, per group g of 32 consecutive input columns, symmetric, no zero point -- llama.cpp Q8_0
with a BF16 instead of an FP16 scale, because the Marlin kernel multiplies the scale in the activation dtype):
    s[n, g]  = bf16_rn(max |w[n, 32g:32g+32]| / 127)        (stored scale; floored for an all-zero group)
    q[n, k]  = clamp(round_half_even(w[n, k] / float(s[n, g])), -128, 127)
    w_hat    = q * s                                          (the codes are graded against the STORED scale)
Error bound (asserted by test on synthetic and real checkpoint tensors):
    |w_hat - w| <= s * (1/2 + 2**-16)
  the 1/2 is the integer rounding; a rounded-down scale can push |w/s| to 127 * (1 + 2**-9) = 127.25 < 127.5, so the
  clamp never bites on the positive side; 2**-16 covers the fp32 divide. The Marlin kernel dequantises q exactly
  (|q| <= 128 fits bf16) and multiplies by s in bf16: one more rounding of |w_hat| * 2**-9 at most -- that is the
  kernel's W8A16 contract, emulated by ``dequantize_marlin_semantics`` (the offline error script uses it).
Bytes: 1 B per weight + 2 B per 32 weights = 1.0625 B / weight (FP8 per channel: 1 B + 4 B per row).

Kernel: the vendored GPTQ-Marlin (``jit_kernel/csrc/gemm/marlin/gptq_marlin.cuh``, vLLM, Apache-2.0) with
``scalar_types.uint8b128`` and ``group_size = 32`` (``group_blocks = 2``; instantiated by ``COMMON_GET_IF(kU8B128)``
for both fp16 and bf16, gated only below sm_80 -- sm_86 and sm_120 build it, one JIT module per arch). Kernel shape
limits: N % 64 (``min_thread_n``) and K % 64 (``min_thread_k``; the Python-side ``verify_marlin_supports_shape`` asks
128, stricter than the kernel), K % 32 for the groups. Every module of the NF dense set fits (the hyper-connection
``input_mix_weight_up`` has K = 320 = 5 x 64: served by the kernel's thread_k 64 configurations).

Load path -- why the codes are NOT born in the Marlin layout: every merging / sharding / padding rule of a module
(QKV, merged GDN in_proj, gate_up, the GDN packed-checkpoint wrapper, the vocab-padded lm_head) is written for
row-indexed [out, in] parameters. So the weight is born int8 [out, in] and the scale bf16 [out, in / 32], both
``output_dim = 0`` (the FP8 method's trick: the module's own loader places codes and scales with the same shard
arguments), the BF16 checkpoint tensor is quantised IN THE LOADER on its own device (the safetensors stream: CPU), and
``process_weights_after_loading`` repacks the finished module IN PLACE: one D2H copy of the codes and scales, the
Marlin permutation + 4-per-int32 pack on the CPU (vLLM's ``marlin_weights`` reference, chunked along N), one H2D copy
back into the SAME storage (int8 [N, K] and int32 [K/16, 4N] have the same bytes, so do bf16 [N, K/32] and
[K/32, N]). No byte is ever allocated on the card for the repack -- the Form B weight-chunk tag pools never hand a
freed block back (formhp-w WP11d), the same reason the FP8 method quantises in the loader.

Lanes: W8A16 at every row count (decode, verify, draft, prefill) -- for dense +
head is W8A16 in decode AND prefill. The FP8-only fused paths (HC fused mix / HC read, GDN in/out fused, the FP8
autotuner) key on ``_formhp_dense_fp8`` / ``FormhpDenseFp8LinearMethod`` and decline for this method; those modules
run their unfused chain through ``apply``.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from flliper.srt.layers.quantization.base_config import LinearMethodBase

GROUP = 32
QMAX = 127
#: Marlin kernel shape floors (jit_kernel/csrc/gemm/marlin/marlin.cuh min_thread_n / min_thread_k).
MARLIN_MIN_N = 64
MARLIN_MIN_K = 64
#: Marlin tile (gptq_marlin.cuh device::marlin::tile_size) and the 8-bit pack factor into int32.
MARLIN_TILE = 16
PACK = 4
#: Scale floor for an all-zero group (a bf16-representable normal; dequant gives exact zeros).
_ZERO_SCALE = 2.0**-60
#: Rows per quantiser step / output columns per repack step: bound the fp32 / int64 temporaries, change no code.
QUANT_CHUNK_ROWS = 8192
REPACK_CHUNK_N = 4096
#: |w_hat - w| <= s * BOUND_SCALE_FRAC (module docstring).
BOUND_SCALE_FRAC = 0.5 + 2.0**-16
_FLOAT_SOURCES = (torch.bfloat16, torch.float16, torch.float32)


# ------------------------------------------------------------------------------------------------ quantiser (CPU/GPU)
def quantize_int8_g32(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """One BF16/FP16/FP32 [out, in] tensor -> (int8 codes [out, in], bf16 scales [out, in/32]). Row blocks of
    ``QUANT_CHUNK_ROWS`` (each row is quantised alone, so chunking changes no code)."""
    if w.ndim != 2:
        raise ValueError(f"int8g32 needs a 2-D [out, in] tensor, got {tuple(w.shape)}")
    if w.dtype not in _FLOAT_SOURCES:
        raise ValueError(f"int8g32 input must be bf16/fp16/fp32, got {w.dtype}")
    n, k = w.shape
    if k % GROUP:
        raise ValueError(f"int8g32: in = {k} is not a multiple of the group {GROUP}")
    codes = torch.empty((n, k), dtype=torch.int8, device=w.device)
    scales = torch.empty((n, k // GROUP), dtype=torch.bfloat16, device=w.device)
    for r0 in range(0, n, QUANT_CHUNK_ROWS):
        r1 = min(n, r0 + QUANT_CHUNK_ROWS)
        g = w[r0:r1].to(torch.float32).reshape(r1 - r0, k // GROUP, GROUP)
        s = (g.abs().amax(dim=-1) / QMAX).clamp_min(_ZERO_SCALE).to(torch.bfloat16)
        q = torch.round(g / s.to(torch.float32).unsqueeze(-1)).clamp_(-128, 127)
        codes[r0:r1].copy_(q.reshape(r1 - r0, k).to(torch.int8))
        scales[r0:r1].copy_(s)
    return codes, scales


def dequantize_int8_g32(codes: torch.Tensor, scales: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact w_hat = q * s in fp32 (the scheme), cast to ``out_dtype``."""
    n, k = codes.shape
    w = codes.to(torch.float32).reshape(n, k // GROUP, GROUP) * scales.to(torch.float32).unsqueeze(-1)
    return w.reshape(n, k).to(out_dtype)


def dequantize_marlin_semantics(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """What the Marlin W8A16 kernel multiplies with: bf16(q) * bf16(s) rounded to bf16 per element (fp32 accumulate
    after that). The reference for the kernel-side error (offline script, tests)."""
    n, k = codes.shape
    w = (codes.to(torch.float32).reshape(n, k // GROUP, GROUP) * scales.to(torch.float32).unsqueeze(-1)).to(torch.bfloat16)
    return w.reshape(n, k)


def elementwise_bound(scales: torch.Tensor, k: int) -> torch.Tensor:
    """[out, in] bound of |w_hat - w| (the stored-scale grading; module docstring)."""
    return (scales.to(torch.float32) * BOUND_SCALE_FRAC).repeat_interleave(GROUP, dim=1)[:, :k]


def marlin_shape_ok(out_features: int, in_features: int) -> Optional[str]:
    """None when the Marlin uint8b128 / group-32 kernel takes [out, in]; else the named reason."""
    if out_features % MARLIN_MIN_N:
        return f"out = {out_features} is not a multiple of Marlin min_thread_n {MARLIN_MIN_N}"
    if in_features % MARLIN_MIN_K:
        return f"in = {in_features} is not a multiple of Marlin min_thread_k {MARLIN_MIN_K}"
    if in_features % GROUP:
        return f"in = {in_features} is not a multiple of the group {GROUP}"
    return None


# ------------------------------------------------------------------------------------------------ Marlin layout (CPU)
# Adapted from vLLM (Apache-2.0) model_executor/layers/quantization/utils/marlin_utils_test.py
# (get_weight_perm, marlin_permute_weights, marlin_weights; in this tree python/flliper/test/test_marlin_utils.py),
# vectorised and chunked along N: a column block [n0, n1) with n0, n1 multiples of 64 is a contiguous column block
# [4*n0, 4*n1) of every packed row (one permutation group = 1024 values = four 16x16 tiles = 64 columns).
_PERM_CACHE: dict = {}


def marlin_weight_perm(num_bits: int = 8) -> torch.Tensor:
    if num_bits in _PERM_CACHE:
        return _PERM_CACHE[num_bits]
    perm_list: List[int] = []
    for i in range(32):
        perm1: List[int] = []
        col = i // 4
        for block in (0, 1):
            for row in (2 * (i % 4), 2 * (i % 4) + 1, 2 * (i % 4 + 4), 2 * (i % 4 + 4) + 1):
                perm1.append(16 * row + col + 8 * block)
        for j in range(4):
            perm_list.extend(p + 256 * j for p in perm1)
    perm = torch.tensor(perm_list, dtype=torch.long)
    if num_bits == 8:
        interleave = torch.tensor([0, 2, 1, 3])
    elif num_bits == 4:
        interleave = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7])
    else:
        raise ValueError(f"num_bits must be 4 or 8, got {num_bits}")
    perm = perm.reshape(-1, interleave.numel())[:, interleave].reshape(-1)
    _PERM_CACHE[num_bits] = perm
    return perm


def marlin_pack_int8(codes: torch.Tensor, chunk_n: int = REPACK_CHUNK_N) -> torch.Tensor:
    """int8 codes [N, K] (row = output) -> Marlin uint8b128 qweight int32 [K/16, N*16/4] on the codes' device."""
    n, k = codes.shape
    if n % MARLIN_MIN_N or k % MARLIN_TILE:
        raise ValueError(f"Marlin repack needs N % {MARLIN_MIN_N} and K % {MARLIN_TILE}, got [{n}, {k}]")
    chunk_n = max(MARLIN_MIN_N, (int(chunk_n) // MARLIN_MIN_N) * MARLIN_MIN_N)
    perm = marlin_weight_perm(8).to(codes.device)
    out = torch.empty((k // MARLIN_TILE, n * MARLIN_TILE // PACK), dtype=torch.int32, device=codes.device)
    for n0 in range(0, n, chunk_n):
        n1 = min(n, n0 + chunk_n)
        nb = n1 - n0
        q = (codes[n0:n1].to(torch.int64) + 128).t()  # [K, nb], uint8b128: stored = q + 128
        q = q.reshape(k // 16, 16, nb // 16, 16).permute(0, 2, 1, 3).reshape(k // 16, nb * 16)
        q = q.reshape(-1, perm.numel())[:, perm].reshape(k // 16, nb * 4, PACK)
        p = q[..., 0] | (q[..., 1] << 8) | (q[..., 2] << 16) | (q[..., 3] << 24)
        out[:, n0 * 4: n1 * 4] = torch.where(p >= 2**31, p - 2**32, p).to(torch.int32)
    return out


def marlin_unpack_int8(packed: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """Inverse of :func:`marlin_pack_int8` (tests / the census): int32 [K/16, 4N] -> int8 codes [N, K]."""
    perm = marlin_weight_perm(8).to(packed.device)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel(), device=packed.device)
    p = packed.to(torch.int64) & 0xFFFFFFFF
    q = torch.stack([(p >> (8 * i)) & 0xFF for i in range(PACK)], dim=-1).reshape(k // 16, n * 16)
    q = q.reshape(-1, perm.numel())[:, inv].reshape(k // 16, n // 16, 16, 16).permute(0, 2, 1, 3).reshape(k, n)
    return (q - 128).t().contiguous().to(torch.int8)


def marlin_scales(scales_rows: torch.Tensor, k: int) -> torch.Tensor:
    """bf16 scales [N, K/32] (row = output) -> Marlin's permuted [K/32, N]."""
    from flliper.srt.layers.quantization.marlin_utils import marlin_permute_scales

    n = scales_rows.shape[0]
    return marlin_permute_scales(scales_rows.t().contiguous(), k, n, GROUP)


def marlin_unscales(scales_marlin: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """Inverse of :func:`marlin_scales`: [K/32, N] permuted -> [N, K/32]."""
    from flliper.srt.layers.quantization.marlin_utils import get_scale_perms

    perm = torch.tensor(get_scale_perms()[0], dtype=torch.long, device=scales_marlin.device)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel(), device=scales_marlin.device)
    s = scales_marlin.reshape(-1, perm.numel())[:, inv].reshape(k // GROUP, n)
    return s.t().contiguous()


# ------------------------------------------------------------------------------------------------ the linear method
class FormhpDenseInt8G32LinearMethod(LinearMethodBase):
    """W8A16 INT8 group-32 linear method of the Form B host's dense set / lm_head (BF16 checkpoint quantised in the
    loader, Marlin layout after the load, GPTQ-Marlin uint8b128 GEMM)."""

    #: Census / log label (FORMHP-DENSE-FP8 census, FORMHP-PRECISION).
    label = "formhp-dense-int8g32"
    precision = "int8g32"

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        from flliper.srt.layers.parameter import ModelWeightParameter

        weight_loader = extra_weight_attrs.get("weight_loader")
        if weight_loader is None:
            raise RuntimeError(
                f"formhp dense int8g32: {getattr(layer, 'prefix', type(layer).__name__)} has no weight loader to wrap "
                "(the BF16 checkpoint tensor would be cast to int8 without a scale)"
            )
        rows, k = sum(output_partition_sizes), int(input_size_per_partition)
        if k % GROUP:
            raise RuntimeError(f"formhp dense int8g32: in = {k} is not a multiple of the group {GROUP}")
        self.logical_widths = output_partition_sizes
        weight = ModelWeightParameter(
            data=torch.empty(rows, k, dtype=torch.int8), input_dim=1, output_dim=0, weight_loader=weight_loader)
        layer.register_parameter("weight", weight)
        scale = ModelWeightParameter(
            data=torch.empty(rows, k // GROUP, dtype=torch.bfloat16), input_dim=1, output_dim=0,
            weight_loader=weight_loader)
        layer.register_parameter("weight_scale", scale)
        # zero-initialised: a padded vocab row (lm_head) that no checkpoint row reaches keeps code 0 / scale 0 = logit 0
        weight.data.zero_()
        scale.data.zero_()

        def load_quantised(param, loaded_weight: torch.Tensor, *args, **kwargs):
            if loaded_weight.dtype not in _FLOAT_SOURCES:
                return weight_loader(param, loaded_weight, *args, **kwargs)
            codes, scales = quantize_int8_g32(loaded_weight)
            weight_loader(param, codes, *args, **kwargs)
            weight_loader(scale, scales, *args, **kwargs)

        load_quantised.formhp_dense_int8g32 = True  # the tests (and the census) find the wrapper by this mark
        weight._weight_loader = load_quantised
        layer._formhp_dense_int8g32 = True
        layer._formhp_int8g32_shape = (rows, k)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Repack the loaded row-indexed codes / scales into the Marlin layout IN THE SAME STORAGE (module docstring):
        D2H, CPU permute + pack, H2D into a view of the same bytes. No card allocation besides the 4-byte-per-SM
        workspace. Pre-builds the JIT GEMM module on a CUDA device (never inside a graph capture)."""
        if getattr(layer, "_formhp_int8g32_packed", False):
            return
        w, s = layer.weight, layer.weight_scale
        n, k = int(w.shape[0]), int(w.shape[1])
        why = marlin_shape_ok(n, k)
        if why is not None:
            raise RuntimeError(f"formhp dense int8g32 {getattr(layer, 'prefix', '?')}: {why}")
        codes_cpu = w.data.to("cpu", copy=True)
        scales_cpu = s.data.to("cpu", copy=True)
        packed = marlin_pack_int8(codes_cpu)
        sc = marlin_scales(scales_cpu, k)
        wview = w.data.view(torch.int32).view(k // MARLIN_TILE, n * MARLIN_TILE // PACK)
        sview = s.data.view(k // GROUP, n)
        wview.copy_(packed)
        sview.copy_(sc)
        layer.weight = torch.nn.Parameter(wview, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(sview, requires_grad=False)
        dev = wview.device
        layer._formhp_int8g32_n_k = (n, k)
        layer._formhp_int8g32_packed = True
        if dev.type == "cuda":
            from flliper.srt.layers.quantization.marlin_utils import marlin_make_workspace

            layer.workspace = marlin_make_workspace(dev)
            layer._formhp_int8g32_empty = torch.empty(0, dtype=torch.int32, device=dev)
            from flliper.jit_kernel.gptq_marlin import _jit_gptq_marlin_module

            _jit_gptq_marlin_module(torch.bfloat16)  # JIT build at load, never at the first (captured) call
        else:
            layer.workspace = None
            layer._formhp_int8g32_empty = torch.empty(0, dtype=torch.int32)

    def dequantized_weight(self, layer: torch.nn.Module, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """[out, in] weight the kernel multiplies with (Marlin semantics), from the packed state (CPU fallback, tests)."""
        n, k = layer._formhp_int8g32_n_k
        codes = marlin_unpack_int8(layer.weight.data.to("cpu"), n, k)
        scales = marlin_unscales(layer.weight_scale.data.to("cpu"), n, k)
        return dequantize_marlin_semantics(codes, scales).to(dtype).to(layer.weight.device)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        n, k = layer._formhp_int8g32_n_k
        if not x.is_cuda:
            return F.linear(x, self.dequantized_weight(layer, x.dtype), bias)
        from flliper.srt.layers.quantization.marlin_utils import apply_gptq_marlin_linear, scalar_types

        sdt = layer.weight_scale.dtype
        xin = x if x.dtype == sdt else x.to(sdt)
        if not xin.is_contiguous():
            xin = xin.contiguous()
        empty = layer._formhp_int8g32_empty
        y = apply_gptq_marlin_linear(
            input=xin, weight=layer.weight, weight_scale=layer.weight_scale, weight_zp=empty, g_idx=empty,
            g_idx_sort_indices=empty, workspace=layer.workspace, wtype=scalar_types.uint8b128,
            output_size_per_partition=n, input_size_per_partition=k, is_k_full=True,
            bias=None if bias is None else bias.to(sdt))
        return y if y.dtype == x.dtype else y.to(x.dtype)


def held_bytes(layer: torch.nn.Module) -> int:
    """Bytes the module holds for its weight (codes + scales; same before and after the repack)."""
    w, s = getattr(layer, "weight", None), getattr(layer, "weight_scale", None)
    return (0 if w is None else w.numel() * w.element_size()) + (0 if s is None else s.numel() * s.element_size())
