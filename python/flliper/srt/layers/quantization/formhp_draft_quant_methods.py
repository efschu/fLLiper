# SPDX-License-Identifier: Apache-2.0
"""Form B drafter: the four linear methods of ``FLLIPER_FORMHP_DRAFT_QUANT`` (formhp-draftq-1030, measurement only).

Chosen per module by ``formhp_draft_quant.draft_quant_method`` while the Form B host builds its DFlash2 draft model;
never selected by a checkpoint's quant config, never armed at the default ``bf16``. Every class is a FINISHED method of
the tree with one addition -- where the checkpoint's BF16 becomes 8 bit: the ``weight`` parameter's loader quantises
each incoming tensor (per shard of a merged module) and hands the codes to the weight's own loader and the per-row
scales to the scale parameter's own loader with the SAME shard arguments (both parameters are row-indexed,
``output_dim=0``, so every sharding / merging rule applies to both unchanged) -- the construction of the dense set's
``formhp_dense_fp8.FormhpDenseFp8LinearMethod``. No BF16 copy of a quantised linear is allocated on the card.

* ``FormhpDraftFp8W8A8Method``  -- ``W8A8Fp8LinearMethod`` (serialized FP8, per-channel), ``apply`` = its cutlass
  ``fp8_scaled_mm`` with a dynamic per-token e4m3 activation at EVERY row count (the dense set's W8A16 GEMV lane for
  <= 16 rows is deliberately NOT taken: this mode measures W8A8).
* ``FormhpDraftFp8MarlinMethod`` -- same e4m3 codes (formed against the bf16 scale the kernel uses), repacked by
  ``prepare_fp8_layer_for_marlin``; ``apply`` = ``apply_fp8_marlin_linear`` (bf16 activation, W8A16).
* ``FormhpDraftInt8W8A8Method`` -- ``W8A8Int8LinearMethod``: int8 per-channel weight, ``per_token_quant_int8`` +
  sgl-kernel ``int8_scaled_mm``.
* ``FormhpDraftInt8MarlinMethod`` -- symmetric int8 codes (against the bf16 scale) + 128 = GPTQ ``uint8b128``, packed
  4 per int32 along K, ``gptq_marlin_repack(num_bits=8)``, channelwise scales ``marlin_permute_scales``; ``apply`` =
  ``apply_gptq_marlin_linear`` (bf16 activation, W8A16).

All four are CUDA-graph safe in the sense the draft decode capture needs: no host sync, no autotune, no allocation
that depends on data (Marlin's lock workspace is allocated at load); the first call of each shape is the eager warmup
before capture (JIT / Triton compile there).
"""

from __future__ import annotations

from typing import List, Optional

import torch
from torch.nn import Parameter

from flliper.srt.layers.quantization.base_config import LinearMethodBase
from flliper.srt.layers.quantization.w8a8_fp8 import W8A8Fp8Config, W8A8Fp8LinearMethod
from flliper.srt.layers.quantization.w8a8_int8 import W8A8Int8Config, W8A8Int8LinearMethod

_FLOAT_SOURCES = (torch.bfloat16, torch.float16, torch.float32)


def wrap_quantising_loader(layer: torch.nn.Module, mode: str) -> None:
    """Make ``layer.weight``'s loader quantise a float checkpoint tensor with the quantiser of ``mode``; the scales go to
    ``layer.weight_scale``'s loader. The scale parameter is marked ``formhp_derived`` (it has no checkpoint name; the
    DFlash loader's unloaded-parameter check exempts it -- it is written whenever its weight is)."""
    from flliper.srt import formhp_draft_quant as dq

    weight, scale = layer.weight, layer.weight_scale
    weight_loader, scale_loader = weight.weight_loader, scale.weight_loader
    if weight_loader is None or scale_loader is None:
        raise RuntimeError(
            f"formhp draft quant {mode}: {getattr(layer, 'prefix', type(layer).__name__)} has no weight loader to wrap "
            "(the BF16 checkpoint tensor would be cast without a scale)"
        )

    def load_quantised(param, loaded_weight: torch.Tensor, *args, **kwargs):
        if loaded_weight.dtype not in _FLOAT_SOURCES:
            return weight_loader(param, loaded_weight, *args, **kwargs)  # already 8 bit / a side tensor: as is
        codes, scales = dq.quantize_for_mode(loaded_weight, mode)
        weight_loader(param, codes, *args, **kwargs)
        scale_loader(scale, scales.unsqueeze(1), *args, **kwargs)

    load_quantised.formhp_draft_quant = mode
    weight._weight_loader = load_quantised
    scale.formhp_derived = True
    layer._formhp_draft_quant = mode


def _rows(x: torch.Tensor) -> int:
    return 1 if x.dim() == 1 else x.numel() // max(1, x.shape[-1])


# ------------------------------------------------------------------------------------------------------------- FP8
class FormhpDraftFp8W8A8Method(W8A8Fp8LinearMethod):
    """FP8 W8A8: per-channel e4m3 weight x dynamic per-token e4m3 activation, cutlass ``fp8_scaled_mm``."""

    mode = "fp8_w8a8"

    def __init__(self):
        super().__init__(W8A8Fp8Config(is_checkpoint_fp8_serialized=True))

    def create_weights(self, layer: torch.nn.Module, input_size_per_partition: int, output_partition_sizes: List[int],
                       input_size: int, output_size: int, params_dtype: torch.dtype, **extra_weight_attrs):
        super().create_weights(layer, input_size_per_partition, output_partition_sizes, input_size, output_size,
                               params_dtype, **extra_weight_attrs)
        layer.orig_dtype = params_dtype
        wrap_quantising_loader(layer, self.mode)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        return super().apply(layer, x if x.is_contiguous() else x.contiguous(), bias)


class FormhpDraftFp8MarlinMethod(FormhpDraftFp8W8A8Method):
    """FP8 W8A16: the same e4m3 codes (bf16 scale), Marlin FP8 (``gptq_marlin_gemm`` kFE4M3fn, channelwise)."""

    mode = "fp8_w8a16"

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)  # weight -> [K, N] view, scale [N, 1] fp32
        from flliper.srt.layers.quantization.marlin_utils_fp8 import prepare_fp8_layer_for_marlin

        if not hasattr(layer, "orig_dtype"):
            layer.orig_dtype = torch.bfloat16
        prepare_fp8_layer_for_marlin(layer, size_k_first=True)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        from flliper.srt.layers.quantization.marlin_utils_fp8 import apply_fp8_marlin_linear

        return apply_fp8_marlin_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            workspace=layer.workspace,
            size_n=layer.output_size_per_partition,
            size_k=layer.input_size_per_partition,
            bias=bias,
        )


# ------------------------------------------------------------------------------------------------------------ INT8
class FormhpDraftInt8W8A8Method(W8A8Int8LinearMethod):
    """INT8 W8A8: per-channel int8 weight x dynamic per-token int8 activation, sgl-kernel ``int8_scaled_mm``."""

    mode = "int8_w8a8"

    def __init__(self):
        super().__init__(W8A8Int8Config({}))

    def create_weights(self, layer: torch.nn.Module, input_size_per_partition: int, output_partition_sizes: List[int],
                       input_size: int, output_size: int, params_dtype: torch.dtype, **extra_weight_attrs):
        super().create_weights(layer, input_size_per_partition, output_partition_sizes, input_size, output_size,
                               params_dtype, **extra_weight_attrs)
        layer.orig_dtype = params_dtype
        wrap_quantising_loader(layer, self.mode)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        return super().apply(layer, x if x.is_contiguous() else x.contiguous(), bias)  # per_token_quant_int8 asserts


def pack_int8_codes_gptq(codes_nk: torch.Tensor) -> torch.Tensor:
    """Symmetric int8 codes [N, K] -> GPTQ ``uint8b128`` packed int32 [K // 4, N] (4 codes per int32 along K, the
    lowest K index in the lowest byte) -- ``quantization.utils.pack_rows(q + 128, 8, K, N)`` on the device, without the
    numpy round trip."""
    if codes_nk.dtype != torch.int8 or codes_nk.ndim != 2:
        raise ValueError(f"expected int8 [N, K] codes, got {codes_nk.dtype} {tuple(codes_nk.shape)}")
    n, k = codes_nk.shape
    if k % 4:
        raise ValueError(f"K={k} is not a multiple of 4 (GPTQ 8-bit packing)")
    u = (codes_nk.to(torch.int32) + 128).t().contiguous()  # [K, N], values 1..255
    u = u.view(k // 4, 4, n)
    packed = u[:, 0] | (u[:, 1] << 8) | (u[:, 2] << 16) | (u[:, 3] << 24)  # int32 wraps for the top byte >= 128
    return packed.contiguous()


class FormhpDraftInt8MarlinMethod(FormhpDraftInt8W8A8Method):
    """INT8 W8A16: symmetric int8 codes (bf16 scale) as GPTQ ``uint8b128``, GPTQ-Marlin 8 bit, channelwise."""

    mode = "int8_w8a16"

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from flliper.jit_kernel.gptq_marlin_repack import gptq_marlin_repack
        from flliper.srt.layers.quantization.marlin_utils import (
            marlin_make_empty_g_idx,
            marlin_make_empty_zp,
            marlin_make_workspace,
            marlin_permute_scales,
        )

        n, k = int(layer.output_size_per_partition), int(layer.input_size_per_partition)
        codes = layer.weight.data
        if tuple(codes.shape) != (n, k) or codes.dtype != torch.int8:
            raise RuntimeError(
                f"formhp draft int8_w8a16: {getattr(layer, 'prefix', '?')} weight {codes.dtype} {tuple(codes.shape)} "
                f"!= int8 ({n}, {k})")
        device = codes.device
        orig_dtype = getattr(layer, "orig_dtype", torch.bfloat16)
        qweight = pack_int8_codes_gptq(codes)
        layer.weight = None  # the [N, K] codes die before the Marlin survivor is born (same byte count)
        del codes
        marlin_q = gptq_marlin_repack(
            b_q_weight=qweight, perm=torch.empty(0, dtype=torch.int, device=device), size_k=k, size_n=n, num_bits=8)
        del qweight
        layer.weight = Parameter(marlin_q, requires_grad=False)
        s = layer.weight_scale.data.reshape(1, n).to(orig_dtype)
        layer.weight_scale = Parameter(marlin_permute_scales(s, size_k=k, size_n=n, group_size=-1),
                                       requires_grad=False)
        layer.workspace = marlin_make_workspace(device)
        layer.g_idx = marlin_make_empty_g_idx(device)
        layer.g_idx_sort_indices = marlin_make_empty_g_idx(device)
        layer.weight_zp = marlin_make_empty_zp(device)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        from flliper.srt.layers.quantization.marlin_utils import apply_gptq_marlin_linear
        from flliper.srt.layers.quantization.utils import get_scalar_types

        _st, scalar_types = get_scalar_types()
        return apply_gptq_marlin_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            weight_zp=layer.weight_zp,
            g_idx=layer.g_idx,
            g_idx_sort_indices=layer.g_idx_sort_indices,
            workspace=layer.workspace,
            wtype=scalar_types.uint8b128,
            output_size_per_partition=layer.output_size_per_partition,
            input_size_per_partition=layer.input_size_per_partition,
            is_k_full=True,
            bias=bias,
        )


class FormhpDraftInt8G32Method(LinearMethodBase):
    """INT8 with one FP16 scale per 32 weights of a row x BF16 activation (pd-v100 1223): ``jit_kernel/q8g32_rows``, codes and scales as they are loaded, no repack, no workspace. Of a q/k/v projection the K
    and V rows stay BF16 as shipped too (``kv_weight_bf16``, on the host): the fused context K/V stacks them (``dflash_utils.dflash_kv_rows``)."""

    mode = "int8g32_w8a16"

    def create_weights(self, layer: torch.nn.Module, input_size_per_partition: int, output_partition_sizes: List[int], input_size: int, output_size: int, params_dtype: torch.dtype,
                       **extra_weight_attrs):
        from flliper.jit_kernel import q8g32_rows as q8
        from flliper.srt.layers.parameter import ModelWeightParameter

        loader = extra_weight_attrs.get("weight_loader")
        name = getattr(layer, "prefix", type(layer).__name__)
        if loader is None:
            raise RuntimeError(f"formhp draft quant {self.mode}: {name} has no weight loader to wrap (the BF16 checkpoint tensor would be cast without a scale)")
        n, k = sum(output_partition_sizes), int(input_size_per_partition)
        why = q8.unfit(n, k)
        if why is not None:
            raise RuntimeError(f"formhp draft quant {self.mode}: {name}: {why}")
        weight = ModelWeightParameter(data=torch.empty(n, k, dtype=torch.int8), input_dim=1, output_dim=0, weight_loader=loader)
        scale = ModelWeightParameter(data=torch.empty(n, k // q8.GROUP, dtype=torch.float16), input_dim=1, output_dim=0, weight_loader=loader)
        layer.register_parameter("weight", weight)
        layer.register_parameter("weight_scale", scale)
        kv = {}

        def load_quantised(param, loaded_weight: torch.Tensor, *args, **kwargs):
            if loaded_weight.dtype not in _FLOAT_SOURCES:
                return loader(param, loaded_weight, *args, **kwargs)
            codes, scales = q8.quantize(loaded_weight)
            loader(param, codes, *args, **kwargs)
            loader(scale, scales, *args, **kwargs)
            shard = args[0] if args else kwargs.get("loaded_shard_id")
            if shard in ("k", "v"):
                kv[shard] = loaded_weight.detach().to("cpu", torch.bfloat16, copy=True)
                if len(kv) == 2:
                    layer.kv_weight_bf16 = torch.cat((kv["k"], kv["v"]))

        load_quantised.formhp_draft_quant = self.mode
        weight._weight_loader = load_quantised
        scale.formhp_derived = True
        layer._formhp_draft_quant = self.mode

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.weight = Parameter(layer.weight.data, requires_grad=False)
        layer.weight_scale = Parameter(layer.weight_scale.data, requires_grad=False)
        if layer.weight.is_cuda:
            from flliper.jit_kernel import q8g32_rows as q8

            q8._jit_module()                    # built / loaded here, never at the first (captured) call

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        from flliper.jit_kernel import q8g32_rows as q8

        if not x.is_cuda:
            return torch.nn.functional.linear(x.float(), q8.dequantize(layer.weight, layer.weight_scale), None if bias is None else bias.float()).to(x.dtype)
        rows = x.reshape(-1, x.shape[-1])
        rows = rows if rows.dtype == torch.bfloat16 and rows.is_contiguous() else rows.to(torch.bfloat16).contiguous()
        y = q8.mm(rows, layer.weight, layer.weight_scale).reshape(*x.shape[:-1], -1)
        y = y if bias is None else y + bias
        return y if y.dtype == x.dtype else y.to(x.dtype)
