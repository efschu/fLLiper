# Adapted from vllm-project/vllm ``CompressedTensorsW4A4Nvfp4MoE`` (in this tree: ``compressed_tensors_w4a4_nvfp4_moe.py``, the parameter names and the
# ``1 / weight_global_scale`` inversion) and the W4A16 NVFP4 Marlin MoE of vllm-project/vllm PR 30906 (closed unmerged; weight-only NVFP4 MoE through
# Marlin, MMLU-Pro of Qwen3-30B-A3B: BF16 0.692, NVFP4 W4A4 0.6499, NVFP4 W4A16 0.6815), Apache-2.0
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""formhp-ctnv-1031: compressed-tensors NVFP4 experts (``nvfp4-pack-quantized``) = Marlin W4A16, the checkpoint's bytes and scales.

The rule (31.10.2026): Form B is
ONE generic path, the formats differ only in their weights; a stage that refuses a format is a defect; weights are computed as the
checkpoint ships them, never requantised.

The export (llm-compressor ``NVFP4A16`` / ``NVFP4`` presets, compressed-tensors ``NVFP4PackedCompressor``; RedHatAI, unsloth): fp4 e2m1 codes, two per
byte (``weight_packed`` uint8 [N, K/2], value 2j in the low nibble -- the ModelOpt order), one e4m3 scale per 16 values (``weight_scale``
[N, K/16]), ONE fp32 ``weight_global_scale`` per projection in the QUANTISE direction (448 * 6 / amax; ModelOpt's ``weight_scale_2`` is its
reciprocal, amax / (448 * 6)), and for the W4A4 preset a ``input_global_scale`` per projection.

Before this scheme ``CompressedTensorsConfig.get_moe_scheme`` served the weight-only export with an ``AttributeError`` (``_is_dynamic_token_w8a8`` reads ``num_bits`` of the missing input_activations) and the
W4A4 export with ``CompressedTensorsW4A4Nvfp4MoE`` -- a native W4A4 scheme that needs Blackwell (``ValueError`` on a 3080) and leaves native, not Marlin,
parameters on the module (a Form B tier arena is the Marlin form). This scheme keeps the checkpoint's codes and block scales and inverts the global scale
ONCE in fp32 (= the ModelOpt ``weight_scale_2``, the factor the Marlin kernel multiplies by: a convention, not a requantisation), then runs the SAME
repack as the ModelOpt NVFP4 module (``prepare_moe_nvfp4_layer_for_marlin_inplace``, in place over the checkpoint-format bytes in a tier module) --
so the arena, and every stage after it, is the one of the line's measured format. The Marlin kernel is weight-only: W4A4 exports drop the fp4 activation
quantisation, the activations stay bf16 = MORE precision than the checkpoint's own W4A4, never less (log FORMHP-CTNV-W4A4-AS-W4A16).

Routing (``compressed_tensors.py get_moe_scheme``): weight-only NVFP4 always (it had no scheme at all); a W4A4 export where the stock native W4A4 scheme
cannot be the module -- a Form B tier module (the arena must be Marlin), or a card without Blackwell FP4 (the stock scheme refuses it) -- and NOT where
the stock scheme works (Blackwell, outside a tier: unchanged). Notaus ``FLLIPER_FORMHP_CT_NVFP4=0`` (default ON) restores the old routing entirely.

The module keeps the compressed-tensors names for the four big fields through the repack (``w13_weight_packed`` / ``w2_weight_packed`` int32 Marlin
words, ``w13_weight_scale`` / ``w2_weight_scale`` e4m3 Marlin scales) and names the Marlin-processed global scales ``w13_weight_scale_2`` /
``w2_weight_scale_2`` ([E, 1], the ModelOpt module's own): ``expfmt/loaders/ct_nvfp4.py`` ``CT_NVFP4_PARAMS`` names them for
``marlin_block_from_layer``. In a Form B 3080 peer the four big fields are born as views of the layer's exportable VMM allocation
(``formhp_swap_direct.born_for_create``, the ModelOpt module's hook) and the repack writes over them in place.

Fremdprojekte: vllm-project/vllm (Apache-2.0) ``CompressedTensorsW4A4Nvfp4MoE`` + PR 30906 (scheme structure, names, the inversion); the repack and the
runner are the ModelOpt NVFP4 Marlin MoE's, already in this tree; compressed-tensors (Apache-2.0) ``ModelOptNvfp4Converter`` as the authority on the
global-scale direction.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from flliper.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
from flliper.srt.layers.moe.utils import get_moe_runner_backend
from flliper.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsMoEScheme,
)
from flliper.srt.utils import set_weight_attrs

if TYPE_CHECKING:
    from flliper.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

logger = logging.getLogger(__name__)

__all__ = ["CompressedTensorsW4A16Nvfp4MoE", "nvfp4_moe_scheme_wanted", "nvfp4_moe_w4a4_wants_scheme"]

NVFP4_GROUP_SIZE = 16


def nvfp4_moe_scheme_wanted() -> bool:
    """FLLIPER_FORMHP_CT_NVFP4 (default ON): the compressed-tensors NVFP4 MoE scheme is selected by ``get_moe_scheme``."""
    from flliper.srt.utils import get_bool_env_var

    return get_bool_env_var("FLLIPER_FORMHP_CT_NVFP4", "true")


def nvfp4_moe_w4a4_wants_scheme() -> bool:
    """A compressed-tensors NVFP4 W4A4 export is served by THIS scheme (weight-only Marlin) and not by the stock native W4A4 scheme when that one
    cannot be the module: a Form B tier module (its arena is the Marlin form) or a card without Blackwell FP4 (the stock scheme raises)."""
    try:
        from flliper.srt.formhp_construct import in_tier_module_scope

        if bool(in_tier_module_scope()):
            return True
    except Exception:  # noqa: BLE001 -- Form B not importable: no tier
        pass
    from flliper.srt.layers.quantization.fp8_utils import is_blackwell_supported

    return not is_blackwell_supported()


def _reciprocal_param(g: torch.Tensor, pad_index, name: str) -> torch.Tensor:
    """fp32 ``1 / weight_global_scale`` per expert (``g`` [E]) -- the adapter's definition (``ct_nvfp4.invert_global_scale``). The generic expert shard's pad
    expert (``zero_expert_shard_pad`` zeroed its row; its block scales are zero, so any finite factor gives a zero weight) gets factor 0; a zero anywhere
    else is a broken export and is refused by name."""
    from flliper.srt.expfmt.loaders.ct_nvfp4 import invert_global_scale

    g32 = g.detach().to(torch.float32).reshape(-1)
    keep = torch.ones_like(g32, dtype=torch.bool)
    if pad_index is not None and 0 <= int(pad_index) < g32.numel() and float(g32[int(pad_index)]) == 0.0:
        keep[int(pad_index)] = False
    out = torch.zeros_like(g32)
    if bool(keep.any()):
        out[keep] = invert_global_scale(g32[keep], name)
    return out


class CompressedTensorsW4A16Nvfp4MoE(CompressedTensorsMoEScheme):
    """Weight-only NVFP4 MoE via the FP4 Marlin runner: fp4 experts and e4m3 block scales as shipped, global scale inverted once, bf16 activations.

    ``has_input_global_scale`` True = a W4A4 export (``input_activations`` present) served weight-only. The shipped ``w13_input_global_scale`` /
    ``w2_input_global_scale`` tensors are registered so the weight loader has a destination for them (a tensor with no parameter is a load error), and
    dropped after loading.
    """

    def __init__(self, has_input_global_scale: bool = False):
        self.has_input_global_scale = has_input_global_scale
        self.group_size = NVFP4_GROUP_SIZE
        self.use_marlin = True
        in_tier = False
        try:
            from flliper.srt.formhp_construct import in_tier_module_scope

            in_tier = bool(in_tier_module_scope())
        except Exception:  # noqa: BLE001 -- Form B not importable: no tier
            pass
        backend = get_moe_runner_backend()
        if not in_tier and not (backend.is_auto() or backend.is_marlin()):
            # this scheme computes the format through the Marlin kernel only (the stock native W4A4 scheme is the other door of a Blackwell card): an
            # explicit choice of another runner is a conflict, not something to override silently
            raise ValueError(
                "compressed-tensors NVFP4 (nvfp4-pack-quantized) MoE experts of this scheme are computed by the Marlin FP4 kernel only: "
                f"--moe-runner-backend {backend} does not run them; use --moe-runner-backend auto or marlin"
            )
        if has_input_global_scale:
            logger.info_once(
                "FORMHP-CTNV-W4A4-AS-W4A16: compressed-tensors NVFP4 W4A4 experts (input_activations fp4 group 16) run as Marlin W4A16: weight "
                "codes and e4m3 block scales exactly as the checkpoint ships them, weight_global_scale inverted once in fp32 (= ModelOpt "
                "weight_scale_2), the activation quantisation to fp4 is dropped and the activations stay bf16 -- MORE precision than the "
                "checkpoint's own W4A4, never less"
            )
        else:
            logger.info_once(
                "FORMHP-CTNV-W4A16: compressed-tensors NVFP4 weight-only experts (fp4 e2m1, e4m3 scales g16, weight_global_scale) run as Marlin "
                "W4A16 (weights as shipped, weight_global_scale inverted once in fp32 = ModelOpt weight_scale_2, bf16 activations)"
            )

    @classmethod
    def get_min_capability(cls) -> int:
        # FP4 Marlin is weight-only and needs no FP4 tensor cores
        return 80

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        from flliper.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        layer.params_dtype = params_dtype
        layer.intermediate_size_per_partition = intermediate_size_per_partition
        layer.hidden_size = hidden_size

        # gated experts fuse gate and up into w13; non-gated experts have only up
        runner_cfg = getattr(layer, "moe_runner_config", None)
        self.w13_num_shards = 2 if getattr(runner_cfg, "is_gated", True) else 1
        S = self.w13_num_shards

        # formhp-ctnv-1031 (the ModelOpt NVFP4 method's formhp-p2pborn-1029 hook): a Form B 3080 peer builds the four big expert fields as views of ONE
        # exportable VMM allocation per layer; the in-place Marlin repack of process_weights_after_loading keeps them there, so the 5090 writes / reads
        # the expert slots over BAR1 without moving the arena. None = the stock torch path.
        _born = None
        if getattr(layer, "_formhp_tier_module", False):
            from flliper.srt.layers.moe import formhp_swap_direct as _fsd

            _born = _fsd.born_for_create(layer, [
                ("w13", (num_experts, S * intermediate_size_per_partition, hidden_size // 2), torch.uint8),
                ("w2", (num_experts, hidden_size, intermediate_size_per_partition // 2), torch.uint8),
                ("s13", (num_experts, S * intermediate_size_per_partition, hidden_size // self.group_size), torch.float8_e4m3fn),
                ("s2", (num_experts, hidden_size, intermediate_size_per_partition // self.group_size), torch.float8_e4m3fn),
            ])

        # two fp4 values are packed per byte along the input dimension
        w13_weight = torch.nn.Parameter(
            _born["w13"] if _born is not None else torch.empty(
                num_experts, S * intermediate_size_per_partition, hidden_size // 2, dtype=torch.uint8),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_packed", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = torch.nn.Parameter(
            _born["w2"] if _born is not None else torch.empty(
                num_experts, hidden_size, intermediate_size_per_partition // 2, dtype=torch.uint8),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_packed", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        group_attrs = dict(extra_weight_attrs)
        group_attrs["quant_method"] = FusedMoeWeightScaleSupported.GROUP.value

        # e4m3 block scales (the checkpoint's own dtype: no conversion at load)
        w13_weight_scale = torch.nn.Parameter(
            _born["s13"] if _born is not None else torch.empty(
                num_experts, S * intermediate_size_per_partition, hidden_size // self.group_size, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        set_weight_attrs(w13_weight_scale, group_attrs)

        w2_weight_scale = torch.nn.Parameter(
            _born["s2"] if _born is not None else torch.empty(
                num_experts, hidden_size, intermediate_size_per_partition // self.group_size, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)
        set_weight_attrs(w2_weight_scale, group_attrs)

        tensor_attrs = dict(extra_weight_attrs)
        tensor_attrs["quant_method"] = FusedMoeWeightScaleSupported.TENSOR.value

        # per-projection fp32 global scales in the QUANTISE direction as shipped (gate -> column 0, up -> column 1 of w13); inverted in
        # process_weights_after_loading and replaced by the ModelOpt-named ``w13_weight_scale_2`` / ``w2_weight_scale_2``
        w13_weight_global_scale = torch.nn.Parameter(torch.empty(num_experts, S, dtype=torch.float32), requires_grad=False)
        layer.register_parameter("w13_weight_global_scale", w13_weight_global_scale)
        set_weight_attrs(w13_weight_global_scale, tensor_attrs)

        w2_weight_global_scale = torch.nn.Parameter(torch.empty(num_experts, dtype=torch.float32), requires_grad=False)
        layer.register_parameter("w2_weight_global_scale", w2_weight_global_scale)
        set_weight_attrs(w2_weight_global_scale, tensor_attrs)

        if self.has_input_global_scale:
            w13_input_global_scale = torch.nn.Parameter(torch.empty(num_experts, S, dtype=torch.float32), requires_grad=False)
            layer.register_parameter("w13_input_global_scale", w13_input_global_scale)
            set_weight_attrs(w13_input_global_scale, tensor_attrs)

            w2_input_global_scale = torch.nn.Parameter(torch.empty(num_experts, dtype=torch.float32), requires_grad=False)
            layer.register_parameter("w2_input_global_scale", w2_input_global_scale)
            set_weight_attrs(w2_input_global_scale, tensor_attrs)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        # import registers the "none" -> "marlin" fused func before the FusedOpPool lookup inside MoeRunner
        from flliper.srt.layers.moe.moe_runner import marlin  # noqa: F401

        self.moe_runner_config = moe_runner_config
        self.runner = MoeRunner(MoeRunnerBackend.MARLIN, moe_runner_config)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from flliper.srt.layers.quantization.marlin_utils_fp4 import (
            prepare_moe_nvfp4_layer_for_marlin_inplace,
        )

        if getattr(layer, "is_marlin_converted", False):
            return

        # the activation scales mean nothing to a weight-only kernel
        if self.has_input_global_scale:
            for n in ("w13_input_global_scale", "w2_input_global_scale"):
                if hasattr(layer, n):
                    delattr(layer, n)

        gated = self.w13_num_shards == 2
        in_tier = bool(getattr(layer, "_formhp_tier_module", False))
        if in_tier and not gated and layer.intermediate_size_per_partition % 128 != 0:
            # the repack zero-pads a non-gated intermediate size to a multiple of 128 (as the ModelOpt module does); a tier's arena is booked and built
            # at the checkpoint's own I, a padded module arena would not be the records' arena
            raise ValueError(
                "NVFP4 Marlin MoE with non-gated experts in a Form B tier module needs intermediate_size_per_partition % 128 == 0 (a padded module "
                f"arena is not the records' arena), got {layer.intermediate_size_per_partition}."
            )

        # the generic expert shard: the pad expert contributes zero (scales 0) -- before the repack, as the ModelOpt method does
        zero_pad = getattr(layer, "zero_expert_shard_pad", None)
        if callable(zero_pad):
            zero_pad()
        pad = getattr(layer, "_expert_shard_pad_index", None)

        # ---- the global scales: gate / up share one (the Marlin w13 carries one per expert), inverted ONCE in fp32 -----------------------------------
        g13 = layer.w13_weight_global_scale.data
        if gated and g13.shape[1] >= 2:
            differ = g13[:, 0] != g13[:, 1]
            if pad is not None and 0 <= int(pad) < differ.numel():
                differ[int(pad)] = False
            if bool(differ.any()):
                e = int(differ.nonzero()[0])
                raise ValueError(
                    f"compressed-tensors NVFP4: gate and up weight_global_scale differ (expert {e}: {float(g13[e, 0])} vs {float(g13[e, 1])}): the "
                    "fused w13 of the Marlin arena carries one global scale per expert, and bringing the two to one would requantise a projection's "
                    "block scales -- refused by name (llm-compressor fuses gate / up global scales at export; this export does not)"
                )
        w13_gs2 = _reciprocal_param(g13[:, 0], pad, "w13_weight_global_scale")
        w2_gs2 = _reciprocal_param(layer.w2_weight_global_scale.data, pad, "w2_weight_global_scale")
        layer.w13_weight_scale_2 = torch.nn.Parameter(w13_gs2.contiguous(), requires_grad=False)
        layer.w2_weight_scale_2 = torch.nn.Parameter(w2_gs2.contiguous(), requires_grad=False)
        delattr(layer, "w13_weight_global_scale")
        delattr(layer, "w2_weight_global_scale")
        logger.info_once(
            "FORMHP-CTNV-GLOBAL-SCALE: compressed-tensors weight_global_scale (quantise direction, 448*6/amax) -> weight_scale_2 = 1 / weight_global_scale "
            "(fp32, once; the ModelOpt convention): the factor the Marlin kernel multiplies by, codes and block scales untouched"
        )

        # ---- the repack: the SAME function the ModelOpt NVFP4 module runs. It reads ``w13_weight`` / ``w2_weight`` (the ModelOpt names) and rebinds
        # the data of the Parameter objects it finds there; this scheme keeps the compressed-tensors names, so the SAME Parameter objects are put under
        # both names for the call (identity kept: the born views, the loader's params_dict) and the alias is dropped after -----------------------------
        layer.w13_weight = layer.w13_weight_packed
        layer.w2_weight = layer.w2_weight_packed
        try:
            from flliper.srt.managers.pdflip_memory_saver import outside_tag_pool

            with outside_tag_pool(reason="ct-nvfp4-moe-repack"):
                prepare_moe_nvfp4_layer_for_marlin_inplace(
                    layer,
                    # the card that computes: the weights' own device (CUDA, or the only one there is); host-resident weights on a CUDA box are
                    # repacked on the current card, as the ModelOpt method does (device None)
                    device=(layer.w13_weight.device
                            if layer.w13_weight.device.type == "cuda" or not torch.cuda.is_available() else None),
                    outputs_survive=True,
                    # Form B tier module (WP11d): repack over the checkpoint-format bytes, no second copy
                    reuse_storage=in_tier,
                )
        finally:
            for n in ("w13_weight", "w2_weight"):
                if n in layer._parameters:
                    del layer._parameters[n]
        layer.is_marlin_converted = True

    def get_marlin_quant_info(self, layer: torch.nn.Module):
        from flliper.srt.layers.moe.moe_runner.marlin import MarlinMoeQuantInfo
        from flliper.srt.layers.quantization.marlin_utils_fp4 import nvfp4_marlin_global_scale_1d

        expert_map = None
        global_num_experts = -1
        if hasattr(layer, "dispatcher") and hasattr(layer.dispatcher, "local_expert_mapping"):
            expert_map = layer.dispatcher.local_expert_mapping
            if expert_map is not None:
                global_num_experts = self.moe_runner_config.num_experts

        # the same call the ModelOpt NVFP4 module makes: [E, 1] on the layer (one row per expert), [E] for the kernel
        return MarlinMoeQuantInfo(
            w13_qweight=layer.w13_weight_packed,
            w2_qweight=layer.w2_weight_packed,
            w13_scales=layer.w13_weight_scale,
            w2_scales=layer.w2_weight_scale,
            w13_g_idx_sort_indices=None,
            w2_g_idx_sort_indices=None,
            weight_bits=4,
            w13_global_scale=nvfp4_marlin_global_scale_1d(layer.w13_weight_scale_2),
            w2_global_scale=nvfp4_marlin_global_scale_1d(layer.w2_weight_scale_2),
            expert_map=expert_map,
            global_num_experts=global_num_experts,
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
    ) -> "CombineInput":
        return self.runner.run(dispatch_output, self.get_marlin_quant_info(layer))
