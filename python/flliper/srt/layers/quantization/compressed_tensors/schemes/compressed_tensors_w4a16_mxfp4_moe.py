# Adapted from sgl-project/sglang ``CompressedTensorsW4A16Mxfp4MoE`` (PR 41289, python/sglang/srt/layers/quantization/compressed_tensors/
# schemes/compressed_tensors_w4a16_mxfp4_moe.py), itself adapted from
# https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/quantization/compressed_tensors (CompressedTensorsW4A4Mxfp4MoEMethod)
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""formhp-ctmx-1031: compressed-tensors MXFP4 experts (``mxfp4-pack-quantized``) = Marlin W4A16, the checkpoint's bytes and scales.

The rule (31.10.2026): Form B is
ONE generic path, the formats differ only in their weights; a stage that refuses a format is a defect; weights are computed as the
checkpoint ships them, never requantised.

The export (llm-compressor ``MXFP4A16`` / ``MXFP4`` presets, compressed-tensors ``MXFP4PackedCompressor``): fp4 e2m1 codes, two per byte
(``weight_packed`` uint8 [N, K/2], value 2j in the low nibble), one E8M0 scale per 32 values (``weight_scale`` uint8 [N, K/32], 2^(e-127)),
no second-level scale, symmetric. Before this scheme ``CompressedTensors get_moe_scheme`` handed the weight-only export to
``CompressedTensorsWNA16MoE`` (``_is_wNa16_group_channel`` never looks at the number type; the scheme then refused the format by name at
``compressed_tensors_wNa16_moe.py``) and the W4A4 export to ``RuntimeError: Unsupported FusedMoe scheme``. No other runner in this tree computes
this format, so the scheme is selected wherever it is met (not only in a Form B tier); its runner is the Marlin MXFP4 MoE kernel, the same one the
gpt-oss ``Mxfp4MarlinMoEMethod`` runs (``MarlinMoeQuantInfo`` with e8m0 scales, bf16 activations; fp16 activations are upcast by the runner).

W4A4 exports (``input_activations`` = dynamic fp4 g32): the activation quantisation is dropped, the Marlin kernel is weight-only = the
activations stay bf16 = MORE precision than the checkpoint's own W4A4, never less (log line FORMHP-CTMX-W4A4-AS-W4A16).

The module keeps the compressed-tensors names through the repack (``w13_weight_packed`` / ``w2_weight_packed`` int32 Marlin words,
``w13_weight_scale`` / ``w2_weight_scale`` e8m0 Marlin scales): the same convention as the integer scheme (``ct-int-sym`` in
``expfmt/loaders/gptq_family.py``); ``expfmt/loaders/mxfp4.py`` ``CT_MXFP4_PARAMS`` names them for ``marlin_block_from_layer``.

Notaus ``FLLIPER_FORMHP_CT_MXFP4=0`` (default ON): ``get_moe_scheme`` skips this scheme (the old refusal returns); the registration is
``environ.py``.

Fremdprojekte: sgl-project/sglang PR 41289 + vllm-project/vllm (Apache-2.0): scheme structure, parameter names, W4A4 input-scale handling;
the Marlin repack (``prepare_moe_mxfp4_layer_for_marlin``) and the runner are the ones already in this tree.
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

__all__ = ["CompressedTensorsW4A16Mxfp4MoE", "mxfp4_moe_scheme_wanted"]

MXFP4_GROUP_SIZE = 32


def mxfp4_moe_scheme_wanted() -> bool:
    """FLLIPER_FORMHP_CT_MXFP4 (default ON): the compressed-tensors MXFP4 MoE scheme is selected by ``get_moe_scheme``."""
    from flliper.srt.utils import get_bool_env_var

    return get_bool_env_var("FLLIPER_FORMHP_CT_MXFP4", "true")


class CompressedTensorsW4A16Mxfp4MoE(CompressedTensorsMoEScheme):
    """Weight-only MXFP4 MoE via the FP4 Marlin runner: fp4 experts as shipped, bf16 activations.

    ``has_input_global_scale`` True = a W4A4 export (``input_activations`` present) served weight-only. The shipped ``w13_input_global_scale``
    / ``w2_input_global_scale`` tensors, if the checkpoint carries any, are registered so the weight loader has a destination for them (a
    tensor with no parameter is a load error), and dropped after loading.
    """

    def __init__(self, has_input_global_scale: bool = False):
        self.has_input_global_scale = has_input_global_scale
        self.group_size = MXFP4_GROUP_SIZE
        self.use_marlin = True
        in_tier = False
        try:
            from flliper.srt.formhp_construct import in_tier_module_scope

            in_tier = bool(in_tier_module_scope())
        except Exception:  # noqa: BLE001 -- Form B not importable: no tier
            pass
        backend = get_moe_runner_backend()
        if not in_tier and not (backend.is_auto() or backend.is_marlin()):
            # every other runner (Triton / FlashInfer / Cutlass) of the tree has no MXFP4-with-e8m0 expert kernel: an explicit choice of one
            # of them is a conflict, not something to override silently
            raise ValueError(
                "compressed-tensors MXFP4 (mxfp4-pack-quantized) MoE experts are computed by the Marlin MXFP4 kernel only (no Triton / "
                f"FlashInfer expert kernel of this tree reads fp4 e2m1 + e8m0 g32): --moe-runner-backend {backend} does not run them; "
                "use --moe-runner-backend auto or marlin"
            )
        if has_input_global_scale:
            logger.info_once(
                "FORMHP-CTMX-W4A4-AS-W4A16: compressed-tensors MXFP4 W4A4 experts (input_activations fp4 group 32 dynamic) run as Marlin "
                "W4A16: weight codes and E8M0 weight scales exactly as the checkpoint ships them, the activation quantisation to fp4 is "
                "dropped and the activations stay bf16 -- MORE precision than the checkpoint's own W4A4, never less"
            )
        else:
            logger.info_once(
                "FORMHP-CTMX-W4A16: compressed-tensors MXFP4 weight-only experts (fp4 e2m1, E8M0 scales, group 32) run as Marlin W4A16 "
                "(weights as shipped, bf16 activations)"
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
        # the Marlin MXFP4 kernel is bf16-only (the e8m0 -> fp16 form underflows below 2^-24; the runner upcasts fp16 activations): the
        # scales are made in bf16 whatever the model dtype is
        layer.orig_dtype = torch.bfloat16

        # gated experts fuse gate and up into w13; non-gated experts have only up
        runner_cfg = getattr(layer, "moe_runner_config", None)
        self.w13_num_shards = 2 if getattr(runner_cfg, "is_gated", True) else 1

        # nemochonk-1221 (k47): a Form B 3080 peer builds the four big expert fields as
        # views of ONE exportable VMM allocation per layer (formhp_swap_direct.born_for_create, the hook the NVFP4 / wNa16 schemes call); the in-place
        # Marlin repack below (reuse_storage: an MXFP4 expert's Marlin bytes are as many as its packed bytes) writes into the same storage, so the 5090
        # reads / writes the expert slots over BAR1 (p2p=bar1_direct) without moving the arena. Before: torch memory -> "layer 0: not born in an
        # exportable allocation" -> p2p=off, every host <-> 3080 move through the host mailbox. None = the stock torch path (named in born_tensors).
        _born = None
        if getattr(layer, "_formhp_tier_module", False):
            from flliper.srt.layers.moe import formhp_swap_direct as _fsd

            _S, _I, _H = self.w13_num_shards, intermediate_size_per_partition, hidden_size
            _born = _fsd.born_for_create(layer, [
                ("w13", (num_experts, _S * _I, _H // 2), torch.uint8),
                ("w2", (num_experts, _H, _I // 2), torch.uint8),
                ("s13", (num_experts, _S * _I, _H // self.group_size), torch.uint8),
                ("s2", (num_experts, _H, _I // self.group_size), torch.uint8),
            ])
            # nemochonk-1221 (k48 way B): the host's tier module on the VMM arena of formhp_lend_vmm (slots + H rows, the boot rows backed, the
            # headroom on the replacement page) -- the views must be exactly the shapes this scheme allocates
            _vm = None
            if _born is None:
                from flliper.srt import formhp_lend_vmm as _flv

                _vm = _flv.current_views()
            if _vm is not None:
                _want = {"w13": (num_experts, _S * _I, _H // 2), "w2": (num_experts, _H, _I // 2),
                         "s13": (num_experts, _S * _I, _H // self.group_size), "s2": (num_experts, _H, _I // self.group_size)}
                for _f, _sh in _want.items():
                    if tuple(_vm[_f].shape) != tuple(_sh) or _vm[_f].dtype != torch.uint8:
                        raise ValueError(f"FORMHP-LEND-VMM: the VMM view {_f} of layer {getattr(layer, 'layer_id', '?')} is {tuple(_vm[_f].shape)} "
                                         f"{_vm[_f].dtype}, the scheme allocates {_sh} uint8")
                _born = _vm
                layer._formhp_lend_vmm = True

        # two fp4 values are packed per byte along the input dimension
        w13_weight = torch.nn.Parameter(
            _born["w13"] if _born is not None else torch.empty(
                num_experts,
                self.w13_num_shards * intermediate_size_per_partition,
                hidden_size // 2,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_packed", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = torch.nn.Parameter(
            _born["w2"] if _born is not None else torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // 2,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_packed", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        group_attrs = dict(extra_weight_attrs)
        group_attrs["quant_method"] = FusedMoeWeightScaleSupported.GROUP.value

        # E8M0 exponents arrive as raw uint8 bytes (no float8 dtype attached): they are REINTERPRETED (``_normalize_scale_tensor``),
        # never converted -- a conversion would read the exponent bytes as small integers
        w13_weight_scale = torch.nn.Parameter(
            _born["s13"] if _born is not None else torch.empty(
                num_experts,
                self.w13_num_shards * intermediate_size_per_partition,
                hidden_size // self.group_size,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        set_weight_attrs(w13_weight_scale, group_attrs)

        w2_weight_scale = torch.nn.Parameter(
            _born["s2"] if _born is not None else torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // self.group_size,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)
        set_weight_attrs(w2_weight_scale, group_attrs)

        # nemochonk-1221 (k48 S1, formhp-surplus-1109 F1 VA HEADROOM as in the ModelOpt NVFP4 method): the host's tier module was born with
        # ``slots + H`` rows (formhp_va_head.rows_for, models.mistral_large_5) -- the H tail rows of the four big fields give their pages back AT
        # ONCE (virtual addresses only); the in-place Marlin repack loops over the head rows only (marlin_utils_fp4.prepare_moe_mxfp4_layer_for_
        # marlin_inplace: ``n_loop = num_experts - _formhp_va_rows``). A born VMM arena (a peer) cannot unmap it: disarm, named
        _va_rows = int(getattr(layer, "_formhp_va_rows", 0) or 0)
        if _va_rows > 0:
            from flliper.srt import formhp_va_head as _fva

            _fields = [w13_weight.data, w2_weight.data, w13_weight_scale.data, w2_weight_scale.data]
            if getattr(layer, "_formhp_lend_vmm", False):
                # k48 way B: the tail rows were never backed (the VMM arena's replacement page) -- nothing to unmap; the bound of the slots that are
                # MEMORY (formhp_exprec.mapped_slots) learns the tail as after a span unmap
                _fva._TAIL_BY_PTR[int(w13_weight.data.data_ptr())] = int(_va_rows)
            elif _born is not None:
                _fva.disarm("ML5 MXFP4 tier module: a born VMM arena cannot unmap its tail",
                            _va_rows * sum(int(_f[0].numel()) * int(_f.element_size()) for _f in _fields) / 2**20)
            else:
                _fva.unmap_module_tails(layer, _fields, _va_rows)

        if self.has_input_global_scale:
            tensor_attrs = dict(extra_weight_attrs)
            tensor_attrs["quant_method"] = FusedMoeWeightScaleSupported.TENSOR.value

            w13_input_global_scale = torch.nn.Parameter(
                torch.empty(num_experts, self.w13_num_shards, dtype=torch.float32),
                requires_grad=False,
            )
            layer.register_parameter("w13_input_global_scale", w13_input_global_scale)
            set_weight_attrs(w13_input_global_scale, tensor_attrs)

            w2_input_global_scale = torch.nn.Parameter(
                torch.empty(num_experts, dtype=torch.float32), requires_grad=False
            )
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
            prepare_moe_mxfp4_layer_for_marlin,
        )

        # the activation scales mean nothing to a weight-only kernel
        if self.has_input_global_scale:
            for n in ("w13_input_global_scale", "w2_input_global_scale"):
                if hasattr(layer, n):
                    delattr(layer, n)

        if layer.hidden_size % 64 != 0:
            raise ValueError(
                f"MXFP4 Marlin MoE needs hidden_size % 64 == 0 (the Marlin tile), got {layer.hidden_size}."
            )
        if getattr(layer, "_formhp_tier_module", False) and layer.intermediate_size_per_partition % 64 != 0:
            # outside a tier the repack zero-pads the intermediate size (as the gpt-oss path does); the tier's arena is booked and built at
            # the checkpoint's own I, a padded module arena would not be the records' arena
            raise ValueError(
                "MXFP4 Marlin MoE in a Form B tier module needs intermediate_size_per_partition % 64 == 0 (a padded module arena is not "
                f"the records' arena), got {layer.intermediate_size_per_partition}."
            )

        if getattr(layer, "_formhp_tier_module", False) and layer.w13_weight_packed.is_cuda:
            # nemochonk-1219 (e3): a Form B tier module on its card -- the repack PER EXPERT over the checkpoint-format bytes (the form
            # the NVFP4 scheme takes since WP11d: ``reuse_storage``), no second copy of a field beside a card the plan filled (device
            # boot 19.12.: OOM in the stock repack's stack at a 214-expert layer). The repack reads ``w13_weight`` /
            # ``w2_weight`` (the fused gpt-oss names) and rebinds the data of the Parameter objects it finds there; this scheme keeps
            # the compressed-tensors names, so the SAME Parameter objects stand under both names for the call (identity kept: the
            # views of the storage they were born in, the loader's params_dict) and the alias is dropped after
            from flliper.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_mxfp4_layer_for_marlin_inplace

            layer.w13_weight = layer.w13_weight_packed
            layer.w2_weight = layer.w2_weight_packed
            try:
                prepare_moe_mxfp4_layer_for_marlin_inplace(layer, num_w13_shards=self.w13_num_shards, reuse_storage=True)
            finally:
                for n in ("w13_weight", "w2_weight"):
                    if n in layer._parameters:
                        del layer._parameters[n]
            return

        # prepare_moe_mxfp4_layer_for_marlin reads ``w13_weight`` / ``w2_weight`` (the fused gpt-oss names) and writes the Marlin forms
        # under them; this scheme keeps the compressed-tensors names before and after, so rename in and back out
        layer.w13_weight = torch.nn.Parameter(layer.w13_weight_packed.data, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(layer.w2_weight_packed.data, requires_grad=False)
        delattr(layer, "w13_weight_packed")
        delattr(layer, "w2_weight_packed")

        prepare_moe_mxfp4_layer_for_marlin(layer, num_w13_shards=self.w13_num_shards)

        layer.w13_weight_packed = torch.nn.Parameter(layer.w13_weight.data, requires_grad=False)
        layer.w2_weight_packed = torch.nn.Parameter(layer.w2_weight.data, requires_grad=False)
        delattr(layer, "w13_weight")
        delattr(layer, "w2_weight")

    def get_marlin_quant_info(self, layer: torch.nn.Module):
        from flliper.srt.layers.moe.moe_runner.marlin import MarlinMoeQuantInfo

        # MXFP4 passes no global scales (the E8M0 scales are absolute powers of two); the runner detects the form from the e8m0 dtype
        return MarlinMoeQuantInfo(
            w13_qweight=layer.w13_weight_packed,
            w2_qweight=layer.w2_weight_packed,
            w13_scales=layer.w13_weight_scale,
            w2_scales=layer.w2_weight_scale,
            w13_g_idx_sort_indices=None,
            w2_g_idx_sort_indices=None,
            weight_bits=4,
            is_k_full=True,
            w13_bias=getattr(layer, "w13_weight_bias", None),
            w2_bias=getattr(layer, "w2_weight_bias", None),
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
    ) -> "CombineInput":
        return self.runner.run(dispatch_output, self.get_marlin_quant_info(layer))
