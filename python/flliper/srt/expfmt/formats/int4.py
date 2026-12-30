# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-1030: the INT4 symmetric g128 entry (W4A16): compressed-tensors ``pack-quantized`` (AutoRound / llm-compressor
exports) and GPTQ (sym, no act_order) checkpoints -- the adapters normalise both into the same canonical record (codes q + 8 as
uint8 [R, C/2], value 2j in the low nibble; fp16 scale [R, C/128]; no second level). GPU arena Marlin ``uint4b8`` (bf16 group
scales, no global scale), CPU rows ggml-i4 (int4_expert_layouts, KERNEL_W4A16_I4), zero-copy wfmt 1. formhp-i4layout-1031: cold ring,
swap mover and KV-elastic mover take the NVFP4 path -- the WP15 B2 Triton layout kernels (nvfp4_expert_layout_kernels: the SAME nibble
passes, the scale passes with SCALE_I4) under the swap engine's native units; Notaus FLLIPER_FORMHP_I4_LAYOUT_KERNELS=0 = the old
torch gathers (cold ring) and the format's device converters (fdev mover), A/B only. Fremdprojekte: compressed-tensors ``pack_to_int32`` (Apache-2.0),
GPTQModel / AutoGPTQ qweight / qzeros / scales layout (MIT / Apache-2.0), vLLM / sglang ``CompressedTensorsWNA16MoEMethod`` +
``gptq_marlin_moe_repack`` + ``marlin_moe_permute_scales`` (Apache-2.0, in this tree).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

from flliper.srt.expfmt.descriptor import ExpertFormatError, FormatDescriptor
from flliper.srt.expfmt.entry import ExpertFormat, ExpertFormatOps, register_format
from flliper.srt.expfmt.registry import KernelEntry, register_kernel

DESCRIPTOR = FormatDescriptor("int-sym", 4, 128, "float16", "ct-pack-quantized")


class _Int4G128Ops(ExpertFormatOps):
    """compressed-tensors INT4 sym g128 W4A16 (``pack-quantized``): int4_expert_layouts (weights through the shared
    nibble container of nvfp4_expert_layouts), compressed-tensors' own parameter names on the GPU tier module."""

    @staticmethod
    def marlin_block_from_layer(layer):
        """The tier module's arena after its quant method's Marlin repack: compressed-tensors (``w13_weight_packed`` ...) or GPTQ
        (``w13_qweight`` / ``w13_scales``) names -- whichever the module carries (the boot adapter's convention)."""
        from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

        if getattr(layer, "w13_weight_zero_point", None) is not None and getattr(layer.quant_method, "sym", True) is False:
            raise ExpertFormatError("int4g128 tier module with zero points: an asymmetric INT4 checkpoint is another format")
        names = None
        from flliper.srt.expfmt.loaders.gptq import GPTQ_PARAMS

        for cand in (INT4G128.module_params(), INT4G128.layer_params, GPTQ_PARAMS):
            if all(hasattr(layer, p) for _f, p in cand):
                names = dict(cand)
                break
        if names is None:
            raise ExpertFormatError("int4g128 tier module without compressed-tensors or GPTQ Marlin parameters")
        return nl.MarlinExpertBlock(
            w13=getattr(layer, names["w13"]).data,
            w2=getattr(layer, names["w2"]).data,
            s13=getattr(layer, names["s13"]).data,
            s2=getattr(layer, names["s2"]).data,
            gs13=None,
            gs2=None,
            fmt="int4g128",
        )

    @staticmethod
    def load_projection(model_dir, layer, expert, proj):
        return INT4G128.adapter().read(model_dir, layer, expert, proj)

    @staticmethod
    def projection_from_tensors(r, name=""):
        from flliper.srt.expfmt.loaders.compressed_tensors import from_tensors

        return from_tensors(r, name)

    @staticmethod
    def native_block(projs):
        import torch

        from flliper.srt.layers.quantization import int4_expert_layouts as il

        for gate, up, down in projs:
            for p in (gate, up, down):
                if float(p[2]) != 1.0:
                    raise ExpertFormatError(f"int4g128 projection with a factor {p[2]} != 1.0 (the format has none)")
        return il.native_block_i4(
            torch.stack([torch.cat([g[0], u[0]], 0) for g, u, _d in projs]),
            torch.stack([d[0] for _g, _u, d in projs]),
            torch.stack([torch.cat([g[1], u[1]], 0) for g, u, _d in projs]),
            torch.stack([d[1] for _g, _u, d in projs]),
        )

    @staticmethod
    def native_to_marlin(nb, param_dtype):
        from flliper.srt.layers.quantization import int4_expert_layouts as il

        return il.native_to_marlin_i4(nb, param_dtype)

    @staticmethod
    def marlin_to_projections(block, slot):
        from flliper.srt.layers.quantization import int4_expert_layouts as il

        nb = il.marlin_to_native_i4(block, ids=[slot])
        i = nb.inter
        return ((nb.w13[0, :i], nb.s13[0, :i], 1.0), (nb.w13[0, i:], nb.s13[0, i:], 1.0), (nb.w2[0], nb.s2[0], 1.0))

    @staticmethod
    def dequant_projection_float64(proj):
        from flliper.srt.layers.quantization import int4_expert_layouts as il

        return il.dequant_native_i4_float64(proj[0], proj[1]) * float(proj[2])

    @staticmethod
    def ggml_from_native(gate, up, down):
        from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

        return k.expert_from_int4_projections(gate[:2], up[:2], down[:2])

    @staticmethod
    def native_from_ggml(e):
        from flliper.srt.layers.quantization import int4_expert_layouts as il

        n_ff = e.n_ff
        wg, sg = il.ggml_i4_to_native_f32(e.gu[:n_ff])
        wu, su = il.ggml_i4_to_native_f32(e.gu[n_ff:])
        wd, sd = il.ggml_i4_to_native_f32(e.down)
        return (wg, sg, float(e.sg)), (wu, su, float(e.su)), (wd, sd, float(e.sd))

    # ---- formhp-expfmt-1030 4/n: the swap mover's device converters (one gather per tensor, no Triton) ------------------
    @staticmethod
    def device_rows_to_marlin(gu, down, param_dtype=None):
        """CPU-tier rows stacked ([E, 2I, H/64, 36] [gate, up] / [E, H, I/64, 36], on the conversion device) -> Marlin block."""
        import torch

        from flliper.srt.layers.quantization.int4_expert_layouts import ggml_i4_gate_up_to_marlin

        return ggml_i4_gate_up_to_marlin(gu, down, param_dtype=param_dtype or torch.bfloat16)

    @staticmethod
    def device_marlin_to_rows(block, ids=None):
        """Marlin block (on its device) -> (gu, down) ggml-i4 row stacks on the same device."""
        from flliper.srt.layers.quantization.int4_expert_layouts import marlin_to_ggml_i4_gather

        return marlin_to_ggml_i4_gather(block, ids)

    @staticmethod
    def cold_convert():
        if layout_kernels_on():
            # formhp-i4layout-1031: NVFP4's cold-ring converter with the INT4 g128 scale pass (one Triton launch per tensor)
            from flliper.srt.layers.quantization.nvfp4_expert_layout_kernels import ggml_i4_gate_up_to_marlin_gpu

            return ggml_i4_gate_up_to_marlin_gpu
        from flliper.srt.layers.quantization.int4_expert_layouts import ggml_i4_gate_up_to_marlin

        return ggml_i4_gate_up_to_marlin


def layout_kernels_on() -> bool:
    """formhp-i4layout-1031 ``FLLIPER_FORMHP_I4_LAYOUT_KERNELS`` (default ON): INT4 g128 moves through the NVFP4 layout kernels
    (SCALE_I4); 0 = the torch gather cold ring and the fdev mover (A/B only)."""
    import os

    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_I4_LAYOUT_KERNELS.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_I4_LAYOUT_KERNELS", "") or "").strip().lower()
        return not raw or raw not in ("0", "false", "off", "no")


INT4G128 = ExpertFormat("int4g128", group=128, has_global_scale=False, ckpt_scale_bytes=2, marlin_scale_bytes=2,
                        marlin_scalar="uint4b8", marlin_scale_dtype="bfloat16", zc_wfmt=1, cpu_kernel_name="w4a16_i4",
                        store_layout="formhp-cpu-ggml-i4g128/1", gpu_layout_kernels=True, exprec_chains=False,
                        fp4_tensor_cores=False,
                        layer_params=(("w13", "w13_weight_packed"), ("w2", "w2_weight_packed"), ("s13", "w13_weight_scale"),
                                      ("s2", "w2_weight_scale")),
                        born_in_place=True, ckpt_suffixes=("weight_packed", "weight_scale"),
                        descriptor=DESCRIPTOR)


register_format(INT4G128, _Int4G128Ops, builtin=True)
def _is_i4g128(d: FormatDescriptor) -> bool:
    return (d.number, d.bits, d.group_size, d.second_scale, d.zp_dtype, d.act_order) == ("int-sym", 4, 128, "none", None, False)


register_kernel(KernelEntry("marlin-uint4b8", "gpu_arena", _is_i4g128, (86, 120),
                            note="fused_marlin_moe without global scale: bf16 g128 scales (marlin_moe_permute_scales)"))
register_kernel(KernelEntry("avx2-w4a16-ggml-i4", "cpu", _is_i4g128, note="formhp_nvfp4_avx2.cpp KERNEL_W4A16_I4 (DecI4)"))
register_kernel(KernelEntry("zc-w16-ggml-i4", "zc", _is_i4g128, (86, 120), note="formhp_zc_math.cuh zc_row_dot_a16_i4, wfmt 1"))
register_kernel(KernelEntry("triton-ggml-i4-to-marlin", "cold", lambda d: _is_i4g128(d) and layout_kernels_on(), (86, 120),
                            note="nvfp4_expert_layout_kernels.ggml_i4_gate_up_to_marlin_gpu (WP15 B2 passes, SCALE_I4)"))
register_kernel(KernelEntry("torch-ggml-i4-to-marlin", "cold", _is_i4g128, note="int4_expert_layouts.ggml_i4_gate_up_to_marlin"))
