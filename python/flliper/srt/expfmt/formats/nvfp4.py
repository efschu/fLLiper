# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-1030: the ModelOpt NVFP4 entry (the line's format): E2M1 codes, e4m3 scale per 16 values, fp32 weight_scale_2 per
projection. GPU arena Marlin ``float4_e2m1f`` (nvfp4_expert_layouts), CPU rows ggml NVFP4 (formhp_cpu_nvfp4_avx2), cold ring the
WP15 Triton kernels, swap via the GPU layout kernels. Fremdprojekte: ModelOpt hf_quant_config, Basalt's ggml NVFP4 block (MIT),
vLLM / sglang Marlin NVFP4 repack (Apache-2.0) -- already in the tree, wrapped here.
"""

from __future__ import annotations

from flliper.srt.expfmt.descriptor import ExpertFormatError, FormatDescriptor
from flliper.srt.expfmt.entry import ExpertFormat, ExpertFormatOps, register_format
from flliper.srt.expfmt.registry import KernelEntry, register_kernel

DESCRIPTOR = FormatDescriptor("fp4-e2m1", 4, 16, "float8_e4m3fn", "modelopt", second_scale="global",
                              second_scale_dtype="float32")

_ON_LOGGED = [False]


def _cold_grouped_nvfp4_on() -> bool:
    """``FLLIPER_FORMHP_COLD_GROUPED_NVFP4`` (default ON, rule 14.10.; formhp-coldgroup-nvfp4-1104 = package G): NVFP4's cold
    converter declares ``grouped`` + ``grouped_scales`` and the ring's GROUPED layer call runs its layers (one convert over the
    used ring slices + ONE tier call per sub-chunk). 0 = NVFP4 keeps the per-wave path (A/B only). The master switch
    ``FLLIPER_FORMHP_COLD_GROUPED`` (and the ring geometry) still gate it."""
    try:
        from flliper.srt.environ import envs

        on = bool(envs.FLLIPER_FORMHP_COLD_GROUPED_NVFP4.get())
    except Exception:  # noqa: BLE001 -- no registry (unit context): the raw variable
        import os

        on = str(os.environ.get("FLLIPER_FORMHP_COLD_GROUPED_NVFP4", "1")).strip().lower() not in ("0", "false", "off", "no")
    if on and not _ON_LOGGED[0]:
        _ON_LOGGED[0] = True
        import logging

        logging.getLogger(__name__).info(
            "FORMHP-COLDGROUP-NVFP4 on: the cold ring computes NVFP4 stream-all layers with ONE convert over the used ring slices "
            "(gathered with their scales) + ONE tier call per sub-chunk instead of a per-wave convert + per-wave tier calls "
            "(same bytes, same kernels; the per-token sum follows the one call's slot order -- a computation order, rule 04.11); "
            "measured price to beat: COLDISSUE wave_ms 0.12-0.20 ms host per cold expert. Switch FLLIPER_FORMHP_COLD_GROUPED_NVFP4")
    return on


class _Nvfp4Ops(ExpertFormatOps):
    """ModelOpt NVFP4 (the line's format): nvfp4_expert_layouts / formhp_cpu_nvfp4 / the Triton layout kernels."""

    @staticmethod
    def marlin_block_from_layer(layer):
        """The tier module's arena after its quant method's Marlin repack: ModelOpt names (``w13_weight`` ... ``w13_weight_scale_2``, the
        default) or the names of the boot adapter's quant method (formhp-ctnv-1031: compressed-tensors ``w13_weight_packed`` ... with the
        ModelOpt-named global scales) -- whichever the module carries."""
        from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

        names = None
        for cand in (NVFP4.module_params(), NVFP4.layer_params):
            if all(hasattr(layer, p) for _f, p in cand):
                names = dict(cand)
                break
        if names is None or names["w13"] == "w13_weight":
            blk = nl.MarlinExpertBlock.from_nvfp4_layer(layer)     # the ModelOpt module: unchanged
        else:
            g = lambda f: getattr(layer, names[f]).data            # noqa: E731
            blk = nl.MarlinExpertBlock(w13=g("w13"), w2=g("w2"), s13=g("s13"), s2=g("s2"),
                                       gs13=g("gs13").reshape(-1, 1), gs2=g("gs2").reshape(-1, 1))
        blk.fmt = "nvfp4"
        return blk

    @staticmethod
    def load_projection(model_dir, layer, expert, proj):
        ad = NVFP4.adapter()
        if ad.name != "modelopt-nvfp4":   # formhp-ctnv-1031: the boot's adapter names the tensors (compressed-tensors NVFP4)
            return ad.read(model_dir, layer, expert, proj)
        from flliper.srt.layers.moe.formhp_cpu_nvfp4 import load_expert_projection

        return _Nvfp4Ops.projection_from_tensors(load_expert_projection(model_dir, layer, expert, proj))

    @staticmethod
    def projection_from_tensors(r, name=""):
        ad = NVFP4.adapter()
        if ad.name != "modelopt-nvfp4":
            return ad.from_tensors(r, name)
        from flliper.srt.expfmt.loaders.modelopt import from_tensors

        return from_tensors(r, name)

    @staticmethod
    def native_block(projs):
        """ModelOpt gate/up share ``weight_scale_2``; a checkpoint where they differ cannot be one Marlin w13 (refused by
        name)."""
        import torch

        from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

        w13, s13, w2, s2, g13, g2 = [], [], [], [], [], []
        for gate, up, down in projs:
            if gate[2] != up[2]:
                raise ExpertFormatError(
                    f"gate and up weight_scale_2 differ ({gate[2]} vs {up[2]}): the fused w13 of the Marlin/native "
                    "layout carries one global scale"
                )
            w13.append(torch.cat([gate[0], up[0]], 0))
            s13.append(torch.cat([gate[1], up[1]], 0))
            w2.append(down[0])
            s2.append(down[1])
            g13.append(gate[2])
            g2.append(down[2])
        return nl.native_block_from_checkpoint(
            torch.stack(w13), torch.stack(w2), torch.stack(s13), torch.stack(s2),
            torch.tensor(g13, dtype=torch.float32), torch.tensor(g2, dtype=torch.float32),
        )

    @staticmethod
    def native_to_marlin(nb, param_dtype):
        from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

        return nl.native_to_marlin(nb, param_dtype)

    @staticmethod
    def marlin_to_projections(block, slot):
        from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

        nb = nl.marlin_to_native(block, ids=[slot])
        h, i = nb.hidden, nb.inter
        s13 = nl.unswizzle_blockscale_batched(nb.s13, 2 * i, h // nl.GROUP)[0]
        s2 = nl.unswizzle_blockscale_batched(nb.s2, h, i // nl.GROUP)[0]
        w13 = nl.swap_gate_up(nb.w13[:1], 1)[0]  # [up, gate] -> [gate, up]
        s13 = nl.swap_gate_up(s13.unsqueeze(0), 1)[0]
        g13, g2 = float(nb.gs13[0]), float(nb.gs2[0])
        return (w13[:i], s13[:i], g13), (w13[i:], s13[i:], g13), (nb.w2[0], s2, g2)

    @staticmethod
    def dequant_projection_float64(proj):
        import torch

        from flliper.srt.layers.moe.formhp_cpu_nvfp4 import dequant_modelopt_float64

        return dequant_modelopt_float64(proj[0], proj[1], torch.tensor(proj[2]))

    @staticmethod
    def ggml_from_native(gate, up, down):
        from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

        return k.expert_from_native_projections(gate, up, down)

    @staticmethod
    def native_from_ggml(e):
        from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

        n_ff = e.n_ff
        wg, sg = nl.ggml_to_native(e.gu[:n_ff])
        wu, su = nl.ggml_to_native(e.gu[n_ff:])
        wd, sd = nl.ggml_to_native(e.down)
        return (wg, sg, float(e.sg)), (wu, su, float(e.su)), (wd, sd, float(e.sd))

    @staticmethod
    def cold_convert():
        from flliper.srt.layers.quantization.nvfp4_expert_layout_kernels import ggml_gate_up_to_marlin_gpu

        if not _cold_grouped_nvfp4_on():
            return ggml_gate_up_to_marlin_gpu
        # formhp-coldgroup-nvfp4-1104 (package G): NVFP4 rides the ring's GROUPED
        # layer call too -- the wave path spends 0.12-0.20 ms of rank 0's host thread per cold expert (COLDISSUE wave_ms 831 ms
        # at 8k, 1193 ms at 16k, ~1/3 of the critical path); one convert over the layer's used ring slices + ONE tier call per
        # sub-chunk instead of a per-wave convert and a per-wave-per-sub-chunk tier call. ``grouped`` = the ring computes whole
        # layers in one call; ``grouped_scales`` = the converter eats the rows' global scales (the cold stream gathers the used
        # slices AND their scales, see GpuStreamColdWave._grouped_layer). The experts compute with the SAME kernel on the SAME
        # bytes as per wave (the per-token sum order follows the slot order of the one call -- a computation order, rule 04.11).
        def convert_grouped(w13_gate_up, w2, gs13, gs2, block=None):
            return ggml_gate_up_to_marlin_gpu(w13_gate_up, w2, gs13, gs2, block=block)

        convert_grouped.grouped = True
        convert_grouped.grouped_scales = True
        convert_grouped.__name__ = "ggml_gate_up_to_marlin_gpu_grouped"
        return convert_grouped


NVFP4 = ExpertFormat("nvfp4", group=16, has_global_scale=True, ckpt_scale_bytes=1, marlin_scale_bytes=1,
                     marlin_scalar="float4_e2m1f", marlin_scale_dtype="float8_e4m3fn", zc_wfmt=0, cpu_kernel_name="w4a16",
                     store_layout="formhp-cpu-ggml-nvfp4/1", gpu_layout_kernels=True, exprec_chains=True,
                     fp4_tensor_cores=True,
                     descriptor=DESCRIPTOR)


register_format(NVFP4, _Nvfp4Ops, builtin=True)
def _is_nvfp4(d: FormatDescriptor) -> bool:
    return (d.number, d.bits, d.group_size, d.second_scale) == ("fp4-e2m1", 4, 16, "global")


register_kernel(KernelEntry("marlin-float4_e2m1f", "gpu_arena", _is_nvfp4, (86, 120), note="fused_marlin_moe, gs13/gs2 bf16 x 2**119"))
register_kernel(KernelEntry("avx2-w4a16-ggml-nvfp4", "cpu", _is_nvfp4, note="formhp_nvfp4_avx2.cpp KERNEL_W4A16 (Q8_0 = A/B)"))
register_kernel(KernelEntry("zc-w16-ggml-nvfp4", "zc", _is_nvfp4, (86, 120), note="formhp_zc_math.cuh zc_row_dot_a16, wfmt 0"))
register_kernel(KernelEntry("triton-ggml-nvfp4-to-marlin", "cold", _is_nvfp4, (86, 120),
                            note="nvfp4_expert_layout_kernels.ggml_gate_up_to_marlin_gpu"))
