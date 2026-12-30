# SPDX-License-Identifier: Apache-2.0

import logging
from contextlib import nullcontext
from typing import Callable, ContextManager, Optional

import torch

from flliper.srt.layers.quantization.marlin_utils import (
    USE_FP32_REDUCE_DEFAULT,
    marlin_make_workspace,
    marlin_permute_bias,
    marlin_permute_scales,
    should_use_atomic_add_reduce,
)
from flliper.srt.layers.quantization.utils import get_scalar_types
from flliper.srt.utils import is_cuda
from flliper.srt.utils.custom_op import register_custom_op

_is_cuda = is_cuda()
if _is_cuda:
    from flliper.jit_kernel.gptq_marlin import gptq_marlin_gemm
    from flliper.jit_kernel.gptq_marlin_repack import gptq_marlin_repack

ScalarType, scalar_types = get_scalar_types()

logger = logging.getLogger(__name__)


def fp8_pertensor_exact_enabled(always: bool = False) -> bool:
    """formhp-fp8t-1031 (weights are computed as in the checkpoint, never requantised; Notaus
    ``FLLIPER_FORMHP_FP8_EXACT_SCALES=0``, default ON): under ``--formhp`` a per-tensor FP8 expert module keeps the SEPARATE
    tensor scales of w1 (gate) and w3 (up) and runs them as per-channel Marlin scales instead of the stock "dequantise, take the
    max of the two scales, ``scaled_fp8_quant`` back" pass (``Fp8MoEMethod`` / ``CompressedTensorsW8A8Fp8MoE``
    ``process_weights_after_loading``), which rewrites the FP8 bytes of the smaller-scale projection."""
    from flliper.srt.environ import envs
    from flliper.srt.utils import get_bool_env_var

    if not get_bool_env_var("FLLIPER_FORMHP_FP8_EXACT_SCALES", "true"):
        return False
    # ``always``: a path that has no stock behaviour to preserve (weight-only FP8 MoE, formhp-fp8t-1031)
    return bool(always) or bool(envs.FLLIPER_FORMHP.get())


def fp8_fused_exponent_bias_into_scales(scales):
    fp8_exponent = 4
    if scales.dtype == torch.half:
        target_exponent = 5
    elif scales.dtype == torch.bfloat16:
        target_exponent = 8
    # exponent_bias_fp16 = 2 ** 4 - 2 ** 3 = 8
    # exponent_bias_bf16 = 2 ** 7 - 2 ** 3 = 120
    exponent_bias = 2 ** (target_exponent - 1) - 2 ** (fp8_exponent - 1)
    s = torch.ones_like(scales) * 2
    s = s**exponent_bias
    return scales * s


def fake_apply_fp8_marlin_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    workspace: torch.Tensor,
    size_n: int,
    size_k: int,
    bias: Optional[torch.Tensor],
    use_fp32_reduce: bool = USE_FP32_REDUCE_DEFAULT,
) -> torch.Tensor:
    out_shape = input.shape[:-1] + (size_n,)
    fake_output = torch.empty(out_shape, dtype=input.dtype, device=input.device)
    return fake_output


@register_custom_op(fake_impl=fake_apply_fp8_marlin_linear)
def apply_fp8_marlin_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    workspace: torch.Tensor,
    size_n: int,
    size_k: int,
    bias: Optional[torch.Tensor],
    use_fp32_reduce: bool = USE_FP32_REDUCE_DEFAULT,
) -> torch.Tensor:
    # For GPUs that lack FP8 hardware support, we can leverage the
    # Marlin kernel for fast weight-only FP8 quantization

    reshaped_x = input.reshape(-1, input.shape[-1])
    out_shape = input.shape[:-1] + (size_n,)

    use_atomic_add = should_use_atomic_add_reduce(
        m=reshaped_x.size(0), n=size_n, k=size_k, device=input.device, dtype=input.dtype
    )

    output = gptq_marlin_gemm(
        a=reshaped_x,
        c=None,
        b_q_weight=weight,
        b_scales=weight_scale,
        global_scale=None,
        b_zeros=None,
        g_idx=None,
        perm=None,
        workspace=workspace,
        b_q_type=scalar_types.float8_e4m3fn,
        size_m=reshaped_x.size(0),
        size_n=size_n,
        size_k=size_k,
        use_atomic_add=use_atomic_add,
        use_fp32_reduce=use_fp32_reduce,
    )

    if bias is not None:
        output.add_(bias)

    return output.reshape(out_shape)


def _survivor_scope(born_in):
    """The allocation context of a tensor that STAYS on the layer (see
    ``prepare_fp8_layer_for_marlin(born_in=...)``); a no-op without a hook."""
    return born_in() if born_in is not None else nullcontext()


def _as_survivor(t: torch.Tensor, born_in) -> torch.Tensor:
    """``t`` computed in the caller's (transient) pool: copied into a fresh
    block born under ``born_in``. Without a hook ``t`` itself is the survivor."""
    if born_in is None:
        return t
    with born_in():
        fresh = torch.empty(t.shape, dtype=t.dtype, device=t.device)
    fresh.copy_(t)
    return fresh


def prepare_fp8_layer_for_marlin(
    layer: torch.nn.Module,
    size_k_first: bool = True,
    *,
    born_in: Optional[Callable[[], ContextManager]] = None,
) -> None:
    """Repack an fp8 linear into Marlin's layout.

    ``born_in`` (27B line, pdflip H39 for FP8; default None = unchanged): a
    context-manager factory under which the SURVIVORS are allocated -- the lock
    workspace, the repacked weight, the permuted scales, the bias. The caller
    runs this function OUTSIDE the pdflip tag pool
    (``pdflip_memory_saver.outside_tag_pool``) and passes
    ``pdflip_memory_saver.back_into_tag_pool``: the repack's working set then
    dies in the load's transient pool (handed back after load), and the
    checkpoint-format weight is released right before its Marlin survivor is
    born, which takes its block of the tag pool -- instead of both staying as
    dead blocks of the tag pool, which the flip pauses and resumes with the tag
    (weg2xsn441: tms - walk 1.5-4.1 GiB per rank)."""
    logger.warning_once(
        "Your GPU does not have native support for FP8 computation but "
        "FP8 quantization is being used. Weight-only FP8 compression will "
        "be used leveraging the Marlin kernel. This may degrade "
        "performance for compute-heavy workloads."
    )

    part_size_n = layer.output_size_per_partition
    part_size_k = layer.input_size_per_partition
    weight_block_size = getattr(layer, "weight_block_size", None)

    if size_k_first:
        assert layer.weight.shape == (part_size_k, part_size_n)
    else:
        assert layer.weight.shape == (part_size_n, part_size_k)

    device = layer.weight.device

    # WORKSPACE (a survivor)
    with _survivor_scope(born_in):
        layer.workspace = marlin_make_workspace(device)

    # WEIGHT
    # Repack weights to marlin format
    perm = torch.empty(0, dtype=torch.int, device=device)
    qweight = pack_fp8_to_int32(layer.weight, size_k_first)
    if not size_k_first:
        qweight = qweight.T.contiguous()
    if born_in is not None:
        # H39: the checkpoint-format weight dies HERE, before its survivor is
        # born -- ``qweight`` is a copy by now (``.T.contiguous()``) -- so the
        # repacked weight takes the freed block of the tag pool (same byte
        # count, N*K) instead of leaving it behind as a dead block.
        layer.weight = None

    with _survivor_scope(born_in):
        marlin_qweight = gptq_marlin_repack(
            b_q_weight=qweight,
            perm=perm,
            size_k=part_size_k,
            size_n=part_size_n,
            num_bits=8,
        )
    layer.weight = torch.nn.Parameter(marlin_qweight, requires_grad=False)

    # WEIGHT SCALES
    # Permute scales
    if "weight_scale" in dir(layer):
        scales = layer.weight_scale.to(layer.orig_dtype)
    elif "weight_scale_inv" in dir(layer):
        scales = layer.weight_scale_inv.to(layer.orig_dtype)
        del layer.weight_scale_inv

    group_size = -1 if weight_block_size is None else weight_block_size[1]

    # marlin kernel only support channel-wise and group-wise quantization
    # we need to convert the scales
    if weight_block_size is None:
        if scales.nelement() == 1:
            # tensor-wise quantization -> channel-wise quantization
            # (1, 1) =>(repeat)=> (1, size_n)
            scales = scales.view(1, 1).repeat_interleave(part_size_n, 1)
        elif scales.nelement() > 1 and scales.nelement() != part_size_n:
            assert part_size_n % scales.nelement() == 0
            s_size = scales.nelement()
            # tensor-wise quantization (for gate-up proj)
            #     -> channel-wise quantization
            # (1, s_size) =>(repeat)=> (1, size_n)
            scales = scales.view(1, s_size)
            scales = scales.repeat_interleave(part_size_n // s_size, 1)
        else:
            # channel-wise quantization
            # (1, size_n)
            scales = scales.view(1, part_size_n)
    else:
        # block-wise quantization -> group-wise quantization
        # (size_k // block_size[1], ceil(size_n / block_size[0]))
        #  =>(repeat)=> (size_k // block_size[1], size_n)
        if not size_k_first:
            scales = scales.T.contiguous()
        block_n = weight_block_size[0]
        scales = scales.repeat_interleave(block_n, 1)
        # size_n may not divisible by block_size[0]
        scales = scales[:, :part_size_n]

    marlin_scales = marlin_permute_scales(
        s=scales, size_k=part_size_k, size_n=part_size_n, group_size=group_size
    )
    marlin_scales = fp8_fused_exponent_bias_into_scales(marlin_scales)
    marlin_scales = _as_survivor(marlin_scales, born_in)
    layer.weight_scale = torch.nn.Parameter(marlin_scales, requires_grad=False)

    if hasattr(layer, "bias") and layer.bias is not None:
        assert layer.bias.shape == (part_size_n,)
        bias = _as_survivor(marlin_permute_bias(layer.bias), born_in)
        layer.bias = torch.nn.Parameter(bias, requires_grad=False)


def prepare_moe_fp8_layer_for_marlin(
    layer: torch.nn.Module, size_k_first: bool = True
) -> None:
    logger.warning_once(
        "Your GPU does not have native support for FP8 computation but "
        "FP8 quantization is being used. Weight-only FP8 compression will "
        "be used leveraging the Marlin kernel. This may degrade "
        "performance for compute-heavy workloads."
    )

    # Use the actual expert count of the local weight tensor (covers fused
    # shared experts / EP-local slices, where layer.num_experts may differ).
    e = layer.w13_weight.shape[0]
    k = layer.hidden_size
    n = layer.intermediate_size_per_partition
    weight_block_size = getattr(layer, "weight_block_size", None)

    # WORKSPACE
    device = layer.w13_weight.device
    layer.workspace = marlin_make_workspace(device, 4)
    perm = torch.empty(0, dtype=torch.int, device=device)

    # WEIGHT
    # Repack weights to marlin format
    for name in ["w13_weight", "w2_weight"]:
        weight = getattr(layer, name)
        tensor_list = []
        if "w13" in name:
            size_n, size_k = n * 2, k
        else:
            size_n, size_k = k, n

        if size_k_first:
            assert weight.shape == (e, size_k, size_n)
        else:
            assert weight.shape == (e, size_n, size_k)

        for i in range(e):
            qweight = pack_fp8_to_int32(weight[i], size_k_first)
            if not size_k_first:
                qweight = qweight.T.contiguous()

            marlin_qweight = gptq_marlin_repack(
                b_q_weight=qweight, perm=perm, size_k=size_k, size_n=size_n, num_bits=8
            )
            tensor_list.append(marlin_qweight)

        weight = torch.cat([x.unsqueeze(0) for x in tensor_list], 0)
        weight = torch.nn.Parameter(weight, requires_grad=False)

        setattr(layer, name, weight)

    # WEIGHT SCALES
    # Permute scales
    group_size = -1 if weight_block_size is None else weight_block_size[1]

    for name in ["w13", "w2"]:
        if name + "_weight_scale" in dir(layer):
            new_name = name + "_weight_scale"
            scales = getattr(layer, new_name).to(layer.orig_dtype)
            delattr(layer, new_name)
        elif name + "_weight_scale_inv" in dir(layer):
            new_name = name + "_weight_scale_inv"
            scales = getattr(layer, new_name).to(layer.orig_dtype)
            delattr(layer, new_name)

        tensor_list = []
        if "w13" in name:
            size_n, size_k = n * 2, k
        else:
            size_n, size_k = k, n

        # marlin kernel only support channel-wise and group-wise quantization
        # we need to convert the scales
        if weight_block_size is None:
            if scales.nelement() == e:
                # tensor-wise quantization -> channel-wise quantization
                # (e, 1, 1) =>(repeat)=> (e, 1, size_n)
                scales = scales.view(e, 1, 1).repeat_interleave(size_n, 2)
            elif name == "w13" and scales.nelement() == 2 * e:
                # formhp-fp8t-1031: per-tensor FP8 with SEPARATE gate / up scales, (e, 2) as the checkpoint ships them (w1 = the
                # gate rows, w3 = the up rows of w13): every gate output row carries the gate scale, every up row the up scale.
                # A broadcast of the shipped values -- no new value, the FP8 bytes stay as they are.
                assert size_n % 2 == 0
                scales = scales.view(e, 1, 2).repeat_interleave(size_n // 2, 2)
            elif scales.nelement() > e and scales.nelement() != e * size_n:
                assert (e * size_n) % scales.nelement() == 0
                s_size = scales.nelement() // e
                # tensor-wise quantization (for gate-up proj)
                #     -> channel-wise quantization
                # (e, 1, s_size) =>(repeat)=> (e, 1, size_n)
                scales = scales.view(e, 1, s_size)
                scales = scales.repeat_interleave(size_n // s_size, 2)
            else:
                # channel-wise quantization
                # (e, 1, size_n)
                scales = scales.view(e, 1, size_n)
        else:
            # block-wise quantization -> group-wise quantization
            # (e, size_k // block_size[1], ceil(size_n / block_size[0]))
            #  =>(repeat)=> (e, size_k // block_size[1], size_n)
            if not size_k_first:
                scales = scales.permute(0, 2, 1)
            block_n = weight_block_size[0]
            scales = scales.repeat_interleave(block_n, 2)
            # size_n may not divisible by block_size[0]
            scales = scales[..., :size_n].contiguous()

        for i in range(e):
            marlin_scales = marlin_permute_scales(
                s=scales[i], size_k=size_k, size_n=size_n, group_size=group_size
            )
            tensor_list.append(marlin_scales)

        scales = torch.cat([x.unsqueeze(0) for x in tensor_list], 0)
        scales = fp8_fused_exponent_bias_into_scales(scales)
        scales = torch.nn.Parameter(scales, requires_grad=False)

        setattr(layer, name + "_weight_scale", scales)

    # BIAS
    # Permute bias
    for name in ["w13_bias", "w2_bias"]:
        if not hasattr(layer, name):
            continue
        bias = getattr(layer, name).to(layer.orig_dtype)

        tensor_list = []
        for i in range(e):
            expert_bias = bias[i]

            tensor_list.append(marlin_permute_bias(expert_bias))

        bias = torch.cat([x.unsqueeze(0) for x in tensor_list], 0)
        bias = torch.nn.Parameter(bias, requires_grad=False)
        setattr(layer, name, bias)


def prepare_fp8_moe_for_marlin(layer: torch.nn.Module, *, block_quant: bool, weight_block_size=None) -> None:
    """Convert the fp8 expert weights of this rank to Marlin W8A16 format (the body of ``Fp8MoEMethod._prepare_marlin_moe``, shared
    with the compressed-tensors FP8 MoE scheme: formhp-fp8t-1031).

    Shard geometry is untouched globally; if this rank's expert intermediate shard is not Marlin-tile aligned (n % 64, possible
    under uneven TP unit splits), the intermediate dimension is zero-padded locally -- padded gate/up channels produce
    silu(0)*0 = 0 and the padded w2 input columns are zero weights, so the result is numerically identical. The scales are the
    checkpoint's own (per-tensor (E, 2) / (E,), per-channel (E, N, 1), block (E, N/bn, K/bk)): ``prepare_moe_fp8_layer_for_marlin``
    broadcasts them to Marlin's channel / group form, the FP8 bytes are only repacked."""
    from flliper.srt.layers.quantization.marlin_utils import check_moe_marlin_supports_layer

    n = layer.intermediate_size_per_partition
    pad_to = 64
    n_pad = (n + pad_to - 1) // pad_to * pad_to
    if n_pad != n:
        if block_quant:
            raise ValueError(
                "FP8 Marlin MoE fallback: block-quantized experts with a "
                f"non-tile-aligned intermediate shard ({n} % {pad_to} != 0) "
                "are not supported (padding would break block-scale "
                "alignment)."
            )
        e = layer.w13_weight.shape[0]
        k = layer.w13_weight.shape[2]
        w13 = layer.w13_weight.data.view(e, 2, n, k)
        w13_padded = torch.zeros((e, 2, n_pad, k), dtype=w13.dtype, device=w13.device)
        w13_padded[:, :, :n, :] = w13
        layer.w13_weight = torch.nn.Parameter(w13_padded.view(e, 2 * n_pad, k), requires_grad=False)
        w2 = layer.w2_weight.data
        w2_padded = torch.zeros((e, w2.shape[1], n_pad), dtype=w2.dtype, device=w2.device)
        w2_padded[:, :, :n] = w2
        layer.w2_weight = torch.nn.Parameter(w2_padded, requires_grad=False)
        # formhp-review4-1031: PER-CHANNEL w13 scales ((E, 2n[, 1]) -- compressed-tensors channel FP8) must grow with the padded rows. Left
        # alone, the repack either asserts (n does not divide n_pad) or, for tiny shards (n_pad a multiple of n), broadcasts every scale
        # twice -- silently wrong. The padded rows hold zero weights, their scale value is irrelevant (1.0). Per-tensor ((E, 2) / (E,))
        # scales do not depend on the rows; w2's scales run over the hidden dimension.
        s13 = getattr(layer, "w13_weight_scale", None)
        if s13 is not None and n > 1 and s13.nelement() == e * 2 * n:
            s13p = torch.ones((e, 2, n_pad), dtype=s13.dtype, device=s13.device)
            s13p[:, :, :n] = s13.reshape(e, 2, n)
            layer.w13_weight_scale = torch.nn.Parameter(
                s13p.reshape((e, 2 * n_pad, 1) if s13.dim() == 3 else (e, 2 * n_pad)), requires_grad=False
            )
        layer.intermediate_size_per_partition = n_pad
        logger.info(
            "FP8 Marlin MoE fallback: zero-padded expert intermediate shard %d -> %d for Marlin tile alignment.",
            n,
            n_pad,
        )

    # ``prepare_moe_fp8_layer_for_marlin`` reads the block structure from the LAYER. ``CompressedTensorsW8A8Fp8MoE`` sets it in
    # create_weights, ``Fp8MoEMethod`` never did: its block-FP8 experts (Qwen3-30B-A3B-FP8, Qwen3.6-35B-A3B-FP8) reached the repack with
    # ``weight_block_size`` None and their [E, 2N/128, K/128] block scales were broadcast as if they were channel scales (every row of
    # an expert got some other block's scale; no assertion fires). formhp-fp8t-1031.
    layer.weight_block_size = weight_block_size
    group_size = -1 if weight_block_size is None else weight_block_size[1]
    if not check_moe_marlin_supports_layer(layer, group_size):
        raise ValueError(
            "FP8 Marlin MoE fallback: layer does not satisfy Marlin "
            f"constraints (hidden_size={layer.hidden_size}, "
            f"intermediate_size_per_partition={layer.intermediate_size_per_partition}, "
            f"group_size={group_size})."
        )

    # w13/w2 are stored (num_experts, size_n, size_k) -> size_k_first=False
    prepare_moe_fp8_layer_for_marlin(layer, size_k_first=False)
    torch.cuda.empty_cache()


def pack_fp8_to_int32(
    fp8_tensor: torch.Tensor, size_k_first: bool = True
) -> torch.Tensor:
    """
    Repack FP8 weights to gptq format (packed int32 elements)
    """
    assert fp8_tensor.dtype == torch.float8_e4m3fn
    assert fp8_tensor.ndim == 2

    fp8_tensor = fp8_tensor.T if size_k_first else fp8_tensor
    fp8_tensor = fp8_tensor.contiguous()
    # fp8_tensor is contiguous and have shape (N, K) now
    # with `.view(torch.int32)`, it become (N, K // 4)
    int32_tensor = fp8_tensor.view(torch.int32)
    return int32_tensor.T.contiguous() if size_k_first else int32_tensor


def marlin_quant_fp8_torch(weight, group_size):
    size_n, size_k = weight.shape
    device = weight.device

    if group_size != -1:
        scales = weight.view(size_n, -1, group_size).abs().max(-1)[0] / 448
        repeated_scales = scales.repeat_interleave(group_size, 1)
        fp8_weight = (weight / repeated_scales).to(torch.float8_e4m3fn)
        weight_ref = fp8_weight.to(weight.dtype) * repeated_scales
    else:
        scales = weight.view(size_n, 1, group_size).abs().max(-1)[0] / 448
        repeated_scales = scales.repeat_interleave(size_k, 1)
        fp8_weight = (weight / repeated_scales).to(torch.float8_e4m3fn)
        weight_ref = fp8_weight.to(weight.dtype) * repeated_scales

    packed_weight = pack_fp8_to_int32(fp8_weight, False).T.contiguous()
    marlin_qweight = gptq_marlin_repack(
        b_q_weight=packed_weight,
        perm=torch.empty(0, dtype=torch.int, device=device),
        size_k=size_k,
        size_n=size_n,
        num_bits=8,
    )

    marlin_scales = marlin_permute_scales(
        s=scales.T, size_k=size_k, size_n=size_n, group_size=group_size
    )

    marlin_scales = fp8_fused_exponent_bias_into_scales(marlin_scales)

    return weight_ref.T, marlin_qweight, marlin_scales
