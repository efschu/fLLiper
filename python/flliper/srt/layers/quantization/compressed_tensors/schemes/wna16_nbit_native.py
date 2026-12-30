# SPDX-License-Identifier: Apache-2.0
"""Native N-bit route of :class:`CompressedTensorsWNA16` (desk/wna16-nbit-native-1030).


Every compressed-tensors ``pack-quantized`` width Marlin does not know (1, 2, 3, 5, 6, 7 bit; symmetric or with a zero point;
group, channel or act-order scales) keeps its checkpoint tensors exactly as loaded -- packed int32 words in the checkpoint's own
packing (dense bitstream or compressed-tensors per-word, detected from the loaded shape), scales in the checkpoint dtype -- and
is computed by ``layers/quantization/wna16_nbit_triton.py``. 4 and 8 bit stay on Marlin (the order allows it) unless
``FLLIPER_WNA16_NBIT_NATIVE_BITS`` names them. ``FLLIPER_WNA16_NBIT_NATIVE=0`` is the emergency stop to the 2026-09-16 widening.

Split out of the scheme module so the Marlin scheme does not grow; the H39 pool helpers stay there and are imported lazily
(no import cycle).
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

import torch

from flliper.srt.layers.parameter import (
    BasevLLMParameter,
    ChannelQuantScaleParameter,
    GroupQuantScaleParameter,
    PackedColumnParameter,
    PackedvLLMParameter,
    RowvLLMParameter,
)
from flliper.srt.layers.quantization.marlin_utils import marlin_repeat_scales_on_all_ranks
from flliper.srt.layers.quantization.utils import replace_parameter

logger = logging.getLogger(__name__)

_LOGGED = False


class _H39:
    """The scheme module's pool helpers (lazy: the scheme imports this module)."""

    def __init__(self):
        from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_wNa16 as W

        self.checkpoint_format_scope = W._checkpoint_format_scope
        self.survivor = W._survivor
        self.outside_pool_armed = W.dense_repack_outside_pool_armed


_H39_INST: Optional[_H39] = None


def _h39() -> _H39:
    global _H39_INST
    if _H39_INST is None:
        _H39_INST = _H39()
    return _H39_INST


def native_nbit_armed() -> bool:
    """FLLIPER_WNA16_NBIT_NATIVE (default True): widths Marlin does not know are
    computed from the checkpoint packing. False = emergency stop to the
    2026-09-16 widening (6 bit -> 8 bit Marlin)."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_WNA16_NBIT_NATIVE.get())


def native_extra_bits() -> frozenset:
    from flliper.srt.environ import envs

    raw = str(envs.FLLIPER_WNA16_NBIT_NATIVE_BITS.get() or "")
    return frozenset(int(t) for t in raw.replace(" ", "").split(",") if t)


class _CheckpointAdoptMixin:
    """Native N-bit (desk/wna16-nbit-native-1030): on its FIRST load the
    parameter takes what the checkpoint holds instead of converting it --

    * ``_adopt_dtype``: the checkpoint dtype of a floating tensor (Minachist's
      group scales are fp16; copied into the bf16 model dtype they lost three
      mantissa bits -- copy_with_check allows fp16 -> bf16 silently);
    * ``_adopt_bits`` + ``_adopt_codes``: the per-word packing of
      ``compressed_tensors.pack_to_int32`` (floor(32/b) codes per int32) when
      the checkpoint rows are longer than the dense bitstream the parameter
      was created for; only where the packed dim is not partitioned.

    The replacement is born in the checkpoint scope like the original (H39);
    ``process_weights_after_loading`` re-homes every native tensor."""

    _adopt_dtype: bool = False
    _adopt_bits: Optional[int] = None
    _adopt_codes: Optional[int] = None
    _ckpt_loads: int = 0

    def _adopt(self, loaded: torch.Tensor) -> None:
        cur = self.data
        new_dtype = cur.dtype
        if self._adopt_dtype and loaded.dtype != cur.dtype:
            if not (loaded.is_floating_point() and cur.is_floating_point()):
                raise ValueError(
                    f"native N-bit: checkpoint dtype {loaded.dtype} cannot replace {cur.dtype}"
                )
            new_dtype = loaded.dtype
        new_shape = list(cur.shape)
        bits = self._adopt_bits
        if bits is not None and 32 % bits != 0 and self._adopt_codes is not None:
            from flliper.srt.layers.quantization.wna16_nbit_triton import (
                LAYOUT_WORD,
                words_per_row,
            )

            pd = self.packed_dim
            if loaded.dim() == cur.dim() and loaded.shape[pd] != cur.shape[pd]:
                if loaded.shape[pd] == words_per_row(self._adopt_codes, bits, LAYOUT_WORD):
                    new_shape[pd] = int(loaded.shape[pd])
                    self._packed_factor = 32 // bits
        if new_dtype != cur.dtype or new_shape != list(cur.shape):
            if self._ckpt_loads:
                raise ValueError(
                    "native N-bit: checkpoint shards of one parameter disagree in "
                    f"dtype/packing ({cur.dtype} {tuple(cur.shape)} vs {loaded.dtype} "
                    f"{tuple(loaded.shape)})"
                )
            with _h39().checkpoint_format_scope():
                self.data = torch.empty(new_shape, dtype=new_dtype, device=cur.device)
        self._ckpt_loads += 1

    def load_column_parallel_weight(self, loaded_weight, *args, **kwargs):
        self._adopt(loaded_weight)
        return super().load_column_parallel_weight(loaded_weight, *args, **kwargs)

    def load_row_parallel_weight(self, loaded_weight, *args, **kwargs):
        self._adopt(loaded_weight)
        return super().load_row_parallel_weight(loaded_weight, *args, **kwargs)

    def load_merged_column_weight(self, loaded_weight, **kwargs):
        self._adopt(loaded_weight)
        return super().load_merged_column_weight(loaded_weight, **kwargs)

    def load_qkv_weight(self, loaded_weight, **kwargs):
        self._adopt(loaded_weight)
        return super().load_qkv_weight(loaded_weight, **kwargs)


class _NativePackedParameter(_CheckpointAdoptMixin, PackedvLLMParameter):
    pass


class _NativeGroupScaleParameter(_CheckpointAdoptMixin, GroupQuantScaleParameter):
    _adopt_dtype = True


class _NativeChannelScaleParameter(_CheckpointAdoptMixin, ChannelQuantScaleParameter):
    _adopt_dtype = True


class _NativePackedColumnParameter(_CheckpointAdoptMixin, PackedColumnParameter):
    pass


_NativeRowParameter = RowvLLMParameter


def create_native_weights(scheme, layer: torch.nn.Module,
                          output_size_per_partition: int, input_size: int,
                          output_partition_sizes: list[int],
                          input_size_per_partition: int,
                          params_dtype: torch.dtype,
                          weight_loader: Callable) -> None:
    """Checkpoint-format parameters that STAY as loaded (native N-bit).

    Same names and shapes as the Marlin route (the loaders and the
    checkpoint do not change), but: the packed weight is the dense
    bitstream ceil(in*b/32) words per row and adopts the per-word packing
    if the checkpoint has it; the scales adopt the checkpoint dtype; the
    zero points keep their packing along the output dim. Everything is
    born in the checkpoint scope (H39) and re-homed in
    process_weights_after_loading."""
    from flliper.srt.layers.quantization.wna16_nbit_triton import (
        LAYOUT_DENSE,
        words_per_row,
    )

    bits = scheme.src_num_bits
    group_size = scheme.group_size if scheme.group_size != -1 else input_size
    row_parallel = input_size != input_size_per_partition
    partition_scales = not marlin_repeat_scales_on_all_ranks(
        scheme.has_g_idx, scheme.group_size, row_parallel)
    scales_and_zp_size = -(-input_size // group_size)
    if partition_scales:
        assert input_size_per_partition % group_size == 0
        scales_and_zp_size = input_size_per_partition // group_size
    layer._nbit_k = input_size_per_partition
    layer._nbit_params_dtype = params_dtype   # desk/formhp-w6gemm-1031: the activation dtype Humming's meta is built for
    layer._nbit_n = output_size_per_partition
    layer._nbit_group = scheme.group_size if scheme.group_size != -1 else -1
    merged = len(output_partition_sizes) > 1

    with _h39().checkpoint_format_scope():
        weight = _NativePackedParameter(
            input_dim=1, output_dim=0, weight_loader=weight_loader,
            packed_factor=scheme.pack_factor, packed_dim=1,
            data=torch.empty(
                output_size_per_partition,
                words_per_row(input_size_per_partition, bits, LAYOUT_DENSE),
                dtype=torch.int32,
            ))
        weight._adopt_bits = bits
        weight._adopt_codes = None if row_parallel else input_size_per_partition

        scale_args = {
            "weight_loader": weight_loader,
            "data": torch.empty(output_size_per_partition, scales_and_zp_size,
                                dtype=params_dtype),
        }
        zp_args = {
            "weight_loader": weight_loader,
            "data": torch.zeros(
                words_per_row(output_size_per_partition, bits, LAYOUT_DENSE),
                scales_and_zp_size, dtype=torch.int32),
        }
        if not partition_scales:
            weight_scale = _NativeChannelScaleParameter(output_dim=0, **scale_args)
            if not scheme.symmetric:
                qzeros = _NativePackedColumnParameter(
                    output_dim=0, packed_dim=0, packed_factor=scheme.pack_factor,
                    **zp_args)
        else:
            weight_scale = _NativeGroupScaleParameter(output_dim=0, input_dim=1,
                                                      **scale_args)
            if not scheme.symmetric:
                qzeros = _NativePackedParameter(
                    input_dim=1, output_dim=0, packed_dim=0,
                    packed_factor=scheme.pack_factor, **zp_args)
        if not scheme.symmetric:
            qzeros._adopt_bits = bits
            # per-word zero points can only be adopted where one shard is
            # the whole output dim (a merged / column-sharded N cannot be
            # cut at a word boundary of floor(32/b) codes)
            qzeros._adopt_codes = (
                None if merged or getattr(layer, "tp_size", 1) > 1
                else output_size_per_partition)

    weight_shape = BasevLLMParameter(data=torch.empty(2, dtype=torch.int64),
                          weight_loader=weight_loader)
    layer.register_parameter("weight_packed", weight)
    layer.register_parameter("weight_scale", weight_scale)
    layer.register_parameter("weight_shape", weight_shape)
    if not scheme.symmetric:
        layer.register_parameter("weight_zero_point", qzeros)
    if scheme.has_g_idx:
        with _h39().checkpoint_format_scope():
            g_idx_data = torch.empty(input_size_per_partition, dtype=torch.int32)
        layer.register_parameter("weight_g_idx", _NativeRowParameter(
            data=g_idx_data, input_dim=0, weight_loader=weight_loader))

def finalize_native(scheme, layer: torch.nn.Module) -> None:
    """Detect the packing from what was loaded, check every extent, and
    re-home the checkpoint tensors (H39: born in the load's transient pool,
    they must live in the tag pool). No value is touched."""
    from flliper.srt.layers.quantization.wna16_nbit_triton import (
        SCALE_ELEM,
        detect_layout,
        scale_mode_for,
    )

    bits = scheme.src_num_bits
    k, n = int(layer._nbit_k), int(layer._nbit_n)
    wp = layer.weight_packed
    if wp.dim() != 2 or wp.shape[0] != n:
        raise ValueError(f"native N-bit: weight_packed {tuple(wp.shape)} for [{n}, {k}]")
    layer._nbit_layout = detect_layout(int(wp.shape[1]), k, bits)
    ws = layer.weight_scale
    if ws.dim() != 2 or ws.shape[0] != n:
        raise ValueError(f"native N-bit: weight_scale {tuple(ws.shape)} for {n} outputs")
    layer._nbit_zp_layout = 0
    zp = getattr(layer, "weight_zero_point", None)
    if zp is not None:
        layer._nbit_zp_layout = detect_layout(int(zp.shape[0]), n, bits)
    gidx = getattr(layer, "weight_g_idx", None)
    layer._nbit_mode = scale_mode_for(layer._nbit_group, k, gidx is not None)
    if gidx is not None and layer._nbit_mode != SCALE_ELEM:
        raise AssertionError("native N-bit: act-order must use per-element scales")

    names = ["weight_packed", "weight_scale", "weight_zero_point", "weight_g_idx"]

    def _rehome(stepped_out: bool) -> None:
        for name in names:
            p = getattr(layer, name, None)
            if p is None:
                continue
            data = p.data
            if data.dim() == 2 and data.stride(1) != 1:
                # row-major for the kernel's byte view (e.g. a [words, 1]
                # zero-point column with stride (1, words))
                fresh = torch.empty(data.shape, dtype=data.dtype, device=data.device)
                fresh.copy_(data)
                data = fresh
            replace_parameter(
                layer, name,
                torch.nn.Parameter(_h39().survivor(data.contiguous(), stepped_out),
                                   requires_grad=False))

    if _h39().outside_pool_armed():
        from flliper.srt.managers.pdflip_memory_saver import outside_tag_pool

        with outside_tag_pool(reason="ct-nbit-native") as stepped_out:
            _rehome(bool(stepped_out))
    else:
        _rehome(False)
    type(scheme)._kernel_backends_being_used.add("nbit-native")
    global _LOGGED
    if not _LOGGED:
        _LOGGED = True
        logger.info(
            "WNA16-NBIT native armed: %d-bit %s, group %s, %s, scales %s "
            "(checkpoint packing computed as loaded; no widening)",
            bits, "dense-bitstream" if layer._nbit_layout == 0 else "per-word",
            layer._nbit_group, "symmetric" if zp is None else "zero-point",
            layer.weight_scale.dtype,
        )


def _cuda_armed() -> bool:
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_WNA16_NBIT_CUDA.get())


def _gemv_max_m() -> int:
    from flliper.srt.environ import envs

    return int(envs.FLLIPER_WNA16_NBIT_GEMV_MAX_M.get())


def _mma_max_m() -> int:
    from flliper.srt.environ import envs

    return int(envs.FLLIPER_WNA16_NBIT_MMA_MAX_M.get())


def _prefill_chunk_bytes() -> int:
    from flliper.srt.environ import envs

    return int(envs.FLLIPER_WNA16_NBIT_PREFILL_CHUNK_MIB.get()) << 20


def _aligned16(t: torch.Tensor) -> bool:
    return t.stride(-1) == 1 and (t.stride(0) * t.element_size()) % 16 == 0 and t.data_ptr() % 16 == 0


def _prefill_cuda(cu, x2, w, s, *, bits, k, group, zp, bias):
    """Prefill: dequant (one RNE rounding of the exact (c - z) * s) into a transient, cuBLAS, drop the transient. The
    transient is capped at FLLIPER_WNA16_NBIT_PREFILL_CHUNK_MIB by cutting N (not with a zero point: its packing runs
    down N and is not cut at word boundaries)."""
    n = w.shape[0]
    rows = max(64, (_prefill_chunk_bytes() // (k * x2.element_size())) // 64 * 64)
    if rows >= n or zp is not None:
        wt = cu.dequant(w, s, bits=bits, k=k, group=group, out_dtype=x2.dtype, zero_point=zp)
        y = torch.matmul(x2, wt.t())
        del wt
    else:
        y = torch.empty((x2.shape[0], n), dtype=x2.dtype, device=x2.device)
        for a in range(0, n, rows):
            b = min(n, a + rows)
            wt = cu.dequant(w[a:b], s[a:b], bits=bits, k=k, group=group, out_dtype=x2.dtype)
            y[:, a:b] = torch.matmul(x2, wt.t())
            del wt
    if bias is not None:
        y += bias
    return y


def apply_native(scheme, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
    """Dense bitstream, K/group multiples of 32, no act-order -> CUDA: CUDA-core GEMV (M <= GEMV_MAX_M) or tensor-core
    MMA (M <= MMA_MAX_M), both on the exact checkpoint codes with the scale applied in fp32 after the products; above
    that a dequant transient + cuBLAS. Everything else -> the generic Triton kernel."""
    from flliper.srt.layers.quantization.wna16_nbit_triton import LAYOUT_DENSE, wna16_nbit_gemm

    hm = layer.__dict__.get("_humming")
    if hm is not None:
        # desk/formhp-w6gemm-1031: adopted by Humming at load (wna16_humming.finalize: lossless repack + correctness / speed gate)
        return hm.apply(x, bias)
    bits, k, group = scheme.src_num_bits, int(layer._nbit_k), int(layer._nbit_group)
    w, s = layer.weight_packed, layer.weight_scale
    zp = getattr(layer, "weight_zero_point", None)
    gidx = getattr(layer, "weight_g_idx", None)
    if (
        gidx is None
        and x.is_cuda
        and layer._nbit_layout == LAYOUT_DENSE
        and (zp is None or layer._nbit_zp_layout == LAYOUT_DENSE)
        and _cuda_armed()
    ):
        from flliper.jit_kernel import wna16_nbit as cu

        g = k if group == -1 or group >= k else group
        x2 = x.reshape(-1, x.shape[-1])
        if cu.supported(x2, w, s, bits, k, g):
            if not _aligned16(x2):
                x2 = x2.contiguous()
            if _aligned16(x2):
                m = x2.shape[0]
                mma_ok = m <= _mma_max_m() and k % 64 == 0 and g % 64 == 0
                tc = cu.table_choice(m, w.shape[0], k, x2.device.index or 0) if mma_ok else None
                if (tc is not None and tc[0] < 0) or (tc is None and m <= _gemv_max_m()):
                    # the measured table says GEMV (cfg -1), or no entry and M within GEMV_MAX_M
                    y = cu.gemv(x2, w, s, bits=bits, group=g, zero_point=zp, bias=bias)
                elif mma_ok:
                    sem = getattr(layer, "_nbit_sem", None)
                    if sem is None or sem.device != x2.device:
                        # per layer: split-K semaphores are never shared by two launches in flight
                        sem = torch.zeros((-(-w.shape[0] // 64),), dtype=torch.int32, device=x2.device)
                        layer._nbit_sem = sem
                    y = cu.mma(x2, w, s, bits=bits, group=g, zero_point=zp, bias=bias, sem=sem)
                else:
                    y = _prefill_cuda(cu, x2, w, s, bits=bits, k=k, group=g, zp=zp, bias=bias)
                return y.reshape(*x.shape[:-1], w.shape[0])
    return wna16_nbit_gemm(
        x, w, s,
        bits=bits, k=k, group=group,
        layout=layer._nbit_layout,
        zero_point=zp,
        zp_layout=layer._nbit_zp_layout,
        g_idx=gidx,
        bias=bias,
    )


__all__ = ["native_nbit_armed", "native_extra_bits", "create_native_weights", "finalize_native", "apply_native"]
