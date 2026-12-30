# Adapted from https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/quantization/compressed_tensors
# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import logging
from contextlib import contextmanager, nullcontext
from typing import Callable, Iterator, Optional

import math
from fractions import Fraction

import torch
from compressed_tensors.quantization import ActivationOrdering

# yapf conflicts with isort for this block
# yapf: disable
from flliper.srt.layers.parameter import (
    BasevLLMParameter,
    ChannelQuantScaleParameter,
    GroupQuantScaleParameter,
    PackedColumnParameter,
    PackedvLLMParameter,
    RowvLLMParameter,
    permute_param_layout_,
)
from flliper.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsLinearScheme,
)
from flliper.srt.layers.quantization.marlin_utils import (
    MarlinLinearLayerConfig,
    apply_gptq_marlin_linear,
    check_marlin_supports_shape,
    marlin_is_k_full,
    marlin_make_empty_g_idx,
    marlin_make_workspace,
    marlin_permute_scales,
    marlin_repeat_scales_on_all_ranks,
    marlin_sort_g_idx,
    marlin_zero_points,
)
from flliper.srt.layers.quantization.utils import (
    get_scalar_types,
    replace_parameter,
    unpack_cols,
)
from flliper.srt.layers.quantization.compressed_tensors.schemes import wna16_marlin_fit as _mfit
from flliper.srt.layers.quantization.compressed_tensors.schemes import wna16_humming as _humming
from flliper.srt.layers.quantization.compressed_tensors.schemes.wna16_nbit_native import (
    apply_native,
    create_native_weights,
    finalize_native,
    native_extra_bits,
    native_nbit_armed,
)
from flliper.srt.utils import is_cuda

_is_cuda = is_cuda()

if _is_cuda:
    from flliper.jit_kernel.gptq_marlin_repack import gptq_marlin_repack


ScalarType, scalar_types = get_scalar_types()

logger = logging.getLogger(__name__)

__all__ = ["CompressedTensorsWNA16"]
WNA16_SUPPORTED_TYPES_MAP = {
    4: scalar_types.uint4b8,
    8: scalar_types.uint8b128
}
WNA16_ZP_SUPPORTED_TYPES_MAP = {4: scalar_types.uint4, 8: scalar_types.uint8}
WNA16_SUPPORTED_BITS = list(WNA16_SUPPORTED_TYPES_MAP.keys())


def dequantize_pack_quantized_weight(
    packed: torch.Tensor, scale: torch.Tensor, shape: torch.Size
) -> torch.Tensor:
    """Dense float weight of a compressed-tensors ``pack-quantized`` linear
    (symmetric, group strategy, ``packed_dim=1``): ``packed`` is int32
    ``[out, in/pack_factor]``, ``scale`` is ``[out, in/group]``. Used for the
    handful of layers this line keeps as plain ``nn.Linear`` (the
    hyper-connection mixers, a few MB each) -- their bits are read from the
    checkpoint as they are and widened to the module dtype at load time."""
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

    out_features, in_features = int(shape[0]), int(shape[1])
    if packed.dtype != torch.int32 or packed.dim() != 2 or packed.shape[0] != out_features:
        raise ValueError(
            f"pack-quantized weight: packed {tuple(packed.shape)} {packed.dtype} "
            f"does not fit a [{out_features}, {in_features}] weight"
        )
    if in_features % packed.shape[1] != 0 or 32 % (in_features // packed.shape[1]) != 0:
        raise ValueError(
            f"pack-quantized weight: {in_features} inputs in {packed.shape[1]} "
            "int32 columns is no whole pack factor"
        )
    num_bits = 32 // (in_features // packed.shape[1])
    if scale.dim() != 2 or scale.shape[0] != out_features or in_features % scale.shape[1] != 0:
        raise ValueError(
            f"pack-quantized weight: scale {tuple(scale.shape)} does not fit "
            f"[{out_features}, {in_features}]"
        )
    group = in_features // scale.shape[1]
    q = unpack_from_int32(packed, num_bits, torch.Size((out_features, in_features)))
    dense = q.view(out_features, scale.shape[1], group).to(torch.float32) * scale.to(
        torch.float32
    ).unsqueeze(-1)
    return dense.view(out_features, in_features)


def hc_rowmajor_ok(scheme) -> bool:
    """formhp-hcint8-1101 (``FLLIPER_FORMHP_HC_INT8_ROWMAJOR``, default on): a hyper-connection mixer the checkpoint ships as symmetric
    group-quantized int <= 8 bit without act-order stays row-major codes + group scales (for the fused HC read's WI8 decode) instead of
    the Marlin repack. Every other module, or the switch off: the repack as before."""
    try:
        from flliper.srt.environ import envs

        if not bool(envs.FLLIPER_FORMHP_HC_INT8_ROWMAJOR.get()):
            return False
    except Exception:  # noqa: BLE001 -- bare unit context: the default
        pass
    return (bool(scheme.symmetric) and not scheme.has_g_idx and getattr(scheme, "strategy", None) == "group"
            and int(scheme.group_size) > 0 and 2 <= int(scheme.src_num_bits) <= 8)


def hc_to_rowmajor(scheme, layer: torch.nn.Module) -> None:
    """formhp-hcint8-1101: the checkpoint's packed codes (``weight_packed`` int32 [N, ceil(K * bits / 32)], unsigned with the
    2**(bits-1) offset, little-endian -- compressed-tensors pack-quantized) become int8 codes [N, K] -- written into the SAME storage
    when it holds N x K bytes (8 bit: [N, K / 4] int32 is exactly that), so no byte is added -- and ``weight_scale`` [N, K / G] stays as
    loaded. ``layer.hc_codes`` / ``layer.hc_scales`` / ``layer.hc_group``; ``apply_weights`` then computes x @ bf16(q * s)^T, the
    W8A16 GEMM's values (``hc_rowmajor_apply``). Values exactly the checkpoint's: no requantization."""
    wp = layer.weight_packed
    ws = layer.weight_scale
    bits, g = int(scheme.src_num_bits), int(scheme.group_size)
    n = int(wp.shape[0])
    k = int(ws.shape[1]) * g
    codes = (unpack_dense_subbyte(wp.data, bits, k) - (1 << (bits - 1))).to(torch.int8)
    # formb230e int4: the checkpoint ships the up mixers' scales fp16 and the down mixers' bf16; the read takes the activation
    # dtype. fp16 scales -> bf16 once at load: what the W8A16 GEMM multiplies (variant A: fp16 -> bf16
    # scales, dense included)
    sc = ws.data
    act = getattr(layer, "params_dtype", None) or torch.bfloat16
    sdt = act if (sc.dtype != act and sc.dtype in (torch.float16, torch.bfloat16, torch.float32)
                  and act in (torch.float16, torch.bfloat16)) else sc.dtype
    # formhp-ckptrehome-1101b: codes and scales are born FRESH in the tag pool and the checkpoint parameters re-pointed to them -- the
    # in-place codes of before kept the checkpoint pool's block alive (formb230f/g int4 KEPT pool=ckpt: the HC mixers, the up mixers even
    # after the storage re-home). Same Parameter objects, values unchanged; the [N, K * bits / 32] packing goes back with the ckpt pool.
    from flliper.srt.managers.pdflip_memory_saver import back_into_tag_pool

    with back_into_tag_pool(force=True):
        dst = torch.empty((n, k), dtype=torch.int8, device=wp.device)
        scn = torch.empty(tuple(sc.shape), dtype=sdt, device=sc.device)
    dst.copy_(codes)
    del codes
    scn.copy_(sc)
    wp.data = dst
    ws.data = scn
    layer.hc_codes = wp.data
    layer.hc_scales = ws.data
    layer.hc_group = g
    scheme._hc_rowmajor = True
    logger.info("FORMHP-HC-INT8 %s: %d-bit g%d codes row-major [%d, %d] + scales %s %s (the checkpoint's values; the fused HC read "
                "decodes bf16(q * s) like W8A16)", getattr(layer, "prefix", "") or "mixer", bits, g, n, k,
                tuple(layer.hc_scales.shape), str(layer.hc_scales.dtype).replace("torch.", ""))


def hc_rowmajor_apply(layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
    """The unfused path of a row-major INT8 group mixer: x @ bf16(q * s)^T (+ bias) -- each weight value as the W8A16 GEMM dequantizes it
    (q exact, one rounding of q * s to the activation dtype), fp32 accumulation."""
    g = int(layer.hc_group)
    w = (layer.hc_codes.to(torch.float32) * layer.hc_scales.to(torch.float32).repeat_interleave(g, dim=1)).to(x.dtype)
    return torch.nn.functional.linear(x, w, bias)


def unpack_dense_subbyte(packed: torch.Tensor, bits: int, n_elems: int) -> torch.Tensor:
    """Unpack a dense little-endian bitstream of ``bits``-wide unsigned values
    (compressed-tensors ``pack-quantized`` for 32 % bits != 0) into int32.

    ``packed`` is [rows, ceil(n_elems*bits/32)] int32; element e occupies bits
    [e*bits, e*bits+bits) of the row's bitstream, so a value may straddle two
    words. Returns [rows, n_elems] int32 in [0, 2**bits).
    """
    rows, words = packed.shape
    w = packed.to(torch.int64) & 0xFFFFFFFF
    e = torch.arange(n_elems, device=packed.device, dtype=torch.int64)
    bit0 = e * bits
    word = bit0 // 32
    shift = bit0 % 32
    mask = (1 << bits) - 1
    lo = (w[:, word] >> shift) & mask
    # bits that spill into the next word (shift + bits > 32)
    spill = shift + bits - 32
    has_spill = spill > 0
    nxt = torch.clamp(word + 1, max=words - 1)
    hi = (w[:, nxt] << (bits - spill.clamp(min=0))) & mask
    hi = torch.where(has_spill.unsqueeze(0), hi, torch.zeros_like(hi))
    return ((lo | hi) & mask).to(torch.int32)


def widen_dense_packed_to_8bit(
    packed: torch.Tensor, src_bits: int, in_features: int
) -> torch.Tensor:
    """Lossless widening of a dense ``src_bits`` packing to the 8-bit
    compressed-tensors packing -- see :func:`_widen_dense_packed_to_8bit`.

    The widening itself runs OUTSIDE the pdflip tag pool and only its result
    comes back in.  fnFL2v62: a private ``MemPool`` never returns a
    cached block while it lives, so the unpack's short-lived tensors (161 GiB
    cumulative across the load, in ever-changing sizes) left the eleven chunk
    pools of PP0 holding 22.0 GiB for 2.6 GiB of live weights.  Outside, the
    same tensors land in the default pool, which the KV sizing's empty_cache
    really reaches.  The RESULT is a permanent parameter, so it is allocated
    again inside the pool and copied -- one device-to-device copy of the
    output (~2 ms per GiB) instead of a segment kept for the whole boot.
    """
    from flliper.srt.managers.pdflip_memory_saver import outside_tag_pool

    with outside_tag_pool(reason="ct-widen-subbyte") as stepped_out:
        out = _widen_dense_packed_to_8bit(packed, src_bits, in_features)
        if not stepped_out:
            return out
    # back inside the tag pool: give the survivor a segment that carries the tag
    fresh = torch.empty_like(out)
    fresh.copy_(out)
    return fresh


def _widen_dense_packed_to_8bit(
    packed: torch.Tensor, src_bits: int, in_features: int
) -> torch.Tensor:
    """q_signed = raw - 2**(src_bits-1); stored8 = q_signed + 128 (4 values per
    int32, little-endian, unsigned with offset 128).  The group scales are
    unchanged (value = q_signed * scale)."""
    rows = packed.shape[0]
    raw = unpack_dense_subbyte(packed, src_bits, in_features)
    q8 = raw - (1 << (src_bits - 1)) + 128  # in [96, 159] for 6 bit
    assert in_features % 4 == 0
    q8 = q8.view(rows, in_features // 4, 4).to(torch.int64)
    shifts = torch.arange(4, device=packed.device, dtype=torch.int64) * 8
    out = (q8 << shifts).sum(dim=2)
    return out.to(torch.int32)


def dense_repack_outside_pool_armed() -> bool:
    """FLLIPER_PDFLIP_DENSE_REPACK_OUTSIDE_POOL (H39): keep the checkpoint-format
    tensors and the repack working set of this scheme out of the pdflip tag pool.
    A no-op wherever no tag pool is open (outside_tag_pool yields False)."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_PDFLIP_DENSE_REPACK_OUTSIDE_POOL.get())


@contextmanager
def _checkpoint_format_scope() -> Iterator[bool]:
    """Where ``create_weights`` allocates the tensors that
    ``process_weights_after_loading`` REPLACES (weight_packed, weight_scale,
    weight_zero_point, weight_g_idx).

    H39 (fnFL2x141/x144/x145, D-TP0 on the 5090): a private tag pool never
    hands a freed block back while it lives, so every checkpoint-format tensor
    born in it stayed there as a dead block after the Marlin repack replaced
    it -- the 8-bit lm_head alone left 606 MiB (original) + 606 MiB (the
    ``contiguous()`` of its transposed view) in the base ``weights`` pool
    (measured 1.22 GiB inactive on D-TP0 and on P's last stage, 0.01 GiB on
    PP0 that holds only the un-repacked embedding), and the 6-bit dense
    linears ~2.75x their repacked size per band (measured 0.18-0.25 GiB per
    band on D-TP0, 0.03-0.04 on the expert-only TP1/TP2).  Born in the load's
    transient pool instead, they go back to the driver with it after load.
    """
    if not dense_repack_outside_pool_armed():
        yield False
        return
    from flliper.srt.managers.pdflip_memory_saver import outside_tag_pool

    with outside_tag_pool(reason="ct-dense-ckpt", into="ckpt") as stepped_out:
        yield stepped_out


def _born_in_tag_pool(stepped_out: bool):
    """Inside a stepped-out repack: allocate the survivor in the tag pool."""
    if not stepped_out:
        return nullcontext(False)
    from flliper.srt.managers.pdflip_memory_saver import back_into_tag_pool

    return back_into_tag_pool()


def _survivor(t: torch.Tensor, stepped_out: bool) -> torch.Tensor:
    """A tensor computed outside the tag pool that STAYS: copied into a fresh
    block of the tag pool (one device copy; the original is a transient)."""
    if not stepped_out:
        return t
    with _born_in_tag_pool(True) as back:
        if not back:
            return t
        fresh = torch.empty(t.shape, dtype=t.dtype, device=t.device)
    fresh.copy_(t)
    return fresh


def _note_ckpt_born(layer: torch.nn.Module, *tensors, allow_cpu: bool = False) -> None:
    """Remember the storages ``create_weights`` opened in the checkpoint pool (H39 ``_checkpoint_format_scope`` stepped out), and the
    Parameter objects themselves (weakly): a branch that registers NEW Parameter objects orphans them (``rehome_ckpt_left``)."""
    import weakref

    ptrs = getattr(layer, "_ckpt_born_ptrs", None)
    if ptrs is None:
        ptrs = set()
        layer._ckpt_born_ptrs = ptrs
        layer._ckpt_born_refs = []
    for t in tensors:
        if isinstance(t, torch.Tensor) and (t.is_cuda or allow_cpu) and t.numel() > 0:
            ptrs.add(int(t.untyped_storage().data_ptr()))
            if isinstance(t, torch.nn.Parameter):
                layer._ckpt_born_refs.append(weakref.ref(t))


_REHOME = {"layers": 0, "bytes": 0, "said": False}


def rehome_ckpt_left(layer: torch.nn.Module, *, allow_cpu: bool = False) -> int:
    """formhp-ckptrehome-1101: copy every tensor of ``layer`` that still lives on a storage born in the checkpoint pool into the tag pool.

    H39 lets ``create_weights`` open the checkpoint-format tensors in a transient pool on the promise that
    ``process_weights_after_loading`` REPLACES them. A branch that KEEPS one (the fused HC read's in-place row-major INT8 codes, a
    scale reused as is, any later path) pinned the whole pool: formb230d/e/f int4 ``PDFLIP-TAG-POOL transient pool KEPT pool=ckpt
    live=2844.5 MiB`` (KEPT-BY: 625 MiB the HC mixers' weight_packed/weight_scale), its free segments reserved with it, and the KV
    sizing then ran at rest=0 (230d/e died there, 230f at the first cu_mem_create after it). Generic over every branch: per storage
    ONE device copy into a block of the tag pool, every parameter / buffer / tensor attribute viewing it re-pointed with its offset,
    shape and stride (aliases stay aliases, no byte is added), the Parameter objects kept (their loader attributes stay). Values
    unchanged. Returns the bytes moved."""
    ptrs = getattr(layer, "_ckpt_born_ptrs", None)
    if not ptrs:
        return 0
    refs = getattr(layer, "_ckpt_born_refs", None) or []
    for a in ("_ckpt_born_ptrs", "_ckpt_born_refs"):
        try:
            delattr(layer, a)
        except AttributeError:
            pass
    released = _release_ckpt_orphans(layer, refs, ptrs)
    groups: dict = {}

    def _see(kind, name, t):
        if isinstance(t, torch.Tensor) and (t.is_cuda or allow_cpu) and t.numel() > 0:
            ptr = int(t.untyped_storage().data_ptr())
            if ptr in ptrs:
                groups.setdefault(ptr, []).append((kind, name, t))

    for name, p in list(layer._parameters.items()):
        _see("param", name, p)
    for name, b in list(layer._buffers.items()):
        _see("buffer", name, b)
    for name, v in list(vars(layer).items()):
        if isinstance(v, torch.Tensor) and not isinstance(v, torch.nn.Parameter):
            _see("attr", name, v)
    if not groups:
        return released
    from flliper.srt.managers.pdflip_memory_saver import back_into_tag_pool

    moved = 0
    for _ptr, items in groups.items():
        t0 = items[0][2]
        old = torch.empty(0, dtype=torch.uint8, device=t0.device).set_(t0.untyped_storage())
        with back_into_tag_pool(force=True):
            fresh = torch.empty_like(old)
        fresh.copy_(old)
        st = fresh.untyped_storage()
        for kind, name, t in items:
            nt = torch.empty(0, dtype=t.dtype, device=t.device).set_(st, t.storage_offset(), t.shape, t.stride())
            if kind == "param":
                t.data = nt
            elif kind == "buffer":
                layer._buffers[name] = nt
            else:
                setattr(layer, name, nt)
        moved += int(old.numel())
        del old
    _REHOME["layers"] += 1
    _REHOME["bytes"] += moved
    moved += released
    if not _REHOME["said"]:
        _REHOME["said"] = True
        logger.info("FORMHP-CKPT-REHOME %s: %.1f MiB of checkpoint-pool storage kept by process_weights_after_loading copied into the tag "
                    "pool (one copy per storage, views re-pointed; first layer, totals: rehome_census) -- the checkpoint pool can go back "
                    "after load", getattr(layer, "prefix", "") or type(layer).__name__, moved / 2**20)
    return moved


def _release_ckpt_orphans(layer: torch.nn.Module, refs, ptrs) -> int:
    """formhp-ckptrehome-1101b: a checkpoint-pool Parameter the layer no longer registers (Humming registers NEW Parameter objects for
    weight_packed / weight_scale) is dead weight wherever a reference to it survives -- formb230g int4 KEPT-BY-OTHER: 2168 MiB of the
    6-bit dense layers' checkpoint ``weight_packed`` held by a name-keyed dict outside any module. Its storage goes back (``.data`` =
    an empty tensor), whoever still holds the object; a later use of it is an error, never stale values. Returns the bytes released."""
    if not refs:
        return 0
    live = {id(v) for v in layer._parameters.values() if v is not None}
    live |= {id(v) for v in layer._buffers.values() if v is not None}
    live |= {id(v) for v in vars(layer).values() if isinstance(v, torch.Tensor)}
    out = 0
    for r in refs:
        p = r()
        if p is None or id(p) in live:
            continue
        try:
            st = p.untyped_storage()
            if p.numel() == 0 or int(st.data_ptr()) not in ptrs:
                continue
            nb = int(st.nbytes())
            p.data = torch.empty(0, dtype=p.dtype, device=p.device)
        except Exception:  # noqa: BLE001 -- an object we cannot inspect keeps its bytes (the KEPT census names it)
            continue
        out += nb
    if out:
        _REHOME["orphans"] = _REHOME.get("orphans", 0) + out
        if not _REHOME.get("said_orphan"):
            _REHOME["said_orphan"] = True
            logger.info("FORMHP-CKPT-ORPHAN %s: %.1f MiB of checkpoint Parameters the layer no longer registers released (a branch "
                        "registered new Parameter objects; a reference outside the module kept the old ones and their ckpt-pool block)",
                        getattr(layer, "prefix", "") or type(layer).__name__, out / 2**20)
    return out


def rehome_census() -> dict:
    return {"layers": _REHOME["layers"], "bytes": _REHOME["bytes"], "orphans": _REHOME.get("orphans", 0)}


class CompressedTensorsWNA16(CompressedTensorsLinearScheme):
    _kernel_backends_being_used: set[str] = set()

    def __init__(self,
                 strategy: str,
                 num_bits: int,
                 group_size: Optional[int] = None,
                 symmetric: Optional[bool] = True,
                 actorder: Optional[ActivationOrdering] = None):

        # Line extension (Qwen3.8-Flash-Next, Minachist INT4/INT6 mixed): a
        # symmetric 6-bit group checkpoint is loaded in its dense
        # compressed-tensors packing (32/6 values per int32, little-endian
        # bitstream; measured on the checkpoint: [10240, 480] for 2560
        # inputs) and WIDENED to 8 bit at process_weights_after_loading --
        # lossless (q in [-32, 31] keeps its scale) -- so the existing 8-bit
        # Marlin (uint8b128) path computes it. No
        # checkpoint rewrite, compute on the int8-capable kernels.
        #
        # desk/wna16-nbit-native-1030
        # SUPERSEDES the
        # 16.09. order above: every width Marlin does not know (1, 2, 3, 5, 6,
        # 7 bit; symmetric or with zero point) is computed NATIVELY from the
        # checkpoint packing (layers/quantization/wna16_nbit_triton.py), 4 and 8
        # bit stay on Marlin unless FLLIPER_WNA16_NBIT_NATIVE_BITS names them.
        # The widening survives only as the emergency stop
        # FLLIPER_WNA16_NBIT_NATIVE=0.
        self.src_num_bits = num_bits
        self.native = False
        # desk/formhp-wna8-1031: a 4/8-bit layer the Python Marlin check refuses runs on GPTQ-Marlin at the kernel's real
        # limits (wna16_marlin_fit.FitPlan), else native
        self.fit = None
        if native_nbit_armed() and (
            num_bits not in WNA16_SUPPORTED_TYPES_MAP or num_bits in native_extra_bits()
        ):
            if not 1 <= num_bits <= 8:
                raise ValueError(f"pack-quantized: {num_bits}-bit codes are not supported (1..8)")
            self.native = True
        elif num_bits == 6:
            if not symmetric:
                raise ValueError("6-bit compressed-tensors: only symmetric is supported")
            num_bits = 8
        self.pack_factor = (
            Fraction(32, self.src_num_bits)
            if 32 % self.src_num_bits
            else 32 // self.src_num_bits
        )
        self.strategy = strategy
        self.symmetric = symmetric
        self.group_size = -1 if group_size is None else group_size
        self.has_g_idx = actorder == ActivationOrdering.GROUP

        if self.group_size == -1 and self.strategy != "channel":
            raise ValueError("Marlin kernels require group quantization or "
                             "channelwise quantization, but found no group "
                             "size and strategy is not channelwise.")

        if self.native:
            self.quant_type = None
            return

        if num_bits not in WNA16_SUPPORTED_TYPES_MAP:
            raise ValueError(
                f"Unsupported num_bits = {num_bits}. "
                f"Supported num_bits = {WNA16_SUPPORTED_TYPES_MAP.keys()}")

        self.quant_type = (WNA16_ZP_SUPPORTED_TYPES_MAP[num_bits]
                           if not self.symmetric else
                           WNA16_SUPPORTED_TYPES_MAP[num_bits])

    def precision_label(self, layer: Optional[torch.nn.Module] = None) -> str:
        """What this layer computes with (the Form B precision census reads it): the native checkpoint width, or the
        Marlin width -- ``widened from 6`` names the emergency-stop path."""
        b = self.src_num_bits
        if getattr(self, "_hc_rowmajor", False):  # formhp-hcint8-1101
            return f"w{b}a16-hcread(g{self.group_size})"
        if self.fit is not None:
            return _mfit.precision_label(self.fit)
        if self.native:
            hl = _humming.precision_label(layer) if layer is not None else None
            if hl is not None:
                return hl
            lay = getattr(layer, "_nbit_layout", None)
            pack = {0: "dense", 1: "per-word"}.get(lay, "?")
            g = getattr(layer, "_nbit_group", self.group_size)
            sc = getattr(getattr(layer, "weight_scale", None), "dtype", None)
            sdt = str(sc).replace("torch.", "") if sc is not None else "?"
            zp = "" if self.symmetric else ",zp"
            return f"w{b}a16-native({pack},g{g},{sdt}{zp})"
        # an instrument never raises: without the sgl_kernel ScalarType (mock string types) the code width is the checkpoint's own
        kb = getattr(self.quant_type, "size_bits", b) if self.quant_type is not None else b
        return f"w{kb}a16-marlin" + (f"(widened from {b})" if kb != b else "")

    @classmethod
    def get_min_capability(cls) -> int:
        # ampere and up
        return 80

    def create_weights(self, layer: torch.nn.Module, output_size: int,
                       input_size: int, output_partition_sizes: list[int],
                       input_size_per_partition: int,
                       params_dtype: torch.dtype, weight_loader: Callable,
                       **kwargs):

        output_size_per_partition = sum(output_partition_sizes)

        if not self.native and native_nbit_armed():
            ok, why = check_marlin_supports_shape(
                output_size_per_partition, input_size_per_partition, input_size,
                self.group_size,
            )
            if not ok:
                # desk/formhp-wna8-1031: the Python check is vLLM's (min_thread_k 128); the JIT kernel takes K % 64 and,
                # zero-padded, any shape -- the fit (wna16_marlin_fit) unless refused by name, then native.
                plan, refused = (None, "FLLIPER_WNA16_MARLIN_FIT=0")
                if _mfit.fit_armed():
                    plan, refused = _mfit.plan_fit(
                        self.src_num_bits, output_size_per_partition, input_size_per_partition,
                        self.group_size, symmetric=bool(self.symmetric), act_order=self.has_g_idx,
                    )
                if plan is not None:
                    self.fit = plan
                    self._fit_act_dtype = params_dtype
                    _mfit.note_armed(plan)
                else:
                    # Marlin cannot take this shape: compute it natively instead of
                    # failing later in the repack.
                    logger.info(
                        "WNA16-NBIT: %d-bit %dx%d not Marlin-shaped (%s); Marlin fit refused (%s) -> native",
                        self.src_num_bits, output_size_per_partition,
                        input_size_per_partition, why, refused,
                    )
                    self.native = True
        if self.native or self.fit is not None:
            # the fit keeps the checkpoint tensors exactly as the native route does until its self-test passed
            return create_native_weights(
                self, layer, output_size_per_partition, input_size,
                output_partition_sizes, input_size_per_partition, params_dtype,
                weight_loader,
            )

        self.kernel_config = MarlinLinearLayerConfig(
            full_weight_shape=(input_size, output_size),
            partition_weight_shape=(
                input_size_per_partition,
                output_size_per_partition,
            ),
            weight_type=self.quant_type,
            act_type=params_dtype,
            group_size=self.group_size,
            zero_points=not self.symmetric,
            has_g_idx=self.has_g_idx
        )

        # If group_size is -1, we are in channelwise case.
        group_size = self.group_size if self.group_size != -1 else input_size
        row_parallel = (input_size != input_size_per_partition)
        partition_scales = not marlin_repeat_scales_on_all_ranks(
            self.has_g_idx, self.group_size, row_parallel)

        scales_and_zp_size = input_size // group_size

        if partition_scales:
            assert input_size_per_partition % group_size == 0
            scales_and_zp_size = input_size_per_partition // group_size

        # dense packing: ceil(in * bits / 32) int32 words per row (== in //
        # pack_factor for 4/8 bit, where 32 % bits == 0)
        packed_input_dim = math.ceil(input_size_per_partition * self.src_num_bits / 32)
        # H39: everything process_weights_after_loading REPLACES is born
        # outside the pdflip tag pool (_checkpoint_format_scope); weight_shape,
        # which stays, below it. Registration order is unchanged.
        with _checkpoint_format_scope() as _ckpt_out:
            weight = PackedvLLMParameter(input_dim=1,
                                         output_dim=0,
                                         weight_loader=weight_loader,
                                         packed_factor=self.pack_factor,
                                         packed_dim=1,
                                         data=torch.empty(
                                             output_size_per_partition,
                                             packed_input_dim,
                                             dtype=torch.int32,
                                         ))

            weight_scale_args = {
                "weight_loader":
                weight_loader,
                "data":
                torch.empty(
                    output_size_per_partition,
                    scales_and_zp_size,
                    dtype=params_dtype,
                )
            }

            zeros_args = {
                "weight_loader":
                weight_loader,
                "data":
                torch.zeros(
                    output_size_per_partition // self.pack_factor,
                    scales_and_zp_size,
                    dtype=torch.int32,
                )
            }

            if not partition_scales:
                weight_scale = ChannelQuantScaleParameter(output_dim=0,
                                                          **weight_scale_args)

                if not self.symmetric:
                    qzeros = PackedColumnParameter(output_dim=0,
                                                   packed_dim=0,
                                                   packed_factor=self.pack_factor,
                                                   **zeros_args)
            else:
                weight_scale = GroupQuantScaleParameter(output_dim=0,
                                                        input_dim=1,
                                                        **weight_scale_args)
                if not self.symmetric:
                    qzeros = PackedvLLMParameter(input_dim=1,
                                                 output_dim=0,
                                                 packed_dim=0,
                                                 packed_factor=self.pack_factor,
                                                 **zeros_args)

        # A 2D array defining the original shape of the weights
        # before packing
        weight_shape = BasevLLMParameter(data=torch.empty(2,
                                                          dtype=torch.int64),
                                         weight_loader=weight_loader)

        layer.register_parameter("weight_packed", weight)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("weight_shape", weight_shape)
        if _ckpt_out:
            _note_ckpt_born(layer, weight, weight_scale, None if self.symmetric else qzeros)

        if not self.symmetric:
            layer.register_parameter("weight_zero_point", qzeros)

        # group index (for activation reordering)
        if self.has_g_idx:
            with _checkpoint_format_scope() as _gidx_out:
                g_idx_data = torch.empty(
                    input_size_per_partition,
                    dtype=torch.int32,
                )
            if _gidx_out:
                _note_ckpt_born(layer, g_idx_data)
            weight_g_idx = RowvLLMParameter(data=g_idx_data,
                                            input_dim=0,
                                            weight_loader=weight_loader)
            layer.register_parameter("weight_g_idx", weight_g_idx)

    # Checkpoints are serialized in compressed-tensors format, which is
    # different from the format the kernel may want. Handle repacking here.
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self._process_weights_after_loading(layer)
        # formhp-ckptrehome-1101: whatever branch ran, nothing that stays may still sit on a checkpoint-pool block
        rehome_ckpt_left(layer)

    def _process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_formhp_hc_mixer", False) and hc_rowmajor_ok(self):
            hc_to_rowmajor(self, layer)
            return
        if self.fit is not None:
            _mfit.finalize(self, layer)
            return
        if self.native:
            finalize_native(self, layer)
            # desk/formhp-w6gemm-1031: Humming for the layers its gate passes (the native tensors stay when it does not)
            _humming.finalize(self, layer)
            return
        # H39: the repack runs OUTSIDE the pdflip tag pool (the load's transient
        # pool, handed back after load); only the survivors are born in the
        # tag pool -- the dense twin of ct-moe-repack (fnFL2x2, 11cadf67a3).
        # Measured before (x144/x145 D-TP0): every transient of this method
        # stayed a dead block of a live private pool, 4.6 GiB of the 4.9 GiB
        # private-free that capped the 5090 at 94 expert rows.
        # Dense 27B (W8A8-INT8 target, no repack): the only WNA16 module is the
        # DFlash2-W8 drafter; weg2xsn423/xsn424 measured its dead blocks in the
        # live ``weights_draft`` pool at 431/209/199 MiB (D TP0-2), 771 MiB (P
        # PP2) -- the 27B line's port 3c9bfeff95, one code path since UNIFY S2.
        if dense_repack_outside_pool_armed():
            from flliper.srt.managers.pdflip_memory_saver import outside_tag_pool

            with outside_tag_pool(reason="ct-dense-marlin") as stepped_out:
                self._repack_to_marlin(layer, stepped_out=bool(stepped_out))
            return
        self._repack_to_marlin(layer, stepped_out=False)

    def _repack_to_marlin(self, layer: torch.nn.Module, *, stepped_out: bool) -> None:
        """``stepped_out``: allocations land outside the tag pool, survivors
        go back in through :func:`_survivor` / :func:`_born_in_tag_pool`."""
        # Default names since marlin requires empty parameters for these,
        # TODO: remove this requirement from marlin (allow optional tensors)
        self.w_q_name = "weight_packed"
        self.w_s_name = "weight_scale"
        self.w_zp_name = "weight_zero_point"
        self.w_gidx_name = "weight_g_idx"

        device = getattr(layer, self.w_q_name).device
        c = self.kernel_config

        check_marlin_supports_shape(
            c.partition_weight_shape[1],  # out_features
            c.partition_weight_shape[0],  # in_features
            c.full_weight_shape[0],  # in_features
            c.group_size,
        )

        row_parallel = c.partition_weight_shape[0] != c.full_weight_shape[0]
        self.is_k_full = marlin_is_k_full(c.has_g_idx, row_parallel)

        # Allocate marlin workspace (a survivor: born in the tag pool).
        with _born_in_tag_pool(stepped_out):
            self.workspace = marlin_make_workspace(device)

        def _transform_param(
            layer: torch.nn.Module, name: Optional[str], fn: Callable
        ) -> None:
            if name is not None and getattr(layer, name, None) is not None:

                old_param = getattr(layer, name)
                new_param = fn(old_param)
                # replace the parameter with torch.nn.Parameter for TorchDynamo
                # compatibility
                replace_parameter(
                    layer, name, torch.nn.Parameter(new_param.data, requires_grad=False)
                )

        if self.src_num_bits != c.weight_type.size_bits:
            # widen the dense sub-byte packing to the kernel's 8-bit packing
            wp = getattr(layer, self.w_q_name)
            # Stepped out, the widened packing is a transient like the rest
            # (the repack below consumes it): no copy back into the pool.
            widen = (
                _widen_dense_packed_to_8bit
                if stepped_out
                else widen_dense_packed_to_8bit
            )
            wp.data = widen(
                wp.data,
                src_bits=self.src_num_bits,
                in_features=c.partition_weight_shape[0],
            )
            if hasattr(wp, "_packed_factor"):
                wp._packed_factor = 4

        def transform_w_q(x):
            assert isinstance(x, BasevLLMParameter)
            permute_param_layout_(x, input_dim=0, output_dim=1, packed_dim=0)
            # The contiguous() of the transposed view is a transient; the
            # repack allocates exactly its output, the survivor.
            src = x.data.contiguous()
            with _born_in_tag_pool(stepped_out):
                x.data = gptq_marlin_repack(
                    src,
                    perm=layer.g_idx_sort_indices,
                    size_k=c.partition_weight_shape[0],
                    size_n=c.partition_weight_shape[1],
                    num_bits=c.weight_type.size_bits,
                )
            del src
            return x

        def transform_w_s(x):
            assert isinstance(x, BasevLLMParameter)
            permute_param_layout_(x, input_dim=0, output_dim=1)
            x.data = _survivor(
                marlin_permute_scales(
                    x.data.contiguous(),
                    size_k=c.partition_weight_shape[0],
                    size_n=c.partition_weight_shape[1],
                    group_size=c.group_size,
                ),
                stepped_out,
            )
            return x

        if c.has_g_idx:
            g_idx, g_idx_sort_indices = marlin_sort_g_idx(
                getattr(layer, self.w_gidx_name)
            )
            g_idx = _survivor(g_idx, stepped_out)
            _transform_param(layer, self.w_gidx_name, lambda _: g_idx)
            layer.g_idx_sort_indices = _survivor(g_idx_sort_indices, stepped_out)
        else:
            with _born_in_tag_pool(stepped_out):
                setattr(layer, self.w_gidx_name, marlin_make_empty_g_idx(device))
                layer.g_idx_sort_indices = marlin_make_empty_g_idx(device)

        if c.zero_points:
            grouped_k = (
                c.partition_weight_shape[0] // c.group_size if c.group_size != -1 else 1
            )
            _transform_param(
                layer,
                self.w_zp_name,
                lambda x: _survivor(
                    marlin_zero_points(
                        unpack_cols(
                            x.t(),
                            c.weight_type.size_bits,
                            grouped_k,
                            c.partition_weight_shape[1],
                        ),
                        size_k=grouped_k,
                        size_n=c.partition_weight_shape[1],
                        num_bits=c.weight_type.size_bits,
                    ),
                    stepped_out,
                ),
            )
        else:
            with _born_in_tag_pool(stepped_out):
                setattr(layer, self.w_zp_name, marlin_make_empty_g_idx(device))
        _transform_param(layer, self.w_q_name, transform_w_q)
        _transform_param(layer, self.w_s_name, transform_w_s)

    def apply_weights(self, layer: torch.nn.Module, x: torch.Tensor,
                      bias: Optional[torch.Tensor]) -> torch.Tensor:
        if getattr(self, "_hc_rowmajor", False):
            return hc_rowmajor_apply(layer, x, bias)
        if self.fit is not None:
            return _mfit.apply(self, layer, x, bias)
        if self.native:
            return apply_native(self, layer, x, bias)
        c = self.kernel_config

        def _get_weight_params(
            layer: torch.nn.Module,
        ) -> tuple[
            torch.Tensor,  # w_q
            torch.Tensor,  # w_s
            Optional[torch.Tensor],  # w_zp,
            Optional[torch.Tensor],  # w_gidx
        ]:
            return (
                getattr(layer, self.w_q_name),
                getattr(layer, self.w_s_name),
                getattr(layer, self.w_zp_name or "", None),
                getattr(layer, self.w_gidx_name or "", None),
            )

        w_q, w_s, w_zp, w_gidx = _get_weight_params(layer)

        # `process_weights_after_loading` will ensure w_zp and w_gidx are not
        #  None for marlin
        return apply_gptq_marlin_linear(
            input=x,
            weight=w_q,
            weight_scale=w_s,
            weight_zp=w_zp,  # type: ignore
            g_idx=w_gidx,  # type: ignore
            g_idx_sort_indices=layer.g_idx_sort_indices,
            workspace=self.workspace,
            wtype=c.weight_type,
            input_size_per_partition=c.partition_weight_shape[0],
            output_size_per_partition=c.partition_weight_shape[1],
            is_k_full=self.is_k_full,
            bias=bias,
        )
