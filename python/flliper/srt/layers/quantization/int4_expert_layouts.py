# SPDX-License-Identifier: Apache-2.0
"""INT4 g128 routed-expert layouts and their exact conversions (formhp-minachist-1029).

The compressed-tensors INT4 sibling of :mod:`nvfp4_expert_layouts`. Form B keeps an INT4 g128 expert (Minachist's
AutoRound export, config group_1: ``int`` symmetric, group 128, ``pack-quantized``, no activation quantisation) in
three byte layouts, exactly like the NVFP4 experts:

* ``native``  -- the checkpoint form: ``weight_packed`` int32 [N, K/8] viewed as uint8 [N, K/2] (value 2j in the low
                 nibble -- the SAME container as ModelOpt NVFP4's uint8 weight), nibble = ``q + 8`` (compressed-tensors
                 ``pack_to_int32`` offset, i.e. Marlin ``uint4b8``); ``weight_scale`` fp16 [N, K/128] row-major. No
                 global scale. Gate and up are separate projections in the checkpoint; the native BLOCK keeps w13 as
                 ``[gate, up]`` (no flashinfer path needs ``[up, gate]`` for INT4).
* ``marlin``  -- what ``CompressedTensorsWNA16MoEMethod`` produces: weight int32 [K/16, 2N] (``gptq_marlin_repack``,
                 type-agnostic for 4 bit: the SAME nibble permutation as the NVFP4 Marlin weight), scale in the
                 activation dtype (bf16) [K/128, N] permuted by ``marlin_permute_scales``; no ``gs13``/``gs2``.
* ``ggml-i4`` -- the CPU tier's 36-byte block (one container for both formats, so the CPU store, the peer cold share,
                 the zero-copy tables and every ring keep their byte sizes): 64 values per block,
                 bytes 0..3 = the group's fp16 scale widened to fp32 (exact; the two blocks of one 128-group carry the
                 same value), bytes 4..35 = ``qs[32]`` in the NVFP4 ggml nibble order (byte j of a 16-value sub-block
                 holds value j in the low nibble and value j+8 in the high nibble). value = (nibble - 8) * scale.
                 Projection factors sg/su/sd = 1.0.

Weights: every conversion is a pure nibble permutation (shared with NVFP4). Scales: native <-> ggml-i4 is exact
(fp16 -> fp32 -> fp16); native -> Marlin rounds fp16 -> bf16 (rel <= 2**-8) because Marlin multiplies the scale in the
activation dtype -- the same rounding the compressed-tensors loader (and vLLM / sglang) applies; Marlin -> native
returns the bf16-rounded value (the exact fp16 is only in the checkpoint).
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Optional, Sequence, Tuple

import torch

GROUP_I4 = 128
GGML_BLOCK_VALUES = 64
GGML_BLOCK_BYTES = 36
#: compressed-tensors pack offset of a signed 4-bit value (``q + 8``) -- Marlin ``uint4b8``
I4_OFFSET = 8

__all__ = [
    "GROUP_I4",
    "GGML_BLOCK_VALUES",
    "GGML_BLOCK_BYTES",
    "I4_OFFSET",
    "packed_int32_to_native",
    "native_to_ggml_i4",
    "ggml_i4_to_native",
    "dequant_native_i4_float64",
    "dequant_ggml_i4_float64",
    "ggml_i4_to_native_f32",
    "NativeI4Block",
    "native_block_i4",
    "scales_rowmajor_to_marlin_i4",
    "scales_marlin_to_rowmajor_i4",
    "native_to_marlin_i4",
    "marlin_to_native_i4",
    "ggml_i4_gate_up_to_marlin",
    "marlin_to_ggml_i4",
    "marlin_to_ggml_i4_gather",
]


# ---------------------------------------------------------------------------
# checkpoint -> native
# ---------------------------------------------------------------------------


def packed_int32_to_native(w_packed: torch.Tensor) -> torch.Tensor:
    """compressed-tensors ``weight_packed`` int32 [N, K/8] -> uint8 [N, K/2] (a view of the same little-endian bytes:
    value 8m+i sits at bits 4i of int32 m, so byte j holds values 2j (low) and 2j+1 (high))."""
    if w_packed.dtype != torch.int32 or w_packed.dim() != 2:
        raise ValueError(f"weight_packed must be int32 [N, K/8], got {w_packed.dtype} {tuple(w_packed.shape)}")
    return w_packed.contiguous().view(torch.uint8).reshape(w_packed.shape[0], w_packed.shape[1] * 4)


# ---------------------------------------------------------------------------
# native <-> ggml-i4 (the CPU tier block)
# ---------------------------------------------------------------------------


def native_to_ggml_i4(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """(uint8 [R, C/2] native codes, [R, C/128] row-major scales) -> uint8 [R, C/64, 36] ggml-i4 blocks. The scales are the
    checkpoint's fp16 (exact into fp32), or -- formhp-expfmt-1030, an expert coming back from a card -- the bf16 value the
    Marlin call computed with (exact into fp32 as well) or an fp32 one taken from a ggml-i4 block; never rounded here."""
    rows, c2 = w.shape
    cols = c2 * 2
    if cols % GROUP_I4:
        raise ValueError(f"ggml-i4 needs columns % {GROUP_I4} == 0, got {cols}")
    if tuple(s.shape) != (rows, cols // GROUP_I4):
        raise ValueError(f"scale shape {tuple(s.shape)} != ({rows}, {cols // GROUP_I4})")
    if s.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(f"INT4 g128 scales are fp16 (checkpoint) / bf16 (Marlin) / fp32 (ggml-i4), got {s.dtype}")
    # formhp-int4gil-1031: one C call outside the GIL, byte-equal to the torch chain below (FLLIPER_FORMHP_GGML_CPP, default on)
    from flliper.srt.layers.quantization.ggml_blocks_cpp import native_to_ggml_cpp

    got = native_to_ggml_cpp(w, s, s.dtype)
    if got is not None:
        return got
    nib = torch.stack((w & 0xF, w >> 4), dim=-1).reshape(rows, cols // 64, 4, 16)
    qs = (nib[..., :8] | (nib[..., 8:] << 4)).reshape(rows, cols // 64, 32)
    s32 = s.to(torch.float32).repeat_interleave(GROUP_I4 // GGML_BLOCK_VALUES, dim=1).contiguous()  # [R, C/64]
    d = s32.view(torch.uint8).reshape(rows, cols // 64, 4)
    return torch.cat((d, qs), dim=-1).contiguous()


def ggml_i4_to_native(blocks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inverse of :func:`native_to_ggml_i4`: -> (uint8 [R, C/2], fp16 [R, C/128]). Refuses blocks whose two halves of a
    128-group disagree or whose scale is no fp16 value (not a block this layout writes)."""
    rows, nb, bb = blocks.shape
    if bb != GGML_BLOCK_BYTES or nb % (GROUP_I4 // GGML_BLOCK_VALUES):
        raise ValueError(f"ggml-i4 blocks must be [R, 2g, 36], got {tuple(blocks.shape)}")
    d = blocks[..., :4].contiguous().view(torch.float32).reshape(rows, nb)
    pair = d.reshape(rows, nb // 2, 2)
    if not torch.equal(pair[..., 0], pair[..., 1]):
        raise ValueError("ggml-i4: the two 64-blocks of a 128-group carry different scales")
    s = pair[..., 0].to(torch.float16)
    if not torch.equal(s.to(torch.float32), pair[..., 0]):
        raise ValueError("ggml-i4: a block scale is not an fp16 value")
    qs = blocks[..., 4:].reshape(rows, nb, 4, 8)
    lo, hi = qs & 0xF, qs >> 4
    nib = torch.cat((lo, hi), dim=-1).reshape(rows, nb * 64)
    w = (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous()
    return w, s.contiguous()


def ggml_i4_to_native_f32(blocks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """formhp-expfmt-1030: :func:`ggml_i4_to_native` with the scale returned as the block's own fp32 value (exact for every
    block this layout writes: an fp16 checkpoint scale, or the bf16 value of an expert that came back from a card) -- the
    swap pivot, which must not refuse an expert a card demoted. -> (uint8 [R, C/2], fp32 [R, C/128])."""
    rows, nb, bb = blocks.shape
    if bb != GGML_BLOCK_BYTES or nb % (GROUP_I4 // GGML_BLOCK_VALUES):
        raise ValueError(f"ggml-i4 blocks must be [R, 2g, 36], got {tuple(blocks.shape)}")
    d = blocks[..., :4].contiguous().view(torch.float32).reshape(rows, nb)
    pair = d.reshape(rows, nb // 2, 2)
    if not torch.equal(pair[..., 0], pair[..., 1]):
        raise ValueError("ggml-i4: the two 64-blocks of a 128-group carry different scales")
    qs = blocks[..., 4:].reshape(rows, nb, 4, 8)
    nib = torch.cat((qs & 0xF, qs >> 4), dim=-1).reshape(rows, nb * 64)
    w = (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous()
    return w, pair[..., 0].contiguous()


# ---------------------------------------------------------------------------
# native <-> Marlin (formhp-expfmt-1030: the arena form of the GPU tiers)
#
# Weights: the SAME nibble container as NVFP4 -> nvfp4_expert_layouts.weight_native_to_marlin / weight_marlin_to_native
# (gptq_marlin_repack of ``weight_packed.T``, pinned by the NVFP4 layout tests). Scales: what
# CompressedTensorsWNA16MoEMethod does (Form A): the checkpoint's [N, K/128] transposed to [K/128, N], cast to the
# activation dtype (fp16 -> bf16, the loader's own copy_), then ``marlin_permute_scales`` (group < K: the 64-wide
# ``scale_perm``). No global scale (gs13 / gs2 None): the Marlin call runs ``uint4b8``.
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class NativeI4Block:
    """E experts of one layer in the native INT4 g128 form (the checkpoint's, gate/up concatenated as ``[gate, up]``)."""

    w13: torch.Tensor  # uint8 [E, 2I, H/2], [gate, up]
    w2: torch.Tensor  # uint8 [E, H, I/2]
    s13: torch.Tensor  # fp16/bf16/fp32 [E, 2I, H/128] row-major
    s2: torch.Tensor  # [E, H, I/128]

    @property
    def num_experts(self) -> int:
        return int(self.w13.shape[0])

    @property
    def hidden(self) -> int:
        return int(self.w13.shape[2]) * 2

    @property
    def inter(self) -> int:
        return int(self.w13.shape[1]) // 2


def native_block_i4(w13_gate_up: torch.Tensor, w2: torch.Tensor, s13: torch.Tensor, s2: torch.Tensor) -> NativeI4Block:
    return NativeI4Block(w13_gate_up.contiguous(), w2.contiguous(), s13.contiguous(), s2.contiguous())


@functools.lru_cache(maxsize=2)
def _scale_perm_i4(grouped: bool) -> torch.Tensor:
    from flliper.srt.layers.quantization.marlin_utils import get_scale_perms

    perm, single = get_scale_perms()
    return torch.tensor(perm if grouped else single, dtype=torch.long)


def _grouped(kg: int) -> bool:
    """marlin_permute_scales' choice: the 64-wide ``scale_perm`` when the group is smaller than K (more than one group per
    row), else ``scale_perm_single`` (one group spans K -- Form A takes the same branch: its ``group_size < size_k``)."""
    return GROUP_I4 < int(kg) * GROUP_I4


def scales_rowmajor_to_marlin_i4(s: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """[..., N, K/128] row-major -> Marlin [..., K/128, N] in ``dtype`` (marlin_moe_permute_scales of the transposed stack)."""
    *lead, n, kg = s.shape
    perm = _scale_perm_i4(_grouped(kg)).to(s.device)
    # The decision 30.10. (variant A): the checkpoint's fp16 group scales are rounded to bf16 HERE, the
    # Marlin call's activation dtype -- exactly what vLLM / sglang / Form A's CompressedTensorsWNA16MoEMethod do (19 % of the
    # Minachist scales are bf16-exact, rel <= 2**-9). The CPU tier and the zero-copy assist keep the exact fp16 value (fp32).
    t = s.transpose(-1, -2).to(dtype).contiguous()  # [..., K/128, N]
    if (kg * n) % perm.numel():
        raise ValueError(f"Marlin INT4 scales need (K/128 x N) % {perm.numel()} == 0, got {kg} x {n}")
    out = t.reshape(-1, perm.numel())[:, perm]
    return out.reshape(*lead, kg, n).contiguous()


def scales_marlin_to_rowmajor_i4(m: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`scales_rowmajor_to_marlin_i4` (dtype kept: the bf16 value the Marlin call multiplies by)."""
    *lead, kg, n = m.shape
    perm = _scale_perm_i4(_grouped(kg)).to(m.device)
    inv = torch.argsort(perm)
    t = m.contiguous().reshape(-1, perm.numel())[:, inv].reshape(*lead, kg, n)
    return t.transpose(-1, -2).contiguous()


def native_to_marlin_i4(block: NativeI4Block, param_dtype: torch.dtype = torch.bfloat16):
    """Native INT4 block -> ``MarlinExpertBlock`` (gs13 / gs2 None) -- the CPU/torch reference of the Form A repack."""
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

    return nl.MarlinExpertBlock(
        w13=nl.weight_native_to_marlin(block.w13),
        w2=nl.weight_native_to_marlin(block.w2),
        s13=scales_rowmajor_to_marlin_i4(block.s13, param_dtype),
        s2=scales_rowmajor_to_marlin_i4(block.s2, param_dtype),
        gs13=None,
        gs2=None,
        fmt="int4g128",
    )


def marlin_to_native_i4(block, ids: Optional[Sequence[int]] = None, impl: str = "gather") -> NativeI4Block:
    """Inverse (all experts or the subset ``ids``): weights bit-exact, scales the bf16 value of the arena."""
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

    if ids is not None:
        block = block.select(ids)
    h, i = block.hidden, block.inter
    return NativeI4Block(
        w13=nl.weight_marlin_to_native(block.w13, 2 * i, h, impl),
        w2=nl.weight_marlin_to_native(block.w2, h, i, impl),
        s13=scales_marlin_to_rowmajor_i4(block.s13),
        s2=scales_marlin_to_rowmajor_i4(block.s2),
    )


# ---------------------------------------------------------------------------
# ggml-i4 -> Marlin on ANY device (formhp-expfmt-1030: the cold ring / prefill stream on the host card)
#
# One gather per tensor over the whole stack: the Marlin byte q of a matrix takes its two nibbles straight out of the
# ggml-i4 rows (the table is built by pushing nibble ids through the SAME index operations as ``marlin_pack_ref``, so it
# cannot drift from the reference); the scales are every second fp32 block scale (the two 64-blocks of a 128-group carry
# the same value), transposed, cast to the activation dtype and ``scale_perm``-permuted. Plain torch ops -- no Triton, no
# CUDA source: runs on sm_86 and sm_120 alike (and on the CPU for the tests).
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=8)
def _ggml_to_marlin_tables(n: int, k: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """For every Marlin byte b of an [N, K] matrix: the ggml-i4 byte index (within the matrix's [N, K/64, 36] bytes) and
    bit shift of its low and its high nibble."""
    from flliper.srt.layers.quantization import nvfp4_marlin_inplace as mi

    t = mi.MARLIN_TILE_K
    ids = torch.arange(k * n, dtype=torch.int64).reshape(k, n)  # q_kn[k_, n_] -> id k_ * n + n_
    q = ids.reshape(k // t, t, n // t, t).permute(0, 2, 1, 3).reshape(k // t, n * t)
    perm, _ = mi._weight_perms("cpu")
    src = q.reshape(-1, perm.numel())[:, perm].reshape(-1)  # Marlin nibble position -> source id
    k_, n_ = src // n, src % n
    blk, v = k_ // GGML_BLOCK_VALUES, k_ % GGML_BLOCK_VALUES
    sb, i = v // 16, v % 16
    byte = n_ * (k // GGML_BLOCK_VALUES) * GGML_BLOCK_BYTES + blk * GGML_BLOCK_BYTES + 4 + 8 * sb + (i % 8)
    shift = torch.where(i < 8, 0, 4)
    lo_b, hi_b = byte[0::2], byte[1::2]
    lo_s, hi_s = shift[0::2], shift[1::2]
    return lo_b, lo_s.to(torch.uint8), hi_b, hi_s.to(torch.uint8)


_DEV_TABLES: dict = {}


def _on_device(fn, n: int, k: int, device: torch.device) -> Tuple[torch.Tensor, ...]:
    """The index tables of ``fn(n, k)`` resident on ``device`` (built once per (table, shape, device): copying ~30 MB of int64
    tables per call cost 65 ms on a 3080 -- 6x the gather itself)."""
    key = (fn.__name__, int(n), int(k), str(device))
    got = _DEV_TABLES.get(key)
    if got is None:
        got = _DEV_TABLES[key] = tuple(x.to(device) for x in fn(n, k))
    return got


def _ggml_i4_matrix_to_marlin(blocks: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """uint8 [E, N, K/64, 36] -> (int32 [E, K/16, 2N] Marlin weight, [E, K/128, N] Marlin scales in ``dtype``)."""
    e, n, nb, bb = blocks.shape
    if bb != GGML_BLOCK_BYTES or nb % 2:
        raise ValueError(f"ggml-i4 stack must be [E, N, 2g, 36], got {tuple(blocks.shape)}")
    k = nb * GGML_BLOCK_VALUES
    lo_b, lo_s, hi_b, hi_s = _on_device(_ggml_to_marlin_tables, n, k, blocks.device)
    flat = blocks.reshape(e, -1)
    w = ((flat.index_select(1, lo_b) >> lo_s) & 0xF) | (((flat.index_select(1, hi_b) >> hi_s) & 0xF) << 4)
    w = w.contiguous().view(torch.int32).reshape(e, k // 16, 2 * n)
    d = blocks[..., :4].contiguous().view(torch.float32).reshape(e, n, nb)[..., 0::2]  # [E, N, K/128]
    return w, scales_rowmajor_to_marlin_i4(d, dtype)


def ggml_i4_gate_up_to_marlin(w13_gate_up: torch.Tensor, w2: torch.Tensor, gs13=None, gs2=None,
                              param_dtype: torch.dtype = torch.bfloat16):
    """The CPU tier's ggml-i4 experts stacked as uint8 ``[E, 2I, H/64, 36]`` ([gate, up] rows, ``ExpertGGML.gu``) /
    ``[E, H, I/64, 36]`` -> a ``MarlinExpertBlock`` ([gate, up], gs13 / gs2 None), on the stack's device. ``gs13`` /
    ``gs2`` (the cold stream's sg / sd per expert) are accepted for the converter signature and unused: INT4 g128 has no
    per-projection factor (sg = su = sd = 1.0 on every ggml-i4 expert). Equal to ``native_to_marlin_i4(ggml -> native)``
    byte for byte (test_formhp_expfmt_1030)."""
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

    w13, s13 = _ggml_i4_matrix_to_marlin(w13_gate_up, param_dtype)
    w2m, s2 = _ggml_i4_matrix_to_marlin(w2, param_dtype)
    return nl.MarlinExpertBlock(w13, w2m, s13, s2, None, None, fmt="int4g128")


@functools.lru_cache(maxsize=8)
def _marlin_to_ggml_tables(n: int, k: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The inverse of :func:`_ggml_to_marlin_tables` for the code bytes: for every ggml-i4 qs byte of an [N, K] matrix (flat
    position ``qpos`` in the matrix's [N, K/64, 36] bytes, ascending) the Marlin nibble positions of its low and high nibble."""
    lo_b, lo_s, hi_b, hi_s = _ggml_to_marlin_tables(n, k)
    nbytes = n * (k // GGML_BLOCK_VALUES) * GGML_BLOCK_BYTES
    src = torch.full((nbytes * 2,), -1, dtype=torch.int64)  # ggml nibble slot (byte * 2 + high) -> Marlin nibble position
    mpos = torch.arange(lo_b.numel(), dtype=torch.int64)
    src[lo_b * 2 + (lo_s.to(torch.int64) // 4)] = 2 * mpos
    src[hi_b * 2 + (hi_s.to(torch.int64) // 4)] = 2 * mpos + 1
    qpos = torch.nonzero(src[0::2] >= 0).reshape(-1)  # the qs bytes (the 4 scale bytes of a block have no source)
    return qpos, src[2 * qpos], src[2 * qpos + 1]


def _marlin_matrix_to_ggml_i4(w: torch.Tensor, s: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """Marlin int32 [E, K/16, 2N] + Marlin scales [E, K/128, N] -> ggml-i4 uint8 [E, N, K/64, 36] on the tensors' device."""
    e = int(w.shape[0])
    qpos, slo, shi = _on_device(_marlin_to_ggml_tables, n, k, w.device)
    mb = w.contiguous().view(torch.uint8).reshape(e, -1)
    nib = lambda pos: (mb.index_select(1, pos >> 1) >> ((pos & 1) * 4).to(torch.uint8)) & 0xF  # noqa: E731
    out = torch.empty(e, n * (k // GGML_BLOCK_VALUES) * GGML_BLOCK_BYTES, dtype=torch.uint8, device=w.device)
    out[:, qpos] = nib(slo) | (nib(shi) << 4)
    sc = scales_marlin_to_rowmajor_i4(s).to(torch.float32)  # [E, N, K/128] -- bf16 -> fp32 exact
    d = sc.repeat_interleave(GROUP_I4 // GGML_BLOCK_VALUES, dim=2).contiguous().view(torch.uint8)  # [E, N, K/64 * 4]
    o4 = out.view(e, n, k // GGML_BLOCK_VALUES, GGML_BLOCK_BYTES)
    o4[..., :4] = d.reshape(e, n, k // GGML_BLOCK_VALUES, 4)
    return o4


def marlin_to_ggml_i4_gather(block, ids: Optional[Sequence[int]] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """formhp-expfmt-1030 4/n: :func:`marlin_to_ggml_i4` as one gather per tensor on the block's device (the swap's card ->
    CPU direction; no per-expert loop, no Triton): -> (gu uint8 [E, 2I, H/64, 36] [gate, up], down [E, H, I/64, 36])."""
    if ids is not None:
        block = block.select(ids)
    h, i = block.hidden, block.inter
    return (_marlin_matrix_to_ggml_i4(block.w13, block.s13, 2 * i, h),
            _marlin_matrix_to_ggml_i4(block.w2, block.s2, h, i))


def marlin_to_ggml_i4(block, ids: Optional[Sequence[int]] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Marlin INT4 block (or the subset ``ids``) -> (gu uint8 [E, 2I, H/64, 36] [gate, up], down [E, H, I/64, 36]) with the
    arena's bf16 scales widened to fp32 (exact)."""
    nb = marlin_to_native_i4(block, ids)
    gu = torch.stack([native_to_ggml_i4(nb.w13[x], nb.s13[x]) for x in range(nb.num_experts)])
    dn = torch.stack([native_to_ggml_i4(nb.w2[x], nb.s2[x]) for x in range(nb.num_experts)])
    return gu, dn


# ---------------------------------------------------------------------------
# float64 oracles
# ---------------------------------------------------------------------------


def dequant_native_i4_float64(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """float64 [R, C] of a native projection: (nibble - 8) * fp16 scale."""
    rows, c2 = w.shape
    nib = torch.stack((w & 0xF, w >> 4), dim=-1).reshape(rows, c2 * 2).to(torch.float64) - I4_OFFSET
    return nib * s.to(torch.float64).repeat_interleave(GROUP_I4, dim=1)


def dequant_ggml_i4_float64(blocks: torch.Tensor) -> torch.Tensor:
    """float64 [R, C] straight from ggml-i4 blocks (the oracle the CPU / zero-copy kernels grade against)."""
    rows, nb, _ = blocks.shape
    d = blocks[..., :4].contiguous().view(torch.float32).reshape(rows, nb, 1).to(torch.float64)
    qs = blocks[..., 4:].reshape(rows, nb, 4, 8)
    nib = torch.cat((qs & 0xF, qs >> 4), dim=-1).reshape(rows, nb, 64).to(torch.float64) - I4_OFFSET
    return (nib * d).reshape(rows, nb * 64)
