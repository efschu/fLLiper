# SPDX-License-Identifier: Apache-2.0
"""NVFP4 routed-expert layouts and the exact conversions between them (WP16).

Form B ("formhp", host + peers) keeps routed experts in one of three byte layouts
and moves them between cards and tiers:

* ``native``  -- the ModelOpt checkpoint form the fork's sm_12x W4A4 path reads
  (flashinfer ``cutlass_fused_moe``): ``weight`` uint8 [N, K/2] (element 2j in the
  low nibble), block scale e4m3 [N, K/16] in the 128x4 swizzle, w13 as
  ``[up, gate]``; per-expert fp32 global scale ``weight_scale_2``.
* ``marlin``  -- what ``prepare_moe_nvfp4_layer_for_marlin(_inplace)`` produces
  and the offload / expert store / Platztausch know: ``weight`` int32
  [K/16, 2N] (gptq_marlin_repack), scale fp8 [K/16, N] (marlin_permute_scales +
  nvfp4_marlin_process_scales), w13 as ``[gate, up]``, global scale ``[E, 1]``
  in bf16 pre-multiplied by 2**119.
* ``ggml``    -- Basalt's / llama.cpp's NVFP4 block (the CPU tier, Basalt's FP4
  MMA and int8 kernels): 64 values = 4 UE4M3 scales + 32 code bytes, byte j of a
  16-value sub-block holds value j (low nibble) and j+8 (high nibble).

Every conversion here is a PURE PERMUTATION of nibbles / bytes (plus the
byte-trick of the Marlin scale, a bijection on the 127 finite non-negative E4M3
codes), so ``native -> marlin -> native`` and ``native -> ggml -> native`` are
bit-exact. The one non-bijective piece is the global scale: Marlin stores it
rounded to bf16 (rel. 2**-9), so a block built from Marlin tensors alone
carries the bf16-rounded value -- exactly what the W4A16 decode already
multiplies by -- unless the fp32 sidecar (E floats per matrix) is passed.

The forward direction (native -> marlin) is the production kernel
``gptq_marlin_repack`` on a GPU; the inverse (marlin -> native) had no GPU
implementation, only the pure-torch reference used by the dense native-mixed
flip (``nvfp4_marlin_inplace``). This module adds, over the same primitives:

* an exact CPU/torch reference for whole expert stacks and expert SUBSETS
  (a prefill wave converts only the experts it needs),
* a gather implementation (``impl="gather"``): the permutation as precomputed
  index tables, correct on any device, one pass per tensor (the scratch path
  until a fused kernel exists),
* the batched 128x4 scale swizzle without the ``.cuda()`` of
  ``quantization.utils.swizzle_blockscale``.

Nothing here touches a GPU kernel; CUDA tensors work through torch ops only.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib.util
import os
import sys
from typing import Optional, Sequence, Tuple

import torch


# v100rest-1109: the V100 peer (``python -I``, no flliper) loads this file BY PATH (formhp_arena_1cat.load_layouts_lib). The one sibling it needs at
# module level is therefore taken by NAME next to this module, never by an import of the flliper package: as a package member (the host) the name
# is ``flliper.srt.layers.quantization.nvfp4_marlin_inplace`` -- the same module object the host's ``import`` yields (loaded by path under that very
# name when nothing imported it yet, and bound on the package like an import would); loaded by path elsewhere, a sibling under this file's own
# name prefix. Host-only methods below reach the host's other modules by PACKAGE-RELATIVE imports (loaded by path the module has no usable package -- ``__package__`` is '' or the
# loader's private module name, a module without ``__path__`` -- so they raise before any lookup and never touch ``flliper*`` in ``sys.modules``).
def _marlin_inplace():
    pkg = __name__.rpartition(".")[0]
    name = (pkg + "." if pkg else "") + "nvfp4_marlin_inplace"
    m = sys.modules.get(name)
    if m is None:
        spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), "nvfp4_marlin_inplace.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m  # dataclasses / lru_cache resolve the module of a name while the file executes
        try:
            spec.loader.exec_module(m)
        except BaseException:
            sys.modules.pop(name, None)
            raise
        if pkg and pkg in sys.modules:
            setattr(sys.modules[pkg], "nvfp4_marlin_inplace", m)
    return m


mi = _marlin_inplace()

GROUP = 16
MARLIN_TILE = mi.MARLIN_TILE_K  # 16
#: nvfp4_marlin_process_global_scale, bf16: exponent_bias = 2**7 - 2**1 = 126,
#: scaled by 2**(126 - 7).
MARLIN_GLOBAL_SCALE_LOG2 = 119
NATIVE = "native"
MARLIN = "marlin"
GGML = "ggml"
LAYOUTS = (NATIVE, MARLIN, GGML)


# ---------------------------------------------------------------------------
# Marlin weight: forward / inverse, reference and gather
# ---------------------------------------------------------------------------


def _lead(x: torch.Tensor, trailing: int) -> Tuple[Tuple[int, ...], torch.Tensor]:
    lead = tuple(x.shape[:-trailing])
    return lead, x.reshape(-1, *x.shape[-trailing:])


def weight_native_to_marlin(w: torch.Tensor) -> torch.Tensor:
    """uint8 [..., N, K/2] -> int32 [..., K/16, 2N]; the same bytes as
    gptq_marlin_repack of ``w.view(int32).T`` (pinned by the tests)."""
    lead, flat = _lead(w, 2)
    n, k = flat.shape[1], flat.shape[2] * 2
    if n % MARLIN_TILE or k % MARLIN_TILE:
        raise ValueError(f"Marlin needs N and K multiples of {MARLIN_TILE}, got N={n} K={k}")
    out = torch.stack([mi.marlin_pack_ref(mi.native_rows_to_nibbles_kn(flat[i])) for i in range(flat.shape[0])])
    return out.reshape(*lead, k // MARLIN_TILE, 2 * n)


def weight_marlin_to_native_ref(q: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """Inverse of :func:`weight_native_to_marlin`: int32 [..., K/16, 2N] -> uint8 [..., N, K/2]."""
    lead, flat = _lead(q, 2)
    if tuple(flat.shape[1:]) != (k // MARLIN_TILE, 2 * n):
        raise ValueError(f"Marlin weight shape {tuple(q.shape)} does not match N={n} K={k}")
    out = torch.stack([mi.nibbles_kn_to_native_rows(mi.marlin_unpack_ref(flat[i])) for i in range(flat.shape[0])])
    return out.reshape(*lead, n, k // 2)


@functools.lru_cache(maxsize=8)
def _weight_gather_tables(n: int, k: int) -> Tuple[torch.Tensor, ...]:
    """For every native byte (n_, j): the Marlin byte index and bit shift of its
    low and high nibble. Built by pushing nibble ids through the SAME index
    operations as ``marlin_pack_ref`` (so it cannot drift from it)."""
    t = MARLIN_TILE
    ids = torch.arange(k * n, dtype=torch.int64).reshape(k, n)  # q_kn[k_, n_] -> id k_*n + n_
    q = ids.reshape(k // t, t, n // t, t).permute(0, 2, 1, 3).reshape(k // t, n * t)
    perm, _ = mi._weight_perms("cpu")
    src_of_pos = q.reshape(-1, perm.numel())[:, perm].reshape(-1)  # Marlin nibble pos -> source id
    pos_of_src = torch.empty_like(src_of_pos)
    pos_of_src[src_of_pos] = torch.arange(src_of_pos.numel(), dtype=torch.int64)
    nn = torch.arange(n, dtype=torch.int64).reshape(n, 1)
    jj = torch.arange(k // 2, dtype=torch.int64).reshape(1, -1)
    lo = pos_of_src[(2 * jj) * n + nn].reshape(-1)
    hi = pos_of_src[(2 * jj + 1) * n + nn].reshape(-1)
    return (
        (lo >> 1).to(torch.int32),
        ((lo & 1) * 4).to(torch.uint8),
        (hi >> 1).to(torch.int32),
        ((hi & 1) * 4).to(torch.uint8),
    )


def weight_marlin_to_native_gather(q: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """:func:`weight_marlin_to_native_ref` as two gathers + shifts over the
    whole stack (no per-expert loop, device-agnostic)."""
    lead, flat = _lead(q, 2)
    if tuple(flat.shape[1:]) != (k // MARLIN_TILE, 2 * n):
        raise ValueError(f"Marlin weight shape {tuple(q.shape)} does not match N={n} K={k}")
    lo_b, lo_s, hi_b, hi_s = (t.to(q.device) for t in _weight_gather_tables(n, k))
    qb = flat.contiguous().view(torch.uint8).reshape(flat.shape[0], -1)
    out = ((qb.index_select(1, lo_b) >> lo_s) & 0xF) | (((qb.index_select(1, hi_b) >> hi_s) & 0xF) << 4)
    return out.reshape(*lead, n, k // 2)


def weight_marlin_to_native(q: torch.Tensor, n: int, k: int, impl: str = "gather") -> torch.Tensor:
    if impl == "ref":
        return weight_marlin_to_native_ref(q, n, k)
    if impl == "gather":
        return weight_marlin_to_native_gather(q, n, k)
    raise ValueError(f"impl must be 'ref' or 'gather', got {impl!r}")


# ---------------------------------------------------------------------------
# Block scales
# ---------------------------------------------------------------------------


def _e4m3_to_marlin_byte(b: torch.Tensor) -> torch.Tensor:
    """Elementwise: e4m3 byte -> Marlin scale byte (the value part of
    nvfp4_marlin_process_scales; the 4-group swap is position-only)."""
    h = (b.view(torch.float8_e4m3fn).to(torch.half) * (2**7)).view(torch.int16) << 1
    return h.view(torch.float8_e4m3fn).view(torch.uint8).reshape(-1, 2)[:, 1].reshape(b.shape)


def _marlin_byte_to_e4m3_byte(m: torch.Tensor) -> torch.Tensor:
    hb = m.view(torch.uint8).to(torch.int16)
    h = ((hb << 8) >> 1) & 0x7FFF
    s = h.view(torch.half) / (2**7)
    return s.to(torch.float8_e4m3fn).view(torch.uint8)


@functools.lru_cache(maxsize=1)
def _scale_luts() -> Tuple[torch.Tensor, torch.Tensor]:
    allb = torch.arange(256, dtype=torch.uint8)
    return _e4m3_to_marlin_byte(allb), _marlin_byte_to_e4m3_byte(allb)


def scales_representable(s: torch.Tensor) -> bool:
    """True when every block scale is a finite non-negative E4M3 code (the only
    ones the Marlin byte trick keeps; the checkpoint loaders and Basalt's
    converter refuse the others as well)."""
    b = s.view(torch.uint8)
    return bool(((b & 0x80) == 0).all() and (b != 0x7F).all())


def scales_rowmajor_to_marlin(s: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """e4m3 [..., N, K/16] (checkpoint row-major) -> Marlin fp8 [..., K/16, N]."""
    lead, flat = _lead(s, 2)
    rows, kb = flat.shape[1], flat.shape[2]
    perm, _ = mi._scale_perms("cpu")
    out = []
    for i in range(flat.shape[0]):
        x = flat[i].view(torch.float8_e4m3fn).t().contiguous().to(dtype)
        x = x.reshape(-1, perm.numel())[:, perm.to(x.device)].reshape(kb, rows)
        x = x.to(torch.half)
        x = x.view(-1, 4)[:, mi._I4].view(kb, rows)
        x = (x * (2**7)).view(torch.int16) << 1
        out.append(x.view(torch.float8_e4m3fn)[:, 1::2].contiguous())
    return torch.stack(out).reshape(*lead, kb, rows)


def scales_marlin_to_rowmajor_ref(m: torch.Tensor, rows: int, kb: int) -> torch.Tensor:
    """Inverse: Marlin fp8 [..., K/16, N] -> e4m3 [..., N, K/16] row-major."""
    lead, flat = _lead(m, 2)
    if tuple(flat.shape[1:]) != (kb, rows):
        raise ValueError(f"Marlin scale shape {tuple(m.shape)} does not match rows={rows} kb={kb}")
    _, inv = mi._scale_perms("cpu")
    out = []
    for i in range(flat.shape[0]):
        hb = flat[i].view(torch.uint8).to(torch.int16)
        h = ((hb << 8) >> 1) & 0x7FFF
        s = h.view(torch.half) / (2**7)
        s = s.view(-1, 4)[:, mi._I4].view(kb, rows)
        s = s.reshape(-1, inv.numel())[:, inv.to(s.device)].reshape(kb, rows)
        out.append(s.to(torch.float8_e4m3fn).t().contiguous())
    return torch.stack(out).reshape(*lead, rows, kb)


@functools.lru_cache(maxsize=8)
def _scale_gather_table(rows: int, kb: int) -> torch.Tensor:
    """Row-major scale id (r*kb + c) -> Marlin byte position, from the same
    position-only index operations as the forward (transpose, scale_perm, the
    group-of-4 swap)."""
    ids = torch.arange(rows * kb, dtype=torch.int64).reshape(rows, kb).t().contiguous()  # [kb, rows]
    perm, _ = mi._scale_perms("cpu")
    ids = ids.reshape(-1, perm.numel())[:, perm].reshape(kb, rows)
    ids = ids.view(-1, 4)[:, mi._I4].reshape(kb, rows)
    src_of_pos = ids.reshape(-1)
    pos_of_src = torch.empty_like(src_of_pos)
    pos_of_src[src_of_pos] = torch.arange(src_of_pos.numel(), dtype=torch.int64)
    return pos_of_src.to(torch.int32)


def scales_marlin_to_rowmajor_gather(m: torch.Tensor, rows: int, kb: int) -> torch.Tensor:
    lead, flat = _lead(m, 2)
    if tuple(flat.shape[1:]) != (kb, rows):
        raise ValueError(f"Marlin scale shape {tuple(m.shape)} does not match rows={rows} kb={kb}")
    pos = _scale_gather_table(rows, kb).to(m.device)
    lut = _scale_luts()[1].to(m.device)
    mb = flat.contiguous().view(torch.uint8).reshape(flat.shape[0], -1)
    out = lut[mb.index_select(1, pos).long()]
    return out.view(torch.float8_e4m3fn).reshape(*lead, rows, kb)


def scales_marlin_to_rowmajor(m: torch.Tensor, rows: int, kb: int, impl: str = "gather") -> torch.Tensor:
    if impl == "ref":
        return scales_marlin_to_rowmajor_ref(m, rows, kb)
    if impl == "gather":
        return scales_marlin_to_rowmajor_gather(m, rows, kb)
    raise ValueError(f"impl must be 'ref' or 'gather', got {impl!r}")


def swizzle_blockscale_batched(s: torch.Tensor) -> torch.Tensor:
    """e4m3 [B, M, K] -> the 128x4 swizzle of ``quantization.utils.swizzle_blockscale``
    (padded to M%128, K%4), on the tensor's own device. [B, Mp, Kp]."""
    if s.dtype != torch.float8_e4m3fn:
        raise TypeError("block scales must be float8_e4m3fn")
    b, m, k = s.shape
    mp, kp = (m + 127) // 128 * 128, (k + 3) // 4 * 4
    pad = torch.zeros((b, mp, kp), dtype=s.dtype, device=s.device)
    pad[:, :m, :k] = s
    sw = pad.reshape(b, mp // 128, 4, 32, kp // 4, 4).permute(0, 1, 4, 3, 2, 5)
    return sw.contiguous().reshape(b, mp, kp)


def unswizzle_blockscale_batched(sw: torch.Tensor, m: int, k: int) -> torch.Tensor:
    """Inverse of :func:`swizzle_blockscale_batched` (the permutation is an
    involution on the six-axis view); drops the padding."""
    b, mp, kp = sw.shape
    x = sw.reshape(b, mp // 128, kp // 4, 32, 4, 4).permute(0, 1, 4, 3, 2, 5).contiguous().reshape(b, mp, kp)
    return x[:, :m, :k].contiguous()


# ---------------------------------------------------------------------------
# Global scale
# ---------------------------------------------------------------------------


def global_scale_f32_to_marlin(g: torch.Tensor) -> torch.Tensor:
    """fp32 [E] -> the processed bf16 [E, 1] of nvfp4_marlin_process_global_scale."""
    return (g.to(torch.bfloat16).to(torch.float32) * (2.0**MARLIN_GLOBAL_SCALE_LOG2)).to(torch.bfloat16).reshape(-1, 1)


def exact_globals_agree(exact: torch.Tensor, gs13: torch.Tensor, gs2: torch.Tensor, on_device: bool = False) -> torch.Tensor:
    """formhp-einecode-s5a-1110 (E): the GUARD of every landing that holds an exact fp32 global pair (g13, g2) next to the payload's processed bf16 globals:
    the processed words must equal the pair processed the same way (:func:`global_scale_f32_to_marlin`) bit for bit, else the payload is not the expert
    the record names (or its globals are not the checkpoint's). ``exact`` fp32 ``[n, 2]``, ``gs13`` / ``gs2`` bf16 ``[n]`` or ``[n, 1]`` -> bool ``[n]``
    (True = agrees). One function for the V100's table pair (``V100Ingest.exact_pair``) and the host's mailbox rows (``MarlinArenaIO``): was inline in the V100 file
    (layer 47: processed globals [0, 0] against a right table pair, 7xc4d).
    formhp-v100landnosync-1110 / T0.3 (a V100 LAND without a host sync): ``on_device=True`` keeps the result on the device (the table pair is already
    there, ``got`` follows ``want``'s device instead of the host), the caller collects the bool ``[n]`` and evaluates it once per job."""
    ex = exact.reshape(-1, 2).to(torch.float32)
    want = torch.stack([global_scale_f32_to_marlin(ex[:, 0]).reshape(-1), global_scale_f32_to_marlin(ex[:, 1]).reshape(-1)], 1).view(torch.int16)
    got = torch.stack([gs13.reshape(-1), gs2.reshape(-1)], 1)
    if on_device:
        got = got.to(want.device, non_blocking=True).view(torch.int16)
    else:
        got = got.to("cpu").view(torch.int16)
    return (want == got).all(dim=1)


def global_scale_marlin_to_f32(g: torch.Tensor) -> torch.Tensor:
    """Processed bf16 [E, 1] (or [E]) -> fp32 [E]: exact power-of-two unscaling
    of the bf16 value (the bf16 rounding of the original is NOT undone)."""
    return g.reshape(-1).to(torch.float32) * (2.0**-MARLIN_GLOBAL_SCALE_LOG2)


def global_scale_exact_or_marlin(side: Optional[torch.Tensor], g: torch.Tensor) -> torch.Tensor:
    """fp32 [E] global scales of a Marlin block: the exact fp32 sidecar where it holds a FINITE value, else the processed bf16
    field (``global_scale_marlin_to_f32``). formhp-nanscale-1029: a NaN / inf sidecar entry means "no exact scale" -- the rule of
    every other path (``block_write``, ``rows_into_rows``, the scatter / F32_FINITE merge); taken "as is" it put NaN global
    scales on CPU rows (formb197: the 3080 -> CPU direct leg's scratch carries NaN where the 3080 has no sidecar)."""
    if side is None:
        return global_scale_marlin_to_f32(g)
    side = side.reshape(-1).to(torch.float32)
    if g is None:
        return side
    return torch.where(torch.isfinite(side), side, global_scale_marlin_to_f32(g))


# ---------------------------------------------------------------------------
# Expert blocks (one MoE layer, E experts)
# ---------------------------------------------------------------------------


def swap_gate_up(x: torch.Tensor, dim: int) -> torch.Tensor:
    """[gate, up] <-> [up, gate] along ``dim`` (two equal halves)."""
    a, b = x.chunk(2, dim=dim)
    return torch.cat((b, a), dim=dim).contiguous()


@dataclasses.dataclass
class NativeExpertBlock:
    """E experts of one layer in the native (flashinfer CUTLASS) form."""

    w13: torch.Tensor  # uint8 [E, 2I, H/2], [up, gate]
    w2: torch.Tensor  # uint8 [E, H, I/2]
    s13: torch.Tensor  # e4m3 [E, 2I, H/16], 128x4 swizzled, [up, gate]
    s2: torch.Tensor  # e4m3 [E, H, I/16], 128x4 swizzled
    gs13: torch.Tensor  # fp32 [E]  weight_scale_2 of w13 (gate == up)
    gs2: torch.Tensor  # fp32 [E]

    @property
    def num_experts(self) -> int:
        return int(self.w13.shape[0])

    @property
    def hidden(self) -> int:
        return int(self.w13.shape[2]) * 2

    @property
    def inter(self) -> int:
        return int(self.w13.shape[1]) // 2

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.w13, self.w2, self.s13, self.s2, self.gs13, self.gs2))

    def cutlass_quant_scales(self, input_scale13: torch.Tensor, input_scale2: torch.Tensor):
        """The six ``quant_scales`` of ``cutlass_fused_moe`` exactly as
        ``ModelOptNvFp4FusedMoEMethod.process_weights_after_loading`` (and the
        prepared GPU test) build them. ``input_scale*`` are the per-LAYER
        activation global scales (``w13_input_scale.max()`` of the checkpoint;
        Marlin does not keep them -- they stay on the layer)."""
        e = self.num_experts
        in13 = input_scale13.to(torch.float32).reshape(())
        in2 = input_scale2.to(torch.float32).reshape(())
        return [
            (1.0 / in13).reshape(()),
            self.s13.view(torch.int32),
            (in13 * self.gs13).to(torch.float32).reshape(e),
            (1.0 / in2).reshape(()),
            self.s2.view(torch.int32),
            (in2 * self.gs2).to(torch.float32).reshape(e),
        ]


#: formhp-expfmt-1030: every field a Marlin block can carry, in the payload order of the swap codec; a block of a format
#: without a global scale (INT4 g128) has gs13 / gs2 None -- :meth:`MarlinExpertBlock.fields` names the present ones
MARLIN_BLOCK_FIELDS = ("w13", "w2", "s13", "s2", "gs13", "gs2", "z13", "z2", "g13idx", "g2idx", "sort13", "sort2")


@dataclasses.dataclass
class MarlinExpertBlock:
    """E experts of one layer in the Marlin form (what the offload store holds).

    formhp-expfmt-1030: the SAME container for every expert format Form B computes (formhp_expert_format): NVFP4 as
    annotated below; INT4 g128 has the identical int32 weights, s13 / s2 bf16 ``[E, K/128, N]`` and NO global scale
    (gs13 / gs2 None -> the Marlin call runs ``uint4b8``)."""

    w13: torch.Tensor  # int32 [E, H/16, 2*2I], [gate, up]
    w2: torch.Tensor  # int32 [E, I/16, 2H]
    s13: torch.Tensor  # fp8 [E, H/16, 2I] (NVFP4) | bf16 [E, H/128, 2I] (INT4 g128)
    s2: torch.Tensor  # fp8 [E, I/16, H] (NVFP4) | bf16 [E, I/128, H] (INT4 g128)
    gs13: Optional[torch.Tensor] = None  # bf16 [E, 1], processed (x 2**119); None = the format has no global scale
    gs2: Optional[torch.Tensor] = None  # bf16 [E, 1]
    gs13_f32: Optional[torch.Tensor] = None  # optional exact sidecar [E]
    gs2_f32: Optional[torch.Tensor] = None
    #: formhp-expfmt-1030: the expert format this block is in (formhp_expert_format entry name) -- carried, never guessed, by every
    #: builder that knows it; None = read off the fields (format_of_marlin_block's legacy rule for NVFP4 / INT4 g128 blocks)
    fmt: Optional[str] = None
    #: optional per-format Marlin fields (fused_marlin_moe's w1_zeros / g_idx1 / sort_indices1 ...): zero points (int-zp) and the
    #: act_order permutation; payload fields like the others when present
    z13: Optional[torch.Tensor] = None
    z2: Optional[torch.Tensor] = None
    g13idx: Optional[torch.Tensor] = None
    g2idx: Optional[torch.Tensor] = None
    sort13: Optional[torch.Tensor] = None
    sort2: Optional[torch.Tensor] = None

    def fields(self) -> Tuple[str, ...]:
        """The payload fields this block carries (MARLIN_BLOCK_FIELDS order; gs13 / gs2 only where the format has them)."""
        return tuple(f for f in MARLIN_BLOCK_FIELDS if getattr(self, f) is not None)

    @property
    def num_experts(self) -> int:
        return int(self.w13.shape[0])

    @property
    def hidden(self) -> int:
        return int(self.w13.shape[1]) * MARLIN_TILE

    @property
    def inter(self) -> int:
        """gptq_marlin_moe_repack's w13 is [E, H/16, 2I x bits / 2]: I = columns / bits (formhp-expfmt-1030: the code width of the
        block's format, 4 for NVFP4 / INT4 g128 and for a block without a named format)."""
        from ...expfmt.entry import current_w13_shards

        # nemochonk-1219: w13 holds ``shards`` matrices (2 = gate + up, 1 = one first matrix): columns = shards x I x bits / 2
        return int(self.w13.shape[2]) * 2 // (self.code_bits() * current_w13_shards())

    def code_bits(self) -> int:
        if not self.fmt:
            return 4
        from ... import formhp_expert_format as _ef

        return int(_ef.entry_named(self.fmt).marlin_bits)

    def nbytes(self) -> int:
        return sum(getattr(self, f).numel() * getattr(self, f).element_size() for f in self.fields())

    @classmethod
    def from_layer(cls, layer, fmt=None) -> "MarlinExpertBlock":
        """From a layer after its format's Marlin repack. formhp-expfmt-1030: the expert format decides which parameters
        those are (``formhp_expert_format.ExpertFormat.marlin_block_from_layer``; ``fmt`` None = the boot's format, read
        from the layer's own parameters when the boot set none)."""
        from ... import formhp_expert_format as _ef

        return _ef.format_of_layer(layer, fmt).marlin_block_from_layer(layer)

    @classmethod
    def from_nvfp4_layer(cls, layer) -> "MarlinExpertBlock":
        """From a layer that went through ``prepare_moe_nvfp4_layer_for_marlin(_inplace)`` (the NVFP4 format entry)."""
        return cls(
            w13=layer.w13_weight.data,
            w2=layer.w2_weight.data,
            s13=layer.w13_weight_scale.data,
            s2=layer.w2_weight_scale.data,
            gs13=layer.w13_weight_scale_2.data.reshape(-1, 1),
            gs2=layer.w2_weight_scale_2.data.reshape(-1, 1),
        )

    def select(self, ids: Sequence[int]) -> "MarlinExpertBlock":
        ix = torch.as_tensor(list(ids), dtype=torch.long, device=self.w13.device)
        pick = lambda t: None if t is None else t.index_select(0, ix)
        return MarlinExpertBlock(
            pick(self.w13), pick(self.w2), pick(self.s13), pick(self.s2), pick(self.gs13), pick(self.gs2),
            pick(self.gs13_f32), pick(self.gs2_f32), self.fmt, pick(self.z13), pick(self.z2), pick(self.g13idx),
            pick(self.g2idx), pick(self.sort13), pick(self.sort2),
        )


def native_block_from_checkpoint(
    w13_gate_up: torch.Tensor,
    w2: torch.Tensor,
    s13_gate_up: torch.Tensor,
    s2: torch.Tensor,
    gs13: torch.Tensor,
    gs2: torch.Tensor,
) -> NativeExpertBlock:
    """Checkpoint tensors (w13 as [gate, up] rows, row-major scales) -> the
    native block (w13 as [up, gate], swizzled scales)."""
    return NativeExpertBlock(
        w13=swap_gate_up(w13_gate_up, 1),
        w2=w2.contiguous(),
        s13=swizzle_blockscale_batched(swap_gate_up(s13_gate_up, 1)),
        s2=swizzle_blockscale_batched(s2),
        gs13=gs13.to(torch.float32).reshape(-1),
        gs2=gs2.to(torch.float32).reshape(-1),
    )


def native_to_marlin(block: NativeExpertBlock, param_dtype: torch.dtype = torch.bfloat16) -> MarlinExpertBlock:
    """Forward conversion (CPU/torch reference of what the GPU repack produces)."""
    n13, k13 = 2 * block.inter, block.hidden
    n2, k2 = block.hidden, block.inter
    s13 = unswizzle_blockscale_batched(block.s13, n13, k13 // GROUP)
    s2 = unswizzle_blockscale_batched(block.s2, n2, k2 // GROUP)
    return MarlinExpertBlock(
        w13=weight_native_to_marlin(swap_gate_up(block.w13, 1)),
        w2=weight_native_to_marlin(block.w2),
        s13=scales_rowmajor_to_marlin(swap_gate_up(s13, 1), param_dtype),
        s2=scales_rowmajor_to_marlin(s2, param_dtype),
        gs13=global_scale_f32_to_marlin(block.gs13),
        gs2=global_scale_f32_to_marlin(block.gs2),
        gs13_f32=block.gs13.clone(),
        gs2_f32=block.gs2.clone(),
    )


def marlin_to_native(
    block: MarlinExpertBlock, ids: Optional[Sequence[int]] = None, impl: str = "gather"
) -> NativeExpertBlock:
    """Inverse conversion of all experts of ``block`` or of the subset ``ids``
    (a prefill wave). Bit-exact for weights and block scales; the global scale
    is the fp32 sidecar when present, else the bf16-rounded value."""
    if ids is not None:
        block = block.select(ids)
    h, i = block.hidden, block.inter
    n13, k13, n2, k2 = 2 * i, h, h, i
    s13 = scales_marlin_to_rowmajor(block.s13, n13, k13 // GROUP, impl)
    s2 = scales_marlin_to_rowmajor(block.s2, n2, k2 // GROUP, impl)
    gs13 = global_scale_exact_or_marlin(block.gs13_f32, block.gs13)  # formhp-nanscale-1029: a non-finite sidecar entry = the field
    gs2 = global_scale_exact_or_marlin(block.gs2_f32, block.gs2)
    return NativeExpertBlock(
        w13=swap_gate_up(weight_marlin_to_native(block.w13, n13, k13, impl), 1),
        w2=weight_marlin_to_native(block.w2, n2, k2, impl),
        s13=swizzle_blockscale_batched(swap_gate_up(s13, 1)),
        s2=swizzle_blockscale_batched(s2),
        gs13=gs13.to(torch.float32).reshape(-1),
        gs2=gs2.to(torch.float32).reshape(-1),
    )


# ---------------------------------------------------------------------------
# ggml / Basalt NVFP4 block (CPU tier, Basalt kernels)
# ---------------------------------------------------------------------------

GGML_BLOCK_VALUES = 64
GGML_BLOCK_BYTES = 36  # 4 scales + 32 code bytes


def native_to_ggml(w: torch.Tensor, s_rowmajor: torch.Tensor) -> torch.Tensor:
    """(uint8 [R, C/2] native codes, e4m3 [R, C/16] row-major scales) -> uint8
    [R, C/64, 36] ggml NVFP4 blocks (Basalt ``tools/convert/checkpoint.py:nvfp4_rows``)."""
    rows, c2 = w.shape
    cols = c2 * 2
    if cols % GGML_BLOCK_VALUES:
        raise ValueError(f"ggml NVFP4 needs columns % 64 == 0, got {cols}")
    # formhp-int4gil-1031: one C call outside the GIL, byte-equal to the torch chain below (FLLIPER_FORMHP_GGML_CPP, default on)
    from .ggml_blocks_cpp import native_to_ggml_cpp

    got = native_to_ggml_cpp(w, s_rowmajor, None)
    if got is not None:
        return got
    nib = torch.stack((w & 0xF, w >> 4), dim=-1).reshape(rows, cols // 64, 4, 16)
    qs = (nib[..., :8] | (nib[..., 8:] << 4)).reshape(rows, cols // 64, 32)
    d = s_rowmajor.view(torch.uint8).reshape(rows, cols // 64, 4)
    return torch.cat((d, qs), dim=-1).contiguous()


def ggml_to_native(blocks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inverse of :func:`native_to_ggml`: -> (uint8 [R, C/2], e4m3 [R, C/16])."""
    rows, nb, _ = blocks.shape
    d = blocks[..., :4].reshape(rows, nb * 4).contiguous()
    qs = blocks[..., 4:].reshape(rows, nb, 4, 8)
    lo, hi = qs & 0xF, qs >> 4
    nib = torch.cat((lo, hi), dim=-1).reshape(rows, nb * 64)  # value order restored
    w = (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous()
    return w, d.view(torch.float8_e4m3fn)
