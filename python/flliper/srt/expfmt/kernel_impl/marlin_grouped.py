# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-more-1030: the GPU arena of the group formats -- canonical record <-> Marlin (``fused_marlin_moe``), the
kernel-specific REPACK of every descriptor Marlin computes, and the stage's refusal by name of every one it does not.

What the Marlin MoE kernel of this tree is instantiated for (jit_kernel/csrc/gemm/marlin_moe/moe_wna16_marlin.cuh
``get_marlin_kernel``), hence what this arena accepts:

    int-sym 4 bit  -> uint4b8      groups channel / 32 / 64 / 128, act_order yes (``g_idx`` sorted + ``sort_indices``)
    int-sym 8 bit  -> uint8b128    groups channel / 32 / 64 / 128, act_order yes
    int-zp  4 bit  -> uint4 + zp   groups channel / 32 / 64 / 128, act_order no (no zp x act_order instance)
    fp8-e4m3       -> float8_e4m3fn  channel or group 128 (block rows expanded to per-row scales -- a broadcast, no new value)
    fp4-e2m1 + e8m0 g32 -> float4_e2m1f (MXFP4 instance, bf16 activations only)
    anything else (2/3/5/6/7 bit, int8 with zero points, group 16 int, ...) -> FormatStageRefused naming the descriptor

Repack (per expert, per projection; w13 = [gate; up] rows as fused_marlin_moe's silu-and-mul reads them):
    weights  record bit stream [N, K*b/8] -> viewed int32 [N, K*b/32] -> transposed = the GPTQ layout [K*b/32, N] (32 / b values
             per word along K, LSB first -- the identical bits) -> ``gptq_marlin_repack`` (CUDA) with ``perm`` = the act_order
             sort permutation (else empty); off the card the numpy reference ``marlin_w4a8_utils.marlin_weights(is_a_8bit=False)``
             (what the CUDA kernel must produce; tests pin them equal).
    scales   int / MXFP4: transposed [K/g, N], ``marlin_permute_scales`` (A16). int scales run in the activation dtype (bf16):
             bf16-shipped scales are exact, fp16 / fp32 ones round ONCE to bf16 (the same rounding Form A's loaders apply;
             ``scale_rounding`` names it). MXFP4: e8m0 -> bf16 (exact) -> permute -> ``mxfp4_marlin_process_scales`` (exact).
             FP8: rows expanded by ``block_rows``, -> bf16 (fp32 rounds once), permute, x 2^120 (``fp8_fused_exponent_bias``).
    zeros    int-zp: transposed [K/g, N] -> ``marlin_zero_points`` (A16 interleave + pack).
    act_order ``g13idx`` = g_idx[sort], ``sort13`` = argsort(g_idx) (gate and up must share g_idx -- GPTQ's desc_act order depends
             only on the shared input, so they do; otherwise refused by name).

Fremdprojekte: vLLM / sglang Marlin (``gptq_marlin_repack``, ``marlin_permute_scales``, ``marlin_zero_points``,
``prepare_moe_fp8_layer_for_marlin``, ``prepare_moe_mxfp4_layer_for_marlin``, IST Austria Marlin, Apache-2.0, in this tree).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt.expfmt.loaders.grouped_common import (check_projection, group_of, make_projection, pack_bitstream,
                                                        scale_rows, sort_perm, unpack_bitstream)
from flliper.srt.expfmt.descriptor import FormatDescriptor, FormatStageRefused
from flliper.srt.expfmt.record import Projection

__all__ = ["block_shards", "check_arena", "marlin_refusal", "marlin_scalar", "scale_rounding", "gptq_layout", "repack_weight", "repack_scales", "repack_zeros",
           "native_to_marlin", "marlin_to_projections", "arena_layer_bytes", "MARLIN_GROUPS"]

MARLIN_GROUPS = (-1, 32, 64, 128)


def marlin_refusal(d: FormatDescriptor) -> Optional[str]:
    """None when the Marlin arena computes ``d``, else why not (the stage refuses the format by this reason)."""
    if d.second_scale != "none":
        return f"second scale {d.second_scale}: no Marlin instance of the group formats carries one"
    if d.number == "int-sym":
        if d.bits not in (4, 8):
            return f"int-sym {d.bits} bit: Marlin has uint4b8 / uint8b128 only"
        if d.group_size not in MARLIN_GROUPS:
            return f"int-sym group {d.group_size}: Marlin int groups are channel / 32 / 64 / 128"
        return None
    if d.number == "int-zp":
        if d.bits != 4:
            return f"int-zp {d.bits} bit: Marlin has zero points for 4 bit only (uint4)"
        if d.act_order:
            return "int-zp with act_order: no Marlin instance has zero points under act_order"
        if d.group_size not in MARLIN_GROUPS:
            return f"int-zp group {d.group_size}: Marlin zp groups are channel / 32 / 64 / 128"
        return None
    if d.number == "fp8-e4m3":
        if d.group_size not in (-1, 128):
            return f"fp8 group {d.group_size}: Marlin FP8 is channel or group 128"
        return None
    if d.number == "fp4-e2m1":
        if d.group_size == 32 and d.scale_dtype == "float8_e8m0fnu":
            return None
        return f"fp4 group {d.group_size} scales {d.scale_dtype}: not MXFP4 (NVFP4 is formats/nvfp4.py's entry)"
    return f"number kind {d.number}: not a group format"


def marlin_scalar(d: FormatDescriptor) -> str:
    """The sgl_kernel scalar type name fused_marlin_moe runs with (fused_marlin_moe.get_scalar_type picks the same)."""
    why = marlin_refusal(d)
    if why:
        raise FormatStageRefused(f"gpu_arena refuses {d.key}: {why}")
    return {"int-sym": "uint4b8" if d.bits == 4 else "uint8b128", "int-zp": "uint4", "fp8-e4m3": "float8_e4m3fn",
            "fp4-e2m1": "float4_e2m1f"}[d.number]


def scale_rounding(d: FormatDescriptor, param_dtype=torch.bfloat16) -> str:
    """'' when the arena holds the shipped scales exactly, else the one rounding it applies (named in the boot log)."""
    if d.number == "fp4-e2m1":
        return ""
    src = d.scale_dtype
    if src == str(param_dtype).replace("torch.", ""):
        return ""
    return f"{src}->{str(param_dtype).replace('torch.', '')}"


# ---- weights --------------------------------------------------------------------------------------------------------
def _shape(d: FormatDescriptor, p: Projection) -> Tuple[int, int]:
    """(rows, cols) without the value checks (the record was validated when it was read / built)."""
    return int(p.codes.shape[0]), int(p.codes.shape[1]) * 8 // int(d.bits)


def gptq_layout(d: FormatDescriptor, p: Projection) -> torch.Tensor:
    """The record's codes as the GPTQ layout int32 [K*b/32, N] -- the same bits (bit stream rows viewed as int32, transposed)."""
    r, c = _shape(d, p)
    if (c * int(d.bits)) % 32:
        raise FormatStageRefused(f"gpu_arena: a row of {c} x {d.bits} bit is not whole int32 words")
    return p.codes.contiguous().view(torch.int32).t().contiguous()


def act_active(d: FormatDescriptor, cols: int) -> bool:
    """act_order matters for a matrix only with more than one group (Marlin refuses act_order with one group; with one group
    every column order gives the same dot product, so the matrix runs without the permutation)."""
    return bool(d.act_order) and cols // group_of(d, cols) > 1


def _act_perm(d: FormatDescriptor, p: Projection) -> Optional[torch.Tensor]:
    _r, c = _shape(d, p)
    return sort_perm(p.g_idx) if act_active(d, c) else None


def repack_weight(d: FormatDescriptor, p: Projection, device=None) -> torch.Tensor:
    """One projection -> Marlin int32 [K/16, N*16*b/32]. CUDA: ``gptq_marlin_repack``; else the numpy reference layout."""
    marlin_scalar(d)
    r, c = _shape(d, p)
    device = torch.device(device) if device is not None else p.codes.device
    perm = _act_perm(d, p)
    if device.type == "cuda":
        from flliper.jit_kernel.gptq_marlin_repack import gptq_marlin_repack

        q = gptq_layout(d, p).to(device)
        pm = perm.to(device) if perm is not None else torch.empty(0, dtype=torch.int32, device=device)
        with torch.cuda.device(device):   # the JIT kernel launches on the current device: make it the tensors' card
            return gptq_marlin_repack(q, pm, c, r, int(d.bits))
    from flliper.jit_kernel import marlin_w4a8_utils as mu

    q_w = unpack_bitstream(p.codes.cpu(), int(d.bits), c).t().to(torch.int64)     # [K, N]
    if perm is not None:
        q_w = q_w[perm.to(torch.int64)]
    return mu.marlin_weights(q_w, c, r, int(d.bits), mu.get_weight_perm(int(d.bits), is_a_8bit=False), is_a_8bit=False)


#: where the low and the high value of each byte of a tile lie, in the bytes :func:`_tile_bytes` has them in
_TILE: List[tuple] = []


def _tile_bytes(codes: torch.Tensor) -> torch.Tensor:
    """qwen-1229: codes [rows, cols / 2] of 4 bit -> the bytes of :func:`repack_weight`'s words, off the card, in a tenth of its time and without the interpreter's lock: for somebody who does it beside a server's rounds.
    A tile is 64 rows x 16 columns, 8 bytes of each row; its 1024 values change places among themselves and none leaves it."""
    import numpy as np

    if not _TILE:
        from flliper.jit_kernel.marlin_w4a8_utils import get_weight_perm

        p = np.asarray(get_weight_perm(4, is_a_8bit=False)).reshape(-1)            # value p = 16 rows (of four times 16) x column x row
        at = (p // 256 * 16 + p % 16) * 8 + p % 256 // 32 + 512 * (p // 16 % 2)    # .. in 64 x 8 bytes: those of the even columns, then those of the odd ones
        _TILE.append((at[0::2], at[1::2]))
    low, high = _TILE[0]
    tiles = np.ascontiguousarray(codes.contiguous().numpy().view(np.uint64).T).view(np.uint8).reshape(-1, 512)
    values = np.concatenate((tiles & 15, tiles >> 4), 1)
    out = np.take(values, high, axis=1)
    out <<= 4
    out |= np.take(values, low, axis=1)
    return torch.from_numpy(out).view(int(codes.shape[1]) // 8, -1)


def card_order(d: FormatDescriptor) -> bool:
    """Are the bytes of a card's slot the checkpoint's own, only in another order (:func:`card_bytes`)? No scale is rounded on the way, nothing is added."""
    return int(d.bits) == 4 and not d.act_order and d.number != "int-zp" and marlin_refusal(d) is None and not scale_rounding(d)


def card_bytes(d: FormatDescriptor, gate: Optional[Projection], up: Projection, down: Projection) -> Dict[str, torch.Tensor]:
    """The bytes of an expert's slot on a card, field by field, from its record: what :func:`native_to_marlin` holds for it."""
    out = {}
    for tag, p in (("13", up if gate is None else _cat_rows(d, gate, up, "w13")), ("2", down)):
        out["w" + tag], out["s" + tag] = _tile_bytes(p.codes), repack_scales(d, p).contiguous().view(torch.uint8)
    return out


# ---- scales / zeros -------------------------------------------------------------------------------------------------
def _scales_rows(d: FormatDescriptor, p: Projection, rows: int) -> torch.Tensor:
    s = p.scales
    if int(d.block_rows) > 1:
        s = s.view(torch.uint8).repeat_interleave(int(d.block_rows), 0)[:rows].view(s.dtype) if s.element_size() == 1 else \
            s.repeat_interleave(int(d.block_rows), 0)[:rows]
    return s


def repack_scales(d: FormatDescriptor, p: Projection, param_dtype=torch.bfloat16, device=None) -> torch.Tensor:
    """One projection's scales -> the Marlin scale tensor [K/g, N] (MXFP4: float8_e8m0fnu; else ``param_dtype``)."""
    from flliper.srt.layers.quantization.marlin_utils import marlin_permute_scales

    marlin_scalar(d)
    r, c = _shape(d, p)
    g = group_of(d, c)
    gs = -1 if d.group_size < 0 else g
    s = _scales_rows(d, p, r)
    if device is not None:
        s = s.to(device)
    if d.number == "fp4-e2m1":
        from flliper.srt.layers.quantization.marlin_utils_fp4 import mxfp4_marlin_process_scales

        sb = s.view(torch.uint8).view(torch.float8_e8m0fnu).to(param_dtype)       # 2^(e-127) exactly in bf16
        return mxfp4_marlin_process_scales(marlin_permute_scales(sb.t().contiguous(), c, r, gs), input_dtype=param_dtype)
    sp = marlin_permute_scales(s.to(param_dtype).t().contiguous(), c, r, gs)
    if d.number == "fp8-e4m3":
        from flliper.srt.layers.quantization.marlin_utils_fp8 import fp8_fused_exponent_bias_into_scales

        sp = fp8_fused_exponent_bias_into_scales(sp)
    return sp.contiguous()


def repack_zeros(d: FormatDescriptor, p: Projection, device=None) -> Optional[torch.Tensor]:
    """int-zp: zeros [N, K/g] -> Marlin int32 [K/g, N*b/32]; None for the other kinds."""
    if d.number != "int-zp":
        return None
    from flliper.srt.layers.quantization.marlin_utils import _pack_cols_torch, get_scale_perms

    r, c = _shape(d, p)
    dev = device if device is not None else p.zeros.device
    z = p.zeros.to(dev).to(torch.int32).t().contiguous()                          # [K/g, N]
    perm, _ = get_scale_perms()                                                   # marlin_zero_points (A16), in torch on any device
    inter = [0, 2, 4, 6, 1, 3, 5, 7] if int(d.bits) == 4 else [0, 2, 1, 3]
    z = z.reshape(-1, len(perm))[:, torch.tensor(perm, device=z.device)]
    z = z.reshape(-1, len(inter))[:, torch.tensor(inter, device=z.device)].reshape(-1, r).contiguous()
    return _pack_cols_torch(z, int(d.bits), int(z.shape[0]), r)


# ---- the arena ------------------------------------------------------------------------------------------------------
def _cat_rows(d: FormatDescriptor, a: Projection, b: Projection, name: str) -> Projection:
    """[gate; up] as one projection (rows concatenated; scale block rows must not straddle the seam)."""
    ra, _ = _shape(d, a)
    if int(d.block_rows) > 1 and ra % int(d.block_rows):
        raise FormatStageRefused(f"{name}: gate rows {ra} are not a multiple of block_rows {d.block_rows} -- w13 cannot share blocks")
    if d.act_order and not torch.equal(a.g_idx, b.g_idx):
        raise FormatStageRefused(f"{name}: gate and up g_idx differ -- one fused w13 has one act_order permutation")
    z = None if a.zeros is None else torch.cat([a.zeros, b.zeros], 0)
    sc = torch.cat([a.scales.view(torch.uint8), b.scales.view(torch.uint8)], 0).view(a.scales.dtype) if a.scales.element_size() == 1 \
        else torch.cat([a.scales, b.scales], 0)
    return Projection(torch.cat([a.codes, b.codes], 0), sc, a.factor, z, a.g_idx)


def native_to_marlin(d: FormatDescriptor, experts: Sequence[Tuple[Projection, Projection, Projection]],
                     param_dtype=torch.bfloat16, device=None, fmt: str = "grouped", validate: bool = True):
    """Experts ``[(gate, up, down), ...]`` (canonical records) -> ``MarlinExpertBlock`` (z13/z2 for int-zp; g13idx/g2idx/sort13/
    sort2 for act_order; gs13/gs2 None). ``device`` None = the records' device."""
    from flliper.srt.layers.quantization.nvfp4_expert_layouts import MarlinExpertBlock

    marlin_scalar(d)
    acc = {k: [] for k in ("w13", "w2", "s13", "s2", "z13", "z2", "g13idx", "g2idx", "sort13", "sort2")}
    for i, (g, u, dn) in enumerate(experts):
        if validate:
            for nm, p in (("gate", g), ("up", u), ("down", dn)):
                if p is not None:
                    check_projection(d, p, f"expert {i} {nm}")
        # nemochonk-1219 (e1): a ONE-MATRIX expert (gate None) -- w13 is the up matrix alone (one shard), what the tier module's
        # quant method builds for it (prepare_moe_mxfp4_layer_for_marlin(num_w13_shards=1))
        w13p = u if g is None else _cat_rows(d, g, u, f"expert {i} w13")
        for tag, p in (("13", w13p), ("2", dn)):
            dev = device if device is not None else p.codes.device
            acc["w" + tag].append(repack_weight(d, p, dev).to(dev))
            acc["s" + tag].append(repack_scales(d, p, param_dtype, dev))
            z = repack_zeros(d, p, dev)
            if z is not None:
                acc["z" + tag].append(z)
            if act_active(d, int(p.codes.shape[1]) * 8 // int(d.bits)):
                srt = sort_perm(p.g_idx)
                acc[f"g{tag}idx"].append(p.g_idx[srt.to(torch.int64)].to(torch.int32).to(dev))
                acc[f"sort{tag}"].append(srt.to(dev))
    st = {k: (torch.stack(v) if v else None) for k, v in acc.items()}
    return MarlinExpertBlock(w13=st["w13"], w2=st["w2"], s13=st["s13"], s2=st["s2"], gs13=None, gs2=None, fmt=fmt,
                             z13=st["z13"], z2=st["z2"], g13idx=st["g13idx"], g2idx=st["g2idx"], sort13=st["sort13"],
                             sort2=st["sort2"])


def _inv_scales(d: FormatDescriptor, sp: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Marlin scales [K/g, N] -> record scales [scale rows, K/g]. formhp-conform-1031 R4: where the arena rounded the checkpoint's
    scales (``scale_rounding(d)``: fp16 / fp32 -> bf16, the decision 1030) the record carries the
    ROUNDED values in the descriptor's scale dtype (bf16 -> fp16 / fp32 is exact for every in-range value) -- the same contract as
    the int4 g128 entry; the rounding is named by ``scale_rounding``, the inverse never refuses because of it."""
    from flliper.srt.layers.quantization.marlin_utils import get_scale_perms

    g = group_of(d, cols)
    perm, single = get_scale_perms()
    pm = torch.tensor(perm if (d.group_size > 0 and g < cols) else single)
    inv = torch.empty_like(pm)
    inv[pm] = torch.arange(pm.numel())
    s = sp.cpu()
    if d.number == "fp4-e2m1":
        s = s.view(-1, 4)[:, [0, 2, 1, 3]].reshape(sp.shape)                       # mxfp4_marlin_process_scales is an involution
        s = s.view(torch.uint8).view(torch.float8_e8m0fnu).to(torch.float32)
    elif d.number == "fp8-e4m3":
        s = s.to(torch.float32) / float(2 ** 120)
    s = s.reshape(-1, pm.numel())[:, inv].reshape(cols // g, rows).t().contiguous()
    if d.number == "fp4-e2m1":
        return s.to(torch.float8_e8m0fnu)
    s = s.to(getattr(torch, d.scale_dtype))
    if int(d.block_rows) > 1:
        s = s[:: int(d.block_rows)].contiguous()
    return s


def block_shards(d: FormatDescriptor, block) -> Tuple[int, int, int, int]:
    """nemochonk-1219 (e1): (hidden, n13, inter, shards) of an arena block read off its OWN shapes: w13 holds ``n13`` rows of the
    first GEMM, w2's K is the intermediate size -- ``shards`` = n13 / inter matrices stacked in w13 (2 = gate + up, 1 = one first
    matrix). No boot state: a block of either kind converts by what it is."""
    b = int(d.bits)
    k13 = int(block.w13.shape[1]) * 16
    n13 = int(block.w13.shape[2]) * 32 // (16 * b)
    inter = int(block.w2.shape[1]) * 16
    sh, rem = divmod(n13, max(1, inter))
    if rem or sh not in (1, 2):
        raise FormatStageRefused(f"{d.key}: arena w13 with {n13} rows over an intermediate of {inter} (w2): neither [gate; up] nor one matrix")
    return k13, n13, inter, sh


def marlin_to_projections(d: FormatDescriptor, block, slot: int):
    """Slot ``slot`` of an arena -> (gate, up, down) records: weights exact (the numpy inverse of the Marlin layout), zeros exact,
    scales exact only where the arena kept the shipped dtype (bf16 int scales, e8m0) -- otherwise refused by name.
    nemochonk-1219 (e1): (None, up, down) for an arena of one-matrix experts (:func:`block_shards`)."""
    from flliper.jit_kernel import marlin_w4a8_utils as mu
    from flliper.srt.layers.quantization.marlin_utils import get_scale_perms

    b = int(d.bits)
    k13, n13, inter, shards = block_shards(d, block)

    def one(w, s, z, gi, srt, k, n):
        q = mu.marlin_unpack_weights(w[slot].cpu(), k, n, b, mu.get_weight_perm(b, is_a_8bit=False), is_a_8bit=False)
        g_idx = None
        if srt is not None:
            back = torch.empty(k, dtype=torch.int64)
            sv = srt[slot].cpu().to(torch.int64)
            back[sv] = torch.arange(k)
            q = q[back]
            g_idx = torch.empty(k, dtype=torch.int32)
            g_idx[sv] = gi[slot].cpu()
        elif d.act_order:                       # one group: the record's g_idx is all zero
            g_idx = torch.zeros(k, dtype=torch.int32)
        codes = pack_bitstream(q.t().to(torch.uint8).contiguous(), b)
        zeros = None
        if z is not None:
            perm, _ = get_scale_perms()
            inter_ = [0, 2, 4, 6, 1, 3, 5, 7]
            zz = mu.unpack_cols(z[slot].cpu(), b, int(z.shape[1]), n)
            zz = zz.reshape(-1, len(inter_))[:, torch.argsort(torch.tensor(inter_))].reshape(-1, n)
            pm = torch.tensor(perm)
            inv = torch.empty_like(pm)
            inv[pm] = torch.arange(pm.numel())
            zeros = zz.reshape(-1, pm.numel())[:, inv].reshape(-1, n).t().to(torch.uint8).contiguous()
        sc = _inv_scales(d, s[slot], n, k)
        return codes, sc, zeros, g_idx

    c13, s13, z13, g13 = one(block.w13, block.s13, block.z13, block.g13idx, block.sort13, k13, n13)
    c2, s2, z2, g2 = one(block.w2, block.s2, block.z2, block.g2idx, block.sort2, inter, k13)
    if shards == 1:
        up = make_projection(d, c13, s13, zeros=z13, g_idx=g13, name="arena up")
        return None, up, make_projection(d, c2, s2, zeros=z2, g_idx=g2, name="arena down")
    br = int(d.block_rows)
    sr = scale_rows(d, inter)
    gate = make_projection(d, c13[:inter], s13[:sr] if br > 1 else s13[:inter], zeros=None if z13 is None else z13[:inter],
                           g_idx=g13, name="arena gate")
    up = make_projection(d, c13[inter:], s13[sr:] if br > 1 else s13[inter:], zeros=None if z13 is None else z13[inter:],
                         g_idx=g13, name="arena up")
    down = make_projection(d, c2, s2, zeros=z2, g_idx=g2, name="arena down")
    return gate, up, down


def check_arena(d: FormatDescriptor, block, hidden: int) -> Optional[str]:
    """None when ``block`` is this descriptor's Marlin arena for ``hidden``, else the reason (shapes / dtypes / optional fields)."""
    why = marlin_refusal(d)
    if why:
        return f"gpu_arena refuses {d.key}: {why}"
    b, h = int(d.bits), int(hidden)
    s = int(block.w13.shape[0])
    if int(block.w13.shape[1]) * 16 != h:
        return f"arena hidden {int(block.w13.shape[1]) * 16} != hidden_states {h}"
    from flliper.srt.expfmt.entry import current_w13_shards

    sh = current_w13_shards()                                 # nemochonk-1219: matrices in the first GEMM (2 = gate + up)
    inter = int(block.w13.shape[2]) * 32 // (16 * b) // sh
    ng = lambda k: 1 if d.group_size < 0 else k // int(d.group_size)  # noqa: E731
    expect = {"w13": (s, h // 16, sh * inter * b // 2), "w2": (s, inter // 16, h * b // 2), "s13": (s, ng(h), sh * inter),
              "s2": (s, ng(inter), h)}
    if d.number == "int-zp":
        expect.update({"z13": (s, ng(h), sh * inter * b // 32), "z2": (s, ng(inter), h * b // 32)})
    if act_active(d, h):
        expect.update({"g13idx": (s, h), "sort13": (s, h)})
    if act_active(d, inter):
        expect.update({"g2idx": (s, inter), "sort2": (s, inter)})
    for name, shape in expect.items():
        t = getattr(block, name, None)
        if t is None or tuple(t.shape) != shape:
            return f"arena.{name} {None if t is None else tuple(t.shape)} != {shape} ({d.key}, S={s} H={h} I={inter})"
    for name in ("gs13", "gs2") + (() if d.number == "int-zp" else ("z13", "z2")) + \
            (() if act_active(d, h) else ("g13idx", "sort13")) + (() if act_active(d, inter) else ("g2idx", "sort2")):
        if getattr(block, name, None) is not None:
            return f"arena.{name} present but {d.key} has none"
    if block.w13.dtype != torch.int32 or block.w2.dtype != torch.int32:
        return "arena weights must be int32 (Marlin packed)"
    want = torch.float8_e8m0fnu if d.number == "fp4-e2m1" else torch.bfloat16
    if block.s13.dtype != want or block.s2.dtype != want:
        return f"arena scales must be {want} for {d.key}, got {block.s13.dtype} / {block.s2.dtype}"
    return None


def arena_layer_bytes(d: FormatDescriptor, hidden: int, inter: int) -> int:
    """Bytes ONE expert of ONE layer occupies in this arena (w13 + w2 + s13 + s2 [+ z13 + z2] [+ g_idx / sort int32])."""
    marlin_scalar(d)
    b = int(d.bits)
    from flliper.srt.expfmt.entry import current_w13_shards

    sh = current_w13_shards()                                 # nemochonk-1219: 2 = gate + up, 1 = a single first matrix
    w = (sh + 1) * hidden * inter * b // 8
    sb = 1 if d.number == "fp4-e2m1" else 2
    n_groups = lambda k: 1 if d.group_size < 0 else k // int(d.group_size)  # noqa: E731
    s = (n_groups(hidden) * sh * inter + n_groups(inter) * hidden) * sb
    z = (n_groups(hidden) * sh * inter + n_groups(inter) * hidden) * b // 8 if d.number == "int-zp" else 0
    a = (hidden * act_active(d, hidden) + inter * act_active(d, inter)) * 4 * 2
    return int(w + s + z + a)

