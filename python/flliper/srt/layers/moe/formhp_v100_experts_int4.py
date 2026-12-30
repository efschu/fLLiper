# SPDX-License-Identifier: Apache-2.0
"""formhp_v100_experts_int4 -- int4 group-quantised routed experts (compressed-tensors pack-quantized / AWQ GEMM / GPTQ) on a Tesla V100
(sm_70), computed from the checkpoint's own codes, group scales and zero points (formhp-v100-formats-1107).

STANDALONE like ``formhp_v100_experts.py`` (the V100 peer runs under ``nvv`` where flliper cannot be imported): torch, safetensors, and the
1Cat-vLLM extension ``_moe_C.abi3.so`` (Apache-2.0; vLLM's ``moe_wna16_gemm`` CUDA kernel, 15 sm_70 cubins measured 07.11. with cuobjdump).

Nothing is requantised: the arena holds
the checkpoint's 4-bit codes as an LSB-first nibble stream per row (the byte layout of the host's canonical record), the group scales and
the zero points; the kernel computes ``(code - zero) * scale`` per value. The 1Cat TurboMind ``uint4_sm70_prepare`` is NOT used: it stores
``fp16(-scale x zero)``, a rounded product (measured 06.11., v100_generic_probe.py P1). The only value change is the scale dtype for the
fp16-only V100: bf16 / fp32 scales -> fp16, checked EXACT per value at load (cyankiwi AWQ bf16 scales: 235 929 600 / 235 929 600 exact,
v100_generic_probe.py P2); a scale fp16 cannot hold is refused by name (never rounded).

Arena (per layer, ``cap`` local slots): ``q`` uint8 [cap, N, K/2] | ``s`` fp16 [cap, N, K/g] | ``z`` uint8 [cap, N/2, K/g] (two zero points per
byte, even n low) for gate+up (N = 2I, K = H) and down (N = H, K = I). A symmetric checkpoint (no zero points) gets the explicit constant
zero point 2^(bits-1) = 8 so the kernel path is one (the zero-point tensor costs 0.2-0.8 % of the codes).

Activation precision: fp16 only (a SWITCH like on every card, formhp_v100_forms ``FLLIPER_FORMHP_ACT_PRECISION``; the V100 has no bf16, the
wna16 kernel's other dtype). Large calls (T > ``DECODE_KERNEL_MAX_TOKENS``, the prefill windows of V100 seats that carry prefill) dequantise one
expert at a time to fp16 ((code - zero) x scale, one fp16 rounding like the kernel) and run fp16 GEMMs with fp32 accumulation
over the expert's sorted token slice (eager, one host sync per layer).

Fremdprojekte: vLLM ``moe_wna16_gemm`` (Apache-2.0) via 1Cat-vLLM ``_moe_C``; compressed-tensors ``pack_to_int32`` / AutoAWQ GEMM / AutoGPTQ
pack conventions (semantics only, the nibble orders are those the host's expfmt loaders read: loaders/awq.py, gptq_family.py).

Semantics = ``V100ExpertsGrouped`` surface (partial / partial_bf16 / decode_into / work_for / holds / g2l / li / experts / cap / plan /
load_report) + ``write_slot`` / ``read_slot`` for the swap ingest.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple


def _norm_spare(spare: Any) -> Any:
    """formhp-z2r4-1116: ``spare`` = free local slots per layer beyond its experts -- an int (the same on every layer) or a ``{layer: n}`` mapping (the layer-wise peer headroom: each layer's bought
    slots less ITS OWN experts, not less the fullest layer's)."""
    if isinstance(spare, Mapping):
        return {int(k): max(0, int(v)) for k, v in spare.items()}
    return max(0, int(spare))


def _sp(spare: Any, L: int) -> int:
    """the spare of layer ``L`` (see :func:`_norm_spare`; a layer a mapping does not name has none)."""
    return int(spare.get(int(L), 0)) if isinstance(spare, Mapping) else int(spare)


def _spare_text(spare: Any) -> str:
    if isinstance(spare, Mapping):
        v = [int(x) for x in spare.values()] or [0]
        return f"layer-wise {min(v)}..{max(v)}, {sum(v)} in all"
    return str(int(spare))

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
from flliper.srt import formhp_v100_home  # noqa: E402
from flliper.srt.layers.moe.formhp_v100_forms import MemberCalls  # noqa: E402
from flliper.srt.formhp_vram_haus import PLAN_FREE_MIB  # noqa: E402,F401 -- THE planning corridor (warn below, never refuse because of it): the main distributor's one definition (einecode S2 L1)

DEFAULT_SO_DIR = formhp_v100_home.onecat_dir()
#: T above this takes the dequantise-and-GEMM path (the wna16 CUDA kernel is a small-batch kernel: vLLM's own gate is tokens x top_k / experts <= 6)
DECODE_KERNEL_MAX_TOKENS = 64
AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)  # AutoAWQ GEMM: nibble i of a word holds column 8m + AWQ_ORDER[i]
PROJ = ("gate_proj", "up_proj", "down_proj")


def _local_slots(g2l_row, ids):
    """Local slot of every routed id (flat int64 view of ``ids``), -1 = foreign. v100-g2l-neg-1109: an id < 0 (adaptive-K masked verify rows arrive as
    -1) is FOREIGN: ``index_select`` raises on a negative index (CPU IndexError, CUDA device assert), so the mask comes before the index."""
    i = ids.reshape(-1).long()
    return torch.where(i >= 0, g2l_row.index_select(0, i.clamp(min=0)), -1)


class V100ExpertsError(RuntimeError):
    pass


def _sibling(name: str):
    """A sibling module of the tree, the normal import (ONE module object per process; einecode S2: was a load by file path)."""
    return importlib.import_module("flliper.srt.layers.moe." + name)


def load_forms():
    return _sibling("formhp_v100_forms")


#: largest T of a decode work (a captured decode bucket): ONE source, formhp_rows.DOOR_ADAPTER_MAX_ROWS (formhp-v100bs32-1109; was a literal 64 here)
DECODE_WORK_MAX_TOKENS = load_forms().decode_rows_cap()


def load_vmm():
    """formhp_arena_vmm (the big fields on a fixed VMM reservation, v100lend-peer-1110): the host's own instance, else the sibling file by path."""
    m = sys.modules.get("flliper.srt.layers.moe.formhp_arena_vmm")   # the host's own instance; never an import (python -I peers)
    return m if m is not None else _sibling("formhp_arena_vmm")


def load_route():
    """formhp_v100_route (torch + triton: routing / swiglu / combine in a fixed small number of starts, formhp-v100-launches-1107)."""
    return _sibling("formhp_v100_route")


# ------------------------------------------------------------------------------------------------------------------------------------
# checkpoint conventions -> (codes stream [N, K/2] uint8, scales [N, K/g], zeros [N, K/g] uint8 | None)   (pure torch, CPU)
# ------------------------------------------------------------------------------------------------------------------------------------
def unpack_int32_cols(packed: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """int32 [A, B/pf] packed along dim 1 (value j at bits [j*bits, ...) of its word) -> uint8 [A, B]."""
    pf = 32 // bits
    sh = torch.arange(pf, dtype=torch.int32) * bits
    out = (packed.to(torch.int32).unsqueeze(-1) >> sh) & ((1 << bits) - 1)
    return out.reshape(packed.shape[0], -1).to(torch.uint8)


def unpack_int32_rows(packed: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """int32 [A/pf, B] packed along dim 0 -> uint8 [A, B]."""
    return unpack_int32_cols(packed.t().contiguous(), bits).t().contiguous()


def pack_stream4(codes: torch.Tensor) -> torch.Tensor:
    """uint8 codes [N, K] (< 16) -> uint8 [N, K/2], value 2m at the low nibble of byte m (the canonical record's bitstream, wna16's qweight)."""
    n, k = codes.shape
    if k % 2:
        raise V100ExpertsError(f"int4 row of {k} values is not whole bytes")
    c = codes.to(torch.uint8) & 15
    return (c[:, 0::2] | (c[:, 1::2] << 4)).contiguous()


def unpack_stream4(stream: torch.Tensor) -> torch.Tensor:
    s = stream.to(torch.uint8)
    return torch.stack([s & 15, s >> 4], -1).reshape(s.shape[0], -1)


def pack_zeros(zeros_nk: torch.Tensor) -> torch.Tensor:
    """uint8 zero points [N, K/g] -> uint8 [N/2, K/g]: two n per byte, even n at the low nibble (moe_wna16's qzeros)."""
    n = zeros_nk.shape[0]
    if n % 2:
        raise V100ExpertsError(f"int4 zero points of {n} output rows are not whole bytes")
    z = zeros_nk.to(torch.uint8) & 15
    return (z[0::2] | (z[1::2] << 4)).contiguous()


def _awq_unpack(packed: torch.Tensor) -> torch.Tensor:
    seq = unpack_int32_cols(packed, 4)
    a, n = seq.shape
    inv = torch.empty(8, dtype=torch.int64)
    inv[torch.tensor(AWQ_ORDER)] = torch.arange(8)
    return seq.reshape(a, n // 8, 8)[:, :, inv].reshape(a, n).contiguous()


def canonical_ct(r: Mapping[str, torch.Tensor], name: str = "") -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """compressed-tensors pack-quantized 4 bit: ``weight_packed`` int32 [N, K/8] (unsigned q + 8 along K), ``weight_scale`` [N, K/g],
    ``weight_zero_point`` int32 [N/8, K/g] packed along N (asymmetric) or absent (symmetric: zero point 8)."""
    wp = r["weight_packed"]
    if wp.dtype != torch.int32:
        raise V100ExpertsError(f"{name}: weight_packed is {wp.dtype}, expected int32 (compressed-tensors pack-quantized)")
    codes = unpack_int32_cols(wp, 4)
    n = int(codes.shape[0])
    sc = r["weight_scale"]
    if sc.dim() == 1:
        sc = sc.unsqueeze(1)
    zp = r.get("weight_zero_point")
    zeros = None
    if zp is not None:
        if zp.dtype == torch.int32:
            zeros = unpack_int32_rows(zp, 4)[:n]
        elif zp.dtype == torch.int8:
            zeros = (zp.to(torch.int16) + 8).to(torch.uint8)
        else:
            raise V100ExpertsError(f"{name}: weight_zero_point {zp.dtype} is neither packed int32 nor int8")
    return pack_stream4(codes), sc.contiguous(), None if zeros is None else zeros.contiguous()


def canonical_awq(r: Mapping[str, torch.Tensor], name: str = "") -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """AutoAWQ GEMM: ``qweight`` int32 [K, N/8] -> codes [N, K]; ``qzeros`` [K/g, N/8] -> zeros [N, K/g]; ``scales`` [K/g, N] -> [N, K/g]."""
    qw, qz, sc = r["qweight"], r["qzeros"], r["scales"]
    if qw.dtype != torch.int32 or qz.dtype != torch.int32:
        raise V100ExpertsError(f"{name}: qweight / qzeros must be int32 (AutoAWQ GEMM)")
    return pack_stream4(_awq_unpack(qw).t().contiguous()), sc.t().contiguous(), _awq_unpack(qz).t().contiguous()


def canonical_gptq(r: Mapping[str, torch.Tensor], name: str = "", v2: bool = False) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """AutoGPTQ / GPTQModel 4 bit without act_order: ``qweight`` int32 [K/8, N] packed along K, ``qzeros`` int32 [K/g, N/8] packed along N
    (v1 stores zeros MINUS ONE), ``scales`` [K/g, N], ``g_idx`` must be the trivial i // g (act_order is refused by name)."""
    qw, sc = r["qweight"], r["scales"]
    if qw.dtype != torch.int32 or qw.dim() != 2:
        raise V100ExpertsError(f"{name}: qweight {qw.dtype} {tuple(qw.shape)} is not int32 [K/8, N]")
    k = int(qw.shape[0]) * 8
    codes = unpack_int32_rows(qw, 4).t().contiguous()  # [N, K]
    g = k // int(sc.shape[0])
    gi = r.get("g_idx")
    if gi is not None and not torch.equal(gi.to(torch.int64).reshape(-1), torch.arange(gi.numel(), dtype=torch.int64) // g):
        raise V100ExpertsError(f"{name}: g_idx is not trivial (desc_act / act_order): no int4 provider computes it on the V100")
    qz = r.get("qzeros")
    zeros = None
    if qz is not None:
        z = unpack_int32_cols(qz, 4)  # [K/g, N]
        z = z.to(torch.int16) + (0 if v2 else 1)
        zeros = (z & 15).to(torch.uint8).t().contiguous()
    return pack_stream4(codes), sc.t().contiguous(), zeros


def scales_to_fp16(sc: torch.Tensor, where: str) -> torch.Tensor:
    """Scales as fp16 for the fp16-only card: EXACT or refused (a scale outside fp16 range / with more significant bits than 11)."""
    if sc.dtype == torch.float16:
        return sc.contiguous()
    h = sc.to(torch.float16)
    back = h.to(sc.dtype)
    bad = (back != sc) | ~torch.isfinite(h)
    if bool(bad.any()):
        i = int(torch.nonzero(bad.reshape(-1))[0])
        raise V100ExpertsError(f"{where}: {int(bad.sum())} {sc.dtype} scale(s) are not exactly representable in fp16 (first: "
                               f"{float(sc.reshape(-1)[i])!r}); the V100 has no bf16 and never rounds a checkpoint scale")
    return h.contiguous()


# ------------------------------------------------------------------------------------------------------------------------------------
# checkpoint reading (safetensors, names of the host's loaders)
# ------------------------------------------------------------------------------------------------------------------------------------
_WEIGHT_MAPS: Dict[str, dict] = {}
EXPERT_PREFIXES = ("model.language_model.layers.{L}.mlp.experts.{e}.", "model.layers.{L}.mlp.experts.{e}.",
                   "language_model.model.layers.{L}.mlp.experts.{e}.")
CONVENTIONS = (("ct", "weight_packed", ("weight_packed", "weight_scale", "weight_zero_point")),
               ("awq", "qweight", ("qweight", "qzeros", "scales")),
               ("gptq", "qweight", ("qweight", "qzeros", "scales", "g_idx")))


def checkpoint_weight_map(ckpt: str) -> dict:
    wm = _WEIGHT_MAPS.get(ckpt)
    if wm is None:
        with open(os.path.join(ckpt, "model.safetensors.index.json")) as f:
            wm = json.load(f)["weight_map"]
        _WEIGHT_MAPS.clear()
        _WEIGHT_MAPS[ckpt] = wm
    return wm


def detect_convention(ckpt: str) -> str:
    """ct | awq | gptq: from the config's quant_method / the tensor names of a routed expert (the index is the truth)."""
    wm = checkpoint_weight_map(ckpt)
    for cand in EXPERT_PREFIXES:
        for L in range(0, 8):
            p = cand.format(L=L, e=0) + "gate_proj."
            if p + "weight_packed" in wm:
                return "ct"
            if p + "qweight" in wm:
                try:
                    q = json.load(open(os.path.join(ckpt, "config.json"))).get("quantization_config") or {}
                except (OSError, ValueError):
                    q = {}
                return "awq" if str(q.get("quant_method", "")).lower() == "awq" else "gptq"
    raise V100ExpertsError(f"{ckpt}: no int4 routed-expert tensors (weight_packed / qweight) under {EXPERT_PREFIXES}")


def load_expert_projection(ckpt: str, convention: str, layer: int, experts: Sequence[int], v2: bool = False
                           ) -> Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]]:
    """{e: {proj: (stream [N, K/2], scales [N, K/g], zeros [N, K/g] | None)}} for ``experts`` of ``layer`` (CPU, canonical record values)."""
    from safetensors import safe_open

    wm = checkpoint_weight_map(ckpt)
    names = {c[0]: c[2] for c in CONVENTIONS}[convention]
    marker = {c[0]: c[1] for c in CONVENTIONS}[convention]
    want: Dict[str, list] = {}
    for e in experts:
        pre = next((c.format(L=int(layer), e=int(e)) for c in EXPERT_PREFIXES if c.format(L=int(layer), e=int(e)) + f"gate_proj.{marker}" in wm), None)
        if pre is None:
            raise V100ExpertsError(f"layer {layer} expert {e}: no gate_proj.{marker} under {EXPERT_PREFIXES}")
        for p in PROJ:
            for s in names:
                k = f"{pre}{p}.{s}"
                if k in wm:
                    want.setdefault(wm[k], []).append((e, p, s, k))
    got: Dict[int, Dict[str, Dict[str, torch.Tensor]]] = {e: {p: {} for p in PROJ} for e in experts}
    for fn, items in want.items():
        with safe_open(os.path.join(ckpt, fn), framework="pt") as f:
            for e, p, s, k in items:
                got[e][p][s] = f.get_tensor(k)
    out = {}
    for e in experts:
        out[e] = {}
        for p in PROJ:
            r = got[e][p]
            nm = f"layer {layer} expert {e} {p}"
            out[e][p] = canonical_ct(r, nm) if convention == "ct" else canonical_awq(r, nm) if convention == "awq" else canonical_gptq(r, nm, v2)
    return out


def int4_params(ckpt: str) -> Tuple[int, bool]:
    """(group_size, gptq v2) from the config (default g128)."""
    forms = load_forms()
    gs, _zp = forms.int4_group_size(ckpt)
    try:
        q = json.load(open(os.path.join(ckpt, "config.json"))).get("quantization_config") or {}
    except (OSError, ValueError):
        q = {}
    return gs, "v2" in str(q.get("checkpoint_format", "")).lower()


# ------------------------------------------------------------------------------------------------------------------------------------
class Wna16Ops:
    """vLLM's ``moe_wna16_gemm`` as 1Cat-vLLM ships it for sm_70 (``torch.ops._moe_C``)."""

    name = "1cat-moe_wna16"
    needs_sm70 = True

    def __init__(self, so_dir: str = DEFAULT_SO_DIR):
        try:   # formhp-einecode LA12d
            from flliper.srt.layers.moe.formhp_v100_extload import load_ext_library
        except ImportError:   # a lean hull without the package (python -I peer): the plain load, as before
            def load_ext_library(path, namespace=None):
                torch.ops.load_library(path)

        load_ext_library(os.path.join(so_dir, "_moe_C.abi3.so"), "_moe_C")
        if not hasattr(torch.ops._moe_C, "moe_wna16_gemm"):
            raise V100ExpertsError(f"1Cat extension in {so_dir}: _moe_C lacks moe_wna16_gemm")

    def gemm(self, a: torch.Tensor, out: torch.Tensor, q: torch.Tensor, s: torch.Tensor, z: torch.Tensor, sorted_ids: torch.Tensor,
             expert_ids: torch.Tensor, ntpp: torch.Tensor, top_k: int, bm: int, bn: int, bk: int) -> None:
        torch.ops._moe_C.moe_wna16_gemm(a, out, q, s, z, None, sorted_ids, expert_ids, ntpp, int(top_k), int(bm), int(bn), int(bk), 4)


def block_config(k: int, n: int, group: int) -> Tuple[int, int]:
    """(BLOCK_SIZE_N, BLOCK_SIZE_K) of the CUDA kernel: vLLM's defaults (128 / 128) reduced to divisors of N and K; the K block is a multiple of the
    kernel group (32 / 64 / 128), so it never straddles a scale group."""
    bn = next((b for b in (128, 64, 32) if n % b == 0), None)
    bk = next((b for b in (128, 64, 32) if k % b == 0 and b % group == 0), None)
    if bn is None or bk is None:
        raise V100ExpertsError(f"wna16 kernel: no block config for N={n} K={k} group={group}")
    return bn, bk


def route_blocks(local: torch.Tensor, valid: torch.Tensor, cap: int, bm: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The kernel's routing arrays for flat lanes (T*K) with local expert ids ``local`` (valid mask ``valid``): sorted_token_ids (lane ids grouped
    by expert, each group padded to a multiple of ``bm`` with the sentinel R), expert_ids per block (-1 = unused block), num_tokens_post_pad [1].
    All static shapes, device tensors, no host sync: capturable in a CUDA graph. (vLLM's moe_align_block_size does the same; it is written out
    so the dead-lane semantics (id -1 = not on this card) do not depend on its expert_map flags.)"""
    R = int(local.numel())
    dev = local.device
    key = torch.where(valid, local.long(), torch.full_like(local.long(), cap))
    skey, sidx = torch.sort(key, stable=True)
    offs = torch.searchsorted(skey, torch.arange(cap + 2, device=dev))            # [cap+2]: bucket starts, bucket cap = dead lanes
    counts = (offs[1:cap + 1] - offs[:cap])                                        # [cap]
    pc = ((counts + bm - 1) // bm) * bm
    pend = torch.cumsum(pc, 0)
    pstart = pend - pc
    max_pad = R + cap * (bm - 1)
    max_pad = ((max_pad + bm - 1) // bm) * bm
    rank = torch.arange(R, device=dev) - offs[skey.clamp(max=cap)]
    live = skey < cap
    pos = torch.where(live, pstart[skey.clamp(max=cap - 1)] + rank, torch.full_like(rank, max_pad))
    sorted_ids = torch.full((max_pad + 1,), R, dtype=torch.int32, device=dev)
    sorted_ids[pos] = sidx.to(torch.int32)
    nblk = max_pad // bm
    bstart = torch.arange(nblk, device=dev) * bm
    eid = torch.searchsorted(pend, bstart, right=True)
    eid = torch.where(bstart < pend[-1], eid.to(torch.int32), torch.full_like(eid, -1, dtype=torch.int32))
    return sorted_ids[:max_pad].contiguous(), eid.to(torch.int32), pend[-1:].to(torch.int32)


def kernel_group(group_ck: int, H: int, I: int) -> int:
    """The scale group the wna16 CUDA kernel computes with (32 / 64 / 128) for a checkpoint of shipped group ``group_ck`` (-1 = per output channel).
    A coarser shipped group (per channel, 256, 512 ...) is served by REPLICATING its scale (and zero point) over 128-value groups -- an exact
    re-layout, no value changes, exported back as shipped; a finer one (16) has no kernel."""
    if group_ck in (32, 64, 128):
        if H % group_ck or I % group_ck:
            raise V100ExpertsError(f"int4 geometry hidden {H} inter {I} is not a whole number of g{group_ck} groups")
        return group_ck
    if group_ck < 0 or group_ck % 128 == 0:
        if H % 128 or I % 128:
            raise V100ExpertsError(f"int4 {'per-channel' if group_ck < 0 else 'g%d' % group_ck} scales are served over 128-value groups: hidden {H} and "
                                   f"inter {I} must be multiples of 128")
        if group_ck > 0 and (H % group_ck or I % group_ck):
            raise V100ExpertsError(f"int4 geometry hidden {H} inter {I} is not a whole number of g{group_ck} groups")
        return 128
    raise V100ExpertsError(f"int4 group size {group_ck}: the wna16 CUDA kernel computes group 32 / 64 / 128 (and coarser ones by replication), not {group_ck}")


def vram_plan(caps: Mapping[int, int], H: int, I: int, K: int, group: int, prefill_slab_tokens: int, n_experts: int) -> Dict[str, int]:
    """``group`` = the KERNEL group (the arena holds scales / zero points per kernel group)."""
    slot = (2 * I * H // 2 + H * I // 2) + (2 * I * (H // group) + H * (I // group)) * 2 + (I * (H // group) + H // 2 * (I // group))
    slots = sum(int(c) for c in caps.values())
    S = int(prefill_slab_tokens)
    R = S * K
    slab = S * H * 2 + R * 2 * I * 2 + R * I * 2 + R * H * 2 + S * H * 4 + 2 * (2 * I * H * 2)  # + one dequantised expert (gate+up) fp16
    tables = len(caps) * n_experts * 4
    return dict(slots=slots, slot_bytes=slot, arena=slots * slot, prefill=slab, decode=0, tables=tables, total=slots * slot + slab + tables)


class Int4Work:
    def __init__(self, T: int, H: int, dev):
        if not 1 <= T <= DECODE_WORK_MAX_TOKENS:
            raise V100ExpertsError(f"Int4Work: T={T} outside 1..{DECODE_WORK_MAX_TOKENS}")
        self.T = T
        self.out = torch.zeros(T, H, dtype=torch.float32, device=dev)


class V100ExpertsInt4(MemberCalls):
    form = "raw"
    fmt = "int4"
    pieces_off = f"a prompt of more than {DECODE_KERNEL_MAX_TOKENS} rows is computed expert by expert, each asked of the card first (int4 experts on a V100): nothing a recording could hold"

    def __init__(self, ckpt: str, assignment: Mapping[int, Sequence[int]], device, *, selection=None, prefill_slab_tokens: int = 2048,
                 so_dir: str = DEFAULT_SO_DIR, log: Optional[Callable[[str], None]] = print, negative_control: bool = True,
                 spare: Any = 0, interleaved: bool = False, ops: Any = None, spare_booked: Any = None):
        F = load_forms()
        self.F = F
        if selection is None:
            selection = F.select_for_checkpoint(ckpt)
        if selection.format != "int4":
            raise V100ExpertsError(f"V100ExpertsInt4 computes int4; got {selection.on_line()}")
        if interleaved:
            raise V100ExpertsError("int4 experts: interleaved W13 is an NVFP4 fast-form option only")
        self.selection, self.act = selection, selection.act
        self.log = log or (lambda s: None)
        g = self.geom = selection.geometry
        self.H, self.I, self.E, self.K = int(g.hidden), int(g.inter), int(g.n_experts), int(g.top_k)
        self.group_ck, self.v2 = int4_params(ckpt)          # as shipped (-1 = per channel)
        self.group = kernel_group(self.group_ck, self.H, self.I)   # as computed (32 / 64 / 128)
        if self.H % 2 or self.I % 2:
            raise V100ExpertsError(f"int4 geometry hidden {self.H} inter {self.I}: rows must be whole bytes")
        self.conv = detect_convention(ckpt)
        self.ops = ops if ops is not None else Wna16Ops(so_dir)
        self.dev = dev = torch.device(device)
        self.card = str(dev)
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
            p = torch.cuda.get_device_properties(dev)
            if getattr(self.ops, "needs_sm70", True) and (p.major, p.minor) != (7, 0):
                raise V100ExpertsError(f"{dev} is {p.name} cc{p.major}.{p.minor}; these kernels are sm_70 only")
            self.card = p.name
        self.ckpt, self.slab, self.spare = ckpt, int(prefill_slab_tokens), _norm_spare(spare)
        self.layers = sorted(int(L) for L in assignment)
        self.experts: Dict[int, List[int]] = {}
        for L in self.layers:
            ex = [int(e) for e in assignment[L]]
            if len(set(ex)) != len(ex) or any(not 0 <= e < self.E for e in ex):
                raise V100ExpertsError(f"layer {L}: expert ids must be distinct in [0, {self.E})")
            if len(ex) > selection.max_experts_per_layer:
                raise V100ExpertsError(f"layer {L}: {len(ex)} experts > {selection.max_experts_per_layer} ({selection.on_line()})")
            self.experts[L] = ex
        self.li = {L: i for i, L in enumerate(self.layers)}
        self.cap = {L: min(self.E, len(self.experts[L]) + _sp(self.spare, L)) for L in self.layers}
        # (``spare_booked`` = the free rows the start pays for; the others have an address and get their memory with an expert)
        paid = self.cap if spare_booked is None else {L: min(self.E, len(self.experts[L]) + _sp(_norm_spare(spare_booked), L)) for L in self.layers}
        plan = vram_plan(paid, self.H, self.I, self.K, self.group, self.slab, self.E)
        if dev.type == "cuda":
            free, _t = torch.cuda.mem_get_info(dev)
            margin = (free - plan["total"]) >> 20
            self.log(f"[v100x] VRAM plan {dev} ({self.card}) INT4 g{self.group_ck if self.group_ck > 0 else 'channel'}{'' if self.group == self.group_ck else f' (kernel g{self.group})'} ({self.conv}) H{self.H} I{self.I} E{self.E} top{self.K}: arena "
                     f"{plan['slots']} slots x {plan['slot_bytes']} B = {plan['arena'] >> 20} MiB, slab {self.slab} tok = {plan['prefill'] >> 20} MiB "
                     f"-> total {plan['total'] >> 20} MiB of {free >> 20} MiB free: margin {margin} MiB")
            if plan["total"] > free:
                raise V100ExpertsError(f"{dev}: the int4 plan needs {plan['total'] >> 20} MiB, only {free >> 20} MiB free")
            if margin < PLAN_FREE_MIB:
                self.log(f"[v100x] WARNING margin {margin} MiB < planning target {PLAN_FREE_MIB} MiB (soft line, continuing)")
        self.plan = plan
        H, I, G = self.H, self.I, self.group
        n = {L: max(1, self.cap[L]) for L in self.layers}
        # v100lend-peer-1110 (contract v2, variant b): every field is ONE fixed VMM region, the layers back to back (zero points start at 0x88 as before); an episode un-maps
        # the lent tails, no address moves. No VMM here: the old plain allocation, ``vmm_why`` names it, the Join says geometry.backend=none.
        self.vmm, _vt, self.vmm_why = (None, None, "cpu device") if dev.type != "cuda" else load_vmm().alloc_layer_fields(
            dev, {"q13": ((2 * I, H // 2), torch.uint8, 0), "s13": ((2 * I, H // G), torch.float16, 0), "z13": ((I, H // G), torch.uint8, 0x88),
                  "q2": ((H, I // 2), torch.uint8, 0), "s2": ((H, I // G), torch.float16, 0), "z2": ((H // 2, I // G), torch.uint8, 0x88)}, n, self.layers, self.log)
        if self.vmm is not None:
            self.q13, self.s13, self.z13, self.q2, self.s2, self.z2 = (_vt[k] for k in ("q13", "s13", "z13", "q2", "s2", "z2"))
        else:
            self.q13 = {L: torch.zeros(n[L], 2 * I, H // 2, dtype=torch.uint8, device=dev) for L in self.layers}
            self.s13 = {L: torch.zeros(n[L], 2 * I, H // G, dtype=torch.float16, device=dev) for L in self.layers}
            self.z13 = {L: torch.full((n[L], I, H // G), 0x88, dtype=torch.uint8, device=dev) for L in self.layers}
            self.q2 = {L: torch.zeros(n[L], H, I // 2, dtype=torch.uint8, device=dev) for L in self.layers}
            self.s2 = {L: torch.zeros(n[L], H, I // G, dtype=torch.float16, device=dev) for L in self.layers}
            self.z2 = {L: torch.full((n[L], H // 2, I // G), 0x88, dtype=torch.uint8, device=dev) for L in self.layers}
        self.g2l = torch.full((len(self.layers), self.E), -1, dtype=torch.int32, device=dev)
        for L in self.layers:
            if self.experts[L]:
                self.g2l[self.li[L], torch.tensor(self.experts[L], device=dev)] = torch.arange(len(self.experts[L]), dtype=torch.int32, device=dev)
        self.cfg13 = block_config(H, 2 * I, G)
        self.cfg2 = block_config(I, H, G)
        self.work: Dict[int, Int4Work] = {}
        self.load_report: Dict[int, dict] = {}
        t_all = time.time()
        for L in self.layers:
            self._load_layer(L)
            self.log(f"[v100x] layer {L:2d}: {len(self.experts[L])} experts (int4 g{G}, {self.conv}), checks {self.load_report[L]}")
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        self.load_s = time.time() - t_all
        self.log(f"[v100x] loaded {len(self.layers)} layers (int4) in {self.load_s:.1f}s"
                 + (f"; allocated {torch.cuda.memory_allocated(dev) >> 20} MiB, free {torch.cuda.mem_get_info(dev)[0] >> 20} MiB"
                    if dev.type == "cuda" else ""))
        self.log(selection.on_line("peer-lib", device=str(dev), experts_loaded=sum(len(v) for v in self.experts.values()), ops=self.ops.name))

        # formhp-v100-launches-1107: the route check (verify: Triton JIT + kernels on the card) and the scratch happen NOW, at load, never between two rounds
        if self._route_mod() is not None and hasattr(self, "_route_work"):
            self._route_work()
    # ------------------------------------------------------------------------------------------------ slots
    def _vmm_tensors(self) -> Dict[str, Dict[int, torch.Tensor]]:
        return {"q13": self.q13, "s13": self.s13, "z13": self.z13, "q2": self.q2, "s2": self.s2, "z2": self.z2}

    # -- v3 (S5b): memory follows the occupant (formhp_arena_vmm.ChunkLedger). No-ops while the arena is not on demand-committed VMM.
    def claim_slot(self, L: int, slot: int) -> int:
        vm = getattr(self, "vmm", None)
        if vm is None or not getattr(vm, "demand", False):
            return 0
        return load_vmm().claim_slot(vm, self.field_rows(L), int(slot), layer=int(L))

    def release_slots(self, L: int, slots: Sequence[int], fence: Any = None) -> int:
        vm = getattr(self, "vmm", None)
        if vm is None or not getattr(vm, "demand", False):
            return 0
        return load_vmm().release_slots(vm, self.field_rows(L), [int(s) for s in slots], fence, layer=int(L))

    def release_slot(self, L: int, slot: int) -> int:
        vm = getattr(self, "vmm", None)
        if vm is None or not getattr(vm, "demand", False):
            return 0
        return load_vmm().release_slot(vm, self.field_rows(L), int(slot), layer=int(L))

    def field_rows(self, L: int) -> Optional[Dict[str, Tuple[int, int, int]]]:
        """v100lend-peer-1110: {field: (ptr of the layer's first slot, bytes of ONE expert, cap)}; None = plain torch memory (nothing to lend)."""
        return None if getattr(self, "vmm", None) is None else load_vmm().layer_form_rows(self._vmm_tensors(), L, self.cap[L])

    def vmm_geometry(self) -> dict:
        return load_vmm().layer_form_geometry(getattr(self, "vmm", None), getattr(self, "vmm_why", "not built"),
                                               {} if getattr(self, "vmm", None) is None else self._vmm_tensors(), self.layers, self.cap)

    def slot(self, L: int, l: int) -> int:
        if not 0 <= int(l) < self.cap[L]:
            raise V100ExpertsError(f"layer {L}: local slot {l} outside 0..{self.cap[L] - 1}")
        return int(l)

    def ncol_ck(self, k: int) -> int:
        """Scale columns per row AS SHIPPED for a projection of K inputs (per channel: 1)."""
        return 1 if self.group_ck < 0 else k // self.group_ck

    def rep(self, k: int) -> int:
        """Replication of a shipped scale column over kernel groups (1 for g32 / 64 / 128)."""
        return (k // self.group) // self.ncol_ck(k)

    def check_proj(self, where: str, proj: Mapping[str, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]) -> None:
        H, I = self.H, self.I
        want = {"gate_proj": (I, H), "up_proj": (I, H), "down_proj": (H, I)}
        for p, (n, k) in want.items():
            st, sc, zr = proj[p]
            c = self.ncol_ck(k)
            if st.dtype != torch.uint8 or tuple(st.shape) != (n, k // 2) or tuple(sc.shape) != (n, c) or \
                    (zr is not None and tuple(zr.shape) != (n, c)):
                raise V100ExpertsError(f"{where} {p}: not int4 g{self.group_ck} of this geometry (stream uint8 {(n, k // 2)} / scales {(n, c)}), got "
                                       f"{st.dtype} {tuple(st.shape)} / {tuple(sc.shape)} / {None if zr is None else tuple(zr.shape)}")

    def write_slot(self, L: int, l: int, proj: Mapping[str, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]], where: str = "") -> None:
        """Write one expert (canonical record values per projection: (stream, scales, zeros|None); CPU or card) into local slot ``l``."""
        where = where or f"layer {L} slot {l}"
        self.check_proj(where, proj)
        s = self.slot(L, l)
        dev, I = self.dev, self.I

        def one(p):
            st, sc, zr = proj[p]
            z = torch.full(sc.shape, 8, dtype=torch.uint8) if zr is None else zr.cpu()
            r = self.rep(I if p == "down_proj" else self.H)
            f16 = scales_to_fp16(sc.cpu(), f"{where} {p}")
            if r > 1:    # coarser shipped group: the same scale / zero point over r kernel groups (exact)
                f16, z = f16.repeat_interleave(r, 1), z.repeat_interleave(r, 1)
            return st.to(dev), f16.to(dev), pack_zeros(z).to(dev)

        g, u, d = one("gate_proj"), one("up_proj"), one("down_proj")
        self.q13[L][s, :I].copy_(g[0])
        self.q13[L][s, I:].copy_(u[0])
        self.s13[L][s, :I].copy_(g[1])
        self.s13[L][s, I:].copy_(u[1])
        # gate and up zero points sit in ONE [2I/2, K/g] tensor: I even -> the gate half is whole bytes
        if I % 2:
            raise V100ExpertsError(f"{where}: inter {I} is odd, gate/up zero points cannot share bytes")
        self.z13[L][s, :I // 2].copy_(g[2])
        self.z13[L][s, I // 2:].copy_(u[2])
        self.q2[L][s].copy_(d[0])
        self.s2[L][s].copy_(d[1])
        self.z2[L][s].copy_(d[2])

    def read_record(self, L: int, l: int) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """The slot as the CHECKPOINT ships it (payload / export form): scale and zero-point columns of the shipped group (per channel: 1) -- the
        kernel-group replication of :meth:`read_slot` taken back (every r-th column; the replicas are equal by construction)."""
        rec = self.read_slot(L, l)
        out = {}
        for p, (st, sc, z) in rec.items():
            r = self.rep(self.I if p == "down_proj" else self.H)
            out[p] = (st, sc[:, ::r], z[:, ::r]) if r > 1 else (st, sc, z)
        return out

    def read_slot(self, L: int, l: int) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """The slot's int4 data in the KERNEL form {proj: (stream [N, K/2], scales fp16 [N, K/g_kernel], zeros uint8 [N, K/g_kernel])} (views /
        unpackings of the arena; the zero points are returned for EVERY checkpoint, a symmetric one as the constant 8)."""
        s = self.slot(L, l)
        I = self.I

        def zun(z):
            return torch.stack([z & 15, z >> 4], 1).reshape(-1, z.shape[1])

        z13 = zun(self.z13[L][s])
        return {"gate_proj": (self.q13[L][s, :I], self.s13[L][s, :I], z13[:I]), "up_proj": (self.q13[L][s, I:], self.s13[L][s, I:], z13[I:]),
                "down_proj": (self.q2[L][s], self.s2[L][s], zun(self.z2[L][s]))}

    # ------------------------------------------------------------------------------------------------ load
    def _load_layer(self, L: int) -> None:
        t0 = time.time()
        ex = self.experts[L]
        if ex:
            recs = load_expert_projection(self.ckpt, self.conv, L, ex, self.v2)
            t_read = time.time() - t0
            for l, e in enumerate(ex):
                self.claim_slot(L, l)      # v3: backed when placed
                self.write_slot(L, l, recs[e], where=f"layer {L} expert {e}")
            del recs
        else:
            t_read = 0.0
        self.load_report[L] = dict(codes_ok=True, scales_fp16_exact=True, load_s=round(time.time() - t0, 3), read_s=round(t_read, 3))

    # ------------------------------------------------------------------------------------------------ compute
    def holds(self, L: int) -> Sequence[int]:
        return self.experts[L]

    def work_for(self, T: int) -> Int4Work:
        wk = self.work.get(T)
        if wk is None:
            wk = self.work[T] = Int4Work(T, self.H, self.dev)
        return wk

    def partial(self, layer: int, h: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        T = int(h.shape[0])
        out = torch.zeros(T, self.H, dtype=torch.float32, device=self.dev)
        if T == 0:
            return out
        step = DECODE_KERNEL_MAX_TOKENS if T <= DECODE_KERNEL_MAX_TOKENS else self.slab
        for t0 in range(0, T, step):
            S = min(step, T - t0)
            self._moe(layer, h[t0:t0 + S], topk_ids[t0:t0 + S], topk_w[t0:t0 + S], out[t0:t0 + S])
        return out

    def partial_bf16(self, layer, h, topk_ids, topk_w) -> torch.Tensor:
        return self.partial(layer, h, topk_ids, topk_w).to(torch.bfloat16)

    def decode_into(self, wk: Int4Work, layer: int, h: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        """The decode pass of ``wk.T`` rows into ``wk.out`` -- the graph body: ALWAYS the kernel path (static shapes, no host sync), whatever ``wk.T`` is up to
        ``DECODE_WORK_MAX_TOKENS`` (formhp-v100bs32-1109: 256 rows). ``_moe`` would send T > ``DECODE_KERNEL_MAX_TOKENS`` (64) to ``_moe_dequant`` -- a per-expert
        loop with a host sync, eager and not capturable: that threshold is for ``partial`` (an eager prefill window) only, never for a captured bucket."""
        c = self.cap[layer]
        if c == 0:
            wk.out.zero_()
        else:
            self._moe_kernel(layer, h[:wk.T], topk_ids[:wk.T], topk_w[:wk.T], wk.out)
        return wk.out

    # formhp-v100-launches-1107: routing / SwiGLU / combine in a few Triton starts (formhp_v100_route); the torch chain is only the automatic, named fallback
    def _route_mod(self):
        m = getattr(self, "_rt_mod", False)
        if m is False:
            rt = load_route()
            m = rt if rt.usable(self.dev) else None
            if m is not None:  # checked once per device against the torch chains it replaces; a named fallback, never a dead peer
                lg = getattr(self, "log", None) or (lambda s: None)
                if m.verify(self.dev, lg) is not None:
                    m = None
                else:
                    lg(rt.on_line("int4-wna16", 8, 57))
            self._rt_mod = m
        return m

    def _route_work(self):
        w = getattr(self, "_rt_work", None)
        if w is None:
            w = self._rt_work = self._route_mod().RouteWork(max(DECODE_WORK_MAX_TOKENS * self.K, self._route_mod().ROUTE_MAX_LANES), max(self.cap.values()), self.dev)  # fits() lets up to ROUTE_MAX_LANES lanes in: a prefill slab with 64*K < R <= 1024 too
        return w

    #: starts per layer counted as the host sees them (every wna16 GEMM = 1): route_blocks + cast + zeros + gemm + swiglu + zeros + gemm + combine
    def launch_starts(self, rows: int):
        rt = getattr(self, "_rt_mod", None)   # armed at the end of __init__; reading it never verifies or compiles between two rounds
        return 8 if rt and rt.fits(int(rows) * self.K, max(self.cap.values())) else None

    launch_target_us = "-"

    def launch_ref_us(self, rows: int):
        """The MEASURED us per layer (V100 07.11. 14:52) of the current variant (route kernels / torch chain) at this bucket, None where nothing was measured."""
        rt = getattr(self, "_rt_mod", None)
        v = (rt if rt else load_route()).measured_us("int4-wna16", "route" if rt else "chain", rows)
        return None if v is None else f"{v:g}"

    def _moe(self, L: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        c = self.cap[L]
        if c == 0:
            out.zero_()
            return
        T = int(h.shape[0])
        if T <= DECODE_KERNEL_MAX_TOKENS:
            self._moe_kernel(L, h, ids, w, out)
        else:
            self._moe_dequant(L, h, ids, w, out)

    def _moe_kernel(self, L: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        H, I, K, c = self.H, self.I, self.K, self.cap[L]
        T = int(h.shape[0])
        R = T * K
        RT = self._route_mod()
        if RT is not None and RT.fits(R, c):
            # formhp-v100-launches-1107: route + block layout + weights in ONE start, SwiGLU and combine in one each (was ~45 torch kernels)
            bm = 8 if R <= 8 * c else 16
            sorted_ids, eids, ntpp, weff = RT.route_blocks(ids.reshape(-1).contiguous(), w.float().reshape(-1).contiguous(), self.g2l[self.li[L]], c, bm,
                                                         self._route_work(), self.dev)
            x = h.to(torch.float16).contiguous()
            gu = torch.zeros(R, 2 * I, dtype=torch.float16, device=self.dev)
            self.ops.gemm(x, gu, self.q13[L], self.s13[L], self.z13[L], sorted_ids, eids, ntpp, K, bm, self.cfg13[0], self.cfg13[1])
            inter = RT.swiglu(gu, None, I, n_fixed=R)                   # lane rows: a dead lane's row is zero, so is its SwiGLU
            y = torch.zeros(R, H, dtype=torch.float16, device=self.dev)
            self.ops.gemm(inter, y, self.q2[L], self.s2[L], self.z2[L], sorted_ids, eids, ntpp, 1, bm, self.cfg2[0], self.cfg2[1])
            RT.combine_lanes(y, weff, out, K)
            return
        if RT is not None:
            RT.say_chain(self, R, c)
        local = _local_slots(self.g2l[self.li[L]], ids)
        valid = local >= 0
        bm = 8 if R <= 8 * c else 16
        sorted_ids, eids, ntpp = route_blocks(local.clamp(min=0), valid, c, bm)
        x = h.to(torch.float16).contiguous()
        gu = torch.zeros(R, 2 * I, dtype=torch.float16, device=self.dev)
        self.ops.gemm(x, gu, self.q13[L], self.s13[L], self.z13[L], sorted_ids, eids, ntpp, K, bm, self.cfg13[0], self.cfg13[1])
        inter = (torch.nn.functional.silu(gu[:, :I].float()) * gu[:, I:].float()).to(torch.float16).contiguous()  # fp32 SwiGLU
        y = torch.zeros(R, H, dtype=torch.float16, device=self.dev)
        self.ops.gemm(inter, y, self.q2[L], self.s2[L], self.z2[L], sorted_ids, eids, ntpp, 1, bm, self.cfg2[0], self.cfg2[1])
        wv = torch.where(valid, w.float().reshape(-1), torch.zeros((), dtype=torch.float32, device=w.device)).reshape(T, K)
        out.copy_((y.float().reshape(T, K, H) * wv[..., None]).sum(1))

    def _dequant_expert(self, L: int, s: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """fp16 weights of local slot ``s``: gate [I, H], up [I, H], down [H, I] = (code - zero) * scale: the difference is an exact small integer, the
        product with the fp16 scale is ONE fp16 rounding (compute rounding -- the kernel's own arithmetic, the weights in the arena are the checkpoint's)."""
        G, I = self.group, self.I

        def deq(st, sc, z):
            codes = unpack_stream4(st).to(torch.int16)
            zf = torch.repeat_interleave(z.to(torch.int16), G, dim=1)
            return ((codes - zf).to(torch.float16) * torch.repeat_interleave(sc, G, dim=1))

        rec = self.read_slot(L, s)
        return deq(*rec["gate_proj"]), deq(*rec["up_proj"]), deq(*rec["down_proj"])

    def _moe_dequant(self, L: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        """T > DECODE_KERNEL_MAX_TOKENS (eager): per held expert dequantise to fp16 and GEMM its sorted token slice (fp32 accumulation, fp32 SwiGLU)."""
        H, I, K, c = self.H, self.I, self.K, self.cap[L]
        T = int(h.shape[0])
        local = _local_slots(self.g2l[self.li[L]], ids)
        valid = local >= 0
        key = torch.where(valid, local.long(), torch.full_like(local.long(), c))
        skey, sidx = torch.sort(key, stable=True)
        offs = torch.searchsorted(skey, torch.arange(c + 2, device=self.dev)).cpu().tolist()  # the one host sync of the layer
        x = h.to(torch.float16)
        wflat = w.float().reshape(-1)
        acc = torch.zeros(T, H, dtype=torch.float32, device=self.dev)
        for e in range(c):
            a, b = offs[e], offs[e + 1]
            if b <= a:
                continue
            lanes = sidx[a:b]
            tok = lanes // K
            wg, wu, wd = self._dequant_expert(L, e)
            xe = x.index_select(0, tok)
            g = (xe @ wg.t()).float()
            u = (xe @ wu.t()).float()
            inter = (torch.nn.functional.silu(g) * u).to(torch.float16)
            y = (inter @ wd.t()).float()
            acc.index_add_(0, tok, y * wflat.index_select(0, lanes)[:, None])
        out.copy_(acc)


def make_experts(ckpt: str, assignment: Mapping[int, Sequence[int]], device, *, selection=None, **kw):
    return V100ExpertsInt4(ckpt, assignment, device, selection=selection, **kw)
