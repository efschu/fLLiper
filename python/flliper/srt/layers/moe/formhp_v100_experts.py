"""formhp_v100_experts -- the Form B expert tier of a Tesla V100 (sm_70) partner card over the 1Cat-vLLM NVFP4 kernels.

A module of the one flliper tree (einecode S2): the V100 peer runs in its own process under ``nvv`` (libcuda 580, torch cu128 with sm_70) and imports this
module like every other one (formhp_v100_container/v100_rank.py: stub packages + the lean guard). Dependencies: torch, safetensors, and the 1Cat-vLLM v1.5.2
extension libraries ``_C.abi3.so`` / ``_moe_C.abi3.so`` (Apache-2.0, https://github.com/1CatAI/1Cat-vLLM).

Semantics = ``formhp_worker_forward.TierExpertsFn``: ``partial(layer, h[T,2560], topk_ids_global[T,10], topk_w[T,10])``
returns fp32 ``[T, 2560] = sum_j w[t,j] * expert_{ids[t,j]}(h[t])`` over the lookups THIS card holds; foreign ids are
masked (weight 0, no renormalisation -- the host's router already renormalised over all ten). Expert = SwiGLU,
``silu(x Wg^T) * (x Wu^T) @ Wd^T``, weights as in the checkpoint (ModelOpt NVFP4: e2m1 x e4m3 block scale per 16 x fp32
global per projection).

Precision (weights and scales stay as in the checkpoint):
  * e2m1 nibbles are only repacked (1Cat ``nvfp4_sm70_prepare``); the e4m3 block-scale BYTES of the checkpoint are only
    permuted into 1Cat's scale order (the permutation is measured from ``nvfp4_sm70_prepare`` itself, never assumed) and
    stored as uint8 codes + fp32 globals. No fp16 scale tensor is stored.
  * decode uses the raw-scale ops (code x global rounded to fp16 in the register); prefill expands the codes per call
    into a transient fp16 workspace (``nvfp4_expand_raw_scales_sm70_out``). Both are bit-identical to 1Cat's fp16 scale
    path -- checked PER LAYER at load (``_check_layer``), hard error naming (layer, expert) on any deviation and on any
    e4m3 code the fast reconstruction cannot carry (exponent 0 = zero/subnormal, sign bit, NaN).
  * activations fp16; bf16 -> fp16 of the wire activations is exact for normalised hidden states.

Shape adaptation (1Cat's Qwen3.8 kernels are hard-wired to the TP4 shard: K2560/N320, inter 160, E512, top10):
  * every expert (inter 640) is split into 4 sub-experts of inter 160, slot = local_expert * 4 + shard. The cut lies on
    16-group boundaries: block scales and globals untouched; the sum over the 4 shards is the TP all-reduce.
  * ONE arena for all layers; layer L is the [512, ...] view at slot offset off_L (the ops insist on dim0 == 512). At most
    128 experts per layer; a tail pad makes the last view legal.
  * decode (T <= 16): sub-routes packed into "virtual tokens" of 10 routes sharing one input row (fixed worst case 4 per
    token, valid ones compacted to the front), W13+SwiGLU and W2+weighted-reduce raw ops in chunks of 8 (4 for T=1),
    fp16 virtual partials summed per token in fp32 in a fixed order (deterministic). No host sync, CUDA-graph capturable
    (``DecodeWork`` holds the static buffers for one T).
  * prefill (T > 16): token slabs of at most ``prefill_slab_tokens``; sort of the sub-routes by slot on the card
    (invalid ones last), offsets by searchsorted, grouped TurboMind GEMMs over the 512-slot view, 1Cat ``moe_unpermute``
    (fp32 accumulation, invalid rows skipped via offsets[512]). Buffers sized for the worst case (40 sub-routes per
    token) at construction; no host sync.

W13 layout: plain (gate 160 | up 160) by default. ``interleaved=True`` (32-column gate/up interleave, prefill SwiGLU fused
into the TurboMind epilogue) measured S4a 06.11.: decode bit-identical, prefill mean error +4.6 % (fp16 epilogue
arithmetic vs the fp32 SwiGLU of the plain path), no speed gain once the plain path's SwiGLU became the bounded Triton
kernel -> plain is the default (rule: interleave only if it does not worsen the error).

Not part of this module: the exchange / windows / door (host side), tier tables, placement.
"""
from __future__ import annotations

import contextlib
import importlib
import json
import math
import os
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from flliper.srt.formhp_vram_haus import PLAN_FREE_MIB  # noqa: F401 -- THE planning corridor (warn below, never refuse because of it): the main distributor's one definition (einecode S2 L1)
from flliper.srt.layers.moe.formhp_v100_forms import (  # noqa: F401 -- DECODE_GRAPH_POOL_MIB_AT_64 / decode_work_bytes: formhp_v100_forms' one definition (einecode S2)
    DECODE_GRAPH_POOL_MIB_AT_64,
    FAST_HIDDEN,
    FAST_INTER,
    FAST_SHARD_INTER,
    FAST_TOPK,
    FAST_VIEW,
    MemberCalls,
    decode_work_bytes,
)
from flliper.srt import formhp_rows as _rows
from flliper.srt import formhp_v100_home

# the Qwen3.8 fast form's shape contract is formhp_v100_forms' (FAST_*, einecode S2 C15): hidden, inter, sub-slot view, top-k, shards per expert, shard inter
H, I, E, K = FAST_HIDDEN, FAST_INTER, FAST_VIEW, FAST_TOPK
NSH, IS = FAST_INTER // FAST_SHARD_INTER, FAST_SHARD_INTER
W13_BYTES = H * (2 * IS) // 2
W2_BYTES = IS * H // 2
C13_BYTES = IS * (2 * IS)
C2_BYTES = K * H
SLOT_BYTES = W13_BYTES + W2_BYTES + C13_BYTES + C2_BYTES + 3 * 4
WS_BYTES = (E * IS * (2 * IS) + E * K * H) * 2
MAX_EXPERTS_PER_LAYER = 512 // NSH
DECODE_MAX_TOKENS = 16  # partial(): T <= 16 takes the decode kernels, more the prefill path
DEFAULT_SO_DIR = formhp_v100_home.onecat_dir()

_REQUIRED_C = ("nvfp4_sm70_prepare", "nvfp4_expand_raw_scales_sm70_out", "nvfp4_moe_qpn_raw_w13_swiglu_batch_sm70_out",
               "nvfp4_moe_qpn_raw_w2_reduce_sm70_out", "nvfp4_moe_indexed_dense_stage_sm70_out",
               "nvfp4_moe_indexed_fused_swiglu_sm70_out", "nvfp4_moe_dense_stage_sm70_out", "awq_moe_build_strided_ptrs")


def _local_slots(g2l_row, ids):
    """Local slot of every routed id (flat int64 view of ``ids``), -1 = foreign. v100-g2l-neg-1109: an id < 0 (adaptive-K masked verify rows arrive as
    -1) is FOREIGN: ``index_select`` raises on a negative index (CPU IndexError, CUDA device assert), so the mask comes before the index."""
    i = ids.reshape(-1).long()
    return torch.where(i >= 0, g2l_row.index_select(0, i.clamp(min=0)), -1)


#: v100-1224: > 0 = a pass recorded now runs in four starts although the one start serves its rung (formhp_peer_graph records a round both ways, to measure one against the other in one server)
_ONE_ASIDE = [0]


@contextlib.contextmanager
def one_aside():
    """Inside: every pass runs as before the one start."""
    _ONE_ASIDE[0] += 1
    try:
        yield
    finally:
        _ONE_ASIDE[0] -= 1


class V100ExpertsError(RuntimeError):
    pass


_FORMS: Dict[str, object] = {}
_LAUNCH: Dict[str, object] = {}
_ROUTE: Dict[str, object] = {}


def load_route():
    """formhp_v100_route (torch + triton: routing / SwiGLU / combine of the sort-based forms in a few starts, formhp-v100-launches-1107), the normal import."""
    if "m" in _ROUTE:
        return _ROUTE["m"]
    _ROUTE["m"] = importlib.import_module("flliper.srt.layers.moe.formhp_v100_route")   # the tree's one instance (einecode S2: was a fallback load by file path)
    return _ROUTE["m"]


_VMM: Dict[str, object] = {}


def load_vmm():
    """formhp_arena_vmm (torch + cuda.bindings: the big fields on a fixed VMM reservation, v100lend-peer-1110): the normal module where the host has one in
    ``sys.modules``, else by file path next to this file. Never an import of flliper (python -I peers)."""
    if "m" in _VMM:
        return _VMM["m"]
    import sys

    m = sys.modules.get("flliper.srt.layers.moe.formhp_arena_vmm")   # the host's own instance; never an import (python -I peers)
    if m is None:
        import importlib.util

        name = "formhp_arena_vmm"
        m = sys.modules.get(name)
        if m is None:
            spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py"))
            m = importlib.util.module_from_spec(spec)
            sys.modules[name] = m
            spec.loader.exec_module(m)
    _VMM["m"] = m
    return m


def load_launch():
    """formhp_v100_launch (ctypes + stdlib: the one-start-per-stage kernels, formhp-v100-launches-1107), the normal import."""
    if "m" in _LAUNCH:
        return _LAUNCH["m"]
    _LAUNCH["m"] = importlib.import_module("flliper.srt.layers.moe.formhp_v100_launch")   # the tree's one instance (einecode S2: was a fallback load by file path)
    return _LAUNCH["m"]


def load_forms():
    """formhp_v100_forms (stdlib only), the normal import."""
    if "m" in _FORMS:
        return _FORMS["m"]
    _FORMS["m"] = importlib.import_module("flliper.srt.layers.moe.formhp_v100_forms")   # the tree's one instance (einecode S2: was a fallback load by file path)
    return _FORMS["m"]


#: decode_into / DecodeWork: largest T (a peer's captured decode buckets: 8 seats x 8 draft rows = 64, 32 seats x 8 = 256) -- ONE source with the host's and the peer's
#: MAX_DECODE_BUCKET and the route's lane cap: formhp_rows.DOOR_ADAPTER_MAX_ROWS (formhp-v100bs32-1109; was a literal 64 in four expert modules)
DECODE_WORK_MAX_TOKENS = load_forms().decode_rows_cap()


def load_1cat_ops(so_dir: str = DEFAULT_SO_DIR):
    try:   # formhp-einecode LA12d: never a second TORCH_LIBRARY(_C) in a scheduler process (boot LA12B5c)
        from flliper.srt.layers.moe.formhp_v100_extload import load_ext_library
    except ImportError:   # a lean hull without the package (python -I peer): the plain load, as before
        def load_ext_library(path, namespace=None):
            torch.ops.load_library(path)

    states = [load_ext_library(os.path.join(so_dir, lib), lib.split(".")[0]) for lib in ("_C.abi3.so", "_moe_C.abi3.so")]
    missing = [n for n in _REQUIRED_C if not hasattr(torch.ops._C, n)]
    if not hasattr(torch.ops._moe_C, "moe_unpermute"):
        missing.append("_moe_C::moe_unpermute")
    if missing:
        raise V100ExpertsError(f"1Cat extension in {so_dir} lacks {missing}"
                               + (" (the torch op namespace was already registered in this process by another library, which was therefore NOT loaded again -- it is not the 1Cat build)"
                                  if "namespace-registered" in states else ""))
    return torch.ops._C


_WEIGHT_MAPS: Dict[str, dict] = {}


def checkpoint_weight_map(ckpt: str) -> dict:
    wm = _WEIGHT_MAPS.get(ckpt)
    if wm is None:
        with open(os.path.join(ckpt, "model.safetensors.index.json")) as f:
            wm = json.load(f)["weight_map"]
        _WEIGHT_MAPS.clear()
        _WEIGHT_MAPS[ckpt] = wm
    return wm


#: the checkpoint name prefixes of a routed expert (multimodal Qwen nests under model.language_model; expfmt.expert_base_name's walk)
EXPERT_PREFIXES = ("model.language_model.layers.{L}.mlp.experts.{e}.", "model.layers.{L}.mlp.experts.{e}.",
                   "language_model.model.layers.{L}.mlp.experts.{e}.")


def expert_prefix(wm: Mapping[str, str], layer: int, expert: int, marker: str = "gate_proj.weight") -> str:
    for c in EXPERT_PREFIXES:
        p = c.format(L=int(layer), e=int(expert))
        if p + marker in wm:
            return p
    raise V100ExpertsError(f"layer {layer} expert {expert}: no '<prefix>{marker}' under {[c.format(L=layer, e=expert) for c in EXPERT_PREFIXES]}")


def load_layer_raw(ckpt: str, layer: int, experts: Sequence[int],
                   parts: Sequence[str] = ("weight", "weight_scale", "weight_scale_2")) -> Dict[int, Dict[str, Dict[str, torch.Tensor]]]:
    """Raw ModelOpt tensors (CPU) of ``experts`` of ``layer``: {e: {proj: {part: tensor}}}; each shard file opened once."""
    from safetensors import safe_open

    wm = checkpoint_weight_map(ckpt)
    want: Dict[str, list] = {}
    for e in experts:
        pre = expert_prefix(wm, layer, e, f"gate_proj.{parts[0]}")
        for p in ("gate_proj", "up_proj", "down_proj"):
            for s in parts:
                k = f"{pre}{p}.{s}"
                if k not in wm:
                    raise V100ExpertsError(f"layer {layer} expert {e}: {k} not in the checkpoint index")
                want.setdefault(wm[k], []).append((e, p, s, k))
    out = {e: {p: {} for p in ("gate_proj", "up_proj", "down_proj")} for e in experts}
    for fn, items in want.items():
        with safe_open(os.path.join(ckpt, fn), framework="pt") as f:
            for e, p, s, k in items:
                out[e][p][s] = f.get_tensor(k)
    return out


def _unpack_codes(packed_u8: torch.Tensor) -> torch.Tensor:
    """uint8 [N, K/2] (low nibble = even element) -> uint8 codes [K, N] (1Cat ``unpack_mxfp4_weight``)."""
    return torch.stack([packed_u8 & 15, packed_u8 >> 4], dim=-1).flatten(-2).t().contiguous()


def _scale_perm(ops, kdim: int, kg: int, n: int, interleaved: bool, dev) -> torch.Tensor:
    """Flat source index (into the [kg, n] scale input) of each position of nvfp4_sm70_prepare's scale output, measured
    with index-coded fp16 inputs (fp16 integers are exact only to 2048: the column goes as hi*64 + lo)."""
    codes = torch.zeros(kdim, n, dtype=torch.uint8, device=dev)
    row = torch.arange(kg, device=dev)[:, None].expand(kg, n)
    col = torch.arange(n, device=dev)[None, :].expand(kg, n)
    got = []
    for v in (row + 1, col // 64 + 1, col % 64 + 1):
        got.append(ops.nvfp4_sm70_prepare(codes, v.half().contiguous(), 16, interleaved)[1].float().long() - 1)
    pr, ph, pl = got
    if tuple(pr.shape) != (kg, n):
        raise V100ExpertsError(f"nvfp4_sm70_prepare returned scales {tuple(pr.shape)}, expected {(kg, n)}")
    src = (pr * n + ph * 64 + pl).reshape(-1)
    if not torch.equal(torch.sort(src).values, torch.arange(kg * n, device=dev)):
        raise V100ExpertsError("nvfp4_sm70_prepare does not permute the scales (cannot carry raw codes)")
    return src


def _bad_codes(c: torch.Tensor) -> torch.Tensor:
    """e4m3 codes the raw fast reconstruction cannot carry: exponent 0 (zero/subnormal), sign bit, NaN."""
    return ((c & 0x78) == 0) | ((c & 0x80) != 0) | ((c & 0x7F) == 0x7F)


# ------------------------------------------------------------------------------------------------------------------
# Triton kernels (packing / reduce / bounded SwiGLU). Measured need (S4a): the torch-op packing was ~40 kernels and
# ~145 us per decode call against 26 us of 1Cat kernels.
# ------------------------------------------------------------------------------------------------------------------
import triton
import triton.language as tl


@triton.jit
def _v100_decode_pack(ids_ptr, w_ptr, g2l_ptr, h_ptr, out_ids, out_w, out_x, gmeta, T,
                      TP: tl.constexpr, KK: tl.constexpr, NS: tl.constexpr, CP: tl.constexpr, HH: tl.constexpr,
                      HB: tl.constexpr, FB: tl.constexpr):
    """Program gi = virtual token gi. Every program derives the (tiny) routing metadata; program 0 writes ids / weights /
    gmeta, program gi copies its owner's activation row (bf16 -> fp16). Sub-route c of token t: route j = c // NS,
    shard s = c % NS; valid ones packed to the front, groups of KK per token, groups of all tokens back to back."""
    gi = tl.program_id(0)
    t = tl.arange(0, TP)[:, None]
    c = tl.arange(0, CP)[None, :]
    j = c // NS
    sh = c % NS
    m = (t < T) & (c < KK * NS)
    gid = tl.load(ids_ptr + t * KK + j, mask=m, other=0)
    # v100-g2l-neg-1109: an id < 0 (adaptive-K masked verify rows arrive as ids32 = -1) is a FOREIGN lane, never a read of g2l[-1]
    # (= g2l[layer-1][E-1], or 4 bytes before the allocation at layer 0). Same guard as the route kernels.
    okid = m & (gid >= 0)
    loc = tl.load(g2l_ptr + gid, mask=okid, other=-1)
    valid = okid & (loc >= 0)
    vi = valid.to(tl.int32)
    pos = tl.cumsum(vi, axis=1) - 1
    cnt = tl.sum(vi, axis=1)
    g = (cnt + KK - 1) // KK
    gstart = tl.cumsum(g, axis=0) - g
    G = T * NS
    if gi == 0:
        f = tl.arange(0, FB)
        tl.store(out_ids + f, tl.full((FB,), -1, tl.int32), mask=f < G * KK)
        tl.store(out_w + f, tl.zeros((FB,), tl.float32), mask=f < G * KK)
        tl.debug_barrier()
        dest = (gstart[:, None] + pos // KK) * KK + pos % KK
        wv = tl.load(w_ptr + t * KK + j, mask=valid, other=0.0).to(tl.float32)
        tl.store(out_ids + dest, loc * NS + sh, mask=valid)
        tl.store(out_w + dest, wv, mask=valid)
        tt = tl.arange(0, TP)
        tl.store(gmeta + tt * 2, gstart, mask=tt < T)
        tl.store(gmeta + tt * 2 + 1, g, mask=tt < T)
    tv = tl.arange(0, TP)
    hit = (tv < T) & (gstart <= gi) & (gi < gstart + g)
    owner = tl.sum(tl.where(hit, tv, 0), axis=0)
    any_hit = tl.sum(hit.to(tl.int32), axis=0)
    col = tl.arange(0, HB)
    row = tl.load(h_ptr + owner * HH + col, mask=(col < HH) & (any_hit > 0), other=0.0)
    tl.store(out_x + gi * HH + col, row.to(tl.float16), mask=col < HH)


@triton.jit
def _v100_decode_reduce(vout, gmeta, out, HH: tl.constexpr, NS: tl.constexpr, BLOCK: tl.constexpr):
    """out[t, cols] = sum over the token's <= NS virtual partials, fixed order, fp32 (deterministic)."""
    t = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mk = col < HH
    gs = tl.load(gmeta + t * 2)
    g = tl.load(gmeta + t * 2 + 1)
    acc = tl.zeros((BLOCK,), tl.float32)
    for jj in tl.static_range(NS):
        v = tl.load(vout + (gs + jj) * HH + col, mask=mk & (jj < g), other=0.0)
        acc += v.to(tl.float32)
    tl.store(out + t * HH + col, acc, mask=mk)


@triton.jit
def _v100_swiglu_bounded(gu, inter, offs, NI: tl.constexpr, RB: tl.constexpr):
    """inter[r] = fp16(silu(fp32 gate) * fp32 up) for rows r < offs[512] (= valid sub-routes); rows beyond: untouched."""
    r = tl.program_id(0) * RB + tl.arange(0, RB)[:, None]
    nvalid = tl.load(offs + 512)
    if tl.program_id(0) * RB < nvalid:
        col = tl.arange(0, 256)[None, :]
        mk = (r < nvalid) & (col < NI)
        gt = tl.load(gu + r * (2 * NI) + col, mask=mk, other=0.0).to(tl.float32)
        up = tl.load(gu + r * (2 * NI) + NI + col, mask=mk, other=0.0).to(tl.float32)
        a = gt / (1.0 + tl.exp(-gt)) * up
        tl.store(inter + r * NI + col, a.to(tl.float16), mask=mk)


def _ranges(numbers: Sequence[int]) -> str:
    """1, 2, 3, 8 -> "1..3, 8"."""
    out: List[List[int]] = []
    for n in sorted(numbers):
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(str(a) if a == b else f"{a}..{b}" for a, b in out)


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


def layer_capacity(n_experts: int, spare: int = 0) -> int:
    """Local expert slots of a layer: its experts + ``spare`` free ones (S7 swaps: a LAND writes the incoming expert into a free
    slot while the outgoing one still serves), at most MAX_EXPERTS_PER_LAYER (the [512]-sub-slot view)."""
    return min(MAX_EXPERTS_PER_LAYER, int(n_experts) + max(0, int(spare)))


#: the work views of a boot WITHOUT a ladder (the unit tests / a caller that names none): rows 1..16 (partial) plus the old graph buckets
LEGACY_WORK_TOKENS = (*range(1, DECODE_MAX_TOKENS + 1), 24, 32, 48, 64)


def work_tokens(decode_ladder: Optional[Sequence[int]] = None) -> Tuple[int, ...]:
    """formhp-v100eager-1109 (b1): the row counts that get a DecodeWork VIEW (and, for the ladder's own counts, a captured graph): the ladder the host handed
    over plus rows 1..16 (``partial``), else the legacy list. The views cost nothing (prefix slices of ONE instance, :func:`build_decode_work`)."""
    if not decode_ladder:
        return LEGACY_WORK_TOKENS
    lad = sorted({int(t) for t in decode_ladder})
    if not lad or lad[0] < 1 or lad[-1] > DECODE_WORK_MAX_TOKENS:
        raise V100ExpertsError(f"decode ladder {list(decode_ladder)} outside 1..{DECODE_WORK_MAX_TOKENS}")
    return tuple(sorted(set(lad) | set(range(1, DECODE_MAX_TOKENS + 1))))


# ---------------------------------------------------------------------------------------------------------------------------------------
# formhp-v100vramconst2-1110: EVERY fixed item of a V100 peer is PLANNED here (the whole card minus the user's reserve, ~1 GB free is a
# planning target, nothing wasted): the arena + buffers (as before), the CUDA graph pools (decode buckets + prefill pieces), what sits on the card before the
# plan (CUDA context + the BAR1 peer window + the lane staging), and the post-init rest. The values are MEASURED in boot 7xc3 (10.11.2026, 02:00 local; peer
# logs on the host /var/log/v100-peer-r3.log, lines 265645-265709, and v100-peer-r4.log, lines 268205-268269); every constant is a SEED until a second
# ladder shape / card confirms it (the per-bucket growth lines "V100-PF-BUCKET" of the peer give the linearity at the next boot).
# ---------------------------------------------------------------------------------------------------------------------------------------
#: the exec memory of the captured PREFILL pieces in the shared graph pool is per PIECE (one graph per layer x bucket of the prefill ladder, ~30 nodes each).
#: MEASURED 7xc3: 240 pieces (48 layers x buckets [128, 256, 512, 1024, 2048]) cost 170 MiB on BOTH seats, 4 of 4 measurements (r3 line 265706/267179, r4
#: line 268266/269716) -> 170 / 240 = 0.7083 MiB, rounded UP to 0.71 (240 pieces -> 170.4 MiB, never below the measurement). SEED: only one ladder shape
#: (5 buckets) is measured; linearity in the piece count is the model (the bigger buckets' temporaries are small: ``prefill_into`` writes into static
#: buffers), the peer logs the growth per bucket (V100-PF-BUCKET) so the next boot shows fixed and per-piece cost apart.
PF_POOL_MIB_PER_PIECE = 0.71
# DECODE_GRAPH_POOL_MIB_AT_64 (the decode round graphs' pool at 64 buckets, 80 MiB, measured 7xc3) is formhp_v100_forms', imported above; the host's seat line uses the same constant
#: what sits on the card BEFORE the arena is planned (``mem_get_info`` free at the init of the experts is already net of it): measured 7xc3 total - free =
#: 16144 - 15545 = 599 MiB on both seats. It is the CUDA context (~397 MiB: the remainder), the BAR1 peer window (the handshake's 'size': 167968768 B =
#: 160.2 MiB, pinned in THIS card's VRAM) and the lane staging (16 slots x 2768896 B = 42.2 MiB, "staging bar1 slots=16 stride=2768896"), all created in the
#: peer's constructor before ``make_experts``. At init the peer MEASURES the sum (total - free - torch's own bytes) and plans with that; the estimate below
#: serves the room's spare planning (``formhp_v100_room.vram_fit``), which runs in the host and cannot look at the card.
PEER_WINDOW_EST_BYTES = 167968768
LANE_STAGING_EST_BYTES = 16 * 2768896
CUDA_CONTEXT_EST_BYTES = 397 << 20
#: what the peer holds AFTER the experts' init and outside this plan, in NAMED parts (7xc3 / 7xc4 balance over 3 boots x 2 V100, 6 of 6 measurements with prefill
#: graphs: the rest outside the plan is 274..280 MiB, stable although the allocator cache varied 204..778 MiB; host /var/log/v100-peer-r3.log + -r4.log, e.g. r3
#: lines 265695 (loaded: allocated 13957 / reserved 14544 / free 969) and 265709 (free 1089 at SERVING)):
#:   * lazy-loaded kernel modules while the layers load: 32 MiB (16144 - free - reserved - 599, identical 6 of 6)
#:   * allocated bytes above the plan: 14..16 MiB (13957 vs the plan's 13942) -> 16 (the maximum)
#:   * the rest after the load: 227..234 MiB -> 224 here (the three parts sum to 272, the smallest value for which every one of the 6 forecasts is not more
#:     optimistic than its measurement): of it computable: the ingest's private 512-sub-slot check workspace 75.0 MiB (formhp_arena_1cat.py:353, 512 x
#:     (160 x 320 + 10 x 2560) x 2 B = 78 643 200 B = 78.6 MB, NOT MiB) and the swap buffers (~5 MiB); ~144 MiB stay unnamed until the per-boot line
#:     ``V100-VRAM-BILL`` (peer, at SERVING) has measured them -- then this seed is replaced by the measured value.
#: A SEED, calibrated on the graph form only (the eager boots without prefill graphs left 360..365 MiB); the forms int4 / gguf / tm have their own init plans without it.
POST_INIT_LAZY_MODULES_BYTES = 32 << 20
POST_INIT_ALLOC_OVER_PLAN_BYTES = 16 << 20
POST_INIT_AFTER_LOAD_BYTES = 224 << 20
#: formhp-xid31-1112 (condition 1, "the Hauptverteiler decides before every VRAM allocation"): what the Xid fix allocates at the ingest's / experts' init and the seed above was
#: measured WITHOUT, booked by NAME: (a) the ingest's private 512-row zero-filled check source (formhp_arena_1cat._check_workspace: c13 512 x 160 x 320 + c2 512 x 10 x 2560
#: uint8 + g13 512 x 2 + g2 512 x 1 fp32 = 39 327 744 B = 37.5 MiB; only when the 1Cat op refuses 4 rows, i.e. the fast form), (b) the occupied-only expansion's static tables
#: (V100Experts._alloc_prefill: occupancy 129 x int32 + selector (160 x 320 + 10 x 2560) x int32 + the 256-entry e4m3 table = 308 740 B = 0.29 MiB).
POST_INIT_CHECK_SRC_BYTES = 512 * (160 * 320 + 10 * 2560) + 512 * 2 * 4 + 512 * 1 * 4
POST_INIT_EXPAND_TABLES_BYTES = (512 // 4 + 1) * 4 + (160 * 320 + 10 * 2560) * 4 + 256 * 4
#: NOT part of the measured seed below (the 7xc3 boots predate these allocations): its own plan item ``xid_named`` in :func:`vram_plan` (the ``decode_grouped`` pattern), so the 6-boot
#: calibration stays what it was measured to be and the new bytes are booked on top, by name.
POST_INIT_XID_NAMED_BYTES = POST_INIT_CHECK_SRC_BYTES + POST_INIT_EXPAND_TABLES_BYTES
#: formhp-v100arena-1112 (Auflage B, "the Hauptverteiler decides before every VRAM allocation"): the 1Cat grouped GEMMs run over ALL 512 groups (``dense_ids = arange(512)``) with a
#: pointer table per layer that names every group's weights in the arena window; a GEMM that touched an EMPTY group would read a FREE slot (possibly unmapped: the Xid 31 class; the public 1Cat
#: source returns before the operand pointers of an empty group are resolved, see :class:`ArenaPtrMask` -- the mask is the second line). The
#: pointer tables the GEMMs get are therefore MASKED (:class:`ArenaPtrMask`): the entry of a group whose slot no published expert stands on points to ONE always-mapped DUMMY sub-slot.
#: Booked by name as its own plan item ``ptr_dummy`` (the ``xid_named`` pattern): the zero-filled dummy sub-slots (w13 + w2 of one sub-slot) + the two scratch pointer tables the masked
#: copies are written to (one per field, shared by every layer: passes run one at a time on the card's stream, like ``ws13`` / ``ws2``) + the two dummy addresses (int64).
PTR_ENTRY_BYTES = 16     # one {pointer, stride} entry of a strided pointer table: the 16 B/group the plan's ``tables`` item already counts per table


def ptr_mask_bytes(w13_bytes: int, w2_bytes: int, groups: int) -> int:
    return int(w13_bytes) + int(w2_bytes) + 2 * int(groups) * PTR_ENTRY_BYTES + 2 * 8


POST_INIT_PTR_DUMMY_BYTES = ptr_mask_bytes(2560 * 40 * 4, 160 * 320 * 4, 512)
POST_INIT_EST_BYTES = POST_INIT_LAZY_MODULES_BYTES + POST_INIT_ALLOC_OVER_PLAN_BYTES + POST_INIT_AFTER_LOAD_BYTES
MIB = 1 << 20
#: what a plan that is told NO ladder assumes: the 7xc3 form (8 seats x 8 rows = 64 decode rows, every count 1..64 captured). Independent of the kernels' row cap
#: ``DECODE_WORK_MAX_TOKENS`` (256 rows once more than 8 seats run): the room (host side) plans a seat before any ladder exists, the peer names its own.
PLAN_DEFAULT_DECODE_ROWS = 64
def prefill_ladder_len(max_decode_rows: int, sub_chunk_rows: int) -> int:
    """Number of buckets of the V100 prefill ladder -- the length of ``formhp_rows.prefill_ladder`` (einecode S2: the ladder is formhp_rows' one function, no counted
    copy). 0 = no ladder (sub-chunk <= the floor ``formhp_rows.prefill_floor``: the peer names it and serves eager). The peer's plan is given the handshake's own
    rungs (``prefill_ladder=``), this count serves the room's default."""
    mdr, S = int(max_decode_rows), int(sub_chunk_rows)
    if mdr < 1 or S <= _rows.prefill_floor(mdr):
        return 0
    return len(_rows.prefill_ladder(mdr, S))


def prefill_pool_est_bytes(layers: int, ladder_len: int) -> int:
    """The prefill pieces' pool estimate: ``layers x ladder_len`` pieces x ``PF_POOL_MIB_PER_PIECE`` (rounded up to whole bytes)."""
    return int(math.ceil(int(layers) * int(ladder_len) * PF_POOL_MIB_PER_PIECE * MIB))


def decode_pool_est_bytes(n_buckets: int) -> int:
    """The decode round graphs' pool estimate: ``n_buckets`` x 80 / 64 MiB (``DECODE_GRAPH_POOL_MIB_AT_64``)."""
    return int(math.ceil(int(n_buckets) * DECODE_GRAPH_POOL_MIB_AT_64 / 64.0 * MIB))


def prefill_graph_plan(S: int, ladder_len: Optional[int] = None, layers: int = 48) -> Dict[str, int]:
    """v100-prefill-graph-1109: bytes of the STATIC prefill buffers the graph pieces read / write (request buffers h / ids / w, the device count
    n, the fp32 output, the sort / index buffers: allocated ONCE for S tokens, every bucket is a prefix view) and the pool estimate
    (formhp-v100vramconst2-1110: ``layers x ladder_len x PF_POOL_MIB_PER_PIECE``; ``ladder_len`` None = the 64-row default ladder of the 7xc3 form)."""
    R = K * NSH * S
    static = (S * H * 2 + S * K * 4 + S * K * 4 + 4          # h bf16, ids i32, w f32, n_dev i32
              + S * H * 4                                      # out32 (put_pf reads it)
              + 2 * R * 8 + R * 4 * 2 + 513 * 8 + 513 * 4      # skey / sidx i64, rows_idx / inv i32, offs64 / offs
              + S * 4)                                         # token index (arange) for the n_dev mask
    n = prefill_ladder_len(PLAN_DEFAULT_DECODE_ROWS, S) if ladder_len is None else int(ladder_len)
    return dict(static=static, pool_est=prefill_pool_est_bytes(layers, n), ladder=n, layers=int(layers), pieces=int(layers) * n)


def _unpermute(y, ws, inv, offs64, kk, out) -> None:
    """vLLM's ``moe_unpermute`` (fp32 accumulation, rows >= offs[512] skipped): one name so a CPU test can stand in for the sm_70 extension."""
    torch.ops._moe_C.moe_unpermute(y, ws, inv, offs64, kk, out)


#: LA12B5i4: the V100 world member's booking (set by formhp_construct before the build: ``graph_decode_mib_per_rung``, ``graph_prefill_pool_mib``, ``stage_bytes``); empty = the old peer estimates.
MEMBER_BOOK: Dict[str, float] = {}


def set_member_book(book: Optional[Mapping[str, float]]) -> None:
    MEMBER_BOOK.clear()
    MEMBER_BOOK.update({k: v for k, v in (book or {}).items() if k in ("graph_decode_mib_per_rung", "graph_prefill_pool_mib", "stage_bytes", "station_bytes")})


#: formhp-z2r5-1116 (Z2R-5): the LAND block's booking -- the SAME constants and formula as ``formhp_arena_1cat.land_block_book_mib`` and ``formhp_plan.v100_land_block_mib`` (the peer lib runs standalone: no import
#: between the three; test_formhp_v100_land_block_1116 pins them equal)
LAND_BLOCK_ROW_MIB = 2.75
LAND_BLOCK_TRANSIENT_MIB_PER_EXPERT = 13.0
LAND_BLOCK_DEFAULT_N = 2
LAND_BLOCK_MAX_N = 8


def land_block_bytes() -> int:
    """Bytes the member books for the LAND block: G x (one mailbox row + the temporaries of one expert of a block); 0 with ``FLLIPER_FORMHP_V100_LAND_BLOCK=0``."""
    if os.environ.get("FLLIPER_FORMHP_V100_LAND_BLOCK", "1").strip().lower() in ("0", "false", "off", "no"):
        return 0
    try:
        g = int(os.environ.get("FLLIPER_FORMHP_V100_LAND_BLOCK_N", str(LAND_BLOCK_DEFAULT_N)))
    except ValueError:
        g = LAND_BLOCK_DEFAULT_N
    g = max(1, min(LAND_BLOCK_MAX_N, g))
    return int(math.ceil(g * (LAND_BLOCK_ROW_MIB + LAND_BLOCK_TRANSIENT_MIB_PER_EXPERT) * 2**20))


def vram_plan(assignment: Mapping[int, Sequence[int]], *, interleaved: bool = False,
              prefill_slab_tokens: int = 2048, spare: int = 0, decode_ladder: Optional[Sequence[int]] = None,
              prefill_graph: bool = True, prefill_ladder: Optional[Sequence[int]] = None, max_decode_rows: Optional[int] = None,
              resident_bytes: Optional[int] = None, context_bytes: Optional[int] = None, window_bytes: Optional[int] = None,
              lane_bytes: Optional[int] = None, post_init_bytes: Optional[int] = None,
              graph_decode_mib_per_rung: Optional[float] = None, graph_prefill_pool_mib: Optional[float] = None, stage_bytes: int = 0, station_bytes: int = 0) -> Dict[str, int]:
    """The card's whole fixed bill of one V100 seat (formhp-v100vramconst2-1110: not only the arena + buffers, ALL items, so the operator's ``vram=`` is the
    card's real total and nothing is hidden in a hand-made deduction):

    * ``slots`` / ``arena`` / ``workspace`` / ``prefill`` (slab temporaries + the static piece buffers) / ``decode`` (the ONE DecodeWork) / ``tables``: as before;
    * ``decode_grouped`` (formhp-v100grouped-1110): the grouped decode pass's own static buffers (:class:`DecodePackWork`: routed fp16 rows, pack lists, counters) of the
      largest rung, 0 below ``GROUPED_MIN_T``; in ``total``, its own item;
    * ``graph_decode`` / ``graph_prefill`` / ``graphs``: the CUDA graph pools -- decode ``len(decode_ladder)`` buckets (None: the 64-bucket default) x
      1.25 MiB, prefill ``layers x len(prefill ladder) x 0.71`` MiB (``prefill_ladder`` = the handshake's rungs; else derived from ``max_decode_rows`` (None:
      the top of ``decode_ladder``, else 64) and the slab, :func:`prefill_ladder_len`); 0 for a seat without prefill graphs. The peer MEASURES both pools
      after the captures (reply ``vram.graph_mib``, owner graph of the household); ``plan_mib`` has them taken out, so each is counted once;
    * ``resident``: what sits on the card before this plan (CUDA context + BAR1 peer window + lane staging). ``resident_bytes`` (the init's measurement) replaces
      the sum of ``context_bytes`` / ``window_bytes`` / ``lane_bytes`` (each defaulting to its 7xc3 estimate). It is already OUT of ``mem_get_info``'s free,
      so the init check subtracts it again (``total - resident`` against free), the room (which compares with the card's total) needs it in;
    * ``post_init``: allocations after the experts' init and outside this plan (ingest workspace, swap tables, lazily loaded modules; a seed).
    * LA12B5i4: ``graph_decode_mib_per_rung`` / ``graph_prefill_pool_mib`` (a V100 WORLD MEMBER: the measured cost of its PEERGRAPH ladder, 15.25 MiB per rung at 64 rungs,
      and of its prefill pieces, 236 MiB pool; the defaults are the old V100-peer estimates) and ``stage_bytes`` (the PF2b stage incl. its pinned windows, its own ``stage`` item, inside
      ``outside`` and ``total``) -- the same figures the main distributor books (formhp_plan.v100_member_posts_mib), so the member's own estimate and the plan are one number.
    * v100-direkt-qwen-1228: ``station_bytes`` = the landing area (``station``; formhp_card_station), allocated behind the experts: in ``outside`` and ``total`` as well."""
    layers = sorted(assignment)
    off, end = 0, 0
    for L in layers:
        end = max(end, off + 512)
        off += NSH * layer_capacity(len(assignment[L]), _sp(spare, L))
    slots = end
    S = prefill_slab_tokens
    rows = K * NSH * S
    prefill = (4 * S * H * 2 + rows * IS * 2 + (0 if interleaved else rows * 320 * 2) + rows * H * 2 + S * H * 2
               + rows * 4 * 3 + rows * 8 * 4 + S * H * 4)
    graph_prefill, n_lad = 0, 0
    if prefill_graph:   # v100-prefill-graph-1109: the static piece buffers are BOOKED (they replace the unbooked eager temporaries); the pool is its own item
        if prefill_ladder is not None:
            n_lad = len({int(b) for b in prefill_ladder})
        else:
            mdr = int(max_decode_rows) if max_decode_rows is not None else (max(int(t) for t in decode_ladder) if decode_ladder else PLAN_DEFAULT_DECODE_ROWS)
            n_lad = prefill_ladder_len(mdr, S)
        _g = prefill_graph_plan(S, n_lad, len(layers))
        prefill += _g["static"]
        graph_prefill = _g["pool_est"]
    # the work buffers: ONE instance of the largest rung (the buckets are prefix views of it; formhp-v100eager-1109 b1)
    decode = decode_work_bytes(max(work_tokens(decode_ladder)))   # ONE shared instance of the largest rung (the smaller rungs are prefix views)
    # formhp-v100grouped-1110 (K1c): the grouped decode pass's OWN buffers (routed rows, packs, counters) -- one instance of the largest rung, its own plan item so the
    # household books it; 0 when the top rung is below GROUPED_MIN_T (the grouped pass is never taken, nothing is allocated)
    decode_grouped = decode_grouped_extra_bytes(max(work_tokens(decode_ladder)))
    graph_decode = decode_pool_est_bytes(len({int(t) for t in decode_ladder}) if decode_ladder else PLAN_DEFAULT_DECODE_ROWS)
    if graph_decode_mib_per_rung is not None:   # LA12B5i4: a world member's ladder at its measured per-rung cost
        graph_decode = int(math.ceil((len({int(t) for t in decode_ladder}) if decode_ladder else PLAN_DEFAULT_DECODE_ROWS) * float(graph_decode_mib_per_rung) * MIB))
    if graph_prefill_pool_mib is not None and prefill_graph:
        graph_prefill = int(math.ceil(float(graph_prefill_pool_mib) * MIB))
    stage, station = max(0, int(stage_bytes or 0)), max(0, int(station_bytes or 0))
    tables = len(layers) * (512 * 4 + 4 * 512 * 16)
    context = CUDA_CONTEXT_EST_BYTES if context_bytes is None else int(context_bytes)
    window = PEER_WINDOW_EST_BYTES if window_bytes is None else int(window_bytes)
    lane = LANE_STAGING_EST_BYTES if lane_bytes is None else int(lane_bytes)
    resident = (context + window + lane) if resident_bytes is None else int(resident_bytes)
    post_init = POST_INIT_EST_BYTES if post_init_bytes is None else int(post_init_bytes)
    graphs = graph_decode + graph_prefill
    xid_named = POST_INIT_XID_NAMED_BYTES   # formhp-xid31-1112: the private check source + the expansion tables (booked by name, on top of the measured seed)
    land_block = land_block_bytes()         # formhp-z2r5-1116: the LAND block's buffer (G mailbox rows, a boot allocation) + the batch temporaries of its conversion (booked by name; 0 with FLLIPER_FORMHP_V100_LAND_BLOCK=0)
    ptr_dummy = POST_INIT_PTR_DUMMY_BYTES   # formhp-v100arena-1112: the dummy sub-slots + the masked pointer tables of the 1Cat GEMMs (booked by name; 0.59 MiB + 16 KiB)
    return dict(slots=slots, arena=slots * SLOT_BYTES, workspace=WS_BYTES, prefill=prefill, decode=decode, decode_grouped=decode_grouped, xid_named=xid_named, ptr_dummy=ptr_dummy, land_block=land_block, tables=tables,
                graph_decode=graph_decode, graph_prefill=graph_prefill, pf_ladder_len=n_lad, graphs=graphs, context=context, window=window, lane=lane,
                resident=resident, post_init=post_init, stage=stage, station=station, outside=graphs + resident + post_init + stage + station,
                total=slots * SLOT_BYTES + WS_BYTES + prefill + decode + decode_grouped + xid_named + ptr_dummy + land_block + tables + station + graphs + resident + post_init + stage)



#: formhp-v100grouped-1110 (K1c): bytes per row (T) of the grouped pass's buffers: routed [10T, 2560] fp16 + rows [10T, 8] + experts / sizes / lk_valid [10T] int32
GROUPED_BYTES_PER_ROW = K * H * 2 + K * 8 * 4 + 3 * K * 4
#: the counters: total [1] int32 (pack count of the last layer call) + stats [3] int64 (packs, valid lookups, calls)
GROUPED_FIXED_BYTES = 4 + 3 * 8


def decode_grouped_extra_bytes(T: int) -> int:
    """formhp-v100grouped-1110 (K1c): the bytes of ONE :class:`DecodePackWork` of ``T`` rows -- 0 when ``T`` is below ``GROUPED_MIN_T`` (the grouped pass is not taken, nothing
    is allocated). 51640 B per row + 28 B (T=256: 12.6 MiB; the old per-lookup design's vout [4T, 2560] is NOT reused: the pinned DecodeWork layout stays as it was).
    Pinned against the allocation by a test."""
    T = int(T)
    if T < load_launch().GROUPED_MIN_T:
        return 0
    return GROUPED_BYTES_PER_ROW * T + GROUPED_FIXED_BYTES


class DecodeWork:
    """Static buffers of one decode call of T tokens (shared by all layers; capture one graph per layer over it).

    formhp-v100eager-1109 (b1): ONE instance of the largest rung per card; the smaller rungs are PREFIX VIEWS of it (:meth:`prefix`: the same memory, the
    first ``T`` rows / ``4T x K`` entries of every buffer). Safe because the pack kernel rewrites everything a call reads: program 0 stores the ids / weights
    of ALL ``G x K`` entries (fill -1 / 0, then the valid ones) and gmeta of all ``T`` rows, program ``gi < G`` stores the activation row ``gi``;
    W13 / W2 read only the occupied groups (loop bound read from gmeta on the device); the reduce reads vout rows ``gstart + j`` of its token's own groups and
    writes ``out[t]``. Nothing reads a row of a buffer that its own call did not write, so rungs that overlap in memory never see each other's data (rounds
    run one after the other on one stream)."""

    def __init__(self, T: int, dev):
        if not 1 <= T <= DECODE_WORK_MAX_TOKENS:
            raise V100ExpertsError(f"DecodeWork: T={T} outside 1..{DECODE_WORK_MAX_TOKENS}")
        self._geometry(T)
        G = self.G
        self.ids = torch.full((G * K,), -1, dtype=torch.int32, device=dev)
        self.wv = torch.zeros(G * K, dtype=torch.float32, device=dev)
        self.xin = torch.zeros(G, H, dtype=torch.float16, device=dev)
        self.gmeta = torch.zeros(T, 2, dtype=torch.int32, device=dev)
        self.inter = torch.empty(G * K, IS, dtype=torch.float16, device=dev)
        self.vout = torch.zeros(G, H, dtype=torch.float16, device=dev)
        self.out = torch.zeros(T, H, dtype=torch.float32, device=dev)
        #: device address of the LAST token's (group start, group count) pair of gmeta: start + count = the occupied groups the
        #: one-start-per-stage kernels loop over (the pack kernel puts them in front)
        self.gmeta_last = self.gmeta.data_ptr() + 8 * (T - 1)
        self.base: Optional["DecodeWork"] = None
        #: formhp-v100grouped-1110 (K1c): this rung's view of the grouped pass's buffers (:class:`DecodePackWork`), set by V100Experts for the rungs >= GROUPED_MIN_T;
        #: None = the rung takes the lookup kernels
        self.pk: Optional["DecodePackWork"] = None

    def _geometry(self, T: int) -> None:
        self.T = T
        self.G = G = NSH * T
        self.tp = max(16, 1 << (T - 1).bit_length())  # pack kernel tile: tokens (power of two)
        self.fb = max(1024, 1 << (G * K - 1).bit_length())  # pack kernel fill block: G * K route words
        #: the chunk-16 fallback's 1Cat calls: 16 virtual tokens while 16 are left, then 8, then 4 (1Cat's W13 takes exactly 4 / 8 / 16)
        self.chunks: List[Tuple[int, int]] = []
        p0 = 0
        while p0 < G:
            p = 16 if G - p0 >= 16 else (8 if G - p0 >= 8 else 4)
            self.chunks.append((p0, p))
            p0 += p

    def prefix(self, T: int) -> "DecodeWork":
        """The view of ``T`` <= self.T rows over THIS instance's memory (no allocation): per-rung ``tp`` / ``fb`` / ``chunks`` / ``gmeta_last``, the buffers
        are the leading slices of this one's."""
        if not 1 <= T <= self.T:
            raise V100ExpertsError(f"DecodeWork prefix: T={T} outside 1..{self.T}")
        v = object.__new__(DecodeWork)
        v._geometry(T)
        G = v.G
        v.ids, v.wv, v.xin, v.gmeta = self.ids[:G * K], self.wv[:G * K], self.xin[:G], self.gmeta[:T]
        v.inter, v.vout, v.out = self.inter[:G * K], self.vout[:G], self.out[:T]
        v.gmeta_last = self.gmeta.data_ptr() + 8 * (T - 1)
        v.base = self
        v.pk = None
        return v


class DecodePackWork:
    """formhp-v100grouped-1110 (K1c): the static buffers of the GROUPED decode pass of T tokens, beside the shared :class:`DecodeWork` (its ``xin`` carries the fp16 rows x16 [T, H],
    its ``inter`` [40T, 160] is the W13 output as [10T, 640], its ``out`` the result). ONE instance of the largest rung, the smaller rungs are PREFIX VIEWS (the same memory):
    safe like DecodeWork's -- every call writes all it reads (the plan writes lk_valid of ALL 10T lookups, total, and rows / experts / sizes of every pack it names; W13 / W2 /
    reduce read only those packs and valid lookups; routed rows of foreign lookups are never read). ``stats`` (device int64 [3]: packs, valid lookups, layer calls) and
    ``total`` are shared by every view."""

    def __init__(self, T: int, dev):
        if not 1 <= T <= DECODE_WORK_MAX_TOKENS:
            raise V100ExpertsError(f"DecodePackWork: T={T} outside 1..{DECODE_WORK_MAX_TOKENS}")
        self.T = T
        n = K * T
        self.routed = torch.zeros(n, H, dtype=torch.float16, device=dev)
        self.rows = torch.zeros(n * 8, dtype=torch.int32, device=dev)
        self.experts = torch.zeros(n, dtype=torch.int32, device=dev)
        self.sizes = torch.zeros(n, dtype=torch.int32, device=dev)
        self.lk_valid = torch.zeros(n, dtype=torch.int32, device=dev)
        self.total = torch.zeros(1, dtype=torch.int32, device=dev)
        self.stats = torch.zeros(3, dtype=torch.int64, device=dev)
        self.base: Optional["DecodePackWork"] = None

    def prefix(self, T: int) -> "DecodePackWork":
        if not 1 <= T <= self.T:
            raise V100ExpertsError(f"DecodePackWork prefix: T={T} outside 1..{self.T}")
        v = object.__new__(DecodePackWork)
        n = K * T
        v.T, v.routed, v.rows, v.experts, v.sizes, v.lk_valid = T, self.routed[:n], self.rows[:n * 8], self.experts[:n], self.sizes[:n], self.lk_valid[:n]
        v.total, v.stats, v.base = self.total, self.stats, self
        return v

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.routed, self.rows, self.experts, self.sizes, self.lk_valid, self.total, self.stats))


def build_decode_work(rungs: Sequence[int], dev) -> Tuple["DecodeWork", Dict[int, "DecodeWork"]]:
    """formhp-v100eager-1109 (b1): ONE DecodeWork of the largest rung and a prefix view per rung (the same memory) -- the work buffers cost one instance, not
    one per row count (that was the square: 64 rows = 128 MiB per seat). -> (the instance, {rung: view})."""
    base = DecodeWork(max(int(t) for t in rungs), dev)
    return base, {int(T): base.prefix(int(T)) for T in rungs}


class V100Experts:
    def __init__(self, ckpt: str, assignment: Mapping[int, Sequence[int]], device, *, interleaved: bool = False,
                 prefill_slab_tokens: int = 2048, so_dir: str = DEFAULT_SO_DIR,
                 log: Optional[Callable[[str], None]] = print, negative_control: bool = True, spare: int = 0, selection=None,
                 decode_ladder: Optional[Sequence[int]] = None, prefill_graph: bool = True, prefill_ladder: Optional[Sequence[int]] = None,
                 spare_booked: Any = None):
        """``spare_booked`` (formhp-central-1118 ll): the homes the main distributor booked per layer -- the VRAM plan / fit check prices THESE, while ``spare`` sizes the
        arena's VA rows (a free row is uncommitted until an expert lands, claim_slot); None = ``spare``.
        ``prefill_ladder`` (formhp-v100vramconst2-1110): the handshake's prefill rungs -- the count sizes the prefill pieces' pool in the plan (None: derived
        from the decode ladder's top and the slab). ``decode_ladder`` (formhp-v100eager-1109 b1): the host's row counts of the decode buckets -- ONE DecodeWork of the largest rung, a prefix view per
        rung and per count 1..16 (None: the legacy list). ``spare``: free local slots per layer beyond its experts (formhp_arena_1cat lands swapped-in experts there; the slot
        table / LAND / COMMIT / release live in that module). 0 = the arena holds exactly the loaded experts (v1).
        ``prefill_graph`` (v100-prefill-graph-1109): allocate + book the STATIC buffers of the captured prefill pieces (:meth:`prefill_into`); a
        prefill=False seat never gets a prefill window and passes False (33 MiB less).

        formhp-v100-generic-1106: this is the FAST form of the NVFP4 provider (1Cat's Qwen3.8 TP4 shard ops); ``selection`` =
        formhp_v100_forms.select(...) (None: derived from the checkpoint, which must fit the fast ops -- make_experts() picks the
        grouped form otherwise)."""
        F = load_forms()
        if selection is None:
            g = F.geometry_from_checkpoint(ckpt) if os.path.exists(os.path.join(ckpt, "config.json")) else \
                F.Geometry(H, I, E, K, 48, "fast-ops default (no config.json)")
            selection = F.Selection("nvfp4", "fast", "fp16", MAX_EXPERTS_PER_LAYER, g, shards=NSH, why="fast ops")
        if selection.form != "fast" or not F.fast_fits(selection.geometry) or selection.geometry.n_experts > E:
            raise V100ExpertsError(f"V100Experts is the NVFP4 FAST form (hidden 2560, inter 640, top 10, <= 512 experts); "
                                   f"got {selection.on_line()} -- use make_experts() (grouped form)")
        self.selection, self.form, self.fmt = selection, "fast", "nvfp4"
        self.ops = ops = load_1cat_ops(so_dir)
        self.dev = dev = torch.device(device)
        torch.cuda.set_device(dev)
        p = torch.cuda.get_device_properties(dev)
        if (p.major, p.minor) != (7, 0):
            raise V100ExpertsError(f"{dev} is {p.name} cc{p.major}.{p.minor}; these kernels are sm_70 only")
        self.log = log or (lambda s: None)
        self.ckpt, self.interleaved, self.slab = ckpt, bool(interleaved), int(prefill_slab_tokens)
        self.spare = _norm_spare(spare)
        self.pf_graph = bool(prefill_graph)
        self.layers = sorted(int(L) for L in assignment)
        self.experts: Dict[int, List[int]] = {}
        for L in self.layers:
            ex = [int(e) for e in assignment[L]]
            if len(set(ex)) != len(ex) or any(not 0 <= e < E for e in ex):
                raise V100ExpertsError(f"layer {L}: expert ids must be distinct in [0, 512)")
            if len(ex) > MAX_EXPERTS_PER_LAYER:
                raise V100ExpertsError(f"layer {L}: {len(ex)} experts > {MAX_EXPERTS_PER_LAYER} per [512]-slot view")
            self.experts[L] = ex
        self.li = {L: i for i, L in enumerate(self.layers)}

        self.decode_ladder: Optional[Tuple[int, ...]] = tuple(sorted({int(t) for t in decode_ladder})) if decode_ladder else None
        # formhp-v100vramconst2-1110: what sits on the card before this plan is MEASURED here -- the driver's total minus its free (``mem_get_info``) minus the
        # bytes torch itself holds: the CUDA context + the BAR1 peer window + the lane staging, all created before the experts' init (7xc3: 599 MiB). It is
        # already out of ``free``, so the fit check below subtracts it from the plan again; the room (host side, no card in view) plans with the estimate.
        free, total = torch.cuda.mem_get_info(dev)
        resident = max(0, int(total) - int(free) - int(torch.cuda.memory_reserved(dev)))
        plan = vram_plan(self.experts, interleaved=self.interleaved, prefill_slab_tokens=self.slab, spare=self.spare, decode_ladder=decode_ladder,
                         prefill_graph=self.pf_graph, prefill_ladder=prefill_ladder, resident_bytes=resident, **MEMBER_BOOK)
        plan["free_at_init"], plan["torch_at_init"] = int(free), int(torch.cuda.memory_reserved(dev))   # LA12B5i5 (review A4): the V100-VRAM-BILL forecast starts from the free at THIS point (torch's own bytes are out of it already)
        if spare_booked is not None:
            # formhp-central-1118 ll (P2B60 20b9a030c3: pricing the WHOLE plan with the booked homes sized the arena tensors too small -> 'scale shape mismatch'):
            # the plan keeps the VA capacity (slots, offsets, workspace); only the fit check prices the arena at the BOOKED homes -- a free VA row is uncommitted
            # until its expert lands (claim_slot)
            _pb = vram_plan(self.experts, interleaved=self.interleaved, prefill_slab_tokens=self.slab, spare=_norm_spare(spare_booked), decode_ladder=decode_ladder,
                            prefill_graph=self.pf_graph, prefill_ladder=prefill_ladder, resident_bytes=resident, **MEMBER_BOOK)
            plan["arena_va"] = int(plan["arena"])
            plan["total"] = int(plan["total"]) - int(plan["arena"]) + int(_pb["arena"])
            plan["arena"] = int(_pb["arena"])
        need = plan["total"] - plan["resident"]          # the part still to be taken out of ``free``
        margin = (free - need) >> 20
        est_resident = CUDA_CONTEXT_EST_BYTES + PEER_WINDOW_EST_BYTES + LANE_STAGING_EST_BYTES
        self.log(f"[v100x] VRAM CONTEXT {dev}: {resident >> 20} MiB sit on the card before the plan (driver total {total >> 20} - free {free >> 20} MiB - torch's "
                 f"{torch.cuda.memory_reserved(dev) >> 20} MiB; source torch.cuda.mem_get_info at the experts' init = CUDA context + BAR1 peer window + lane "
                 f"staging; the room's estimate {est_resident >> 20} MiB)")
        self.log(f"[v100x] VRAM plan {dev} ({p.name}): arena {plan['slots']} slots (spare {_spare_text(self.spare)} per layer) = "
                 f"{plan['arena'] >> 20} MiB, "
                 f"workspace {plan['workspace'] >> 20} MiB, prefill slab {self.slab} tok = {plan['prefill'] >> 20} MiB, "
                 f"decode {plan['decode'] >> 20} MiB + grouped {plan['decode_grouped'] / 2**20:.1f} MiB, xid_named {plan['xid_named'] / 2**20:.2f} MiB, "
                 f"ptr_dummy {plan['ptr_dummy'] / 2**20:.2f} MiB, tables {plan['tables'] >> 10} KiB, graph pools {plan['graphs'] >> 20} MiB "
                 f"(decode {plan['graph_decode'] >> 20} + prefill {plan['graph_prefill'] >> 20}, {'booked as the main distributor does' if MEMBER_BOOK else 'estimates'}), stage {plan['stage'] >> 20} MiB, post-init {plan['post_init'] >> 20} MiB "
                 f"-> {need >> 20} MiB to place out of {free >> 20} MiB free (card {total >> 20} MiB, resident {plan['resident'] >> 20} MiB measured, "
                 f"plan total with it {plan['total'] >> 20} MiB): margin {margin} MiB")
        if self.pf_graph:
            _g = prefill_graph_plan(self.slab, plan["pf_ladder_len"], len(self.layers))
            self.log(f"[v100x] prefill graph pieces BOOKED: static buffers {_g['static'] / 2**20:.1f} MiB inside the prefill figure (request rows, fp32 out, "
                     f"sort / index buffers: allocated once, every bucket a prefix view) + pool estimate {plan['graph_prefill'] >> 20} MiB as its own item "
                     f"({len(self.layers)} layers x {_g['ladder']} buckets x {PF_POOL_MIB_PER_PIECE} MiB; the peer measures it)")
        if need > free:
            raise V100ExpertsError(f"{dev}: the plan needs {need >> 20} MiB, only {free >> 20} MiB free "
                                   f"({sum(len(v) for v in self.experts.values())} experts over {len(self.layers)} layers)")
        if margin < PLAN_FREE_MIB:
            self.log(f"[v100x] WARNING margin {margin} MiB < planning target {PLAN_FREE_MIB} MiB (soft line, continuing)")
        self.plan = plan

        n = plan["slots"]
        # v100lend-peer-1110 (contract v2, variant b): the four BIG fields sit on ONE fixed VMM reservation each (physically backed in 2-MiB chunks), so an episode can
        # un-map the lent tails without moving an address (ptrs[L] and the captured decode graphs stay valid). g13 / g2 (8 and 4 B a sub-slot) stay plain torch.
        # No VMM here / a refused boot commit: the old plain allocation, ``self.vmm_why`` names it, the Join says geometry.backend=none.
        self.vmm, _vt, self.vmm_why = load_vmm().alloc_arena_fields(
            dev, n, {"w13": ((2560, 40), torch.int32), "w2": ((160, 320), torch.int32), "c13": ((160, 320), torch.uint8), "c2": ((10, 2560), torch.uint8)}, self.log)
        if self.vmm is not None:
            self.w13, self.w2, self.c13, self.c2 = _vt["w13"], _vt["w2"], _vt["c13"], _vt["c2"]
        else:
            self.w13 = torch.zeros(n, 2560, 40, dtype=torch.int32, device=dev)
            self.w2 = torch.zeros(n, 160, 320, dtype=torch.int32, device=dev)
            self.c13 = torch.zeros(n, 160, 320, dtype=torch.uint8, device=dev)
            self.c2 = torch.zeros(n, 10, 2560, dtype=torch.uint8, device=dev)
        self.g13 = torch.zeros(n, 2, dtype=torch.float32, device=dev)
        self.g2 = torch.zeros(n, 1, dtype=torch.float32, device=dev)
        self.off: Dict[int, int] = {}
        o = 0
        self.cap: Dict[int, int] = {}
        for L in self.layers:
            self.off[L] = o
            self.cap[L] = layer_capacity(len(self.experts[L]), _sp(self.spare, L))
            o += NSH * self.cap[L]
        self.g2l = torch.full((len(self.layers), E), -1, dtype=torch.int32, device=dev)
        for L in self.layers:
            self.g2l[self.li[L], torch.tensor(self.experts[L], device=dev)] = torch.arange(
                len(self.experts[L]), dtype=torch.int32, device=dev)
        self.ws13 = torch.empty(512, 160, 320, dtype=torch.float16, device=dev)
        self.ws2 = torch.empty(512, 10, 2560, dtype=torch.float16, device=dev)
        self.dense_ids = torch.arange(512, dtype=torch.int32, device=dev)
        self.perm13 = _scale_perm(ops, 2560, 160, 320, self.interleaved, dev)
        self.perm2 = _scale_perm(ops, 160, 10, 2560, False, dev)
        self.gcol_gate = (((torch.arange(320, device=dev) >> 5) & 1) == 0) if self.interleaved else \
            (torch.arange(320, device=dev) < IS)
        self._alloc_prefill()
        # formhp-v100eager-1109 (b1): ONE DecodeWork of the largest rung, every rung a prefix view of it (the same memory)
        self.work_max, self.work = build_decode_work(work_tokens(decode_ladder), dev)
        # formhp-v100grouped-1110 (K1c): the grouped pass's buffers (one instance of the top rung, a prefix view per rung >= GROUPED_MIN_T), booked in vram_plan['decode_grouped']
        self._alloc_pack_work(dev)
        # formhp-v100-launches-1107: the chunk-16 ops until _setup_launch() has opened and checked the one-start-per-stage library
        self.launch, self.launch_so, self.launch_mode, self.launch_groups, self.launch_check = None, "-", "chunk16", load_launch().GROUPS_IN_FLIGHT, ""
        self.launch_target_us = "-"
        self.ptrs: Dict[int, tuple] = {}
        self.meta = None
        self.load_report: Dict[int, dict] = {}
        # formhp-v100arena-1112 (Auflage B): the masked pointer tables of the 1Cat GEMMs (default ON; FLLIPER_FORMHP_V100_PTR_MASK=0 = the plain tables, named). Allocated here (booked:
        # plan["ptr_dummy"]), each layer's table is bound + checked on the card in ``_load_layer``
        self.pmask = ArenaPtrMask(dev, groups=512, ns=NSH, w13_bytes=self.PER_SUB["w13"], w2_bytes=self.PER_SUB["w2"]) if ptr_mask_on() else None
        t_all = time.time()
        for L in self.layers:
            self._load_layer(L)
            if negative_control:
                self.load_report[L].update(self._negative_control(L))
            r = self.load_report[L]
            self.log(f"[v100x] layer {L:2d}: {len(self.experts[L])} experts, {r['load_s']:.2f}s, checks {r}")
        torch.cuda.synchronize(dev)
        self.load_s = time.time() - t_all
        self.log(f"[v100x] loaded {len(self.layers)} layers in {self.load_s:.1f}s; allocated "
                 f"{torch.cuda.memory_allocated(dev) >> 20} MiB, reserved {torch.cuda.memory_reserved(dev) >> 20} MiB, "
                 f"free {torch.cuda.mem_get_info(dev)[0] >> 20} MiB")
        self.log(self.selection.on_line("peer-lib", device=str(dev), experts_loaded=sum(len(v) for v in self.experts.values())))
        self._setup_launch()
        self._setup_grouped()
        self._setup_one()

    # ------------------------------------------------------------------------------------------------ kernel starts per layer
    def _setup_launch(self) -> None:
        """formhp-v100-launches-1107: open the one-start-per-stage library (mode ``all``) and check it against an INDEPENDENT fp32 reference built from the
        checkpoint bits BEFORE any graph is captured. Library missing / build over BUILD_TIMEOUT_S / check failed = the AUTOMATIC, NAMED fallback to
        1Cat's own ops in chunks of 16 (``chunk16``, measured correct on the V100 07.11.); that fallback is checked against the same reference, and a
        failure there stops the peer loudly. No switches: one mode, one fallback."""
        LM = load_launch()
        self.launch_target_us = LM.TARGET_US
        self.launch_groups = LM.GROUPS_IN_FLIGHT
        note = ""
        try:
            lib = LM.open_lib(self.log)
            self.launch_so = lib.so
            self._launch_warmup(lib)
            self.launch = lib
            self.launch_mode = "all"
            note = self.launch_check = self._check_launch(LM)
        except Exception as exc:  # noqa: BLE001 -- named fallback to the chunk-16 ops
            self.launch, self.launch_mode, self.launch_so = None, "chunk16", "-"
            try:  # a kernel that crashed in the check leaves the CUDA context dead: falling back "for show" would only move the crash to the first round
                torch.cuda.synchronize(self.dev)
            except Exception as exc2:  # noqa: BLE001
                raise V100ExpertsError(f"the launch check / verify left the CUDA context dead: {type(exc2).__name__}: {exc2} "
                                       f"(first error: {type(exc).__name__}: {exc})") from exc
            self.log(f"{LM.MARK} FALLBACK to chunk16: {type(exc).__name__}: {exc}")
            try:
                note = self.launch_check = f"fallback chunk16 ({str(exc)[:160]}); " + self._check_launch(LM)
            except Exception as exc3:  # noqa: BLE001
                raise V100ExpertsError(f"{LM.MARK}: the chunk16 fallback fails the fp32 check as well: {type(exc3).__name__}: {exc3}") from exc3
        if self.dev.type == "cuda":  # the fp32 reference and the check's buffers leave tens of MB in the allocator cache that vram_plan does not book
            torch.cuda.empty_cache()
        self.log(LM.on_line(self.launch_mode, (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64), self.launch_so, note))

    def _launch_warmup(self, lib) -> None:
        """Module load of the library OUTSIDE any capture: a zero-occupancy start (gmeta says 0 groups: every block leaves at once)."""
        wk = self.work_for(1)
        wk.gmeta.zero_()
        v = self.view(self.layers[0])
        lib.w13(wk.xin, v["w13"], v["c13"], v["g13"], wk.ids, wk.inter, wk.gmeta_last, self.interleaved, 1, wk.G)
        lib.w2(wk.inter, v["w2"], v["c2"], v["g2"], wk.ids, wk.wv, wk.vout, wk.gmeta_last, 1, wk.G)
        torch.cuda.synchronize(self.dev)

    def _fp32_reference(self, L: int, subset: Sequence[int], h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """fp32 [T, H] reference of ``partial`` for lanes on the experts ``subset`` (others contribute 0), built from the CHECKPOINT BITS: e2m1 nibble x
        e4m3 block scale (per 16) x the fp32 global of each projection, SwiGLU in fp32, no 1Cat op, no repack, no fp16 scale rounding. The math of
        tools/v100/v100_nvfp4_moe_check.py (S3 ``Ref``); the same math as ``deq`` of v100_chunk8_check.py (branch desk/formhp-v100-chunk8-check-1107), which measured 6.3-7.0e-4 against these kernels on the card."""
        dev = h.device
        lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32, device=dev)
        raw = load_layer_raw(self.ckpt, L, list(subset))

        def deq(tw):
            w_u8, sc, s2 = tw["weight"].to(dev), tw["weight_scale"].to(dev), tw["weight_scale_2"].to(dev)
            n = w_u8.shape[0]
            codes = torch.stack([w_u8 & 15, w_u8 >> 4], dim=-1).view(n, -1).long()
            return lut[codes] * sc.float().repeat_interleave(16, dim=1) * s2.float().reshape(())

        x32 = h.float()
        out = torch.zeros(h.shape[0], x32.shape[1], dtype=torch.float32, device=dev)
        for e in subset:
            r = raw[int(e)]
            wg, wu, wd = deq(r["gate_proj"]), deq(r["up_proj"]), deq(r["down_proj"])   # [I, H], [I, H], [H, I]
            tok, lane = torch.nonzero(ids == int(e), as_tuple=True)
            if tok.numel() == 0:
                continue
            xs = x32[tok]
            y = (torch.nn.functional.silu(xs @ wg.t()) * (xs @ wu.t())) @ wd.t()
            out.index_add_(0, tok, y * w[tok, lane].float()[:, None])
        return out

    def _check_launch(self, LM) -> str:
        """Load-time check of the CURRENT launch mode on the card against the INDEPENDENT fp32 reference (``_fp32_reference``), never against another
        variant (a variant comparison is blind to errors both share): per token rel L2 error (the norm floored at the mean token norm) < 2e-2, finite.
        Inputs are the production mix: the lanes on held experts come from a subset of 8 held experts (the reference has exactly these), the rest from
        experts this card does NOT hold; (T, share of lanes held, last token entirely foreign): (1, 1.0) and (2, 0.5, foreign last token): the buckets that
        used to take 1Cat's single M=4/8 call and now take the library; (6, 0.5) partial groups and -1 routes, (48, 0.5, foreign
        last token: count 0 at the end), (48, 1.0): 192 occupied groups against the groups in flight = through the loop."""
        L = next((x for x in self.layers if len(self.experts[x]) > 0), None)
        if L is None:
            return "check skipped (no layer holds an expert)"
        held_l = list(self.experts[L])
        sub_l = held_l[:8]
        sub = torch.tensor(sub_l, dtype=torch.int32, device=self.dev)
        hs = set(held_l)
        foreign_l = [e for e in range(E) if e not in hs] or [0]
        foreign = torch.tensor(foreign_l, dtype=torch.int32, device=self.dev)
        gen = torch.Generator(device="cpu").manual_seed(11)
        worst, worst_agg = 0.0, 0.0
        # formhp-v100eager-1109 (b1): the big count is the card's own top rung when that is below 48 (a launch with few seats): the check never makes an
        # instance of its own (the rungs are views of the one DecodeWork)
        Tc = min(48, getattr(getattr(self, "work_max", None), "T", 48))
        for T, share, last_foreign in ((1, 1.0, False), (2, 0.5, True), (6, 0.5, False), (Tc, 0.5, True), (Tc, 1.0, False)):
            h = torch.randn(T, H, generator=gen).bfloat16().to(self.dev)
            hp = torch.randint(0, sub.numel(), (T, K), generator=gen)
            fp = torch.randint(0, foreign.numel(), (T, K), generator=gen)
            is_held = (torch.rand(T, K, generator=gen) < share)
            if last_foreign:
                is_held[-1] = False
            ids = torch.where(is_held.to(self.dev), sub[hp.to(self.dev)], foreign[fp.to(self.dev)]).contiguous()
            w = (torch.rand(T, K, generator=gen) + 0.05).to(self.dev)
            wk = self.work_for(T)
            wk.inter.zero_()   # stage outputs of earlier calls must not mask a start that skips groups
            wk.vout.zero_()
            got = self.decode_into(wk, L, h, ids, w).clone()
            torch.cuda.synchronize(self.dev)
            ref = self._fp32_reference(L, sub_l, h, ids, w)
            nref = ref.norm(dim=1)
            floor = float(nref.mean()) if float(nref.mean()) > 0 else 1e-12
            d = ((got.float() - ref).norm(dim=1) / torch.clamp(nref, min=floor))
            err = float(d.max())
            agg = float((got.float() - ref).norm() / max(float(ref.norm()), 1e-12))
            worst, worst_agg = max(worst, err), max(worst_agg, agg)
            if not bool(torch.isfinite(got).all()) or not float(nref.max()) > 0 or err >= 2e-2:
                raise V100ExpertsError(f"mode {self.launch_mode}: output differs from the fp32 reference (checkpoint bits) at T={T} (held share {share}"
                                       f"{', foreign last token' if last_foreign else ''}): worst token rel {err:.3e} (limit 2e-2), "
                                       f"all rel {agg:.3e}, reference scale {float(nref.max()):.3e}")
        return (f"check ok [{self.launch_mode}] vs fp32 from the checkpoint bits (layer {L}, 8 experts; T=1 all held, 2 mixed with a foreign last token, 6 mixed, 48 mixed with a foreign last token, "
                f"48 all held): worst token rel {worst:.2e}, all rel {worst_agg:.2e} (limit 2e-2)")

    def launch_starts(self, rows: int) -> Optional[int]:
        """Kernel starts per layer of the expert pass at ``rows`` (the peer's FE line); pure arithmetic."""
        LM = load_launch()
        if int(rows) in getattr(self, "one_rungs", ()):
            return 1                                                     # qwen-v100-1223 (FORMHP-V100-ONE)
        return LM.starts_per_layer(self.launch_mode, 4 * max(1, min(int(rows), DECODE_WORK_MAX_TOKENS)))

    def launch_ref_us(self, rows: int) -> Optional[str]:
        """The MEASURED us per layer (V100 07.11. 14:52) of the current mode at this bucket, for the FE line; None where nothing was measured."""
        LM = load_launch()
        v = LM.measured_us(self.launch_mode, rows)
        return None if v is None else f"{v:g}"

    # ------------------------------------------------------------------------------------------------ grouped decode (formhp-v100grouped-1110, K1)
    def _alloc_pack_work(self, dev) -> None:
        """K1c: ONE :class:`DecodePackWork` of the top rung (only when it is >= GROUPED_MIN_T: otherwise the grouped pass is never taken and nothing is allocated) and a prefix
        view on every rung >= GROUPED_MIN_T of ``self.work`` (``wk.pk``). The plan books exactly this as ``vram_plan['decode_grouped']``."""
        LM = load_launch()
        self.grouped, self.grouped_so, self.grouped_check, self.pack_max = None, "-", "", None
        self.grouped_min_t, self.packs_in_flight = LM.GROUPED_MIN_T, LM.PACKS_IN_FLIGHT
        if self.work_max.T >= self.grouped_min_t:
            self.pack_max = DecodePackWork(self.work_max.T, dev)
            self.work_max.pk = self.pack_max
            for _T, _wk in self.work.items():
                if _T >= self.grouped_min_t:
                    _wk.pk = self.pack_max.prefix(_T)

    def _setup_grouped(self) -> None:
        """K1b: open the GROUPED decode library and check it on the card against the INDEPENDENT fp32 reference BEFORE any graph is captured. A rung >= ``GROUPED_MIN_T`` takes
        it (4 starts per layer, weights read once per pack of <= 8 lookups); library missing / build over BUILD_TIMEOUT_S / the check fails = the NAMED fallback
        ``FORMHP-V100-GROUPED FALLBACK lookup: <why>`` to the lookup kernels (``all``) for every T, and ``FEATURE-EFFECT name=v100-grouped active=0``. A kernel that crashed in the
        check leaves the CUDA context dead: that is a loud stop, never a fallback for show (the same rule as :meth:`_setup_launch`)."""
        LM = load_launch()
        self.grouped, self.grouped_so, self.grouped_check = None, "-", ""
        self.grouped_min_t, self.packs_in_flight = LM.GROUPED_MIN_T, LM.PACKS_IN_FLIGHT
        top = int(self.work_max.T)
        if self.pack_max is None:
            self.log(f"{LM.GROUPED_MARK} OFF min_t={self.grouped_min_t} min_t_src={LM.GROUPED_MIN_T_SRC}: the top rung {top} is below "
                     f"min_t={self.grouped_min_t} (the grouped pass is never taken; nothing allocated)")
            self.log(f"FEATURE-EFFECT name=v100-grouped active=0 path=lookup why=top_rung_{top}_below_min_t_{self.grouped_min_t}")
            return
        try:
            lib = LM.open_grouped_lib(self.log)
            self.grouped_so = lib.so
            self._grouped_warmup(lib)
            self.grouped = lib
            self.grouped_check = self._check_grouped()
        except Exception as exc:  # noqa: BLE001 -- named fallback to the lookup kernels
            self.grouped, self.grouped_so = None, "-"
            try:
                torch.cuda.synchronize(self.dev)
            except Exception as exc2:  # noqa: BLE001
                raise V100ExpertsError(f"the grouped check left the CUDA context dead: {type(exc2).__name__}: {exc2} (first error: {type(exc).__name__}: {exc})") from exc
            why = f"{type(exc).__name__}: {exc}"
            self.grouped_check = f"fallback lookup ({why[:200]})"
            self.log(LM.grouped_fallback_line(why))
            self.log(f"FEATURE-EFFECT name=v100-grouped active=0 path=lookup min_t={self.grouped_min_t} why={why[:160].replace(' ', '_')}")
        if self.dev.type == "cuda":  # the check's buffers / the fp32 reference leave cache the plan does not book
            torch.cuda.empty_cache()
        if self.grouped is not None:
            rungs = sorted(t for t in self.work if t >= self.grouped_min_t and self.work[t].pk is not None)
            self.log(LM.grouped_on_line(self.grouped_so, self.grouped_check, rungs))
            self.log(f"FEATURE-EFFECT name=v100-grouped active=1 path=grouped min_t={self.grouped_min_t} packs_in_flight={self.packs_in_flight} "
                     f"starts_per_layer={LM.GROUPED_STARTS} check=ok (live: packs_per_lookup / us_per_pack on the peer-roundclock line)")

    # ---------------------------------------------------------------------------------- one start for the whole pass (qwen-v100-1223)
    def _setup_one(self) -> None:
        """Open the one-start library (``formhp_v100_one.cu``), check it on this card against the FP32 reference of the checkpoint's bits, then time it against what serves today, rung by rung, in recorded
        graphs that go through the card's own layers: the faster one serves a rung. Everything before any graph is captured. No library, a check that fails, a card with fewer multiprocessors than the
        kernel has blocks: the four starts stay, by name."""
        LM = load_launch()
        self.one, self.one_words, self.one_rungs, self.one_check, self.one_us = None, None, frozenset(), "", {}
        mode, rungs = LM.one_mode(), sorted(t for t in self.work if t <= LM.ONE_MAX_T)
        sms = int(torch.cuda.get_device_properties(self.dev).multi_processor_count) if self.dev.type == "cuda" else 0
        why = f"{LM.ENV_ONE}=0" if mode == "0" else "no rung" if not rungs else f"{sms} multiprocessors, {LM.ONE_BLOCKS} blocks wait for each other" if sms < LM.ONE_BLOCKS else ""
        if why:
            self.log(f"{LM.ONE_MARK} OFF: {why} -- four starts a layer")
            return
        try:
            lib = LM.open_one_lib(self.log)
            self.one_words = torch.zeros(2, dtype=torch.int32, device=self.dev)
            wk = self.work_for(1)
            self._run_one(lib, wk, self.view(self.layers[0]), self.layers[0], torch.zeros(1, H, dtype=torch.bfloat16, device=self.dev), torch.full((1, K), -1, dtype=torch.int32, device=self.dev),
                          torch.zeros(1, K, dtype=torch.float32, device=self.dev))          # the module loads outside any capture; a window without a hit
            torch.cuda.synchronize(self.dev)
            self.one = lib
            self.one_check = self._check_one(rungs)
            self.one_rungs = frozenset(rungs) if mode == "all" else self._race_one(rungs)
        except Exception as exc:  # noqa: BLE001 -- named: the four starts stay
            self.one, self.one_rungs = None, frozenset()
            try:
                torch.cuda.synchronize(self.dev)
            except Exception as exc2:  # noqa: BLE001
                raise V100ExpertsError(f"the CUDA context died in the one-start pass's check: {type(exc2).__name__}: {exc2} (first error: {type(exc).__name__}: {exc})") from exc
            self.log(f"{LM.ONE_MARK} FALLBACK four starts: {type(exc).__name__}: {exc}")
        if self.dev.type == "cuda":  # the check's buffers, the reference and the race's graphs leave cache the plan does not book
            torch.cuda.empty_cache()
        if self.one is not None:
            on = sorted(self.one_rungs)
            self.log(f"{LM.ONE_MARK} ON at rows {_ranges(on) if on else 'none (nowhere the faster)'}: one start a layer instead of four, lib={os.path.basename(self.one.so)}; us a layer, four starts -> one: "
                     + (", ".join(f"{t} rows {a:.1f} -> {b:.1f}" for t, (a, b) in sorted(self.one_us.items())) or "not timed (all)") + f"; {self.one_check} ({LM.ENV_ONE}=0 = four starts)")

    def _run_one(self, lib, wk: DecodeWork, v: dict, layer: int, hh, ids, w) -> torch.Tensor:
        lib.run(ids, w, self.g2l[self.li[layer]], hh, v, wk.inter, self.one_words, wk.out, self.interleaved, wk.T)
        return wk.out

    def _one_takes(self, wk: DecodeWork, h, ids, w) -> bool:
        """A static decision when the pass is recorded: the rung won its race and the inputs are what the kernel reads."""
        return (not _ONE_ASIDE[0] and getattr(self, "one", None) is not None and wk.T in self.one_rungs and h.dtype == torch.bfloat16 and ids.dtype == torch.int32 and w.dtype == torch.float32
                and tuple(ids.shape) == (wk.T, K) and tuple(w.shape) == (wk.T, K) and tuple(h.shape) == (wk.T, H))

    def _routes(self, L: int, T: int, gen, *, share: Optional[float] = None, subset: Optional[Sequence[int]] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(rows, ids, weights) of a window: ten DIFFERENT experts a row, as a top-k gives them -- drawn from all 512, or with ``share`` of them on this card (``subset``: only on these)."""
        held = list(self.experts[L]) if subset is None else list(subset)
        foreign = sorted(set(range(E)) - set(self.experts[L]))
        ids = torch.empty(T, K, dtype=torch.int64)
        for t in range(T):
            n = None if share is None else min(len(held), int((torch.rand(K, generator=gen) < share).sum()))
            if n is None:
                ids[t] = torch.randperm(E, generator=gen)[:K]
            else:
                mine, other = torch.tensor(held)[torch.randperm(len(held), generator=gen)[:n]], torch.tensor(foreign or [0])[torch.randperm(max(1, len(foreign)), generator=gen)[:K - n]]
                row = torch.cat([mine, other, torch.full((max(0, K - n - other.numel()),), -1, dtype=torch.int64)])
                ids[t] = row[torch.randperm(K, generator=gen)]
        return (torch.randn(T, H, generator=gen).bfloat16().to(self.dev), ids.to(torch.int32).to(self.dev).contiguous(), (torch.rand(T, K, generator=gen) + 0.05).to(self.dev))

    def _check_one(self, rungs: Sequence[int]) -> str:
        """Against the FP32 reference of the checkpoint's bits (:meth:`_fp32_reference`), a row's relative error (its norm floored at the mean one): one row wholly on this card, a session's eight rows with
        a few hits, and with every lane a hit, the widest rung with half the lanes, one with masked rows, one without a hit. The limit is four times what FP16 weights leave (7e-4 for the four starts)."""
        L = next((x for x in self.layers if len(self.experts[x]) > 0), None)
        if L is None:
            return "check skipped (no layer holds an expert)"
        sub, gen, v, limit = list(self.experts[L])[:12], torch.Generator(device="cpu").manual_seed(23), self.view(L), 3e-3
        near = lambda t: next((r for r in rungs if r >= t), rungs[-1])  # noqa: E731
        worst, done = 0.0, []
        for T, share, masked in ((rungs[0], 1.0, False), (near(8), 0.15, False), (near(8), 1.0, False), (rungs[-1], 0.5, False), (near(16), 0.3, True), (near(8), 0.0, False)):
            h, ids, w = self._routes(L, T, gen, share=share, subset=sub)
            if masked:
                ids[T // 2:] = -1
            wk = self.work_for(T)
            wk.inter.fill_(float("nan"))                                # what an earlier call left must not stand in for a piece this one leaves out
            wk.out.fill_(float("nan"))
            got = self._run_one(self.one, wk, v, L, h, ids, w).clone()
            torch.cuda.synchronize(self.dev)
            ref = self._fp32_reference(L, sub, h, ids, w)
            norm = ref.norm(dim=1)
            err = float(((got - ref).norm(dim=1) / torch.clamp(norm, min=max(float(norm.mean()), 1e-12))).max())
            if not bool(torch.isfinite(got).all()) or not err < limit or self.one_words.tolist() != [0, 0]:
                raise V100ExpertsError(f"one-start pass: {T} rows, {share:.0%} of the lanes on this card{', half of the rows masked' if masked else ''}: a row's relative error {err:.2e} against FP32 (limit "
                                       f"{limit:.0e}), counters {self.one_words.tolist()} (0, 0 expected)")
            worst, _ = max(worst, err), done.append(T)
        return f"check ok against FP32 from the checkpoint's bits (layer {L}; rows {', '.join(str(t) for t in done)}): largest row error {worst:.1e} of {limit:.0e}"

    def _race_one(self, rungs: Sequence[int], passes: int = 24, replays: int = 7) -> frozenset:
        """-> the rungs the one start serves: us a layer of a recorded graph that goes through this card's layers one after the other (their weights cold), ten experts a row out of all 512, against what
        serves the rung today."""
        LM = load_launch()
        gen = torch.Generator(device="cpu").manual_seed(29)
        layers = [L for L in self.layers if len(self.experts[L]) > 0] or list(self.layers)
        timed = sorted({next((r for r in rungs if r >= t), rungs[-1]) for t in LM.ONE_RACE_T if t <= rungs[-1]} | {rungs[-1]})
        won: Dict[int, bool] = {}
        for T in timed:
            wk, us = self.work_for(T), []
            draws = [(layers[i % len(layers)], *self._routes(layers[i % len(layers)], T, gen)) for i in range(passes)]
            for one in (False, True):
                self.one_rungs = frozenset((T,)) if one else frozenset()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for L, h, ids, w in draws:
                        self.decode_into(wk, L, h, ids, w)
                ev = [torch.cuda.Event(enable_timing=True) for _ in range(replays + 1)]
                g.replay()
                for i, e in enumerate(ev):
                    e.record()
                    if i < replays:
                        g.replay()
                torch.cuda.synchronize(self.dev)
                us.append(sorted(a.elapsed_time(b) for a, b in zip(ev[:-1], ev[1:]))[replays // 2] * 1000.0 / passes)
                del g
            self.one_us[T], won[T] = (us[0], us[1]), us[1] < us[0]
        return frozenset(r for r in rungs if won[next((t for t in timed if t >= r), timed[-1])])

    def _grouped_warmup(self, lib) -> None:
        """Module load of the grouped library OUTSIDE any capture: all four starts once on one row with no lookup (every id -1: zero packs)."""
        wk = self.work_for(1)
        pk = self.pack_max.prefix(1)
        h = torch.zeros(1, H, dtype=torch.bfloat16, device=self.dev)
        ids = torch.full((1, K), -1, dtype=torch.int32, device=self.dev)
        w = torch.zeros(1, K, dtype=torch.float32, device=self.dev)
        self._run_grouped(lib, wk, pk, self.view(self.layers[0]), self.layers[0], h, ids, w, 0)
        torch.cuda.synchronize(self.dev)

    def _run_grouped(self, lib, wk: DecodeWork, pk: "DecodePackWork", v: dict, layer: int, hh, ids, w, stats_ptr: int):
        T = wk.T
        lib.plan(ids, self.g2l[self.li[layer]], hh, wk.xin, pk.rows, pk.experts, pk.sizes, pk.total, pk.lk_valid, stats_ptr, T)
        lib.w13(wk.xin, v["w13"], v["c13"], v["g13"], pk.rows, pk.experts, pk.sizes, pk.total, wk.inter, self.interleaved, self.packs_in_flight, T)
        lib.w2(wk.inter, v["w2"], v["c2"], v["g2"], pk.rows, pk.experts, pk.sizes, pk.total, pk.routed, self.packs_in_flight, T)
        lib.reduce(pk.routed, w, pk.lk_valid, wk.out, T)
        return wk.out

    def _grouped_takes(self, wk: DecodeWork, h, ids, w) -> bool:
        """Does this call take the grouped pass? A rung >= min_t with its pack buffers, the library armed, and the dtypes / shapes the kernels read (bf16 rows, int32 ids, fp32
        weights, [T, 10] contiguous): anything else keeps the lookup kernels -- a static decision at capture time, never data dependent."""
        return (getattr(self, "grouped", None) is not None and getattr(wk, "pk", None) is not None and wk.T >= self.grouped_min_t
                and h.dtype == torch.bfloat16 and ids.dtype == torch.int32 and w.dtype == torch.float32
                and tuple(ids.shape) == (wk.T, K) and tuple(w.shape) == (wk.T, K) and tuple(h.shape) == (wk.T, H))

    def _check_grouped(self) -> str:
        """Load-time check of the GROUPED pass on the card against the INDEPENDENT fp32 reference (``_fp32_reference``: checkpoint bits, never another variant), per token rel L2
        error (the norm floored at the mean token norm) < 2e-2, finite. Production mix: the lanes on held experts come from a subset of 8 held experts, the rest from experts
        this card does not hold, plus -1 lanes (masked verify rows). Rows: the smallest rung >= min_t and the top rung: (T_lo, held 0.5, last token foreign), (T_lo, 1.0), (T_lo,
        0.5 with 10 % -1 lanes), (T_top, 1.0: up to 40 packs per expert = through the packs-in-flight loop at 256 rows), (T_top, 0.5, last token foreign)."""
        L = next((x for x in self.layers if len(self.experts[x]) > 0), None)
        if L is None:
            return "check skipped (no layer holds an expert)"
        held_l = list(self.experts[L])
        sub_l = held_l[:8]
        sub = torch.tensor(sub_l, dtype=torch.int32, device=self.dev)
        hs = set(held_l)
        foreign = torch.tensor([e for e in range(E) if e not in hs] or [0], dtype=torch.int32, device=self.dev)
        rungs = sorted(t for t in self.work if t >= self.grouped_min_t and self.work[t].pk is not None)
        t_lo, t_top = rungs[0], rungs[-1]
        gen = torch.Generator(device="cpu").manual_seed(13)
        v = self.view(L)
        worst, worst_agg, done = 0.0, 0.0, []
        for T, share, last_foreign, neg in ((t_lo, 0.5, True, 0.0), (t_lo, 1.0, False, 0.0), (t_lo, 0.5, False, 0.1), (t_top, 1.0, False, 0.0), (t_top, 0.5, True, 0.0)):
            h = torch.randn(T, H, generator=gen).bfloat16().to(self.dev)
            hp = torch.randint(0, sub.numel(), (T, K), generator=gen)
            fp = torch.randint(0, foreign.numel(), (T, K), generator=gen)
            is_held = (torch.rand(T, K, generator=gen) < share)
            if last_foreign:
                is_held[-1] = False
            ids = torch.where(is_held.to(self.dev), sub[hp.to(self.dev)], foreign[fp.to(self.dev)]).contiguous()
            if neg > 0:
                ids = torch.where((torch.rand(T, K, generator=gen) < neg).to(self.dev), torch.full_like(ids, -1), ids).contiguous()
            w = (torch.rand(T, K, generator=gen) + 0.05).to(self.dev)
            wk = self.work_for(T)
            wk.inter.zero_()     # the stage outputs of earlier calls must not mask a start that skips packs
            wk.pk.routed.zero_()
            got = self._run_grouped(self.grouped, wk, wk.pk, v, L, h, ids, w, 0).clone()
            torch.cuda.synchronize(self.dev)
            ref = self._fp32_reference(L, sub_l, h, ids, w)
            nref = ref.norm(dim=1)
            floor = float(nref.mean()) if float(nref.mean()) > 0 else 1e-12
            err = float(((got.float() - ref).norm(dim=1) / torch.clamp(nref, min=floor)).max())
            agg = float((got.float() - ref).norm() / max(float(ref.norm()), 1e-12))
            worst, worst_agg = max(worst, err), max(worst_agg, agg)
            done.append(T)
            if not bool(torch.isfinite(got).all()) or not float(nref.max()) > 0 or err >= 2e-2:
                raise V100ExpertsError(f"grouped pass: output differs from the fp32 reference (checkpoint bits) at T={T} (held share {share}"
                                       f"{', foreign last token' if last_foreign else ''}{', 10% -1 lanes' if neg else ''}): worst token rel {err:.3e} (limit 2e-2), "
                                       f"all rel {agg:.3e}, reference scale {float(nref.max()):.3e}")
        return (f"check ok [grouped] vs fp32 from the checkpoint bits (layer {L}, 8 experts; T={'/'.join(str(t) for t in dict.fromkeys(done))}, held 0.5 with a foreign last token, "
                f"held 1.0, 10% -1 lanes): worst token rel {worst:.2e}, all rel {worst_agg:.2e} (limit 2e-2)")

    def grouped_fields(self, compute_ms_p50: Optional[float] = None, layers: int = 0, rounds: int = 0) -> Tuple[str, str]:
        """K1d: the grouped pass's live words for the peer's FEATURE-EFFECT line and the ``name=v100-grouped`` line -> (fields for ``peer-roundclock``, the full v100-grouped line
        body). Counters are the plan kernel's own (device int64 [3]: packs, valid lookups, layer calls) read ONCE per window (a 24-byte copy; the caller is the window flush, between
        rounds); the deltas since the last call give packs per layer call and per lookup. ``us_per_pack`` = the window's compute p50 per round / packs per round (an approximation
        while rounds below min_t mix in; the join2.py fit of compute against V100 lookups is the real Nutzenmass)."""
        path = "grouped" if getattr(self, "grouped", None) is not None else "lookup"
        base = getattr(self, "pack_max", None)
        packs = lookups = calls = 0
        if base is not None and path == "grouped":
            cur = [int(x) for x in base.stats.cpu().tolist()]
            prev = getattr(self, "_gstats_prev", [0, 0, 0])
            self._gstats_prev = cur
            packs, lookups, calls = cur[0] - prev[0], cur[1] - prev[1], cur[2] - prev[2]
        ppl = "-" if calls <= 0 else f"{packs / calls:.1f}"
        pplk = "-" if lookups <= 0 else f"{packs / lookups:.3f}"
        gr_rounds = (calls / layers) if layers > 0 and calls > 0 else 0.0
        upp = "-"
        if compute_ms_p50 is not None and gr_rounds > 0 and packs > 0:
            upp = f"{compute_ms_p50 * 1000.0 / (packs / gr_rounds):.2f}"
        words = (f"path={path} grouped_min_t={getattr(self, 'grouped_min_t', '-')} packs_per_layer={ppl} packs_per_lookup={pplk} us_per_pack={upp} "
                 f"grouped_layer_calls={calls}")
        fe = f"rounds_on_grouped={gr_rounds:.0f}" + (f" rounds={rounds}" if rounds else "")
        return words, f"active={1 if path == 'grouped' else 0} metric=us_per_pack {words} {fe}"

    # ------------------------------------------------------------------------------------------------ load
    def view(self, L: int) -> dict:
        a = self.off[L]
        b = a + 512
        return dict(w13=self.w13[a:b], w2=self.w2[a:b], c13=self.c13[a:b], c2=self.c2[a:b], g13=self.g13[a:b], g2=self.g2[a:b])

    #: bytes of ONE sub-slot per field (an expert = NSH sub-slots); the four VMM fields first
    PER_SUB = {"w13": 2560 * 40 * 4, "w2": 160 * 320 * 4, "c13": 160 * 320, "c2": 10 * 2560, "g13": 8, "g2": 4}
    VMM_FIELDS = ("w13", "w2", "c13", "c2")

    # -- v3 (S5b): memory follows the occupant (formhp_arena_vmm.ChunkLedger). No-ops while the arena is not on demand-committed VMM.
    def claim_slot(self, L: int, slot: int) -> int:
        vm = getattr(self, "vmm", None)
        if vm is None or not getattr(vm, "demand", False):
            return 0
        return load_vmm().claim_slot(vm, self.field_rows(L), int(slot), layer=int(L))

    def claim_slots(self, L: int, slots: Sequence[int]) -> int:
        """formhp-z2r5-1116 (Z2R-5, block landing): back the granules of SEVERAL slots of one layer in ONE call -- ``field_rows(L)`` is built once (not per slot), and the group is ONE account
        event ``land`` (slots = n, delta = the bytes newly backed, detail = every granule touched) with ONE log line instead of n. The ledger's reference counts stay PER SLOT (each slot's spans
        are claimed on their own, exactly as ``claim_slot`` does), so ``release_slots`` / ``release_slot`` of those slots count down the same way -- nothing about a later release changes.
        ALL OR NOTHING: a refused backing releases every span this call already claimed (the rollback ``claim_slot`` does for one slot) and raises; the account sees ``land_nack`` (delta 0).
        -> bytes newly backed."""
        vm = getattr(self, "vmm", None)
        if vm is None or not getattr(vm, "demand", False):
            return 0
        M = load_vmm()
        rows = self.field_rows(L)
        done: List[Tuple[str, int, int]] = []
        total = 0
        det: List[Tuple[str, int, int, int, int]] = []
        mark = M._trace_mark(vm)
        n = 0
        try:
            for s in slots:
                n += 1
                for f, lo, hi in M.slot_spans(vm, rows, int(s)):
                    total += vm.claim(f, lo, hi)
                    det.extend(getattr(vm.ledger, "last_detail", None) or [])
                    done.append((f, lo, hi))
        except Exception as exc:
            for f, lo, hi in done:
                vm.release(f, lo, hi)
            if isinstance(exc, M.ArenaCommitRefused) and vm.ledger is not None:
                vm.event("land_nack", int(L), n, 0, nack=str(exc)[:120])
            raise
        if vm.ledger is not None:
            vm.event("land", int(L), n, total, detail=det or None, window=M._trace_since(vm, mark))
        return total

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
        """v100lend-peer-1110: {field: (ptr of the layer's first sub-slot, bytes of ONE expert, cap)} of the VMM fields -- what ``formhp_peer_rows.register_geometry``
        turns into the lendable tails. None = this arena is not on VMM (nothing to lend)."""
        if getattr(self, "vmm", None) is None:
            return None
        a = self.off[L]
        return {f: (self.vmm.va(f, a * self.PER_SUB[f]), NSH * self.PER_SUB[f], int(self.cap[L])) for f in self.VMM_FIELDS}

    def vmm_geometry(self) -> dict:
        """The Join answer ``vram.geometry`` (contract 5.1) of this arena."""
        return load_vmm().geometry_dict(getattr(self, "vmm", None), getattr(self, "vmm_why", "not built"), nsh=NSH, per_sub=self.PER_SUB, vmm_fields=self.VMM_FIELDS,
                                        layers=[(L, self.off[L], self.cap[L]) for L in self.layers], expert_bytes=NSH * sum(self.PER_SUB.values()))

    def _alloc_prefill(self):
        S, dev = self.slab, self.dev
        rows = K * NSH * S
        self.pf_x = torch.zeros(4 * S, H, dtype=torch.float16, device=dev)
        self.pf_gu = None if self.interleaved else torch.empty(rows, 320, dtype=torch.float16, device=dev)
        self.pf_inter = torch.empty(rows, IS, dtype=torch.float16, device=dev)
        self.pf_y = torch.empty(rows, H, dtype=torch.float16, device=dev)
        self.pf_out16 = torch.empty(S, H, dtype=torch.float16, device=dev)
        self.pf_ar = torch.arange(rows, dtype=torch.int32, device=dev)
        self.pf_q = torch.arange(513, dtype=torch.int64, device=dev)
        self.pf_ar4 = torch.arange(NSH, dtype=torch.int32, device=dev)
        # formhp-xid31-1112: the occupied-only expansion's static tables (~0.3 MiB): occupancy per local slot (+ a dump entry), the projection selector per stored
        # position (w13: gate / up global by column, w2: the single global) and the e4m3 value table
        self.ex_occ = torch.zeros(512 // NSH + 1, dtype=torch.int32, device=dev)
        gate = getattr(self, "gcol_gate", None)
        if gate is None:     # the same formula as __init__'s (a caller that builds the prefill buffers on its own)
            gate = (((torch.arange(320, device=dev) >> 5) & 1) == 0) if getattr(self, "interleaved", False) else (torch.arange(320, device=dev) < IS)
        self.ex_sel13 = (~gate).to(torch.int32).repeat(160)                  # p = row * 320 + col: 0 = gate column (g13[:, 0]), 1 = up column (g13[:, 1])
        self.ex_sel2 = torch.zeros(10 * 2560, dtype=torch.int32, device=dev)
        self.ex_lut = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn).float().to(dev)
        if getattr(self, "pf_graph", False):
            # v100-prefill-graph-1109: the STATIC buffers of the captured prefill pieces (booked by prefill_graph_plan). Allocated once for S tokens;
            # a bucket B is the prefix view [:B] of each. Nothing here is allocated per piece, per window or inside a capture.
            self.pf_h = torch.zeros(S, H, dtype=torch.bfloat16, device=dev)      # the request rows (the piece wait writes the n hit rows)
            self.pf_ids = torch.zeros(S, K, dtype=torch.int32, device=dev)
            self.pf_w = torch.zeros(S, K, dtype=torch.float32, device=dev)
            self.pf_n = torch.zeros(1, dtype=torch.int32, device=dev)            # n_dev: the hit rows of THIS chunk (the piece wait writes it, 0 when drained)
            self.pf_out32 = torch.zeros(S, H, dtype=torch.float32, device=dev)   # the partial (put_pf reads the first n rows)
            self.pf_skey = torch.empty(rows, dtype=torch.int64, device=dev)
            self.pf_sidx = torch.empty(rows, dtype=torch.int64, device=dev)
            self.pf_rows_idx = torch.empty(rows, dtype=torch.int32, device=dev)
            self.pf_inv = torch.empty(rows, dtype=torch.int32, device=dev)
            self.pf_offs64 = torch.empty(513, dtype=torch.int64, device=dev)
            self.pf_offs = torch.empty(513, dtype=torch.int32, device=dev)
            self.pf_tok = torch.arange(S, dtype=torch.int32, device=dev)

    def _load_layer(self, L: int) -> None:
        ops, dev, t0 = self.ops, self.dev, time.time()
        raw = load_layer_raw(self.ckpt, L, self.experts[L])
        t_read = time.time() - t0
        v = self.view(L)
        n4 = NSH * len(self.experts[L])
        prep13 = torch.empty(n4, 160, 320, dtype=torch.float16, device=dev)
        prep2 = torch.empty(n4, 10, 2560, dtype=torch.float16, device=dev)
        for l, e in enumerate(self.experts[L]):
            self.claim_slot(L, l)      # v3: the slot is backed when its expert is placed (the spare slots stay uncommitted)
            g, u, d = raw[e]["gate_proj"], raw[e]["up_proj"], raw[e]["down_proj"]
            for nm, t in (("gate", g), ("up", u), ("down", d)):
                if (t["weight"].dtype != torch.uint8 or t["weight_scale"].dtype != torch.float8_e4m3fn
                        or t["weight_scale_2"].dtype != torch.float32 or t["weight_scale_2"].numel() != 1):
                    raise V100ExpertsError(f"layer {L} expert {e} {nm}: not ModelOpt NVFP4 (uint8 / e4m3 / fp32 scalar)")
                s2 = float(t["weight_scale_2"])
                if not (s2 > 0 and math.isfinite(s2)):
                    raise V100ExpertsError(f"layer {L} expert {e} {nm}: weight_scale_2 = {s2}")
            gg, gu, gd = (t["weight_scale_2"].reshape(()).to(dev) for t in (g, u, d))
            gw, uw, dw = (t["weight"].to(dev) for t in (g, u, d))
            gs, us, ds = (t["weight_scale"].to(dev) for t in (g, u, d))
            for s in range(NSH):
                slot = l * NSH + s
                r0, r1 = s * IS, (s + 1) * IS
                # W13: rows (gate shard, up shard) -- 1Cat's w13 order; e4m3 [320, 160]
                codes13 = _unpack_codes(torch.cat([gw[r0:r1], uw[r0:r1]], 0))
                sc13 = torch.cat([gs[r0:r1], us[r0:r1]], 0)
                f13 = sc13.float()
                f13[:IS] *= gg
                f13[IS:] *= gu
                p13 = ops.nvfp4_sm70_prepare(codes13, f13.half().t().contiguous(), 16, self.interleaved)
                v["w13"][slot].copy_(p13[0].view(2560, 40))
                prep13[slot] = p13[1].view(160, 320)
                v["c13"][slot] = sc13.view(torch.uint8).t().contiguous().view(-1)[self.perm13].view(160, 320)
                v["g13"][slot, 0] = gg
                v["g13"][slot, 1] = gu
                # W2: K = inter shard (bytes s*80:(s+1)*80), e4m3 [2560, 10]
                codes2 = _unpack_codes(dw[:, s * 80:(s + 1) * 80].contiguous())
                sc2 = ds[:, s * 10:(s + 1) * 10].contiguous()
                p2 = ops.nvfp4_sm70_prepare(codes2, (sc2.float() * gd).half().t().contiguous(), 16, False)
                v["w2"][slot].copy_(p2[0].view(160, 320))
                prep2[slot] = p2[1].view(10, 2560)
                v["c2"][slot] = sc2.view(torch.uint8).t().contiguous().view(-1)[self.perm2].view(10, 2560)
                v["g2"][slot, 0] = gd
                if self.meta is None:
                    self.meta = dict(w13=(int(p13[2][0]), int(p13[2][1])), w2=(int(p2[2][0]), int(p2[2][1])))
        del raw
        t_build = time.time() - t0 - t_read
        rep = self._check_layer(L, prep13, prep2)
        del prep13, prep2
        self.ptrs[L] = (ops.awq_moe_build_strided_ptrs(v["w13"], self.ws13, self.meta["w13"][0], self.meta["w13"][1], 512),
                        ops.awq_moe_build_strided_ptrs(v["w2"], self.ws2, self.meta["w2"][0], self.meta["w2"][1], 512))
        pm = getattr(self, "pmask", None)
        if pm is not None:      # formhp-v100arena-1112: this layer's table layout is recognised (or the boot stops by name), the masking is checked on the card once
            first = pm.stats["bound"] == 0
            pm.bind_layer(L, self.ptrs[L], tuple((t.data_ptr(), t.stride(0) * t.element_size()) for t in (v["w13"], v["w2"])), groups=512)
            if first:
                self.log(pm.effect_line(L, groups=512))
        rep.update(load_s=time.time() - t0, read_s=t_read, build_s=t_build)
        self.load_report[L] = rep

    def _check_layer(self, L: int, prep13: torch.Tensor, prep2: torch.Tensor) -> dict:
        """(c) per layer: codes valid for the raw reconstruction; prepare's fp16 scales, the prefill expansion and the
        decode (x16384) expansion all bit-equal to fp16(code x global) of the stored checkpoint codes. Raises by name."""
        ops, v, n4 = self.ops, self.view(L), NSH * len(self.experts[L])
        ex = self.experts[L]

        def fail(what, mask_per_slot):
            bad = torch.nonzero(mask_per_slot).flatten().tolist()
            names = sorted({ex[s // NSH] for s in bad})
            raise V100ExpertsError(f"layer {L} experts {names[:8]}{'...' if len(names) > 8 else ''}: {what} "
                                   f"({len(bad)} sub-expert slots)")

        c13, c2 = v["c13"][:n4], v["c2"][:n4]
        b13 = _bad_codes(c13).flatten(1).any(1)
        b2 = _bad_codes(c2).flatten(1).any(1)
        if bool(b13.any() | b2.any()):
            fail("e4m3 scale code with exponent 0 / sign / NaN (raw fast path cannot carry it)", b13 | b2)
        g13 = torch.where(self.gcol_gate[None, :], v["g13"][:n4, 0:1], v["g13"][:n4, 1:2])  # [n4, 320] global per column
        exp13 = (c13.view(torch.float8_e4m3fn).float() * g13[:, None, :]).half()
        exp2 = (c2.view(torch.float8_e4m3fn).float() * v["g2"][:n4, :, None]).half()
        m = (prep13 != exp13).flatten(1).any(1) | (prep2 != exp2).flatten(1).any(1)
        if bool(m.any()):
            fail("stored codes do not reproduce 1Cat's prepared fp16 scales", m)
        for fast in (False, True):
            ops.nvfp4_expand_raw_scales_sm70_out(self.ws13, v["c13"], v["g13"], self.interleaved, fast)
            ops.nvfp4_expand_raw_scales_sm70_out(self.ws2, v["c2"], v["g2"], False, fast)
            e13 = (exp13.float() * 16384.0).half() if fast else exp13
            e2 = (exp2.float() * 16384.0).half() if fast else exp2
            m = (self.ws13[:n4] != e13).flatten(1).any(1) | (self.ws2[:n4] != e2).flatten(1).any(1)
            if bool(m.any()):
                fail(f"raw {'decode' if fast else 'prefill'} expansion differs from fp16(code x global)", m)
            if not fast and expand_occ_on():
                # formhp-xid31-1112 (condition 2): the occupied-only kernel (the prefill pass's expansion since this commit) against the 1Cat op on the SAME card, on the occupied rows
                # (the layer's experts: slots [0, n4/NSH) are in g2l), bit for bit -- the Triton interpreter is the only place it ran before a boot
                self.ws13.zero_(), self.ws2.zero_()
                self.expand_window(v, self.g2l[self.li[L]])
                m = (self.ws13[:n4] != exp13).flatten(1).any(1) | (self.ws2[:n4] != exp2).flatten(1).any(1)
                if bool(m.any()):
                    fail("the occupied-only expansion kernel differs from fp16(code x global) (and so from the 1Cat op)", m)
                if not getattr(self, "_expand_occ_said", False):
                    self._expand_occ_said = True
                    self.log(f"[v100x] FEATURE-EFFECT name=v100-expand-occ metric=bit_diff_rows value=0 target=0 layer={L} rows={n4}: the occupied-only prefill scale expansion "
                             f"(a free slot's memory is never read: Xid 31 reader class) equals the 1Cat op bit for bit on this card; FLLIPER_FORMHP_V100_EXPAND_OCC=0 = the whole-window op")
        return dict(codes_ok=True, prepared_bitequal=True, prefill_expand_bitequal=True, decode_expand_bitequal=True)

    def _negative_control(self, L: int) -> dict:
        """(e) per layer: the raw ops read THESE codes / globals (decode and prefill), restore is bit-equal."""
        dev, v, e0 = self.dev, self.view(L), self.experts[L][0]
        others = [e for e in range(E) if e != e0][:K - 1]
        res = {}
        for name, T in (("decode", 1), ("prefill", DECODE_MAX_TOKENS + 1)):
            gen = torch.Generator().manual_seed(L)
            h = torch.randn(T, H, generator=gen).bfloat16().to(dev)
            ids = torch.tensor([[e0] + others] * T, dtype=torch.int64, device=dev)
            w = torch.full((T, K), 0.1, dtype=torch.float32, device=dev)
            y0 = self.partial(L, h, ids, w).clone()
            keep = v["c13"][0].clone()
            v["c13"][0] = torch.where((keep > 0x08) & (keep < 0x7E), keep + 1, keep)
            y1 = self.partial(L, h, ids, w).clone()
            v["c13"][0] = keep
            kg = v["g2"][0].clone()
            v["g2"][0] *= 2.0
            y2 = self.partial(L, h, ids, w).clone()
            v["g2"][0] = kg
            y3 = self.partial(L, h, ids, w)
            ok = (not torch.equal(y0, y1)) and (not torch.equal(y0, y2)) and torch.equal(y0, y3) and bool(y0.abs().sum() > 0)
            if not ok:
                raise V100ExpertsError(f"layer {L} expert {e0}: negative control failed on the {name} path "
                                       f"(code bump changes={not torch.equal(y0, y1)}, global x2 changes="
                                       f"{not torch.equal(y0, y2)}, restore bit-equal={torch.equal(y0, y3)})")
            res[f"negctl_{name}"] = True
        return res

    # ------------------------------------------------------------------------------------------------ compute
    def work_for(self, T: int) -> DecodeWork:
        """The static decode buffers of T tokens (created on first use, T <= DECODE_WORK_MAX_TOKENS)."""
        wk = self.work.get(T)
        if wk is None:
            base = getattr(self, "work_max", None)
            wk = self.work[T] = base.prefix(T) if base is not None and T <= base.T else DecodeWork(T, self.dev)
        return wk

    def holds(self, L: int) -> Sequence[int]:
        return self.experts[L]

    def partial(self, layer: int, h: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        """fp32 [T, 2560]: sum over this card's lookups of w * expert(h); foreign ids contribute exactly 0."""
        T = int(h.shape[0])
        if T == 0:
            return torch.zeros(0, H, dtype=torch.float32, device=self.dev)
        if T <= DECODE_MAX_TOKENS:
            return self.decode_into(self.work_for(T), layer, h, topk_ids, topk_w).clone()     # S5a: a stage chunk may have ANY T <= 16 rows (work_for makes / views it)
        return self._prefill(layer, h, topk_ids, topk_w)

    def partial_bf16(self, layer, h, topk_ids, topk_w) -> torch.Tensor:
        return self.partial(layer, h, topk_ids, topk_w).to(torch.bfloat16)

    def decode_into(self, wk: DecodeWork, layer: int, h: torch.Tensor, topk_ids: torch.Tensor,
                    topk_w: torch.Tensor) -> torch.Tensor:
        """The decode pass of ``wk.T`` tokens on the static buffers of ``wk``; returns ``wk.out`` (fp32 [T, 2560]).
        Where the one-start pass won its race (qwen-v100-1223, :meth:`_setup_one`; rungs up to 64 rows): ONE start from the ids to ``wk.out``. Else:
        From ``GROUPED_MIN_T`` rows on (rungs with pack buffers, library armed and checked): the GROUPED pass (K1, :meth:`_run_grouped`), also 4 starts. Below it:
        kernels: 1 pack (Triton) + W13+SwiGLU and W2+reduce over ALL occupied groups in ONE start each (formhp_v100_launch, mode ``all``) + 1 reduce
        (Triton) = 4 starts at every bucket; the named fallback ``chunk16`` is 2 starts per chunk of 16 virtual tokens through 1Cat's raw ops. No host sync, no data-dependent allocation: capture it in a CUDA graph per (layer, T)."""
        ops, v, T, G = self.ops, self.view(layer), wk.T, wk.G
        ids = topk_ids if topk_ids.is_contiguous() else topk_ids.contiguous()
        w = topk_w if topk_w.is_contiguous() else topk_w.contiguous()
        hh = h if h.is_contiguous() else h.contiguous()
        if self._one_takes(wk, hh, ids, w):
            return self._run_one(self.one, wk, v, layer, hh, ids, w)   # qwen-v100-1223: one start for the whole pass, from the ids to ``wk.out``
        if self._grouped_takes(wk, hh, ids, w):
            # formhp-v100grouped-1110 (K1c): rows >= GROUPED_MIN_T: plan (+ bf16 -> fp16) / W13 / W2 over the four quarters / reduce = 4 starts, the weights read once per
            # pack of <= 8 lookups; only static buffers (wk, wk.pk), no sync, no allocation: capturable per (layer, T) like the path below
            return self._run_grouped(self.grouped, wk, wk.pk, v, layer, hh, ids, w, int(wk.pk.stats.data_ptr()))
        _v100_decode_pack[(G,)](ids, w, self.g2l[self.li[layer]], hh, wk.ids, wk.wv, wk.xin, wk.gmeta, T,
                                TP=wk.tp, KK=K, NS=NSH, CP=64, HH=H, HB=4096, FB=wk.fb)
        if self.launch_mode == "all":
            # formhp-v100-launches-1107: ONE start per stage over all occupied groups (the loop bound is read from gmeta on the device), every bucket
            gg = min(G, self.launch_groups)
            self.launch.w13(wk.xin, v["w13"], v["c13"], v["g13"], wk.ids, wk.inter, wk.gmeta_last, self.interleaved, gg, G)
            self.launch.w2(wk.inter, v["w2"], v["c2"], v["g2"], wk.ids, wk.wv, wk.vout, wk.gmeta_last, gg, G)
        else:  # the named fallback: 1Cat's own ops in chunks of 16
            for p0, p in wk.chunks:
                idc = wk.ids[p0 * K:(p0 + p) * K]
                ops.nvfp4_moe_qpn_raw_w13_swiglu_batch_sm70_out(wk.inter[p0 * K:(p0 + p) * K], wk.xin[p0:p0 + p], v["w13"],
                                                                 v["c13"], v["g13"], idc, self.interleaved)
                ops.nvfp4_moe_qpn_raw_w2_reduce_sm70_out(wk.vout[p0:p0 + p], wk.inter[p0 * K:(p0 + p) * K], v["w2"], v["c2"],
                                                          v["g2"], idc, wk.wv[p0 * K:(p0 + p) * K].view(p, K))
        _v100_decode_reduce[(T, H // 512)](wk.vout, wk.gmeta, wk.out, HH=H, NS=NSH, BLOCK=512)
        return wk.out

    def expand_window(self, v: dict, g2l_row: torch.Tensor) -> None:
        """The prefill scale expansion of ONE layer's window into ``ws13`` / ``ws2``. formhp-xid31-1112: only the rows of slots a published expert stands on are read
        (``g2l_row`` = the expert map the pass routes with); a free slot's memory is never touched -- the whole-window op read it, and the swap thread un-sinks a free slot's
        granules while it lands an expert there. Decommits (COMMIT's outgoing experts, end_job's failed slots) are the same class: a slot leaves ``g2l`` (stream-ordered)
        and only then is released behind a fence, so no reader of the next pass sees it. Static shapes, no host sync, capturable."""
        if not expand_occ_on():
            self._occ_of = None
            self.ops.nvfp4_expand_raw_scales_sm70_out(self.ws13, v["c13"], v["g13"], self.interleaved, False)
            self.ops.nvfp4_expand_raw_scales_sm70_out(self.ws2, v["c2"], v["g2"], False, False)
            return
        occupancy_into(self.ex_occ, g2l_row)
        self._occ_of = int(g2l_row.data_ptr())      # Review A1 (12.11.): the pass's pointer masks (_pass_ptrs) take THIS occupancy -- one Triton start per layer, not two
        B = EXPAND_B
        _v100_expand_codes_occ[(512, triton.cdiv(160 * 320, B))](v["c13"], v["g13"], self.ex_sel13, self.ex_lut, self.ex_occ, self.ws13, 160 * 320, GS=2, NS=NSH, B=B)
        _v100_expand_codes_occ[(512, triton.cdiv(10 * 2560, B))](v["c2"], v["g2"], self.ex_sel2, self.ex_lut, self.ex_occ, self.ws2, 10 * 2560, GS=1, NS=NSH, B=B)

    def _pass_ptrs(self, layer: int, g2l_row: torch.Tensor):
        """formhp-v100arena-1112 (Auflage B): the pointer tables the 1Cat grouped GEMMs of this prefill pass get. With the mask (the default): every group whose slot no published expert
        stands on (``g2l_row`` = the expert map the pass routes with) points to the always-mapped DUMMY sub-slot, so a GEMM that touches an EMPTY group never reads a free (possibly
        unmapped) slot. One small Triton start into the booked scratch tables: static shapes, no host sync, no allocation of its own (the occupancy's temporaries come from the graph pool
        like ``expand_window``'s): capturable in the prefill pieces. Without the mask (switch off / a stub without one): the layer's own table."""
        pm = getattr(self, "pmask", None)
        if pm is None:
            return self.ptrs[layer]
        # Review A1: ``expand_window`` just computed the occupancy of THIS g2l row into ``ex_occ`` (same stream, back to back): reuse it (both masks then agree on one view of the row); only
        # with FLLIPER_FORMHP_V100_EXPAND_OCC=0 (the whole-window op computes none) or another row is it computed here
        if getattr(self, "_occ_of", None) != int(g2l_row.data_ptr()):
            occupancy_into(self.ex_occ, g2l_row)
        self._occ_of = None
        return pm.apply(self.ptrs[layer], self.ex_occ)

    def _prefill(self, layer, h, topk_ids, topk_w) -> torch.Tensor:
        v = self.view(layer)
        g2l = self.g2l[self.li[layer]]
        self.expand_window(v, g2l)
        p13, p2 = self._pass_ptrs(layer, g2l)
        return self._prefill_loop(g2l, p13, p2, h, topk_ids, topk_w)

    def window_ptrs(self, v: dict) -> tuple:
        """formhp-pf2b-v100fixed-1125 (190): the pointer tables of a window of 512 sub-slots that is NOT a layer's arena view (plain device
        memory in the arena's field shapes, ``V100Ingest.alloc_stage_view``) -- built exactly as a layer's (``load_layer``)."""
        return (self.ops.awq_moe_build_strided_ptrs(v["w13"], self.ws13, self.meta["w13"][0], self.meta["w13"][1], 512),
                self.ops.awq_moe_build_strided_ptrs(v["w2"], self.ws2, self.meta["w2"][0], self.meta["w2"][1], 512))

    def prefill_window(self, v: dict, g2l_row: torch.Tensor, ptrs: tuple, h, topk_ids, topk_w) -> torch.Tensor:
        """formhp-pf2b-v100fixed-1125 (190): :meth:`_prefill` over ONE such window. ``g2l_row`` [E] maps an expert to its slot in THIS window
        (-1 = not here: its routes contribute nothing, as for an expert a layer's view does not hold); every slot of the window a route can
        reach is filled, so the tables are used unmasked (the mask only protects unmapped arena slots). The scales are expanded per call into
        the shared ``ws13`` / ``ws2``, as for a layer."""
        self.expand_window(v, g2l_row)
        self._occ_of = None
        return self._prefill_loop(g2l_row, ptrs[0], ptrs[1], h, topk_ids, topk_w)

    def _prefill_loop(self, g2l, p13, p2, h, topk_ids, topk_w) -> torch.Tensor:
        """The slab loop of a prefill pass: routes by ``g2l``, GEMMs through the pointer tables ``p13`` / ``p2`` (the scales stand expanded)."""
        ops, dev = self.ops, self.dev
        T = int(h.shape[0])
        out = torch.empty(T, H, dtype=torch.float32, device=dev)
        for t0 in range(0, T, self.slab):
            S = min(self.slab, T - t0)
            rows = K * NSH * S
            self.pf_x[:S].copy_(h[t0:t0 + S])
            local = _local_slots(g2l, topk_ids[t0:t0 + S]).view(S, K)
            valid = local >= 0
            vm = valid[:, :, None].expand(S, K, NSH).reshape(-1)
            sub = (local[:, :, None] * NSH + self.pf_ar4).reshape(-1)
            ws = torch.where(valid[:, :, None], topk_w[t0:t0 + S].float()[:, :, None], 0.0).expand(S, K, NSH).reshape(S, K * NSH)
            key = torch.where(vm, sub.to(torch.int64), 512)
            skey, sidx = torch.sort(key, stable=True)
            rows_idx = (sidx // (K * NSH)).to(torch.int32)
            offs64 = torch.searchsorted(skey, self.pf_q)
            offs = offs64.to(torch.int32)
            inv = torch.empty(rows, dtype=torch.int32, device=dev)
            inv.scatter_(0, sidx, self.pf_ar[:rows])
            inv = torch.where(vm, inv, rows).view(S, K * NSH)
            inter = self.pf_inter[:rows]
            if self.interleaved:
                ops.nvfp4_moe_indexed_fused_swiglu_sm70_out(inter, self.pf_x[:4 * S], rows_idx, offs, self.dense_ids,
                                                            p13[0], p13[1], 512, 2560, 320, 16)
            else:
                gu = self.pf_gu[:rows]
                ops.nvfp4_moe_indexed_dense_stage_sm70_out(gu, self.pf_x[:4 * S], rows_idx, offs, self.dense_ids,
                                                           p13[0], p13[1], 512, 2560, 320, 16)
                _v100_swiglu_bounded[(triton.cdiv(rows, 16),)](gu, inter, offs, NI=IS, RB=16)
            y = self.pf_y[:rows]
            ops.nvfp4_moe_dense_stage_sm70_out(y, inter, offs, self.dense_ids, p2[0], p2[1], 512, 160, 2560, 16)
            o16 = self.pf_out16[:S]
            _unpermute(y, ws, inv, offs64, K * NSH, o16)  # fp32 accumulation, rows >= offs[512] skipped
            out[t0:t0 + S].copy_(o16)
        return out

    def prefill_into(self, layer: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, n_dev: torch.Tensor,
                     g2l: torch.Tensor) -> torch.Tensor:
        """v100-prefill-graph-1109: the prefill pass of ONE chunk at the FIXED width B = ``h.shape[0]`` (a bucket of the prefill ladder), for a CUDA graph
        piece (layer, B). The loop body of :meth:`_prefill` with every shape static: ``h`` / ``ids`` / ``w`` are the prefix views [:B] of the static
        request buffers (``pf_h`` ...), the real rows are the first ``n_dev`` (a device scalar the receive kernel writes; rows [n, B) hold whatever the
        last window left there). Rows >= n are MASKED: they route nowhere (key 512, weight 0), sort last and the grouped GEMMs, which run over ``offs``
        only, never see them. ``g2l`` is the expert map this pass reads (the prefill view of a mirror holder, else the decode view): passed in, so the
        capture bakes in the right tensor. No host sync, no data-dependent shape and no allocation of the static buffers: capture per (layer, B).
        Returns ``pf_out32[:B]`` (fp32; rows >= n are zero)."""
        if not getattr(self, "pf_graph", False):
            raise V100ExpertsError("prefill_into: the static prefill buffers are not allocated (prefill_graph=False)")
        ops, v = self.ops, self.view(layer)
        B = int(h.shape[0])
        if not 1 <= B <= self.slab:
            raise V100ExpertsError(f"prefill_into: width {B} outside 1..{self.slab}")
        rows = K * NSH * B
        self.expand_window(v, g2l[self.li[layer]])
        p13, p2 = self._pass_ptrs(layer, g2l[self.li[layer]])
        ok = self.pf_tok[:B] < n_dev                                        # [B] bool, the real rows of this chunk
        self.pf_x[:B].copy_(h)
        idx = torch.where(ok[:, None], ids, 0).reshape(-1).long()           # a masked row looks up expert 0 (always in range), then routes nowhere
        local = g2l[self.li[layer]].index_select(0, idx).view(B, K)
        valid = (local >= 0) & ok[:, None]
        vm = valid[:, :, None].expand(B, K, NSH).reshape(-1)
        sub = (local[:, :, None] * NSH + self.pf_ar4).reshape(-1)
        ws = torch.where(valid[:, :, None], w.float()[:, :, None], 0.0).expand(B, K, NSH).reshape(B, K * NSH)
        key = torch.where(vm, sub.to(torch.int64), 512)
        skey, sidx = self.pf_skey[:rows], self.pf_sidx[:rows]
        torch.sort(key, stable=True, out=(skey, sidx))
        self.pf_rows_idx[:rows].copy_(torch.div(sidx, K * NSH, rounding_mode="floor"))
        torch.searchsorted(skey, self.pf_q, out=self.pf_offs64)
        self.pf_offs.copy_(self.pf_offs64)
        offs, offs64 = self.pf_offs, self.pf_offs64
        inv = self.pf_inv[:rows]
        inv.scatter_(0, sidx, self.pf_ar[:rows])
        inv.masked_fill_(~vm, rows)
        inv = inv.view(B, K * NSH)
        inter = self.pf_inter[:rows]
        if self.interleaved:
            ops.nvfp4_moe_indexed_fused_swiglu_sm70_out(inter, self.pf_x[:4 * B], self.pf_rows_idx[:rows], offs, self.dense_ids,
                                                        p13[0], p13[1], 512, 2560, 320, 16)
        else:
            gu = self.pf_gu[:rows]
            ops.nvfp4_moe_indexed_dense_stage_sm70_out(gu, self.pf_x[:4 * B], self.pf_rows_idx[:rows], offs, self.dense_ids,
                                                       p13[0], p13[1], 512, 2560, 320, 16)
            _v100_swiglu_bounded[(triton.cdiv(rows, 16),)](gu, inter, offs, NI=IS, RB=16)
        y = self.pf_y[:rows]
        ops.nvfp4_moe_dense_stage_sm70_out(y, inter, offs, self.dense_ids, p2[0], p2[1], 512, 160, 2560, 16)
        o16 = self.pf_out16[:B]
        _unpermute(y, ws, inv, offs64, K * NSH, o16)
        out = self.pf_out32[:B]
        out.copy_(o16)
        return out


# ======================================================================================================================================
# formhp-v100-generic-1106: the GROUPED form of the NVFP4 provider -- any geometry (hidden / inter / experts / top_k from the checkpoint)
# ======================================================================================================================================
# Kernels: 1Cat ``nvfp4_sm70_prepare`` (nibble repack, any [K, N]) + ``nvfp4_moe_dense_stage_sm70_out`` (TurboMind grouped GEMM with k / n /
# num_experts as PARAMETERS; measured 06.11. on hidden 2048 / inter 768: bit-near the per-expert gemm, no NaN). The raw-scale ops of the
# fast form (nvfp4_expand_raw_scales_sm70_out, nvfp4_moe_indexed_dense_stage_sm70_out) insist on the Qwen3.8 shape (measured: "scale
# shape mismatch", "exact Qwen3.8 [tokens, 2560] input is required"), so this form expands the stored e4m3 codes itself (Triton, LUT +
# fp32 product, round-to-nearest-even to fp16 -- the same arithmetic as the fp16 scales handed to prepare, checked BIT-EQUAL per expert at
# load) into a transient workspace per call, gathers the input rows (index_select) and reduces the weighted partial in fp32 in a fixed
# order (deterministic). Storage = the checkpoint's bytes: repacked e2m1 nibbles, e4m3 block-scale codes (permuted into prepare's scale
# order, the permutation measured), fp32 globals. No host sync on the compute path (CUDA-graph capturable).
@triton.jit
def _v100_expand_codes(codes, glob, sel, lut, out, P, GS: tl.constexpr, B: tl.constexpr):
    """out[e, p] = fp16(lut[codes[e, p]] * glob[e, sel[p]]) -- the e4m3 code's value x its projection's fp32 global."""
    e = tl.program_id(0)
    pb = tl.program_id(1) * B + tl.arange(0, B)
    m = pb < P
    c = tl.load(codes + e * P + pb, mask=m, other=0).to(tl.int32)
    v = tl.load(lut + c, mask=m, other=0.0)
    s = tl.load(sel + pb, mask=m, other=0)
    g = tl.load(glob + e * GS + s, mask=m, other=0.0)
    tl.store(out + e * P + pb, (v * g).to(tl.float16), mask=m)


@triton.jit
def _v100_expand_codes_occ(codes, glob, sel, lut, occ, out, P, GS: tl.constexpr, NS: tl.constexpr, B: tl.constexpr):
    """formhp-xid31-1112: ``_v100_expand_codes`` for the rows of OCCUPIED slots only. ``occ[e // NS] != 0`` = a published expert stands on that slot; for the other rows
    every load is masked off, so the kernel NEVER TOUCHES the memory of a free slot (a free slot's granules are a sink page, and the swap thread un-sinks them
    while it lands an expert there: a reader on the compute stream inside that window faults, Xid 31 FAULT_PDE READ). The occupied rows are bit-identical to
    ``_v100_expand_codes`` (and, for the Qwen3.8 raw form, to the 1Cat op: check (c) proves op == fp16(code x global)); the other rows of the workspace keep what they
    held -- no consumer reads them (routes only ever point at published slots)."""
    e = tl.program_id(0)
    pb = tl.program_id(1) * B + tl.arange(0, B)
    live = tl.load(occ + e // NS) != 0
    m = (pb < P) & live
    c = tl.load(codes + e * P + pb, mask=m, other=0).to(tl.int32)
    v = tl.load(lut + c, mask=m, other=0.0)
    s = tl.load(sel + pb, mask=m, other=0)
    g = tl.load(glob + e * GS + s, mask=m, other=0.0)
    tl.store(out + e * P + pb, (v * g).to(tl.float16), mask=m)


EXPAND_B = 1024


def expand_occ_on() -> bool:
    """formhp-xid31-1112: the prefill / grouped scale expansion reads only occupied slots (default ON; ``FLLIPER_FORMHP_V100_EXPAND_OCC=0`` = the old whole-window op, named)."""
    return os.environ.get("FLLIPER_FORMHP_V100_EXPAND_OCC", "1").strip().lower() not in ("0", "off", "false", "no")


def occupancy_into(occ: torch.Tensor, g2l_row: torch.Tensor) -> torch.Tensor:
    """occ[s] = 1 for every local slot s that a published expert (g2l_row >= 0) stands on, else 0; the last entry is a dump for 'no slot'. Static shapes, no host sync,
    capturable (``torch.where`` / ``.long()`` make small TEMPORARIES, [E] int32 / int64 -- inside a graph capture they come from the graph's pool, outside from the allocator;
    the persistent buffer ``occ`` itself is allocated once at init): the same ``g2l`` row the pass routes with, so the rows the expansion fills are exactly the rows the pass
    can read."""
    dump = occ.numel() - 1
    occ.zero_()
    occ.index_fill_(0, torch.where((g2l_row >= 0) & (g2l_row < dump), g2l_row, dump).long(), 1)
    return occ


# ======================================================================================================================================
# formhp-v100arena-1112 (Auflage B): the pointer tables of the 1Cat grouped GEMMs, masked by occupancy
# ======================================================================================================================================
MASK_B = 1024


def ptr_mask_on() -> bool:
    """formhp-v100arena-1112: the GEMMs' pointer tables are masked by occupancy (default ON; ``FLLIPER_FORMHP_V100_PTR_MASK=0`` = the plain tables, named)."""
    return os.environ.get("FLLIPER_FORMHP_V100_PTR_MASK", "1").strip().lower() not in ("0", "off", "false", "no")


@triton.jit
def _v100_mask_ptrs(base, live, occ, dummy, W, STEP: tl.constexpr, NS: tl.constexpr, B: tl.constexpr):
    """live[w] = base[w] for every int64 word of a strided pointer table, except the POINTER word of group g (w == g * STEP) whose slot is not occupied (``occ[g // NS] == 0``):
    that one is the address in ``dummy[0]`` (an always-mapped dummy sub-slot). The other words of an entry (the stride) are copied. The ``occ`` load is masked off for the
    non-pointer words; nothing here reads the arena."""
    w = tl.program_id(0) * B + tl.arange(0, B)
    inb = w < W
    isptr = (w % STEP) == 0
    o = tl.load(occ + (w // STEP) // NS, mask=inb & isptr, other=1)
    v = tl.load(base + w, mask=inb, other=0)
    d = tl.load(dummy)
    tl.store(live + w, tl.where(isptr & (o == 0), d, v), mask=inb)


class ArenaPtrMask:
    """The masked pointer tables of one card's 1Cat grouped GEMMs (``nvfp4_moe_indexed_dense_stage_sm70_out`` / ``..._fused_swiglu`` / ``nvfp4_moe_dense_stage_sm70_out``).

    The GEMMs run over every group (``dense_ids = arange``) with ``ptrs[layer]`` = ``awq_moe_build_strided_ptrs`` over the arena window: group g's weights are the arena's sub-slot g, FREE
    or not. What the GEMM does with a group that owns no rows (read at the public 1Cat source, github.com/1CatAI/1Cat-vLLM @ bcd581d2, Apache-2.0, 12.11.; the image's .so may be
    another build): ``csrc/sm70_turbomind/ops/awq_sm70_gemm.cu`` ``nvfp4_moe_gemm_sm70_out_impl`` -> TurboMind ``gemm_kernel``; the scheduler gives an empty group a padded tile with
    ``M = 0`` and ``gemm_universal.h:114`` returns (``offset_m >= M``: "empty tile") BEFORE ``resolve_op<OperandB>`` -- so that build never dereferences an empty group's table entry.
    This mask is the second line behind it (another build, another route, a refactor of the GEMM): a free slot may be unmapped while the swap thread lands an expert beside it (Xid 31
    FAULT_PDE READ, boot hf6z), and a read of one cannot be allowed to depend on a kernel detail we do not own. So the
    table a pass hands to the GEMM is the layer's table with the entry of every UNOCCUPIED group redirected to ONE dummy sub-slot (the ``DUMMY_SLOT`` pattern of the padded-sequence
    pools: a reserved, always-backed slot that stands in for nothing): a GEMM then never meets a free slot's address, whatever it does with an empty group.

    The scale tables (``ps``) point into the shared workspace (``ws13`` / ``ws2``), always mapped: untouched. The table layout (an array of 16-byte ``StridedPtr`` {void* ptr; int stride; pad}, ``awq_moe_fill_strided_ptrs_kernel`` in the same file) is taken from that source, but
    the image's build is not verified from here, so :meth:`bind_layer` RECOGNISES it at boot (``words[g * step] == window base + g * stride`` for every group, every layer) and refuses by name when it differs -- a mask applied to a layout it
    misreads would be a silent hole. Allocations (booked as ``ptr_dummy``): the zero-filled dummy sub-slots, the scratch tables of the masked copies, the two dummy addresses."""

    def __init__(self, dev, *, groups: int, ns: int, w13_bytes: int, w2_bytes: int):
        self.dev, self.groups, self.ns = torch.device(dev), int(groups), int(ns)
        if self.groups < 1 or self.ns < 1 or int(w13_bytes) % 4 or int(w2_bytes) % 4:
            raise V100ExpertsError(f"ArenaPtrMask: groups {groups} / ns {ns} / dummy bytes {w13_bytes}, {w2_bytes} are not usable")
        self.booked = ptr_mask_bytes(w13_bytes, w2_bytes, groups)
        self.dummy = (torch.zeros(int(w13_bytes) // 4, dtype=torch.int32, device=self.dev), torch.zeros(int(w2_bytes) // 4, dtype=torch.int32, device=self.dev))
        self.addr = torch.tensor([t.data_ptr() for t in self.dummy], dtype=torch.int64, device=self.dev)
        self._used = int(w13_bytes) + int(w2_bytes) + 2 * 8
        self.step: Optional[int] = None
        self._scratch: List[Optional[torch.Tensor]] = [None, None]
        self.stats = {"bound": 0, "applied": 0}

    @staticmethod
    def _words(tab: torch.Tensor) -> torch.Tensor:
        if not tab.is_contiguous():
            raise V100ExpertsError("ArenaPtrMask: the pointer table is not contiguous")
        try:
            return tab.view(torch.int64).reshape(-1)
        except RuntimeError as exc:
            raise V100ExpertsError(f"ArenaPtrMask: the pointer table ({tab.dtype}, {tuple(tab.shape)}) is not a whole number of 64-bit words ({exc})") from exc

    def bind_layer(self, L: int, ptrs, bases, *, groups: Optional[int] = None) -> None:
        """Recognise layer ``L``'s tables (``ptrs`` = ((w13 table, w13 scale table), (w2 table, w2 scale table)); ``bases`` = ((window ptr, bytes between two groups) of w13, of w2))
        and prepare the scratch. BOOT only: it syncs. The first layer also runs :meth:`_selfcheck` (the masking itself, on the card)."""
        n = self.groups if groups is None else int(groups)
        for i, (tab, (ptr, stride)) in enumerate(zip((ptrs[0][0], ptrs[1][0]), bases)):
            words = self._words(tab)
            step = words.numel() // n if n else 0
            if step < 1 or step * n != words.numel():
                raise V100ExpertsError(f"ArenaPtrMask layer {L}: the {'w13' if i == 0 else 'w2'} pointer table has {words.numel()} int64 words for {n} groups -- not a whole number per group; "
                                       f"FLLIPER_FORMHP_V100_PTR_MASK=0 runs the plain tables (named)")
            want = int(ptr) + torch.arange(n, dtype=torch.int64, device=words.device) * int(stride)
            if not torch.equal(words[::step][:n], want):
                raise V100ExpertsError(f"ArenaPtrMask layer {L}: the {'w13' if i == 0 else 'w2'} pointer table is not 'entry g = window base + g * stride' with {step} words per entry "
                                       f"(first words {[int(x) for x in words[:4].tolist()]}, expected {[int(x) for x in want[:2].tolist()]}...): the layout is not the one the mask knows; "
                                       f"FLLIPER_FORMHP_V100_PTR_MASK=0 runs the plain tables (named)")
            if self.step is None:
                self.step = step
            elif self.step != step:
                raise V100ExpertsError(f"ArenaPtrMask layer {L}: {step} words per entry, the other tables had {self.step}")
            if self._scratch[i] is None:
                size = tab.numel() // n * self.groups          # elements of the table of the LARGEST group count this mask serves
                if self._used + size * tab.element_size() > self.booked:
                    raise V100ExpertsError(f"ArenaPtrMask: the scratch pointer table needs {size * tab.element_size()} B more than the {self.booked - self._used} B left of the booked "
                                           f"{self.booked} B (plan item ptr_dummy)")
                self._used += size * tab.element_size()
                self._scratch[i] = torch.zeros(size, dtype=tab.dtype, device=self.dev)
        if self.stats["bound"] == 0:
            self._selfcheck(ptrs, n)
        self.stats["bound"] += 1

    def _live(self, i: int, tab: torch.Tensor) -> torch.Tensor:
        sc = self._scratch[i]
        if sc is None or tab.numel() > sc.numel():
            raise V100ExpertsError(f"ArenaPtrMask: a table of {tab.numel()} elements was never bound (scratch {None if sc is None else sc.numel()})")
        return sc[:tab.numel()].view(tab.shape)

    def apply(self, ptrs, occ: torch.Tensor):
        """The masked tables of one pass: ((w13 table, w13 scale table), (w2 table, w2 scale table)) with ``occ[s] != 0`` = a published expert stands on slot s (``occupancy_into``).
        Two small Triton starts into the scratch tables, static shapes, nothing allocated."""
        out = []
        for i, (tab, sc_tab) in enumerate(ptrs):
            live = self._live(i, tab)
            base_w, live_w = self._words(tab), self._words(live)
            W = int(base_w.numel())
            _v100_mask_ptrs[(triton.cdiv(W, MASK_B),)](base_w, live_w, occ, self.addr[i:i + 1], W, STEP=int(self.step), NS=self.ns, B=MASK_B)
            out.append((live, sc_tab))
        self.stats["applied"] += 1
        return tuple(out)

    def _selfcheck(self, ptrs, n: int) -> None:
        """BOOT, once: the kernel against the table on the card -- nothing occupied: every pointer word is the dummy address and every other word is the table's; everything occupied:
        the live table is the layer's table word for word. Raises by name."""
        step = int(self.step)
        for full in (False, True):
            occ = torch.full((n // self.ns + 1,), 1 if full else 0, dtype=torch.int32, device=self.dev)
            res = self.apply(ptrs, occ)
            for i, ((tab, _), (live, _)) in enumerate(zip(ptrs, res)):
                bw, lw = self._words(tab), self._words(live)
                if full:
                    ok = torch.equal(lw, bw)
                else:
                    other = (torch.arange(bw.numel(), device=bw.device) % step) != 0
                    ok = torch.equal(lw[0::step][:n], self.addr[i].expand(n)) and torch.equal(lw[other], bw[other])
                if not ok:
                    raise V100ExpertsError(f"ArenaPtrMask self-check: with {'every' if full else 'no'} slot occupied the masked {'w13' if i == 0 else 'w2'} table is wrong "
                                           f"(it must be {'the layer table' if full else 'all dummy pointers'})")

    def effect_line(self, L: int, groups: Optional[int] = None) -> str:
        n = self.groups if groups is None else int(groups)
        return (f"[v100x] FEATURE-EFFECT name=v100-ptr-mask metric=free_group_ptr_leaks value=0 target=0 layer={L} groups={n} words_per_entry={self.step}: the 1Cat GEMMs' pointer tables "
                f"are masked by occupancy (a free slot's address never reaches the GEMM: Xid 31 reader class); the layout was recognised and the masking checked on this card "
                f"(none occupied = all dummy, all occupied = the layer table); FLLIPER_FORMHP_V100_PTR_MASK=0 = the plain tables")


@triton.jit
def _v100_swiglu_rows(gu, inter, offs, cap, NI: tl.constexpr, RB: tl.constexpr, CB: tl.constexpr):
    """inter[r, c] = fp16(silu(fp32 gate[r, c]) * fp32 up[r, c]) for rows r < offs[cap] (the valid routes); others untouched."""
    r = tl.program_id(0) * RB + tl.arange(0, RB)[:, None]
    col = tl.program_id(1) * CB + tl.arange(0, CB)[None, :]
    nvalid = tl.load(offs + cap)
    if tl.program_id(0) * RB < nvalid:
        mk = (r < nvalid) & (col < NI)
        gt = tl.load(gu + r * (2 * NI) + col, mask=mk, other=0.0).to(tl.float32)
        up = tl.load(gu + r * (2 * NI) + NI + col, mask=mk, other=0.0).to(tl.float32)
        tl.store(inter + r * NI + col, (gt / (1.0 + tl.exp(-gt)) * up).to(tl.float16), mask=mk)


@triton.jit
def _v100_unpermute_fp32(y, inv, ws, out, nvalid_ptr, KK: tl.constexpr, HH, BLOCK: tl.constexpr):
    """out[t, cols] = sum_j ws[t, j] * y[inv[t, j], cols] in fp32, j in fixed order; inv >= offs[cap] (a foreign route) adds 0."""
    t = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mk = col < HH
    nvalid = tl.load(nvalid_ptr)
    acc = tl.zeros((BLOCK,), tl.float32)
    for j in tl.static_range(KK):
        r = tl.load(inv + t * KK + j)
        wv = tl.load(ws + t * KK + j)
        ok = r < nvalid
        v = tl.load(y + r.to(tl.int64) * HH + col, mask=mk & ok, other=0.0).to(tl.float32)
        acc += tl.where(ok, wv, 0.0) * v
    tl.store(out + t * HH + col, acc, mask=mk)


def grouped_vram_plan(geom, caps: Mapping[int, int], prefill_slab_tokens: int = 2048) -> Dict[str, int]:
    """Bytes of the grouped form: arena (slots x expert bytes) + the shared fp16 scale workspace (largest layer) + slab buffers."""
    H, I, K = int(geom.hidden), int(geom.inter), int(geom.top_k)
    slot = H * 2 * I // 2 + I * H // 2 + (H // 16) * 2 * I + (I // 16) * H + 3 * 4
    slots = sum(int(c) for c in caps.values())
    mx = max([int(c) for c in caps.values()] or [0])
    ws = mx * ((H // 16) * 2 * I + (I // 16) * H) * 2
    S = int(prefill_slab_tokens)
    R = S * K
    slab = S * H * 2 + R * H * 2 + R * 2 * I * 2 + R * I * 2 + R * H * 2 + R * 8 * 4 + S * H * 4
    tables = len(caps) * (int(geom.n_experts) * 4 + 4 * mx * 16)
    ptr_dummy = ptr_mask_bytes(H * (2 * I // 8) * 4, I * (H // 8) * 4, mx)     # formhp-v100arena-1112: the dummy slot's two weight blocks + the masked scratch tables (booked by name)
    return dict(slots=slots, slot_bytes=slot, arena=slots * slot, workspace=ws, prefill=slab, decode=0, tables=tables, ptr_dummy=ptr_dummy,
                total=slots * slot + ws + slab + tables + ptr_dummy)


class GroupedWork:
    """The decode buffers of one T (the peer captures one graph per T over ``decode_into``; ``out`` is the stable result)."""

    def __init__(self, T: int, H: int, dev):
        if not 1 <= T <= DECODE_WORK_MAX_TOKENS:
            raise V100ExpertsError(f"GroupedWork: T={T} outside 1..{DECODE_WORK_MAX_TOKENS}")
        self.T = T
        self.out = torch.zeros(T, H, dtype=torch.float32, device=dev)


class V100ExpertsGrouped(MemberCalls):
    """NVFP4 (ModelOpt) experts of ANY geometry on a V100 -- the same public surface as :class:`V100Experts` (partial / partial_bf16 /
    decode_into / work_for / holds / g2l / li / experts / plan / load_report) plus the single-slot writer / checker / exporter the
    swap ingest uses (``write_slot`` / ``check_slot`` / ``export_native``)."""

    form = "grouped"
    fmt = "nvfp4"

    def __init__(self, ckpt: str, assignment: Mapping[int, Sequence[int]], device, *, selection=None, prefill_slab_tokens: int = 2048,
                 so_dir: str = DEFAULT_SO_DIR, log: Optional[Callable[[str], None]] = print, negative_control: bool = True,
                 spare: int = 0, interleaved: bool = False, spare_booked: Any = None):
        F = load_forms()
        if selection is None:
            selection = F.select("nvfp4", F.geometry_from_checkpoint(ckpt), env={F.FORM_ENV: "grouped"})
        if selection.format != "nvfp4":
            raise V100ExpertsError(f"V100ExpertsGrouped computes NVFP4; got {selection.on_line()}")
        if interleaved:
            raise V100ExpertsError("grouped form: interleaved W13 is a fast-form option only")
        self.selection = selection
        g = self.geom = selection.geometry
        self.H, self.I, self.E, self.K = H, I, E, Kk = int(g.hidden), int(g.inter), int(g.n_experts), int(g.top_k)
        self.interleaved = False
        self.ops = ops = load_1cat_ops(so_dir)
        for n in ("nvfp4_moe_dense_stage_sm70_out", "nvfp4_sm70_prepare", "awq_moe_build_strided_ptrs"):
            if not hasattr(ops, n):
                raise V100ExpertsError(f"1Cat extension lacks {n} (grouped NVFP4 form)")
        self.dev = dev = torch.device(device)
        torch.cuda.set_device(dev)
        p = torch.cuda.get_device_properties(dev)
        if (p.major, p.minor) != (7, 0):
            raise V100ExpertsError(f"{dev} is {p.name} cc{p.major}.{p.minor}; these kernels are sm_70 only")
        self.log = log or (lambda s: None)
        self.ckpt, self.slab, self.spare = ckpt, int(prefill_slab_tokens), _norm_spare(spare)
        self.layers = sorted(int(L) for L in assignment)
        self.experts: Dict[int, List[int]] = {}
        for L in self.layers:
            ex = [int(e) for e in assignment[L]]
            if len(set(ex)) != len(ex) or any(not 0 <= e < E for e in ex):
                raise V100ExpertsError(f"layer {L}: expert ids must be distinct in [0, {E})")
            if len(ex) > selection.max_experts_per_layer:
                raise V100ExpertsError(f"layer {L}: {len(ex)} experts > {selection.max_experts_per_layer} ({selection.on_line()})")
            self.experts[L] = ex
        self.li = {L: i for i, L in enumerate(self.layers)}
        self.cap = {L: min(E, len(self.experts[L]) + _sp(self.spare, L)) for L in self.layers}
        plan = grouped_vram_plan(g, self.cap, self.slab)
        free, total = torch.cuda.mem_get_info(dev)
        margin = (free - plan["total"]) >> 20
        self.log(f"[v100x] VRAM plan {dev} ({p.name}) GROUPED nvfp4 H{H} I{I} E{E} top{Kk}: arena {plan['slots']} slots x "
                 f"{plan['slot_bytes']} B = {plan['arena'] >> 20} MiB, scale workspace {plan['workspace'] >> 20} MiB, slab {self.slab} tok "
                 f"= {plan['prefill'] >> 20} MiB -> total {plan['total'] >> 20} MiB of {free >> 20} MiB free: margin {margin} MiB")
        if plan["total"] > free:
            raise V100ExpertsError(f"{dev}: the grouped plan needs {plan['total'] >> 20} MiB, only {free >> 20} MiB free")
        if margin < PLAN_FREE_MIB:
            self.log(f"[v100x] WARNING margin {margin} MiB < planning target {PLAN_FREE_MIB} MiB (soft line, continuing)")
        self.plan = plan
        n = max(1, plan["slots"])
        self.P13, self.P2 = (H // 16) * 2 * I, (I // 16) * H
        # v100lend-peer-1110: the four big fields on the fixed VMM reservation (see V100Experts); no VMM -> the old plain allocation, named in ``vmm_why``
        self.vmm, _vt, self.vmm_why = load_vmm().alloc_arena_fields(
            dev, n, {"w13": ((H, 2 * I // 8), torch.int32), "w2": ((I, H // 8), torch.int32), "c13": ((self.P13,), torch.uint8), "c2": ((self.P2,), torch.uint8)}, self.log)
        if self.vmm is not None:
            self.w13, self.w2, self.c13, self.c2 = _vt["w13"], _vt["w2"], _vt["c13"], _vt["c2"]
        else:
            self.w13 = torch.zeros(n, H, 2 * I // 8, dtype=torch.int32, device=dev)
            self.w2 = torch.zeros(n, I, H // 8, dtype=torch.int32, device=dev)
            self.c13 = torch.zeros(n, self.P13, dtype=torch.uint8, device=dev)
            self.c2 = torch.zeros(n, self.P2, dtype=torch.uint8, device=dev)
        self.g13 = torch.zeros(n, 2, dtype=torch.float32, device=dev)
        self.g2 = torch.zeros(n, 1, dtype=torch.float32, device=dev)
        self.off: Dict[int, int] = {}
        o = 0
        for L in self.layers:
            self.off[L] = o
            o += self.cap[L]
        mx = max([self.cap[L] for L in self.layers] or [1])
        self.ws13 = torch.empty(mx, H // 16, 2 * I, dtype=torch.float16, device=dev)
        self.ws2 = torch.empty(mx, I // 16, H, dtype=torch.float16, device=dev)
        self.ws13_1 = torch.empty(1, H // 16, 2 * I, dtype=torch.float16, device=dev)  # check (c) of ONE slot (swap stream safe)
        self.ws2_1 = torch.empty(1, I // 16, H, dtype=torch.float16, device=dev)
        self.g2l = torch.full((len(self.layers), E), -1, dtype=torch.int32, device=dev)
        for L in self.layers:
            if self.experts[L]:
                self.g2l[self.li[L], torch.tensor(self.experts[L], device=dev)] = torch.arange(
                    len(self.experts[L]), dtype=torch.int32, device=dev)
        self.perm13 = _scale_perm(ops, H, H // 16, 2 * I, False, dev)
        self.perm2 = _scale_perm(ops, I, I // 16, H, False, dev)
        self.sel13 = ((self.perm13 % (2 * I)) >= I).to(torch.int32)  # global per stored position: 0 gate, 1 up
        self.sel2 = torch.zeros(self.P2, dtype=torch.int32, device=dev)
        self.lut = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn).float().to(dev)
        self.ex_occ = torch.zeros(mx + 1, dtype=torch.int32, device=dev)   # formhp-xid31-1112: occupancy per local slot (+ dump entry) of the layer being expanded
        self.dense_ids = torch.arange(max(E, mx), dtype=torch.int32, device=dev)
        self.ar64 = torch.arange(mx + 1, dtype=torch.int64, device=dev)
        self.meta = None
        self.ptrs: Dict[int, tuple] = {}
        self.work: Dict[int, GroupedWork] = {}
        self.load_report: Dict[int, dict] = {}
        # formhp-v100arena-1112 (Auflage B): the masked pointer tables of the GEMMs (one group = one slot here), booked in plan["ptr_dummy"]; each layer's table is bound in ``_build_ptrs``
        self.pmask = ArenaPtrMask(dev, groups=mx, ns=1, w13_bytes=H * (2 * I // 8) * 4, w2_bytes=I * (H // 8) * 4) if ptr_mask_on() else None
        t_all = time.time()
        for L in self.layers:
            self._load_layer(L)
            if negative_control and self.experts[L]:
                self.load_report[L].update(self._negative_control(L))
            self.log(f"[v100x] layer {L:2d}: {len(self.experts[L])} experts (grouped), checks {self.load_report[L]}")
        torch.cuda.synchronize(dev)
        self.load_s = time.time() - t_all
        self.log(f"[v100x] loaded {len(self.layers)} layers (grouped) in {self.load_s:.1f}s; allocated "
                 f"{torch.cuda.memory_allocated(dev) >> 20} MiB, free {torch.cuda.mem_get_info(dev)[0] >> 20} MiB")
        self.log(selection.on_line("peer-lib", device=str(dev), experts_loaded=sum(len(v) for v in self.experts.values())))

        # formhp-v100-launches-1107: the route check (verify: Triton JIT + kernels on the card) and the scratch happen NOW, at load, never between two rounds
        if self._route_mod() is not None and hasattr(self, "_route_work"):
            self._route_work()
    # ------------------------------------------------------------------------------------------------ slots
    VMM_FIELDS = ("w13", "w2", "c13", "c2")

    def _per_slot(self) -> Dict[str, int]:
        return {f: int(t.numel() * t.element_size() // t.shape[0]) for f, t in (("w13", self.w13), ("w2", self.w2), ("c13", self.c13), ("c2", self.c2),
                                                                                 ("g13", self.g13), ("g2", self.g2))}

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
        """v100lend-peer-1110: {field: (ptr of the layer's first slot, bytes of ONE expert, cap)} of the VMM fields; None = plain torch memory (nothing to lend)."""
        if getattr(self, "vmm", None) is None:
            return None
        per = self._per_slot()
        return {f: (self.vmm.va(f, self.off[L] * per[f]), per[f], int(self.cap[L])) for f in self.VMM_FIELDS}

    def vmm_geometry(self) -> dict:
        per = self._per_slot()
        return load_vmm().geometry_dict(getattr(self, "vmm", None), getattr(self, "vmm_why", "not built"), nsh=1, per_sub=per, vmm_fields=self.VMM_FIELDS,
                                        layers=[(L, self.off[L], self.cap[L]) for L in self.layers], expert_bytes=sum(per.values()))

    def slot(self, L: int, l: int) -> int:
        if not 0 <= int(l) < self.cap[L]:
            raise V100ExpertsError(f"layer {L}: local slot {l} outside 0..{self.cap[L] - 1}")
        return self.off[L] + int(l)

    def check_raw(self, where: str, raw: Mapping[str, Mapping[str, torch.Tensor]]) -> None:
        H, I = self.H, self.I
        want = {"gate_proj": ((I, H // 2), (I, H // 16)), "up_proj": ((I, H // 2), (I, H // 16)),
                "down_proj": ((H, I // 2), (H, I // 16))}
        for p in ("gate_proj", "up_proj", "down_proj"):
            t = raw[p]
            w, s, s2 = t["weight"], t["weight_scale"], t["weight_scale_2"]
            if (w.dtype != torch.uint8 or s.dtype != torch.float8_e4m3fn or s2.dtype != torch.float32 or s2.numel() != 1
                    or tuple(w.shape) != want[p][0] or tuple(s.shape) != want[p][1]):
                raise V100ExpertsError(f"{where} {p}: not ModelOpt NVFP4 of this geometry (uint8 {want[p][0]} / e4m3 {want[p][1]} / "
                                       f"fp32 scalar), got {w.dtype} {tuple(w.shape)} / {s.dtype} {tuple(s.shape)} / {s2.dtype} {s2.numel()}")

    def write_slot(self, L: int, l: int, raw: Mapping[str, Mapping[str, torch.Tensor]], where: str = "") -> Tuple[torch.Tensor, torch.Tensor]:
        """Write one expert (ModelOpt tensors, CPU or card) into local slot ``l`` of layer ``L``; returns prepare's fp16 scales
        (W13 [H/16, 2I], W2 [I/16, H]) for :meth:`check_slot`. The fp16 scales exist only transiently."""
        ops, dev, H, I = self.ops, self.dev, self.H, self.I
        self.check_raw(where or f"layer {L} slot {l}", raw)
        s = self.slot(L, l)
        g = torch.stack([raw[p]["weight_scale_2"].reshape(()).to(dev, torch.float32) for p in ("gate_proj", "up_proj", "down_proj")])
        gw, uw, dw = (raw[p]["weight"].to(dev, non_blocking=True) for p in ("gate_proj", "up_proj", "down_proj"))
        gs, us, ds = (raw[p]["weight_scale"].to(dev, non_blocking=True) for p in ("gate_proj", "up_proj", "down_proj"))
        codes13 = _unpack_codes(torch.cat([gw, uw], 0))                          # [H, 2I]
        sc13 = torch.cat([gs, us], 0)                                             # [2I, H/16] e4m3
        f13 = sc13.float()
        f13[:I] *= g[0]
        f13[I:] *= g[1]
        p13 = ops.nvfp4_sm70_prepare(codes13, f13.half().t().contiguous(), 16, False)
        codes2 = _unpack_codes(dw.contiguous())                                   # [I, H]
        p2 = ops.nvfp4_sm70_prepare(codes2, (ds.float() * g[2]).half().t().contiguous(), 16, False)
        if tuple(p13[0].shape) != (H, 2 * I // 8) or tuple(p2[0].shape) != (I, H // 8):
            raise V100ExpertsError(f"nvfp4_sm70_prepare returned W13 {tuple(p13[0].shape)} / W2 {tuple(p2[0].shape)}, the grouped "
                                   f"arena holds {(H, 2 * I // 8)} / {(I, H // 8)}")
        meta = dict(w13=(int(p13[2][0]), int(p13[2][1])), w2=(int(p2[2][0]), int(p2[2][1])))
        if self.meta is None:
            self.meta = meta
        elif meta != self.meta:
            raise V100ExpertsError(f"{where}: prepare's leading dims {meta} differ from the arena's {self.meta}")
        self.w13[s].copy_(p13[0])
        self.w2[s].copy_(p2[0])
        self.c13[s] = sc13.view(torch.uint8).t().contiguous().view(-1)[self.perm13]
        self.c2[s] = ds.view(torch.uint8).t().contiguous().view(-1)[self.perm2]
        self.g13[s] = g[:2]
        self.g2[s] = g[2:]
        return p13[1], p2[1]

    def _expand(self, a: int, n: int, o13: torch.Tensor, o2: torch.Tensor) -> None:
        if n <= 0:
            return
        B = 1024
        _v100_expand_codes[(n, triton.cdiv(self.P13, B))](self.c13[a:a + n], self.g13[a:a + n], self.sel13, self.lut, o13,
                                                         self.P13, GS=2, B=B)
        _v100_expand_codes[(n, triton.cdiv(self.P2, B))](self.c2[a:a + n], self.g2[a:a + n], self.sel2, self.lut, o2, self.P2,
                                                        GS=1, B=B)

    def check_slot(self, L: int, l: int, prep13: torch.Tensor, prep2: torch.Tensor) -> torch.Tensor:
        """(c) of one slot, on the card (no sync): bool [3] = (e4m3 NaN code, expansion != prepare's fp16 scales, global not finite > 0)."""
        s = self.slot(L, l)
        nan = ((self.c13[s] & 0x7F) == 0x7F).any() | ((self.c2[s] & 0x7F) == 0x7F).any()
        self._expand(s, 1, self.ws13_1, self.ws2_1)
        mis = (self.ws13_1[0] != prep13.view(self.ws13_1[0].shape)).any() | (self.ws2_1[0] != prep2.view(self.ws2_1[0].shape)).any()
        gl = torch.cat([self.g13[s], self.g2[s]])
        gbad = ~(torch.isfinite(gl).all() & (gl > 0).all())
        return torch.stack([nan, mis, gbad])

    CHECK_NAMES = ("e4m3 scale code NaN", "stored codes x globals do not reproduce 1Cat's prepared fp16 scales (bit-equal)",
                   "weight_scale_2 not finite and > 0")

    def _build_ptrs(self, L: int) -> None:
        a, c = self.off[L], self.cap[L]
        if c == 0 or self.meta is None:
            self.ptrs[L] = None
            return
        m = self.meta
        self.ptrs[L] = (self.ops.awq_moe_build_strided_ptrs(self.w13[a:a + c], self.ws13[:c], m["w13"][0], m["w13"][1], c),
                        self.ops.awq_moe_build_strided_ptrs(self.w2[a:a + c], self.ws2[:c], m["w2"][0], m["w2"][1], c))
        pm = getattr(self, "pmask", None)
        if pm is not None:      # formhp-v100arena-1112: layout recognised (or the boot stops by name), masking checked on the card once
            first = pm.stats["bound"] == 0
            pm.bind_layer(L, self.ptrs[L], tuple((t.data_ptr(), t.stride(0) * t.element_size()) for t in (self.w13[a:a + c], self.w2[a:a + c])), groups=c)
            if first:
                self.log(pm.effect_line(L, groups=c))

    def _load_layer(self, L: int) -> None:
        t0 = time.time()
        raw = load_layer_raw(self.ckpt, L, self.experts[L])
        t_read = time.time() - t0
        bad = []
        for l, e in enumerate(self.experts[L]):
            self.claim_slot(L, l)      # v3: backed when placed
            p13, p2 = self.write_slot(L, l, raw[e], where=f"layer {L} expert {e}")
            f = self.check_slot(L, l, p13, p2)
            bad.append(f)
        del raw
        if bad:
            fl = torch.stack(bad).cpu()
            if bool(fl.any()):
                rows = torch.nonzero(fl.any(1)).flatten().tolist()
                what = [n for n, x in zip(self.CHECK_NAMES, fl.any(0).tolist()) if x]
                raise V100ExpertsError(f"layer {L} experts {[self.experts[L][r] for r in rows[:8]]}: {'; '.join(what)}")
        self._build_ptrs(L)
        self._check_expand_occ(L)
        self.load_report[L] = dict(codes_ok=True, prepared_bitequal=True, load_s=time.time() - t0, read_s=t_read)

    def _negative_control(self, L: int) -> dict:
        """(e): the stages read THESE codes / globals (decode and prefill sizes), restore is bit-equal."""
        dev, a, e0 = self.dev, self.off[L], self.experts[L][0]
        others = [e for e in range(self.E) if e != e0][:self.K - 1]
        res = {}
        for name, T in (("decode", 1), ("prefill", DECODE_MAX_TOKENS + 1)):
            gen = torch.Generator().manual_seed(L)
            h = torch.randn(T, self.H, generator=gen).bfloat16().to(dev)
            ids = torch.tensor([[e0] + others] * T, dtype=torch.int64, device=dev)
            w = torch.full((T, self.K), 0.1, dtype=torch.float32, device=dev)
            y0 = self.partial(L, h, ids, w).clone()
            keep = self.c13[a].clone()
            self.c13[a] = torch.where((keep > 0x08) & (keep < 0x7E), keep + 1, keep)
            y1 = self.partial(L, h, ids, w).clone()
            self.c13[a] = keep
            kg = self.g2[a].clone()
            self.g2[a] *= 2.0
            y2 = self.partial(L, h, ids, w).clone()
            self.g2[a] = kg
            y3 = self.partial(L, h, ids, w)
            ok = (not torch.equal(y0, y1)) and (not torch.equal(y0, y2)) and torch.equal(y0, y3) and bool(y0.abs().sum() > 0)
            if not ok:
                raise V100ExpertsError(f"layer {L} expert {e0}: negative control failed on the {name} path (grouped)")
            res[f"negctl_{name}"] = True
        return res

    def export_native(self, L: int, l: int, unprepare: Callable[[torch.Tensor, int, int], torch.Tensor]) -> Dict[str, Dict[str, torch.Tensor]]:
        """The checkpoint tensors of local slot ``l`` (bit-equal to the safetensors bytes); ``unprepare(packed, kdim, n)`` = the
        measured inverse of nvfp4_sm70_prepare (formhp_arena_1cat) -> uint8 codes [kdim, n]."""
        H, I, dev = self.H, self.I, self.dev
        s = self.slot(L, l)

        def pack_rows(codes_kn):
            c = codes_kn.t()
            return (c[:, 0::2] | (c[:, 1::2] << 4)).contiguous()

        inv13 = torch.empty_like(self.perm13)
        inv13[self.perm13] = torch.arange(self.perm13.numel(), device=dev)
        inv2 = torch.empty_like(self.perm2)
        inv2[self.perm2] = torch.arange(self.perm2.numel(), device=dev)
        w13 = pack_rows(unprepare(self.w13[s], H, 2 * I))                   # [2I, H/2] = (gate, up)
        sc13 = self.c13[s][inv13].view(H // 16, 2 * I).t().contiguous()      # [2I, H/16]
        dw = pack_rows(unprepare(self.w2[s], I, H))                          # [H, I/2]
        ds = self.c2[s][inv2].view(I // 16, H).t().contiguous()              # [H, I/16]
        f8 = torch.float8_e4m3fn
        return {"gate_proj": {"weight": w13[:I], "weight_scale": sc13[:I].view(f8), "weight_scale_2": self.g13[s, 0].clone().reshape(())},
                "up_proj": {"weight": w13[I:], "weight_scale": sc13[I:].view(f8), "weight_scale_2": self.g13[s, 1].clone().reshape(())},
                "down_proj": {"weight": dw, "weight_scale": ds.view(f8), "weight_scale_2": self.g2[s, 0].clone().reshape(())}}

    # ------------------------------------------------------------------------------------------------ compute
    def holds(self, L: int) -> Sequence[int]:
        return self.experts[L]

    def work_for(self, T: int) -> GroupedWork:
        wk = self.work.get(T)
        if wk is None:
            wk = self.work[T] = GroupedWork(T, self.H, self.dev)
        return wk

    def partial(self, layer: int, h: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        """fp32 [T, H]: sum over this card's lookups of w * expert(h); foreign ids contribute exactly 0."""
        T = int(h.shape[0])
        out = torch.zeros(T, self.H, dtype=torch.float32, device=self.dev)
        if T == 0:
            return out
        self._expand_layer(layer)
        for t0 in range(0, T, self.slab):
            S = min(self.slab, T - t0)
            self._moe(layer, h[t0:t0 + S], topk_ids[t0:t0 + S], topk_w[t0:t0 + S], out[t0:t0 + S])
        return out

    def partial_bf16(self, layer, h, topk_ids, topk_w) -> torch.Tensor:
        return self.partial(layer, h, topk_ids, topk_w).to(torch.bfloat16)

    def decode_into(self, wk: GroupedWork, layer: int, h: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        """The decode pass of ``wk.T`` rows into ``wk.out`` (no host sync; capture it in a CUDA graph per (layer, T))."""
        self._expand_layer(layer)
        self._moe(layer, h[:wk.T], topk_ids[:wk.T], topk_w[:wk.T], wk.out)
        return wk.out

    def _expand_layer(self, L: int) -> None:
        if not expand_occ_on():
            self._occ_of = None
            self._expand(self.off[L], self.cap[L], self.ws13, self.ws2)
            return
        # formhp-xid31-1112: only the slots a published expert stands on are read (same reasoning as V100Experts.expand_window): the whole-cap expansion read the free
        # spare slots every call, decode graphs included, while the swap thread un-sinks them to land an expert
        n = self.cap[L]
        if n <= 0:
            return
        occ = self.ex_occ[:n + 1]
        occupancy_into(occ, self.g2l[self.li[L]])
        self._occ_of = L                              # Review A1: _pass_ptrs(L) takes this occupancy (same layer, back to back) instead of computing it a second time
        a, B = self.off[L], EXPAND_B
        _v100_expand_codes_occ[(n, triton.cdiv(self.P13, B))](self.c13[a:a + n], self.g13[a:a + n], self.sel13, self.lut, occ, self.ws13, self.P13, GS=2, NS=1, B=B)
        _v100_expand_codes_occ[(n, triton.cdiv(self.P2, B))](self.c2[a:a + n], self.g2[a:a + n], self.sel2, self.lut, occ, self.ws2, self.P2, GS=1, NS=1, B=B)

    def _check_expand_occ(self, L: int) -> None:
        """formhp-v100arena-1112 (H2; the V100Experts._check_layer comparison of the fast form): BOOT, per layer, before any swap thread exists -- the occupied-only expansion kernel
        (``_expand_layer``, the one every decode graph and prefill pass runs) against the plain whole-slot kernel (``_expand``, the form it replaced) on the layer's occupied slots,
        bit for bit, on THIS card. One host read per layer. ``V100ExpertsError`` if they differ; ONE FEATURE-EFFECT line per instance (the kernel only ran under the Triton
        interpreter before a boot)."""
        n, nocc = int(self.cap[L]), len(self.experts[L])
        if not expand_occ_on() or n <= 0 or nocc <= 0:
            return
        a = self.off[L]
        self.ws13[:n].zero_(), self.ws2[:n].zero_()
        self._expand_layer(L)                                   # g2l at boot: the layer's experts stand on slots [0, nocc)
        bad = torch.zeros((), dtype=torch.bool, device=self.dev)
        for l in range(nocc):
            self._expand(a + l, 1, self.ws13_1, self.ws2_1)
            bad |= (self.ws13[l] != self.ws13_1[0]).any() | (self.ws2[l] != self.ws2_1[0]).any()
        if bool(bad):
            raise V100ExpertsError(f"layer {L}: the occupied-only expansion kernel (grouped form) differs from the plain expansion on the occupied slots")
        if not getattr(self, "_expand_occ_said", False):
            self._expand_occ_said = True
            self.log(f"[v100x] FEATURE-EFFECT name=v100-expand-occ-grouped metric=bit_diff_slots value=0 target=0 layer={L} slots={nocc}: the occupied-only scale expansion of the grouped "
                     f"form (a free slot's memory is never read: Xid 31 reader class) equals the plain expansion bit for bit on this card; FLLIPER_FORMHP_V100_EXPAND_OCC=0 = the whole-cap kernel")

    def _pass_ptrs(self, L: int):
        """formhp-v100arena-1112 (Auflage B): the pointer tables of this layer's GEMMs, masked by occupancy (see :meth:`V100Experts._pass_ptrs`): the free spare slots of the layer's cap
        point to the dummy slot. Without the mask (switch off / a stub without one): the layer's own table."""
        pm = getattr(self, "pmask", None)
        if pm is None:
            return self.ptrs[L]
        occ = self.ex_occ[:int(self.cap[L]) + 1]
        if getattr(self, "_occ_of", None) != L:
            occupancy_into(occ, self.g2l[self.li[L]])
        self._occ_of = None
        return pm.apply(self.ptrs[L], occ)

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
                    lg(rt.on_line("nvfp4-grouped", 8, 22))
            self._rt_mod = m
        return m

    def _route_work(self):
        w = getattr(self, "_rt_work", None)
        if w is None:
            w = self._rt_work = self._route_mod().RouteWork(max(DECODE_WORK_MAX_TOKENS * self.K, self._route_mod().ROUTE_MAX_LANES), max(self.cap.values()), self.dev)  # fits() lets up to ROUTE_MAX_LANES lanes in: a prefill slab with 64*K < R <= 1024 too
        return w

    #: starts per layer counted as the host sees them (every 1Cat stage op = 1): expand x2 + route + gather + stage + swiglu + stage + combine
    def launch_starts(self, rows: int):
        rt = getattr(self, "_rt_mod", None)   # armed at the end of __init__; reading it never verifies or compiles between two rounds
        return 8 if rt and rt.fits(int(rows) * self.K, max(self.cap.values())) else None

    launch_target_us = "-"

    def launch_ref_us(self, rows: int):
        """The MEASURED us per layer (V100 07.11. 14:52) of the current variant (route kernels / torch chain) at this bucket, None where nothing was measured."""
        rt = getattr(self, "_rt_mod", None)
        v = (rt if rt else load_route()).measured_us("nvfp4-grouped", "route" if rt else "chain", rows)
        return None if v is None else f"{v:g}"

    def _moe(self, L: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        ops, dev, H, I, k = self.ops, self.dev, self.H, self.I, self.K
        S = int(h.shape[0])
        c = self.cap[L]
        if c == 0 or self.ptrs.get(L) is None:
            out.zero_()
            return
        p13, p2 = self._pass_ptrs(L)
        R = S * k
        RT = self._route_mod()
        if RT is not None and RT.fits(R, c):
            # formhp-v100-launches-1107: route + gather + SwiGLU + combine in 4 starts (was ~20 torch kernels around the 2 stages)
            sidx, inv, offs = RT.route_sort(ids.reshape(-1).contiguous(), self.g2l[self.li[L]], c, self._route_work())
            nv = offs[c:]
            xs = RT.gather_rows(h, sidx, nv, k)
            gu = torch.empty(R, 2 * I, dtype=torch.float16, device=dev)
            ops.nvfp4_moe_dense_stage_sm70_out(gu, xs, offs, self.dense_ids[:c], p13[0], p13[1], c, H, 2 * I, 16)
            inter = RT.swiglu(gu, nv, I)
            y = torch.empty(R, H, dtype=torch.float16, device=dev)
            ops.nvfp4_moe_dense_stage_sm70_out(y, inter, offs, self.dense_ids[:c], p2[0], p2[1], c, I, H, 16)
            RT.combine_sorted(y, inv, w.float().contiguous(), nv, out, k)
            return
        if RT is not None:
            RT.say_chain(self, R, c)
        local = _local_slots(self.g2l[self.li[L]], ids)
        valid = local >= 0
        key = torch.where(valid, local.long(), c)
        skey, sidx = torch.sort(key, stable=True)
        offs64 = torch.searchsorted(skey, self.ar64[:c + 1])
        offs = offs64.to(torch.int32)
        xs = h.to(torch.float16).index_select(0, sidx // k)
        gu = torch.empty(R, 2 * I, dtype=torch.float16, device=dev)
        ops.nvfp4_moe_dense_stage_sm70_out(gu, xs, offs, self.dense_ids[:c], p13[0], p13[1], c, H, 2 * I, 16)
        inter = torch.empty(R, I, dtype=torch.float16, device=dev)
        _v100_swiglu_rows[(triton.cdiv(R, 16), triton.cdiv(I, 128))](gu, inter, offs, c, NI=I, RB=16, CB=128)
        y = torch.empty(R, H, dtype=torch.float16, device=dev)
        ops.nvfp4_moe_dense_stage_sm70_out(y, inter, offs, self.dense_ids[:c], p2[0], p2[1], c, I, H, 16)
        inv = torch.empty(R, dtype=torch.int32, device=dev)
        inv.scatter_(0, sidx, torch.arange(R, dtype=torch.int32, device=dev))
        ws = w.float().contiguous()
        _v100_unpermute_fp32[(S, triton.cdiv(H, 512))](y, inv, ws, out, offs[c:], KK=k, HH=H, BLOCK=512)


def make_experts(ckpt: str, assignment: Mapping[int, Sequence[int]], device, *, selection=None, **kw):
    """The V100 experts of ``ckpt`` in the kernel form formhp_v100_forms selects (format + geometry from the checkpoint): NVFP4 FAST
    (:class:`V100Experts`, as the v1 path) when the shape fits 1Cat's Qwen3.8 ops, else NVFP4 GROUPED; GGUF (llama.cpp ggml-cuda ops on the
    checkpoint's own ggml blocks), int4 (vLLM wna16 on the checkpoint's own codes / scales / zero points) and EXL3 (the tree's sm_70 trellis
    kernels on the checkpoint's own rows) as the RAW form; any other format refused by name (V100FormRefused) until its provider exists."""
    F = load_forms()
    sel = selection if selection is not None else F.select_for_checkpoint(ckpt)
    ladder = kw.pop("decode_ladder", None)   # formhp-v100eager-1109 (b1): only the fast form sizes its DecodeWork by it; the others keep the attribute
    # qwen-uebertrag-1223: the V100s of one host take turns here -- everything they compute while they load (repack, bit checks, kernel checks) lies inside the constructor
    if sel.format == "nvfp4" and sel.form == "fast":
        with F.card_turn(kw.get("log")):
            return V100Experts(ckpt, assignment, device, selection=sel, decode_ladder=ladder, **kw)
    if sel.format == "exl3":   # formhp-exl3-1121: the checkpoint's own trellis rows, the tree's sm_70 kernels; ONE work area of the ladder's top
        m = importlib.import_module("flliper.srt.layers.moe.formhp_v100_experts_exl3")
        return m.make_experts(ckpt, assignment, device, selection=sel, decode_ladder=ladder, **kw)
    # the forms that compute a prompt in slabs: nothing in them is built by the row counts of a prompt's windows (formhp_v100_forms.MemberCalls)
    windows = kw.pop("prefill_ladder", None)
    kw.pop("prefill_graph", None)
    lib = None
    if sel.format == "nvfp4" and sel.form == "grouped":
        with F.card_turn(kw.get("log")):
            lib = V100ExpertsGrouped(ckpt, assignment, device, selection=sel, **kw)
    elif sel.format in ("gguf", "int4", "fp8", "mxfp4"):
        m = importlib.import_module("flliper.srt.layers.moe.formhp_v100_experts_" + {"gguf": "gguf", "int4": "int4", "fp8": "tm", "mxfp4": "tm"}[sel.format])   # the tree's one instance
        lib = m.make_experts(ckpt, assignment, device, selection=sel, **kw)
    if lib is not None:
        lib.decode_ladder = tuple(sorted({int(t) for t in ladder})) if ladder else None
        lib.prefill_ladder = tuple(int(b) for b in windows) if windows else None
        return lib
    raise F.V100FormRefused(f"{F.MARK}: no V100 experts class for {sel.on_line()}")
