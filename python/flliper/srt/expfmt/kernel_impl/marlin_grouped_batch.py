# SPDX-License-Identifier: Apache-2.0
"""formhp-grpconv-1031: grouped-blk CPU rows <-> Marlin arena for a WHOLE BATCH of experts in a fixed number of launches.

Boot dkrnfawq (Rev a1152642b4) measured
the cold ring of the AWQ int4 g32+zp checkpoint at cold_convert_ms=5146.6 for 3662 experts (1.4 ms per expert) against NVFP4's
0.014 ms, and the swap's card -> CPU landings at 0.01 GB/s: ``_GroupedOps.cold_convert`` / ``device_rows_to_marlin`` rebuilt
records per expert (``projection_from_blocks``) and ran ``native_to_marlin`` per expert (5-8 small torch ops + one
``gptq_marlin_repack`` launch per projection + a few host-built index tensors each), and ``device_marlin_to_rows`` copied every slot
to the host and inverted the Marlin layout in numpy (``marlin_to_projections``). Here the SAME operations run once per batch:

    rows -> arena  (:func:`rows_to_marlin`)
        codes    the rows' code bytes viewed int32 = the record bit stream = the GPTQ layout after one transpose; the experts are
                 stacked ALONG K ([n*K*b/32, N]) and repacked by ONE ``gptq_marlin_repack`` launch per projection: the kernel is
                 local in K (a 16-row k tile reads only its own 16 rows -- or the 16 rows ``perm`` names -- and writes
                 ``out[(k_tile * n_tiles + n_tile) * tile_size]``), so the k tiles of expert e are exactly expert e's arena, and
                 act_order's per-expert sort permutation becomes ONE permutation ``sort_e + e*K`` over the stacked rows.
                 Off the card the numpy reference ``marlin_weights`` takes the same stacked matrix (its permutation is row local
                 for N % 64 == 0) -- the tests pin the batch to the per-expert reference on that path, the card's self-check
                 (formhp_swap_cascade.fdev_selfcheck) pins it on the metal.
        scales   a fixed permutation of the rows' scale elements (slots / repeated group scales / block rows, transpose, A16
                 ``marlin_permute_scales``, MXFP4 nibble order) composed ONCE per (descriptor, rows, cols, device) into a gather
                 index and applied to the wave by ONE ``index_select``; the casts (-> param dtype, FP8 x 2^120, e8m0) are
                 elementwise and commute with it.
        zeros    int-zp: the same gather (+ the A16 interleave), then the column pack as bytes (little-endian int32 words).
        act_order ``g_idx`` from the rows' int16 slots (first 64 rows), stable argsort per expert (``sort_perm``).
    arena -> rows  (:func:`marlin_to_rows`)
        the exact inverse of every step above in torch on the arena's device (unpack the 32/b values of each word, inverse
        weight permutation, inverse tile transpose, act_order rows back), then the rows' byte layout of ``blocks_from_projection``
        written into one preallocated [n, R, C/64, B] tensor -- no host round trip; chunked by ``FLLIPER_FORMHP_GRPCONV_CHUNK_MB``
        (the unpacked values are one byte per weight).

Bit-equal to the per-expert reference (``grouped_cpu.projection_from_blocks`` + ``marlin_grouped.native_to_marlin`` resp.
``marlin_grouped.marlin_to_projections`` + ``grouped_cpu.cpu_rows``) for every descriptor Marlin computes: int-sym 4/8 bit
(channel / 32 / 64 / 128, act_order), int-zp 4 bit, fp8-e4m3 (channel / g128 / block rows), MXFP4 (test_formhp_grpconv_1031).

Fremdprojekte: IST-DASLab Marlin / vLLM ``gptq_marlin_repack`` (Apache-2.0, vendored in jit_kernel/csrc/gemm/marlin) used as is
-- one launch over the K-stacked experts instead of vLLM's per-expert ``gptq_marlin_moe_repack`` loop; ``marlin_permute_scales`` /
``marlin_zero_points`` / ``mxfp4_marlin_process_scales`` / ``fp8_fused_exponent_bias_into_scales`` permutations (vLLM, in this tree)
applied over the stacked tensors. No upstream inverse of the Marlin layout exists (vLLM/sglang only repack forward); the inverse
is ``marlin_w4a8_utils.marlin_unpack_weights`` (this tree's numpy reference) written in batched torch.

Notaus: ``FLLIPER_FORMHP_GRPCONV_BATCH=0`` -> the per-expert reference converters (``_GroupedOps`` falls back by name).
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Dict, Optional, Sequence, Tuple

import torch

from flliper.srt.expfmt.descriptor import FormatDescriptor, FormatStageRefused
from flliper.srt.expfmt.loaders.grouped_common import group_of, torch_scale_dtype

__all__ = ["batch_on", "rows_to_marlin", "marlin_to_rows", "BatchOverBudget", "convert_peak_bytes", "up_temp_bytes"]

logger = logging.getLogger(__name__)

BLK = 64


def batch_on() -> bool:
    return os.environ.get("FLLIPER_FORMHP_GRPCONV_BATCH", "1").strip().lower() not in ("0", "off", "false")


def _chunk_bytes() -> int:
    try:
        return max(1, int(float(os.environ.get("FLLIPER_FORMHP_GRPCONV_CHUNK_MB", "64")) * (1 << 20)))
    except ValueError:
        return 64 << 20


# formhp-reviewm-1031 (M2): the transient peak of ``_marlin_to_rows_chunk`` in units of ONE byte per weight of an expert's w13
# (H x 2I values; w2 = I x H is half of it). Counted from the code, worst moments (b = bit width, pf = 32 / b):
#   _inv_weights(w13): ``_unpack_words`` stacks pf slices (list 1 + stack 1 copies, plus the int32 shift / mask temporaries: 1 at
#     b = 8, 0.5 at b = 4) -> the gather ``[:, :, inv]`` (stacked 1 + gathered 1) -> the tile permute (``v`` 1 + ``q`` 1 live to
#     the end of the function) -> act_order's row gather (v 1 + q 1 + gathered 1 = 3) -> b = 4: ``q[0::2] | q[1::2] << 4`` (v 1 +
#     q 1 + shifted 0.5 + or 0.5 + contiguous 0.5 = 3.5) / b = 8: the transposed ``contiguous`` (v 1 + q 1 + copy 1 = 3);
#   w2 (half size) runs with c13 alive (0.5 at b = 4, 1 at b = 8): 0.5 + 3.5 * 0.5 .. 1 + 3 * 0.5 = 2.25 .. 2.5;
#   _blocks: c13 + c2 + out13 (1.06: B bytes per 64 weights) + the act_order slot temporaries = about 3;
#   plus the scales (2 B per 32 weights = 1/16 per copy, a few live), zero points and the int32 g_idx: ~0.5.
# => 4 (w13 inverse, int8 / int4 + act_order) + 0.5 (scales / zeros / g_idx) = 4.5, rounded up to 5. The old 3 undercounted by 2 copies.
_PEAK_COPIES = 5
#: the chunk never takes more than this share of the card's AVAILABLE memory (free + torch's cached-free), whatever the env says ...
_AVAIL_SHARE = 4
#: ... but never goes below this (an expert is the unit: a chunk is at least one expert, however small the budget)
_CHUNK_FLOOR = 8 << 20


# formhp-chunkfit-1031 (review MITTEL, rows -> arena had no memory cap): the transient of :func:`rows_to_marlin` BEYOND its input rows
# and its output block, in units of ONE byte per weight of an expert's w13 (H x 2I), counted from the code (b = bit width, g = group):
#   _repack_weights: the GPTQ-layout copy ``src`` (b/8; bounded by FLLIPER_FORMHP_GRPCONV_REPACK_SUB_MB per launch in the whole form)
#     and, in the CAPPED form, the chunk's own Marlin output before it is copied into the preallocated block (b/8);
#   _repack_scales: the index_select (scale bytes), the cast to the param dtype (2 B), the fp8 exponent bias (2 B), .contiguous (2 B)
#     -> at most 8 B per group value, i.e. 8 / g per weight; _repack_zeros (int-zp): the gather, the shifted / or'd halves -> 3 / g;
#   act_order: int16 g_idx copy + int32 cast + int64 argsort + int32 sort / gather per K element: 24 B x H per expert (w13 and w2).
#   w2 (half of w13) runs after w13 with w13's output alive -- never above the w13 moment in these units.
def _shards(shards: Optional[int] = None) -> int:
    """nemochonk-1219 (e1): matrices in the first GEMM for the byte counts below -- ``shards`` or the boot's expert kind (2 = gate +
    up; 1 = one first matrix: w13 is half the gated size, the counts in units of w13 follow)."""
    if shards is not None:
        return int(shards)
    from flliper.srt.expfmt.entry import current_kind

    return int(current_kind().shards)


def up_temp_bytes(d: FormatDescriptor, h: int, inter: int, chunked: bool, shards: Optional[int] = None) -> int:
    """Transient bytes of ONE expert of :func:`rows_to_marlin` beyond its rows and its block (the count above; ``chunked`` adds the
    chunk's own output before it lands in the preallocated block). The GPTQ-layout copy is counted per expert (an upper bound of the
    whole form's sub-batched copy)."""
    b = int(d.bits)
    w13 = int(h) * _shards(shards) * int(inter)
    g = max(1, int(group_of(d, int(h))))
    per_w = (b / 8.0) * (2.0 if chunked else 1.0) + 8.0 / g + (3.0 / g if d.number == "int-zp" else 0.0)
    act = 24 * int(h) * 2 if d.act_order else 0
    return int(per_w * w13) + act


def rows_bytes_per_expert(d: FormatDescriptor, h: int, inter: int, shards: Optional[int] = None) -> int:
    """Bytes of one expert's grouped-blk CPU rows (gu [shards * I, H/64, B] + down [H, I/64, B])."""
    B = int(_geom(d)[4])
    return (_shards(shards) * int(inter) * (int(h) // BLK) + int(h) * (int(inter) // BLK)) * B


def up_cap_on() -> bool:
    """formhp-chunkfit-1031 ``FLLIPER_FORMHP_GRPCONV_UP_CAP`` (default ON; Notaus 0 = the whole batch in one pass, uncapped)."""
    return os.environ.get("FLLIPER_FORMHP_GRPCONV_UP_CAP", "1").strip().lower() not in ("0", "off", "false", "no")


def _up_chunk_bytes() -> int:
    """``FLLIPER_FORMHP_GRPCONV_UP_CHUNK_MB`` (default 256): the env budget of one rows -> arena chunk's transient."""
    try:
        return max(1, int(float(os.environ.get("FLLIPER_FORMHP_GRPCONV_UP_CHUNK_MB", "256")) * (1 << 20)))
    except ValueError:
        return 256 << 20


def up_experts_per_chunk(d: FormatDescriptor, h: int, inter: int, avail: Optional[int], shards: Optional[int] = None) -> int:
    """Experts per rows -> arena chunk: the env budget over one expert's capped transient (:func:`up_temp_bytes` chunked), at most
    ``1/_AVAIL_SHARE`` of the card's available memory (floor ``_CHUNK_FLOOR``) -- the M2 rule of :func:`_experts_per_chunk`; one expert
    over the available memory raises ``BatchOverBudget`` (the caller's named per-expert reference path)."""
    one = max(1, up_temp_bytes(d, h, inter, True, shards))
    budget = _up_chunk_bytes()
    if avail is not None:
        if one > avail:
            raise BatchOverBudget(f"one expert's rows -> arena transient is {one / 2**20:.1f} MiB and the card has "
                                  f"{avail / 2**20:.1f} MiB available")
        budget = min(budget, max(_CHUNK_FLOOR, avail // _AVAIL_SHARE))
    return max(1, budget // one)


def convert_peak_bytes(d: FormatDescriptor, direction: str, n: int, h: int, inter: int, payload: int) -> int:
    """formhp-chunkfit-1031: the card bytes ONE mover batch of ``n`` experts holds at its peak (``ExpertLayoutMover.fdev``), for the
    KV-elastic bookings (``formhp_kv_elastic.mover_peak_bytes``) -- counted, not NVFP4's 2x / 3x payload:

    * ``"up"`` (CPU rows -> arena: the async fill, ``cpu_to_marlin_stacked`` -> :func:`rows_to_marlin`): the batch's rows on the card
      (``_fdev_rows_to_marlin``'s H2D) + its block (``payload`` per expert) + min(n, the capped chunk) x :func:`up_temp_bytes`;
    * ``"down"`` (arena -> CPU rows: KV-AHEAD copy-down / a grow's conversion, :func:`marlin_to_rows`): the payload stack
      (``_fdev_marlin_to_rows_run`` copies the slots into one tensor) + min(n, per chunk) x ``_PEAK_COPIES`` x H x 2I (M2's count, the
      chunk's rows included) + the preallocated rows of the whole batch when it spans more than one chunk.

    Upper bounds at the ENV chunk budgets (a lower available memory only makes the chunks smaller)."""
    n = max(1, int(n))
    w13 = int(h) * _shards() * int(inter)   # nemochonk-1219 (e1): the boot kind's first GEMM (a one-matrix w13 is half)
    rows = rows_bytes_per_expert(d, h, inter)
    if direction == "down":
        per = max(1, _chunk_bytes() // max(1, _PEAK_COPIES * w13))
        m = min(n, per)
        return n * int(payload) + m * _PEAK_COPIES * w13 + (n * rows if n > per else 0)
    if direction == "up":
        chunked = up_cap_on() and n > up_experts_per_chunk(d, h, inter, None)
        m = min(n, up_experts_per_chunk(d, h, inter, None)) if chunked else n
        return n * rows + n * int(payload) + m * up_temp_bytes(d, h, inter, chunked)
    raise ValueError(f"direction {direction!r}")


class BatchOverBudget(Exception):
    """One expert's transient peak does not fit the card's available memory: the caller takes the per-expert reference path."""


def _avail_bytes(dev: torch.device) -> Optional[int]:
    """What this call finds on ``dev`` (formhp_card_room, from torch's counters: it is asked at every conversion); None = unknown (a CPU tensor, or the query failed): the env budget stands."""
    from flliper.srt.formhp_card_room import available_bytes

    return available_bytes(dev, exact=False)


def _experts_per_chunk(dev: torch.device, k13: int, n13: int) -> int:
    """Experts per chunk: the env budget (``FLLIPER_FORMHP_GRPCONV_CHUNK_MB``) over the counted peak (``_PEAK_COPIES``), limited to
    ``1/_AVAIL_SHARE`` of the card's available memory (floor ``_CHUNK_FLOOR``); one expert over the available memory raises
    ``BatchOverBudget`` (named fallback instead of an OOM)."""
    one = _PEAK_COPIES * max(1, k13 * n13)
    budget = _chunk_bytes()
    avail = _avail_bytes(dev)
    if avail is not None:
        if one > avail:
            raise BatchOverBudget(f"one expert's conversion peak is {one / 2**20:.1f} MiB ({_PEAK_COPIES} x {k13} x {n13} B) and "
                                  f"{dev} has {avail / 2**20:.1f} MiB available")
        if budget > max(_CHUNK_FLOOR, avail // _AVAIL_SHARE):
            budget = max(_CHUNK_FLOOR, avail // _AVAIL_SHARE)
    per = max(1, budget // one)
    if avail is not None and budget < _chunk_bytes():
        logger.info("formhp-reviewm-1031 GRPCONV-CHUNK: device=%s available_mib=%.1f chunk_budget_mib=%.1f (env %.1f) expert_peak_mib=%.1f "
                    "experts_per_chunk=%d", dev, avail / 2**20, budget / 2**20, _chunk_bytes() / 2**20, one / 2**20, per)
    return per


# ---- small index tensors, built once per device (a host-built index per call is an H2D + a sync on pageable memory) ------------
_IDX: Dict[Tuple[str, str], torch.Tensor] = {}
_IDX_LOCK = threading.Lock()


def _idx(name: str, dev: torch.device) -> torch.Tensor:
    key = (name, str(dev))
    t = _IDX.get(key)
    if t is not None:
        return t
    from flliper.jit_kernel import marlin_w4a8_utils as mu
    from flliper.srt.layers.quantization.marlin_utils import get_scale_perms

    perm, single = get_scale_perms()
    if name == "sperm":
        v = torch.tensor(perm, dtype=torch.int64)
    elif name == "ssingle":
        v = torch.tensor(single, dtype=torch.int64)
    elif name in ("sperm_inv", "ssingle_inv"):
        p = torch.tensor(perm if name == "sperm_inv" else single, dtype=torch.int64)
        v = torch.empty_like(p)
        v[p] = torch.arange(p.numel())
    elif name in ("zinter4", "zinter2"):
        v = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7] if name == "zinter4" else [0, 2, 1, 3], dtype=torch.int64)
    elif name == "zinter4_inv":
        v = torch.argsort(torch.tensor([0, 2, 4, 6, 1, 3, 5, 7]))
    elif name == "mx4":
        v = torch.tensor([0, 2, 1, 3], dtype=torch.int64)
    elif name.startswith("wperm_inv"):
        p = mu.get_weight_perm(int(name[len("wperm_inv"):]), is_a_8bit=False).to(torch.int64)
        v = torch.empty_like(p)
        v[p] = torch.arange(p.numel(), dtype=torch.int64)
    else:
        raise KeyError(name)
    v = v.to(dev)
    with _IDX_LOCK:
        _IDX.setdefault(key, v)
    return _IDX[key]


def _geom(d: FormatDescriptor):
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc

    return gc.geom(d)


def _scale_perm_name(d: FormatDescriptor, cols: int) -> str:
    """``marlin_permute_scales``' choice: the group permutation for group < K (and not channel), else the single one."""
    g = group_of(d, cols)
    gs = -1 if d.group_size < 0 else g
    return "sperm" if (gs < cols and gs != -1) else "ssingle"


def act_active(d: FormatDescriptor, cols: int) -> bool:
    return bool(d.act_order) and cols // group_of(d, cols) > 1


# =====================================================================================================================
# rows -> arena
# =====================================================================================================================
def _rows_gidx(d: FormatDescriptor, R: torch.Tensor, row0: int, c: int) -> torch.Tensor:
    """int32 [n, c]: the act_order g_idx a projection's rows carry (entry e in block e % nb of row row0 + e // nb)."""
    code, n_s, sb, zpb, _B = _geom(d)
    nb = int(R.shape[2])
    need = -(-c // nb)
    o = code + n_s * sb + zpb
    gi = R[:, row0:row0 + need, :, o:o + 2].contiguous().view(torch.int16)
    return gi.reshape(int(R.shape[0]), need * nb)[:, :c].to(torch.int32)


def _repack_sub_bytes() -> int:
    """desk/formhp-wna8-1031: ``FLLIPER_FORMHP_GRPCONV_REPACK_SUB_MB`` (default 8) -- the GPTQ-layout copy one repack launch of
    :func:`_repack_weights` transposes at a time. 0 = the whole wave in one launch (the formhp-grpconv-1031 form)."""
    try:
        v = float(os.environ.get("FLLIPER_FORMHP_GRPCONV_REPACK_SUB_MB", "8"))
    except ValueError:
        v = 8.0
    return int(v * (1 << 20)) if v > 0 else 0


def _ref_repack(src: torch.Tensor, perm: torch.Tensor, size_k: int, size_n: int, b: int,
                out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Off the card: ``gptq_marlin_repack``'s contract on the numpy reference layout of this tree (``perm`` names the input row
    of every output k row over the stacked K, like the kernel's act_order permutation)."""
    from flliper.jit_kernel import marlin_w4a8_utils as mu

    pf, mask = 32 // b, (1 << b) - 1
    vals = torch.stack([(src >> (b * i)) & mask for i in range(pf)], 1)      # [K/pf, pf, N]: value k = word k // pf, field k % pf
    vals = vals.reshape(size_k, size_n)
    if perm.numel():
        vals = vals.index_select(0, perm.to(torch.int64))
    res = mu.marlin_weights(vals.to(torch.int64), size_k, size_n, b, mu.get_weight_perm(b, is_a_8bit=False), is_a_8bit=False)
    if out is None:
        return res.to(src.device)
    out.copy_(res.view(out.shape))
    return out


def _repack_weights(d: FormatDescriptor, R: torch.Tensor, srt: Optional[torch.Tensor]) -> torch.Tensor:
    """Rows [n, r, nb, B] -> Marlin int32 [n, c/16, r*16*b/32] over the K-stacked experts.

    desk/formhp-wna8-1031 (AWQ cold ring transient): the stacked GPTQ layout ``q.permute(0, 2, 3, 1).reshape(n * w, r)`` was ONE
    copy of the whole wave's codes (32 experts of AWQ g32: 52 MiB for w13) held next to the wave's Marlin output during the
    repack. The experts are now transposed and repacked in sub-batches of at most ``FLLIPER_FORMHP_GRPCONV_REPACK_SUB_MB`` of that
    copy, each launch writing its experts' k tiles straight into the one preallocated output (``gptq_marlin_repack(out=)``): the
    kernel is local in K and an expert's k tiles are its own rows, so the bytes are those of the one-launch form."""
    code = _geom(d)[0]
    b = int(d.bits)
    n, r, nb, B = (int(x) for x in R.shape)
    c = nb * BLK
    w = c * b // 32                                     # int32 words of one row
    if not R.is_contiguous() or R.storage_offset() % 4:
        R = R.contiguous() if not R.is_contiguous() else R.clone()
    q = R.view(torch.int32)[..., : code // 4]           # [n, r, nb, code/4] = the record's bit stream words, row-major (a view)
    dev = R.device
    if dev.type == "cuda":
        from flliper.jit_kernel.gptq_marlin_repack import gptq_marlin_repack as repack
    else:
        repack = _ref_repack
    # the kernel indexes the stacked input with 32-bit ints (src_k_packed * size_n): stack at most 2^31 words per launch
    per = max(1, ((1 << 31) - 1) // max(1, w * r))
    sub = _repack_sub_bytes()
    if sub:
        per = min(per, max(1, sub // max(1, w * r * 4)))
    out = torch.empty((n, c // 16, r * 16 * b // 32), dtype=torch.int32, device=dev)
    for e0 in range(0, n, per):
        m = min(per, n - e0)
        if srt is not None:
            off = (torch.arange(m, device=dev, dtype=torch.int32) * c).unsqueeze(1)
            pm = (srt[e0:e0 + m].to(torch.int32) + off).reshape(-1).contiguous()
        else:
            pm = torch.empty(0, dtype=torch.int32, device=dev)
        src = q[e0:e0 + m].permute(0, 2, 3, 1).reshape(m * w, r)   # the copy: the GPTQ layout [K*b/32, N] of these m experts
        dst = out[e0:e0 + m].view(m * c // 16, -1)
        if dev.type == "cuda":
            with torch.cuda.device(dev):
                repack(src, pm, m * c, r, b, out=dst)
        else:
            repack(src, pm, m * c, r, b, out=dst)
        del src
    return out


# The scales and zero points of the arena are a fixed PERMUTATION of the rows' scale / zero-point bytes (plus elementwise casts,
# which commute with it): the permutation is built once per (descriptor, rows, cols, device) as one gather index and applied to the
# whole wave by ONE index_select -- the same element order as the step-wise reference (projection_from_blocks: slots / repeated
# group scales / block rows; repack_scales: transpose + marlin_permute_scales [+ MXFP4 nibble order]; repack_zeros: transpose +
# A16 scale permutation + interleave), only composed ahead of time.
_GIX: Dict[tuple, torch.Tensor] = {}


def _scale_slots(d: FormatDescriptor, r: int, nb: int, unit: int, first: int, width: int) -> torch.Tensor:
    """int64 [r, c/g]: the position (in ``unit``-byte elements of a row stack [r, nb, B]) of each row's group value in the slots
    ``[first, first + width)`` of its blocks -- ``projection_from_blocks``' reading of scales (unit = scale bytes) or zeros (1)."""
    code, n_s, sb, zpb, B = _geom(d)
    c = nb * BLK
    g = group_of(d, c)
    ng = c // g
    pos = torch.arange(r * nb * (B // unit), dtype=torch.int64).view(r, nb, B // unit)[..., first // unit:first // unit + width]
    if d.act_order:
        p = pos.reshape(r, nb * width)[:, :ng]
    elif g >= BLK:
        p = pos[:, (torch.arange(ng) * g) // BLK, 0]
    else:
        p = pos.reshape(r, ng)
    br = int(d.block_rows)
    if br > 1:
        p = p[(torch.arange(r) // br) * br]
    return p


def _gather_index(d: FormatDescriptor, kind: str, r: int, nb: int, dev: torch.device) -> torch.Tensor:
    key = (d.key, kind, r, nb, str(dev))
    t = _GIX.get(key)
    if t is not None:
        return t
    from flliper.srt.layers.quantization.marlin_utils import get_scale_perms

    code, n_s, sb, zpb, B = _geom(d)
    c = nb * BLK
    perm, single = get_scale_perms()
    if kind == "s":
        pm = perm if _scale_perm_name(d, c) == "sperm" else single
        p = _scale_slots(d, r, nb, sb, code, n_s).t().reshape(-1, len(pm))[:, torch.tensor(pm)]   # [K/g, N] -> marlin_permute_scales
        if d.number == "fp4-e2m1":                                                 # mxfp4_marlin_process_scales' order
            p = p.reshape(-1, 4)[:, torch.tensor([0, 2, 1, 3])]
    else:
        p = _scale_slots(d, r, nb, 1, code + n_s * sb, zpb).t().reshape(-1, len(perm))[:, torch.tensor(perm)]
        p = p.reshape(-1, 8 if int(d.bits) == 4 else 4)[:, torch.tensor([0, 2, 4, 6, 1, 3, 5, 7] if int(d.bits) == 4 else [0, 2, 1, 3])]
    t = p.reshape(-1).contiguous().to(dev)
    with _IDX_LOCK:
        _GIX.setdefault(key, t)
    return _GIX[key]


_ELEM = {1: torch.uint8, 2: torch.int16, 4: torch.int32}


def _repack_scales(d: FormatDescriptor, R: torch.Tensor, param_dtype) -> torch.Tensor:
    """Rows [n, r, nb, B] (contiguous) -> the Marlin scale tensor [n, c/g, r] (``marlin_grouped.repack_scales`` per expert)."""
    n, r, nb, _B = (int(x) for x in R.shape)
    sb = _geom(d)[2]
    ng = nb * BLK // group_of(d, nb * BLK)
    ix = _gather_index(d, "s", r, nb, R.device)
    s = R.view(n, -1).view(_ELEM[sb]).index_select(1, ix).view(torch_scale_dtype(d)).view(n, ng, r)
    if d.number == "fp4-e2m1":
        # e8m0 -> param dtype (exact) -> e8m0, the casts of the reference (repack_scales + mxfp4_marlin_process_scales)
        return s.view(torch.uint8).view(torch.float8_e8m0fnu).to(param_dtype).to(torch.float8_e8m0fnu).contiguous()
    sp = s.to(param_dtype)
    if d.number == "fp8-e4m3":
        from flliper.srt.layers.quantization.marlin_utils_fp8 import fp8_fused_exponent_bias_into_scales

        sp = fp8_fused_exponent_bias_into_scales(sp)
    return sp.contiguous()


def _repack_zeros(d: FormatDescriptor, R: torch.Tensor) -> Optional[torch.Tensor]:
    """int-zp rows [n, r, nb, B] -> Marlin zero points int32 [n, c/g, r*b/32]: one gather + the column pack as bytes (32/b
    values per little-endian int32 word, value i at bits [i*b, ...) = ``_pack_cols_torch``)."""
    if d.number != "int-zp":
        return None
    n, r, nb, _B = (int(x) for x in R.shape)
    ng = nb * BLK // group_of(d, nb * BLK)
    z = R.view(n, -1).index_select(1, _gather_index(d, "z", r, nb, R.device))     # [n, K/g * N] in packing order
    if int(d.bits) == 4:
        z = z[:, 0::2] | (z[:, 1::2] << 4)
    elif int(d.bits) != 8:
        raise FormatStageRefused(f"{d.key}: Marlin zero points of {d.bits} bit")
    return z.contiguous().view(torch.int32).view(n, ng, -1)


def rows_to_marlin(d: FormatDescriptor, w13: torch.Tensor, w2: torch.Tensor, param_dtype=torch.bfloat16, *,
                   validate: bool = False, fmt: str = "grouped"):
    """Stacked grouped-blk rows ``w13 [n, 2I, H/64, B]`` ([gate; up]) / ``w2 [n, H, I/64, B]`` -> ``MarlinExpertBlock`` on their
    device, bit-equal to ``native_to_marlin(d, [records of each expert])``. ``validate`` adds the record checks the reference makes
    on the rows (gate / up share act_order's g_idx; shapes) -- the cold ring's rows were validated when they were built."""
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg
    from flliper.srt.layers.quantization.nvfp4_expert_layouts import MarlinExpertBlock

    mg.marlin_scalar(d)                                 # refuses a descriptor Marlin has no instance for, by name
    B = _geom(d)[4]
    n, rows13 = int(w13.shape[0]), int(w13.shape[1])
    g3 = w13.reshape(n, rows13, -1, B)
    d3 = w2.reshape(n, int(w2.shape[1]), -1, B)
    h = int(g3.shape[2]) * BLK
    # nemochonk-1219 (e1): the intermediate size is the down rows' K; the rows of the first GEMM over it = the matrices w13 stacks
    # (2 = [gate; up], 1 = one first matrix) -- read off the rows, the same launches and bytes for either kind
    i = int(d3.shape[2]) * BLK
    sh = rows13 // max(1, i)
    if int(d3.shape[1]) != h or sh * i != rows13 or sh not in (1, 2):
        raise FormatStageRefused(f"{d.key}: rows w13 {tuple(w13.shape)} / w2 {tuple(w2.shape)} do not chain")
    if int(d.block_rows) > 1 and i % int(d.block_rows):
        raise FormatStageRefused(f"{d.key}: gate rows {i} are not a multiple of block_rows {d.block_rows} -- w13 cannot share blocks")
    g3 = g3 if g3.is_contiguous() and g3.storage_offset() % 4 == 0 else g3.clone(memory_format=torch.contiguous_format)
    d3 = d3 if d3.is_contiguous() and d3.storage_offset() % 4 == 0 else d3.clone(memory_format=torch.contiguous_format)
    # formhp-chunkfit-1031 UP CAP (review MITTEL: "rows_to_marlin hat keinen Speicherdeckel", the M2 rule of marlin_to_rows): the batch
    # runs in chunks of ``up_experts_per_chunk`` experts written into one preallocated block when it does not fit the budget; a batch
    # that fits runs the whole form below unchanged (the same launches, the same bytes)
    per = n
    if up_cap_on():
        per = up_experts_per_chunk(d, h, i, _avail_bytes(g3.device), sh)
    rows_g = i if sh == 2 else None                     # the row where the up half starts (None: no gate / up pair to compare)
    if per >= n:
        out = _rows_fields(d, g3, d3, rows_g, param_dtype, validate)
    else:
        out = {}
        for e0 in range(0, n, per):
            part = _rows_fields(d, g3[e0:e0 + per], d3[e0:e0 + per], rows_g, param_dtype, validate)
            for f, t in part.items():
                if t is None:
                    out.setdefault(f, None)
                    continue
                dst = out.get(f)
                if dst is None:
                    dst = out[f] = torch.empty((n,) + tuple(t.shape[1:]), dtype=t.dtype, device=t.device)
                dst[e0:e0 + int(t.shape[0])] = t
            del part
        logger.info("formhp-chunkfit-1031 GRPCONV-UP-CHUNK: %d experts in chunks of %d (expert transient %.1f MiB; "
                    "FLLIPER_FORMHP_GRPCONV_UP_CHUNK_MB / available share 1/%d; Notaus FLLIPER_FORMHP_GRPCONV_UP_CAP=0)",
                    n, per, up_temp_bytes(d, h, i, True, sh) / 2**20, _AVAIL_SHARE)
    return MarlinExpertBlock(w13=out["w13"], w2=out["w2"], s13=out["s13"], s2=out["s2"], gs13=None, gs2=None, fmt=fmt,
                             z13=out["z13"], z2=out["z2"], g13idx=out["g13idx"], g2idx=out["g2idx"], sort13=out["sort13"],
                             sort2=out["sort2"])


def _rows_fields(d: FormatDescriptor, g3: torch.Tensor, d3: torch.Tensor, i: Optional[int], param_dtype, validate: bool
                 ) -> Dict[str, Optional[torch.Tensor]]:
    """The arena fields of the stacked rows ``g3`` / ``d3`` (the body of :func:`rows_to_marlin`, one pass). ``i`` = the row of ``g3``
    where the up half starts (None: one first matrix)."""
    out: Dict[str, Optional[torch.Tensor]] = {}
    for tag, R, rows_g in (("13", g3, i), ("2", d3, None)):
        r, nb = int(R.shape[1]), int(R.shape[2])
        c = nb * BLK
        srt = None
        if act_active(d, c):
            gidx = _rows_gidx(d, R, 0, c)
            if validate and rows_g is not None and not torch.equal(gidx, _rows_gidx(d, R, rows_g, c)):
                raise FormatStageRefused(f"{d.key}: gate and up g_idx differ -- one fused w13 has one act_order permutation")
            srt = torch.argsort(gidx.to(torch.int64), dim=1, stable=True).to(torch.int32)
            out[f"g{tag}idx"] = torch.gather(gidx, 1, srt.to(torch.int64)).to(torch.int32)
            out[f"sort{tag}"] = srt
        else:
            out[f"g{tag}idx"] = out[f"sort{tag}"] = None
        out["w" + tag] = _repack_weights(d, R, srt)
        out["s" + tag] = _repack_scales(d, R, param_dtype)
        out["z" + tag] = _repack_zeros(d, R)
    return out


# =====================================================================================================================
# arena -> rows
# =====================================================================================================================
def _unpack_words(p: torch.Tensor, b: int) -> torch.Tensor:
    """int32 [..., W] -> uint8 [..., W*32/b]: value j*pf + i = field i of word j (LSB first; ``unpack_cols`` / the unpack of
    ``marlin_unpack_weights``)."""
    pf, mask = 32 // b, (1 << b) - 1
    v = torch.stack([((p >> (b * i)) & mask).to(torch.uint8) for i in range(pf)], -1)
    return v.reshape(*p.shape[:-1], int(p.shape[-1]) * pf)


def _inv_weights(d: FormatDescriptor, w: torch.Tensor, srt: Optional[torch.Tensor], k: int, nn: int) -> torch.Tensor:
    """Marlin int32 [m, k/16, nn*16*b/32] -> the record's code bytes [m, nn, k*b/8] (bit stream along K, LSB first)."""
    b = int(d.bits)
    m = int(w.shape[0])
    inv = _idx(f"wperm_inv{b}", w.device)
    v = _unpack_words(w, b).reshape(m, -1, inv.numel())[:, :, inv]
    q = v.reshape(m, k // 16, nn // 16, 16, 16).permute(0, 1, 3, 2, 4).reshape(m, k, nn)
    if srt is not None:                                 # q_orig[i] = q_sorted[back[i]], back = srt^-1
        sv = srt.to(torch.int64)
        back = torch.empty_like(sv)
        back.scatter_(1, sv, torch.arange(k, device=w.device, dtype=torch.int64).expand(m, k))
        q = torch.gather(q, 1, back.unsqueeze(-1).expand(m, k, nn))
    q = q.transpose(1, 2)                               # [m, nn, k]
    if b == 8:
        return q.contiguous()
    if b == 4:
        return (q[..., 0::2] | (q[..., 1::2] << 4)).contiguous()
    raise FormatStageRefused(f"{d.key}: Marlin weights of {b} bit")


def _inv_scales(d: FormatDescriptor, s: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Marlin scales [m, K/g, N] -> record scales per ROW [m, N, K/g] (``marlin_grouped._inv_scales`` without the block-row
    thinning: each row keeps its own -- equal within a block -- value; the rows take row ``(j // br) * br`` like the reference)."""
    m = int(s.shape[0])
    g = group_of(d, cols)
    pinv = _idx("sperm_inv" if (d.group_size > 0 and g < cols) else "ssingle_inv", s.device)
    if d.number == "fp4-e2m1":
        # the bytes only: mxfp4_marlin_process_scales' nibble order is an involution, and the reference's e8m0 -> f32 -> e8m0
        # round trip is the identity on every code (powers of two, 0xFF NaN -> NaN) -- no float8 cast on the card needed
        mx = _idx("mx4", s.device)
        t = s.contiguous().view(torch.uint8).reshape(-1, 4)[:, mx]
        t = t.reshape(-1, pinv.numel())[:, pinv].reshape(m, cols // g, rows).transpose(1, 2).contiguous()
        t = t.view(torch.float8_e8m0fnu)
        br = int(d.block_rows)
        return (t.view(torch.uint8)[:, (torch.arange(rows, device=s.device) // br) * br].view(torch.float8_e8m0fnu).contiguous()
                if br > 1 else t)
    if d.number == "fp8-e4m3":
        t = s.to(torch.float32) / float(2 ** 120)
    else:
        t = s
    t = t.reshape(-1, pinv.numel())[:, pinv].reshape(m, cols // g, rows).transpose(1, 2)
    t = t.to(torch_scale_dtype(d))
    br = int(d.block_rows)
    if br > 1:
        t = t[:, (torch.arange(rows, device=s.device) // br) * br]
    return t.contiguous()


def _inv_zeros(d: FormatDescriptor, z: torch.Tensor, nn: int) -> torch.Tensor:
    """Marlin zero points int32 [m, K/g, N*b/32] -> record zeros uint8 [m, N, K/g]."""
    m, ng = int(z.shape[0]), int(z.shape[1])
    zz = _unpack_words(z, int(d.bits))                  # [m, K/g, N]
    iinv = _idx("zinter4_inv", z.device)
    pinv = _idx("sperm_inv", z.device)
    zz = zz.reshape(-1, iinv.numel())[:, iinv]
    zz = zz.reshape(-1, pinv.numel())[:, pinv].reshape(m, ng, nn)
    return zz.transpose(1, 2).contiguous()


def _blocks(d: FormatDescriptor, codes: torch.Tensor, s: torch.Tensor, z: Optional[torch.Tensor], gidx: Optional[torch.Tensor],
            proj_rows: int) -> torch.Tensor:
    """Record parts of ``m`` experts over ``r`` rows (codes [m, r, c*b/8], scales per row [m, r, c/g], zeros [m, r, c/g],
    act_order g_idx [m, c] shared by every projection of ``proj_rows`` rows) -> grouped-blk rows uint8 [m, r, c/64, B]
    (``grouped_cpu.blocks_from_projection`` of each projection, the projections' rows concatenated)."""
    code, n_s, sb, zpb, B = _geom(d)
    m, r = int(codes.shape[0]), int(codes.shape[1])
    c = int(codes.shape[2]) * 8 // int(d.bits)
    nb, g = c // BLK, group_of(d, c)
    dev = codes.device
    out = torch.zeros((m, r, nb, B), dtype=torch.uint8, device=dev)
    out[..., :code] = codes.reshape(m, r, nb, code)
    sbytes = s.contiguous().reshape(-1).view(torch.uint8).reshape(m, r, c // g, sb)
    so, zo = code, code + n_s * sb
    if d.act_order:
        if proj_rows * nb < c:
            raise FormatStageRefused(f"cpu: act_order rows of {proj_rows} x {c}: the matrix's g_idx needs >= 64 rows to ride in them")
        ng = c // g
        sl = torch.zeros((m, r, nb * n_s, sb), dtype=torch.uint8, device=dev)
        sl[:, :, :ng] = sbytes
        out[..., so:so + n_s * sb] = sl.reshape(m, r, nb, n_s * sb)
        if zpb:
            zl = torch.zeros((m, r, nb * n_s), dtype=torch.uint8, device=dev)
            zl[:, :, :ng] = z
            out[..., zo:zo + zpb] = zl.reshape(m, r, nb, n_s)
        gi = torch.zeros((m, proj_rows * nb), dtype=torch.int16, device=dev)
        gi[:, :c] = gidx.to(torch.int16)
        gi = gi.view(torch.uint8).reshape(m, proj_rows, nb, 2)
        o = zo + zpb
        out[..., o:o + 2] = gi.repeat(1, r // proj_rows, 1, 1)
    elif g >= BLK:
        gi = (torch.arange(nb, device=dev) * BLK) // g
        out[..., so:so + sb] = sbytes[:, :, gi, :]
        if zpb:
            out[..., zo:zo + 1] = z[:, :, gi].unsqueeze(-1)
    else:
        out[..., so:so + n_s * sb] = sbytes.reshape(m, r, nb, n_s * sb)
        if zpb:
            out[..., zo:zo + n_s] = z.reshape(m, r, nb, n_s)
    return out


def _marlin_to_rows_chunk(d: FormatDescriptor, block, ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

    # nemochonk-1219 (e1): H, the rows of the first GEMM (shards x I) and I off the block's own shapes (w2's K is I)
    k13, n13, inter, _sh = mg.block_shards(d, block)
    sel = lambda t: None if t is None else t.index_select(0, ids)  # noqa: E731

    def one(w, s, z, gi, srt, k, nn):
        srt_m, gi_m = sel(srt), sel(gi)
        codes = _inv_weights(d, sel(w), srt_m, k, nn)
        gidx = None
        if srt_m is not None:
            gidx = torch.empty((int(ids.numel()), k), dtype=torch.int32, device=codes.device)
            gidx.scatter_(1, srt_m.to(torch.int64), gi_m.to(torch.int32))
        elif d.act_order:                               # one group: the record's g_idx is all zero
            gidx = torch.zeros((int(ids.numel()), k), dtype=torch.int32, device=codes.device)
        sc = _inv_scales(d, sel(s), nn, k)
        zz = _inv_zeros(d, sel(z), nn) if z is not None else None
        return codes, sc, zz, gidx

    c13, s13, z13, g13 = one(block.w13, block.s13, block.z13, block.g13idx, block.sort13, k13, n13)
    c2, s2, z2, g2 = one(block.w2, block.s2, block.z2, block.g2idx, block.sort2, inter, k13)
    return _blocks(d, c13, s13, z13, g13, inter), _blocks(d, c2, s2, z2, g2, k13)


def marlin_to_rows(d: FormatDescriptor, block, ids: Optional[Sequence[int]] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Arena slots ``ids`` (all when None) -> stacked grouped-blk rows ``(gu [m, 2I, H/64, B], down [m, H, I/64, B])`` on the
    arena's device, bit-equal to ``cpu_rows(d, *marlin_to_projections(d, block, slot))`` per slot."""
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

    mg.marlin_scalar(d)
    if d.number == "int-zp" and getattr(block, "z13", None) is None:
        raise FormatStageRefused(f"{d.key}: the arena view carries no zero points (z13 / z2) -- no exact CPU rows from it")
    if d.act_order and getattr(block, "sort13", None) is None and act_active(d, int(block.w13.shape[1]) * 16):
        raise FormatStageRefused(f"{d.key}: the arena view carries no act_order permutation (g13idx / sort13) -- no exact "
                                 "CPU rows from it")
    dev = block.w13.device
    slots = list(range(int(block.w13.shape[0]))) if ids is None else [int(x) for x in ids]
    if not slots:
        raise FormatStageRefused(f"{d.key}: no arena slots to convert")
    k13, n13, _inter, _sh = mg.block_shards(d, block)
    if int(d.block_rows) > 1 and _inter % int(d.block_rows):
        raise FormatStageRefused(f"{d.key}: gate rows {_inter} are not a multiple of block_rows {d.block_rows}")
    per = _experts_per_chunk(dev, k13, n13)
    gu_all = dn_all = None
    for i0 in range(0, len(slots), per):
        ids_t = torch.tensor(slots[i0:i0 + per], dtype=torch.int64).to(dev, non_blocking=True)
        gu, dn = _marlin_to_rows_chunk(d, block, ids_t)
        if i0 == 0 and len(slots) <= per:
            return gu, dn
        if gu_all is None:   # one output allocation, the chunks written into it (``torch.cat`` held every chunk AND the result)
            gu_all = torch.empty((len(slots),) + tuple(gu.shape[1:]), dtype=gu.dtype, device=gu.device)
            dn_all = torch.empty((len(slots),) + tuple(dn.shape[1:]), dtype=dn.dtype, device=dn.device)
        gu_all[i0:i0 + int(gu.shape[0])] = gu
        dn_all[i0:i0 + int(dn.shape[0])] = dn
        del gu, dn
    return gu_all, dn_all
