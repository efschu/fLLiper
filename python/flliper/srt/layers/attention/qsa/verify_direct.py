"""P2a (plan-5k-alle-bs-1107): the QSA verify reads the packed int8 KV directly -- no int8 -> bf16 pack, no xqa over a bf16 copy.

Why. On the int8 cell (``--kv-cache-dtype int8_g64``) the verify of the 12 full-attention layers was: ``_compact_kv_int8`` gathers each query row's
2051 selected cells, dequantises them (``code * scale``) and WRITES them as bf16 into a page-aligned scratch (per row and layer 2 x 2112 x 2 x 256 x 2 B =
4.3 MB), and FlashInfer's xqa reads that copy again (another 4.3 MB). At bs6 (48 verify rows) that is ~207 MB written and read per layer: the working set
leaves the 96 MB L2 between bs4 and bs5 (DENSECLOCK-FINE ``attn_block.attn`` 87 us at bs1 -> 375 us at bs6, 12 layers = the +4.0 ms of the dense part).
The packed int8 rows themselves are 1056 B per cell (K + V), 2.2 MB per row.

What. ONE split-KV kernel launch reads the selected int8 rows straight from the pool (positions -> ``req_to_token`` slot -> packed row, optionally
through the streamed pool's residency map), dequantises in registers exactly as the pack did (fp32 ``code * scale`` rounded to the query dtype), runs the
online softmax over its lane range and writes one normalised partial per (split, row, head); a second tiny launch merges the splits (LSE merge, the math of
``sparse_attn.merge_partial_attention``). Grid = rows x kv heads x splits; the split count is a capture-time constant (a captured graph bakes the grid),
chosen so the grid holds ~``AUTO_CTAS_PER_SM`` CTAs per SM (the xqa launcher does the same: ``min(SMs / (rows * kv heads), tiles)``). No host read, no
sync, no allocation after the first call (the partial scratch is sized once from a bound that does not depend on the row count).

Numerics (what stays and what moves; the format stays int8_g64, nothing is requantised):
  * K / V use the pack's dequant arithmetic (fp32 product, rounded to the query dtype);
  * the QK^T dot runs on the unscaled query (like xqa, which scales the fp32 scores); the softmax is the online base-2 form of the rows kernel;
  * P is rounded to the query dtype for the P x V product (tensor core operand; xqa does the same with a bf16 cache) -- the one rounding step the fp32 xqa
    softmax does not have, ~2^-9 relative, bounded in the tests;
  * the summation order differs (per-split accumulation + fp32 merge): the order the kernel's parallelism forces, not a format change.

Fremdprojekte (searched before building, see the report table): FlashInfer xqa / trtllm-gen (Apache-2.0) reads fp8 / bf16 caches only, no per-64 int8 scales;
the in-tree rows-int8 kernel (``sparse_attn._sparse_attn_rows_int8_fwd``) is this kernel's loop but has no split-KV (grid 16 / 96 CTAs at bs1 / bs6) and a
different q rounding. Taken over: its dequant block and online softmax; the LSE merge math; the split heuristic of the indexer (``indexer_effect.resolve_split``).

Switches (rule 14.10.: default ON, each one a bisect lever, none a hidden fallback):
  ``FLLIPER_QSA_VERIFY_INT8_DIRECT`` (1)  0 = the pack + xqa path as before.
  ``FLLIPER_QSA_VERIFY_DIRECT_SPLIT`` (auto)  auto | <int >= 1> (pins the splits per row) .
  ``FLLIPER_QSA_VERIFY_DIRECT_CFG`` (auto)  auto | ``block_n,warps,stages`` (auto = 32,4,2).

Instruments (design rules 3b): ``FORMHP-QSA-VERIFY-DIRECT ON`` once per process, ``FORMHP-QSA-VERIFY-DIRECT-GRAPH`` once per row count (capture / first call), and
FEATURE-EFFECT ``qsa-verify-direct`` fed from the FORMHP-DENSECLOCK-FINE ``attn_block.attn`` piece (us per attention layer in the captured verify graph;
the ``~attn`` mark brackets the attention call, so the DENSECLOCK segments keep measuring this path unchanged). Nothing here touches the round path: the
launcher is Python at capture time only (replays never reach it); the instrument work is one dict update per DENSECLOCK window."""

from __future__ import annotations

import functools
import logging
import threading
from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

from flliper.srt.layers.attention.qsa.oob_door import SRC_VERIFY, note_bad

logger = logging.getLogger(__name__)

MARK = "FORMHP-QSA-VERIFY-DIRECT"
NAME = "qsa-verify-direct"
#: CTAs per SM the grid aims for (the indexer's split uses the same figure); the launch is gather-latency bound, so more resident CTAs hide more of it
AUTO_CTAS_PER_SM = 3
#: splits per row never exceed this (the partial scratch and the merge read grow with it)
MAX_SPLIT = 16
#: default tile: BLOCK_N lanes per step, warps, pipeline stages (int8 K + V of 32 lanes x 2 stages ~ 50 KB of shared memory: two CTAs per SM)
DEFAULT_CFG = (32, 4, 2)
#: plan acceptance (plan-5k-alle-bs-1107 P2): DENSECLOCK attn_attn <= 30 us at bs6 4k
TARGET_US = 30.0
#: lower bound at bs6 / 4k: 6 requests x 2051 cells x 1056 B = 13 MB (the 8 verify rows of a request read nearly the same cells) at 1.79 TB/s
PHYSICS_US = 7.0

_LOCK = threading.Lock()
_SAID = {"on": False}
#: rows of a launch -> (kv heads, splits, CTAs, partial slabs); logged once per row count
_LAUNCHED: Dict[int, Tuple[int, int, int, int]] = {}
_SCRATCH: Dict[tuple, Tuple[torch.Tensor, torch.Tensor]] = {}
_STAGES_LEARNED: Dict[tuple, int] = {}
_REGISTERED = {"done": False}
_SM_COUNT: Dict[str, int] = {}


# ----------------------------------------------------------------------------------------------------------------------------- switches
def _env(name: str, default):
    try:
        from flliper.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 -- no registry (bare unit stubs): the raw variable
        import os

        raw = os.environ.get(name)
        if raw is None or raw == "":
            return default
        if isinstance(default, bool):
            return raw.strip().lower() not in ("0", "false", "off", "no")
        return raw


def direct_on() -> bool:
    """``FLLIPER_QSA_VERIFY_INT8_DIRECT`` (default ON)."""
    return bool(_env("FLLIPER_QSA_VERIFY_INT8_DIRECT", True))


def split_spec() -> str:
    return str(_env("FLLIPER_QSA_VERIFY_DIRECT_SPLIT", "auto") or "auto").strip().lower()


def resolve_cfg() -> Tuple[int, int, int]:
    """(block_n, warps, stages): ``auto`` = DEFAULT_CFG, else ``"block_n,warps,stages"`` (block_n a power of two >= 16, a multiple of nothing else)."""
    raw = str(_env("FLLIPER_QSA_VERIFY_DIRECT_CFG", "auto") or "auto").strip().lower()
    if raw in ("auto", ""):
        return DEFAULT_CFG
    try:
        bn, w, s = (int(x) for x in raw.split(","))
    except ValueError as exc:
        raise ValueError(f"FLLIPER_QSA_VERIFY_DIRECT_CFG={raw!r}: want 'auto' or 'block_n,warps,stages'") from exc
    if bn < 16 or bn & (bn - 1) or w < 1 or s < 1:
        raise ValueError(f"FLLIPER_QSA_VERIFY_DIRECT_CFG={raw!r}: block_n must be a power of two >= 16, warps and stages >= 1")
    return bn, w, s


def sm_count(device) -> int:
    key = str(device)
    n = _SM_COUNT.get(key)
    if n is None:
        try:
            n = int(torch.cuda.get_device_properties(device).multi_processor_count)
        except Exception:  # noqa: BLE001 -- no device (tests): the 5090
            n = 170
        _SM_COUNT[key] = n
    return n


def resolve_split(rows: int, kv_heads: int, topk: int, block_n: int, sms: int) -> int:
    """Splits per (row, kv head): the grid aims at ``AUTO_CTAS_PER_SM * sms`` CTAs, never more than ``MAX_SPLIT`` and never a split with less than one
    ``block_n`` step of lanes. A pure function of capture-time constants. 1 = the single-pass kernel (no partials, no merge)."""
    tiles = max(1, -(-int(topk) // int(block_n)))
    spec = split_spec()
    if spec != "auto":
        try:
            pinned = int(spec)
        except ValueError as exc:
            raise ValueError(f"FLLIPER_QSA_VERIFY_DIRECT_SPLIT={spec!r}: want 'auto' or an integer >= 1") from exc
        if pinned < 1:
            raise ValueError(f"FLLIPER_QSA_VERIFY_DIRECT_SPLIT={spec!r}: want 'auto' or an integer >= 1")
        return max(1, min(pinned, tiles))
    # floor, not ceil: the grid stays inside one wave of the resident CTAs (bs6: 48 rows x 2 kv heads x 5 splits = 480 CTAs <= 3 x 170) instead of spilling a
    # few dozen CTAs into a second wave that would double the tail
    want = (AUTO_CTAS_PER_SM * int(sms)) // max(1, int(rows) * int(kv_heads))
    return max(1, min(want, MAX_SPLIT, tiles))


@functools.lru_cache(maxsize=64)
def _max_slabs(kv_heads: int, topk: int, block_n: int, sms: int, spec: str) -> int:
    """The largest ``rows * splits`` any row count can ask of the partial scratch (rows beyond ``AUTO_CTAS_PER_SM * sms / kv_heads`` run single-pass and
    need none; with the floor above ``rows * splits <= AUTO_CTAS_PER_SM * sms / kv_heads`` and at most ``MAX_SPLIT * rows``). Independent of the row count, so the scratch never has to grow -- not inside a graph capture."""
    limit = (AUTO_CTAS_PER_SM * int(sms)) // max(1, int(kv_heads))
    best = 1
    if spec != "auto":
        # a pinned split: every row count up to the CTA bound may ask for it
        return max(1, limit * resolve_split(1, kv_heads, topk, block_n, sms))
    for rows in range(1, limit + 1):
        best = max(best, rows * resolve_split(rows, kv_heads, topk, block_n, sms))
    return best


def max_slabs(kv_heads: int, topk: int, block_n: int, sms: int) -> int:
    return _max_slabs(int(kv_heads), int(topk), int(block_n), int(sms), split_spec())


#: formhp-p2a-plansms-1107: the PLAN books the partial scratch at this SM count on EVERY rank. The plan must not depend on which card a rank process
#: sees as cuda:0 -- sm_count("cuda:0") gave 170 on the 5090 rank and 68 on a 3080 rank, two different kv posts, two tier maps, and Boot A (230v7a)
#: died in boot_agreement (FormhpSequenceDisagreement rank 1 vs rank 0). A larger count only books more (the bound grows with the count);
#: the runtime still sizes the scratch with the verify card's real count, which is below this. 192 >= every card of the rig (5090 = 170 SMs).
PLAN_BOOK_SMS = 192


def _union_slabs() -> int:
    """v100-1224: rows x parts the way over the union of eight rows' cells may ask of the same scratch (qsa/union_reader; 0 = switched off)."""
    from flliper.srt.layers.attention.qsa import union_reader

    return union_reader.most_slabs()


def scratch_slabs(kv_heads: int, topk: int, device) -> int:
    """What the partial scratch is allocated for, once: whichever way a row count takes, in whichever order they are recorded, a recording never sees it grow."""
    return max(max_slabs(kv_heads, topk, resolve_cfg()[0], sm_count(device)), _union_slabs())


def partial_scratch_bytes(q_heads: int, head_dim: int, kv_heads: int, topk: int, sms: Optional[int] = None) -> int:
    """Card bytes of the direct kernel's partial scratch (fp32 out + lse, ``max_slabs`` x q heads x (head dim + 1) x 4) at the default tile: what the
    planner books for the verify with the switch on, instead of the bf16 pack scratch (formhp_model_geometry.kv_int8_pack_scratch_bytes). ``sms`` None =
    the visible card's SM count (170 without CUDA); the bound is per card, a larger count only books more."""
    block_n = resolve_cfg()[0]
    n_sms = int(sms) if sms else sm_count("cuda:0")
    return max(max_slabs(kv_heads, topk, block_n, n_sms), _union_slabs()) * int(q_heads) * (int(head_dim) + 1) * 4


def _scratch(device, slabs: int, heads: int, dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (str(device), int(heads), int(dim))
    got = _SCRATCH.get(key)
    if got is None or got[0].shape[0] < slabs:
        got = (
            torch.empty((slabs, heads, dim), dtype=torch.float32, device=device),
            torch.empty((slabs, heads), dtype=torch.float32, device=device),
        )
        _SCRATCH[key] = got
    return got


# ------------------------------------------------------------------------------------------------------------------------------- kernels
@triton.jit
def _lane_slots(
    pos_row, lanes, lane_end, length, req_base, req_to_token, page_table, n_blocks, oob_ptr, cnt_on, req_id, PAGE_SHIFT: tl.constexpr,
):
    """The pool slots of the lanes ``lanes`` of one query row (valid: inside the lane range, ``0 <= position < length``): position -> ``req_to_token``
    slot, then -- a streamed pool -- slot -> arena row through the residency map (a block without a page is an invalid lane: a zero row)."""
    inside = lanes < lane_end
    pos = tl.load(pos_row + lanes, mask=inside, other=-1)
    valid = inside & (pos >= 0) & (pos < length)
    slot = tl.load(req_to_token + req_base + tl.where(valid, pos, 0), mask=valid, other=0).to(tl.int64)
    # formhp-xid-door-1111 (b): a slot outside the pool (hf6w: 301059 x 64) is an UNPLACED lane, checked BEFORE any address is formed: streamed = the residency map's length
    # (``n_blocks`` blocks of 1 << PAGE_SHIFT cells), a rank without a KV stream (PAGE_SHIFT 0) = the pool's rows. The lane is invalid (a -inf score), counted by a MASKED
    # atomic per lane (no reduction inside the attention loop; atomics only in the error case) by the first kv head (``cnt_on``); the first case names slot / request / position.
    block = slot >> PAGE_SHIFT
    in_range = (slot >= 0) & (block < n_blocks)
    note_bad(oob_ptr, valid & (~in_range), slot, req_id, pos, SRC_VERIFY + 16 * (PAGE_SHIFT == 0), 0, cnt_on)
    valid = valid & in_range
    if PAGE_SHIFT > 0:
        page = tl.load(page_table + block, mask=valid, other=-1).to(tl.int64)
        valid = valid & (page >= 0)
        slot = (page << PAGE_SHIFT) + (slot & ((1 << PAGE_SHIFT) - 1))
    return slot, valid


@triton.jit
def _verify_int8_split_fwd(
    q,
    k8,
    k16,
    v8,
    v16,
    req_to_token,
    req_rows,
    positions,
    seq_lens,
    page_table,
    n_blocks,  # formhp-xid-door-1111: the length of page_table
    oob_ptr,  # formhp-xid-door-1111: the device word of the refused lanes (qsa/oob_door.py)
    part_out,
    part_lse,
    out,
    scale_log2,
    topk,
    chunk,
    n_rows,
    num_q_heads,
    sq_m,
    sq_h,
    s8_n,
    s16_n,
    sr_t,
    sp_m,
    so_m,
    so_h,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
    SINGLE: tl.constexpr,
):
    """One (query row, kv head, lane range) per program: the q heads of the kv head against the row's lanes ``[split * chunk, split * chunk + chunk)``. The
    loop is ``_sparse_attn_rows_int8_fwd``'s (same packed-row layout, same dequant), the row ids come from the positions here (no resolve launch) and the next
    block's slots are loaded one step ahead, so the position -> slot -> row chain of the next step overlaps the current step's data loads."""
    query = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    split = tl.program_id(2)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)
    head_start = group * GROUP_SIZE
    head_mask = offs_h < GROUP_SIZE
    q_tile = tl.load(
        q + query * sq_m + (head_start + offs_h[:, None]) * sq_h + offs_d[None, :],
        mask=head_mask[:, None],
        other=0.0,
    )
    length = tl.load(seq_lens + query)
    req_base = tl.load(req_rows + query).to(tl.int64) * sr_t
    pos_row = positions + query * sp_m
    GROUPS: tl.constexpr = HEAD_DIM // 64
    SCALE_BASE: tl.constexpr = (NUM_KV_HEADS * HEAD_DIM) // 2  # fp16 index of the first scale in a packed row
    code_off = group * HEAD_DIM
    scale_off = SCALE_BASE + group * GROUPS
    offs_g = tl.arange(0, GROUPS)
    lane0 = split * chunk
    lane_end = tl.minimum(lane0 + chunk, topk)
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    cnt_on = group == 0
    req_id = tl.load(req_rows + query)
    slot, valid = _lane_slots(pos_row, lane0 + offs_n, lane_end, length, req_base, req_to_token, page_table, n_blocks, oob_ptr, cnt_on, req_id, PAGE_SHIFT)
    for start in range(lane0, lane_end, BLOCK_N):
        next_slot, next_valid = _lane_slots(
            pos_row, start + BLOCK_N + offs_n, lane_end, length, req_base, req_to_token, page_table, n_blocks, oob_ptr, cnt_on, req_id, PAGE_SHIFT
        )
        kc = tl.load(k8 + slot[None, :] * s8_n + code_off + offs_d[:, None], mask=valid[None, :], other=0)
        vc = tl.load(v8 + slot[:, None] * s8_n + code_off + offs_d[None, :], mask=valid[:, None], other=0)
        ks = tl.load(k16 + slot[None, :] * s16_n + scale_off + offs_g[:, None], mask=valid[None, :], other=0.0)
        vs = tl.load(v16 + slot[:, None] * s16_n + scale_off + offs_g[None, :], mask=valid[:, None], other=0.0)
        # the pack's dequant, value for value: fp32 code * scale, rounded to the query dtype (one scale per 64 values, widened in registers)
        keys = tl.reshape(tl.reshape(kc.to(tl.float32), (GROUPS, 64, BLOCK_N)) * ks.to(tl.float32)[:, None, :], (HEAD_DIM, BLOCK_N)).to(q_tile.dtype)
        values = tl.reshape(tl.reshape(vc.to(tl.float32), (BLOCK_N, GROUPS, 64)) * vs.to(tl.float32)[:, :, None], (BLOCK_N, HEAD_DIM)).to(q_tile.dtype)
        scores = tl.where(valid[None, :], tl.dot(q_tile, keys) * scale_log2, -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        next_max = tl.where(next_max == -float("inf"), max_value, next_max)
        alpha = tl.where(max_value == -float("inf"), 1.0, tl.math.exp2(max_value - next_max))
        probabilities = tl.where(next_max[:, None] == -float("inf"), 0.0, tl.math.exp2(scores - next_max[:, None]))
        accumulator = tl.dot(probabilities.to(values.dtype), values, accumulator * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
        slot = next_slot
        valid = next_valid
    has_keys = normalizer > 0
    safe_norm = tl.where(has_keys, normalizer, 1.0)
    result = accumulator / safe_norm[:, None]
    if SINGLE:
        tl.store(
            out + query * so_m + (head_start + offs_h[:, None]) * so_h + offs_d[None, :],
            result.to(out.dtype.element_ty),
            mask=head_mask[:, None],
        )
    else:
        slab = (split * n_rows + query) * num_q_heads + head_start + offs_h
        tl.store(part_out + slab[:, None] * HEAD_DIM + offs_d[None, :], result, mask=head_mask[:, None])
        tl.store(part_lse + slab, tl.where(has_keys, max_value + tl.math.log2(safe_norm), -float("inf")), mask=head_mask)


@triton.jit
def _verify_merge(
    part_out,
    part_lse,
    out,
    n_rows,
    num_q_heads,
    so_m,
    so_h,
    NSPLIT: tl.constexpr,
    BLOCK_S: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """LSE merge of the splits of one (row, q head): ``sum_s 2^(lse_s - lse) * out_s`` with ``lse = log2-sum-exp2_s lse_s`` (a split without keys has lse -inf
    and weight 0; a row without any key gives 0, the rows kernel's answer)."""
    query = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs_s = tl.arange(0, BLOCK_S)
    smask = offs_s < NSPLIT
    slab = (offs_s.to(tl.int64) * n_rows + query) * num_q_heads + head
    lse = tl.load(part_lse + slab, mask=smask, other=-float("inf"))
    top = tl.max(lse, 0)
    weight = tl.where(lse == -float("inf"), 0.0, tl.math.exp2(lse - top))
    total = tl.sum(weight, 0)
    offs_d = tl.arange(0, HEAD_DIM)
    partial = tl.load(part_out + slab[:, None] * HEAD_DIM + offs_d[None, :], mask=smask[:, None], other=0.0)
    merged = tl.sum(partial * weight[:, None], 0)
    result = tl.where(total > 0, merged / tl.where(total > 0, total, 1.0), 0.0)
    tl.store(out + query * so_m + head * so_h + offs_d, result.to(out.dtype.element_ty))


# ------------------------------------------------------------------------------------------------------------------------------ launcher
def qsa_verify_int8_direct(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    req_to_token: torch.Tensor,
    req_rows: torch.Tensor,
    topk_indices: torch.Tensor,
    sequence_lens: torch.Tensor,
    scale: float,
    geo,
    *,
    page_table: Optional[torch.Tensor] = None,
    page_shift: int = 0,
    per_session: int = 0,
) -> torch.Tensor:
    """Sparse attention of ``q`` [rows, q heads, head dim] over the selected cells of the packed int8 pool: ``topk_indices`` [rows, K] int32 logical positions
    (valid first, ``-1`` / out-of-length lanes ignored), ``sequence_lens`` / ``req_rows`` per query row (the pack's own indexing). Returns [rows, q heads,
    head dim] in ``q.dtype``. Capturable: no host read, no sync; allocates only the partial scratch, once.
    v100-1224: over the union of eight rows' cells once the boot has found that sound (qsa/union_reader, FLLIPER_QSA_VERIFY_UNION; ``per_session``: rows of one session behind each other in this round,
    0 = not known), else every row's cells for that row alone (:func:`rows_direct`)."""
    from flliper.srt.layers.attention.qsa import union_reader

    if q.dim() == 3 and int(q.shape[0]) and k_pool.dtype == torch.uint8:
        qc, positions = q.contiguous(), topk_indices.to(torch.int32).contiguous()
        served = union_reader.read(qc, k_pool, v_pool, int(k_pool.stride(0)), req_to_token, req_rows, positions, sequence_lens, float(scale), geo, page_table, int(page_shift), int(per_session))
        if served is not None:
            return served
    return rows_direct(q, k_pool, v_pool, req_to_token, req_rows, topk_indices, sequence_lens, scale, geo, page_table=page_table, page_shift=page_shift)


def rows_direct(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    req_to_token: torch.Tensor,
    req_rows: torch.Tensor,
    topk_indices: torch.Tensor,
    sequence_lens: torch.Tensor,
    scale: float,
    geo,
    *,
    page_table: Optional[torch.Tensor] = None,
    page_shift: int = 0,
) -> torch.Tensor:
    """Every row's cells for that row alone, in as many splits as the card has room for: the kernel of 07.11. (:func:`qsa_verify_int8_direct` says what the arguments are)."""
    rows, num_q_heads, head_dim = q.shape
    num_kv_heads = int(geo.kv_heads)
    if int(head_dim) != int(geo.head_dim):
        raise ValueError(f"{MARK}: q head_dim {head_dim} != the pool's {geo.head_dim}")
    if num_q_heads % num_kv_heads:
        raise ValueError(f"{MARK}: {num_q_heads} q heads are not a multiple of {num_kv_heads} kv heads")
    if k_pool.dtype != torch.uint8 or v_pool.dtype != torch.uint8 or k_pool.shape[-1] != geo.row_bytes:
        raise TypeError(f"{MARK}: a packed uint8 [rows, 1, {geo.row_bytes}] pool is required, got {tuple(k_pool.shape)} {k_pool.dtype}")
    s8 = int(k_pool.stride(0))
    if s8 % 2 or int(v_pool.stride(0)) != s8:
        raise ValueError(f"{MARK}: pool row stride {s8} must be even and equal for K and V")
    if page_table is not None and int(page_shift) <= 0:
        raise ValueError(f"{MARK}: a residency map needs its block shift (page_shift > 0)")
    group_size = num_q_heads // num_kv_heads
    topk = int(topk_indices.shape[-1])
    q = q.contiguous()
    out = torch.empty_like(q)
    if rows == 0:
        return out
    positions = topk_indices.to(torch.int32).contiguous()
    block_n, warps, stages = resolve_cfg()
    sms = sm_count(q.device)
    split = resolve_split(rows, num_kv_heads, topk, block_n, sms)
    per_split = -(-topk // split)
    chunk = -(-per_split // block_n) * block_n  # lanes per split, a multiple of block_n
    split = -(-topk // chunk)  # the splits that own at least one lane
    single = split == 1
    if single:
        part_out = part_lse = out  # unread (SINGLE compiles the partial stores out)
        slabs = 0
    else:
        slabs = rows * split
        part_out, part_lse = _scratch(q.device, max(slabs, scratch_slabs(num_kv_heads, topk, q.device)), num_q_heads, head_dim)
    note_launch(rows, num_kv_heads, split, rows * num_kv_heads * split, slabs, num_q_heads, head_dim, (block_n, warps, stages))
    block_m = max(16, triton.next_power_of_2(group_size))
    asked = (block_n, warps, stages)
    if q.is_cuda:
        from flliper.srt.layers.attention.qsa.sparse_attn import _smem_optin, int8_rows_stages

        stages = _STAGES_LEARNED.get(asked) or int8_rows_stages(block_n, block_m, int(head_dim), stages, _smem_optin(q.device))
    while True:
        try:
            _launch(q, k_pool, v_pool, req_to_token, req_rows, positions, sequence_lens, page_table, part_out, part_lse, out, scale,
                    topk, chunk, split, group_size, num_kv_heads, block_m, block_n, head_dim, int(page_shift), single, s8, warps, stages)
            break
        except Exception as exc:  # noqa: BLE001 -- only Triton's OutOfResources (shared memory) is retried, one stage less
            if type(exc).__name__ != "OutOfResources" or stages <= 1:
                raise
            logger.warning("%s kernel (BLOCK_N %d, warps %d) does not fit at %d stages (%s); %d stages from now on",
                           MARK, block_n, warps, stages, exc, stages - 1)
            stages -= 1
            _STAGES_LEARNED[asked] = stages
    if not single:
        _verify_merge[(rows, num_q_heads)](
            part_out, part_lse, out, rows, num_q_heads, out.stride(0), out.stride(1),
            NSPLIT=split, BLOCK_S=triton.next_power_of_2(split), HEAD_DIM=head_dim, num_warps=4,
        )
    return out


def _oob_counter(device):
    """formhp-xid-door-1111 (b): the persistent device word of the range check's refused lanes (qsa/oob_door.py)."""
    from flliper.srt.layers.attention.qsa import oob_door

    return oob_door.counter(device)


def _launch(q, k_pool, v_pool, req_to_token, req_rows, positions, sequence_lens, page_table, part_out, part_lse, out, scale, topk, chunk, split,
            group_size, num_kv_heads, block_m, block_n, head_dim, page_shift, single, s8, warps, stages):
    rows, num_q_heads, _ = q.shape
    _verify_int8_split_fwd[(rows, num_kv_heads, split)](
        q,
        k_pool.view(torch.int8),
        k_pool.view(torch.float16),
        v_pool.view(torch.int8),
        v_pool.view(torch.float16),
        req_to_token,
        req_rows,
        positions,
        sequence_lens,
        page_table if page_table is not None else req_rows,  # unread without a map (PAGE_SHIFT 0 compiles the branch out)
        int(page_table.shape[0]) if page_table is not None else int(k_pool.shape[0]),   # the bound of the slot: the map's blocks, or the pool's rows without a KV stream
        _oob_counter(q.device),
        part_out,
        part_lse,
        out,
        float(scale) * 1.4426950408889634,
        topk,
        chunk,
        rows,
        num_q_heads,
        q.stride(0),
        q.stride(1),
        s8,
        s8 // 2,
        req_to_token.stride(0),
        positions.stride(0),
        out.stride(0),
        out.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        PAGE_SHIFT=page_shift if page_table is not None else 0,
        SINGLE=single,
        num_warps=warps,
        num_stages=stages,
    )


# ------------------------------------------------------------------------------------------------------------------------------ instruments
def note_launch(rows: int, kv_heads: int, split: int, ctas: int, slabs: int, heads: int = 0, dim: int = 0, cfg: Tuple[int, int, int] = DEFAULT_CFG) -> None:
    """Host ints only (capture time / first eager call): the ON line once per process, one GRAPH line per row count."""
    with _LOCK:
        first = not _SAID["on"]
        _SAID["on"] = True
        new = int(rows) not in _LAUNCHED
        _LAUNCHED[int(rows)] = (int(kv_heads), int(split), int(ctas), int(slabs))
    try:
        if first:
            logger.info(
                "%s ON switch=FLLIPER_QSA_VERIFY_INT8_DIRECT=1 kernel=split-kv-int8 block_n=%d warps=%d stages=%d auto_ctas_per_sm=%d max_split=%d "
                "split_spec=%s | the verify reads the packed int8 cells straight from the pool: no int8->bf16 pack scratch, no bf16 re-read by xqa "
                "(per verify row and layer ~4.3 MB written + 4.3 MB read saved); target attn_us<=%.0f at bs6 4k (FEATURE-EFFECT %s)",
                MARK, cfg[0], cfg[1], cfg[2], AUTO_CTAS_PER_SM, MAX_SPLIT, split_spec(), TARGET_US, NAME)
        if new:
            logger.info("%s-GRAPH rows=%d kv_heads=%d split=%d ctas=%d partial_slabs=%d partial_mib=%.1f", MARK, rows, kv_heads, split, ctas, slabs,
                        slabs * int(heads) * (int(dim) + 1) * 4 / 2**20)
    except Exception:  # noqa: BLE001 -- an instrument never breaks the caller
        pass


def captured_summary() -> str:
    with _LOCK:
        items = sorted(_LAUNCHED.items())
    if not items:
        return "graphs=-"
    return "graphs=" + ",".join(f"r{r}:split={s}/ctas={c}" for r, (_h, s, c, _sl) in items)


def _verdict(f, win_s: float) -> Tuple[str, str, str]:
    from flliper.srt import feature_effect as fe

    vals = f.samples.get("metric", [])
    from flliper.srt.layers.attention.qsa import union_reader

    extra = f"switch={int(direct_on())} split={split_spec()} {captured_summary()} {union_reader.summary()}"
    if not vals:
        return "NO_EFFECT", "no_FINE_attn_sample_in_the_window", extra
    p90 = fe.pct(vals, 0.9)
    if p90 <= TARGET_US:
        return "OK", "p90_attn_us_at_or_under_30(mixed_bs:_bs6_drives_the_p90)", extra
    if p90 <= PHYSICS_US * (1.0 + fe.AT_PHYSICS_TOL):
        return "AT_PHYSICS", "p90_within_tolerance_of_the_byte_bound", extra
    return "IMPL_GAP", "attn_above_30us:_gather_latency_or_splits_too_few(see_GRAPH_lines)", extra


def register() -> None:
    if _REGISTERED["done"]:
        return
    try:
        from flliper.srt import feature_effect as fe

        fe.register(NAME, "attn_us_per_attention_layer_in_the_verify_graph", TARGET_US, PHYSICS_US,
                    cost="none_per_round(capture-time_launch;_one_dict_update_per_DENSECLOCK_window)", lower_is_better=True,
                    physics_src="6_requests_x_2051_cells_x_1056B=13MB_at_1.79TB/s_(8_verify_rows_of_a_request_share_their_cells);_no_overlap_58us",
                    verdict_fn=_verdict)
        _REGISTERED["done"] = True
    except Exception:  # noqa: BLE001 -- an instrument never breaks the caller
        pass


def observe_fine(meds: Dict[str, float]) -> None:
    """FORMHP-DENSECLOCK-FINE hook: ``meds`` = '<kind>_<segment>.<name>' -> median us of the window. Takes the attention block's ``attn`` piece (the
    attention call alone: the ``~attn`` mark follows it). Only while the switch is ON and the direct kernel launched in this process."""
    try:
        if not _LAUNCHED:
            return
        attn = None
        for k, v in meds.items():
            if k.endswith("attn_block.attn"):
                attn = float(v)
        if attn is None or attn != attn:
            return
        from flliper.srt import feature_effect as fe

        if not fe.on():
            return
        register()
        fe.observe(NAME, attn)
    except Exception:  # noqa: BLE001
        pass


def reset_for_tests() -> None:
    with _LOCK:
        _LAUNCHED.clear()
        _SAID["on"] = False
    _SCRATCH.clear()
    _STAGES_LEARNED.clear()
    _REGISTERED["done"] = False


__all__ = ["MARK", "NAME", "direct_on", "resolve_split", "resolve_cfg", "max_slabs", "partial_scratch_bytes", "qsa_verify_int8_direct", "note_launch", "observe_fine",
           "register", "captured_summary"]
