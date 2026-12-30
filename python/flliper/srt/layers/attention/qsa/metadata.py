"""Metadata owned by the simple QSA implementation.

QSA intentionally does not inherit the NSA metadata abstraction. This module
contains only fields and transforms consumed by the indexer.
"""

from __future__ import annotations

from typing import Optional, Tuple

import msgspec
import torch

from flliper.srt.layers.attention.qsa.kernel import qsa_fast_topk


def build_qsa_row_ranges(
    sequence_lengths: torch.Tensor,
    query_positions: torch.Tensor,
    query_sequence_ids: torch.Tensor,
    compress_ratio: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build packed compressed-key ranges for prefill scoring."""

    sequence_lengths = sequence_lengths.to(dtype=torch.int32)
    compressed_lengths = torch.div(
        sequence_lengths, compress_ratio, rounding_mode="floor"
    )
    compressed_cu_seqlens = torch.nn.functional.pad(
        compressed_lengths.cumsum(0), (1, 0)
    ).to(torch.int32)
    query_sequence_ids = query_sequence_ids.to(
        device=sequence_lengths.device, dtype=torch.long
    )
    row_starts = compressed_cu_seqlens.index_select(0, query_sequence_ids)
    visible_blocks = torch.div(
        query_positions.to(device=sequence_lengths.device, dtype=torch.int32) + 1,
        compress_ratio,
        rounding_mode="floor",
    )
    max_blocks = compressed_lengths.index_select(0, query_sequence_ids)
    row_ends = row_starts + torch.minimum(visible_blocks, max_blocks)
    return row_starts, row_ends, compressed_cu_seqlens


_PLAN_STATS = {"built": 0, "reused": 0, "host_lens": 0, "synced": 0}
_PLAN_LOG_EVERY = 512


def _prefill_key_slots(md, sequence_lengths: torch.Tensor) -> Optional[torch.Tensor]:
    """formhp-pfgap-1110: the compressed slots of every sequence's complete blocks, packed in sequence order (``None`` = no complete
    block). The old per-layer build, one ``index_select`` per sequence and a ``cat``, is the same gather as ONE ``index_select`` over
    these slots (bit-identical). Built once per forward when the metadata carries a plan dict and the host lengths (the batch's own
    host mirror, no device read); otherwise built per call as before (a device ``tolist()``)."""
    plan = getattr(md, "prefill_plan", None)
    host = getattr(md, "sequence_lengths_cpu", None)
    table = md.token_slot_table
    if plan is not None and host is not None and "locs" in plan and plan.get("table") is table and plan.get("host") == host:
        _PLAN_STATS["reused"] += 1
        return plan["locs"]
    if host is not None:
        lens = [int(x) for x in host]
        _PLAN_STATS["host_lens"] += 1
    else:
        lens = [int(x) for x in sequence_lengths.tolist()]  # a device read: the sync the host lengths avoid
        _PLAN_STATS["synced"] += 1
    ratio = md.compress_ratio
    parts = []
    for sequence_id, length in enumerate(lens):
        complete_blocks = length // ratio
        if complete_blocks == 0:
            continue
        # compressed slot = first raw slot // ratio; the allocator is page-aligned,
        # so each group is contiguous in one page (see QSATokenToKVPool).
        parts.append(table[sequence_id, : complete_blocks * ratio : ratio].long() // ratio)
    locs = None if not parts else (parts[0] if len(parts) == 1 else torch.cat(parts, dim=0))
    _PLAN_STATS["built"] += 1
    if plan is not None and host is not None:
        plan["locs"], plan["table"], plan["host"] = locs, table, host
    n = _PLAN_STATS["built"]
    if n == 1 or n % _PLAN_LOG_EVERY == 0:
        import logging

        logging.getLogger(__name__).info(
            "FORMHP-QSA-PREFILL-KEYS host_lens=%s built=%d reused=%d host_lens_used=%d device_synced=%d (the packed compressed-key slots "
            "of an extend pass: built once per forward from the batch's host lengths, one gather per QSA layer; device_synced = the old "
            "per-layer device read)", host is not None, n, _PLAN_STATS["reused"], _PLAN_STATS["host_lens"], _PLAN_STATS["synced"])
    return locs


class QSAIndexerMetadata(msgspec.Struct, frozen=True):
    """All per-forward metadata consumed specifically by ``QSAIndexer``.

    Row layout contract:

    - ``sequence_lengths``/``token_slot_table`` carry one row per *sequence*
      for extend modes and one row per *query token* for the paged modes
      (decode, target_verify, draft_extend).
    - ``token_to_batch_idx`` maps every query/token row handled by the indexer
      onto a row of ``sequence_lengths``/``token_slot_table``; DP attention
      token padding adds physical rows beyond this mapping, never inside it.
    - For the paged modes the mapping is the identity
      (``arange(num_query_rows)``), so page-table/MQA inputs built per
      ``sequence_lengths`` row line up with per-query sparse-attention rows.
    """

    sequence_lengths: torch.Tensor
    token_to_batch_idx: torch.Tensor
    token_slot_table: torch.Tensor
    out_cache_loc: torch.Tensor
    token_to_kv_pool: object
    compress_ratio: int
    block_topk: int
    req_pool_indices: Optional[torch.Tensor] = None
    # Parallel per-group arrays for the groups compressed this forward:
    # slot, sequence-local group-end position, and owning metadata row.
    # The first member's token row in this forward's packed tensors is extend only,
    # where group-aligned chunks keep every member in-chunk; None on paged forwards.
    write_locs: Optional[torch.Tensor] = None
    compress_group_positions: Optional[torch.Tensor] = None
    compress_sequence_ids: Optional[torch.Tensor] = None
    compress_member_rows: Optional[torch.Tensor] = None
    is_cuda_graph: bool = False
    graph_write_locs: Optional[torch.Tensor] = None
    graph_compressed_page_table: Optional[torch.Tensor] = None
    graph_compressed_lengths: Optional[torch.Tensor] = None
    graph_prefix_lengths: Optional[torch.Tensor] = None
    decode_page_table: Optional[torch.Tensor] = None
    decode_lengths: Optional[torch.Tensor] = None
    decode_logical_positions: Optional[torch.Tensor] = None
    pending_ring_slots: Optional[torch.Tensor] = None
    compress_group_ring_locs: Optional[torch.Tensor] = None
    extend_rope_matrix: Optional[torch.Tensor] = None
    graph_ring_group_locs: Optional[torch.Tensor] = None
    # S37 (rc10, MIXED-D x QSA): the 1-token TAIL rows of a MIXED forward (running decodes mixed into a
    # short D prefill, mix_with_running) are DECODE rows: their token always goes to its pending-ring slot
    # (``ring_always_rows``, one flag per sequence row) and the group their length completes is compressed from
    # the ring (``tail_write_locs`` / ``tail_group_ring_locs``), exactly like a decode step -- never as an extend
    # whose prefix would split a group (K11).
    ring_always_rows: Optional[torch.Tensor] = None
    tail_write_locs: Optional[torch.Tensor] = None
    tail_group_ring_locs: Optional[torch.Tensor] = None
    # formhp-idxgroup-1105 (H3 / M6 interface): the verify layout of a target-verify forward,
    # set ONLY where the QSA rows are built from the same layout -- request r owns query rows verify_qo_indptr[r] ..
    # verify_qo_indptr[r+1]-1 (int32 [bs+1] on the device, request-major, rows of one request contiguous and in position order;
    # RaggedVerifyLayout.qo_indptr_device under M6), verify_lens_cpu the same lengths on the host (required: the bucket is derived
    # from them and they must sum to the rows), verify_max_q_len an optional host bound checked against them. None = the indexer
    # derives today's uniform layout (bs x draft_token_num rows) itself (QSAIndexer._verify_groups).
    verify_qo_indptr: Optional[torch.Tensor] = None
    verify_lens_cpu: Optional[tuple] = None
    verify_max_q_len: Optional[int] = None
    # formhp-pfgap-1110 (QSA indexer host gap): an extend batch's sequence lengths on the HOST (the batch's own host mirror,
    # ``qwen_sparse_attn_backend.qsa_forward_lens``) and a per-forward cache of the packed compressed-key slots. Every QSA layer of
    # the pass gathers its packed keys with the same slots (they depend on the lengths and the slot table, not on the layer): the
    # device ``sequence_lengths.tolist()`` per layer was a device sync (12 per pass: the host waited for every kernel queued before it,
    # then the card idled while the host built the indexer's launches -- PFDENSE ``attn.indexer`` host 334 ms against card 30 ms at
    # 1-4k rows, the pass's other_between_wait_ms 160-270 ms). None = the old per-layer build.
    sequence_lengths_cpu: Optional[tuple] = None
    prefill_plan: Optional[dict] = None

    def get_seqlens_int32(self) -> torch.Tensor:
        return self.sequence_lengths.to(torch.int32)

    def get_token_slot_table(self) -> torch.Tensor:
        return self.token_slot_table

    def get_seqlens_expanded(self) -> torch.Tensor:
        return self.get_seqlens_int32().index_select(
            0, self.get_token_to_batch_idx().long()
        )

    def get_token_to_batch_idx(self) -> torch.Tensor:
        return self.token_to_batch_idx

    def topk_transform(
        self,
        logits: torch.Tensor,
        topk: int,
        row_starts: Optional[torch.Tensor] = None,
        row_ends: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if topk != self.block_topk:
            raise ValueError(
                f"QSA compressed top-k must be {self.block_topk}, got {topk}"
            )
        if row_starts is None or row_ends is None:
            raise ValueError("QSA top-k transform requires row_starts and row_ends")
        return qsa_fast_topk(logits, row_starts, row_ends, topk=self.block_topk)

    def get_prefill_mqa_inputs(
        self,
        layer_id: int,
        positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather packed compressed K and ragged ranges for prefill MQA."""

        pool = self.token_to_kv_pool
        ratio = self.compress_ratio
        compressed_buffer = pool.get_qsa_compressed_k_buffer(layer_id)
        sequence_lengths = self.sequence_lengths.to(torch.int32)
        compressed_locs = _prefill_key_slots(self, sequence_lengths)
        compressed_keys = (
            compressed_buffer.index_select(0, compressed_locs)
            if compressed_locs is not None
            else compressed_buffer.new_empty(
                (0, pool.qsa_index_kv_heads, pool.qsa_index_head_dim)
            )
        )
        num_valid_tokens = self.token_to_batch_idx.numel()
        if positions.numel() < num_valid_tokens:
            raise ValueError(
                "QSA prefill positions are shorter than the request mapping: "
                f"positions={positions.numel()}, mapping={num_valid_tokens}"
            )
        positions = positions[:num_valid_tokens]
        row_starts, row_ends, _ = build_qsa_row_ranges(
            sequence_lengths,
            positions.to(sequence_lengths.device),
            self.token_to_batch_idx.to(sequence_lengths.device),
            self.compress_ratio,
        )
        return compressed_keys, row_starts, row_ends, sequence_lengths

    def get_decode_mqa_inputs(
        self, layer_id: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Paged compressed-K cache inputs for decode MQA, one row per query row."""

        pool = self.token_to_kv_pool
        num_rows = self.sequence_lengths.numel()
        if self.token_slot_table.shape[0] != num_rows:
            raise ValueError(
                "QSA decode page-table rows must match the per-query sequence "
                f"lengths: table_rows={self.token_slot_table.shape[0]}, "
                f"rows={num_rows}"
            )
        compressed_cache = pool.get_qsa_compressed_k_buffer(layer_id).reshape(
            -1,
            pool.qsa_compressed_page_size,
            pool.qsa_index_kv_heads,
            pool.qsa_index_head_dim,
        )
        if self.is_cuda_graph:
            if (
                self.graph_compressed_page_table is None
                or self.graph_compressed_lengths is None
            ):
                raise RuntimeError("QSA CUDA graph decode metadata is incomplete")
            return (
                compressed_cache,
                self.graph_compressed_page_table,
                self.graph_compressed_lengths,
                self.graph_compressed_page_table.shape[1]
                * pool.qsa_compressed_page_size,
            )
        if self.decode_page_table is not None and self.decode_lengths is not None:
            return (
                compressed_cache,
                self.decode_page_table,
                self.decode_lengths,
                self.decode_page_table.shape[1] * pool.qsa_compressed_page_size,
            )
        compressed_page_table, compressed_lengths = compressed_decode_view(
            num_pages=int(pool.qsa_compressed_capacity) // int(pool.qsa_compressed_page_size),
            compressed_page_size=pool.qsa_compressed_page_size,
            compress_ratio=self.compress_ratio,
            sequence_lengths=self.sequence_lengths,
            token_slot_table=self.token_slot_table,
        )
        return (
            compressed_cache,
            compressed_page_table,
            compressed_lengths,
            compressed_page_table.shape[1] * pool.qsa_compressed_page_size,
        )


def qsa_ring_depth_for(compress_ratio: int, window: int) -> int:
    """Pending-ring rows per request for a forward of ``window`` tokens per request.

    Every token of a decode-like forward (decode, target verify, draft extend) stores its
    pre-compression index key BEFORE any group of that forward is compressed. A window
    ``[p, p + window)`` closes groups whose oldest member is as old as ``p - ratio + 1``,
    so the positions ``[p - ratio + 1, p + window)`` must sit in distinct rows: depth
    ``>= window + ratio - 1``, rounded up to a ratio multiple. window 1 (plain decode)
    gives ``ratio``, the historical one-group ring. qsa8 (boot 1026_063048, DFlash2 block 8:
    'Qwen QSA requires speculative_num_draft_tokens <= the QSA compress ratio (4)'):
    8 draft tokens at ratio 4 -> 12 rows. The old <= ratio bound was not enough either:
    a 4-token window starting at p % 4 == 3 overwrote positions p-3..p-1 with p+1..p+3
    before compressing the group p-3..p."""
    ratio = int(compress_ratio)
    window = max(1, int(window))
    if ratio <= 0:
        raise ValueError(f"QSA compress ratio must be positive, got {ratio}")
    return -(-(window + ratio - 1) // ratio) * ratio


def qsa_ring_depth(pool, compress_ratio: Optional[int] = None) -> int:
    """The pool's pending-ring rows per request (``qsa_ring_depth``); pools and test
    doubles from before qsa8 carry only the ratio, which was the depth then."""
    ratio = int(compress_ratio if compress_ratio is not None else pool.qsa_compress_ratio)
    depth = getattr(pool, "qsa_ring_depth", None) if pool is not None else None
    return int(depth) if depth else ratio


def build_pending_ring_slots(
    *,
    token_to_batch_idx: torch.Tensor,
    req_pool_indices: torch.Tensor,
    sequence_lengths: torch.Tensor,
    logical_positions: torch.Tensor,
    compress_ratio: int,
    is_extend: bool,
    always_rows: Optional[torch.Tensor] = None,
    ring_depth: Optional[int] = None,
) -> torch.Tensor:
    """Pending-ring slot ``req_pool_idx * depth + position % depth`` per token
    (``depth`` = ``ring_depth``, default ``compress_ratio``; see ``qsa_ring_depth_for``).
    On extend, tokens before the pending tail dump into rows [0, depth),
    which no request owns (request slot 0 is never allocated); CUDA-graph safe.
    S37: ``always_rows`` (bool per sequence row) marks the decode TAIL rows of a MIXED forward -- their token is
    stored like a decode token, always in its ring slot (a tail whose length closes a group is compressed from the
    ring right after)."""
    depth = int(ring_depth) if ring_depth else int(compress_ratio)
    rows = token_to_batch_idx.long()[: logical_positions.numel()]
    requests = req_pool_indices.long()[rows]
    positions = logical_positions.long()
    slots = requests * depth + positions % depth
    if is_extend:
        lengths = sequence_lengths.long()[rows]
        pending = positions >= (lengths // compress_ratio) * compress_ratio
        if always_rows is not None:
            pending = pending | always_rows.to(device=pending.device, dtype=torch.bool)[rows]
        slots = torch.where(pending, slots, positions % depth)
    return slots


def build_group_ring_slots(
    *,
    req_pool_indices: torch.Tensor,
    group_end_positions: torch.Tensor,
    sequence_ids: torch.Tensor,
    compress_ratio: int,
    ring_depth: Optional[int] = None,
) -> torch.Tensor:
    """Ring slots of a planned group's ``compress_ratio`` members, oldest first."""
    depth = int(ring_depth) if ring_depth else int(compress_ratio)
    requests = req_pool_indices.long()[sequence_ids]
    offsets = torch.arange(
        compress_ratio - 1,
        -1,
        -1,
        device=group_end_positions.device,
        dtype=torch.long,
    )
    positions = (group_end_positions[:, None] - offsets[None, :]).clamp_min(0)
    return requests[:, None] * depth + positions % depth


def build_rope_position_matrix(
    rope_positions: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    """This forward's RoPE coordinates as the [tokens, 3] layout the fused
    compress kernel reads."""
    if rope_positions.ndim == 1:
        return (
            rope_positions[:num_tokens].long().unsqueeze(1).expand(-1, 3)
        ).contiguous()
    return rope_positions[:, :num_tokens].long().transpose(0, 1).contiguous()


def compressed_decode_view(
    *,
    compressed_page_size: int,
    compress_ratio: int,
    sequence_lengths: torch.Tensor,
    token_slot_table: torch.Tensor,
    num_pages: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compressed page table and lengths for decode MQA.

    ``num_pages`` (formhp-xid-door-1111 (A)): the compressed pages the pool's buffer holds. An entry INSIDE a row's used length that is >= it (a bad slot from req_to_token:
    hf6w 301059 x 64) becomes page 0 and is COUNTED (``qsa/oob_door``), never an address outside the allocation; None = unchecked (callers without a pool).

    Page-table entries are full-KV page ids read off the page-aligned
    token-slot rows; the scoring kernel converts them to compressed
    slots as page_id * compressed_page_size + block_in_page. Entries
    past a row's compressed length are stale-but-unread (bounded by
    compressed_lengths); clamp keeps them non-negative.
    """
    full_page = compressed_page_size * compress_ratio
    compressed_lengths = torch.div(
        sequence_lengths.to(torch.int32),
        compress_ratio,
        rounding_mode="floor",
    )
    pages = (token_slot_table[:, ::full_page].long() // full_page).clamp_min(0)
    if num_pages is not None:
        from flliper.srt.layers.attention.qsa import oob_door

        used = torch.arange(pages.shape[1], device=pages.device)[None, :] < (
            (sequence_lengths.long() + full_page - 1) // full_page
        )[:, None]
        pages = oob_door.guard_values(pages, int(num_pages), pages.device, used)
    compressed_page_table = pages.to(torch.int32)
    return compressed_page_table, compressed_lengths


__all__ = [
    "QSAIndexerMetadata",
    "build_qsa_row_ranges",
    "build_pending_ring_slots",
    "build_group_ring_slots",
    "qsa_ring_depth",
    "qsa_ring_depth_for",
    "build_rope_position_matrix",
    "compressed_decode_view",
]
