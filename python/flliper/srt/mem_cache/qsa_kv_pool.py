"""KV pools carrying the QSA sparse-attention indexer caches."""

from __future__ import annotations

from contextlib import nullcontext
from typing import List, Optional

import torch

from flliper.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from flliper.srt.mem_cache.memory_pool import GB, HybridLinearKVPool, MambaPool


def _index_k_bytes(*, kv_heads: int, head_dim: int, dtype: torch.dtype) -> int:
    return kv_heads * head_dim * dtype.itemsize


class QSATokenToKVPool(HybridLinearKVPool):
    """Hybrid KV pool with the minimal BF16 state required by simple QSA."""

    # Full-KV pages are a multiple of the compress ratio, so no group straddles pages;
    # ``compressed_slot = full_slot // ratio`` needs no ownership bookkeeping;
    # lifecycle rides the full-KV allocator and radix tree.
    # Full slot 0 is the reserved padding slot; compressed slot 0 is the inert dump.
    index_state_dtype = torch.bfloat16

    @classmethod
    def qsa_bytes_per_token(
        cls, *, kv_heads: int, head_dim: int, compress_ratio: int, num_layers: int
    ) -> int:
        """Per-token QSA index-cache cost: compressed keys only;
        the per-request pending ring is budgeted with the other per-request buffers."""
        index_k_bytes = _index_k_bytes(
            kv_heads=kv_heads, head_dim=head_dim, dtype=cls.index_state_dtype
        )
        return index_k_bytes // compress_ratio * num_layers

    def __init__(
        self,
        *,
        size: int,
        dtype: torch.dtype,
        page_size: int,
        head_num: int,
        head_dim: int,
        full_attention_layer_ids: List[int],
        device: str,
        mamba_pool: MambaPool,
        qsa_index_kv_heads: int,
        qsa_index_head_dim: int,
        qsa_compress_ratio: int,
        qsa_token_topk: int,
        num_request_slots: int,
        enable_memory_saver: bool = False,
        enable_kv_cache_copy: bool = False,
        start_layer: Optional[int] = None,
        full_kv_pool_class: Optional[type] = None,
        quant_method=None,
        post_capture_active: bool = False,
        qsa_slot_space: Optional[int] = None,
        qsa_index_on_rank: bool = True,
        qsa_ring_depth: Optional[int] = None,
        **fork_pool_kwargs,
    ):
        # #37500 port: this line's HybridLinearKVPool takes extra keyword
        # arguments (vmm_commit_chunk_bytes, swappable_backing, ...); pass
        # them through unchanged.
        if page_size <= 1 or page_size % qsa_compress_ratio != 0:
            raise ValueError(
                "compressed QSA requires a paged full-KV cache with the page "
                "a multiple of the compress ratio (compressed slots are "
                f"full_slot // ratio): page_size={page_size}, "
                f"ratio={qsa_compress_ratio}. With MambaRadixCache this "
                "needs the mamba extra-buffer strategy or "
                "--disable-radix-cache (see the Qwen4-Exp arg overrides)."
            )
        # super().__init__ computes mem_usage via the overridden get_kv_size_bytes,
        # so the QSA buffers get placeholders first; mem_usage is recomputed last.
        self.qsa_key_state_buffer_pool = []
        self.qsa_compressed_k_buffer_pool = []
        self.qsa_rope_position_buffer = torch.empty(0)
        super().__init__(
            size=size,
            dtype=dtype,
            page_size=page_size,
            head_num=head_num,
            head_dim=head_dim,
            full_attention_layer_ids=full_attention_layer_ids,
            device=device,
            mamba_pool=mamba_pool,
            enable_memory_saver=enable_memory_saver,
            enable_kv_cache_copy=enable_kv_cache_copy,
            use_mla=False,
            start_layer=start_layer,
            full_kv_pool_class=full_kv_pool_class,
            post_capture_active=post_capture_active,
            **fork_pool_kwargs,
        )
        # Upstream's HybridLinearKVPool takes the KV quant method; this line's
        # pool sizes fp8 KV by dtype and has no such parameter (fn1o boot,
        # 2026-09-16: "unexpected keyword argument 'quant_method'"). Kept on
        # the instance for the QSA buffers that consult it.
        self.quant_method = quant_method
        if (
            min(
                qsa_index_kv_heads,
                qsa_index_head_dim,
                qsa_compress_ratio,
                qsa_token_topk,
            )
            <= 0
        ):
            raise ValueError("QSA cache configuration values must be positive")
        if qsa_token_topk % qsa_compress_ratio != 0:
            raise ValueError("qsa_token_topk must be divisible by qsa_compress_ratio")
        self.qsa_compress_ratio = int(qsa_compress_ratio)
        self.qsa_index_head_dim = int(qsa_index_head_dim)
        self.qsa_index_kv_heads = int(qsa_index_kv_heads)
        self.qsa_token_topk = int(qsa_token_topk)
        self.qsa_block_topk = self.qsa_token_topk // self.qsa_compress_ratio
        # WP3 (DCP x QSA): under uneven DCP ``size`` is this rank's SLICE of
        # the KV rows, but the slot ids in req_to_token -- which the compressed
        # cache mirrors 1:ratio -- span the whole token space, and every rank
        # runs the replicated indexer over every token. fn1u boot 2026-09-16:
        # TP0 (4100 local rows of 32772) asserted in get_prefill_mqa_inputs,
        # index_select on a compressed buffer sized for 1025 groups with
        # global slot ids up to 8193. ``qsa_slot_space`` is that global
        # count; the compressed cache costs ratio-fold less than the full KV
        # (Qwen3.8-Flash-Next: 64 B/token/layer), so the full copy is cheap.
        slot_space = int(qsa_slot_space) if qsa_slot_space else int(size)
        if slot_space < int(size):
            raise ValueError(
                f"QSA slot space {slot_space} is smaller than this rank's KV rows {size}"
            )
        state_size = slot_space + page_size
        self.qsa_slot_space = slot_space
        # Compressed slots mirror the full-KV slot space 1:ratio; the "page"
        # seen by the scoring kernels is one full-KV page's worth of groups.
        self.qsa_compressed_page_size = page_size // self.qsa_compress_ratio
        self.qsa_compressed_capacity = -(state_size // -self.qsa_compress_ratio)
        # Pre-compression index-K state is a per-request ring, not a per-token cache:
        # only the pending group's ``ratio`` members must survive a forward,
        # addressed as ``req_pool_idx * depth + position % depth``.
        # Request slot 0 is never allocated, so rows [0, depth) are the inert dump.
        # qsa8: ``depth`` (``qsa_ring_depth``) is ``ratio`` without speculation; a
        # verify window of N tokens stores all N keys before compressing the groups
        # it closes, so it needs ``N + ratio - 1`` distinct rows rounded up to a ratio
        # multiple (``metadata.qsa_ring_depth_for``; 8 draft tokens at ratio 4 -> 12).
        if num_request_slots <= 0:
            raise ValueError(
                f"QSA pending ring needs request slots, got {num_request_slots}"
            )
        ring_depth = int(qsa_ring_depth) if qsa_ring_depth else self.qsa_compress_ratio
        if ring_depth < self.qsa_compress_ratio or ring_depth % self.qsa_compress_ratio:
            raise ValueError(
                "QSA pending ring depth must be a multiple of the compress ratio "
                f"and at least one group: depth={ring_depth}, "
                f"ratio={self.qsa_compress_ratio}"
            )
        self.qsa_ring_depth = ring_depth
        self.qsa_num_request_slots = int(num_request_slots)
        ring_slots = self.qsa_num_request_slots * self.qsa_ring_depth
        self.qsa_key_state_buffer_pool = [
            torch.zeros(
                (ring_slots, self.qsa_index_kv_heads, self.qsa_index_head_dim),
                dtype=self.index_state_dtype,
                device=device,
            )
            for _ in full_attention_layer_ids
        ]
        # Layer-independent MRoPE coordinate of every pending key;
        # the compress kernel rotates the pooled key at the group's real start position.
        self.qsa_rope_position_buffer = torch.zeros(
            (ring_slots, 3), dtype=torch.int64, device=device
        )
        if not qsa_index_on_rank:
            # S0: a Form A expert worker runs no indexer -- its attention
            # modules are host-only -- so it keeps no compressed index. An
            # empty per-layer list is the shape the HiCache assembler and the
            # cache controller already read as "no sidecar on this rank".
            # The pending ring and the RoPE row above stay (bytes, not MiB):
            # tail adopt and the flip carry name them per pool.
            self.qsa_compressed_flat = torch.zeros(
                (0,), dtype=self.index_state_dtype, device=device
            )
            self.qsa_compressed_k_buffer_pool = []
            k_size, v_size = self.get_kv_size_bytes()
            self.mem_usage = (k_size + v_size) / GB
            return
        # One contiguous allocation behind per-layer views: every layer's
        # compressed pages are addressable from a single base pointer.
        # under D's KV stage form the keys live in the kv_cache tag
        # beside the KV they index, so their top-stage pages can be unmapped
        # like the KV's (pdflip/d_seat_vram.kv_stage_born); off, and on a Form A
        # worker (its keys are no stage page), byte-identical.
        from flliper.srt.pdflip import d_seat_vram as _dsv

        _staged = _dsv.kv_stage_trims_here(int(size))
        with (
            self.full_kv_pool.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE)
            if _staged
            else nullcontext()
        ):
            self.qsa_compressed_flat = torch.zeros(
                (
                    len(full_attention_layer_ids),
                    self.qsa_compressed_capacity
                    * self.qsa_index_kv_heads
                    * self.qsa_index_head_dim,
                ),
                dtype=self.index_state_dtype,
                device=device,
            )
        if _staged:
            self.qsa_compressed_flat = _dsv.kv_stage_born(
                self.qsa_compressed_flat,
                pool_size=int(size),
                page_size=int(page_size),
                name="qsa_compressed",
                tokens_per_slot=self.qsa_compress_ratio,
                layers=len(full_attention_layer_ids),
                slots=self.qsa_compressed_capacity,
            )
        self.qsa_compressed_k_buffer_pool = [
            self.qsa_compressed_flat[layer_offset].view(
                self.qsa_compressed_capacity,
                self.qsa_index_kv_heads,
                self.qsa_index_head_dim,
            )
            for layer_offset in range(len(full_attention_layer_ids))
        ]
        k_size, v_size = self.get_kv_size_bytes()
        self.mem_usage = (k_size + v_size) / GB
        try:  # formhp-xid-door-1111: the QSA range checks' int64 counter / first-case words are made HERE, at the pool build, outside any graph capture
            from flliper.srt.layers.attention.qsa import oob_door as _oob_door

            _oob_door.prepare(device)
            from flliper.srt.layers.attention.qsa import topk_room as _topk_room  # v100-1225 (FORMHP-QSA-TOPK)

            _topk_room.prepare(device)
        except Exception as _exc:  # noqa: BLE001 -- an instrument: named, the kernels' counter() then refuses inside a capture instead of recording a lying fill
            import logging as _logging

            _logging.getLogger(__name__).warning("QSA-OOB counter prepare failed at the pool build (%s: %s)", type(_exc).__name__, _exc)

    #: formhp-pf2b-runner-1108 (adapted from pdflip p_layer_split's ``_p_layer_split_kv``): a PF2b stage on a Form B worker routes the QSA
    #: indexer buffers of its stage layers to its own host-geometry pool -- (stage pool, {layer id: dense index}); None (default) = every
    #: accessor below is exactly what it was.
    _p_layer_split_qsa = None

    def get_qsa_key_state_buffer(self, layer_id: int) -> torch.Tensor:
        sw = self._p_layer_split_qsa
        if sw is not None and layer_id in sw[1]:
            return sw[0].qsa_key_state_buffer_pool[sw[1][layer_id]]
        return self.qsa_key_state_buffer_pool[
            self._transfer_full_attention_id(layer_id)
        ]

    def set_qsa_key_state_buffer(
        self, layer_id: int, loc: torch.Tensor, token_k: torch.Tensor
    ) -> None:
        buffer = self.get_qsa_key_state_buffer(layer_id)
        buffer[loc.long()] = token_k.to(buffer.dtype)

    def set_qsa_rope_position_buffer(
        self, loc: torch.Tensor, positions: torch.Tensor
    ) -> None:
        positions = positions.long()
        if positions.ndim == 1:
            positions = positions.unsqueeze(0).expand(3, -1)
        if positions.ndim != 2 or positions.shape[0] != 3:
            raise ValueError(
                f"QSA RoPE positions must be [tokens] or [3, tokens], got {positions.shape}"
            )
        sw = self._p_layer_split_qsa
        buf = sw[0].qsa_rope_position_buffer if sw is not None else self.qsa_rope_position_buffer
        buf[loc.long()] = positions.transpose(0, 1)

    def get_qsa_rope_position_buffer(self, loc: torch.Tensor) -> torch.Tensor:
        sw = self._p_layer_split_qsa
        buf = sw[0].qsa_rope_position_buffer if sw is not None else self.qsa_rope_position_buffer
        return buf[loc.long()]

    def get_qsa_compressed_k_buffer(self, layer_id: int) -> torch.Tensor:
        # 23.09. (Task): a prefix restored from the HiCache carrier
        # brings this layer's compressed keys on the load stream; read them
        # only once that layer's H2D step is complete, as the K/V read does.
        sw = self._p_layer_split_qsa
        if sw is not None and layer_id in sw[1]:
            return sw[0].qsa_compressed_k_buffer_pool[sw[1][layer_id]]
        self._wait_for_layer(layer_id)
        return self.qsa_compressed_k_buffer_pool[
            self._transfer_full_attention_id(layer_id)
        ]

    def set_qsa_compressed_k_buffer(
        self, layer_id: int, loc: torch.Tensor, compressed_k: torch.Tensor
    ) -> None:
        buffer = self.get_qsa_compressed_k_buffer(layer_id)
        buffer[loc.long()] = compressed_k.to(buffer.dtype)

    def get_kv_size_bytes(self):
        k_size, v_size = super().get_kv_size_bytes()
        qsa_k_size = (
            sum(
                tensor.numel() * tensor.element_size()
                for tensor in self.qsa_key_state_buffer_pool
            )
            + sum(
                tensor.numel() * tensor.element_size()
                for tensor in self.qsa_compressed_k_buffer_pool
            )
            + self.qsa_rope_position_buffer.numel() * 8
        )
        return k_size + qsa_k_size, v_size
