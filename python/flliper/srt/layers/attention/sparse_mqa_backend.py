# SPDX-License-Identifier: Apache-2.0
"""Sparse multi-query attention backend: the full-attention half of the runtime's hybrid backend for Mistral Large 5's NoPE
attention layers (nemochonk-1219 s4; ``--attention-backend sparse_mqa``).

Per pass and layer: the tokens' K / V rows and indexer keys go into the runtime's K/V pool at the slots the runtime allocated
(``forward_batch.out_cache_loc``); every row's indexer scores the keys of its request BY POSITION through the request's
page-table row (``req_to_token``), takes the top-k positions, translates them to K/V slots; the attention reads those rows of
the pool (``qsa.sparse_attn.sparse_attn_rows_triton`` -- the rows kernel that already reads a streamed pool's ring). The
arithmetic is the mixer's (``models.mistral_large_5.SparseMQAMixer.pool_attend``); this class supplies what the runtime owns.

Nothing here is kept between passes and nothing becomes a host number in a decode / verify / draft pass: one program serves
eager and captured passes alike.

Fremdprojekte: sgl-project/sglang PR #59290 ``srt/layers/attention/sparse_mqa_backend.py`` (Apache-2.0) -- the form (metadata
off the forward batch, rows = positions + 1 causal keys, requests of the rows by mode); its scoring / top-k / attention kernels
are DeepGEMM, flashinfer's page-table top-k and FlashMLA sm_100, which this rig's cards do not run.
"""
from __future__ import annotations

import weakref
from typing import List, Optional, Tuple

import torch

from flliper.srt.layers.attention.base_attn_backend import AttentionBackend

__all__ = ["SparseMqaAttnBackend", "SparseMqaMultiStepDraftBackend", "request_rows"]


def request_rows(forward_batch, num_rows: int) -> Tuple[List[int], bool]:
    """(bounds, captured): request b of the batch owns rows [bounds[b], bounds[b + 1]) of the pass. Decode: one row a request;
    target verify / draft extend: ``draft_token_num`` contiguous rows a request (chain drafts); a prefill: the extend lengths
    (host numbers the batch carries). ``captured`` = the pass may be recorded (no value may size anything)."""
    mode = forward_batch.forward_mode
    bs = int(forward_batch.batch_size)
    if mode.is_decode_or_idle():
        w = max(1, num_rows // max(1, bs))
        return [b * w for b in range(bs + 1)], True
    if mode.is_target_verify() or mode.is_draft_extend_v2():
        w = num_rows // max(1, bs)
        return [b * w for b in range(bs + 1)], True
    lens = forward_batch.extend_seq_lens_cpu
    if lens is None:
        lens = forward_batch.extend_seq_lens.tolist()
    bounds = [0]
    for n in lens:
        bounds.append(bounds[-1] + int(n))
    return bounds, False


class SparseMqaAttnBackend(AttentionBackend):
    needs_cpu_seq_lens: bool = False

    def __init__(self, model_runner):
        super().__init__()
        pool = model_runner.token_to_kv_pool
        if not hasattr(pool, "get_index_k_buffer"):
            raise TypeError(f"sparse MQA needs a K/V pool with token-exact index keys (SparseMqaTokenToKVPool), got "
                            f"{type(pool).__name__}")
        self.token_to_kv_pool = pool
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.device = model_runner.device
        try:  # nemochonk-1222 (v100): this backend reads its prompts from the prompt arena -- CHUNK-FIT admits (books) it only for a backend that does
            from flliper.srt import formhp_kvstream as _ks_ab

            _ks_ab.note_arena_backend(True)
            _ks_ab.note_stages_all(True)                    # and stages every other request of a pass, cached prefix or not (:meth:`_streamed`)
        except Exception:  # noqa: BLE001 -- no stream module: no arena
            pass
        # what the speculative worker sizes its chain bookkeeping by (eagle_worker_v2._finish_draft_tree reads it off the
        # target's backend): the page table's width bounds every sequence
        ctx = getattr(getattr(model_runner, "model_config", None), "context_len", None)
        self.max_context_len = int(ctx) if ctx else int(self.req_to_token_pool.req_to_token.shape[1])
        self._model_ref = None
        model = getattr(model_runner, "model", None)
        if model is not None and not getattr(model_runner, "is_draft_worker", False):       # v100-1224 (FORMHP-ROWS-PREWARM): this backend's build of the QSA rows kernel is loaded before the server answers anybody (:meth:`rows_prewarm_signatures`)
            from flliper.srt.layers.attention.qsa.sparse_attn import register_rows_prewarm_provider

            self._model_ref = weakref.ref(model)
            register_rows_prewarm_provider(self)

    #: nemochonk-1219 (d4): this backend builds NO snapshot before the forward -- every layer reads the page table (``req_to_token``, the
    #: pool the scheduler's next iteration writes) inside the forward / the replayed graph (:meth:`_forward`). A runner that publishes the
    #: WAR barrier's read-done event "after the snapshot" would publish it BEFORE this backend's last read of the shared pool: the
    #: scheduler's next page-table write (the positions behind the accepted ones = this pass's rejected rows) then races the pass's read.
    #: Runners ask :func:`reads_pool_in_forward` and publish after the forward instead.
    reads_pool_in_forward = True

    def rows_prewarm_signatures(self) -> list:
        """v100-1224 (FORMHP-ROWS-PREWARM): the build of the QSA rows kernel this rank's sparse MQA launches (``models.mistral_large_5._rows_attend``), named for the start's warm-up (qsa/rows_prewarm):
        the first attention layer's heads, head width, 16-bit type, its top-k as the rows' width, and the pool's own cells (int8 with their scales, or BF16). Nobody named it before, and what a capture launched
        is known by a weak reference to a view of the pool that is gone by then: the start said "skipped", and the first short follow-up of every start loaded the kernel (the 95B: 550 instead
        of 156 ms). Empty = this rank launches none."""
        from flliper.srt import formhp_kvint8 as _ki
        from flliper.srt.layers.attention.qsa.sparse_attn import rows_prewarm_signature
        from flliper.srt.models.mistral_large_5 import SparseMQAMixer

        model = self._model_ref() if self._model_ref is not None else None
        pool = self.token_to_kv_pool
        for m in (model.modules() if model is not None else ()):
            if not isinstance(m, SparseMQAMixer) or getattr(m, "layer_id", None) is None:
                continue
            k_pool, v_pool, kv8 = pool.get_key_buffer(m.layer_id), pool.get_value_buffer(m.layer_id), _ki.pool_geometry(pool)
            if m.dtype_ != torch.bfloat16 or not (k_pool.dtype == torch.bfloat16 or (kv8 is not None and k_pool.dtype == torch.uint8)):
                return []                                    # the torch form serves it (SparseMQAMixer's kernel "auto")
            return [rows_prewarm_signature(heads=m.heads, head_dim=m.hd, dtype=m.dtype_, k=int(m.indexer.topk), k_pool=k_pool, v_pool=v_pool, source="derived", kv_int8=kv8)]
        return []

    # ---- metadata: everything is read off the forward batch per layer ----------------------------------------------------------
    def init_forward_metadata(self, forward_batch):
        pass

    def init_forward_metadata_out_graph(self, forward_batch, in_capture: bool = False):
        pass

    def init_forward_metadata_in_graph(self, forward_batch):
        pass

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        pass

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def update_verify_buffers_to_fill_after_draft(self, spec_info, cuda_graph_bs: Optional[int]):
        pass

    # ---- forward ----------------------------------------------------------------------------------------------------------------
    def _streamed(self, layer, captured: bool, forward_batch=None, bounds=None, n_ctx=None):
        """(resolve, stage) for a pool whose K/V live in host RAM (``formhp_kvstream``), else (None, None): the pool's buffers
        are read by slot. ``resolve`` (a captured decode / verify pass, few rows): the selected slots become resident in the
        layer's ring and are translated to its rows, on the device, inside the recording. ``stage`` (a prefill chunk): the
        selected slots are gathered from the host copy into one compact K and V buffer -- the rows of a prefill never go
        through the ring (they would evict the decode's resident set and need a ring of chunk x top-k pages).

        nemochonk-1219 (k24): ``stage(b, sel, slots, n)`` is Qwen's staged extend for request ``b`` of the pass, taken over line for line
        (``qwen_sparse_attn_backend._forward_streamed_prefix_extend``, formhp-attncompact-always-1103 / formhp-stagepersist-1103): the
        width noted for the CHUNK-FIT price (``note_topk_cells``), ``stage_plan`` (compact: only the cells the picks name, through the
        static-shape ``compact_cells`` -- no ``torch.unique``, no host wait), the slot rows of those cells, ONE gather of K and V into the
        prompt's persistent buffer (``stage_acquire``: one pair for every layer and chunk of the prompt, booked by CHUNK-FIT; None = the
        per-call buffer, named with its reason), the instruments (``note_staged`` / ``note_compact`` / ``note_attn_stage``). Returns
        (K, V, the picks renumbered into them, release) -- ``release`` ends the lease after the attention's launch (stream order keeps the
        next layer's gather behind it)."""
        from flliper.srt import formhp_kvstream as _ks

        sp = _ks.pool_streams(self.token_to_kv_pool)
        if sp is None:
            return None, None
        ls = _ks.layer_stream(self.token_to_kv_pool, layer.layer_id)
        if captured:
            ls.arena_sink = None                # nemochonk-1222: a capture never writes into the prompt arena
            return ls.resolve, None
        end_lens = getattr(forward_batch, "kvs_end_lens", None) if forward_batch is not None else None
        rids = getattr(forward_batch, "rids", None) if forward_batch is not None else None
        ext = [int(bounds[i + 1]) - int(bounds[i]) for i in range(len(bounds) - 1)] if bounds else []
        seq = [int(c) for c in (n_ctx or ())]
        pass_cap = {}
        # nemochonk-1222 (v100): the PROMPT ARENA (formhp_kvstream.ArenaUse) -- a pass CHUNK-FIT admitted (one request) keeps its prompt's
        # cells per layer on the card: the store's packed cells go into it (the sink below, armed for this layer's ONE store), the attention reads its picks
        # by position from it; the classic staging below serves everything else (and any call the arena refuses, named)
        arena = _ks.arena_for(forward_batch, ls, sp, bounds, seq, end_lens, rids) if bounds else None
        ls.arena_sink = arena.write if arena is not None else None

        def classic_stage(b: int, sel: torch.Tensor, slots: torch.Tensor, n: int):
            import time

            m, cpr = int(sel.shape[0]), int(sel.shape[1])
            _ks.note_topk_cells(cpr)
            if "cells" not in pass_cap:  # W2: the pass makes its ONE buffer for the LARGEST capacity of its requests
                pass_cap["cells"] = _ks.pass_capacity_cells(end_lens, seq, ext, cpr) if end_lens is not None else 0
            t0 = time.perf_counter()
            ev = _ks.attn_events(sel)
            _ks.ev_record(ev, 0)
            n_buf, compact, scr = _ks.stage_plan(n, m, cpr, int(sel.element_size()), int(slots.element_size()))
            sel_k, cnt, cev = sel, None, None
            if compact:
                cev = _ks.compact_events(sel)
                _ks.ev_record(cev, 0)
                cells, sel_k, count, _path = _ks.compact_cells(sel, n, n_buf)
                _ks.ev_record(cev, 1)
                rows = slots.index_select(0, cells.clamp(min=0))
                rows.masked_fill_(cells < 0, -1)
                del cells
                n_stage = n_buf
                cnt = _ks.count_to_host(sel, count)
            else:
                rows = slots[:n]
                n_stage = n
            lease = _ks.stage_acquire(
                sel.device, n_stage, (end_lens[b] if end_lens is not None and b < len(end_lens) else None), n - m, m, ls.row_bytes,
                rid=(rids[b] if rids is not None and b < len(rids) else None), n_seq=n, compact=compact, cpr=cpr, pass_cap=pass_cap["cells"],
            )
            try:
                shape = (n_stage, int(sp.head_num), -1)
                k = ls.gather_rows(rows, "k", count_bytes=not compact, out=None if lease is None else lease.k).view(sp.store_dtype).reshape(shape)
                v = ls.gather_rows(rows, "v", count_bytes=not compact, out=None if lease is None else lease.v).view(sp.store_dtype).reshape(shape)
            except BaseException:
                if lease is not None:
                    lease.release()
                raise
            if sp.store_dtype != sp.dtype:
                k, v = k.view(sp.dtype), v.view(sp.dtype)
            t1 = time.perf_counter()
            _ks.ev_record(ev, 1)
            nbytes = int(k.numel() * k.element_size() + v.numel() * v.element_size())
            # the bytes THIS call allocated (+ the index scratch): the persistent pair counts at the call that made it, the calls that re-use it add none
            _ks.note_staged((nbytes if lease is None else lease.new_bytes) + scr)

            def release() -> None:
                if lease is not None:
                    lease.release()
                _ks.ev_record(ev, 2)
                if compact:
                    _ks.note_compact(n, n_stage, cnt, lanes=m * cpr, scratch=scr, cev=cev)
                _ks.note_attn_stage(n, m, nbytes, (t1 - t0) * 1000.0, (time.perf_counter() - t1) * 1000.0, ev, eligible=compact, compacted=compact)

            return k, v, sel_k.to(torch.int32).contiguous(), release

        def stage(b: int, sel: torch.Tensor, slots: torch.Tensor, n: int):
            if arena is not None and b == arena.b:
                ls.arena_sink = None            # one store per layer and pass: never armed beyond it
                got = arena.stage(sel, slots, n)
                if got is not None:
                    return got
                arena.release()
            return classic_stage(b, sel, slots, n)

        stage.classic = classic_stage
        stage.arena = arena
        return None, stage

    def _forward(self, q, layer, forward_batch, save_kv_cache: bool) -> torch.Tensor:
        n = int(q.shape[0])
        bounds, captured = request_rows(forward_batch, n)
        # v100 p3 (Basalt's decode): the page table is read IN PLACE by the score kernel and
        # the SDSA top-k (models.mistral_large_5.PageRows) -- no [requests, width] gather a layer (8 x 39 us a bs8 round, 32 MB each at a 1M
        # width). Still read inside the forward (d4 below: the WAR barrier's read-done event follows the forward). The row indices are the
        # forward batch's own tensor (a captured pass: the capture's static int64 buffer, runner_utils/buffers.py) -- int64 is the form the
        # kernels read; another dtype is converted here, by name, never read as int64.
        from flliper.srt.models.mistral_large_5 import PageRows

        rows_idx = forward_batch.req_pool_indices
        if rows_idx.dtype != torch.int64:
            rows_idx = rows_idx.to(torch.int64)
        page = PageRows(self.req_to_token_pool.req_to_token, rows_idx)
        width = int(page.shape[1])
        pos = forward_batch.positions[:n]
        if captured:
            n_ctx = [width] * (len(bounds) - 1)
        else:
            lens = forward_batch.extend_seq_lens_cpu
            prefix = forward_batch.extend_prefix_lens_cpu
            if lens is None or prefix is None:
                lens, prefix = forward_batch.extend_seq_lens.tolist(), forward_batch.extend_prefix_lens.tolist()
            n_ctx = [min(width, int(p) + int(m)) for p, m in zip(prefix, lens)]
        resolve, stage = self._streamed(layer, captured, forward_batch, bounds, n_ctx)
        return layer.pool_attend(q, self.token_to_kv_pool, forward_batch.out_cache_loc[:n], page, bounds, pos, n_ctx,
                                 save=save_kv_cache, resolve=resolve, stage=stage, clock=forward_batch)

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache: bool = True, **kwargs) -> torch.Tensor:
        return self._forward(q, layer, forward_batch, save_kv_cache)

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache: bool = True, **kwargs) -> torch.Tensor:
        return self._forward(q, layer, forward_batch, save_kv_cache)


def war_late() -> bool:
    """``FLLIPER_FORMHP_WAR_READ_DONE_LATE`` (default 1; 0 = the comparison: read-done where the runner always published it)."""
    import os

    return str(os.environ.get("FLLIPER_FORMHP_WAR_READ_DONE_LATE", "1")).strip() != "0"


def reads_pool_in_forward(backend) -> bool:
    """True when ``backend`` reads the scheduler-written pool inside its forward (no snapshot before it) and the late read-done is on."""
    return bool(getattr(backend, "reads_pool_in_forward", False)) and war_late()


class SparseMqaMultiStepDraftBackend:
    reads_pool_in_forward = True                              # its per-step backends are :class:`SparseMqaAttnBackend`

    """The per-step backends of a chain draft (MTP head, ``--speculative-eagle-topk 1``): one :class:`SparseMqaAttnBackend` a
    further draft step. The steps need no metadata of their own -- each reads its rows (slots, positions) off the forward batch
    the draft worker advances step by step -- so every metadata hook is empty."""

    needs_cpu_seq_lens: bool = False

    def __init__(self, model_runner, topk: int, speculative_num_steps: int):
        if topk != 1:
            raise NotImplementedError("sparse MQA drafts are chains (--speculative-eagle-topk 1)")
        self.model_runner = model_runner
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.attn_backends = [SparseMqaAttnBackend(model_runner) for _ in range(speculative_num_steps - 1)]
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.req_to_token_pool = model_runner.req_to_token_pool

    def init_forward_metadata(self, forward_batch):
        pass

    def init_forward_metadata_out_graph(self, forward_batch, in_capture: bool = False):
        pass

    def init_forward_metadata_in_graph(self, forward_batch):
        pass

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        pass

    def get_cuda_graph_seq_len_fill_value(self):
        return 1
