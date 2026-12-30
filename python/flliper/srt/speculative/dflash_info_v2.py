"""DFLASH spec-v2 overlap scheduling data structures."""

import contextlib
import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from flliper.srt.environ import envs
from flliper.srt.managers.schedule_batch import ScheduleBatch
from flliper.srt.mem_cache import home_stream as _home
from flliper.srt.mem_cache.common import (
    alloc_paged_token_slots_extend,
    alloc_token_slots,
    check_req_to_token_row,
    get_alloc_reserve_per_decode,
    get_last_loc,
)
from flliper.srt.runtime_context import get_server_args
from flliper.srt.speculative.spec_info import SpecInput, SpecInputType
from flliper.srt.speculative.spec_utils import assign_req_to_token_pool_func

logger = logging.getLogger(__name__)

_OVERLAP_PLAN_STREAMS: dict[str, torch.cuda.Stream] = {}
#: qwen-1224: reservations that came while the card was still on its way to the lengths of the one before (see :meth:`DFlashDraftInputV2.prepare_for_decode`)
LENS_LATE = {"n": 0}


def _fetched_mark(t: torch.Tensor) -> Optional[object]:
    """An event behind the copies into ``t`` on the current stream; None without a card."""
    if not t.is_cuda:
        return None
    ev = torch.cuda.Event()
    ev.record()
    return ev


def _get_overlap_plan_stream(
    device: torch.device | str,
) -> tuple[Optional[torch.cuda.Stream], contextlib.AbstractContextManager]:
    """Return an optional plan stream/context for overlap scheduling prep kernels."""
    if not envs.FLLIPER_ENABLE_OVERLAP_PLAN_STREAM.get():
        return None, contextlib.nullcontext()

    device_str = str(device)
    stream = _OVERLAP_PLAN_STREAMS.get(device_str)
    if stream is None:
        stream = torch.get_device_module(device_str).Stream()
        _OVERLAP_PLAN_STREAMS[device_str] = stream
        from flliper.srt.speculative import formhp_round_record as _rr

        _rr.note_fence_stream(stream, "plan")  # formhp-cxxwriteguard-v21-1102: a retired buffer is fenced on the plan stream too
    return stream, torch.get_device_module(device_str).stream(stream)


def _same_device(have: torch.device, want: "torch.device | str") -> bool:
    """cxx-dauerschleife-1105 §14 (230cz: 8 ``REALLOC dflash.prepare_lens_gpu`` in the first minute, each one a new re-allocation generation ->
    every armed C++ engine recording stale -> re-record = Python rounds): ``ScheduleBatch.device`` is the string ``"cuda"``, the buffer's
    device ``cuda:0`` -- ``str(a) != str(b)`` re-allocated on every second call of the same draft input. Same type and, when the wanted
    device names one, the same index (``cuda`` = the current device)."""
    w = torch.device(want)
    if have.type != w.type:
        return False
    if w.index is None:
        cur = torch.cuda.current_device() if torch.cuda.is_available() else 0
        return have.type != "cuda" or have.index in (None, cur)
    return have.index == w.index


@dataclass
class DFlashDraftInputV2(SpecInput):
    """Draft-side state carried across overlap iterations (spec-v2)."""

    # Legacy Eagle-shaped fields; DFLASH relays via FutureMap so these are unused.
    topk_p: torch.Tensor
    topk_index: torch.Tensor
    bonus_tokens: torch.Tensor
    new_seq_lens: torch.Tensor
    hidden_states: torch.Tensor
    max_top_k: int = 1
    uniform_top_k_value: Optional[int] = None
    nxt_kv_lens_cpu: Optional[torch.Tensor] = None
    nxt_kv_lens_sum: Optional[int] = None
    _prepare_fetched: Optional[object] = None      # the mark behind the last prepare_for_decode's copies (LENS_LATE)
    _prepare_cur_kv_lens_gpu_buf: Optional[torch.Tensor] = None
    _prepare_nxt_kv_lens_gpu_buf: Optional[torch.Tensor] = None

    # Filled by scheduler after dispatch.
    future_indices: Optional[torch.Tensor] = None
    # formhp-devdraft-b3-1028 (FORMHP-DRAFT-CHAIN gate 4): the chain token of the block pre-drafted for the next round at the end of
    # the round that made this object; filter_batch / merge_batch drop it (the rows no longer match the block).
    formhp_chain_mark: Optional[object] = None

    verify_token_budget: Optional[int] = None

    def __post_init__(self):
        super().__init__(spec_input_type=SpecInputType.DFLASH_DRAFT)

    def get_spec_adjust_token_coefficient(self) -> Tuple[int, int]:
        # Spec v2 draft state itself does not change token accounting.
        return (1, 1)

    def _ensure_prepare_length_buffers(
        self, bs: int, device: torch.device | str
    ) -> None:
        def needs_gpu_alloc(buf: Optional[torch.Tensor]) -> bool:
            return buf is None or buf.numel() < bs or not _same_device(buf.device, device)

        def grown_capacity(buf: Optional[torch.Tensor]) -> int:
            current = 0 if buf is None else int(buf.numel())
            return max(bs, 32, current * 2 if current > 0 else 0)

        # formhp-cxxwriteguard-v2-1102 (review 75): every growth is reported (re-allocation generation) and the old buffers stay referenced until
        # the replays launched before it have finished (formhp_round_record.retire)
        from flliper.srt.speculative import formhp_round_record as _rr

        if needs_gpu_alloc(self._prepare_cur_kv_lens_gpu_buf):
            capacity = grown_capacity(self._prepare_cur_kv_lens_gpu_buf)
            with _rr.regrow("dflash.prepare_lens_gpu", lambda: (self._prepare_cur_kv_lens_gpu_buf, self._prepare_nxt_kv_lens_gpu_buf)):
                self._prepare_cur_kv_lens_gpu_buf = torch.empty(
                    (capacity,), dtype=torch.int32, device=device
                )
                self._prepare_nxt_kv_lens_gpu_buf = torch.empty(
                    (capacity,), dtype=torch.int32, device=device
                )

    @classmethod
    def create_idle_input(cls, device: torch.device) -> "DFlashDraftInputV2":
        return cls(
            topk_p=torch.empty((0, 0), device=device, dtype=torch.float32),
            topk_index=torch.empty((0, 0), device=device, dtype=torch.int64),
            bonus_tokens=torch.empty((0,), device=device, dtype=torch.int64),
            new_seq_lens=torch.empty((0,), device=device, dtype=torch.int64),
            hidden_states=torch.empty((0, 0), device=device, dtype=torch.float16),
        )

    def prepare_for_decode(self, batch: ScheduleBatch, reserve_override: Optional[int] = None):
        """Allocate headroom in the shared req_to_token pool for the next DFLASH step.

        DFLASH spec-v2 uses overlap scheduling's "over-allocation" approach: we reserve
        future KV slots ahead of time so the worker can gather `out_cache_loc` directly
        from `req_to_token` without allocator backup/restore. CPU metadata intentionally
        lags by one iteration; keep it separate from the reserved upper bound that backs
        the overallocated mapping.
        """
        bs = batch.batch_size()
        if bs == 0:
            return
        self._ensure_prepare_length_buffers(bs, batch.device)
        assert self._prepare_cur_kv_lens_gpu_buf is not None
        assert self._prepare_nxt_kv_lens_gpu_buf is not None
        # qwen-1224: lengths of their own for every call, in ordinary memory (the driver takes them at the call, as in eagle_prepare_for_decode). They stood in two pinned buffers of this object, which the card
        # fetches when its stream comes to them: the planner reserves a round's rows and, milliseconds later, the engine's offer reserves the run's -- on the same object. Start 16 (74b8a40c1e, 24.12.2026):
        # held up in between, the first copy fetched the SECOND call's lengths, ``alloc_extend_kernel`` wrote some 2 000 row numbers into a block counted for 64 and over the free lists behind it
        # (a K/V row among the state slots, the server gone), and the rows of the first call kept what an older conversation had left there (pages handed out twice)
        if self._prepare_fetched is not None and not self._prepare_fetched.query():
            LENS_LATE["n"] += 1
            if LENS_LATE["n"] <= 8 or LENS_LATE["n"] % 256 == 0:
                logger.info("FORMHP-LENS-LATE n=%d: the card had not come to the last reservation's lengths when the next one was made (both have lengths of their own)", LENS_LATE["n"])
        batch_seq_lens_cpu_t = torch.empty((bs,), dtype=torch.int64)
        cur_kv_lens_cpu_t, nxt_kv_lens_cpu_t = torch.empty((bs,), dtype=torch.int32), torch.empty((bs,), dtype=torch.int32)

        # For DFLASH, each decode step needs a fixed-size verify block.
        block_size = int(get_server_args().speculative_num_draft_tokens)
        if block_size <= 0:
            raise ValueError(
                f"DFLASH invalid speculative_num_draft_tokens={block_size}."
            )
        page_size = batch.token_to_kv_pool_allocator.page_size
        # same derived reserve as EAGLE -- write footprint (one DFLASH
        # verify block) + commit lag (one in-flight verify, 0 without overlap).
        # The old form was a blanket 2 * block_size; that equals the derived
        # need only while overlap is on and the widest rung is this block.
        reserve = get_alloc_reserve_per_decode(alloc_len=block_size)
        if reserve_override is not None:
            # cxx-dauerschleife-1105 S2b (3): the KV reservation of a FORMHP-CXXRUN (formhp_df_run.offer) -- the derived per-round reserve
            # plus (grant + lag) more verify blocks, so the engine's granted rounds never allocate; never below the derived reserve
            reserve = max(int(reserve), int(reserve_override))
        committed_seq_lens_sum = 0
        nxt_kv_lens_sum = 0
        num_needed_tokens = 0
        max_top_k = 1
        uniform_top_k_value = None
        uniform_top_k = True
        for i, req in enumerate(batch.reqs):
            committed_len = int(req.kv_committed_len)
            # Read the allocation watermark from the req object like EAGLE.
            cur = int(req.kv_allocated_len)
            # Whole-page accounting (upstream #35265, same as
            # eagle_prepare_for_decode): the paged allocator hands out full
            # pages, so an unaligned reserve strands the tail of the last page
            # -- allocated but never recorded.  The reserve itself stays the
            # derived one (block + commit lag), not upstream's blanket
            # 2 * block_size.
            nxt = max(
                cur,
                (committed_len + reserve + page_size - 1) // page_size * page_size,
            )
            top_k = int(req.sampling_params.top_k)

            batch_seq_lens_cpu_t[i] = committed_len
            cur_kv_lens_cpu_t[i] = cur
            nxt_kv_lens_cpu_t[i] = nxt

            committed_seq_lens_sum += committed_len
            nxt_kv_lens_sum += nxt
            num_needed_tokens += nxt - cur

            if top_k > max_top_k:
                max_top_k = top_k
            if i == 0:
                uniform_top_k_value = top_k
            elif uniform_top_k and top_k != uniform_top_k_value:
                uniform_top_k = False

        # formhp-r2tbound-1028: the page-rounded watermark must fit the req_to_token row -- the assign kernel below writes columns
        # [cur, nxt) of row req_pool_idx, and a column past the row end is the NEXT request's row. Checked before anything is
        # allocated or written; the width comes from get_req_to_token_row_headroom.
        if num_needed_tokens > 0:
            _max_nxt = int(nxt_kv_lens_cpu_t.max())
            if _max_nxt > int(batch.req_to_token_pool.req_to_token.shape[1]):
                _i = int(nxt_kv_lens_cpu_t.argmax())
                check_req_to_token_row(
                    _max_nxt,
                    batch.req_to_token_pool.req_to_token,
                    where="DFLASH prepare_for_decode",
                    detail=(
                        f"request row {_i}: committed {int(batch_seq_lens_cpu_t[_i])} + reserve {reserve} rounded to page "
                        f"{page_size} -> {_max_nxt} (allocated so far {int(cur_kv_lens_cpu_t[_i])})."
                    ),
                )
        self.max_top_k = max(max_top_k, 1)
        self.uniform_top_k_value = uniform_top_k_value if uniform_top_k else None

        def reserve() -> None:
            cur_kv_lens = self._prepare_cur_kv_lens_gpu_buf[:bs]
            nxt_kv_lens = self._prepare_nxt_kv_lens_gpu_buf[:bs]
            cur_kv_lens.copy_(cur_kv_lens_cpu_t, non_blocking=True)
            nxt_kv_lens.copy_(nxt_kv_lens_cpu_t, non_blocking=True)
            self._prepare_fetched = _fetched_mark(nxt_kv_lens)

            if num_needed_tokens > 0:
                if page_size == 1:
                    out_cache_loc = alloc_token_slots(
                        batch.tree_cache, num_needed_tokens
                    )
                else:
                    last_loc = get_last_loc(
                        batch.req_to_token_pool.req_to_token,
                        batch.req_pool_indices,
                        cur_kv_lens,
                    )
                    out_cache_loc = alloc_paged_token_slots_extend(
                        batch.tree_cache,
                        cur_kv_lens,
                        cur_kv_lens_cpu_t,
                        nxt_kv_lens,
                        nxt_kv_lens_cpu_t,
                        last_loc,
                        num_needed_tokens,
                    )

                # Updating req_to_token is a write to a shared tensor: it must not overlap
                # with the previous batch's forward, which also reads req_to_token.
                assign_req_to_token_pool_func(
                    batch.req_pool_indices,
                    batch.req_to_token_pool.req_to_token,
                    cur_kv_lens,
                    nxt_kv_lens,
                    out_cache_loc,
                    bs,
                )

        if _home.stream() is not None:
            # qwen-1226 (FORMHP-HOME-STREAM): a decode run asks for its rows on the forward's stream. The pool's lists, the rows' table and -- where the pool is full -- the tree's numbers are the
            # planner's: read over there, a node's slot number came after the planner's stream had given its memory away. The reservation runs where they live, behind what the caller has queued, and
            # the caller goes on behind it. For the planner itself (every round without a run) nothing changes.
            with _home.at_home("the reservation of a decode round's rows"):
                reserve()
        else:
            plan_stream, plan_stream_ctx = _get_overlap_plan_stream(batch.device)
            caller_stream = None
            if plan_stream is not None:
                caller_stream = torch.get_device_module(batch.device).current_stream()
            with plan_stream_ctx:
                if plan_stream is not None and caller_stream is not None:
                    # `batch.seq_lens`, `batch.req_pool_indices`, and related tensors may
                    # have just been rebuilt on the scheduler stream by filter/merge ops.
                    # The plan stream must wait for those writes before reading them.
                    plan_stream.wait_stream(caller_stream)
                reserve()
            if caller_stream is not None:
                # Enqueue the dependency on the caller's stream, not inside the
                # plan-stream context, so forward work cannot observe partially
                # prepared req_to_token / KV allocation state.
                caller_stream.wait_stream(plan_stream)

        # This request-side high-water mark is what release_kv_cache() uses to
        # reclaim any DFLASH over-allocation if the request finishes later.
        for i, req in enumerate(batch.reqs):
            req.kv_allocated_len = max(req.kv_allocated_len, int(nxt_kv_lens_cpu_t[i]))

        # Seed committed; overlap's resolve overwrites it with the published value.
        batch.seq_lens_cpu = batch_seq_lens_cpu_t
        batch.seq_lens_sum = committed_seq_lens_sum
        self.nxt_kv_lens_cpu = nxt_kv_lens_cpu_t
        self.nxt_kv_lens_sum = nxt_kv_lens_sum

    def filter_batch(
        self,
        new_indices: torch.Tensor,
        new_indices_cpu: Optional[List[int]] = None,
        has_been_filtered: bool = True,
    ):
        self.formhp_chain_mark = None  # formhp-devdraft-b3-1028: the pre-drafted block's rows are gone
        if self.nxt_kv_lens_cpu is not None:
            if new_indices_cpu is not None:
                self.nxt_kv_lens_cpu = self.nxt_kv_lens_cpu[new_indices_cpu]
            else:
                self.nxt_kv_lens_cpu = self.nxt_kv_lens_cpu[new_indices.cpu()]
            self.nxt_kv_lens_sum = int(self.nxt_kv_lens_cpu.sum().item())

        if self.future_indices is not None:
            self.future_indices = self.future_indices[new_indices]
            return

        self.topk_p = self.topk_p[new_indices]
        self.topk_index = self.topk_index[new_indices]
        self.bonus_tokens = self.bonus_tokens[new_indices]
        self.new_seq_lens = self.new_seq_lens[new_indices]
        self.hidden_states = self.hidden_states[new_indices]

    def merge_batch(self, spec_info: "DFlashDraftInputV2"):
        self.formhp_chain_mark = None  # formhp-devdraft-b3-1028: the pre-drafted block's rows are not the merged batch's
        if self.nxt_kv_lens_cpu is not None:
            assert spec_info.nxt_kv_lens_cpu is not None
            self.nxt_kv_lens_cpu = torch.cat(
                [self.nxt_kv_lens_cpu, spec_info.nxt_kv_lens_cpu]
            )
            self.nxt_kv_lens_sum = int(self.nxt_kv_lens_cpu.sum().item())
        elif spec_info.nxt_kv_lens_cpu is not None:
            self.nxt_kv_lens_cpu = spec_info.nxt_kv_lens_cpu
            self.nxt_kv_lens_sum = spec_info.nxt_kv_lens_sum

        if self.future_indices is not None:
            assert spec_info.future_indices is not None
            self.future_indices = torch.cat(
                [self.future_indices, spec_info.future_indices]
            )
            return

        self.topk_p = torch.cat([self.topk_p, spec_info.topk_p], dim=0)
        self.topk_index = torch.cat([self.topk_index, spec_info.topk_index], dim=0)
        self.bonus_tokens = torch.cat(
            [self.bonus_tokens, spec_info.bonus_tokens], dim=0
        )
        self.new_seq_lens = torch.cat(
            [self.new_seq_lens, spec_info.new_seq_lens], dim=0
        )
        self.hidden_states = torch.cat(
            [self.hidden_states, spec_info.hidden_states], dim=0
        )
