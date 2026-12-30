from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, List, Optional

from flliper.srt.disaggregation.utils import DisaggregationMode
from flliper.srt.managers.load_snapshot import (
    DisaggregationMetrics,
    LoadSnapshot,
    LoRAMetrics,
    MemoryMetrics,
    QueueMetrics,
    SpeculativeMetrics,
    ReqLoad,
)

if TYPE_CHECKING:
    from flliper.srt.distributed.parallel_state_wrapper import ParallelState
    from flliper.srt.managers.scheduler_components.pool_stats_observer import (
        SchedulerPoolStatsObserver,
    )
    from flliper.srt.managers.tp_worker import BaseTpWorker
    from flliper.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from flliper.srt.server_args import ServerArgs
    from flliper.srt.speculative.spec_info import SpeculativeAlgorithm


logger = logging.getLogger(__name__)


@dataclass(kw_only=True, slots=True, frozen=True)
class SchedulerLoadInquirer:
    disaggregation_mode: DisaggregationMode
    ps: ParallelState
    server_args: ServerArgs
    max_total_num_tokens: int
    max_running_requests: int
    pool_stats_observer: SchedulerPoolStatsObserver
    tp_worker: BaseTpWorker
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator
    spec_algorithm: SpeculativeAlgorithm
    get_running_batch: Callable
    get_waiting_queue: Callable
    get_stats: Callable
    get_chunked_req: Callable
    get_disagg_prefill_bootstrap_queue: Callable
    get_disagg_prefill_inflight_queue: Callable
    get_disagg_decode_prealloc_queue: Callable
    get_disagg_decode_transfer_queue: Callable
    get_spec_total_num_accept_tokens: Callable
    get_spec_total_num_forward_ct: Callable
    get_forward_ct: Callable = lambda: 0

    def _get_num_pending_tokens(self, chunk_deduct: int = 0) -> int:
        """Get the total number of tokens pending prefill.

        This includes tokens from waiting queue requests plus remaining tokens
        from the currently chunked request.

        Args:
            chunk_deduct: extra tokens to subtract from the chunked request's
                remaining count. At batch-scheduling time the current chunk
                has been planned but ``prefix_indices`` does not yet include it,
                so callers pass ``extend_input_len`` here. At load-reporting
                time ``prefix_indices`` is already up-to-date, so the default
                0 is correct.
        """
        num_pending_tokens = sum(req.seqlen for req in self.get_waiting_queue())
        if self.get_chunked_req() is not None:
            req = self.get_chunked_req()
            num_pending_tokens += req.seqlen - len(req.prefix_indices) - chunk_deduct
        return num_pending_tokens

    def effective_max_running_requests(self) -> int:
        """Concurrency this worker currently accepts, for /v1/loads.

        ``max_running_requests`` is the CEILING the pools were built
        for; a router that reads it while the worker has throttled itself
        would keep aiming at capacity that is not on offer. The limiter is
        resolved through the lane context, so a lane reports its own number.
        Without a ceiling the limiter holds exactly ``max_running_requests``
        and this reports what it reported before.
        """
        from flliper.srt.managers.admission_limiter import current_admission_limiter

        limiter = current_admission_limiter()
        if limiter is None:
            return self.max_running_requests
        return min(self.max_running_requests, limiter.current)

    def get_num_waiting_uncached_tokens(self) -> int:
        """Get uncached input tokens waiting for prefill compute."""
        if self.disaggregation_mode == DisaggregationMode.DECODE:
            return 0
        num_tokens = 0
        for req in self.get_waiting_queue():
            # if match-in-waiting-queue disabled, this metric returns seq_lens
            num_tokens += max(0, req.seqlen - req.num_matched_prefix_tokens)
        cr = self.get_chunked_req()
        if cr is not None:
            num_tokens += max(0, cr.seqlen - len(cr.prefix_indices))
        return num_tokens

    def get_loads(self) -> LoadSnapshot:
        """Build the per-DP-rank load snapshot for DP balancing and /v1/loads."""
        stats = self.get_stats()
        num_running_reqs = len(self.get_running_batch().reqs)

        waiting_queues = [self.get_waiting_queue()]
        pending_token_queues = [self.get_waiting_queue()]
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            prefill_bootstrap_queue = self.get_disagg_prefill_bootstrap_queue().queue
            waiting_queues.append(prefill_bootstrap_queue)
            pending_token_queues.append(prefill_bootstrap_queue)
        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            decode_prealloc_queue = self.get_disagg_decode_prealloc_queue().queue
            decode_transfer_queue = self.get_disagg_decode_transfer_queue().queue
            decode_retracted_queue = (
                self.get_disagg_decode_prealloc_queue().retracted_queue
            )
            waiting_queues.append(decode_prealloc_queue)
            waiting_queues.append(decode_transfer_queue)
            waiting_queues.append(decode_retracted_queue)
            # In disaggregated decode, transfer-queue requests and transferred
            # waiting-queue requests have already pre-allocated decode-side KV
            # slots, so they are already included in num_used_tokens.
            pending_token_queues = [decode_prealloc_queue, decode_retracted_queue]

        num_waiting_reqs = sum(len(queue) for queue in waiting_queues)
        num_used_tokens, kv_token_usage = (
            self.pool_stats_observer.get_pool_stats().get_kv_token_stats()
        )
        num_total_tokens = num_used_tokens + sum(
            req.seqlen for queue in pending_token_queues for req in queue
        )

        memory = None
        try:
            memory = MemoryMetrics(
                weight_gb=round(self.tp_worker.model_runner.weight_load_mem_usage, 3),
                kv_cache_gb=round(
                    self.token_to_kv_pool_allocator.get_kvcache().mem_usage, 3
                ),
                graph_gb=round(self.tp_worker.model_runner.graph_mem_usage, 3),
                token_capacity=int(self.max_total_num_tokens),
            )
        except (AttributeError, TypeError) as e:
            logger.debug(f"Memory metrics not available: {e}")

        speculative = None
        if (
            not self.spec_algorithm.is_none()
            and self.get_spec_total_num_forward_ct() > 0
        ):
            speculative = SpeculativeMetrics(
                accept_length=(
                    self.get_spec_total_num_accept_tokens()
                    / self.get_spec_total_num_forward_ct()
                ),
                accept_rate=stats.spec_accept_rate,
            )

        lora = None
        if self.server_args.enable_lora:
            lora = LoRAMetrics(
                slots_used=stats.lora_pool_slots_used,
                slots_total=stats.lora_pool_slots_total,
                utilization=stats.lora_pool_utilization,
            )

        mode_str = "null"
        prefill_bootstrap = prefill_inflight = 0
        decode_prealloc = decode_transfer = decode_retracted = 0
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            mode_str = "prefill"
            prefill_bootstrap = len(self.get_disagg_prefill_bootstrap_queue().queue)
            prefill_inflight = len(self.get_disagg_prefill_inflight_queue())
        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            mode_str = "decode"
            decode_prealloc = len(self.get_disagg_decode_prealloc_queue().queue)
            decode_transfer = len(self.get_disagg_decode_transfer_queue().queue)
            decode_retracted = len(
                self.get_disagg_decode_prealloc_queue().retracted_queue
            )
        disaggregation = DisaggregationMetrics(
            mode=mode_str,
            prefill_bootstrap_queue_reqs=prefill_bootstrap,
            prefill_inflight_queue_reqs=prefill_inflight,
            decode_prealloc_queue_reqs=decode_prealloc,
            decode_transfer_queue_reqs=decode_transfer,
            decode_retracted_queue_reqs=decode_retracted,
            kv_transfer_speed_gb_s=stats.kv_transfer_speed_gb_s,
            kv_transfer_latency_ms=stats.kv_transfer_latency_ms,
        )

        queues = QueueMetrics(
            waiting=len(self.get_waiting_queue()),
            grammar=stats.num_grammar_queue_reqs,
            paused=stats.num_paused_reqs,
            retracted=stats.num_retracted_reqs,
        )

        return LoadSnapshot(
            dp_rank=int(self.ps.dp_rank) if self.ps.dp_rank is not None else 0,
            timestamp=time.time(),
            num_running_reqs=num_running_reqs,
            num_waiting_reqs=num_waiting_reqs,
            num_waiting_uncached_tokens=self.get_num_waiting_uncached_tokens(),
            num_used_tokens=num_used_tokens,
            num_total_tokens=num_total_tokens,
            max_total_num_tokens=self.max_total_num_tokens,
            max_running_requests=self.effective_max_running_requests(),
            token_usage=round(kv_token_usage, 4),
            gen_throughput=round(stats.gen_throughput, 2),
            cache_hit_rate=round(stats.cache_hit_rate, 4),
            utilization=round(stats.utilization, 4),
            forward_ct=int(self.get_forward_ct()),
            memory=memory,
            speculative=speculative,
            lora=lora,
            disaggregation=disaggregation,
            queues=queues,
            requests=self._req_loads(),
            pgroup=_pgroup(),
        )

    def _req_loads(self) -> "Optional[List[ReqLoad]]":
        """loads-reqs (21.12.2026): the running requests for /v1/loads -- the running batch (decode), then the prefill being
        chunked; at most ``max_running_requests`` of the batch plus that one. A few attribute reads per request at a publish (every
        ``load_snapshot_publish_interval`` decode rounds, at once in prefill / idle), nothing per round. Never raises: None leaves the section
        out, the rest of the snapshot stays."""
        try:
            cap = max(1, int(self.effective_max_running_requests() or 1))
            out = []
            seen = set()
            for req in list(getattr(self.get_running_batch(), "reqs", None) or ())[:cap]:
                out.append(_req_load(req, "decode"))
                seen.add(str(req.rid))
            cr = self.get_chunked_req()
            if cr is not None and str(cr.rid) not in seen:
                out.append(_req_load(cr, "prefill"))
            return out
        except Exception:  # noqa: BLE001 -- an instrument never fails the snapshot
            return None


def _pgroup():
    """pd-v100: the V100 prefill group's section (formhp_pdv100_adopt.pgroup_snapshot: rank 0's own caches, no file read here) -- None when the
    group is off or on any error (the section left out, the rest of the snapshot stays)."""
    try:
        from flliper.srt import formhp_pdv100_adopt as AD

        return AD.pgroup_snapshot()
    except Exception:  # noqa: BLE001 -- an instrument never fails the snapshot
        return None


def _req_load(req, phase: str) -> "ReqLoad":
    """One request as ``ReqLoad`` (integers and text only)."""
    prompt = len(getattr(req, "origin_input_ids", None) or ())
    if phase == "prefill":
        done = len(getattr(req, "prefix_indices", None) if getattr(req, "prefix_indices", None) is not None else ())
    else:
        done = prompt
    sp = getattr(req, "sampling_params", None)
    return ReqLoad(rid=str(req.rid), phase=phase, prompt=int(prompt), cached=int(getattr(req, "cached_tokens", 0) or 0),
                   prefilled=int(min(int(done), int(prompt))), out=int(len(getattr(req, "output_ids", None) or ())),
                   verify_ct=int(getattr(req, "spec_verify_ct", 0) or 0), correct=int(getattr(req, "spec_num_correct_drafts", 0) or 0),
                   limit=int(getattr(sp, "max_new_tokens", None) or 0))
