# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""FullCudaGraphBackend — captures the entire model forward as one
torch.cuda.CUDAGraph per shape.
"""

from __future__ import annotations

import logging
from contextlib import AbstractContextManager, contextmanager
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

import torch

from flliper.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
from flliper.srt.distributed.device_communicators import (
    barlink_abort_gate,
    barlink_capture_census,
)
from flliper.srt.distributed.device_communicators.pynccl_allocator import (
    set_graph_pool_id,
)
from flliper.srt.environ import envs
from flliper.srt.layers.moe import offload_capture_gate
from flliper.srt.model_executor.runner_backend.base_cuda_graph_backend import (
    BaseCudaGraphBackend,
)
from flliper.srt.model_executor.runner_utils.pool import (
    get_or_create_global_graph_memory_pool,
    is_retired_graph_memory_pool,
)
from flliper.srt.speculative import adaptive_graph_memory
from flliper.srt.utils.jit_cold_build import run_capture_warmups
from flliper.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from flliper.srt.model_executor.forward_batch_info import ForwardBatch
    from flliper.srt.model_executor.runner.base_cuda_graph_runner import (
        BaseCudaGraphRunner,
    )
    from flliper.srt.model_executor.runner.shape_key import ShapeKey

logger = logging.getLogger(__name__)


def _free_mib_or_na() -> Any:
    """MiB currently free on the device (int), or the literal "n/a" when there is
    no CUDA / the read fails. Boot-time only: every caller sits in the capture
    path, never in the round path, and a failed read must never break a capture.
    """
    try:
        if not torch.cuda.is_available():
            return "n/a"
        free_bytes, _total = torch.cuda.mem_get_info()
        return int(free_bytes) // (1 << 20)
    except Exception:  # noqa: BLE001 -- the measurement never breaks a capture
        return "n/a"


class FullCudaGraphBackend(BaseCudaGraphBackend):
    """One torch.cuda.CUDAGraph per shape; attention metadata is
    captured inside the graph. Memory-saver-aware.
    """

    def __init__(
        self,
        cuda_graph_runner: BaseCudaGraphRunner,
        *,
        enable_memory_saver: bool = False,
    ) -> None:
        self._graphs: Dict[Any, torch.cuda.CUDAGraph] = {}
        self._outputs: Dict[Any, Any] = {}
        self._pool = None
        self._device_module = cuda_graph_runner.device_module
        self._tp_group = cuda_graph_runner.model_runner.tp_group
        # Draft-solo placement: the solo host's DRAFT graphs are captured
        # rank-LOCALLY (weight-TP=1 model, collective-free forward) while the
        # shadow ranks skip draft capture entirely — a TP-group barrier here
        # would wait on ranks that never enter it and deadlock the boot.
        self._skip_warmup_barrier = getattr(
            cuda_graph_runner.model_runner, "spec_solo_rank_local_graphs", False
        )
        self._capture_stream: Optional[torch.cuda.Stream] = None
        # formhp-seats-1109 (stage 4, big pool): only a runner whose graphs are keyed by BS (size = bs) can live in the big, pausable pool.
        # formhp-verein-1111 Option B (uebergabe-bs32-1111 §5, Zielweg der Regel vram-fein-nach-bedarf-1110): the DRAFT / Draft-Verify runners join the decode rung
        # mechanism. Every draft runner subclasses DecodeCudaGraphRunner and captures its shapes BY BS (ShapeKey(size=bs); the draft buffer slices scale with bs, never
        # against it), so their graphs belong to the SAME rung account: one tag per bs, the Hauptverteiler maps what the live seats need and releases the rest. The measured
        # pool this closes (int11: PDFLIP-GRAPH-UPLOAD card_free_after 2589 -> 19 MiB over the bs rungs ~= 2.57 GiB, booked flat 256 MiB in formhp_plan.py) is now rung-sized
        # and droppable instead of standing through the whole boot. Prefill runners stay out (their size is TOKENS, not bs).
        # formhp-qmvram-verein-1111 (review): rung membership is decided by the CLASS
        # HIERARCHY, not by how the class is named -- every draft runner inherits the decode
        # base and captures BY BS, and a name prefix misjudges renames and same-prefix
        # strangers. The import is local and guarded (runner <-> runner_backend import
        # cycles); without the base class the backend falls back to the previous name-prefix
        # check and logs that it did.
        self._runner_name = type(cuda_graph_runner).__name__
        try:
            from flliper.srt.model_executor.runner.decode_cuda_graph_runner import (
                DecodeCudaGraphRunner,
            )
        except Exception:  # noqa: BLE001 -- an import hiccup never kills a boot
            DecodeCudaGraphRunner = None
        if DecodeCudaGraphRunner is not None:
            self._seat_decode_runner = isinstance(cuda_graph_runner, DecodeCudaGraphRunner)
        else:
            _rn = self._runner_name.lower()
            self._seat_decode_runner = _rn.startswith(
                ("decode", "eagle", "multilayer", "frozenkv")
            )
            logger.info(
                "FORMHP-GRAPH-OWNER runner=%s check=name-prefix reason=decode-base-import-failed",
                self._runner_name,
            )
        self._seat_runner_key = id(cuda_graph_runner)
        # Boot-time owner-line accumulators (capture path only; one SUM per capture session).
        self._owner_graphs = 0
        self._owner_delta_mib_sum = 0
        self._owner_delta_count = 0
        self._memory_saver_adapter: Optional[Any] = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver
            and envs.FLLIPER_MEMORY_SAVER_CUDA_GRAPH.get()
        )

    @contextmanager
    def capture_session(self, stream: torch.cuda.Stream):
        # Adaptive graph-memory offload (Stage 2): a state build in progress
        # supplies its own private, pauseable capture pool; the shared global
        # pool is neither created nor touched. Backend instances are
        # per-runner, and adaptive runners are per-state, so caching the
        # override on self._pool is safe.
        pool_override = adaptive_graph_memory.capture_pool_override()
        if pool_override is not None:
            self._pool = pool_override
        elif self._pool is None or is_retired_graph_memory_pool(self._pool):
            # formhp-unwind2-1105 (SOLL b): a handle a failed capture BURNED (its pinned-host route is
            # not droppable from Python, the next capture_begin on that id can be refused) is never
            # captured into again -- the store hands a fresh one. No-op on the default path.
            self._pool = get_or_create_global_graph_memory_pool(self._device_module)
        set_graph_pool_id(self._pool)
        self._capture_stream = stream
        try:
            yield
            if self._seat_decode_runner and self._memory_saver_adapter is not None and self._memory_saver_adapter.enabled:
                from flliper.srt import formhp_seats as _fseats

                _fseats.finish_big_capture()   # bs32-1110 (A3): the last big rung is complete too (a no-op without tiers)
            self._owner_sum_line()
        finally:
            self._capture_stream = None

    def _owner_sum_line(self) -> None:
        """One FORMHP-GRAPH-OWNER-SUM per capture SESSION. The natural end-of-all-
        sizes point in this file is the exit of ``capture_session``: the backend
        instance is per-runner and the runner loops ALL its sizes inside one session
        (decode_cuda_graph_runner: ``with self.backend.capture_session(...)`` around
        ``_capture_one_stream``), so the session end IS the runner's last capture.
        Multi-stream runners open one session per stream; each session sums its own
        captures and resets the counters."""
        if not self._owner_graphs:
            return
        logger.info(
            "FORMHP-GRAPH-OWNER-SUM runner=%s graphs=%d delta_mib_sum=%s",
            self._runner_name,
            self._owner_graphs,
            self._owner_delta_mib_sum if self._owner_delta_count else "n/a",
        )
        self._owner_graphs = 0
        self._owner_delta_mib_sum = 0
        self._owner_delta_count = 0

    def capture_one(
        self,
        shape_key: ShapeKey,
        forward_fn: Callable[[], Any],
        dummies: Optional[Any] = None,
        post_warmup_hook: Optional[Callable[[], None]] = None,
    ) -> None:
        # Two warmups so kernels are loaded and one-time setup is paid before capture.
        # post_warmup_hook lets the attention backend reset state that warmup mutated.
        #
        # "kernels are loaded" is where the cold-build collision lives: several
        # jit_kernel modules BUILD on first call, so on an empty cache this
        # loop can sit minutes in nvcc while a peer rank is already waiting in
        # a deadline-bearing device collective. run_capture_warmups runs the
        # identical loop inside the cold-build window, which relaxes that
        # deadline for exactly these forwards -- the recorded pass below stays
        # outside it, so the captured graph keeps the steady-state deadline.
        run_capture_warmups(
            forward_fn,
            repeats=2,
            device_module=self._device_module,
            tp_group=self._tp_group,
            skip_barrier=self._skip_warmup_barrier,
            post_warmup_hook=post_warmup_hook,
            reason="full cuda-graph capture warmup",
        )

        # Task #52: keep the cudaGraph_t so the collective clock can address
        # the event-record nodes of the exec graph (event-set swap per
        # replay). Older torch has no keep_graph; the clock then stays
        # unbound and reads as before.
        try:
            graph = torch.cuda.CUDAGraph(keep_graph=True)
        except TypeError:
            graph = torch.cuda.CUDAGraph()

        graph_ctx: Callable[..., AbstractContextManager]
        # formhp-seats-1109 (stage 4): the graphs of the large buckets are captured under the tag ``seat_graphs_big`` into their OWN pool (a tag never shares a pool's free
        # lists with another tag: pausing it would unmap segments the small graphs use) -- paused by the seat runtime while fewer seats than that are active
        from flliper.srt import formhp_seats as _fseats

        _big_tag = _fseats.graph_tag_for(shape_key.size, self._seat_decode_runner)
        if self._seat_decode_runner and self._memory_saver_adapter is not None and self._memory_saver_adapter.enabled:
            # bs32-1110 (A3): the captures run largest first -- a rung above this shape is complete: paused DIRECTLY now (the boot's peak is the maximum of
            # the rungs, not their sum; the Hauptverteiler maps a rung again when the seats reach it); the last rung follows at the end of the capture session
            _fseats.pause_big_rungs_above(shape_key.size)
        _graph_pool = self._pool
        if (
            self._memory_saver_adapter is not None
            and self._memory_saver_adapter.enabled
        ):
            graph_ctx = partial(
                self._memory_saver_adapter.cuda_graph,
                tag=_big_tag or GPU_MEMORY_TYPE_CUDA_GRAPH,
            )
            if _big_tag:
                _graph_pool = _fseats.big_pool_handle(self._device_module, (self._seat_runner_key, _big_tag))   # one private pool per rung (a tag never shares a pool)
                _fseats.register_big_rung(self._memory_saver_adapter, shape_key.size)
        else:
            graph_ctx = self._device_module.graph

        # Stage-2 adaptive offload routes the capture through the build tag's
        # torch_memory_saver region (pauseable capture pool); a no-op
        # passthrough to graph_ctx otherwise.
        # everything a replay of THIS graph will do is decided in the
        # recorded pass below, and no instrument observes a replay -- the
        # collective census counts host calls (a replay makes none) and the
        # launch record's unchecked counter deliberately does not advance
        # under capture. So the collectives are recorded here, keyed by the
        # shape, and diffed across ranks once at the first scheduler census
        # tick. The key is the ShapeKey, which carries no rank-local
        # component, so the segments line up across ranks by construction.
        # formhp-qmvram-verein-1111: ONE boot line per runner per capture naming who the
        # bytes belong to. free is read directly before and directly after THIS single
        # capture (boot-time only, never in the round path); without CUDA the fields read
        # n/a. decode_base = the isinstance verdict of __init__; seat_rung_pool = whether
        # THIS capture lands in the big, pausable rung pool (rung tag + live saver).
        _free_before = _free_mib_or_na()
        with barlink_capture_census.segment(f"full/{shape_key}"):
            with adaptive_graph_memory.capture_graph_ctx(
                graph_ctx,
                cuda_graph=graph,
                pool=_graph_pool,
                stream=self._capture_stream,
            ):
                out = forward_fn()
        _free_after = _free_mib_or_na()
        _saver_on = (
            self._memory_saver_adapter is not None and self._memory_saver_adapter.enabled
        )
        _owner_tag = (_big_tag or GPU_MEMORY_TYPE_CUDA_GRAPH) if _saver_on else "-"
        if isinstance(_free_before, int) and isinstance(_free_after, int):
            _delta_mib = _free_before - _free_after
        else:
            _delta_mib = "n/a"
        logger.info(
            "FORMHP-GRAPH-OWNER runner=%s decode_base=%s seat_rung_pool=%s size=%s tag=%s "
            "free_before_mib=%s free_after_mib=%s delta_mib=%s",
            self._runner_name,
            self._seat_decode_runner,
            bool(_big_tag) and _saver_on,
            shape_key.size,
            _owner_tag,
            _free_before,
            _free_after,
            _delta_mib,
        )
        self._owner_graphs += 1
        if isinstance(_delta_mib, int):
            self._owner_delta_mib_sum += _delta_mib
            self._owner_delta_count += 1

        self._graphs[shape_key] = graph
        self._outputs[shape_key] = out
        # 27B b1 death (27.09.): pay the exec upload NOW, while the card is
        # roomy, instead of in the first replay of this shape under load
        # (pdflip/graph_upload.py; never raises, one PDFLIP-GRAPH-UPLOAD line).
        from flliper.srt.pdflip import graph_upload as _gu

        if _gu.enabled():
            _gu.upload_after_capture(graph, shape_key, self._capture_stream)

    def can_run(self, forward_batch: ForwardBatch, shape_key: ShapeKey) -> bool:
        return shape_key in self._graphs

    def graph_object(self, shape_key: ShapeKey):
        """The torch CUDAGraph captured for ``shape_key`` (Task #52 binder)."""
        return self._graphs.get(shape_key)

    #: :meth:`replay_session` does nothing
    plain_session = True

    @contextmanager
    def replay_session(self):
        yield

    def replay(
        self,
        shape_key: ShapeKey,
        static_forward_batch: ForwardBatch,
        **kwargs,
    ) -> Any:
        # name the window BEFORE the launch. If the kernels in this
        # graph abort, the check three lines below is the host point that
        # reports it, and without this it can only say "some replayed graph".
        # Host-side, outside any capture, five stores, no allocation.
        from flliper.srt.speculative.formhp_round_record import active as _cxx_recording

        _rec = _cxx_recording()
        if _rec is not None:
            # formhp-cxxloop-1029: the C++ round engine's recording -- this graph is launched by the engine through its exec
            # (a graph launch cannot be captured); the host checks below belong to the replay, not to the recording
            _rec.nested(self._graphs[shape_key], f"graph.{shape_key}", lookup=lambda k=shape_key: self._graphs.get(k))
            return self._outputs[shape_key]
        barlink_abort_gate.note_replay("full", shape_key)
        self._graphs[shape_key].replay()
        # a captured graph contains the barlink BAR1 spin kernels but no
        # host code between them, so the per-collective abort check cannot
        # fire during a replay -- this is the next host point after it. Costs
        # one truth test on an empty list unless a BAR1 transport is live in
        # this process; see barlink_abort_gate for what it costs when one is.
        barlink_abort_gate.check_after_graph_replay()
        # Same boundary, same reason: the capturable MoE expert-offload
        # counts an unreachable cold row on device because testing for it in
        # the step would be a host read inside the capture. Empty registry
        # unless a shared cold tier is live.
        offload_capture_gate.check_after_graph_replay()
        return self._outputs[shape_key]

    def cleanup(self) -> None:
        self._graphs.clear()
        self._outputs.clear()
        self._pool = None
