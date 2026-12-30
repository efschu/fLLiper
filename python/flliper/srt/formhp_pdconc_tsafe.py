# SPDX-License-Identifier: Apache-2.0
"""formhp-pdconc1b-ts-1029: two forwards at once in the Form B host process, made safe (stage 1b-T of the PD-concurrency port).

A prefill chunk forward runs on its OWN Python thread (thread B) with its own
CUDA stream while the scheduler thread (thread A) keeps replaying decode rounds (Basalt generate.cpp:9535-9666, MIT,
Basalt). Design, rows 7-11. This module is the
thread half only; the second protocol lane (host <-> peers: cursor / round / slots per lane, rows 1-6) is a separate piece of work
and must exist before thread B may run a chunk that talks to the peers.

What the two forwards shared before and what thread B gets here instead (each with its proof in
test/registered/unit/formhp/test_formhp_pdconc_tsafe_1029.py):

* the attention backend (one ``forward_metadata`` per instance, overwritten by every forward; flashinfer_backend.py ``self.
  forward_metadata = ...``) and its float workspace (one ``get_buffer("flashinfer_workspace")`` per LANE,
  runtime_context.RuntimeContext.get_buffer; the #50 zeroing registry is keyed by lane too, flashinfer_backend._WORKSPACE_BUFFERS):
  :func:`side_prefill_backend` builds a second backend from the runner's own factory under the SIDE LANE (:data:`SIDE_LANE_ID`), so
  it gets its own workspace in its own zeroing bucket; :func:`side_context` makes ``model_runner.attn_backend`` read that instance
  -- for THIS context only (:func:`install_attn_override`, a context-variable override on a per-instance subclass, installed once).
  The decode's backend, its metadata and its workspace are not touched;
* the plain-slot forward flags (``ForwardFlags._GRAPH_VISIBLE``: ``is_extend_in_batch`` is written by every ForwardBatch build):
  thread B reads and writes a private overlay (``ForwardFlags.side_scope``); thread A keeps the plain slots, byte-identical;
* the forward context (context variable): thread B starts from the side backend's context, never the caller's;
* the pfgraph live PLE batch (``formhp_pfgraph._LIVE_PLE``) is a context variable now; a breakable prefill-graph replay is refused
  on thread B by name (its captured body and breaks belong to the main backend);
* the per-thread torch state (device, stream, inference mode) and the caller's context variables (the MoE phase,
  ``formhp_phase``): :func:`run_in_side_thread` carries them over (``contextvars.copy_context`` -- the wavefront's pattern,
  formhp_pf_overlap.Wavefront._enter_torch_state);
* device-wide ``torch.cuda.synchronize()`` in the runtime path: :func:`stream_sync` waits for the CURRENT stream only (an event
  join for the other thread is :meth:`SideJob.join_on`).

Switch: ``FLLIPER_FORMHP_PDCONC_TSAFE`` (default ON). OFF = today's behaviour byte for byte: :func:`stream_sync`
is ``torch.cuda.synchronize()``, nothing is installed, and :func:`side_context` / :func:`run_in_side_thread` refuse by name
(:class:`SideThreadRefused`) -- without the isolation a second forward thread is not safe, so the caller runs the read serially
(stage 1). The ForwardFlags overlay and the pfgraph context variable are not switched: in one thread they are byte-identical to
the plain storage (tested), and nothing enters them unless a side context is entered.

Platform option first (FREE-THREADING-ANALYSE-1029): none of this depends on the GIL. Free-threaded CPython 3.14t
(``PYTHON_GIL=0``) would remove the GIL hand-off between A and B; the state isolation here is needed with or without it (with it
the plain-slot races would be real data races instead of interleavings).
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import threading
import time
import weakref
from typing import Any, Callable, Dict, Optional

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-PDCONC-TSAFE"

#: the lane identity thread B runs under: keys its attention workspace (RuntimeContext.get_buffer), its #50 zeroing bucket
#: (flashinfer_backend._WORKSPACE_BUFFERS) and its wavefront child backends. Negative: never a dual-group lane (those count from 0).
SIDE_LANE_ID = -1029

#: the named stream slot of thread B (RuntimeContext.get_stream / set_stream)
SIDE_STREAM_NAME = "formhp_pdconc_side"


class SideThreadRefused(RuntimeError):
    """A second forward thread is not available (switch off / no CUDA state to isolate); run the read serially."""


def enabled() -> bool:
    """FLLIPER_FORMHP_PDCONC_TSAFE (default on), under the pdconc kill switch FLLIPER_FORMHP_PDCONC (Q1 pdconc1b S2: PDCONC=0 is the
    whole kill switch again, design section 6)."""
    from flliper.srt import formhp_prefill_first as _pf

    if not _pf.pdconc_env_on():  # formhp-prefill-first-1104: FLLIPER_FORMHP_PDCONC=0 or prefill-first (the code default)
        return False
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PDCONC_TSAFE.get())
    except Exception:  # noqa: BLE001 -- an environ without the field (old images, unit stand-ins): on, the default
        import os

        v = os.environ.get("FLLIPER_FORMHP_PDCONC_TSAFE")
        return v is None or v.strip().lower() not in ("0", "false", "off", "no")


# ---------------------------------------------------------------------------------------------------------------------------------
# side-context identity
# ---------------------------------------------------------------------------------------------------------------------------------
_IN_SIDE: contextvars.ContextVar[bool] = contextvars.ContextVar("formhp_pdconc.in_side", default=False)
#: set once the first side context was entered; until then every check below is one module-global read (byte-identical path)
_ARMED = False


def in_side_context() -> bool:
    """True inside :func:`side_context` (thread B's forward). One global read while no side context was ever entered."""
    return _ARMED and _IN_SIDE.get()


def assert_not_side(what: str) -> None:
    """Named refusal of a thread-A-only path reached from thread B (e.g. the draft worker's mapper rebinding its owner stream)."""
    if _ARMED and _IN_SIDE.get():
        raise RuntimeError(f"{MARK}: {what} runs on the scheduler thread only -- thread B (the prefill side thread) reached it; "
                           f"the step belongs in the SideRead mailbox (formhp_pdconc.SideRead.post)")


# ---------------------------------------------------------------------------------------------------------------------------------
# stream-local synchronisation (replaces device-wide torch.cuda.synchronize() in the runtime path)
# ---------------------------------------------------------------------------------------------------------------------------------
SYNC_STATS: Dict[str, int] = {"stream": 0, "device": 0}


def stream_sync(stream: Any = None) -> None:
    """The host waits for ``stream`` (default: the CURRENT stream) only -- not for the other thread's stream. Switch off: the
    device-wide ``torch.cuda.synchronize()`` it replaces, unchanged. No CUDA: nothing."""
    import torch as _torch  # resolved per call: the replaced call sites see whatever ``torch`` their caller sees (test stubs too)

    if not _torch.cuda.is_available():
        return
    if not enabled() or side_inflight() <= 0:
        # Q1 pdconc1b S2: the device-wide sync it replaces, unchanged, whenever no side chunk runs -- PrefillClock's wall and
        # ChunkFit's line (a, b) keep measuring every stream of the round (cold / copy work not joined by an event included)
        SYNC_STATS["device"] += 1
        _torch.cuda.synchronize()
        return
    if stream is None:
        cur = getattr(_torch.cuda, "current_stream", None)
        stream = cur() if cur is not None else None
    sync = getattr(stream, "synchronize", None)
    if sync is None:  # a torch / stream stand-in without one: the device sync it replaces
        SYNC_STATS["device"] += 1
        _torch.cuda.synchronize()
        return
    SYNC_STATS["stream"] += 1
    sync()


# ---------------------------------------------------------------------------------------------------------------------------------
# attention backend: a second instance for thread B, and the per-context override of model_runner.attn_backend
# ---------------------------------------------------------------------------------------------------------------------------------
_ATTN_OVERRIDE: contextvars.ContextVar[Optional[tuple]] = contextvars.ContextVar("formhp_pdconc.attn_override", default=None)
_SIDE_AWARE: Dict[type, type] = {}
_SIDE_BACKENDS: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
_BUILD_LOCK = threading.Lock()


def _side_aware_class(cls: type) -> type:
    sub = _SIDE_AWARE.get(cls)
    if sub is not None:
        return sub

    def _get(self):
        ov = _ATTN_OVERRIDE.get()
        if ov is not None and ov[0] is self:
            return ov[1]
        try:
            return self.__dict__["attn_backend"]
        except KeyError:
            raise AttributeError(f"{type(self).__name__!r} object has no attribute 'attn_backend'") from None

    def _set(self, value):
        self.__dict__["attn_backend"] = value

    sub = type(cls.__name__, (cls,), {"attn_backend": property(_get, _set), "__module__": cls.__module__,
                                      "__qualname__": getattr(cls, "__qualname__", cls.__name__), "_formhp_side_aware": True})
    _SIDE_AWARE[cls] = sub
    return sub


def install_attn_override(model_runner: Any) -> None:
    """Once per runner (before thread B's first forward): ``model_runner.attn_backend`` becomes a property that returns the side
    backend inside :func:`side_context` of THAT runner and the stored attribute everywhere else (thread A unchanged: same object,
    one context-variable read per access). Implemented as a per-class subclass swapped onto the instance -- no edit of the runner
    class, nothing installed while the switch is off or no side backend is ever built."""
    if getattr(type(model_runner), "_formhp_side_aware", False):
        return
    if "attn_backend" not in getattr(model_runner, "__dict__", {}):
        raise SideThreadRefused(f"{MARK}: {type(model_runner).__name__} keeps no attn_backend attribute to override")
    model_runner.__class__ = _side_aware_class(type(model_runner))


@contextlib.contextmanager
def attn_backend_scope(model_runner: Any, backend: Any):
    """``model_runner.attn_backend`` reads ``backend`` inside this scope -- in THIS context only."""
    install_attn_override(model_runner)
    tok = _ATTN_OVERRIDE.set((model_runner, backend))
    try:
        yield backend
    finally:
        _ATTN_OVERRIDE.reset(tok)


def _workspaces_of(backend: Any, depth: int = 0) -> Dict[str, int]:
    """data_ptr of every float workspace reachable from ``backend`` (hybrid wrappers: their full / prefill / decode members)."""
    out: Dict[str, int] = {}
    if backend is None or depth > 3:
        return out
    ws = getattr(backend, "workspace_buffer", None)
    if torch.is_tensor(ws):
        out[type(backend).__name__] = int(ws.data_ptr())
    for name in ("full_attn_backend", "prefill_backend", "decode_backend", "attn_backend_list"):
        sub = getattr(backend, name, None)
        for s in (sub if isinstance(sub, (list, tuple)) else [sub]):
            if s is not None and s is not backend:
                for k, v in _workspaces_of(s, depth + 1).items():
                    out[f"{name}.{k}"] = v
    return out


def side_prefill_backend(model_runner: Any, *, build: bool = True) -> Any:
    """Thread B's attention backend for ``model_runner``: built ONCE from the runner's own factory
    (``ModelRunner._get_attention_backend``) under the side lane, so ``get_buffer("flashinfer_workspace")`` hands it a workspace of
    its own and ``register_flashinfer_workspace_buffer`` files it in the side lane's zeroing bucket. Build it on the scheduler thread
    at construction (before READY): the build allocates on the card. Refused (named) when the switch is off, the runner has no
    factory, or the new instance shares a float workspace with the decode's backend (checked by pointer)."""
    if not enabled():
        raise SideThreadRefused(f"{MARK}: FLLIPER_FORMHP_PDCONC_TSAFE=0")
    with _BUILD_LOCK:
        be = _SIDE_BACKENDS.get(model_runner)
        if be is not None or not build:
            return be
        factory = getattr(model_runner, "_get_attention_backend", None)
        if factory is None:
            raise SideThreadRefused(f"{MARK}: {type(model_runner).__name__} has no _get_attention_backend")
        from flliper.srt.runtime_context import lane_scope

        before = torch.cuda.memory_allocated() if torch.cuda.is_available() and torch.cuda.is_initialized() else None
        main = model_runner.__dict__.get("attn_backend", getattr(model_runner, "attn_backend", None))
        strs = {n: getattr(model_runner, n) for n in ("prefill_attention_backend_str", "decode_attention_backend_str")
                if hasattr(model_runner, n)}
        with lane_scope(SIDE_LANE_ID):
            be = factory()
        for n, v in strs.items():  # the factory re-resolves them (same values); the backend carries them for model dispatch
            setattr(model_runner, n, v)
            setattr(be, n, v)
        mine, theirs = _workspaces_of(be), _workspaces_of(main)
        shared = sorted(set(mine.values()) & set(theirs.values()))
        if shared:
            raise SideThreadRefused(f"{MARK}: the side backend shares float workspace(s) {[hex(p) for p in shared]} with the "
                                    f"decode's backend ({mine} vs {theirs}) -- thread B would write the decode's split-KV scratch")
        mib = 0.0 if before is None else (torch.cuda.memory_allocated() - before) / 2**20
        logger.info("%s side prefill backend %s built under lane %d (+%.1f MiB allocated); workspaces %s, decode's %s", MARK,
                    type(be).__name__, SIDE_LANE_ID, mib, {k: hex(v) for k, v in mine.items()},
                    {k: hex(v) for k, v in theirs.items()})
        _SIDE_BACKENDS[model_runner] = be
        install_attn_override(model_runner)
        prepare_side_eager_inputs(model_runner)  # formhp-sideeager-1102: thread B's own eager input buffers, on this thread, before READY
        return be


def prepare_side_eager_inputs(model_runner: Any) -> bool:
    """formhp-sideeager-1102: build thread B's eager input registry (``EagerRunner.ensure_lane_registry(SIDE_LANE_ID)``) now, on the
    scheduler thread with the side backend, so the side chunk's ForwardBatch never holds views of the serving registry -- the decode graph
    inputs (the root of the side-read length gap: QSA-PREFIX-GRAIN / CKBOUND / ROWSBOUND / QSA-LENS / FI-PLAN-INDPTR). Booked in the side post
    (formhp_pdconc.SIDE_EAGER_INPUT_MIB). Returns True when built; never raises (thread B would then build it at its first chunk)."""
    er = getattr(model_runner, "eager_runner", None)
    fn = getattr(er, "ensure_lane_registry", None)
    if fn is None:
        logger.warning("%s side eager inputs not prebuilt: the model runner has no eager runner (%s)", MARK, type(model_runner).__name__)
        return False
    try:
        fn(SIDE_LANE_ID)
        return True
    except Exception as exc:  # noqa: BLE001 -- a pre-build never stops the side backend; the first chunk builds it
        logger.warning("%s side eager inputs not prebuilt: %s: %s", MARK, type(exc).__name__, exc)
        return False


def side_backend_booking_mib() -> int:
    """MiB thread B's attention state costs on the card beyond today's plan: one more flashinfer float workspace
    (FLLIPER_FLASHINFER_WORKSPACE_SIZE) + thread B's cuBLAS handle and workspace for its stream (formhp_pf_overlap's per-child
    figure). To be booked by the plan (formhp_plan.host_post_pool_items_mib) once thread B is wired; not booked while it is not."""
    ws = 0
    try:
        from flliper.srt.environ import envs

        ws = int(envs.FLLIPER_FLASHINFER_WORKSPACE_SIZE.get())
    except Exception:  # noqa: BLE001
        ws = 0
    try:
        from flliper.srt import formhp_pf_overlap as _pfo

        cub = int(_pfo.cublas_children_mib(1))
    except Exception:  # noqa: BLE001
        cub = 0
    return int(-(-ws // 2**20)) + cub


def zero_side_workspaces() -> int:
    """The #50 contract for thread B's own workspaces (the scheduler's request-finish zeroing reaches only lane ``None``): zero
    the side lane's registered flashinfer float workspaces, on the CURRENT stream. Call it on thread B (inside
    :func:`side_context`) before the first chunk of a new read."""
    from flliper.srt.runtime_context import lane_scope

    try:
        from flliper.srt.layers.attention.flashinfer_backend import zero_flashinfer_workspaces
    except Exception:  # noqa: BLE001 -- no flashinfer in this build: nothing registered
        return 0
    with lane_scope(SIDE_LANE_ID):
        return int(zero_flashinfer_workspaces())


# ---------------------------------------------------------------------------------------------------------------------------------
# the side context and thread B
# ---------------------------------------------------------------------------------------------------------------------------------
def side_stream(device: Any = None) -> Any:
    """Thread B's stream. First choice: the prefill PARTITION's green-context stream (``formhp_pdconc.prefill_side_stream()``,
    flashinfer.green_ctx -- 88 SM prefill / 82 SM decode measured f=1.6 against f=3.3 with stream priority alone),
    when that function exists and returns one. Else one stream per process (named slot :data:`SIDE_STREAM_NAME`)
    of LOWEST priority (0) -- the decode graphs are captured on a greatest-priority stream (formhp_pdconc.capture_stream), Basalt
    generate.cpp:5412. Create it at construction (a driver call).

    A green-context stream belongs to its own execution context (cuGreenCtxStreamCreate): device memory of the primary context
    (the caching allocator's segments, the attention workspaces) is used from it as is -- flashinfer's and sglang pdmux's own
    use runs torch kernels incl. matmul on such streams; torch keys its cuBLAS workspace by (handle, STREAM), so thread B's cuBLAS
    workspace for THAT stream must be made by :func:`prewarm_side_thread` on it (not inherited from the forward stream's)."""
    try:
        from flliper.srt import formhp_pdconc as _pd

        fn = getattr(_pd, "prefill_side_stream", None)
        gs = fn() if fn is not None else None
    except Exception:  # noqa: BLE001 -- no partition: the own stream
        gs = None
    if gs is not None:
        return gs
    from flliper.srt.runtime_context import get_resources

    res = get_resources().streams
    st = res.get(SIDE_STREAM_NAME)
    if st is None:
        st = torch.cuda.Stream(device=device, priority=0)
        res[SIDE_STREAM_NAME] = st
    return st


@contextlib.contextmanager
def side_context(stream: Any = None, *, model_runner: Any = None, backend: Any = None, device: Optional[int] = None,
                 inference: Optional[bool] = None):
    """Thread B's scope around one prefill forward: the side lane, the side identity, a private ForwardFlags overlay, a fresh
    forward context on ``backend`` (default: :func:`side_prefill_backend` of ``model_runner``), ``model_runner.attn_backend`` =
    that backend for this context, a fresh pfgraph PLE slot, and the torch thread state (device, ``stream``, inference mode).
    The caller's other context variables (the MoE phase, ...) stay as inherited. Refused when the switch is off."""
    global _ARMED
    if not enabled():
        raise SideThreadRefused(f"{MARK}: FLLIPER_FORMHP_PDCONC_TSAFE=0 -- run the read serially")
    if backend is None and model_runner is not None:
        backend = side_prefill_backend(model_runner)
    from flliper.srt.model_executor.forward_context import ForwardContext, forward_context
    from flliper.srt.runtime_context import get_forward, lane_scope

    _ARMED = True
    with contextlib.ExitStack() as stack:
        tok = _IN_SIDE.set(True)
        stack.callback(_IN_SIDE.reset, tok)
        stack.enter_context(lane_scope(SIDE_LANE_ID))
        try:
            # formhp-pdconc1b-lane-1029 (layers/moe/formhp_lane.py R-L1): every MoE window of thread B goes over the PROTOCOL lane P
            # -- also a short last chunk that would fit lane D by size (lane D belongs to the decode rounds on the scheduler thread)
            from flliper.srt.layers.moe import formhp_lane as _fl

            stack.enter_context(_fl.use_lane(_fl.LANE_P))
        except ImportError:  # pragma: no cover -- the lane module is part of this tree
            pass
        stack.enter_context(get_forward().side_scope())
        try:
            from flliper.srt import formhp_pfgraph as _pfg

            stack.enter_context(_pfg.live_ple_scope())
        except ImportError:  # pragma: no cover -- the pfgraph module is part of this tree
            pass
        stack.enter_context(forward_context(ForwardContext(attn_backend=backend)) if backend is not None
                            else _no_forward_context())
        if model_runner is not None and backend is not None:
            stack.enter_context(attn_backend_scope(model_runner, backend))
        if device is not None and torch.cuda.is_available():
            torch.cuda.set_device(device)
        if stream is not None:
            stack.enter_context(torch.cuda.stream(stream))
        # formhp-sidemode-1102 (formb230u: the first real 1b-S side read ran 290 chunks, then the next MAIN-thread
        # prefill died in qwen4_exp_ple_prefetch._gather_small_into: 'Inplace update to inference tensor outside InferenceMode'
        # -- thread B ran under inference_mode(True) while the scheduler loop runs DynamicGradMode = no_grad (FLLIPER_ENABLE_
        # TORCH_INFERENCE_MODE defaults off), so a buffer thread B grew (the shared PLE stage_ids) was an inference tensor the
        # main thread then wrote in place). Thread B now mirrors the scheduler's grad mode: inference only when the loop runs
        # inference mode, else no_grad. An explicit inference=True/False keeps its old meaning.
        if inference is None:
            try:
                from flliper.srt.utils import common as _uc

                inference = bool(getattr(_uc, "_ENABLE_TORCH_INFERENCE_MODE", False))
            except Exception:  # noqa: BLE001 -- no utils module: the scheduler's default (no_grad)
                inference = False
        if inference:
            stack.enter_context(torch.inference_mode(True))
        else:
            stack.enter_context(torch.no_grad())
        yield


@contextlib.contextmanager
def _no_forward_context():
    from flliper.srt.model_executor.forward_context import set_forward_context

    prev = set_forward_context(None)
    try:
        yield
    finally:
        set_forward_context(prev)


class SideJob:
    """Handle of one forward on thread B. :meth:`result` blocks the caller until it ended (re-raises its exception); :meth:`done`
    polls; :meth:`join_on` orders a consumer STREAM after it without any host wait (the CUDA event recorded on thread B's stream
    right after ``fn``)."""

    def __init__(self) -> None:
        self._ev = threading.Event()
        self.exc: Optional[BaseException] = None
        self.value: Any = None
        self.event: Any = None
        self.t0 = time.perf_counter()
        self.ms = 0.0

    def done(self) -> bool:
        return self._ev.is_set()

    def result(self, timeout: Optional[float] = None) -> Any:
        if not self._ev.wait(timeout):
            raise TimeoutError(f"{MARK}: the side forward did not end within {timeout} s")
        if self.exc is not None:
            raise self.exc
        return self.value

    def join_on(self, stream: Any = None) -> None:
        """``stream`` (default: the current one) waits on the device for thread B's work of this job -- no host block. The job must
        have ended on the host (its event is recorded after ``fn`` returned)."""
        if not self._ev.is_set():
            raise RuntimeError(f"{MARK}: join_on before the side forward ended on the host")
        if self.event is not None:
            (stream if stream is not None else torch.cuda.current_stream()).wait_event(self.event)


class _SideThread:
    """Thread B: one persistent worker (the wavefront's ``_ChildWorker``: its cuBLAS handle lives as long as the thread)."""

    def __init__(self) -> None:
        from flliper.srt.formhp_pf_overlap import _ChildWorker

        self.worker = _ChildWorker(-1)
        self.worker.thread.name = "formhp-pdconc-side"
        self.warm: set = set()
        self.inflight = 0
        self.lock = threading.Lock()


_SIDE: Optional[_SideThread] = None
_SIDE_LOCK = threading.Lock()


def _side_thread() -> _SideThread:
    global _SIDE
    with _SIDE_LOCK:
        if _SIDE is None:
            _SIDE = _SideThread()
        return _SIDE


def side_inflight() -> int:
    """Forwards running on thread B right now (0 or 1). A device-syncing call on thread A (``empty_cache`` frees with cudaFree,
    which synchronises the whole device -- CUDACachingAllocator.cpp release_blocks; non-expandable segments, the Form B image)
    waits for them while this is > 0."""
    s = _SIDE
    return 0 if s is None else int(s.inflight)


DEVICE_SYNC_BESIDE: Dict[str, int] = {}


def note_device_sync_beside_side(site: str) -> None:
    """A device-syncing call on the scheduler thread while thread B forwards (``empty_cache``'s cudaFree): counted, named once per
    site then every 64th -- the decode round that made it waited for the side chunk."""
    n = DEVICE_SYNC_BESIDE.get(site, 0) + 1
    DEVICE_SYNC_BESIDE[site] = n
    if n == 1 or n % 64 == 0:
        logger.warning("%s device sync beside a side-thread forward: %s (count %d) -- cudaFree synchronises the device, this "
                       "thread waited for the side chunk", MARK, site, n)


def prewarm_side_thread(device: Optional[int], stream: Any = None) -> Dict[str, float]:
    """At construction: thread B makes its cuBLAS handle + torch's workspace for ``stream`` (default :func:`side_stream`, i.e. the
    prefill partition's green-context stream when there is one) via formhp_pf_overlap._prewarm_thread, so its first prefill GEMM
    does not cudaMalloc unbooked raw memory (the formb137 class). Warm it for EVERY stream thread B will run on. Returns the cost."""
    if not enabled():
        raise SideThreadRefused(f"{MARK}: FLLIPER_FORMHP_PDCONC_TSAFE=0")
    if stream is None:
        stream = side_stream(device)
    from flliper.srt.formhp_pf_overlap import _prewarm_thread, _stream_key

    st = _side_thread()
    done = st.worker.call(lambda: _prewarm_thread(device, stream))
    done.wait()
    if done.exc is not None:
        raise done.exc
    st.warm.add(_stream_key(stream))
    cost = dict(done.result or {})
    logger.info("%s thread B warmed for stream 0x%x: %s", MARK, int(_stream_key(stream) or 0), cost)
    return cost


def run_in_side_thread(fn: Callable[[], Any], stream: Any = None, *, model_runner: Any = None, backend: Any = None,
                       device: Optional[int] = None, inference: Optional[bool] = None) -> SideJob:
    """Run ``fn()`` on thread B inside :func:`side_context` and a COPY of the caller's context variables
    (``contextvars.copy_context()``: the MoE phase and every other context-local value the caller holds travel along; what
    thread B sets stays in its copy). Returns at once with a :class:`SideJob`. ``device`` defaults to the caller's current device
    (CUDA up), ``stream`` to :func:`side_stream`. One job at a time (a second while one runs is refused: one read beside the
    seats, Basalt's rule)."""
    if not enabled():
        raise SideThreadRefused(f"{MARK}: FLLIPER_FORMHP_PDCONC_TSAFE=0 -- run the read serially")
    cuda = torch.cuda.is_available() and torch.cuda.is_initialized()
    if device is None and cuda:
        device = torch.cuda.current_device()
    if stream is None and cuda:
        stream = side_stream(device)
    if backend is None and model_runner is not None:
        backend = side_prefill_backend(model_runner)
    st = _side_thread()
    with st.lock:
        if st.inflight:
            raise SideThreadRefused(f"{MARK}: a side forward is still running (one read beside the seats at a time)")
        st.inflight += 1
    ctx = contextvars.copy_context()
    job = SideJob()

    def body() -> None:
        try:
            with side_context(stream, model_runner=model_runner, backend=backend, device=device, inference=inference):
                job.value = fn()
                if cuda:
                    ev = torch.cuda.Event()
                    ev.record()
                    job.event = ev
        except BaseException as exc:  # noqa: BLE001 -- handed to SideJob.result on the caller
            job.exc = exc
        finally:
            job.ms = (time.perf_counter() - job.t0) * 1000.0
            with st.lock:
                st.inflight -= 1
            job._ev.set()

    st.worker.call(lambda: ctx.run(body))
    return job


def reset_for_tests() -> None:
    global _ARMED, _SIDE
    _ARMED = False
    _SIDE_BACKENDS.clear()
    SYNC_STATS.update(stream=0, device=0)
    DEVICE_SYNC_BESIDE.clear()
    with _SIDE_LOCK:
        if _SIDE is not None:
            _SIDE.worker.stop()
        _SIDE = None
