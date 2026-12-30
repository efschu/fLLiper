# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CXXLOOP recording (formhp-cxxloop-1029, U4): one stretch of the Form B decode round, recorded ONCE from the real Python
code into a program the C++ round engine (formhp_round_loop) replays every round -- without Python, the GIL or the caching allocator.

How. The Python stretch runs once on a private side stream inside stream capture (thread-local mode, the in-house shared capture
pool of formhp_commit_graph._TorchGraph: anchored, recovered on failure). Everything it launches lands in a CAPTURED SEGMENT (a torch
CUDA graph, launched by the engine through its raw cudaGraphExec_t). Where the stretch would REPLAY an existing graph (the GDN commit
graph, the draft graph), the recorder closes the segment, appends that graph's exec as its own op and opens the next segment -- the
nested graph is launched by the engine as it is (CUDA cannot capture a graph launch). Where the stretch does stream work that must
happen per round outside a graph (an event record another stream waits on), the recorder appends an engine op.

Per-round HOST values. A value the stretch would bake in at capture but that moves every round becomes a WORD: an int64 device word
the program reads, staged by the engine before the first segment (STAGE64 into a pinned slot of the word ring + one H2D). The only
one today: the draft-window mapper's epoch (the translate / tail-gather kernels read it through RtTranslateArgs.epoch_dev), which
advances by exactly one per round -- an AFFINE word ``round + base``.

What the recording must not do on the host. Host bookkeeping the stretch does per round (the mapper's drain / free bound / snapshot
poll, instruments, chain tokens, the accept slot flip) must not be frozen into the recording: call sites ask :func:`active` and skip it
while recording; the worker repeats that bookkeeping per engine round (formhp_round_loop.TailRunner). Allocations inside the stretch
come from the capture pool and are therefore FIXED: the arena of the recorded stretch.

Fremdprojekte: the capture pattern (side stream, thread-local mode, shared anchored pool) is in-house (formhp_commit_graph); the
idea of recording a round once and replaying it with per-round words is Basalt's captured verify window + staged inputs (MIT,
verify.cpp:3790-3862 run_begin / :4618 stage_batch) and torch's own CUDA-graph replay of static buffers; no code copied.
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

from flliper.srt.speculative import formhp_round_loop as rl

logger = logging.getLogger(__name__)

_TLS = threading.local()


def active() -> Optional["Recorder"]:
    """The recorder of the stretch this thread is recording right now, else None (one attribute read)."""
    return getattr(_TLS, "rec", None)


class RecordUnsupported(RuntimeError):
    """A call site met something the recording cannot take (named; the key stays on the Python path)."""


class RecordDeferred(RecordUnsupported):
    """formhp-cxxtailon-1102: a refusal that depends on the ROUND, not on the key -- raised before any CUDA call, so the capture ends clean and
    the key records again on a later round (230z7: ``draft plan: the wrapper's last plan has no host signature`` -- the chained
    draft of that round planned beside a PDCONC side read, ``_draft_host_plan`` returns None there (formhp-drafthostplan-side-1102) and the
    plan read the device indptrs; the next round without a side read has its host signature again). The stage keeps the key warm, counts the
    wait by name, and charges no recording failure."""


def forbid(what: str) -> None:
    """A call site that must never run inside a recording (a host read, a synchronize, a one-time eager self-test, host
    bookkeeping that would be frozen into the program): raise :class:`RecordUnsupported` BEFORE any CUDA call while this
    thread records. formb193b: the mapper's foreign-stream exact section ran ``.item()`` inside the capture, the capture was
    invalidated and the real cause was lost behind capture_end's 'operation failed due to a previous error during capture'."""
    if getattr(_TLS, "rec", None) is not None:
        raise RecordUnsupported(f"{what} inside the C++ engine's recording")


# ---- formhp-cxxwriteguard-1102: re-allocation of a buffer a recording may bake ------------------------------------------------------
# formb230ai (6237a6311, boot_..._1102_205149.D.log): the GPU died at 20:57:4x with a Warp MMU Fault in _fused_norm_rope_kernel_stacked+2416
# (STG.E.U16 to k_out, grid 24x8x5 = 3 requests x 8 tokens x 5 draft layers): the DFlash draft-KV append of the recorded CXXLOOP tail. k_out
# is the fused KV helper's persistent workspace (fused_kv_materialize._project_rows, persistent=True); _ensure_workspace re-allocates it by
# doubling when a prefill's draft append brings more rows than it holds -- the boot's largest prefill grew from 790 rows (before the
# bs3/bs4/bs6 recordings) to 923, the recordings kept writing to the freed workspace. Neither the tail's buffer
# fingerprint nor its read guard (RECORD-READS sees aten ops; the Triton store is invisible to it) knew that buffer. A re-allocator of a buffer
# a recording may read OR write calls :func:`note_realloc`: the generation every recording's fingerprint carries moves (every key records
# again, named), and a re-allocation INSIDE a recording is refused (the new tensor would come from the capture pool and stay in the owner).
_REALLOC: Dict[str, Any] = {"gen": 0, "named": {}}


def note_realloc(name: str, old_ptr: int, new_ptr: int) -> int:
    """A persistent buffer ``name`` moved from ``old_ptr`` to ``new_ptr`` (0 = none before): bumps the re-allocation generation when an old
    address existed and differs, logs the first moves per name. Returns the generation."""
    if int(old_ptr or 0) and int(old_ptr) != int(new_ptr or 0):
        _REALLOC["gen"] = int(_REALLOC["gen"]) + 1
        n = int(_REALLOC["named"].get(name, 0)) + 1
        _REALLOC["named"][name] = n
        if n <= 8 or n % 256 == 0:
            logger.warning("FORMHP-CXXLOOP REALLOC %s 0x%x -> 0x%x (n=%d, generation %d): every C++ engine recording that baked the old address "
                           "is stale and records again (formhp-cxxwriteguard-1102)", name, int(old_ptr), int(new_ptr or 0), n, int(_REALLOC["gen"]))
    return int(_REALLOC["gen"])


def realloc_generation() -> int:
    return int(_REALLOC["gen"])


# ---- formhp-cxxwriteguard-v2-1102 (review 75) -----------------------------------------------------------------------------------
# (1) every growth of a persistent buffer reports (``retire`` / ``regrow`` / ``note_grow``; test_formhp_cxxwriteguard_v2_1102 lints every
#     ``_ensure_*`` that allocates); (2) the OLD buffer is not handed back to the caching allocator while engine replays launched before the
#     re-allocation may still read or write it: it is parked with one event per replay stream (+ the current stream) recorded at retire time and
#     dropped only when every event has completed. Not ``record_stream``: that covers device tensors only, the prepare / preplan host buffers
#     are pinned host memory. Same-stream reuse was already ordered; the hole is a block allocated on another stream than the replays' (warm-up
#     / init / default stream), which goes back to THAT stream's pool and can be handed out at once while a queued replay still stores into it.
#     (3) a growth inside a recording is :class:`RecordDeferred` (a property of the round, raised before the allocation: the key stays warm and
#     records again on a round that does not grow), no longer the key-costing RecordUnsupported.
#     v2.1 (review 75b): (a) the C++ engine launches on ITS OWN thread (formhp_round_loop.cpp: formhp_rl_submit only posts the command,
#     Engine::run on ``e->th`` calls ops.graph_launch later) -- an event recorded by another thread while a command is in flight can land
#     BEFORE the engine's launches. The tail opens an engine window (:func:`engine_window_open`, from its fingerprint gate until run_command
#     returned = the engine's last enqueue); a retire inside it parks unfenced and the window's close fences it. Every stream that queues work
#     on the baked buffers is fenced: the engine stream, the streams that wait on the engine's events (scheduler schedule_stream: WAR barrier;
#     FutureMap D2H stream: publish_ready), the overlap plan stream, and the retiring thread's current stream. (b) event.query / record run only
#     inside barlink_abort_gate's capture exclusion (``_enter_poll_pass``: no torch global-mode capture is open in any thread, and none can
#     begin while the pass runs -- parallel_state.graph_capture enters ``pause_polling``); without the pass the reap is skipped this time.
_RETIRED: List[List[Any]] = []          # [events or None (fence at the next reap outside a capture / engine window), tensors, name]
_REPLAY_STREAMS: Dict[int, Any] = {}    # cuda_stream handle -> a stream whose queued work may touch a baked buffer (fence on retire)
_RETIRED_LOCK = threading.Lock()        # retire runs on the scheduler thread too (prepare_for_decode), reap on the forward thread
_WINDOW = [0]                           # open engine windows (the tail: fingerprint gate .. run_command returned)
_GATE_MOD = "flliper.srt.distributed.device_communicators.barlink_abort_gate"


def forbid_round(what: str) -> None:
    """Like :func:`forbid`, but the refusal belongs to the ROUND (:class:`RecordDeferred`): raised BEFORE any CUDA call while this thread
    records, so the capture ends clean and the key records again later (formhp-cxxwriteguard-v2-1102, review 75 item 3)."""
    if getattr(_TLS, "rec", None) is not None:
        raise RecordDeferred(f"{what} inside the C++ engine's recording")


_REPLAY_NAMES: Dict[int, str] = {}      # nemochonk-1219 (d1h): the same key -> who queues on that stream ("sched", "futuremap", "plan", "forward")


def note_replay_stream(stream: Any, name: Any = None) -> None:
    """``stream`` queues work that may read / write a buffer a recording baked (the C++ engine's stream, a stream that waits on the engine's
    events): a retired buffer is fenced on it (formhp-cxxwriteguard-v2-1102). ``name`` (d1h): who it is, for the self-test's quiesce
    (formhp_cxx_tail._quiesce can settle one named stream alone). Never raises."""
    if stream is None:
        return
    try:
        key = int(stream.cuda_stream)
    except Exception:  # noqa: BLE001 -- a stand-in stream in a unit context
        key = id(stream)
    _REPLAY_STREAMS[key] = stream
    if name:
        _REPLAY_NAMES[key] = str(name)


def replay_streams_named() -> list:
    """``[(name or '?', stream)]`` of the noted replay / fence streams."""
    return [(_REPLAY_NAMES.get(k, "?"), s) for k, s in list(_REPLAY_STREAMS.items())]


note_fence_stream = note_replay_stream

#: qwen-v100-1223 (FORMHP-GDN-ASIDE): the name of a stream that runs a part of a recorded round BESIDE the forward stream (:meth:`Recorder.aside`)
BESIDE = "beside"


def beside_streams() -> List[Any]:
    """The streams a recorded round runs a part of itself on, beside the forward stream (the fold of the GDN states). Who fences the forward stream because a GDN state may still be
    written there fences these too. Inside a round the program joins them before its sequence word, so what the host has seen as done is done here as well."""
    return [s for n, s in replay_streams_named() if n == BESIDE]


def engine_window_open() -> None:
    """v2.1 (a): an engine command is about to be gated and submitted -- retires from here on park unfenced (the engine thread may not have
    enqueued the launches yet)."""
    with _RETIRED_LOCK:
        _WINDOW[0] += 1


def engine_window_close() -> int:
    """v2.1 (a): the engine command returned (its last launch is enqueued): fence what was retired during the window, drop what finished."""
    with _RETIRED_LOCK:
        _WINDOW[0] = max(0, _WINDOW[0] - 1)
    return reap_retired() if _RETIRED else 0


class engine_window:
    """``with rr.engine_window(): engine.run_command(...)`` -- :func:`engine_window_open` / :func:`engine_window_close`."""

    def __enter__(self) -> "engine_window":
        engine_window_open()
        return self

    def __exit__(self, *exc: Any) -> bool:
        engine_window_close()
        return False


def _device_pass() -> Tuple[bool, Any]:
    """v2.1 (b): enter barlink_abort_gate's capture exclusion for a device query / event record. (True, leave) inside it; (False, None) while
    a capture is open in some thread. A process that never loaded the gate never captured through parallel_state.graph_capture."""
    gate = __import__("sys").modules.get(_GATE_MOD)
    enter = getattr(gate, "_enter_poll_pass", None) if gate is not None else None
    leave = getattr(gate, "_leave_poll_pass", None) if gate is not None else None
    if enter is None or leave is None:
        return True, None
    if not enter():
        return False, None
    return True, leave


def _tensors(x: Any) -> List[torch.Tensor]:
    if x is None:
        return []
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, (list, tuple)):
        out: List[torch.Tensor] = []
        for y in x:
            out.extend(_tensors(y))
        return out
    return []


def _async_holdable(tensors: List[torch.Tensor]) -> bool:
    """Device or pinned host memory: queued stream work may still read / write it. Plain host memory: nothing asynchronous can."""
    return any(t.is_cuda or (t.device.type == "cpu" and t.is_pinned()) for t in tensors)


def _fence_streams(tensors: List[torch.Tensor]) -> Optional[List[Any]]:
    """The streams a launched replay of these tensors may still be queued on: the registered streams and the current stream. [] = nothing
    asynchronous can hold them; None = the current stream captures -- fence later."""
    if not _async_holdable(tensors):
        return []
    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return list(_REPLAY_STREAMS.values())
    if torch.cuda.is_current_stream_capturing():
        return None
    streams = list(_REPLAY_STREAMS.values())
    cur = torch.cuda.current_stream()
    if all(int(getattr(s, "cuda_stream", -1)) != int(cur.cuda_stream) for s in streams):
        streams.append(cur)
    return streams


def _record_event(stream: Any) -> Any:
    ev = torch.cuda.Event()
    ev.record(stream)
    return ev


def _fence_locked(entry: List[Any]) -> bool:
    """Under _RETIRED_LOCK and the device pass: record the entry's events now unless an engine window is open. True = keep parked (fenced or
    still unfenced), False = nothing to wait for (dropped by the caller)."""
    if not _async_holdable(entry[1]):
        return False
    if _WINDOW[0] > 0:
        return True                     # the engine may still enqueue launches of these buffers: fenced at the window's close
    streams = _fence_streams(entry[1])
    if streams is None:
        return True                     # stays parked unfenced
    if not streams:
        return False
    entry[0] = [_record_event(s) for s in streams]
    return True


def reap_retired() -> int:
    """Drop the parked buffers whose events have all completed (event.query, never a wait); fence the entries parked during a capture or an
    engine window. Returns how many stay parked. Skipped (nothing queried) while a capture is open in any thread (v2.1 b)."""
    ok, leave = _device_pass()
    if not ok:
        return len(_RETIRED)
    try:
        with _RETIRED_LOCK:
            keep: List[List[Any]] = []
            for entry in _RETIRED:
                if entry[0] is None:
                    if _fence_locked(entry):
                        keep.append(entry)
                    continue
                if not all(ev.query() for ev in entry[0]):
                    keep.append(entry)
            _RETIRED[:] = keep
            return len(keep)
    finally:
        if leave is not None:
            leave()


def retire(name: str, old: Any, new: Any = None) -> int:
    """A persistent buffer ``name`` was re-allocated: ``old`` / ``new`` are the tensors before / after (a tensor, a list/tuple of them, or
    None). Every old tensor whose address the new set does not hold counts as moved: the generation every recording's fingerprint carries
    moves once (named, :func:`note_realloc`), and the moved tensors stay referenced until the replays launched before this call finished
    (review 75 item 2). ``new`` None = the caller re-allocates right after (``note_grow``): every old tensor moves. Returns the generation."""
    olds = _tensors(old)
    keep_ptrs = {int(t.data_ptr()) for t in _tensors(new)}
    moved = [t for t in olds if int(t.data_ptr()) and int(t.data_ptr()) not in keep_ptrs]
    if moved:
        new_t = _tensors(new)
        note_realloc(name, int(moved[0].data_ptr()), int(new_t[0].data_ptr()) if new_t else 0)
        entry: List[Any] = [None, moved, name]
        if _async_holdable(moved):
            ok, leave = _device_pass()
            try:
                with _RETIRED_LOCK:
                    if not ok or _fence_locked(entry):   # no pass (a capture is open somewhere): parked unfenced, fenced at a later reap
                        _RETIRED.append(entry)
            finally:
                if leave is not None:
                    leave()
    if _RETIRED:
        reap_retired()
    return int(_REALLOC["gen"])


def note_grow(name: str, old_cap: int, new_cap: int, old: Any = None) -> int:
    """For allocators that report capacities BEFORE re-allocating (dflash_worker_v2._note_round_buffer_realloc): a growth inside a recording
    is deferred (:func:`forbid_round`, before the allocation), a growth from a held capacity retires ``old`` (the tensors about to be
    replaced). A first allocation (old_cap 0) moves nothing."""
    forbid_round(f"{name} re-allocation")
    if int(old_cap) > 0 and int(new_cap) != int(old_cap):
        return retire(name, old, None)
    return int(_REALLOC["gen"])


class regrow:
    """``with rr.regrow(name, lambda: (self.a, self.b)): <re-allocate a, b>`` -- defers a growth inside a recording (before the allocation),
    snapshots the old tensors through ``get`` and retires those that moved once the block re-allocated them (formhp-cxxwriteguard-v2-1102).
    On an exception inside the block nothing is retired (the attributes may hold a mix; the next growth reports it)."""

    __slots__ = ("name", "get", "old")

    def __init__(self, name: str, get: Any) -> None:
        self.name, self.get, self.old = name, get, None

    def __enter__(self) -> "regrow":
        forbid_round(f"{self.name} re-allocation")
        self.old = self.get()
        return self

    def __exit__(self, et: Any, ev: Any, tb: Any) -> bool:
        if et is None:
            retire(self.name, self.old, self.get())
        self.old = None
        return False


def stands_for(cur: Any, owner: Any) -> bool:
    """True while this thread records and ``cur`` is the recording's capture stream standing in for ``owner`` (the forward
    stream the recorded program is replayed on). The draft-window mapper's owner-stream gate asks this: the recording runs the
    stretch on a private side stream, and without the alias every sync-free mapper path fell back to its foreign-stream exact
    section -- a host read inside the capture (formb193b, cudaErrorStreamCaptureInvalidated)."""
    rec = getattr(_TLS, "rec", None)
    side = getattr(rec, "_side", None)
    if side is None or owner is None:
        return False
    return cur == side and owner == getattr(rec, "_cur", None)


# ---------------------------------------------------------------------------------------------------------------------------------------
# formhp-recpool-1102 (NF 230t: every sampling key's self-test failed with the SAME signature -- the first ceil(bs/2) bonus rows of the engine run
# hold small ints, ``bonus32[j] == commit[2j]``, i.e. int32 commit lengths written as int64 pairs over the head of the bonus; ``out_tokens`` heads
# [-1, -1, 4294967295 = (-1, 0), -4294967291 = (5, -1)]). The cause is the capture POOL, not a stale pointer: the recording's segments were captured into
# the SHARED capture pool of the verify / commit / draft / selector-accept graphs, and a pool is shared safely only while a later capture never keeps a
# tensor on memory an EARLIER graph still writes at its replay. Inside the recorded program the earlier graphs are NESTED (``rec.nested``: the
# selector accept, the GDN commit graph, the chained draft): ``FormhpSegmentGraph._recorded`` clones the nested graph's outputs INSIDE the capture
# (``o.clone()`` -> accept_len / bonus from the recording's pool memory), ``commit_tail`` allocates its flat (out_tokens | nsl | steps | commit) there too,
# and those tensors are read again after the NEXT nested replay (publish, the chained draft's bonus, the final bonus32 / ring copies). The blocks
# they were given are the dead intermediates of an earlier graph of the same pool (the commit graph: its int32 commit-length intermediate lands on the
# head of the bonus clone: the observed pattern), so the nested replay overwrites them mid-program. Python's eager run has the normal allocator.
# The fix keeps the recordings' own tensors out of that pool: ONE dedicated pool per device for every recording (the stretch's own glue allocates a few
# MiB in all -- the shared pool booked +2.0 MiB for all nine keys -- while the big intermediates live inside the nested graphs' own captures).
# ``FLLIPER_FORMHP_CXXLOOP_OWN_POOL=0`` = the shared pool as before.
# ---------------------------------------------------------------------------------------------------------------------------------------
_REC_POOL: Dict[int, Any] = {}
_REC_RETIRED: Dict[int, int] = {}
#: formhp-cxxpool-1102: dev -> (anchor graph, its buffer, the pool handle it holds). See :func:`anchor_recording_pool`.
_REC_ANCHOR: Dict[int, Any] = {}


def own_pool_on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_CXXLOOP_OWN_POOL.get())
    except Exception:  # noqa: BLE001 -- bare unit context: the default (on)
        return os.environ.get("FLLIPER_FORMHP_CXXLOOP_OWN_POOL", "1").strip().lower() not in ("0", "false", "off", "no")


def recording_pool(device_index: int) -> Any:
    """The device's dedicated recording pool handle (made on first use; the pool itself lives as long as a recorded graph uses it)."""
    h = _REC_POOL.get(int(device_index))
    if h is None:
        h = _REC_POOL[int(device_index)] = torch.cuda.graph_pool_handle()
        logger.info("FORMHP-CXXLOOP own recording pool dev=%d handle=%s (the recordings no longer share the capture pool of the nested graphs: "
                    "FLLIPER_FORMHP_CXXLOOP_OWN_POOL=0 = shared)", int(device_index), tuple(h))
    return h


def anchor_recording_pool(device_index: int, handle: Any) -> bool:
    """formhp-cxxpool-1102 (230v, 230w: ``FORMHP-GRAPHPOOL capture failed at capture_begin dev=0 pool=(0, 28) ...
    RuntimeError('it->second->use_count > 0 INTERNAL ASSERT FAILED at CUDACachingAllocator.cpp:2799')`` on the second key of the CXXLOOP self-test, since the
    recordings got their own pool, a4113e560): torch keeps a pool id whose every graph was dropped (use_count 0, "freeable") until an empty_cache erases it, and
    the next ``capture_begin`` on that id asserts ``use_count > 0`` (the device allocator, the pinned-host allocator at CachingHostAllocator.h:773 the same
    way). The first key's recording fails its engine-vs-python check and is dropped -- the only graphs in the recording pool -- so the pool sits at 0 while the
    next key begins. The shared capture pool never met this because ``_TorchGraph._pool_for`` ANCHORS it (formhp-cgcapture-1029): one tiny never-replayed graph
    captured into it first holds one use count in both allocators until the process ends. The recording pool gets the same anchor, once per device and pool
    handle, before its first recording. Returns True when an anchor was captured now. A failed anchor capture is recovered by ``_TorchGraph._recover`` (it
    retires nothing of the shared pool), counted like any recording-pool failure (:func:`drop_recording_pool`) and re-raised: the recording stays Python."""
    dev = int(device_index)
    held = _REC_ANCHOR.get(dev)
    if held is not None and tuple(held[2]) == tuple(handle):
        return False
    from flliper.srt.layers.attention.formhp_commit_graph import _TorchGraph

    side = _TorchGraph._streams[dev]
    with torch.cuda.stream(side):
        buf = torch.zeros(1, dtype=torch.int32, device=side.device)
    anchor = torch.cuda.CUDAGraph()
    try:
        _TorchGraph._capture_on(anchor, dev, handle, buf.zero_)
    except BaseException:
        drop_recording_pool(dev, handle)
        raise
    _REC_ANCHOR[dev] = (anchor, buf, handle)
    logger.info("FORMHP-CXXLOOP recording pool dev=%d pool=%s anchored (one never-replayed graph holds it in the device and the pinned-host allocator: "
                "a dropped self-test recording can no longer drain it -- CUDACachingAllocator.cpp:2799 use_count > 0)", dev, tuple(handle))
    return True


def recorder_writer_s() -> float:
    """formhp-capgate-ab-1103 (A): ``FLLIPER_FORMHP_CXXLOOP_GATE_WRITER_S`` (0.1): how long a recording waits for in-flight foreign capture-unsafe
    calls before it defers (its own bound, apart from the gate's reader overrun bound and from FLLIPER_FORMHP_CAPTURE_GATE_WRITER_S)."""
    try:
        return max(0.0, float(os.environ.get("FLLIPER_FORMHP_CXXLOOP_GATE_WRITER_S", "") or 0.1))
    except ValueError:
        return 0.1


def drop_recording_pool(device_index: int, handle: Any) -> None:
    """A capture into the recording pool failed: the next recording takes a fresh pool; the failure counts like a shared-pool retirement
    (``pool_retired``) so the stage's invalid-capture rule (Q1 M1) stays as it was."""
    if _REC_POOL.get(int(device_index)) is handle or (handle is not None and tuple(_REC_POOL.get(int(device_index)) or ()) == tuple(handle)):
        _REC_POOL.pop(int(device_index), None)
    held = _REC_ANCHOR.get(int(device_index))
    if held is not None and handle is not None and tuple(held[2]) == tuple(handle):
        _REC_ANCHOR.pop(int(device_index), None)  # the retired pool's anchor is released; graphs still captured in it keep it
    _REC_RETIRED[int(device_index)] = _REC_RETIRED.get(int(device_index), 0) + 1


def pool_retired(device_index: int) -> int:
    """The shared capture pool's retirement count of ``device_index`` (formhp_commit_graph._TorchGraph): a recording that leaves it
    higher than it found it invalidated a capture SOMEWHERE (final segment, a nested() / engine_ops() boundary or a begin) --
    Q1 M1: the stage stops then, whichever path raised."""
    try:
        from flliper.srt.layers.attention.formhp_commit_graph import _TorchGraph

        dp = _TorchGraph._pools.get(int(device_index))
        return (int(dp.retired) if dp is not None else 0) + int(_REC_RETIRED.get(int(device_index), 0))
    except Exception:  # noqa: BLE001
        return int(_REC_RETIRED.get(int(device_index), 0))


def shared_pool_retired(device_index: int) -> int:
    """formhp-cxxtailon-1102: only the SHARED capture pool's retirements (the verify / commit / draft / selector-accept graphs' budget,
    ``FLLIPER_FORMHP_GRAPHPOOL_RETIRE_MAX``). A recording that failed inside its own pool (:func:`drop_recording_pool`) leaves this
    unchanged: such a failure costs its key, a shared-pool retirement costs the stage (the graphs' budget is not the recordings')."""
    try:
        from flliper.srt.layers.attention.formhp_commit_graph import _TorchGraph

        dp = _TorchGraph._pools.get(int(device_index))
        return int(dp.retired) if dp is not None else 0
    except Exception:  # noqa: BLE001
        return 0


def recording_error_site(tb: Any, limit: int = 3) -> str:
    """The innermost frames of a recording failure as 'file:line func' (the site the next boot's log names)."""
    try:
        frames = traceback.extract_tb(tb)[-limit:]
    except Exception:  # noqa: BLE001
        return "?"
    return " <- ".join(f"{f.filename.rsplit('/', 2)[-1] if '/' in f.filename else f.filename}:{f.lineno} {f.name}"
                       for f in reversed(frames)) or "?"


@dataclass
class Word:
    name: str
    dev: torch.Tensor  # int64[1] on the device, read by the recorded program
    host_addr: int  # pinned u64 ring of the staging (slot = round % ring)
    base: int  # staged value = round + base (affine) when affine, else base
    affine: bool


class _PinnedRing:
    """A pinned host u64 ring (cudaHostAlloc via torch pin_memory): the staging slots of the words."""

    def __init__(self, n_words: int, ring: int):
        self.n = n_words
        self.ring = ring
        self.t = torch.zeros(max(1, n_words) * ring, dtype=torch.int64, pin_memory=torch.cuda.is_available())

    def addr(self, word: int) -> int:
        return int(self.t.data_ptr()) + 8 * word * self.ring  # word w's ring: [w * ring, (w + 1) * ring)


class Recorder:
    """Record one stretch as a Program. Use as a context manager around the Python call(s) of the stretch, on the thread that runs
    them; inside, call sites use :meth:`nested` / :meth:`engine_ops` / :meth:`epoch_word`. ``round_no`` = the engine round the
    recording stands for (affine words are based on it)."""

    def __init__(self, name: str, round_no: int, ring: int, device: Optional[torch.device] = None, max_words: int = 4):
        self.name = name
        self.round_no = int(round_no)
        self.ring = int(ring)
        self.device = device or torch.device("cuda", torch.cuda.current_device())
        self.prog = rl.Program()
        self.graphs: List[Any] = []  # the captured segments (kept alive: the program launches their execs)
        self.words: List[Word] = []
        self._word_ring = _PinnedRing(max_words, self.ring)
        self._max_words = max_words
        self._g: Optional[torch.cuda.CUDAGraph] = None
        self._seg = 0
        self._side = None
        self._pool = None
        self._cur = None
        self._stream_ctx = None
        self.failed: Optional[str] = None
        self.join_error: Optional[str] = None
        self._dev_index = -1
        #: capture_end's own error when the stretch raised first (the stretch's exception is the cause, this is the echo)
        self.capture_error: Optional[str] = None
        #: (owner, attr, value) host attributes the stretch sets that the ENGINE's rounds make true (an event the engine records
        #: every round): applied after every engine round, never left behind by a failed recording (see host_set)
        self.host_sets: List[Tuple[Any, str, Any]] = []
        self._host_saved: List[Tuple[Any, str, Any]] = []
        self.n_nested = 0
        self._beside: Optional[Tuple[Any, str, int]] = None  # what runs beside the round until ``join`` (:meth:`aside`)
        self.keep: List[Any] = []
        #: cxx-dauerschleife-1105 §13.3: named op positions of the recording (``mark``) and the tensors named with them
        self.marks: Dict[str, int] = {}
        self.mark_tensors: Dict[str, Tuple[Any, ...]] = {}
        self.nested_owners: List[Tuple[Any, Any]] = []
        self.switches: List[Tuple[Any, Any]] = []  # §15: (Op, (segment graph, family, recorded variant)) of every switchable launch
        #: (wrapper, signature) of every FlashInfer plan the recording skipped: the program is valid only while each wrapper's last
        #: host plan still has that signature (flashinfer_backend._cxx_record_plan_copies)
        self.plan_sigs: List[Tuple[Any, Any]] = []
        # the word tensors exist BEFORE the capture: an allocation + fill inside it would be a captured fill node that overwrites
        # the engine's staged value on every replay
        self._word_pool = torch.zeros((max_words, 1), dtype=torch.int64, device=self.device)

    # ---- per-round words ----------------------------------------------------------------------------------------------------
    def epoch_word(self, host_epoch: int) -> torch.Tensor:
        """The device word that holds the mapper epoch the stretch reads, staged per round as ``round + (host_epoch - round_no)``.
        The same host value asks for the same word."""
        key = f"epoch:{int(host_epoch)}"
        for w in self.words:
            if w.name == key:
                return w.dev
        if len(self.words) >= self._max_words:
            raise RecordUnsupported(f"more than {self._max_words} per-round words")
        # a pre-allocated word: no device op here (the engine stages the value before every replay)
        dev = self._word_pool[len(self.words)]
        w = Word(key, dev, self._word_ring.addr(len(self.words)), int(host_epoch) - self.round_no, True)
        self.words.append(w)
        return dev

    # ---- host attributes the engine's rounds make true -----------------------------------------------------------------------
    def host_set(self, owner: Any, attr: str, value: Any) -> None:
        """A call site's host assignment that refers to work the ENGINE does every replayed round (e.g. the WAR barrier's
        read-done event, recorded by an engine op): set now (the rest of the stretch may read it), remembered for the armed
        rounds (:meth:`apply_host_sets`), and undone by :meth:`undo_host_sets` -- a failed recording must not leave an event
        behind that nobody records (formb193b review: the WAR barrier would wait on a stale, completed event)."""
        if not any(o is owner and a == attr for o, a, _v in self._host_saved):
            self._host_saved.append((owner, attr, getattr(owner, attr, None)))
        setattr(owner, attr, value)
        self.host_sets = [(o, a, v) for o, a, v in self.host_sets if not (o is owner and a == attr)] + [(owner, attr, value)]

    def undo_host_sets(self) -> None:
        for owner, attr, value in reversed(self._host_saved):
            setattr(owner, attr, value)

    def apply_host_sets(self) -> None:
        for owner, attr, value in self.host_sets:
            setattr(owner, attr, value)

    # ---- the recording ------------------------------------------------------------------------------------------------------
    def __enter__(self) -> "Recorder":
        if active() is not None:
            raise RecordUnsupported("nested recording")
        self._take_capture_gate()  # formhp-capgate-1103: BEFORE the first CUDA call of the recording (the anchor capture included)
        try:
            return self._enter_gated()
        except BaseException:
            self._drop_capture_gate()
            raise

    def _take_capture_gate(self) -> None:
        """formhp-capgate-1103 (230at / 1102_145213: bs1/narrow ended cudaErrorStreamCaptureInvalidated between two host-only
        aten ops, runtime error 0 on this thread): the recording holds formhp_capture_gate's writer side from before its first capture_begin to
        after its join -- a foreign thread's torch.cuda.synchronize / empty_cache / cudaHostRegister / cudaHostUnregister waits it out (they
        invalidate a capture in every capture mode, measured on the 3080, htsglang 4b81d4f148). In flight foreign calls that do not drain in
        time: :class:`RecordDeferred` before anything began (the key stays warm and records on a later round)."""
        self._gate_held = False
        from flliper.srt import formhp_capture_gate as _cg

        if not _cg.gate_on():
            return
        _cg.install_foreign_guard()
        try:
            # formhp-capgate-ab-1103 (A): the recorder's own, SHORT writer bound -- the wait runs inline on the decode thread and, by the writer
            # preference, stalls every new foreign call behind it; a deferral costs one warm round, a 2 s wait behind a multi-GB reserve pin
            # cost a whole warm decode round. (B): ``gate_reader_s`` -- a traced recording holds the gate longer and raises the readers' bound
            _cg.CAPTURE_GATE.acquire_writer(timeout_s=recorder_writer_s(), reader_wait_s=getattr(self, "gate_reader_s", None))
        except _cg.GateBusy as exc:
            self.gate_wait_ms = recorder_writer_s() * 1e3
            raise RecordDeferred(f"capture gate busy: {exc}") from exc
        self._gate_held = True
        self.gate_wait_ms = float(_cg.CAPTURE_GATE.last_wait_ms)

    def _drop_capture_gate(self) -> None:
        if getattr(self, "_gate_held", False):
            self._gate_held = False
            from flliper.srt import formhp_capture_gate as _cg

            self.gate_named = _cg.CAPTURE_GATE.named()  # the foreign calls this recording held off (the CAPTURE-GATE line names them)
            _cg.CAPTURE_GATE.release_writer()
            self.gate_hold_ms = float(_cg.CAPTURE_GATE.last_hold_ms)  # formhp-capgate-ab-1103 (B): the recording's duration under the gate

    def gate_note(self) -> str:
        """formhp-capgate-ab-1103 (B): '<hold> ms under the capture gate (writer wait <w> ms, reader bound <r>)' for the CAPTURE-GATE / FAIL line."""
        hold, wait = getattr(self, "gate_hold_ms", None), getattr(self, "gate_wait_ms", None)
        if hold is None and wait is None:
            return "capture gate not taken"
        rs = getattr(self, "gate_reader_s", None)
        return (f"{hold if hold is not None else -1:.1f} ms under the capture gate (writer wait {wait or 0.0:.1f} ms, reader bound "
                f"{'%.1f s (traced)' % rs if rs is not None else 'default'})")

    def _enter_gated(self) -> "Recorder":
        from flliper.srt.layers.attention import formhp_commit_graph as _cg
        from flliper.srt.layers.attention.formhp_commit_graph import _TorchGraph

        cur = torch.cuda.current_stream(self.device)
        dev = self.device.index if self.device.index is not None else torch.cuda.current_device()
        side = _TorchGraph._streams.get(dev)
        if side is None:
            side = _TorchGraph._streams[dev] = _cg.private_capture_stream(self.device)  # formhp-capstream-1102: never a pooled stream
        side.wait_stream(cur)
        self._cur = cur
        self._side = side
        self._dev_index = dev
        shared = _TorchGraph._pool_for(dev, side)   # also the gate: a device whose capture pools were retired refuses new captures
        self._own_pool = own_pool_on()
        self._pool = recording_pool(dev) if self._own_pool else shared
        if self._own_pool:
            anchor_recording_pool(dev, self._pool)  # formhp-cxxpool-1102: a dropped first recording must not drain the pool (use_count 0)
        self._stream_ctx = torch.cuda.stream(side)
        self._stream_ctx.__enter__()
        _TLS.rec = self
        try:
            self._begin_seg()
        except BaseException:
            _TLS.rec = None
            self._stream_ctx.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, et, ev, tb) -> bool:
        cap_exc: Optional[BaseException] = None
        try:
            if self._g is not None:
                try:
                    self._end_seg(final=True, failed=et is not None)
                except BaseException as exc:  # noqa: BLE001 -- see below: never mask the stretch's own exception
                    cap_exc = exc
        finally:
            _TLS.rec = None
            try:
                self._stream_ctx.__exit__(None, None, None)
                self._join_side(cap_exc is None and et is None)
            finally:
                self._drop_capture_gate()  # formhp-capgate-1103: after the last capture_end and the join
        if et is not None:
            # the stretch raised inside the capture: ITS exception is the cause (capture_end then only reports 'operation failed
            # due to a previous error during capture'); keep both, raise the cause
            if cap_exc is not None:
                self.capture_error = f"{type(cap_exc).__name__}: {str(cap_exc).splitlines()[0] if str(cap_exc) else ''}"
            if self.failed is None:
                self.failed = f"{et.__name__}: {str(ev).splitlines()[0] if str(ev) else ''} at {recording_error_site(tb)}"
            return False
        if cap_exc is None and getattr(self, "_beside", None) is not None:
            self.failed = f"{self._beside[1]} runs beside the round and nothing waits for it (no join)"
            raise RecordUnsupported(self.failed)
        if cap_exc is not None:
            # no exception reached the recorder but the capture is invalid: a call site swallowed the error of an illegal call
            self.failed = (f"capture invalid at capture_end with no exception from the stretch (a call site swallowed the error "
                           f"of a host read / synchronize): {type(cap_exc).__name__}: {str(cap_exc).splitlines()[0] if str(cap_exc) else ''}")
            raise RecordUnsupported(self.failed) from cap_exc
        return False

    def _join_side(self, clean: bool) -> None:
        """Order the forward stream after the side stream -- never raising (Q1 M1): a failed capture executed nothing on the side
        stream, and ``_recover`` may have REPLACED it as still capturing (a capture_end that failed in :meth:`nested` /
        :meth:`engine_ops` or a capture_begin in :meth:`_begin_seg`, not only the final one); an event record on such a stream
        raises and would hide the cause. Joined only on a clean recording whose side stream is still the device's side stream."""
        if not clean:
            return
        try:
            from flliper.srt.layers.attention.formhp_commit_graph import _TorchGraph

            if _TorchGraph._streams.get(self._dev_index) is not self._side:
                self.join_error = "side stream replaced by a capture recovery: not joined"
                return
            self._cur.wait_stream(self._side)
        except Exception as exc:  # noqa: BLE001 -- named, never masks the stretch's exception
            self.join_error = f"{type(exc).__name__}: {exc}"

    def _begin_seg(self) -> None:
        from flliper.srt.layers.attention.formhp_commit_graph import _TorchGraph

        g = torch.cuda.CUDAGraph()
        try:
            g.capture_begin(pool=self._pool, capture_error_mode="thread_local")
        except BaseException as exc:
            _TorchGraph._recover(g, self._dev_index, self._pool, "capture_begin", exc)
            if getattr(self, "_own_pool", False):
                drop_recording_pool(self._dev_index, self._pool)
            raise
        self._g = g

    def _end_seg(self, final: bool = False, failed: bool = False) -> None:
        from flliper.srt.layers.attention.formhp_commit_graph import _TorchGraph

        g, self._g = self._g, None
        try:
            g.capture_end()
        except BaseException as exc:
            _TorchGraph._recover(g, self._dev_index, self._pool, "capture_end", exc)
            if getattr(self, "_own_pool", False):
                drop_recording_pool(self._dev_index, self._pool)
            raise
        if failed:
            return
        self._seg += 1
        self.graphs.append(g)
        self.prog.add(rl.Op(rl.OP_GRAPH, a=graph_exec(g), name=f"{self.name}.seg{self._seg}", tag=min(self._seg, rl.MAX_TAGS - 1)))

    def nested(self, graph: Any, name: str, keep: Tuple[Any, ...] = (), lookup: Optional[Any] = None, switch: Optional[Any] = None) -> None:
        """A call site that would replay ``graph`` (a torch CUDAGraph, or an object with ``_g``) right now: close the segment, launch
        that graph's exec from the program, open the next segment. ``keep``: what the nested graph reads besides its own pool
        (its static inputs / outputs) -- held by the program, so an owner that drops the entry never frees an address the
        engine still launches against."""
        g = getattr(graph, "_g", graph)
        self._end_seg()
        op = rl.Op(rl.OP_GRAPH, a=graph_exec(g), name=name)
        self.prog.add(op)
        if switch is not None:
            # §15 (sampling as data, design (b)): a launch the host may switch to another variant of the same family per batch (the Op
            # OBJECT is kept: program() reuses it, a patched ``a`` reaches every copy of the op list)
            self.switches.append((op, switch))
        self.keep.append(graph)
        self.keep.extend(keep)
        if lookup is not None:
            # Q1 S5: the owner's CURRENT graph for this key; the armed round compares it with the recorded one (a recapture by
            # the owner -- new static buffers -- forces a new recording instead of launching the old exec)
            self.nested_owners.append((lookup, graph))
        self.n_nested += 1
        self._begin_seg()

    def aside(self, args: Any, name: str, keep: Tuple[Any, ...] = (), owners: Tuple[Tuple[Any, Any], ...] = ()) -> None:
        """qwen-v100-1223 (FORMHP-GDN-ASIDE): from here a graph of the round runs on a stream of its own (``args`` = formhp_round_loop.AsideC with its graphs, events and stream); what the stretch
        does next goes on beside it on the round's stream. The stretch must neither read nor write what that graph writes until :meth:`join`, and that graph must hold no tensor of a capture pool
        (the next segments' tensors may lie on it). ``owners``: (lookup, graph) as in :meth:`nested`."""
        if self._beside is not None:
            raise RecordUnsupported(f"{name}: {self._beside[1]} still runs beside the round")
        self._end_seg()
        self.prog.add(rl.aside_op(args, name=name))
        self._beside = (args, name, len(self.prog.ops))
        self.keep.extend((args, *keep))
        self.nested_owners.extend(owners)
        self.n_nested += 1
        self._begin_seg()

    def join(self) -> bool:
        """The round's stream waits for what :meth:`aside` started; nothing beside = nothing done (False). An event the stretch recorded for another stream in between (the WAR barrier's read-done)
        is recorded once more behind the wait: whoever waits for it had the states written before, and has them again."""
        if self._beside is None:
            return False
        args, name, since = self._beside
        self._end_seg()
        between = [op for op in self.prog.ops[since:] if op.kind == rl.OP_RECORD and op.name != "publish_ready"]   # (publish_ready: the new lengths' own event, nothing else rides on it)
        self.prog.add(rl.Op(rl.OP_WAIT_EVENT, a=int(args.done), name=f"{name}.join"))
        for op in {int(op.a): op for op in between}.values():
            self.prog.add(rl.Op(rl.OP_RECORD, a=op.a, flags=op.flags, name=f"{op.name}.behind"))
        self._beside = None
        self._begin_seg()
        return True

    def mark(self, name: str, *tensors: Any) -> None:
        """A named position in the recorded program (the segment ends here, the next begins): the op index ``marks[name]`` in
        ``prog.ops`` (``program()`` puts 2 staging ops per word in front) and the tensors the caller names with it (held)."""
        self._end_seg()
        self.marks[name] = len(self.prog.ops)
        self.mark_tensors[name] = tuple(tensors)
        self.keep.extend(t for t in tensors if t is not None)
        self._begin_seg()

    def engine_ops(self, *ops: rl.Op, keep: Tuple[Any, ...] = ()) -> None:
        """Per-round stream ops of the engine at this point of the stretch (event records / waits another stream needs)."""
        self._end_seg()
        for op in ops:
            self.prog.add(op)
        self.keep.extend(keep)
        self._begin_seg()

    def program(self) -> rl.Program:
        """The recorded program with the word staging in front (STAGE64 + H2D per word)."""
        if self.failed is not None:
            raise RecordUnsupported(f"recording {self.name} failed: {self.failed}")
        p = rl.Program(keep=[self.graphs, self.keep, self.words, self._word_ring, self._word_pool])
        for w in self.words:
            p.add(rl.Op(rl.OP_STAGE64, a=w.host_addr, b=w.base & 0xFFFFFFFFFFFFFFFF, flags=rl.F_RING_A | (rl.F_ROUND_VALUE if w.affine else 0),
                        ring_stride=8, user=self.ring, name=f"stage.{w.name}"))
            p.add(rl.Op(rl.OP_H2D, a=int(w.dev.data_ptr()), b=w.host_addr, n=8, flags=rl.F_RING_B, ring_stride=8, user=self.ring,
                        name=f"h2d.{w.name}"))
        for op in self.prog.ops:
            p.add(op)
        p.tags.update(self.prog.tags)
        return p

    def describe(self) -> str:
        return (f"{self.name}: {self._seg} segments, {self.n_nested} nested graphs, {len(self.words)} words "
                f"({','.join(w.name for w in self.words) or '-'})")


_IDLE_STREAMS: Dict[int, Any] = {}


def fresh_event(device: Optional[torch.device] = None, blocking: bool = False) -> Tuple[Any, int]:
    """A torch CUDA event that EXISTS (torch creates the driver event lazily at the first record) without touching a capturing
    stream: recorded once on a private idle stream (legal during a thread-local capture of another stream). Returns (event, handle)."""
    dev = device or torch.device("cuda", torch.cuda.current_device())
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    st = _IDLE_STREAMS.get(idx)
    if st is None:
        from flliper.srt.layers.attention.formhp_commit_graph import private_capture_stream

        st = _IDLE_STREAMS[idx] = private_capture_stream(dev)  # formhp-capstream-1102: the docstring's private idle stream, truly private
    ev = torch.cuda.Event(blocking=blocking)
    ev.record(st)
    h = int(ev.cuda_event)
    if not h:
        raise RecordUnsupported("torch returned a null cudaEvent_t")
    return ev, h


def graph_exec(g: Any) -> int:
    """The cudaGraphExec_t of a captured torch graph (instantiates a lazy one), as the peer loop takes it."""
    try:
        h = int(g.raw_cuda_graph_exec())
    except RuntimeError:
        g.instantiate()
        h = int(g.raw_cuda_graph_exec())
    if not h:
        raise RecordUnsupported("torch returned a null cudaGraphExec_t")
    return h


def stage_note(rec: Optional[Recorder], what: str) -> bool:
    """A call site's host bookkeeping that the recording skips: returns True (skip) while recording."""
    return rec is not None
