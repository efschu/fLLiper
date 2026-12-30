# SPDX-License-Identifier: Apache-2.0
"""formhp-cppswap-1027: the Form B swap copies on C++ lane threads (``formhp_csrc/formhp_swap_engine.cpp``) instead of Python.

Measured: the round is host-bound --
best boot bs6 48.2 ms/round (scheduler GIL wait 4 ms, swap threads 12 ms CPU per round), regression boots 57-97 ms (GIL wait
11-42 ms, swap threads 26-92 ms CPU). The swap threads built every copy of a run in Python (per expert and field a tensor view,
an index, an entry of ``torch._foreach_copy_``) and held the GIL against the scheduler thread.

Stage 1 (this module): the PLAN stays in Python (which experts, which rows, the staging chunks), the COPIES leave it. Each of the
run functions of ``formhp_swap_cascade`` -- :func:`pack_rows_multi`, :func:`pack_rows_direct_multi`, :func:`scatter_rows_multi`,
:func:`land_rows_direct_multi`, :func:`pack_fields_rows`, :func:`pack_fields_rows_direct` -- builds its whole copy list as ONE
numpy op array (a few vector operations per field, independent of the number of experts) and hands it to the engine once:

* CUDA: an event is recorded on the caller's current stream (the plan's sources were produced there), a lane thread with its own
  non-blocking stream waits for it, issues every ``cudaMemcpyAsync`` / ``cudaMemcpy2DAsync`` / pad memset and the exact-scale merge
  kernel (finite replaces, NaN keeps), records a blocking-sync done event. The caller's stream then waits for that event ON THE
  GPU (``stream_after``) -- the stream order every caller relies on (``_sync``, the next chunk, the scheduler's replay) is the
  Python path's; a call whose Python form returned with the bytes on the host (blocking copies) waits for the job instead.
* CPU tensors (CPU ranks, the tests): the CPU build of the same source, host memcpy on the same lane threads.

Bytes are the Python path's, bit for bit (test_formhp_cppswap_1027.py). Every function returns ``None`` when the engine does not
take the call (switched off, library not built / loaded yet, selftest failed, a block the typed views do not fit, a duplicate
slot in one scatter, a capturing stream) and the caller runs its Python path -- named once per reason
(``FORMHP-SWAPCPP FALLBACK python``) and, formhp-pkgh-1028, COUNTED per branch (``rejects[...]`` in the stats line; before, the
form / range / duplicate-row / field-layout branches returned ``None`` without a name).

formhp-pkgh-1028: a failed JOB no longer switches the engine off for the boot. The call re-runs on the Python path (the copies
are idempotent: every op writes its destination from a source the call does not write; the C++ side orders the failed job's
partial copies before the re-run), the engine pauses ``FLLIPER_FORMHP_SWAP_CPP_RETRY_AFTER`` calls and reopens
(``FORMHP-SWAPCPP REOPENED``); off for good only on EBROKEN (a sticky CUDA error, a setup error) or after
``FLLIPER_FORMHP_SWAP_CPP_RETRY_MAX`` failed jobs (``broken_jobs`` in the stats line).

``FLLIPER_FORMHP_SWAP_CPP_ENGINE`` (default on) switches it; 0 = the Python path everywhere (the A/B). A
library is built / loaded / self-tested on a background thread (nvcc takes seconds); until it is ready the Python path runs.

Pattern after Basalt (MIT, Basalt @31aacda2): ``src/core/peer_experts.cpp`` (refill stream + event per batch,
``apply_pending`` = cudaEventQuery at the round boundary), ``src/core/expert_cache.cpp`` (``fill_slot``: one async copy per blob).

formhp-coldstart-1029 stage 2b (ABI 5): :func:`run_moves` hands the engine a FIELD TABLE + MOVES instead of ops -- the plan (per-field slot
runs, merges across adjacent fields, copy engine for runs >= ce_min, ONE small-op launch for the small words and the exact sidecars without a
read of the destination, ONE fence, landed words after the payload, the link order) is built in C++ (``build_moves``); the job is timed on
the GPU (:data:`INFO_KEYS` ``device_ns``). :func:`landed_wait` is the in-place swap's consumer (one capturable kernel launch with a deadline);
the engine open runs its producer -> consumer selftest (``FORMHP-SWAP-LANDED selftest``).
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import itertools
import logging
import os
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-SWAPCPP"
CSRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "formhp_csrc")
ABI_VERSION = 5  # formhp-coldstart-1029 stage 2b: the MOVES form (submit_moves / job_info), SMALL, STORE_U32, timed jobs, link order; 4: COPY_SM
LANES = 6  # the last one takes the jobs that stand behind nobody (:data:`BESIDE`), and no other ones; the others one caller's stream each: on the 5090 the rounds', and one for each way between its rows and the RAM (formhp_ram_refill.OneJob)

KINDS = {
    "cuda": ("libformhp_swap_engine", "SWAP_SO", ("formhp_swap_engine.cpp", "formhp_swap_engine.h", "Makefile")),
    "cpu": ("libformhp_swap_engine_cpu", "SWAP_CPU_SO", ("formhp_swap_engine.cpp", "formhp_swap_engine.h", "Makefile")),
}

COPY, MERGE_F32, ZERO_HOST, ZERO_DEV = 0, 1, 2, 3
COPY_SM = 4  # formhp-coldstart-1029: one flat copy by the SM descriptor-table kernel (the engine issues a misaligned / small one as COPY)
SMALL, STORE_U32 = 5, 6  # formhp-coldstart-1029 stage 2b: the small-op launch (any alignment, <= SMALL_MAX bytes) / a landed word (release)
SMALL_MAX = 65536
FIELD_COPY, FIELD_F32_FINITE = 0, 1
MAX_LINKS = 8
F_STREAM, F_INLINE, F_AFTER = 1, 2, 4
F_STAGED = 8  # ds41-1227: a plan out of host memory this process did not register, through the engine's page-locked ring (:func:`staged_ring`)
F_GATE = 16  # ds41-1227: ... in pieces over two streams in turn, a copy of another stream goes in between (FORMHP-COPY-GATE; ``piece`` of :func:`submit_async`)
#: a piece of that ring
RING_PIECE = 2 << 20
#: what stands for the caller's stream where a job is ordered behind none (formhp_swap_engine.h, FORMHP_SWAP_BESIDE)
BESIDE = 1
EARG, ETICKET, ECUDA, EBROKEN, ENOCUDA = -1001, -1002, -1003, -1004, -1005
ENOTBEGUN = -1006  # v100-direkt-qwen-1228: a tied job (:func:`submit_moves_async`) that was called back, or what it waited for did not come: nothing issued, no fault of the engine's

#: FormhpSwapOp (formhp_swap_engine.h), 56 bytes
OP_DTYPE = np.dtype([("dst", "<u8"), ("src", "<u8"), ("width", "<i8"), ("height", "<i8"), ("dpitch", "<i8"), ("spitch", "<i8"),
                     ("kind", "<i4"), ("pad", "<i4")])

#: formhp-coldstart-1029 stage 2b: FormhpSwapField (56 B), FormhpSwapMove (16 B), FormhpSwapFlag (16 B) -- formhp_swap_engine.h
FIELD_DTYPE = np.dtype([("src_base", "<u8"), ("dst_base", "<u8"), ("per", "<i8"), ("src_stride", "<i8"), ("dst_stride", "<i8"),
                        ("src_slots", "<i4"), ("dst_slots", "<i4"), ("group", "<i4"), ("mode", "<i4")])
MOVE_DTYPE = np.dtype([("group", "<i4"), ("src_slot", "<i4"), ("dst_slot", "<i4"), ("pad", "<i4")])
FLAG_DTYPE = np.dtype([("dst", "<u8"), ("value", "<u4"), ("pad", "<u4")])
#: formhp_swap_job_info, in order
INFO_KEYS = ("state", "bytes", "ops", "ce", "sm_large", "small", "small_launches", "runs", "merged", "device_ns", "build_ns", "fence",
             "flags")

vp, i64, u64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64


class MoveSet(ctypes.Structure):
    """FormhpSwapMoveSet (80 B)."""

    _fields_ = [("fields", vp), ("n_fields", i64), ("moves", vp), ("n_moves", i64), ("flags", vp), ("n_flags", i64),
                ("fence_dst", u64), ("fence_src", u64), ("ce_min", i64), ("large_sm", ctypes.c_int32), ("link", ctypes.c_int32)]


class Line(ctypes.Structure):
    """FormhpSwapLine (16 B): an answer on the lane board (``formhp_bufswap_lanes.LaneBoard.line``)."""

    _fields_ = [("at", u64), ("seq", i64)]

_LOCK = threading.Lock()
_LIBS: Dict[str, Any] = {}
_ENGINES: Dict[Tuple[str, int], int] = {}
_FAILED: Dict[Any, str] = {}
_OPENING: Dict[Tuple[str, int], threading.Thread] = {}
_NAMED: set = set()
stats: Dict[str, int] = {"jobs": 0, "ops": 0, "pack": 0, "pack_direct": 0, "scatter": 0, "land_direct": 0, "fields": 0,
                         "fields_direct": 0, "fallbacks": 0, "broken_jobs": 0, "reopened": 0}
#: formhp-pkgh-1028: Python-path runs per branch (the stats line's ``rejects[...]``)
rejects: Dict[str, int] = {}
#: formhp-pkgh-1028: an engine paused after a failed job -> calls left until it reopens
_COOL: Dict[Tuple[str, int], int] = {}
_JOBFAILS: Dict[Tuple[str, int], int] = {}
_LAST_KEY: list = [None]
#: formhp-coldstart-1029: per engine key (landed selftest ok, why)
_LANDED: Dict[Tuple[str, int], Tuple[bool, str]] = {}
#: ds41-1227: per engine key the ring's memory (it lives as long as the engine); None = there is none (named once)
_RINGS: Dict[Tuple[str, int], Optional[torch.Tensor]] = {}
#: every buffer an engine has been handed for its ring. Two threads may ask for the first ring at once and hand it one each; it goes on through the first and says yes to both, so neither may be let go here
_RING_BUFS: List[torch.Tensor] = []
#: engines that are off for this boot (:func:`_job_failed`). A lane may still be at a job it took before: whoever hands that job's buffer on asks here, or the lane writes into what is somebody else's by then
_GONE: Dict[Tuple[str, int], int] = {}


def enabled() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_SWAP_CPP_ENGINE.get())
    except Exception:  # noqa: BLE001 -- a stub env (tests): on
        return True


def _retry_cfg() -> Tuple[int, int]:
    """(calls an engine pauses after a failed job, failed jobs before it stays off) -- formhp-pkgh-1028."""
    try:
        from flliper.srt.environ import envs

        return int(envs.FLLIPER_FORMHP_SWAP_CPP_RETRY_AFTER.get()), int(envs.FLLIPER_FORMHP_SWAP_CPP_RETRY_MAX.get())
    except Exception:  # noqa: BLE001 -- a stub env (tests): the defaults
        return 256, 16


def fallback(reason: str) -> None:
    """Name a reason the Python path runs instead (once per reason)."""
    stats["fallbacks"] += 1
    if reason not in _NAMED:
        _NAMED.add(reason)
        logger.warning("%s FALLBACK python: %s (these swap copies run the Python path; FLLIPER_FORMHP_SWAP_CPP_ENGINE=0 switches "
                       "the C++ engine off entirely)", MARK, reason)
    _stats_tick()


def reject(branch: str, reason: Optional[str]) -> None:
    """formhp-pkgh-1028: the Python path runs for this call -- counted under ``branch`` (the stats line's ``rejects[...]``) and,
    with a ``reason``, named once (``FORMHP-SWAPCPP FALLBACK python``); ``reason=None`` = counted only (not ready yet, paused,
    off after a failure that was named when it happened)."""
    rejects[branch] = rejects.get(branch, 0) + 1
    if reason is None:
        stats["fallbacks"] += 1
        _stats_tick()
    else:
        fallback(reason)


def _stats_tick() -> None:
    """A line now and then. It never raises: it is asked behind a job the engine has taken, in front of the return that tells the caller its number."""
    try:
        calls = stats["jobs"] + stats["fallbacks"]
        if calls in _LOG_AT or calls % 16384 == 0:
            _stats_line(_LAST_KEY[0])
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.debug("%s stats line: %s: %s", MARK, type(exc).__name__, exc)


def _stats_line(key: Optional[Tuple[str, int]]) -> None:
    """One line: the jobs, the engine's own counters, the Python-path runs per branch, the failed jobs (formhp-pkgh-1028)."""
    es = (engine_stats(key) if key is not None else None) or {}
    rj = " ".join(f"{k}={v}" for k, v in sorted(rejects.items())) or "none"
    eng = "-" if key is None else f"{key[0]}{'' if key[0] == 'cpu' else f':{key[1]}'}"
    logger.info("%s jobs=%d ops=%d (%s) engine[%s]: jobs=%s inline=%s bytes=%.1f MB issue=%.1f ms failures=%s job_failures=%s "
                "fallbacks=%d broken_jobs=%d reopened=%d paused=%d off=%d rejects[%s]",
                MARK, stats["jobs"], stats["ops"],
                " ".join(f"{k}={stats.get(k, 0)}" for k in ("pack", "pack_direct", "scatter", "land_direct", "fields",
                                                             "fields_direct")),
                eng, es.get("jobs"), es.get("inline"), (es.get("bytes") or 0) / 1e6, (es.get("issue_ns") or 0) / 1e6,
                es.get("failures"), es.get("job_failures"), stats["fallbacks"], stats["broken_jobs"], stats["reopened"],
                len(_COOL), len(_FAILED), rj)


# ---------------------------------------------------------------------------------------------------------------------------
# build + load + open (background)
# ---------------------------------------------------------------------------------------------------------------------------
def _tag(kind: str) -> str:
    h = hashlib.sha256()
    for n in KINDS[kind][2]:
        with open(os.path.join(CSRC_DIR, n), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def build_library(kind: str, force: bool = False, profile: Any = None) -> str:
    """Build the ``kind`` library through the Makefile into the shared cache dir (formhp_pfcpp's), once per source hash.
    LA12B5i5 (boot LA12B5i4, D log TP3 + TP4: ``FORMHP-SWAPCPP FALLBACK python ... small-op kernel launch: no kernel image is available for the device``): the CUDA library is
    built FOR THIS PROCESS'S CARD like formhp_pfcpp's -- the card profile's nvcc + gencode (``CardProfile.make_args``; the V100: CUDA 12.8 + compute_70, never the host's CUDA 13 that has no sm_70)
    and cached under ``_<profile>`` in the name; a profile with the Makefile's defaults (sm86 / sm120) adds nothing and keeps the file name (byte for byte as before)."""
    from flliper.srt.layers.moe.formhp_pfcpp import _build_profile, _cache_dir

    stem, var, _src = KINDS[kind]
    out_dir = _cache_dir()
    prof = (profile if profile is not None else _build_profile()) if kind == "cuda" else None
    extra = list(prof.make_args()) if prof is not None else []
    suffix = prof.cache_suffix() if prof is not None else ""
    so = os.path.join(out_dir, f"{stem}_{_tag(kind)}{suffix}.so")
    if os.path.exists(so) and not force:
        return so
    with open(os.path.join(out_dir, ".build.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if os.path.exists(so) and not force:
            return so
        if shutil.which("make") is None:
            raise RuntimeError("make not found")
        args = ["make", "-C", CSRC_DIR]
        if kind == "cuda":
            nvcc = os.environ.get("NVCC") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc")
                                              else shutil.which("nvcc"))
            if nvcc is None:
                raise RuntimeError("nvcc not found")
            args.append(f"NVCC={nvcc}")
        args += extra   # the card profile's NVCC= / ARCH= (the later NVCC= wins in make)
        tmp = f"{so}.{os.getpid()}.tmp"
        args += [f"{var}={tmp}", tmp]
        r = subprocess.run(args, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"build failed ({' '.join(args)}): {(r.stdout + r.stderr)[-1500:]}")
        os.replace(tmp, so)
    return so


def _load_lib(kind: str) -> Any:
    with _LOCK:
        L = _LIBS.get(kind)
    if L is not None:
        return L
    path = build_library(kind)
    L = ctypes.CDLL(path)  # CDLL: every call releases the GIL
    L.formhp_swap_abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
    L.formhp_swap_abi.restype = ctypes.c_int
    buf = (u64 * 5)()
    n = L.formhp_swap_abi(buf, 5)
    want = (ABI_VERSION, OP_DTYPE.itemsize, OP_DTYPE.fields["kind"][1], 1 if kind == "cuda" else 0, 8)
    if n != 5 or tuple(buf) != want:
        raise RuntimeError(f"ABI drift: library {tuple(buf)} python {want}")
    L.formhp_swap_open.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    L.formhp_swap_open.restype = vp
    L.formhp_swap_selftest.argtypes = [vp, ctypes.c_char_p, ctypes.c_int]
    L.formhp_swap_selftest.restype = ctypes.c_int
    L.formhp_swap_submit.argtypes = [vp, vp, i64, u64, ctypes.c_int, ctypes.POINTER(i64)]
    L.formhp_swap_submit.restype = ctypes.c_int
    L.formhp_swap_ring.argtypes = [vp, u64, i64, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    L.formhp_swap_ring.restype = ctypes.c_int
    L.formhp_swap_gate.argtypes = [vp, i64]
    L.formhp_swap_gate.restype = ctypes.c_int
    for name in ("formhp_swap_query", "formhp_swap_release"):
        getattr(L, name).argtypes = [vp, i64]
        getattr(L, name).restype = ctypes.c_int
    L.formhp_swap_wait.argtypes = [vp, i64, i64]
    L.formhp_swap_wait.restype = ctypes.c_int
    if hasattr(L, "formhp_swap_wait_spin"):  # formhp-hybwait-1028 (absent in a library built before it: the plain wait)
        L.formhp_swap_wait_spin.argtypes = [vp, i64, i64, i64, vp]
        L.formhp_swap_wait_spin.restype = ctypes.c_int
    if hasattr(L, "formhp_swap_spin"):  # hybwait-1028 review #1: the pure spin (never blocks; the park is formhp_swap_wait)
        L.formhp_swap_spin.argtypes = [vp, i64, i64, vp]
        L.formhp_swap_spin.restype = ctypes.c_int
    L.formhp_swap_stream_after.argtypes = [vp, i64, u64]
    L.formhp_swap_stream_after.restype = ctypes.c_int
    L.formhp_swap_error.argtypes = [vp, i64, ctypes.c_char_p, ctypes.c_int]
    L.formhp_swap_error.restype = ctypes.c_int
    L.formhp_swap_stats.argtypes = [vp, ctypes.POINTER(i64), ctypes.c_int]
    L.formhp_swap_stats.restype = ctypes.c_int
    L.formhp_swap_close.argtypes = [vp]
    L.formhp_swap_close.restype = None
    L.formhp_swap_inject_fail.argtypes = [vp, ctypes.c_int, ctypes.c_int]
    L.formhp_swap_inject_fail.restype = ctypes.c_int
    # formhp-coldstart-1029 stage 2b (ABI 5: always present)
    L.formhp_swap_submit_moves.argtypes = [vp, ctypes.POINTER(MoveSet), u64, ctypes.c_int, ctypes.POINTER(i64)]
    L.formhp_swap_submit_moves.restype = ctypes.c_int
    L.formhp_swap_submit_moves_tied.argtypes = [vp, ctypes.POINTER(MoveSet), ctypes.POINTER(Line), i64, ctypes.POINTER(Line), i64, u64, ctypes.c_int, ctypes.POINTER(i64)]
    L.formhp_swap_submit_moves_tied.restype = ctypes.c_int
    L.formhp_swap_lane.argtypes = [vp, u64]
    L.formhp_swap_lane.restype = ctypes.c_int
    L.formhp_swap_call_back.argtypes = [vp, i64]
    L.formhp_swap_call_back.restype = ctypes.c_int
    L.formhp_swap_job_info.argtypes = [vp, i64, ctypes.POINTER(i64), ctypes.c_int]
    L.formhp_swap_job_info.restype = ctypes.c_int
    L.formhp_swap_landed_wait_launch.argtypes = [u64, u64, ctypes.c_uint32, i64, u64]
    L.formhp_swap_landed_wait_launch.restype = ctypes.c_int
    L.formhp_swap_landed_selftest.argtypes = [vp, ctypes.c_char_p, ctypes.c_int]
    L.formhp_swap_landed_selftest.restype = ctypes.c_int
    with _LOCK:
        _LIBS.setdefault(kind, L)
        L = _LIBS[kind]
    return L


def _open(key: Tuple[str, int]) -> None:
    """Background: build / load the library, open the engine (its lane threads are created HERE and inherit this thread's
    placement: the swap staging's background cpus, never a CPU-tier cpu), run its selftest. -> ``_ENGINES`` or ``_FAILED``."""
    kind, dev = key
    try:
        try:
            from flliper.srt.formhp_bg_pin import pin_background_thread

            pin_background_thread("formhp-swapcpp")
        except Exception:  # noqa: BLE001 -- placement is an optimisation
            pass
        if kind == "cuda":
            torch.cuda.set_device(dev)
        L = _load_lib(kind)
        err = ctypes.create_string_buffer(1024)
        h = L.formhp_swap_open(int(dev), LANES, err, 1024)
        if not h:
            raise RuntimeError(f"open failed: {err.value.decode(errors='replace')}")
        if L.formhp_swap_selftest(h, err, 1024) != 1:
            L.formhp_swap_close(h)
            raise RuntimeError(f"selftest failed: {err.value.decode(errors='replace')}")
        # formhp-coldstart-1029 stage 2b: the landed words' producer -> consumer check on this card (a moves job writes a payload and then the
        # word, a wait kernel on another stream spins for it and copies the payload out: never stale). Its failure keeps the engine (the moves
        # path is in the selftest above) but refuses the landed words (landed_ok)
        ok = L.formhp_swap_landed_selftest(h, err, 1024) == 1
        _LANDED[key] = (ok, "" if ok else err.value.decode(errors="replace"))
        if ok:
            logger.info("FORMHP-SWAP-LANDED selftest ok on %s%s: a moves job's landed word is seen only after its payload (STORE_U32 release "
                        "-> the wait kernel's acquire on another stream, %s)", kind, "" if kind == "cpu" else f":{dev}",
                        "copy engine + small-op kernel" if kind == "cuda" else "CPU build: memcpy + release store")
        else:
            logger.error("FORMHP-SWAP-LANDED selftest FAILED on %s%s: %s -- no landed words (in-place producer refused), the moves path stays",
                         kind, "" if kind == "cpu" else f":{dev}", _LANDED[key][1])
    except Exception as exc:  # noqa: BLE001 -- named, the Python path runs
        why = f"{type(exc).__name__}: {exc}"[:600]
        with _LOCK:
            _FAILED[key] = why
            _OPENING.pop(key, None)
        fallback(f"the {kind} swap engine{'' if kind == 'cpu' else f' on cuda:{dev}'} is unavailable ({why})")
        return
    with _LOCK:
        _ENGINES[key] = int(h)
        _OPENING.pop(key, None)
    logger.info("%s on: build=%s device=%s lanes=%d selftest ok (the swap run copies are ONE plan per call on C++ lane threads with "
                "their own streams; FLLIPER_FORMHP_SWAP_CPP_ENGINE=0 = the Python path)", MARK, kind, dev, LANES)


def prepare(devices: Sequence[Any] = (), wait: bool = False) -> None:
    """Open the engines for ``devices`` (``torch.device`` / ``"cpu"``) WITHOUT stalling the caller: a background thread builds /
    loads / self-tests; the Python path runs until it is done. ``wait`` = block until done (tests, tools)."""
    if not enabled():
        return
    for d in devices:
        d = torch.device(d)
        if d.type == "cuda" and not torch.cuda.is_available():
            continue
        key = ("cuda", int(d.index if d.index is not None else torch.cuda.current_device())) if d.type == "cuda" else ("cpu", -1)
        th = _start(key)
        if wait and th is not None:
            th.join()


def _start(key: Tuple[str, int]) -> Optional[threading.Thread]:
    with _LOCK:
        if key in _ENGINES or key in _FAILED:
            return None
        th = _OPENING.get(key)
        if th is not None:
            return th
        th = threading.Thread(target=_open, args=(key,), name=f"formhp-swapcpp-open-{key[0]}{key[1]}", daemon=True)
        _OPENING[key] = th
    logger.info("%s opening the %s engine%s in the background (the Python path runs until it is ready)", MARK, key[0],
                "" if key[0] == "cpu" else f" on cuda:{key[1]}")
    th.start()
    return th


def _engine(key: Tuple[str, int]) -> Optional[int]:
    """The engine of ``key`` when it takes this call; None = the Python path runs (counted: not ready / paused / off)."""
    h = _ENGINES.get(key)
    if h is not None:
        if key in _COOL and not _cool_tick(key):
            reject("paused", None)
            return None
        return h
    if key not in _FAILED:
        _start(key)
        reject("not_ready", None)
    else:
        reject("engine_off", None)
    return None


def _cool_tick(key: Tuple[str, int]) -> bool:
    """formhp-pkgh-1028: one call of a paused engine -- False while it pauses, True on the call that reopens it."""
    with _LOCK:
        left = _COOL.get(key)
        if left is None:
            return True
        if left > 1:
            _COOL[key] = left - 1
            return False
        del _COOL[key]
        stats["reopened"] += 1
        n = _JOBFAILS.get(key, 0)
    logger.warning("%s REOPENED %s%s: the engine takes the calls again after its pause (failed jobs so far %d, reopened %d)",
                   MARK, key[0], "" if key[0] == "cpu" else f":{key[1]}", n, stats["reopened"])
    return True


def _job_failed(key: Tuple[str, int], what: str, code: int, why: str) -> None:
    """formhp-pkgh-1028: a job the engine took failed (or the plan's submit failed on the engine's side). Off for good on
    EBROKEN / an engine that reports itself broken (a sticky CUDA error) / RETRY_MAX failed jobs / retries switched off; else
    the engine pauses RETRY_AFTER calls. The caller re-runs the call on the Python path either way. One line per failed job
    (bounded by RETRY_MAX + 1: no flood)."""
    after, mx = _retry_cfg()
    es = engine_stats(key) or {}
    with _LOCK:
        stats["broken_jobs"] += 1
        n = _JOBFAILS[key] = _JOBFAILS.get(key, 0) + 1
        broken = code == EBROKEN or es.get("broken") == 1
        permanent = broken or after <= 0 or mx <= 0 or n > mx
        if permanent:
            gone = _ENGINES.pop(key, None)
            if gone is not None:
                _GONE[key] = gone                  # (takes no job any more; the ones it has are still waited for)
            _COOL.pop(key, None)
            _FAILED[key] = why or f"code {code}"
        else:
            _COOL[key] = after
    dev = "" if key[0] == "cpu" else f":{key[1]}"
    if permanent:
        cause = ("the engine is broken (a sticky CUDA error / setup error)" if broken else
                 f"{n} failed jobs > FLLIPER_FORMHP_SWAP_CPP_RETRY_MAX={mx}" if n > mx else "retries switched off")
        logger.warning("%s JOB FAILED %s on %s%s (code %d): %s -- OFF for this boot: %s; every swap copy runs the Python path "
                       "(broken_jobs=%d)", MARK, what, key[0], dev, code, why, cause, stats["broken_jobs"])
    else:
        logger.warning("%s JOB FAILED %s on %s%s (code %d): %s -- this call re-runs on the Python path; the engine pauses %d calls "
                       "and reopens (failed job %d of at most %d before it stays off; broken_jobs=%d)", MARK, what, key[0], dev,
                       code, why, after, n, mx, stats["broken_jobs"])


def reset_for_tests() -> None:
    """Close every engine and forget the failures (tests only)."""
    with _LOCK:
        engines = {**_GONE, **_ENGINES}
        _ENGINES.clear()
        _GONE.clear()
        _FAILED.clear()
        _NAMED.clear()
        _COOL.clear()
        _JOBFAILS.clear()
        rejects.clear()
        _LANDED.clear()
    for (kind, _d), h in engines.items():
        L = _LIBS.get(kind)
        if L is not None:
            L.formhp_swap_close(h)
    _RINGS.clear()
    _RING_BUFS.clear()


def engine_stats(key: Tuple[str, int] = ("cpu", -1)) -> Optional[Dict[str, int]]:
    h = _ENGINES.get(key)
    L = _LIBS.get(key[0])
    if h is None or L is None:
        return None
    out = (i64 * 9)()
    n = L.formhp_swap_stats(h, out, 9)
    return dict(zip(("jobs", "ops", "bytes", "issue_ns", "failures", "lanes", "broken", "inline", "job_failures"),
                    list(out)[:max(n, 0)]))


# ---------------------------------------------------------------------------------------------------------------------------
# one job
# ---------------------------------------------------------------------------------------------------------------------------
_LOG_AT = {1, 1024}


def _gated(L: Any, h: Any, piece: int) -> int:
    """The flag of a plan that goes out in pieces of ``piece`` bytes (0 = in one go)."""
    return F_GATE if piece > 0 and L.formhp_swap_gate(h, max(4096, int(piece))) == 1 else 0


def gate_counts(dev: torch.device) -> Tuple[int, int]:
    """(plans that went out in pieces, seams between them) of ``dev``'s engine since it was opened."""
    key = ("cuda", int(dev.index if dev.index is not None else torch.cuda.current_device())) if dev.type == "cuda" else ("cpu", -1)
    h, L = _ENGINES.get(key), _LIBS.get(key[0])
    out = (i64 * 11)()
    if h is None or L is None or L.formhp_swap_stats(h, out, 11) != 11:
        return 0, 0
    return int(out[9]), int(out[10])


def _run(key: Tuple[str, int], ops: np.ndarray, dev: Optional[torch.device], blocking: bool, what: str) -> bool:
    """Hand ``ops`` to the engine once; the caller's stream (CUDA) continues after the job (``blocking``: the caller thread waits
    for it -- the GIL is released, the thread sleeps). False = not taken (named / counted) and the caller runs its Python path.
    formhp-pkgh-1028: a job that fails AFTER the hand-over also returns False (before: raised and switched the engine off for the
    boot): the engine orders the failed job's partial copies before the caller's re-run (wait / stream_after on its done event),
    and the re-run writes every byte again from the same sources (:func:`_job_failed` decides pause or off)."""
    _LAST_KEY[0] = key
    h = _engine(key)
    L = _LIBS.get(key[0])
    if h is None or L is None:
        return False
    ops = np.ascontiguousarray(ops, dtype=OP_DTYPE)
    stream = 0
    flags = 0
    if key[0] == "cuda":
        stream = int(torch.cuda.current_stream(dev).cuda_stream)
        flags = F_STREAM
        if threading.current_thread() is threading.main_thread():
            # the host's scheduler thread (its commit landings): issued on THIS thread in C++ (GIL released) -- no wait for a lane
            # thread to be scheduled on the background cpus on the critical path
            flags |= F_INLINE
    # formhp-engstage2-1028: a non-blocking CUDA job is ONE ctypes call -- submit issues it, orders the caller stream after it
    # and releases the ticket (before: submit, stream_after, release = three GIL hand-overs per job)
    fold = key[0] == "cuda" and not blocking and _fold_on()
    if fold:
        flags |= F_AFTER
    t = i64(0)
    rc = L.formhp_swap_submit(h, ops.ctypes.data, int(ops.shape[0]), stream, flags, ctypes.byref(t))
    if fold and rc != 1 and t.value != 0:  # failed after the hand-over: the ticket names the job (error text, then released)
        buf = ctypes.create_string_buffer(512)
        L.formhp_swap_error(h, t.value, buf, 512)
        L.formhp_swap_release(h, t.value)
        _job_failed(key, what, rc, buf.value.decode(errors="replace"))
        reject("job_failed", None)
        return False
    if fold and rc == 1:
        stats["folded"] = stats.get("folded", 0) + 1
        stats["jobs"] += 1
        stats["ops"] += int(ops.shape[0])
        stats[what] = stats.get(what, 0) + 1
        _stats_tick()
        return True
    if rc != 1:
        buf = ctypes.create_string_buffer(512)
        L.formhp_swap_error(h, 0, buf, 512)
        txt = buf.value.decode(errors="replace")
        if rc in (EBROKEN, ECUDA):  # the engine's side failed (EBROKEN: for good; ECUDA: an event of this job)
            _job_failed(key, what, rc, txt)
            reject("job_failed", None)
        else:  # the plan itself (EARG / ENOCUDA): nothing was queued, the engine is fine
            reject("plan_refused", f"{what}: the engine refused the plan (code {rc}{': ' + txt if txt else ''})")
        return False
    failed = None
    try:
        if key[0] == "cpu" or blocking:
            r = _wait_job(L, h, t.value, key[0] == "cuda")
            if r == 1 and key[0] == "cuda":
                r = L.formhp_swap_stream_after(h, t.value, stream)  # completed: a no-op wait, keeps the record honest
        else:
            r = L.formhp_swap_stream_after(h, t.value, stream)
        if r != 1:
            buf = ctypes.create_string_buffer(512)
            L.formhp_swap_error(h, t.value, buf, 512)
            failed = (r, buf.value.decode(errors="replace"))
    finally:
        L.formhp_swap_release(h, t.value)
    if failed is not None:
        _job_failed(key, what, failed[0], failed[1])
        reject("job_failed", None)
        return False
    stats["jobs"] += 1
    stats["ops"] += int(ops.shape[0])
    stats[what] = stats.get(what, 0) + 1
    _stats_tick()
    return True


def _fold_on() -> bool:
    """``FLLIPER_FORMHP_SWAP_ENGINE_FOLD`` (default on): a non-blocking job's stream_after + release ride in its submit
    (formhp-engstage2-1028)."""
    return os.environ.get("FLLIPER_FORMHP_SWAP_ENGINE_FOLD", "1").strip().lower() not in ("0", "false", "no", "off")


def _wait_job(L: Any, h: Any, ticket: int, cuda: bool) -> int:
    """formhp-hybwait-1028: the job's wait spin-then-block, the two halves split (review #1: the spinner slot is the
    spin's only) -- ``formhp_swap_spin`` polls the done event for the budget of site ``swap_engine`` (formhp_blocking_sync:
    EWMA of these waits, capped, shrunk under CPU load) and never blocks; the slot goes back; still running (or failed)
    -> ``formhp_swap_wait`` parks on the blocking-sync event and handles every failure exactly as before. A library
    without the entry point, the CPU engine or the switch off (``FLLIPER_FORMHP_HYBWAIT=0``): ``formhp_swap_wait``."""
    spin = getattr(L, "formhp_swap_spin", None) if cuda else None
    if spin is None:
        return L.formhp_swap_wait(h, ticket, 0)
    from flliper.srt import formhp_blocking_sync as _bs

    t0 = time.perf_counter_ns()
    budget = _bs.begin_spin("swap_engine")
    hit = False
    try:
        if budget > 0:
            hit = spin(h, ticket, int(budget), None) == 1
    finally:
        _bs.release_spin(budget)
    try:
        return 1 if hit else L.formhp_swap_wait(h, ticket, 0)
    finally:
        _bs.end_spin("swap_engine", budget, time.perf_counter_ns() - t0, hit)


# ---------------------------------------------------------------------------------------------------------------------------
# the plans (bit-identical to the Python run functions in formhp_swap_cascade)
# ---------------------------------------------------------------------------------------------------------------------------
_SIDES = ("gs13_f32", "gs2_f32")


def _route(block_dev: torch.device, rows: torch.Tensor, what: str) -> Optional[Tuple[str, int]]:
    """The engine of a call: every tensor on the CPU -> the CPU build; the blocks on ONE card and the rows on it or in host memory
    -> that card's engine. A capturing stream or any other mix -> None (Python path)."""
    if block_dev.type == "cpu" and rows.device.type == "cpu":
        return ("cpu", -1)
    if block_dev.type == "cuda" and (rows.device.type == "cpu" or rows.device == block_dev):
        if torch.cuda.is_current_stream_capturing():
            reject("capturing", f"{what}: a capturing stream")
            return None
        return ("cuda", int(block_dev.index if block_dev.index is not None else torch.cuda.current_device()))
    reject("route_mix", f"{what}: blocks and rows on a device mix the engine does not take (CPU blocks + card rows, or rows on "
                        f"another card)")
    return None


def _rows_ok(codec: Any, rows: torch.Tensor, base: int, what: str = "") -> bool:
    ok = (rows.dtype == torch.uint8 and rows.dim() == 2 and int(rows.stride(1)) == 1
          and base + codec.exact_off + 8 <= int(rows.shape[1])
          and all(base + a + nb <= int(rows.shape[1]) for a, nb in codec.offsets.values()))
    if not ok and what:
        reject("rows_form", f"{what}: the rows are not uint8 [n, row] with unit stride wide enough for the codec at this base")
    return ok


def _items(codec: Any, items: Sequence[Tuple[Any, int, int]], rows: torch.Tensor, check_dtype: bool, what: str):
    """``(block, addr, row)`` items -> (blocks, block index [n], addr [n], row [n], device) as int64 arrays, or None when a block
    does not take the typed per-expert views / its sidecars are not float32 ``[E]`` / ``[E, 1]`` / an index is out of range (the
    Python path then runs: its legacy byte path, or the error it raises). ``check_dtype`` = the pack's rule (a field dtype other
    than the codec's raises)."""
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    blocks: list = []
    pos: Dict[int, int] = {}
    bi: list = []
    aa: list = []
    jj: list = []
    for block, a, j in items:
        p = pos.get(id(block))
        if p is None:
            if not (sc._fields_fit(codec, block, check_dtype=check_dtype) and sc._sides_fit(block)):
                reject("items_fit", f"{what}: a block does not take the typed per-expert views or its sidecars are not float32 "
                                    f"[E] / [E, 1] (the Python path: its legacy byte path or its error)")
                return None
            p = pos[id(block)] = len(blocks)
            blocks.append(block)
        bi.append(p)
        aa.append(a)
        jj.append(j)
    dev = getattr(blocks[0], "w13").device
    lim = []
    for b in blocks:
        n_e = None
        for f in sc.MARLIN_FIELDS + _SIDES:
            t = getattr(b, f, None)
            if t is None:
                continue
            if t.device != dev:
                reject("items_device", f"{what}: the block's tensors are on more than one device")
                return None
            n_e = int(t.shape[0]) if n_e is None else min(n_e, int(t.shape[0]))
        lim.append(n_e)
    bi_a = np.asarray(bi, dtype=np.int64)
    a_a = np.asarray(aa, dtype=np.int64)
    j_a = np.asarray(jj, dtype=np.int64)
    if (a_a < 0).any() or (a_a >= np.asarray(lim, dtype=np.int64)[bi_a]).any():
        reject("items_slot_range", f"{what}: a slot index outside its block (the Python path raises its error)")
        return None
    if (j_a < 0).any() or (j_a >= int(rows.shape[0])).any():
        reject("items_row_range", f"{what}: a row index outside the rows (the Python path raises its error)")
        return None
    return blocks, bi_a, a_a, j_a, dev


def _field_ptrs(blocks: list, f: str) -> np.ndarray:
    return np.asarray([getattr(b, f).data_ptr() for b in blocks], dtype=np.uint64)


def _field_pitches(blocks: list, f: str, nb: int) -> np.ndarray:
    """formhp-ggufpad-1031: per block the slot step of field ``f`` in bytes -- ``nb`` (the codec's slot bytes) for a contiguous arena,
    the larger step of a guarded GGUF stack (zeroed guard rows behind every slot) -- read off the tensor (``_slot_pitch``)."""
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    out = []
    for b in blocks:
        pt = sc._slot_pitch(getattr(b, f))
        out.append(int(nb) if pt is None else int(pt))
    return np.asarray(out, dtype=np.uint64)


def _side_ptrs(blocks: list, name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """per block: sidecar data pointer, element stride in bytes, present (``_side_elem``: ``[E]`` / ``[E, 1]`` float32)."""
    ptr, stride, has = [], [], []
    for b in blocks:
        s = getattr(b, name, None)
        if s is None:
            ptr.append(0)
            stride.append(0)
            has.append(False)
        else:
            ptr.append(s.data_ptr())
            stride.append(int(s.stride(0)) * 4)
            has.append(True)
    return np.asarray(ptr, dtype=np.uint64), np.asarray(stride, dtype=np.uint64), np.asarray(has, dtype=bool)


def _new_ops(n: int) -> np.ndarray:
    ops = np.zeros(n, dtype=OP_DTYPE)
    ops["height"] = 1
    return ops


def _field_ops(codec: Any, blocks: list, bi: np.ndarray, a: np.ndarray, j: np.ndarray, rows: torch.Tensor, base: int,
               to_rows: bool) -> np.ndarray:
    """The 6 Marlin field copies of every item (field-major): slot ``a`` of the block <-> row ``j`` of ``rows``."""
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    n = int(a.shape[0])
    rptr = np.uint64(rows.data_ptr())
    rs = np.uint64(int(rows.stride(0)))
    fl = codec.fields  # formhp-expfmt-1030: the codec's (the expert format's) fields, 4 or 6
    ops = _new_ops(n * len(fl))
    ju = j.astype(np.uint64)
    au = a.astype(np.uint64)
    for i, f in enumerate(fl):
        off, nb = codec.offsets[f]
        slot = _field_ptrs(blocks, f)[bi] + au * _field_pitches(blocks, f, nb)[bi]
        row = rptr + ju * rs + np.uint64(base + off)
        sl = slice(i * n, (i + 1) * n)
        ops["dst"][sl] = row if to_rows else slot
        ops["src"][sl] = slot if to_rows else row
        ops["width"][sl] = nb
    return ops


def _pad_ops(codec: Any, rows: torch.Tensor, base: int, kind: int) -> np.ndarray:
    """``_zero_pads``: the bytes of EVERY row of ``rows`` no field / exact scale covers, as one 2-D zero per gap."""
    spans = sorted(list(codec.offsets.values()) + [(codec.exact_off, 8)])
    gaps = []
    cur = 0
    for a, nb in spans:
        if a > cur:
            gaps.append((cur, a - cur))
        cur = max(cur, a + nb)
    if int(rows.shape[1]) > base + cur:
        gaps.append((cur, int(rows.shape[1]) - base - cur))
    ops = _new_ops(len(gaps))
    rptr = rows.data_ptr()
    for i, (a, nb) in enumerate(gaps):
        ops[i]["dst"] = rptr + base + a
        ops[i]["width"] = nb
        ops[i]["height"] = int(rows.shape[0])
        ops[i]["dpitch"] = int(rows.stride(0))
        ops[i]["kind"] = kind
    return ops[ops["height"] > 0]


def pack_rows(codec: Any, items: Sequence[Tuple[Any, int, int]], rows: torch.Tensor, base: int, direct: bool) -> Optional[bool]:
    """= ``pack_rows_multi`` (``direct=False``) / ``pack_rows_direct_multi`` (``direct=True``: + ``_zero_pads``). None = Python."""
    what = "pack_direct" if direct else "pack"
    if not items or not enabled() or not _rows_ok(codec, rows, base, what):
        return None
    got = _items(codec, items, rows, True, what)
    if got is None:
        return None
    dev = got[4]
    key = _route(dev, rows, what)
    if key is None:
        return None
    ops = plan_pack(codec, got, rows, base, direct, key)
    if ops is None:
        return None
    # pack_rows_multi copies with non_blocking=False: host rows hold the bytes when it returns
    return _run(key, ops, dev, blocking=(not direct and rows.device.type == "cpu"), what=what) or None


def plan_pack(codec: Any, got: Tuple, rows: torch.Tensor, base: int, direct: bool, key: Tuple[str, int]) -> Optional[np.ndarray]:
    """The pack's ops (``got`` = :func:`_items`). For the CUDA engine with HOST rows the NaN words of blocks without sidecar are
    written into the rows HERE (see below) and not planned."""
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    blocks, bi, a, j, _dev = got
    parts = [_field_ops(codec, blocks, bi, a, j, rows, base, to_rows=True)]
    nan_t = sc._nan1(rows.device)
    nan_ptr = np.uint64(nan_t.data_ptr())
    rptr = np.uint64(rows.data_ptr())
    rs = np.uint64(int(rows.stride(0)))
    ju, au = j.astype(np.uint64), a.astype(np.uint64)
    host_nan = key[0] == "cuda" and rows.device.type == "cpu"
    sides = [_side_ptrs(blocks, name) for name in _SIDES]
    if host_nan and not all(s[2][bi].all() for s in sides):
        # a block without sidecar into HOST rows: the NaN word is written here, now (the Python path's CPU->CPU copy_ is an
        # immediate memcpy too) -- an H2H cudaMemcpyAsync would wait for the lane stream. Only with every row named once (the
        # Python path's item order decides a row named twice).
        if np.unique(j).shape[0] != j.shape[0]:
            reject("pack_dup_rows", "pack: a row named twice with a sidecar-less block into host rows (the Python path's item "
                                    "order decides it)")
            return None
        rn = rows.numpy()
        nan4 = nan_t.numpy().view(np.uint8)
        for c, (_sp, _sst, has) in enumerate(sides):
            miss = ~has[bi]
            if miss.any():
                o = base + codec.exact_off + 4 * c
                rn[j[miss], o:o + 4] = nan4
    for c, (sp, sst, has) in enumerate(sides):
        m = has[bi] if host_nan else np.ones(int(a.shape[0]), dtype=bool)
        if not m.any():
            continue
        ex = _new_ops(int(m.sum()))
        ex["dst"] = rptr + ju[m] * rs + np.uint64(base + codec.exact_off + 4 * c)
        ex["src"] = np.where(has[bi[m]], sp[bi[m]] + au[m] * sst[bi[m]], nan_ptr)
        ex["width"] = 4
        parts.append(ex)
    if direct:
        parts.append(_pad_ops(codec, rows, base, ZERO_HOST if rows.device.type == "cpu" else ZERO_DEV))
    return np.concatenate(parts)


def scatter_rows(codec: Any, items: Sequence[Tuple[Any, int, int]], rows: torch.Tensor, base: int) -> Optional[bool]:
    """= ``scatter_rows_multi``: rows (on the blocks' card) -> slots in place; a finite exact scale replaces the sidecar value, a
    NaN keeps it (merge kernel). A slot named twice in one call -> None (the Python path reads every old value first)."""
    what = "scatter"
    if not items or not enabled() or not _rows_ok(codec, rows, base, what):
        return None
    got = _items(codec, items, rows, False, what)
    if got is None:
        return None
    blocks, bi, a, j, dev = got
    if rows.device != dev:
        reject("scatter_rows_device", "scatter: the rows are not on the blocks' device")
        return None
    key = _route(dev, rows, what)
    if key is None:
        return None
    if np.unique(bi * (1 << 32) + a).shape[0] != a.shape[0]:
        reject("scatter_dup_slot", f"{what}: a slot named twice in one call")
        return None
    parts = [_field_ops(codec, blocks, bi, a, j, rows, base, to_rows=False)]
    rptr = np.uint64(rows.data_ptr())
    rs = np.uint64(int(rows.stride(0)))
    ju, au = j.astype(np.uint64), a.astype(np.uint64)
    for c, name in enumerate(_SIDES):
        sp, sst, has = _side_ptrs(blocks, name)
        m = has[bi]
        if not m.any():
            continue
        mg = _new_ops(int(m.sum()))
        mg["dst"] = sp[bi[m]] + au[m] * sst[bi[m]]
        mg["src"] = rptr + ju[m] * rs + np.uint64(base + codec.exact_off + 4 * c)
        mg["width"] = 4
        mg["kind"] = MERGE_F32
        parts.append(mg)
    return _run(key, np.concatenate(parts), dev, blocking=(rows.device.type == "cpu"), what=what) or None


def land_rows_direct(codec: Any, items: Sequence[Tuple[Any, int, int]], rows: torch.Tensor, base: int) -> Optional[bool]:
    """= ``land_rows_direct_multi``: host rows -> slots; the exact scales are read on the host NOW (the Python path's ``tolist``)
    and only the finite ones are copied."""
    what = "land_direct"
    if not items or not enabled() or not _rows_ok(codec, rows, base, what):
        return None
    if rows.device.type != "cpu":
        reject("land_rows_not_host", "land_direct: the rows are not in host memory")
        return None
    got = _items(codec, items, rows, False, what)
    if got is None:
        return None
    blocks, bi, a, j, dev = got
    key = _route(dev, rows, what)
    if key is None:
        return None
    parts = [_field_ops(codec, blocks, bi, a, j, rows, base, to_rows=False)]
    rn = rows.numpy()
    exl = np.ascontiguousarray(rn[j, base + codec.exact_off:base + codec.exact_off + 8]).view(np.float32).reshape(-1, 2)
    rptr = np.uint64(rows.data_ptr())
    rs = np.uint64(int(rows.stride(0)))
    ju, au = j.astype(np.uint64), a.astype(np.uint64)
    for c, name in enumerate(_SIDES):
        sp, sst, has = _side_ptrs(blocks, name)
        m = has[bi] & np.isfinite(exl[:, c])
        if not m.any():
            continue
        cp = _new_ops(int(m.sum()))
        cp["dst"] = sp[bi[m]] + au[m] * sst[bi[m]]
        cp["src"] = rptr + ju[m] * rs + np.uint64(base + codec.exact_off + 4 * c)
        cp["width"] = 4
        parts.append(cp)
    return _run(key, np.concatenate(parts), dev, blocking=(dev.type == "cpu"), what=what) or None


def pack_fields(codec: Any, fields: Any, exact: torch.Tensor, rows: torch.Tensor, base: int, direct: bool) -> Optional[bool]:
    """= ``pack_fields_rows`` (``direct=False``) / ``pack_fields_rows_direct`` (``direct=True``: + ``_zero_pads``; the exact scales
    were a synchronous D2H there -> the job is waited for). Stacked contiguous fields ``[n, ...]`` and float32 exact ``[n, 2]`` on
    one device only; one 2-D copy per field."""
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    what = "fields_direct" if direct else "fields"
    if not enabled() or not _rows_ok(codec, rows, base, what):
        return None
    n = int(rows.shape[0])
    if n <= 0:
        return None  # nothing to copy
    dev = fields["w13"].device
    for f in codec.fields:  # formhp-expfmt-1030
        t = fields.get(f)
        if t is None:
            reject("fields_form", f"{what}: the stacked fields lack the codec's field {f}")
            return None
        if t.dtype != codec.shapes[f][1] or tuple(t.shape) != (n,) + codec.shapes[f][0]:
            reject("fields_form", f"{what}: a stacked field is not the codec's dtype / [n, ...] shape")
            return None
        if not t.is_contiguous():
            reject("fields_contig", f"{what}: a stacked field is not contiguous")
            return None
        if t.device != dev:
            reject("fields_device", f"{what}: the stacked fields are on more than one device")
            return None
    if exact.dtype != torch.float32 or int(exact.numel()) != 2 * n:
        reject("exact_form", f"{what}: the exact scales are not float32 [n, 2]")
        return None
    if not exact.is_contiguous():
        reject("exact_contig", f"{what}: the exact scales are not contiguous")
        return None
    if exact.device != dev:
        reject("exact_device", f"{what}: the exact scales are not on the fields' device")
        return None
    key = _route(dev, rows, what)
    if key is None:
        return None
    ops = _new_ops(len(codec.fields) + 1)
    rptr = rows.data_ptr()
    rs = int(rows.stride(0))
    for i, f in enumerate(codec.fields + ("exact",)):
        if f == "exact":
            off, nb, src = codec.exact_off, 8, exact
        else:
            (off, nb), src = codec.offsets[f], fields[f]
        ops[i]["dst"] = rptr + base + off
        ops[i]["src"] = src.data_ptr()
        ops[i]["width"] = nb
        ops[i]["height"] = n
        ops[i]["dpitch"] = rs
        ops[i]["spitch"] = nb
    parts = [ops]
    if direct:
        parts.append(_pad_ops(codec, rows, base, ZERO_HOST if rows.device.type == "cpu" else ZERO_DEV))
    blocking = rows.device.type == "cpu"
    return _run(key, np.concatenate(parts), dev, blocking=blocking, what=what) or None


def copy_ops(n: int) -> np.ndarray:
    """``n`` 1-D COPY ops (``dst`` / ``src`` / ``width`` to fill; ``height`` 1) for :func:`submit_copies`."""
    return _new_ops(n)


def submit_copies(dev: torch.device, host: torch.Tensor, ops: np.ndarray, what: str) -> Optional[bool]:
    """formhp-convnative-1028: a conversion unit's copies between the card ``dev`` and host memory (``host`` = one host tensor
    of the call, for the route) as ONE engine job -- the addresses come from the caller's arithmetic on a few ``data_ptr``,
    never from a tensor view per expert. CUDA: issued after the caller stream's work, the caller stream continues after the
    job (non-blocking); the CPU build copies before it returns. None = not taken (named / counted): the caller runs its
    Python path."""
    if not enabled():
        return None
    if int(ops.shape[0]) <= 0:
        return None
    key = _route(dev, host, what)
    if key is None:
        return None
    return _run(key, ops, dev, blocking=dev.type == "cpu", what=what) or None


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-lanecopy-1124 (123): a job whose completion the caller orders LATER -- the copies are issued by a lane thread, the caller's thread goes on
# ---------------------------------------------------------------------------------------------------------------------------
#: ticket handle -> (engine key, ticket, the op array: it must outlive the hand-over). A job under way is asked for at the engine itself: one that pauses after another job's failure takes no new ones, but
#: whoever waits for this one still has to be put behind its copies
_ASYNC: Dict[int, Tuple[Tuple[str, int], int, Any]] = {}
#: (one step of the interpreter: two threads never get the same number)
_ASYNC_SEQ = itertools.count(1)


def staged_ring(dev: torch.device, nbytes: int) -> bool:
    """ds41-1227: does ``dev``'s engine have the ring for plans out of unregistered host memory (``submit_async(staged=True)``)? Made at the first question behind the engine's opening: ``nbytes`` of page-locked
    memory in pieces of 2 MiB. False = not (yet): the caller's own copy, which the driver takes through a buffer of its own while the call lasts.

    WHY. A V100's process that registers the 88 GiB of the experts in host RAM costs the kernel 1.3 GiB of lists; without them one expert of 11 MB took it 3.8 to 4.4 ms instead of 1.8 to 2.5 (DeepSeek-V4.1,
    start 33 against 25 to 29), and its thread stood in the copy meanwhile: 25 to 35 ms of every window of a wide pass."""
    if not enabled():
        return False
    key = ("cuda", int(dev.index if dev.index is not None else torch.cuda.current_device())) if dev.type == "cuda" else ("cpu", -1)
    if key in _RINGS:
        return _RINGS[key] is not None
    h, L = _engine(key), _LIBS.get(key[0])
    if h is None or L is None:
        return False
    n, buf, why = max(2, int(nbytes) // RING_PIECE), None, ""
    try:
        if key[0] == "cuda":
            from flliper.srt.formhp_capture_gate import pinned_empty

            buf = pinned_empty((n * RING_PIECE,), torch.uint8, "swap_engine.ring")
            why = "" if buf.is_pinned() else "no page-locked memory left"
        else:
            buf = torch.empty((n * RING_PIECE,), dtype=torch.uint8)
        if not why:
            err = ctypes.create_string_buffer(512)
            _RING_BUFS.append(buf)
            rc = L.formhp_swap_ring(h, int(buf.data_ptr()), RING_PIECE, n, err, 512)
            why = "" if rc == 1 else f"code {rc} {err.value.decode(errors='replace')}"
    except Exception as exc:  # noqa: BLE001 -- named, the caller's own copy runs
        why = f"{type(exc).__name__}: {str(exc)[:200]}"
    if _RINGS.get(key) is not None:
        return True                                          # (another thread was here first and has said so)
    _RINGS[key] = None if why else buf
    if why:
        logger.warning("%s RING none on %s: %s -- copies out of unregistered host memory go through the driver's own buffer", MARK, key, why)
    else:
        logger.info("%s RING on %s: %d pieces of %d MiB, page-locked: a lane thread takes what comes out of unregistered host memory through it, the caller goes on", MARK, key, n, RING_PIECE >> 20)
    return not why


def submit_async(dev: torch.device, host: torch.Tensor, ops: np.ndarray, what: str, stream: Optional[int] = None, staged: bool = False, piece: int = 0) -> Optional[int]:
    """Hand ``ops`` (1-D COPY ops, :func:`copy_ops`) to the card's engine as ONE job that a LANE thread issues: the engine records an event on
    ``stream`` (default: the caller's current stream) now, the lane waits for it on its own stream, issues every copy and records the job's done
    event. The caller's thread returns at once -- it neither issues a copy nor waits for one. -> a handle for :func:`async_after` /
    :func:`async_wait` / :func:`async_release`; None = not taken (the engine off / not ready / a capturing stream / the plan refused: named and
    counted as every other call) and the caller runs its own path.

    ``staged`` (ds41-1227, once :func:`staged_ring` said yes): the sources are host memory this process did not register; :func:`async_after` then returns once the last source byte has been read, and the job
    is timed (:func:`async_info`: ``device_ns``, ``runs`` = pieces). ``piece``: the bytes after which another stream's copy may go in between (:data:`F_GATE`), 0 = behind all that is queued.

    Why a lane: ``submit_copies`` issues inline on the scheduler thread (F_INLINE, right for a commit that needs its job out at once). The 5090's
    stream of a PF2b episode lands 35 GiB per 16k piece; the runtime takes those copies only as fast as the bus carries them -- Z1C36
    (fc857b23f0): "land=5655" ms for 141.2 GiB = 25 GiB/s, 1.41 s of the 2.28 s the thread needs per piece, spent inside the copy
    calls while it could issue the piece's layers."""
    if not enabled() or int(ops.shape[0]) <= 0:
        return None
    key = _route(dev, host, what)
    if key is None or (key[0] != "cuda" and not staged):
        return None
    h = _engine(key)
    L = _LIBS.get(key[0])
    if h is None or L is None:
        return None
    ops = np.ascontiguousarray(ops, dtype=OP_DTYPE)
    st = int(stream) if stream is not None else int(torch.cuda.current_stream(dev).cuda_stream) if key[0] == "cuda" else 0
    t = i64(0)
    rc = L.formhp_swap_submit(h, ops.ctypes.data, int(ops.shape[0]), st, F_STREAM | ((F_STAGED | _gated(L, h, piece)) if staged else 0), ctypes.byref(t))
    if rc != 1:
        buf = ctypes.create_string_buffer(512)
        L.formhp_swap_error(h, 0, buf, 512)
        txt = buf.value.decode(errors="replace")
        if rc in (EBROKEN, ECUDA):
            _job_failed(key, what, rc, txt)
            reject("job_failed", None)
        else:
            reject("plan_refused", f"{what}: the engine refused the plan (code {rc}{': ' + txt if txt else ''})")
        return None
    hd = next(_ASYNC_SEQ)
    _ASYNC[hd] = (key, int(t.value), ops)
    stats["jobs"] += 1
    stats["ops"] += int(ops.shape[0])
    stats[what] = stats.get(what, 0) + 1
    stats["async"] = stats.get("async", 0) + 1
    _stats_tick()
    return hd


def async_after(handle: int, stream: int, what: str = "async") -> bool:
    """Make ``stream`` wait for the job ON THE GPU (formhp_swap_stream_after: blocks only until the lane has ISSUED the job). False = the job
    failed -- its partial copies are ordered before ``stream`` all the same, the caller lands the records again on its own path."""
    ent = _ASYNC.get(int(handle))
    if ent is None:
        return False
    key, ticket, _ops = ent
    h, L = _ENGINES.get(key) or _GONE.get(key), _LIBS.get(key[0])
    if h is None or L is None:
        return False
    r = L.formhp_swap_stream_after(h, ticket, int(stream))
    if r != 1:
        buf = ctypes.create_string_buffer(512)
        L.formhp_swap_error(h, ticket, buf, 512)
        _job_failed(key, what, r, buf.value.decode(errors="replace"))
        reject("job_failed", None)
        return False
    return True


def async_wait(handle: int) -> bool:
    """Block (the thread sleeps, the GIL is released) until the job is done -- for a job nobody takes (a layer landed ahead that is not used, the
    episode's end): its sources may be released only behind it."""
    ent = _ASYNC.get(int(handle))
    if ent is None:
        return False
    key, ticket, _ops = ent
    h, L = _ENGINES.get(key) or _GONE.get(key), _LIBS.get(key[0])
    if h is None or L is None:
        return False
    return int(L.formhp_swap_wait(h, ticket, 0)) == 1


def async_release(handle: int) -> None:
    ent = _ASYNC.pop(int(handle), None)
    if ent is None:
        return
    key, ticket, _ops = ent
    h, L = _ENGINES.get(key) or _GONE.get(key), _LIBS.get(key[0])
    if h is not None and L is not None:
        L.formhp_swap_release(h, ticket)


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-coldstart-1029 stage 2b: the MOVES form -- the engine builds the copies (runs, merge, copy engine / small-op launch, fence, landed words)
# ---------------------------------------------------------------------------------------------------------------------------
def fields_array(n: int) -> np.ndarray:
    return np.zeros(int(n), dtype=FIELD_DTYPE)


def moves_array(n: int) -> np.ndarray:
    return np.zeros(int(n), dtype=MOVE_DTYPE)


def landed_ok(dev: Any) -> bool:
    """The landed selftest of ``dev``'s engine passed (the in-place producer may append landed words)."""
    d = torch.device(dev)
    key = ("cuda", int(d.index if d.index is not None else torch.cuda.current_device())) if d.type == "cuda" else ("cpu", -1)
    return bool(_LANDED.get(key, (False, ""))[0])


def run_moves(dev: torch.device, host: torch.Tensor, fields: np.ndarray, moves: np.ndarray, *, what: str,
              flags: Optional[np.ndarray] = None, fence: Tuple[int, int] = (0, 0), ce_min: int = 16384, large_sm: bool = False,
              link: int = 0) -> Optional[Dict[str, int]]:
    """ONE moves job (formhp_swap_submit_moves) issued after the caller stream's work, WAITED for (spin, then park: the caller is a swap lane
    that needs the bytes landed), its numbers read (``INFO_KEYS``; ``device_ns`` = the copies' GPU time between two timing events, after the
    caller-stream and link waits), released. None = not taken (switched off / not ready / refused / failed -- named or counted like ``_run``;
    a failed job's partial copies are ordered before the return, so the caller's re-run on another path is safe)."""
    if not enabled() or int(moves.shape[0]) <= 0:
        return None
    key = _route(dev, host, what)
    if key is None:
        return None
    _LAST_KEY[0] = key
    h = _engine(key)
    L = _LIBS.get(key[0])
    if h is None or L is None:
        return None
    fields = np.ascontiguousarray(fields, dtype=FIELD_DTYPE)
    moves = np.ascontiguousarray(moves, dtype=MOVE_DTYPE)
    fl = np.ascontiguousarray(flags, dtype=FLAG_DTYPE) if flags is not None and len(flags) else None
    ms = MoveSet(fields.ctypes.data, int(fields.shape[0]), moves.ctypes.data, int(moves.shape[0]),
                 fl.ctypes.data if fl is not None else None, int(fl.shape[0]) if fl is not None else 0,
                 int(fence[0]), int(fence[1]), int(ce_min), 1 if large_sm else 0, int(link))
    stream = 0
    sflags = 0
    if key[0] == "cuda":
        stream = int(torch.cuda.current_stream(dev).cuda_stream)
        sflags = F_STREAM
        if threading.current_thread() is threading.main_thread():
            sflags |= F_INLINE
    t = i64(0)
    rc = L.formhp_swap_submit_moves(h, ctypes.byref(ms), stream, sflags, ctypes.byref(t))
    if rc != 1:
        buf = ctypes.create_string_buffer(512)
        L.formhp_swap_error(h, 0, buf, 512)
        txt = buf.value.decode(errors="replace")
        if rc in (EBROKEN, ECUDA):
            _job_failed(key, what, rc, txt)
            reject("job_failed", None)
        else:  # the set itself (EARG): nothing queued -- counted, named once per branch
            reject("moves_refused", f"{what}: the engine refused the move set (code {rc}{': ' + txt if txt else ''})")
        return None
    failed = None
    info: Dict[str, int] = {}
    try:
        r = _wait_job(L, h, t.value, key[0] == "cuda")
        if r == 1:
            out = (i64 * len(INFO_KEYS))()
            n = L.formhp_swap_job_info(h, t.value, out, len(INFO_KEYS))
            info = dict(zip(INFO_KEYS, list(out)[:max(n, 0)]))
        else:
            buf = ctypes.create_string_buffer(512)
            L.formhp_swap_error(h, t.value, buf, 512)
            failed = (r, buf.value.decode(errors="replace"))
    finally:
        L.formhp_swap_release(h, t.value)
    if failed is not None:
        _job_failed(key, what, failed[0], failed[1])
        reject("job_failed", None)
        return None
    stats["jobs"] += 1
    stats["ops"] += int(info.get("ops", 0))
    stats["moves"] = stats.get("moves", 0) + 1
    stats[what] = stats.get(what, 0) + 1
    _stats_tick()
    return info


def submit_moves_async(dev: torch.device, host: torch.Tensor, fields: np.ndarray, moves: np.ndarray, *, what: str,
                       flags: Optional[np.ndarray] = None, fence: Tuple[int, int] = (0, 0), ce_min: int = 16384, large_sm: bool = False,
                       link: int = 0, after: Sequence[Tuple[int, int]] = (), tell: Optional[Tuple[int, int]] = None, wait_s: float = 5.0, beside: bool = False) -> Optional[int]:
    """nemochonk-1221 (k46e): ONE moves job
    (the form of :func:`run_moves`: the engine builds the runs, copy engine for the large ones, the small-op launch, the BAR1 fence) handed to
    the engine's LANE -- NOT waited. The engine records an event on the caller's current stream now (everything queued there before the
    submit is ordered before the job: a row the running round still reads is not overwritten), the lane issues the job on its own stream.
    -> a handle for :func:`async_done` (asked, never waited) / :func:`async_info` / :func:`async_wait` / :func:`async_release`; None = not
    taken (switched off / not ready / refused: named and counted like :func:`run_moves`) -- nothing was issued, the caller keeps its path.

    v100-direkt-qwen-1228: a job TIED to what another card does (formhp_swap_engine.h, FormhpSwapLine). ``after`` = the lines of the lane board (address, number) that have to be answered before its copies begin, at the
    latest within ``wait_s``; ``tell`` = the line that says it is through. A thread of the engine's looks at them, not the caller's. :func:`async_call_back` = it does not begin any more. ``beside`` = NOT behind what
    the caller's stream holds, and on a lane of its own, or it would stand behind the jobs that are: for a copy that writes nothing a round reads, out of rows nobody writes."""
    if not enabled() or int(moves.shape[0]) <= 0:
        return None
    key = _route(dev, host, what)
    if key is None:
        return None
    _LAST_KEY[0] = key
    h = _engine(key)
    L = _LIBS.get(key[0])
    if h is None or L is None:
        return None
    fields = np.ascontiguousarray(fields, dtype=FIELD_DTYPE)
    moves = np.ascontiguousarray(moves, dtype=MOVE_DTYPE)
    fl = np.ascontiguousarray(flags, dtype=FLAG_DTYPE) if flags is not None and len(flags) else None
    ms = MoveSet(fields.ctypes.data, int(fields.shape[0]), moves.ctypes.data, int(moves.shape[0]),
                 fl.ctypes.data if fl is not None else None, int(fl.shape[0]) if fl is not None else 0,
                 int(fence[0]), int(fence[1]), int(ce_min), 1 if large_sm else 0, int(link))
    stream, sflags = 0, 0
    if key[0] == "cuda":
        stream, sflags = int(torch.cuda.current_stream(dev).cuda_stream), F_STREAM   # no F_INLINE: the lane issues it
    if beside:
        stream, sflags = BESIDE, 0
    t = i64(0)
    if len(after) or tell is not None:
        lines = (Line * max(1, len(after)))(*[Line(int(a), int(s)) for a, s in after])
        rc = L.formhp_swap_submit_moves_tied(h, ctypes.byref(ms), lines, len(after), ctypes.byref(Line(int(tell[0]), int(tell[1]))) if tell is not None else None, int(wait_s * 1e9), stream, sflags, ctypes.byref(t))
    else:
        rc = L.formhp_swap_submit_moves(h, ctypes.byref(ms), stream, sflags, ctypes.byref(t))
    if rc != 1:
        buf = ctypes.create_string_buffer(512)
        L.formhp_swap_error(h, 0, buf, 512)
        txt = buf.value.decode(errors="replace")
        if rc in (EBROKEN, ECUDA):
            _job_failed(key, what, rc, txt)
            reject("job_failed", None)
        else:
            reject("moves_refused", f"{what}: the engine refused the move set (code {rc}{': ' + txt if txt else ''})")
        return None
    hd = next(_ASYNC_SEQ)
    _ASYNC[hd] = (key, int(t.value), (fields, moves, fl, ms))     # the arrays live until the release: the lane reads them
    stats["jobs"] += 1
    stats["moves"] = stats.get("moves", 0) + 1
    stats[what] = stats.get(what, 0) + 1
    stats["async"] = stats.get("async", 0) + 1
    _stats_tick()
    return hd


def async_done(handle: int) -> Optional[bool]:
    """k46e: the job's completion ASKED (formhp_swap_query = cudaEventQuery on the lane's done event; never waits). -> True = done (its bytes
    landed), None = still running, False = failed / unknown (named like every failed job)."""
    ent = _ASYNC.get(int(handle))
    if ent is None:
        return False
    key, ticket, _keep = ent
    h, L = _ENGINES.get(key), _LIBS.get(key[0])
    if h is None or L is None:
        return False
    r = int(L.formhp_swap_query(h, ticket))
    if r == 1:
        return True
    if r == 0:
        return None
    if r == ENOTBEGUN:
        return False                                       # (the caller knows why: :func:`async_call_back`, or nobody brought what it waited for)
    buf = ctypes.create_string_buffer(512)
    L.formhp_swap_error(h, ticket, buf, 512)
    _job_failed(key, "async_done", r, buf.value.decode(errors="replace"))
    reject("job_failed", None)
    return False


def async_call_back(handle: int) -> bool:
    """A tied job that still waits does not begin any more -> True; False = it has begun or is over (:func:`async_wait` until it is through). Never waits."""
    ent = _ASYNC.get(int(handle))
    if ent is None:
        return False
    key, ticket, _keep = ent
    h, L = _ENGINES.get(key) or _GONE.get(key), _LIBS.get(key[0])
    return h is not None and L is not None and int(L.formhp_swap_call_back(h, ticket)) == 1


def naming(spans: Sequence[Tuple[int, int]]) -> List[int]:
    """karten-1229: the handles of the jobs, waiting or begun, that read or write an address in one of ``spans`` [(from, behind)], for whoever takes that memory away. The engine alone is asked: a job that has failed is still
    its owner's to find out."""
    if not spans:
        return []
    lo, hi, out = np.asarray([s[0] for s in spans], np.uint64), np.asarray([s[1] for s in spans], np.uint64), []
    for hd, (key, ticket, keep) in list(_ASYNC.items()):
        plan = keep[0] if isinstance(keep, tuple) else keep
        at = np.concatenate([plan[f] for f in plan.dtype.names if f in ("src", "dst", "src_base", "dst_base")])
        if ((at[:, None] >= lo) & (at[:, None] < hi)).any():
            h, L = _ENGINES.get(key) or _GONE.get(key), _LIBS.get(key[0])
            if h is not None and L is not None and int(L.formhp_swap_query(h, ticket)) == 0:
                out.append(hd)
    return out


def async_info(handle: int) -> Dict[str, int]:
    """k46e: the numbers of a finished job (``INFO_KEYS``: bytes, device_ns, ...); {} when unknown."""
    ent = _ASYNC.get(int(handle))
    if ent is None:
        return {}
    key, ticket, _keep = ent
    h, L = _ENGINES.get(key), _LIBS.get(key[0])
    if h is None or L is None:
        return {}
    out = (i64 * len(INFO_KEYS))()
    n = int(L.formhp_swap_job_info(h, ticket, out, len(INFO_KEYS)))
    return dict(zip(INFO_KEYS, list(out)[:max(n, 0)]))


def landed_wait(stream: int, word: int, want: int, timeout_ns: int = 1_000_000_000, status: int = 0) -> bool:
    """formhp-coldstart-1029 stage 2b: the consumer of a landed word as ONE kernel launch on ``stream`` (capturable): the stream continues once
    the uint32 at ``word`` reached ``want`` (wrap-safe) or ``timeout_ns`` passed (then ``status`` <- 1). False = no CUDA library / refused."""
    L = _LIBS.get("cuda")
    if L is None:
        return False
    return L.formhp_swap_landed_wait_launch(int(stream), int(word), int(want) & 0xFFFFFFFF, int(timeout_ns), int(status)) == 1
