# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CXXLOOP (formhp-cxxloop-1029, U4): the Form B host's decode round as a C++ engine (``layers/moe/formhp_csrc/
formhp_round_loop.{h,cpp}``).

What this module is. The loader and the Python half of the engine: the library build (g++ only, no CUDA header -- the driver entry
points are resolved from libcuda with ctypes and handed over as a table, exactly like the peer loop, ``formhp_peer_graph.py``), the
ctypes mirrors of the C structs (checked against the library's ABI words at load), the two drivers (CUDA, and a host simulation of ONE
in-order stream for the CPU tests), the fixed ARENAS every round buffer lives in (device: one allocation at setup; host: pinned and
device-mapped), the RESULT RING the device publishes each round into, and the program builder.

The stages (each a switch, default ON; each with a boot self-test in the real path that compares its bytes with the
Python path's and keeps the Python path for the process on a mismatch, logged ``FORMHP-CXXLOOP SELFTEST``):

* Stage 1 -- RESULT RING (``FLLIPER_FORMHP_CXXLOOP_RING``): the round's results (new lengths, committed tokens, commit lengths, bonus)
  go from the device into a mapped pinned slot behind a fenced stream write of the slot's sequence word (cuStreamWriteValue64; Basalt
  verify.cpp:4074 reads ``h_out_`` the same way). The scheduler's length wait (FORMHP-DSTEP ``d_wait``) becomes a C++ spin on that
  word with the GIL released (``formhp_rl_wait_u64``) instead of an event sync + a D2H copy + ``tolist``; the overlap scheduler's
  result copies read the same slot.
  WIRED (formhp-h5-1105, :class:`LenRing`, ``managers/overlap_utils.FutureMap.resolve_seq_lens_cpu`` + ``PendingSeqLensCpu.complete``):
  the length wait ends on a word the D2H stream writes right BEHIND the existing length copy (not on the tail's result-ring word:
  that one is written after the chained draft, ~2-3 ms after the publish the wait needs). The copy and the pinned mirror the
  scheduler reads are unchanged -- bit-identical by construction; the wait is a C++ prediction (arrival-to-arrival periods per batch
  size) + a short spin near the arrival, optionally with the GIL taken back BEFORE the word (``_RING_HOLD_US``), and hands every
  case it does not cover back to the old event. Algorithm-neutral (FutureMap): the DFLASH worker's deferred read and the MTP /
  EAGLE v2 worker's up-front read both wait here.
* Stage 2 -- NATIVE TAIL (``FLLIPER_FORMHP_CXXLOOP_TAIL``): the post-verify stretch that is pure stream work after the round tail's
  fused launches (accept slot -> ring copies, the publish word, the draft-chain's input copies) runs as ONE engine COMMAND on the
  engine thread: Python submits it and goes on (the GIL is not needed for it).
* Stage 3 -- ROUND RUN (``FLLIPER_FORMHP_CXXLOOP_RUN``, NOT WIRED YET): steady solo decode rounds as a RUN of the engine. In
  place: the RUN mode, the built-in steady gate (formhp_rl_gate_steady: boundary word for T3 / the scheduler, lagged stop ids
  from the ring, length / KV reservation bound, mapper free bound, grant) and its C-API, all tested on the host simulation.
  Missing, in this order (inventory 29.10.):
  (a) record the VERIFY launch stretch like the tail (formhp_cxx_tail): verify_input.prepare_for_verify + load_batch device
      copies (fill_from), the QSA graph-metadata Triton pair and the GDN state-index Triton (all device-only, static buffers),
      the PLE stage copies + its host-func ping (capturable), then the verify graph as a nested exec; the Form B window's
      fwl_pre (round words: an affine word = the cursor round) and fwl_post (replay-done record, stats D2H into its pinned ring,
      heat memset, stats record) as engine ops with ring addressing;
  (b) the window's per-round PYTHON (cursor.advance_round, lagged drain/consume of the stats, check_peers_alive, the zc
      announce for the 3080s, hostclock) as lagged Python bookkeeping after each engine round, and the swap cascade's tick
      (v_tick) ONLY at boundaries: T3 asks for one with formhp_rl_boundary_request when its plan wants to flip -- a C++ tick
      (UMBAUPLAN P2.2, S4-U3) removes that boundary;
  (c) the scheduler side: grant rounds ahead (stop word) only with a KV reservation that covers them (no allocation / free
      during a RUN: a new request, an abort, a retract, a reservation step = boundary), consume the ring with the overlap
      scheduler's own lag (process_batch_result_decode on ring CPU views), stop strings / max_new_tokens checked there.

Arenas, not the caching allocator. Every per-round buffer of the native stretch is a fixed slice of :class:`Arenas` (device arena:
one ``torch.empty(uint8)`` at setup, sized exactly from the stage's layout and never freed or regrown; host arena: ``cudaHostAlloc``
mapped). Nothing on the engine's path calls the PyTorch caching allocator.

Fremdprojekte: Basalt (MIT, Basalt @b9f9b125) -- generate.cpp:9994 decode loop, verify.cpp run_begin/run_serve/run_end
(mapped results, one sync), stage_batch (staging ring); the shape, no code. In-house: formhp_peer_graph.py (driver table, host sim),
formhp_round_tail.py (build + self-test discipline).
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import logging
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-CXXLOOP"
ABI = 1
MAX_OPS = 192
#: bs32-1110 (stage A1 + (a)): the engine's program slots, ONE source for every stage (the tail, the prep of formhp_df_full, the RUN of formhp_df_run and the commit flush command
#: derive their ranges from these widths -- no stage keeps a literal of its own). The keys carry the REAL batch size, so 32 seats need a prep key and two tail keys (narrow,
#: narrow + selective accept) for EVERY bs 1..32, and a RUN key per (prep, tail) pair: the widths hold all of them at once, nothing recycles in operation (recycling is only the
#: safety net, ``slot_recycled`` counts it).
TAIL_PID_BEGIN = 0
TAIL_SLOTS = 80       # 2 tail keys (narrow, narrow + selective accept) x every bs 1..32 = 64, plus spare
TAIL_PID_END = TAIL_PID_BEGIN + TAIL_SLOTS      # tail 0..79
PREP_PID_BEGIN = TAIL_PID_END
PREP_SLOTS = 40       # 1 prep key x every bs 1..32 = 32, plus spare: nothing recycles in operation
PREP_PID_END = PREP_PID_BEGIN + PREP_SLOTS      # prep 80..119
RUN_PID_BEGIN = PREP_PID_END
RUN_SLOTS = 80        # one RUN key per (prep key, tail key) pair = 2 x 32 = 64, plus the switch pseudo-entries
RUN_PID_END = RUN_PID_BEGIN + RUN_SLOTS         # RUN 120..199
COMMIT_FLUSH_PID = RUN_PID_END                  # 200: the commit flush command (S-E1 step 3)
SPARE_PID = COMMIT_FLUSH_PID + 1                # 201: a spare
MAX_PROGRAMS = SPARE_PID + 1                    # 202: mirrors FORMHP_RL_MAX_PROGRAMS of formhp_round_loop.h (a test compares the two)
MAX_TAGS = 16
MAX_CPUS = 16
TRACE = 256

vp = ctypes.c_void_p
u64 = ctypes.c_uint64
i32 = ctypes.c_int32
u32 = ctypes.c_uint32

# op kinds (formhp_round_loop.h)
OP_NOP, OP_H2D, OP_D2H, OP_D2D, OP_MEMSET32, OP_GRAPH, OP_NATIVE, OP_HOST, OP_GATE = 0, 1, 2, 3, 4, 5, 6, 7, 8
OP_RECORD, OP_WAIT_EVENT, OP_WRITE64, OP_SPIN64, OP_SYNC, OP_STAMP, OP_STAGE64 = 9, 10, 11, 12, 13, 14, 15
OP_NAMES = {0: "nop", 1: "h2d", 2: "d2h", 3: "d2d", 4: "memset32", 5: "graph", 6: "native", 7: "host", 8: "gate", 9: "record",
            10: "wait_event", 11: "write64", 12: "spin64", 13: "sync", 14: "stamp", 15: "stage64"}
F_RING_A, F_RING_B, F_ROUND_VALUE, F_FIRST_ONLY, F_SKIP_FIRST = 1, 2, 4, 8, 16
F_WAKE = 32   # formhp-runwake-1109: the engine writes WAKE_PUB into its wake fd when the op succeeded (the RUN's lag spin)
# formhp-runwake-1109: the kinds of the engine's wake fd (bit fields of one u64: a sum of writes never carries into the next field)
WAKE_PUB, WAKE_PAUSE, WAKE_END = 1, 1 << 24, 1 << 48
WAKE_FIELD = (1 << 24) - 1
RL_OK, RL_DECLINE = 0, 1
PK_OTHER, PK_DECODE = 0, 1  # program kinds of the status page (formhp_round_loop.h FORMHP_RL_PK_*)
DONE, DECLINED, ERROR, STOPPED = 1, 2, 3, 4
STATUS_NAMES = {DONE: "done", DECLINED: "declined", ERROR: "error", STOPPED: "stopped"}
SUBMIT_ERRORS = {-1: "busy", -2: "no such program", -3: "closed", -4: "bad args"}
STATS = ("commands", "runs", "rounds", "declines", "errors", "spins", "naps", "tid", "pinned", "setup_errno", "stream_ops", "graphs",
         "native", "host", "max_spin_ns", "stopped", "switches", "wakes", "wake_fail")
# engine-side error codes (formhp_round_loop.cpp)
ENGINE_ERRORS = {-1001: "spin: the liveness event completed and the word never came", -1002: "spin: timeout",
                 -1003: "a HOST op returned DECLINE (only a GATE may)", -1004: "unknown op kind",
                 -1005: "a GATE declined after a stream op of its round was issued (program order error)",
                 -1006: "pause: no resume within its timeout (the round-boundary pause of a RUN, formhp_rl_host_pause)",
                 -1009: "commit: a command was refused (bad delta / stale table / unsupported type / the engine refused the switch); EV_ERROR names it",
                 -1010: "commit: the copier stayed in 'claimed' past the spin bound (a chunk the card may still be written by cannot be fenced)",
                 -1011: "commit: a switch was asked in a round that already issued a stream op (program order error)",
                 -1016: "commit: a decode round started while a lease is open (a LEND whose RETURN is not accepted yet) and no return list is open (decode_during_lease)",
                 -1015: "commit: a chunk word carries ANOTHER list's generation (C.16: the slot was reused before the list was retired) -- named, never a hit",
                 -1014: "commit: cells on loan and no open return list at the end of a commit (strict_lent: a decode round behind it would drop the lent lookups silently)",
                 -1017: "post: the round-head post has no driver table or too many items (formhp-handbacknopause-1108)"}


class RoundLoopUnavailable(RuntimeError):
    """The engine cannot run in this process (no g++, no libcuda, ABI drift, 64-bit stream memory ops unsupported, ...)."""


def _env(name: str, default: str) -> str:
    try:
        from flliper.srt.environ import envs

        reg = getattr(envs, name, None)
        if reg is not None:
            v = reg.get()
            return default if v is None else str(v)
    except Exception:  # noqa: BLE001 -- bare unit test
        pass
    return os.environ.get(name, default)


def _on(name: str, default: str = "1") -> bool:
    return _env(name, default).strip().lower() not in ("0", "false", "off", "no", "")


def enabled() -> bool:
    """``FLLIPER_FORMHP_CXXLOOP`` (default on; 0 = every stage the Python path)."""
    return _on("FLLIPER_FORMHP_CXXLOOP")


def stage_on(stage: str) -> bool:
    """Per stage: ``FLLIPER_FORMHP_CXXLOOP_RING`` / ``_TAIL`` / ``_RUN`` (default on), all under :func:`enabled`."""
    return enabled() and _on(f"FLLIPER_FORMHP_CXXLOOP_{stage.upper()}")


# ---------------------------------------------------------------------------------------------------------------------------------
# ctypes mirrors
# ---------------------------------------------------------------------------------------------------------------------------------
class OpsC(ctypes.Structure):  # FormhpRlOps
    _fields_ = [("ctx_set_current", vp), ("graph_launch", vp), ("event_record", vp), ("event_query", vp), ("event_synchronize", vp),
                ("stream_wait_event", vp), ("htod", vp), ("dtoh", vp), ("dtod", vp), ("memset32", vp), ("write64", vp),
                ("not_ready", i32), ("pad_", i32)]


class OpC(ctypes.Structure):  # FormhpRlOp
    _fields_ = [("kind", i32), ("flags", u32), ("a", u64), ("b", u64), ("n", u64), ("ring_stride", u64), ("user", u64), ("tag", i32),
                ("shift", i32)]


class CfgC(ctypes.Structure):  # FormhpRlCfg
    _fields_ = [("ctx", vp), ("stream", vp), ("order_event", vp), ("ring", u64), ("spin_ns", u64), ("nap_ns", u64), ("nap_max_ns", u64),
                ("nap_grow_ns", u64), ("spin_timeout_ns", u64), ("n_cpus", i32), ("cpus", i32 * MAX_CPUS), ("pad_", i32)]


class ResultC(ctypes.Structure):  # FormhpRlResult
    _fields_ = [("status", i32), ("program", i32), ("first_round", u64), ("rounds", u64), ("round", u64), ("error_op", i32),
                ("error_kind", i32), ("error_code", i32), ("gate_op", i32), ("t_submit_ns", u64), ("t_begin_ns", u64), ("t_end_ns", u64),
                ("spins", u64), ("naps", u64)]


class TraceC(ctypes.Structure):  # FormhpRlTrace
    _fields_ = [("round", u64), ("program", i32), ("ops", i32), ("t_begin_ns", u64), ("wall_ns", u64), ("spin_ns", u64),
                ("host_ns", u64), ("tag_ns", u32 * MAX_TAGS), ("slow_ns", u64), ("slow_op", i32), ("slow_kind", i32),
                ("kind_us", u32 * 16)]


GATE_MAX_ROWS = 32  # formhp-seats-1109: = FORMHP_RL_GATE_MAX_ROWS (the gate struct's ABI words carry the size)
GATE_MAX_STOP = 32
GATE_ROW_STOP = 8
WHY = {1: "boundary", 2: "stop_id", 3: "length", 4: "mapper", 5: "grant", 6: "ring", 7: "all_retired"}


class SteadyGateC(ctypes.Structure):  # FormhpRlSteadyGate
    _fields_ = [("ring_host", u64), ("slot_bytes", u64), ("ring_n", u64), ("off_tokens", u64), ("off_commit", u64), ("off_nsl", u64),
                ("rows", i32), ("block", i32), ("lag", i32), ("n_stop", i32), ("first_round", u64), ("stop_round", u64),
                ("stop_ids", ctypes.c_int64 * GATE_MAX_STOP), ("max_len", ctypes.c_int64 * GATE_MAX_ROWS), ("reserve", ctypes.c_int64),
                ("mapper_lb", ctypes.c_int64), ("mapper_per_round", ctypes.c_int64), ("boundary", u64), ("why", ctypes.c_int64),
                ("why_row", ctypes.c_int64), ("why_value", ctypes.c_int64),
                # S-E1 B2: leave mode, retired rows, per-row stop ids (formhp_round_loop.h)
                ("retired", u64), ("retire_new", u64), ("live_mask", u64), ("leave_mode", i32), ("pad2_", i32),
                ("n_row_stop", i32 * GATE_MAX_ROWS), ("row_stop", (ctypes.c_int64 * GATE_ROW_STOP) * GATE_MAX_ROWS),
                ("retire_round", ctypes.c_int64 * GATE_MAX_ROWS),
                # S-E1 step 1: the slot stamp (epoch E + composition generation, written into every issued round's ring slot by the gate)
                ("epoch", u64), ("gen", u64), ("off_epoch", u64), ("off_gen", u64), ("slot_stamp", i32), ("pad3_", i32),
                # a row's logical end retires it (like a stop id), only the PHYSICAL bound declines (formhp_round_loop.h)
                ("max_phys", ctypes.c_int64 * GATE_MAX_ROWS), ("len_retired", u64)]


class GateLoadC(ctypes.Structure):  # FormhpRlGateLoad
    _fields_ = [("dst", vp), ("src", vp), ("loads", u64)]


LW_PERIODS = 32
LW_C_N = 16
LW_HOLD_MAX_NS = 2_000_000
LW_BEGIN, LW_HOLD, LW_CONT = 0, 1, 2
LW_BAD, LW_ARRIVED, LW_NEAR, LW_LATE, LW_NOPRED, LW_HOLD_MISS = 0, 1, 2, 3, 4, 5
LW_AT = {0: "none", 1: "instant", 2: "far", 3: "spin", 4: "hold", 5: "nap"}
LW_COUNTERS = ("waits", "instant", "far", "spin", "hold", "nap", "late", "nopred", "hold_miss", "hold_paused", "naps", "spin_ns", "hold_ns",
               "notes", "keys")


class LenWaitC(ctypes.Structure):  # FormhpRlLenWait (formhp-h5-1105)
    _fields_ = [("margin_ns", u64), ("spin_ns", u64), ("hold_ns", u64), ("nap_ns", u64), ("nap_window_ns", u64), ("nap_far_ns", u64),
                ("far_max_ns", u64), ("pct", i32), ("min_periods", i32), ("hold_miss_max", i32), ("hold_pause", i32), ("key", u64),
                ("last_ns", u64), ("periods", u64 * LW_PERIODS), ("n_periods", u64), ("pred_ns", u64), ("t0_ns", u64), ("win_ns", u64),
                ("end_ns", u64), ("phase", i32), ("hold_miss_run", i32), ("hold_paused_until", u64), ("c", u64 * LW_C_N)]


def lenwait_abi_expected() -> Tuple[int, ...]:
    return (ctypes.sizeof(LenWaitC), LenWaitC.key.offset, LenWaitC.periods.offset, LenWaitC.end_ns.offset, LenWaitC.c.offset, LW_PERIODS,
            LW_C_N, LW_HOLD_MAX_NS)


def gate_abi_expected() -> Tuple[int, ...]:
    return (ctypes.sizeof(SteadyGateC), SteadyGateC.boundary.offset, SteadyGateC.why.offset, SteadyGateC.stop_ids.offset,
            SteadyGateC.max_len.offset, SteadyGateC.retired.offset, SteadyGateC.row_stop.offset, SteadyGateC.retire_round.offset)


def wake_abi_expected() -> Tuple[int, ...]:
    """formhp-runwake-1109: the pause struct's layout (it grew the wake fields) and the wake constants, against ``formhp_rl_wake_abi``."""
    from flliper.srt import formhp_runwake as _rw

    return (ctypes.sizeof(PauseC), PauseC.wake_fd1.offset, PauseC.ring_host.offset, PauseC.consumed.offset, PauseC.wakes.offset, F_WAKE,
            WAKE_PUB, WAKE_PAUSE, WAKE_END, ctypes.sizeof(_rw.DoorC), _rw.DoorC.addr.offset, _rw.DoorC.sent.offset, PauseC.door.offset)


def aside_abi_expected() -> Tuple[int, ...]:
    return (ctypes.sizeof(AsideC), AsideC.stream.offset, AsideC.whole.offset, AsideC.refused.offset)


def abi_expected() -> Tuple[int, ...]:
    return (ABI, ctypes.sizeof(CfgC), ctypes.sizeof(OpsC), ctypes.sizeof(OpC), ctypes.sizeof(ResultC), ctypes.sizeof(TraceC),
            CfgC.cpus.offset, OpC.tag.offset, MAX_OPS, MAX_PROGRAMS, MAX_TAGS)


NATIVE_FN = ctypes.CFUNCTYPE(ctypes.c_int, vp, u64, u64, vp)  # formhp_rl_native_fn(args, user, round, stream)
HOST_FN = ctypes.CFUNCTYPE(ctypes.c_int, vp, u64, u64)  # formhp_rl_host_fn(args, user, round)


# ---------------------------------------------------------------------------------------------------------------------------------
# build + load
# ---------------------------------------------------------------------------------------------------------------------------------
def _csrc_dir() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "layers", "moe", "formhp_csrc")


def _sources() -> Tuple[str, ...]:
    d = _csrc_dir()
    # [0] is the translation unit; the headers only go into the source hash (formhp-statusseite-1109: the status page's writer is header-only)
    return (os.path.join(d, "formhp_round_loop.cpp"), os.path.join(d, "formhp_round_loop.h"), os.path.join(d, "formhp_statuspage.h"))


def _cache_dir() -> str:
    d = os.environ.get("FLLIPER_FORMHP_DOOR_LIB_DIR") or os.path.join(tempfile.gettempdir(), "flliper_formhp_door_lib")
    os.makedirs(d, exist_ok=True)
    return d


def build_library(force: bool = False, out_dir: Optional[str] = None) -> str:
    """``libformhp_round_loop.so`` with g++ (no CUDA header), once per source hash, into the door library cache dir; concurrent
    builders serialise on the dir's file lock (the peer loop's discipline)."""
    srcs = _sources()
    h = hashlib.sha256()
    for p in srcs:
        with open(p, "rb") as f:
            h.update(f.read())
    explicit = out_dir is not None
    out_dir = out_dir or _cache_dir()
    name = f"libformhp_round_loop_{h.hexdigest()[:16]}.so"
    so = os.path.join(out_dir, name)
    if os.path.exists(so) and not force:
        return so
    if not explicit and not force:
        # formhp-runwake-1109 (rule JIT-BUILD=0): the image builds this library (delta_apply.sh: ``python -m flliper.srt.speculative.formhp_round_loop
        # --prebuild DIR``) under its source-hash name; the boot loads that one and never runs g++. Not found = the boot builds it (a JIT-BUILD line, a finding).
        pb = os.path.join(os.environ.get("FLLIPER_FORMHP_PREBUILT_DIR") or "/opt/flliper/prebuilt", name)
        if os.path.exists(pb):
            return pb
        logger.warning("JIT-BUILD start module=formhp_round_loop file=%s (cache miss: no prebuilt .so under %s -- the image build did not run the prebuild, "
                       "or the source changed after it)", name, os.path.dirname(pb))
    with open(os.path.join(out_dir, ".build.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if os.path.exists(so) and not force:
            return so
        cxx = os.environ.get("CXX") or shutil.which("g++")
        if cxx is None:
            raise RoundLoopUnavailable("the C++ round loop needs g++ to build libformhp_round_loop.so; g++ not found")
        tmp = f"{so}.{os.getpid()}.tmp"
        cmd = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread", "-fPIC", "-shared", srcs[0], "-o", tmp]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RoundLoopUnavailable(f"round loop build failed ({' '.join(cmd)}):\n{r.stdout}\n{r.stderr}")
        os.replace(tmp, so)
    return so


def prebuild(out_dir: str) -> str:
    """formhp-runwake-1109 (JIT-BUILD=0): build ``libformhp_round_loop`` (g++ only, no GPU, no CUDA header) into ``out_dir`` under its source-hash name --
    the image build's step, so that the boot finds the file under ``FLLIPER_FORMHP_PREBUILT_DIR`` (default /opt/flliper/prebuilt) and never compiles."""
    os.makedirs(out_dir, exist_ok=True)
    return build_library(force=True, out_dir=out_dir)


_LIB: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()


def lib(path: Optional[str] = None) -> ctypes.CDLL:
    """The loaded library (built on first use), argtypes set, the ctypes mirrors verified against its ABI words. ``ctypes.CDLL``: every
    call releases the GIL (the waits sleep in C++ while the scheduler's other threads run)."""
    global _LIB
    with _LIB_LOCK:
        if _LIB is not None and path is None:
            return _LIB
        L = ctypes.CDLL(path or build_library())
        L.formhp_rl_abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
        L.formhp_rl_abi.restype = ctypes.c_int
        buf = (u64 * 11)()
        if L.formhp_rl_abi(buf, 11) != 11 or tuple(buf) != abi_expected():
            raise RoundLoopUnavailable(f"round loop ABI drift: library {tuple(buf)} python {abi_expected()}")
        L.formhp_rl_create.argtypes = [ctypes.POINTER(CfgC), ctypes.POINTER(OpsC), ctypes.c_char_p, ctypes.c_int]
        L.formhp_rl_create.restype = vp
        L.formhp_rl_set_program.argtypes = [vp, i32, ctypes.POINTER(OpC), i32]
        L.formhp_rl_set_program.restype = ctypes.c_int
        L.formhp_rl_submit.argtypes = [vp, i32, u64, i32]
        L.formhp_rl_submit.restype = ctypes.c_int
        L.formhp_rl_set_stop.argtypes = [vp, u64]
        L.formhp_rl_set_stop.restype = None
        L.formhp_rl_halt.argtypes = [vp]
        L.formhp_rl_halt.restype = None
        L.formhp_rl_next_round.argtypes = [vp]
        L.formhp_rl_next_round.restype = u64
        L.formhp_rl_wait.argtypes = [vp, u64, ctypes.POINTER(ResultC)]
        L.formhp_rl_wait.restype = ctypes.c_int
        L.formhp_rl_trace.argtypes = [vp, u64, ctypes.POINTER(TraceC), ctypes.c_int]
        L.formhp_rl_trace.restype = ctypes.c_int
        L.formhp_rl_stats.argtypes = [vp, ctypes.POINTER(u64), ctypes.c_int]
        L.formhp_rl_stats.restype = ctypes.c_int
        L.formhp_rl_destroy.argtypes = [vp]
        L.formhp_rl_destroy.restype = None
        L.formhp_rl_wait_u64.argtypes = [u64, u64, u64, u64, u64, ctypes.POINTER(u64)]
        L.formhp_rl_wait_u64.restype = ctypes.c_int
        L.formhp_rl_gate_abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
        L.formhp_rl_gate_abi.restype = ctypes.c_int
        gb = (u64 * 8)()
        if L.formhp_rl_gate_abi(gb, 8) != 8 or tuple(gb) != gate_abi_expected():
            raise RoundLoopUnavailable(f"round loop gate ABI drift: library {tuple(gb)} python {gate_abi_expected()}")
        L.formhp_rl_wake_abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
        L.formhp_rl_wake_abi.restype = ctypes.c_int
        wb = (u64 * 13)()
        if L.formhp_rl_wake_abi(wb, 13) != 13 or tuple(wb) != wake_abi_expected():
            raise RoundLoopUnavailable(f"round loop wake ABI drift: library {tuple(wb)} python {wake_abi_expected()}")
        L.formhp_rl_set_wake_fd.argtypes = [vp, ctypes.c_int]
        L.formhp_rl_set_wake_fd.restype = None
        L.formhp_rl_set_door.argtypes = [vp, vp]
        L.formhp_rl_set_door.restype = None
        L.formhp_rl_gate_steady.argtypes = [vp, u64, u64]
        L.formhp_rl_gate_steady.restype = ctypes.c_int
        L.formhp_rl_boundary_request.argtypes = [ctypes.POINTER(SteadyGateC), u64]
        L.formhp_rl_boundary_request.restype = u64
        L.formhp_rl_boundary_clear.argtypes = [ctypes.POINTER(SteadyGateC)]
        L.formhp_rl_boundary_clear.restype = u64
        # S-E1 B2/B4: leave mode, program switch inside a RUN
        L.formhp_rl_gate_retire.argtypes = [ctypes.POINTER(SteadyGateC), u64]
        L.formhp_rl_gate_retire.restype = u64
        L.formhp_rl_gate_take_retired.argtypes = [ctypes.POINTER(SteadyGateC)]
        L.formhp_rl_gate_take_retired.restype = u64
        L.formhp_rl_gate_load.argtypes = [vp, u64, u64]
        L.formhp_rl_gate_load.restype = ctypes.c_int
        L.formhp_rl_set_program_live.argtypes = [vp, i32, ctypes.POINTER(OpC), i32]
        L.formhp_rl_set_program_live.restype = ctypes.c_int
        L.formhp_rl_switch.argtypes = [vp, i32, u64, i32]
        L.formhp_rl_switch.restype = ctypes.c_int
        L.formhp_rl_switch_done.argtypes = [vp]
        L.formhp_rl_switch_done.restype = u64
        L.formhp_rl_cur_program.argtypes = [vp]
        L.formhp_rl_cur_program.restype = i32
        # cxx-dauerschleife-1105 S2a: the built-in affine store (a whitelisted host step of a RUN round)
        L.formhp_rl_host_store_affine.argtypes = [vp, u64, u64]
        L.formhp_rl_host_store_affine.restype = ctypes.c_int
        L.formhp_rl_native_note.argtypes = [vp, u64, u64, vp]
        L.formhp_rl_native_note.restype = ctypes.c_int
        # S-E1 step 3: the COMMIT op
        L.formhp_rl_commit_create.argtypes = [ctypes.POINTER(CommitCfgC), ctypes.c_char_p, ctypes.c_int]
        L.formhp_rl_commit_create.restype = vp
        L.formhp_rl_commit_destroy.argtypes = [vp]
        L.formhp_rl_commit_destroy.restype = None
        L.formhp_rl_commit_push.argtypes = [vp, u32, u64, u64, u64, u64]
        L.formhp_rl_commit_push.restype = ctypes.c_int64
        L.formhp_rl_commit_events.argtypes = [vp, ctypes.POINTER(EventC), ctypes.c_int]
        L.formhp_rl_commit_events.restype = ctypes.c_int
        L.formhp_rl_u32_cas.argtypes = [u64, u32, u32]
        L.formhp_rl_u32_cas.restype = u32
        L.formhp_rl_u32_load.argtypes = [u64]
        L.formhp_rl_u32_load.restype = u32
        L.formhp_rl_u32_store.argtypes = [u64, u32]
        L.formhp_rl_u32_store.restype = None
        L.formhp_rl_commit_mark_dirty.argtypes = [vp]
        L.formhp_rl_commit_mark_dirty.restype = None
        L.formhp_rl_commit_ret_complete.argtypes = [vp, u32]
        L.formhp_rl_commit_ret_complete.restype = None
        L.formhp_rl_commit_stats.argtypes = [vp, ctypes.POINTER(u64), ctypes.c_int]
        L.formhp_rl_commit_stats.restype = ctypes.c_int
        L.formhp_rl_host_commit.argtypes = [vp, u64, u64]
        L.formhp_rl_host_commit.restype = ctypes.c_int
        L.formhp_rl_native_commit_apply.argtypes = [vp, u64, u64, vp]
        L.formhp_rl_native_commit_apply.restype = ctypes.c_int
        # formhp-handbacknopause-1108: the round-head post (the hand-back's commit + land without a pause)
        L.formhp_rl_native_post.argtypes = [vp, u64, u64, vp]
        L.formhp_rl_native_post.restype = ctypes.c_int
        L.formhp_rl_post_apply.argtypes = [vp]
        L.formhp_rl_post_apply.restype = ctypes.c_int
        L.formhp_rl_aside_abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
        L.formhp_rl_aside_abi.restype = ctypes.c_int
        ab = (u64 * 4)()
        if L.formhp_rl_aside_abi(ab, 4) != 4 or tuple(ab) != aside_abi_expected():
            raise RoundLoopUnavailable(f"round loop aside ABI drift: library {tuple(ab)} python {aside_abi_expected()}")
        L.formhp_rl_post_abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
        L.formhp_rl_post_abi.restype = ctypes.c_int
        L.formhp_rl_post_publish.argtypes = [vp, u64]   # formhp-nohalt-1120
        L.formhp_rl_post_publish.restype = u64
        pb = (u64 * 11)()
        if L.formhp_rl_post_abi(pb, 11) != 11 or tuple(pb) != post_abi_expected():
            raise RoundLoopUnavailable(f"round loop post ABI drift: library {tuple(pb)} python {post_abi_expected()}")
        # formhp-h5-1105: stage 1 RING's length wait
        L.formhp_rl_lenwait_abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
        L.formhp_rl_lenwait_abi.restype = ctypes.c_int
        lb = (u64 * 8)()
        if L.formhp_rl_lenwait_abi(lb, 8) != 8 or tuple(lb) != lenwait_abi_expected():
            raise RoundLoopUnavailable(f"round loop length-wait ABI drift: library {tuple(lb)} python {lenwait_abi_expected()}")
        L.formhp_rl_lenwait.argtypes = [ctypes.POINTER(LenWaitC), u64, u64, u64, i32]
        L.formhp_rl_lenwait.restype = ctypes.c_int
        L.formhp_rl_lenwait_note.argtypes = [ctypes.POINTER(LenWaitC), u64, u64]
        L.formhp_rl_lenwait_note.restype = None
        # formhp-statusseite-1109: the live status page (setup only; the layout check is formhp_statuspage._abi_ok -- a drift turns the PAGE off, not the engine)
        L.formhp_rl_status_attach.argtypes = [vp, vp, u64]
        L.formhp_rl_status_attach.restype = ctypes.c_int
        L.formhp_rl_status_ring.argtypes = [vp, u64, u64, u64, u64]
        L.formhp_rl_status_ring.restype = None
        L.formhp_rl_set_program_meta.argtypes = [vp, i32, i32, i32]
        L.formhp_rl_set_program_meta.restype = ctypes.c_int
        L.formhp_rl_status_abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
        L.formhp_rl_status_abi.restype = ctypes.c_int
        L.formhp_rl_status_test_write.argtypes = [vp, u64, u64, i32, u32]
        L.formhp_rl_status_test_write.restype = ctypes.c_int
        if path is None:
            _LIB = L
        return L


# ---------------------------------------------------------------------------------------------------------------------------------
# program builder
# ---------------------------------------------------------------------------------------------------------------------------------
@dataclass
class Op:
    kind: int
    a: int = 0
    b: int = 0
    n: int = 0
    flags: int = 0
    ring_stride: int = 0
    user: int = 0
    tag: int = 0
    name: str = ""
    shift: int = 0  # ring addressing: the slot of round + shift

    def c(self) -> OpC:
        return OpC(int(self.kind), int(self.flags), int(self.a) & 0xFFFFFFFFFFFFFFFF, int(self.b) & 0xFFFFFFFFFFFFFFFF, int(self.n),
                   int(self.ring_stride), int(self.user) & 0xFFFFFFFFFFFFFFFF, int(self.tag), int(self.shift))


@dataclass
class Program:
    """One round as ops. ``keep`` holds the Python objects whose addresses the ops carry (ctypes callbacks, args structs, tensors):
    they live as long as the program."""

    ops: List[Op] = field(default_factory=list)
    keep: List[Any] = field(default_factory=list)
    tags: Dict[int, str] = field(default_factory=dict)
    # formhp-statusseite-1109: what the status page's records of this program say -- its rows (bs; a RUN round takes them from its gate) and kind
    rows: int = 0
    kind: int = 0  # PK_OTHER / PK_DECODE

    def add(self, op: Op) -> "Program":
        if len(self.ops) >= MAX_OPS:
            raise RoundLoopUnavailable(f"program longer than {MAX_OPS} ops")
        self.ops.append(op)
        if op.tag:
            self.tags[op.tag] = op.name or OP_NAMES.get(op.kind, "?")
        return self

    def array(self) -> Any:
        arr = (OpC * max(1, len(self.ops)))()
        for i, op in enumerate(self.ops):
            arr[i] = op.c()
        return arr

    def describe(self) -> str:
        return ",".join(op.name or OP_NAMES.get(op.kind, "?") for op in self.ops)


# ---------------------------------------------------------------------------------------------------------------------------------
# drivers
# ---------------------------------------------------------------------------------------------------------------------------------
class CudaDriver:
    """The driver entry points from libcuda (one process-wide driver: torch's own context), the engine's stream and its order event."""

    NOT_READY = 600
    SYMBOLS = (("ctx_set_current", "cuCtxSetCurrent"), ("graph_launch", "cuGraphLaunch"), ("event_record", "cuEventRecord"),
               ("event_query", "cuEventQuery"), ("event_synchronize", "cuEventSynchronize"), ("stream_wait_event", "cuStreamWaitEvent"),
               ("htod", "cuMemcpyHtoDAsync_v2"), ("dtoh", "cuMemcpyDtoHAsync_v2"), ("dtod", "cuMemcpyDtoDAsync_v2"),
               ("memset32", "cuMemsetD32Async"), ("write64", "cuStreamWriteValue64_v2"))
    ATTR_64BIT_MEMOPS = 122  # CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS

    def __init__(self, device: Any, stream: Any):
        import torch

        self.device = torch.device(device)
        cu = ctypes.CDLL("libcuda.so.1")
        self.cu = cu
        self.ops = OpsC()
        for fld, sym in self.SYMBOLS:
            fn = getattr(cu, sym, None)
            if fn is None:
                raise RoundLoopUnavailable(f"libcuda has no {sym}")
            setattr(self.ops, fld, ctypes.cast(fn, vp).value)
        self.ops.not_ready = self.NOT_READY
        cu.cuCtxGetCurrent.argtypes = [ctypes.POINTER(vp)]
        cu.cuCtxGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
        cu.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            ctx, dev = vp(), ctypes.c_int(-1)
            rc = cu.cuCtxGetCurrent(ctypes.byref(ctx))
            rc2 = cu.cuCtxGetDevice(ctypes.byref(dev)) if rc == 0 and ctx.value else -1
        if rc != 0 or not ctx.value or rc2 != 0:
            raise RoundLoopUnavailable(f"no current CUDA context for {self.device} (cuCtxGetCurrent {rc}, cuCtxGetDevice {rc2})")
        attr = ctypes.c_int(0)
        if cu.cuDeviceGetAttribute(ctypes.byref(attr), self.ATTR_64BIT_MEMOPS, dev.value) != 0 or attr.value != 1:
            raise RoundLoopUnavailable(f"device {dev.value}: 64-bit stream memory ops unsupported (cuStreamWriteValue64)")
        self.ctx = int(ctx.value)
        self.stream_obj = stream
        self.stream = int(stream.cuda_stream)
        self._order_ev = torch.cuda.Event()
        self._order_ev.record(torch.cuda.current_stream(self.device))
        torch.cuda.synchronize(self.device)
        self.order_event = int(self._order_ev.cuda_event)

    def order(self) -> None:
        import torch

        self._order_ev.record(torch.cuda.current_stream(self.device))

    def event(self, blocking: bool = False) -> Tuple[Any, int]:
        """A torch event (kept by the caller) and its raw handle; recorded once so a query before the first round reads 'done'."""
        import torch

        ev = torch.cuda.Event(blocking=blocking)
        ev.record(self.stream_obj)
        return ev, int(ev.cuda_event)

    def take_failed(self) -> Optional[BaseException]:
        return None

    def close(self) -> None:
        pass


_CTX_T = ctypes.CFUNCTYPE(ctypes.c_int, vp)
_LAUNCH_T = ctypes.CFUNCTYPE(ctypes.c_int, vp, vp)
_EVENT_T = ctypes.CFUNCTYPE(ctypes.c_int, vp)
_WAITEV_T = ctypes.CFUNCTYPE(ctypes.c_int, vp, vp, ctypes.c_uint)
_COPY_T = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_ulonglong, ctypes.c_ulonglong, ctypes.c_size_t, vp)
_MEMSET_T = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_ulonglong, ctypes.c_uint, ctypes.c_size_t, vp)
_WRITE64_T = ctypes.CFUNCTYPE(ctypes.c_int, vp, ctypes.c_ulonglong, ctypes.c_ulonglong, ctypes.c_uint)


class HostSimDriver:
    """CPU stand-in of the driver (CPU tests): ONE in-order stream thread. A 'graph exec' is a registered Python callable run on that
    thread; an event is set behind the work queued before it; copies / memsets / the fenced write run in stream order on host memory
    ("device" addresses are host addresses). ``delay_s`` slows every stream item down (the tests' card that is slower than the host)."""

    NOT_READY = 600

    def __init__(self, delay_s: float = 0.0):
        self._q: "queue.SimpleQueue[Any]" = queue.SimpleQueue()
        self._execs: Dict[int, Callable[[], None]] = {}
        self._events: Dict[int, threading.Event] = {}
        self._failed: List[BaseException] = []
        self._lock = threading.Lock()
        self.delay_s = float(delay_s)
        self.log: List[Tuple[Any, ...]] = []  # stream order of executed items (tests)
        self.ctx, self.stream, self.order_event = None, 1, None
        self._cbs = (_CTX_T(lambda ctx: 0), _LAUNCH_T(self._launch), _LAUNCH_T(self._record), _EVENT_T(self._query), _EVENT_T(self._sync),
                     _WAITEV_T(lambda s, e, f: 0), _COPY_T(self._h2d), _COPY_T(self._d2h), _COPY_T(self._d2d), _MEMSET_T(self._memset),
                     _WRITE64_T(self._write64))
        self.ops = OpsC(*[ctypes.cast(cb, vp).value for cb in self._cbs], self.NOT_READY, 0)
        self._th = threading.Thread(target=self._loop, name="formhp-cxxloop-simstream", daemon=True)
        self._th.start()

    def register(self, fn: Callable[[], None]) -> int:
        with self._lock:
            h = len(self._execs) + 101
            self._execs[h] = fn
        return h

    def event(self, blocking: bool = False) -> Tuple[Any, int]:
        with self._lock:
            h = len(self._events) + 1
            e = threading.Event()
            e.set()
            self._events[h] = e
        return e, h

    def _launch(self, ex: Any, _s: Any) -> int:
        fn = self._execs.get(int(ex or 0))
        if fn is None:
            return 400
        self._q.put(("graph", int(ex), fn))
        return 0

    def _record(self, ev: Any, _s: Any) -> int:
        e = self._events.get(int(ev or 0))
        if e is None:
            return 400
        e.clear()
        self._q.put(("record", int(ev), e))
        return 0

    def _query(self, ev: Any) -> int:
        e = self._events.get(int(ev or 0))
        return 400 if e is None else (0 if e.is_set() else self.NOT_READY)

    def _sync(self, ev: Any) -> int:
        e = self._events.get(int(ev or 0))
        if e is None:
            return 400
        e.wait()
        return 0

    def _h2d(self, dst: int, src: int, n: int, _s: Any) -> int:
        self._q.put(("h2d", int(dst), int(src), int(n)))
        return 0

    def _d2h(self, dst: int, src: int, n: int, _s: Any) -> int:
        self._q.put(("d2h", int(dst), int(src), int(n)))
        return 0

    def _d2d(self, dst: int, src: int, n: int, _s: Any) -> int:
        self._q.put(("d2d", int(dst), int(src), int(n)))
        return 0

    def _memset(self, dst: int, v: int, n: int, _s: Any) -> int:
        self._q.put(("memset32", int(dst), int(v), int(n)))
        return 0

    def _write64(self, _s: Any, addr: int, value: int, _flags: int) -> int:
        self._q.put(("write64", int(addr), int(value)))
        return 0

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            try:
                if self.delay_s:
                    time.sleep(self.delay_s)
                kind = item[0]
                if kind == "graph":
                    item[2]()
                elif kind == "record":
                    item[2].set()
                elif kind in ("h2d", "d2h", "d2d"):
                    ctypes.memmove(item[1], item[2], item[3])
                elif kind == "memset32":
                    arr = (ctypes.c_uint32 * item[3]).from_address(item[1])
                    for i in range(item[3]):
                        arr[i] = item[2]
                elif kind == "write64":
                    ctypes.c_uint64.from_address(item[1]).value = item[2]
                self.log.append(tuple(x for x in item if not callable(x) and not isinstance(x, threading.Event)))
            except BaseException as exc:  # noqa: BLE001 -- re-raised by the caller after the round
                with self._lock:
                    self._failed.append(exc)

    def drain(self, timeout_s: float = 5.0) -> None:
        """Wait until the stream ran everything queued so far."""
        done = threading.Event()
        self._q.put(("record", 0, done))
        if not done.wait(timeout_s):
            raise TimeoutError("host-sim stream did not drain")

    def order(self) -> None:
        pass

    def take_failed(self) -> Optional[BaseException]:
        with self._lock:
            f, self._failed = self._failed, []
        return f[0] if f else None

    def close(self) -> None:
        """What was queued still runs, then the stream ends: only behind that may the caller give the memory back (a copy into an unmapped ring ends the process)."""
        self._q.put(None)
        if threading.current_thread() is not self._th:
            self._th.join(5.0)


# ---------------------------------------------------------------------------------------------------------------------------------
# the engine
# ---------------------------------------------------------------------------------------------------------------------------------
def spin_cfg() -> Dict[str, Any]:
    """``FLLIPER_FORMHP_CXXLOOP_SPIN_US`` (300: the engine spins this long on a mapped word before it naps), ``_NAP_US`` (10),
    ``_NAP_MAX_US`` (100, after ``_NAP_GROW_MS`` = 20 ms), ``_SPIN_TIMEOUT_MS`` (30000; a round that never publishes is an error, not
    a hang), ``_CPUS`` (cpulist; "" = unpinned)."""

    def num(name: str, default: float) -> float:
        try:
            return float(_env(name, str(default)))
        except ValueError:
            return float(default)

    cpus: List[int] = []
    for part in _env("FLLIPER_FORMHP_CXXLOOP_CPUS", "").replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return {"spin_ns": int(num("FLLIPER_FORMHP_CXXLOOP_SPIN_US", 300) * 1000), "nap_ns": int(num("FLLIPER_FORMHP_CXXLOOP_NAP_US", 10) * 1000),
            "nap_max_ns": int(num("FLLIPER_FORMHP_CXXLOOP_NAP_MAX_US", 100) * 1000),
            "nap_grow_ns": int(num("FLLIPER_FORMHP_CXXLOOP_NAP_GROW_MS", 20) * 1e6),
            "spin_timeout_ns": int(num("FLLIPER_FORMHP_CXXLOOP_SPIN_TIMEOUT_MS", 30000) * 1e6), "cpus": cpus[:MAX_CPUS]}


class Engine:
    """One round engine (``formhp_rl_create``) + the driver it calls. Every blocking call sleeps in C++ with the GIL released."""

    def __init__(self, driver: Any, ring: int = 8, L: Optional[ctypes.CDLL] = None, **over: Any):
        self.lib = L or lib()
        self.driver = driver
        wake_fd = over.pop("wake_fd", None)   # formhp-runwake-1109: None = the process's engine wake fd (formhp_runwake), -1 = none
        sc = spin_cfg()
        sc.update(over)
        cfg = CfgC()
        cfg.ctx = driver.ctx
        cfg.stream = driver.stream
        cfg.order_event = driver.order_event
        cfg.ring = int(ring)
        cfg.spin_ns, cfg.nap_ns, cfg.nap_max_ns = int(sc["spin_ns"]), int(sc["nap_ns"]), int(sc["nap_max_ns"])
        cfg.nap_grow_ns, cfg.spin_timeout_ns = int(sc["nap_grow_ns"]), int(sc["spin_timeout_ns"])
        cfg.n_cpus = len(sc["cpus"])
        for i, c in enumerate(sc["cpus"]):
            cfg.cpus[i] = int(c)
        self.cfg = cfg
        self.ring = int(ring)
        err = ctypes.create_string_buffer(256)
        self.h = self.lib.formhp_rl_create(ctypes.byref(cfg), ctypes.byref(driver.ops), err, 256)
        if not self.h:
            raise RoundLoopUnavailable(f"formhp_rl_create refused: {err.value.decode(errors='replace')}")
        self.programs: Dict[int, Program] = {}
        self._res = ResultC()
        # formhp-runwake-1109: the engine writes its wake fd (an eventfd the scheduler's poller holds) at a published round, a reached pause and a result
        if wake_fd is None:
            from flliper.srt import formhp_runwake

            wake_fd = formhp_runwake.engine_fd()
        self.wake_fd = int(wake_fd)
        self.lib.formhp_rl_set_wake_fd(self.h, self.wake_fd)
        # review B1: the engine rings the TP peers' doorbells itself at a RUN's end (the pause does it through ``pause.door``): the process's door struct, filled at attach
        from flliper.srt import formhp_runwake as _rw2

        self.lib.formhp_rl_set_door(self.h, ctypes.addressof(_rw2.door()))
        # formhp-statusseite-1109: the live status page -- created once per process and attached here, at setup; the engine thread writes it
        from flliper.srt import formhp_statuspage

        self.status_path = formhp_statuspage.attach(self)

    def _status_meta(self, pid: int, prog: Program) -> None:
        # formhp-statusseite-1109: the program's rows / kind for its status page records (at install, never per round)
        self.lib.formhp_rl_set_program_meta(self.h, int(pid), max(0, int(prog.rows)), int(prog.kind))

    def status_ring(self, ring: Any) -> None:
        """formhp-statusseite-1109: the result ring the status page's accept counts come from (``formhp_cxx_tail.ResultRing``), once at setup."""
        self.lib.formhp_rl_status_ring(self.h, int(ring.host), int(ring.slot_bytes), int(ring.ring), int(ring.off_commit))

    def set_program(self, pid: int, prog: Program) -> None:
        arr = prog.array()
        rc = self.lib.formhp_rl_set_program(self.h, int(pid), arr, len(prog.ops))
        if rc != 0:
            raise RoundLoopUnavailable(f"formhp_rl_set_program({pid}, {prog.describe()}) returned {rc} ({SUBMIT_ERRORS.get(rc, '?')})")
        self._status_meta(pid, prog)
        self.programs[int(pid)] = prog

    def set_program_live(self, pid: int, prog: Program) -> None:
        """S-E1: install a program while a RUN goes on (never the running one nor a pending switch target: E_BUSY)."""
        arr = prog.array()
        rc = self.lib.formhp_rl_set_program_live(self.h, int(pid), arr, len(prog.ops))
        if rc != 0:
            raise RoundLoopUnavailable(f"formhp_rl_set_program_live({pid}, {prog.describe()}) returned {rc} ({SUBMIT_ERRORS.get(rc, '?')})")
        self._status_meta(pid, prog)
        self.programs[int(pid)] = prog

    def switch(self, pid: int, at_round: int, order: bool = False) -> int:
        """S-E1: continue the RUN with program ``pid`` from the first round >= ``at_round`` it has not begun (0 = accepted)."""
        return int(self.lib.formhp_rl_switch(self.h, int(pid), int(at_round), 1 if order else 0))

    def switch_done(self) -> int:
        """Round + 1 of the last program switch of this RUN (0 = none yet)."""
        return int(self.lib.formhp_rl_switch_done(self.h))

    def cur_program(self) -> int:
        return int(self.lib.formhp_rl_cur_program(self.h))

    def order(self) -> None:
        self.driver.order()

    def submit(self, pid: int, round_no: int, run: bool = False) -> int:
        return int(self.lib.formhp_rl_submit(self.h, int(pid), int(round_no), 1 if run else 0))

    def set_stop(self, stop_round: int) -> None:
        self.lib.formhp_rl_set_stop(self.h, int(stop_round))

    def halt(self) -> None:
        self.lib.formhp_rl_halt(self.h)

    def next_round(self) -> int:
        return int(self.lib.formhp_rl_next_round(self.h))

    def wait(self, timeout_s: float) -> Optional[ResultC]:
        if self.lib.formhp_rl_wait(self.h, max(0, int(timeout_s * 1e9)), ctypes.byref(self._res)) != 1:
            return None
        out = ResultC()
        ctypes.memmove(ctypes.byref(out), ctypes.byref(self._res), ctypes.sizeof(ResultC))
        return out

    def run_command(self, pid: int, round_no: int, timeout_s: float = 30.0) -> ResultC:
        rc = self.submit(pid, round_no, run=False)
        if rc != 0:
            raise RoundLoopUnavailable(f"formhp_rl_submit({pid}, {round_no}) returned {rc} ({SUBMIT_ERRORS.get(rc, '?')})")
        r = self.wait(timeout_s)
        if r is None:
            raise RoundLoopUnavailable(f"round engine command {pid}/{round_no} did not end within {timeout_s} s")
        return r

    def trace(self, from_round: int = 0, n: int = TRACE) -> List[TraceC]:
        buf = (TraceC * n)()
        k = self.lib.formhp_rl_trace(self.h, int(from_round), buf, int(n))
        out = []
        for i in range(k):
            t = TraceC()
            ctypes.memmove(ctypes.byref(t), ctypes.byref(buf[i]), ctypes.sizeof(TraceC))
            out.append(t)
        return out

    def stats(self) -> Dict[str, int]:
        buf = (u64 * len(STATS))()
        n = self.lib.formhp_rl_stats(self.h, buf, len(STATS))
        return {STATS[i]: int(buf[i]) for i in range(n)}

    def describe_error(self, r: ResultC) -> str:
        prog = self.programs.get(int(r.program))
        op = prog.ops[r.error_op] if prog is not None and 0 <= r.error_op < len(prog.ops) else None
        name = (op.name or OP_NAMES.get(op.kind, "?")) if op is not None else OP_NAMES.get(int(r.error_kind), "?")
        return (f"round {int(r.round)} op {int(r.error_op)} ({name}) code {int(r.error_code)} "
                f"{ENGINE_ERRORS.get(int(r.error_code), '')}").strip()

    def close(self) -> None:
        if self.h:
            h = self.h
            self.lib.formhp_rl_destroy(h)   # formhp-statusseite-1109: destroy writes CLOSED into the status page after the engine thread's join
            self.h = None
            from flliper.srt import formhp_statuspage

            formhp_statuspage.release_handle(int(h))
        self.driver.close()


def wait_u64(addr: int, want: int, spin_us: float = 300.0, nap_us: float = 10.0, timeout_s: float = 0.0,
             L: Optional[ctypes.CDLL] = None) -> Tuple[bool, int]:
    """The CALLER waits (GIL released) for the mapped u64 at ``addr`` to reach ``want``. Returns (reached, CLOCK_MONOTONIC ns seen)."""
    end = u64(0)
    ok = (L or lib()).formhp_rl_wait_u64(int(addr), int(want), int(spin_us * 1000), int(nap_us * 1000), int(timeout_s * 1e9),
                                         ctypes.byref(end))
    return bool(ok), int(end.value)


# ---------------------------------------------------------------------------------------------------------------------------------
# stage 1 RING: the round's length wait (formhp-h5-1105)
# ---------------------------------------------------------------------------------------------------------------------------------
def lenwait_cfg() -> Dict[str, int]:
    """``FLLIPER_FORMHP_CXXLOOP_RING_*`` (phases: formhp_round_loop.h, stage 1 RING): ``MARGIN_US`` (150: the spin starts this long before
    the predicted arrival), ``SPIN_US`` (400: the GIL-free spin window), ``HOLD_US`` (400: the GIL-HELD spin window instead -- the word
    finds the thread running Python; 0 = GIL-free only), ``NAP_US`` (20), ``NAP_WINDOW_US`` (2000: naps after the window, then the
    event), ``NAP_FAR_US`` (1000: the longest nap before the window), ``FAR_MAX_MS`` (250), ``PCT`` (10: the period percentile of the
    prediction), ``MIN_PERIODS`` (4), ``HOLD_MISS_MAX`` (3) / ``HOLD_PAUSE`` (64: misses in a row that pause the hold for that many
    waits), ``SELFTEST_N`` (64: the first word arrivals of a process re-read after the event), ``SENTINEL_EVERY`` (1024: one such re-read
    per that many arrivals later on; 0 = none), ``EVERY`` (1024: one FORMHP-CXXLOOP stage=ring line per that many waits; 0 = none)."""

    def num(name: str, default: float) -> float:
        try:
            return float(_env(f"FLLIPER_FORMHP_CXXLOOP_RING_{name}", str(default)))
        except ValueError:
            return float(default)

    us = lambda name, d: max(0, int(num(name, d) * 1000))  # noqa: E731
    return {"margin_ns": us("MARGIN_US", 150), "spin_ns": us("SPIN_US", 400), "hold_ns": min(LW_HOLD_MAX_NS, us("HOLD_US", 400)),
            "nap_ns": max(1000, us("NAP_US", 20)), "nap_window_ns": us("NAP_WINDOW_US", 2000), "nap_far_ns": max(2000, us("NAP_FAR_US", 1000)),
            "far_max_ns": max(0, int(num("FAR_MAX_MS", 250) * 1e6)), "pct": min(100, max(0, int(num("PCT", 10)))),
            "min_periods": max(1, int(num("MIN_PERIODS", 4))), "hold_miss_max": max(1, int(num("HOLD_MISS_MAX", 3))),
            "hold_pause": max(0, int(num("HOLD_PAUSE", 64))), "selftest_n": max(0, int(num("SELFTEST_N", 64))),
            "sentinel_every": max(0, int(num("SENTINEL_EVERY", 1024))), "every": max(0, int(num("EVERY", 1024)))}


class CudaWrite64:
    """The fenced stream write of a mapped word (``cuStreamWriteValue64_v2``, flags 0 = a memory fence before the write: everything the
    stream ran before -- the D2H copy of the lengths -- is visible to the host before the word). Called through ``ctypes.PyDLL``: the GIL
    stays with the caller (an async enqueue of a few us must not hand the GIL to another thread on the scheduler's path)."""

    ATTR_64BIT_MEMOPS = CudaDriver.ATTR_64BIT_MEMOPS

    def __init__(self, device: Any):
        import torch

        cu = ctypes.PyDLL("libcuda.so.1")
        fn = getattr(cu, "cuStreamWriteValue64_v2", None)
        if fn is None:
            raise RoundLoopUnavailable("libcuda has no cuStreamWriteValue64_v2")
        fn.argtypes = [vp, ctypes.c_ulonglong, ctypes.c_ulonglong, ctypes.c_uint]
        fn.restype = ctypes.c_int
        cu.cuCtxGetCurrent.argtypes = [ctypes.POINTER(vp)]
        cu.cuCtxGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
        cu.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        with torch.cuda.device(torch.device(device)):
            ctx, dev = vp(), ctypes.c_int(-1)
            rc = cu.cuCtxGetCurrent(ctypes.byref(ctx))
            rc2 = cu.cuCtxGetDevice(ctypes.byref(dev)) if rc == 0 and ctx.value else -1
        if rc != 0 or not ctx.value or rc2 != 0:
            raise RoundLoopUnavailable(f"no current CUDA context for {device} (cuCtxGetCurrent {rc}, cuCtxGetDevice {rc2})")
        attr = ctypes.c_int(0)
        if cu.cuDeviceGetAttribute(ctypes.byref(attr), self.ATTR_64BIT_MEMOPS, dev.value) != 0 or attr.value != 1:
            raise RoundLoopUnavailable(f"device {dev.value}: 64-bit stream memory ops unsupported (cuStreamWriteValue64)")
        self._fn = fn
        self._cu = cu

    def __call__(self, stream: int, dev_addr: int, value: int) -> int:
        return int(self._fn(vp(int(stream) or None), int(dev_addr), int(value), 0))


FE_RING = "cxxloop_ring"
#: the hypothesis: the word is seen by a spin, the thread runs Python again within a few us (held: at once)
FE_RING_TARGET_US = 20.0
FE_RING_PHYSICS_US = 1.0
#: CPU the wait may burn per wait before it is a price the CPU expert stage notices (P0F: the old spin form burned 26.8 ms/round)
FE_RING_SPIN_BUDGET_US = 1000.0


def _fe_ring_verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    from flliper.srt import feature_effect as fe

    edge = f.samples.get("metric", [])
    spin = f.samples.get("spin_us", [])
    c = f.counters
    waits = c.get("waits", 0.0)
    served = c.get("word", 0.0)
    share = served / waits if waits else 0.0
    extra = (f"waits={int(waits)} word_share={fe.fmt(share)} event_nopred={int(c.get('nopred', 0))} event_late={int(c.get('late', 0))} "
             f"event_busy={int(c.get('busy', 0))} hold={int(c.get('hold', 0))} hold_miss={int(c.get('hold_miss', 0))} "
             f"spin_us_p50={fe.fmt(fe.pct(spin, 0.5))} spin_us_p90={fe.fmt(fe.pct(spin, 0.9))} "
             f"edge_us_p90={fe.fmt(fe.pct(edge, 0.9))} selftest_fail={int(c.get('selftest_fail', 0))}")
    if c.get("selftest_fail", 0):
        return "HARM", "a_word_came_before_its_lengths_(stage_off)", extra
    if not waits:
        return "NO_EFFECT", "no_length_wait_in_the_window", extra
    if share < 0.5:
        return "NO_EFFECT", f"only_{fe.fmt(share)}_of_the_waits_ended_on_the_word_(event_fallbacks)", extra
    if spin and fe.pct(spin, 0.5) > FE_RING_SPIN_BUDGET_US:
        return "HARM", f"spin_us_p50_{fe.fmt(fe.pct(spin, 0.5))}_>_budget_{fe.fmt(FE_RING_SPIN_BUDGET_US)}", extra
    if edge and fe.pct(edge, 0.9) > FE_RING_TARGET_US:
        return "IMPL_GAP", f"edge_us_p90_{fe.fmt(fe.pct(edge, 0.9))}_>_target_{fe.fmt(FE_RING_TARGET_US)}_(GIL_hand-back_on_the_edge)", extra
    return "OK", f"edge_us_p90_{fe.fmt(fe.pct(edge, 0.9))}_<=_target", extra


def _fe_ring(edge_us: Optional[float], spin_us: float, counts: Tuple[str, ...]) -> None:
    try:
        from flliper.srt import feature_effect as fe

        if FE_RING not in fe._FEATURES:
            fe.register(FE_RING, "edge_us_word_seen_to_python", FE_RING_TARGET_US, FE_RING_PHYSICS_US,
                        cost="spin_us_per_wait_near_the_publish(+GIL_held<=HOLD_US)", physics_src="one_mapped_read+ctypes_return",
                        verdict_fn=_fe_ring_verdict)
            fe.set_active(FE_RING, 1)
        if edge_us is not None:
            fe.observe(FE_RING, float(edge_us))
        fe.observe(FE_RING, float(spin_us), key="spin_us")
        for k in counts:
            fe.count(FE_RING, k)
    except Exception:  # noqa: BLE001 -- an instrument never breaks the round
        pass


class LenRing:
    """Stage 1 RING (formhp-h5-1105): the length wait of a FutureMap on a mapped word instead of a blocking event.

    ``arm(stream)`` queues the fenced write of the next sequence number on the D2H stream right behind the length copy (the caller
    records its event AFTER it: the event done => the word written); ``wait(want, key, event, pinned, idx)`` returns once the copy behind
    ``want`` landed -- on the word (C++, phases in formhp_round_loop.h) or, whenever the C++ wait hands back (no prediction yet, a late
    round, a refused call), on the caller's event exactly as before. Bit-identical by construction: the bytes the scheduler reads are the
    same pinned mirror written by the same copy; only the way the thread learns that the copy landed changes. Guard: the first
    ``SELFTEST_N`` word arrivals (then one per ``SENTINEL_EVERY``) re-read the mirror after the event -- a difference means the word came
    before its bytes: FORMHP-CXXLOOP SELFTEST FAIL stage=ring, the stage off for the process, the event-synced bytes are the result."""

    def __init__(self, writer: Callable[[int, int, int], int], mem: Any = None, L: Optional[ctypes.CDLL] = None,
                 emit: Optional[Callable[[str], None]] = None, **over: Any):
        self.lib = L or lib()
        name = getattr(self.lib, "_name", None)
        pyl = ctypes.PyDLL(name)  # the same loaded image; its calls keep the GIL (the HOLD spin, the note)
        self._held = pyl.formhp_rl_lenwait
        self._held.argtypes = [ctypes.POINTER(LenWaitC), u64, u64, u64, i32]
        self._held.restype = ctypes.c_int
        self._note = pyl.formhp_rl_lenwait_note
        self._note.argtypes = [ctypes.POINTER(LenWaitC), u64, u64]
        self._note.restype = None
        self._free = self.lib.formhp_rl_lenwait  # ctypes.CDLL: the GIL is released for the wait
        if mem is None:
            from flliper.srt.formhp_capture_gate import CAPTURE_GATE
            from flliper.srt.layers.moe.formhp_door_runtime import HostMemory

            with CAPTURE_GATE.foreign("formhp-cxxloop ring length word"):  # cudaHostAlloc is capture-unsafe beside a recording
                mem = HostMemory(64)
        self.mem = mem
        self.host = int(mem.ptr)
        self.dev = int(mem.dev_ptr)
        self.writer = writer
        cfg = lenwait_cfg()
        cfg.update(over)
        self.cfg = cfg
        self.st = LenWaitC()
        for k in ("margin_ns", "spin_ns", "hold_ns", "nap_ns", "nap_window_ns", "nap_far_ns", "far_max_ns", "pct", "min_periods",
                  "hold_miss_max", "hold_pause"):
            setattr(self.st, k, int(cfg[k]))
        self._p = ctypes.pointer(self.st)
        self.seq = 0
        self.disabled: Optional[str] = None
        self.emit = emit if emit is not None else logger.info
        self._lock = threading.Lock()
        self.arrivals = 0
        self.selftests = {"pass": 0, "fail": 0}
        self.events: Dict[str, int] = {}
        self._win: Dict[str, List[float]] = {"edge_us": [], "edge_hold_us": [], "spin_us": []}
        self._waits = 0
        self._c_prev = [0] * LW_C_N

    @classmethod
    def for_device(cls, device: Any) -> "LenRing":
        return cls(CudaWrite64(device))

    def counters(self) -> Dict[str, int]:
        return {LW_COUNTERS[i]: int(self.st.c[i]) for i in range(len(LW_COUNTERS))}

    def disable(self, why: str) -> None:
        if self.disabled is None:
            self.disabled = why
            logger.error("%s stage=ring OFF for the process: %s (every length wait takes the event again)", MARK, why)

    def arm(self, stream: int) -> int:
        """After the length copy was queued on ``stream``: queue the word write; the wait's ``want`` (0 = no word for this wait)."""
        if self.disabled is not None:
            return 0
        nxt = self.seq + 1
        rc = self.writer(int(stream), self.dev, nxt)
        if rc != 0:
            self.disable(f"cuStreamWriteValue64 returned {rc}")
            return 0
        self.seq = nxt
        return nxt

    def wait(self, want: int, key: int, event: Any, pinned: Any = None, idx: Any = None) -> str:
        """Wait until the copy behind ``want`` landed. Returns where: a word phase (``instant`` / ``far`` / ``spin`` / ``hold`` / ``nap``) or
        ``event:<why>`` (the caller's event, which also raises a CUDA error as before)."""
        if not self._lock.acquire(blocking=False):  # never two waits on one state (the mirror is one buffer anyway)
            event.synchronize()
            self._count_event("busy")
            return "event:busy"
        try:
            r = self._free(self._p, self.host, int(want), int(key), LW_BEGIN)
            if r == LW_NEAR:
                # the GIL is back BEFORE the word: the HOLD spin keeps it (bounded by the hold window, clamped in C++)
                r = self._held(self._p, self.host, int(want), int(key), LW_HOLD)
                if r == LW_HOLD_MISS:
                    r = self._free(self._p, self.host, int(want), int(key), LW_CONT)
            if r == LW_ARRIVED:
                t_py = time.monotonic_ns()
                phase = LW_AT.get(int(self.st.phase), "?")
                edge_us = max(0, t_py - int(self.st.end_ns)) / 1e3
                self.arrivals += 1
                if pinned is not None and self._check_due():
                    self._selftest(event, pinned, idx)
                self._account(phase, edge_us)
                return phase
            why = {LW_LATE: "late", LW_NOPRED: "nopred"}.get(int(r), "bad")
            event.synchronize()
            self._note(self._p, int(key), time.monotonic_ns())
            self._count_event(why)
            return "event:" + why
        finally:
            self._lock.release()

    # ---- guard + instruments --------------------------------------------------------------------------------------------------
    def _check_due(self) -> bool:
        n = self.arrivals
        if n <= int(self.cfg["selftest_n"]):
            return True
        se = int(self.cfg["sentinel_every"])
        return se > 0 and n % se == 0

    def _selftest(self, event: Any, pinned: Any, idx: Any) -> None:
        import torch

        seen = pinned[idx].clone() if idx is not None else pinned.clone()
        event.synchronize()
        final = pinned[idx] if idx is not None else pinned
        if torch.equal(seen, final):
            self.selftests["pass"] += 1
            if self.selftests["pass"] == 1:
                self.emit(f"{MARK} SELFTEST PASS stage=ring: the lengths read at the word equal the lengths after the event "
                          f"(rows={int(seen.numel())}; checks: first {int(self.cfg['selftest_n'])} arrivals, then 1/"
                          f"{int(self.cfg['sentinel_every'])})")
            return
        self.selftests["fail"] += 1
        _fe_ring(None, 0.0, ("selftest_fail",))
        logger.error("%s SELFTEST FAIL stage=ring: the word came before its lengths (at the word %s, after the event %s) -- the event-synced "
                     "lengths are the result", MARK, seen.tolist()[:8], final.tolist()[:8])
        self.disable("selftest: a word before its lengths")

    def _count_event(self, why: str) -> None:
        self.events[why] = self.events.get(why, 0) + 1
        self._waits += 1
        _fe_ring(None, self._spin_delta_us(), ("waits", why))
        self._tick()

    def _spin_delta_us(self) -> float:
        i = 11  # FORMHP_RL_LW_C_SPIN_NS
        cur = int(self.st.c[i])
        d = cur - self._c_prev[i]
        self._c_prev[i] = cur
        return d / 1e3

    def _account(self, phase: str, edge_us: float) -> None:
        spin_us = self._spin_delta_us()
        self._waits += 1
        (self._win["edge_hold_us"] if phase == "hold" else self._win["edge_us"]).append(edge_us)
        self._win["spin_us"].append(spin_us)
        _fe_ring(edge_us, spin_us, ("waits", "word", phase))
        self._tick()

    def _tick(self) -> None:
        every = int(self.cfg["every"])
        if every <= 0 or self._waits % every != 0:
            return
        self.emit(self.line())
        for v in self._win.values():
            v.clear()

    def line(self) -> str:
        def q(vals: List[float], p: float) -> str:
            if not vals:
                return "-"
            s = sorted(vals)
            return f"{s[min(len(s) - 1, int(p * (len(s) - 1) + 0.5))]:.1f}"

        c = self.counters()
        word = sum(c[k] for k in ("instant", "far", "spin", "hold", "nap"))
        ev = ",".join(f"{k}:{v}" for k, v in sorted(self.events.items())) or "-"
        e, eh, sp = self._win["edge_us"], self._win["edge_hold_us"], self._win["spin_us"]
        return (f"{MARK} stage=ring waits={c['waits'] + self.events.get('busy', 0)} word={word} (instant={c['instant']} far={c['far']} "
                f"spin={c['spin']} hold={c['hold']} nap={c['nap']}) event={ev} hold_miss={c['hold_miss']} hold_paused={c['hold_paused']} "
                f"naps={c['naps']} spin_ms={c['spin_ns'] / 1e6:.1f} held_ms={c['hold_ns'] / 1e6:.1f} keys={c['keys']} "
                f"edge_us p50/p90/max={q(e, 0.5)}/{q(e, 0.9)}/{q(e, 1.0)} (n={len(e)}) held_edge_us p50/max={q(eh, 0.5)}/{q(eh, 1.0)} "
                f"(n={len(eh)}) spin_us_per_wait p50/p90={q(sp, 0.5)}/{q(sp, 0.9)} selftest={self.selftests['pass']}/"
                f"{self.selftests['pass'] + self.selftests['fail']} disabled={self.disabled or '-'}")

    def close(self) -> None:
        try:
            self.mem.close()
        except Exception:  # noqa: BLE001
            pass


class AffineStoreC(ctypes.Structure):  # FormhpRlAffineStore (cxx-dauerschleife-1105 S2a)
    _fields_ = [("addr", u64), ("stride", u64), ("mod", u64), ("mul", u64), ("add", u64), ("round_add", u64), ("stores", u64)]


def affine_store_fn(L: Optional[ctypes.CDLL] = None) -> int:
    return int(ctypes.cast((L or lib()).formhp_rl_host_store_affine, vp).value)


def affine_store_op(st: AffineStoreC, name: str = "host.store_affine", L: Optional[ctypes.CDLL] = None) -> Op:
    """One u64 store per round (``st`` must outlive the program: keep it in Program.keep): r = round + round_add;
    *(addr + (r % mod) * stride) = r * mul + add. A HOST op with a built-in C function -- no Python, no sync."""
    if int(st.mod) < 1 or int(st.addr) == 0 or int(st.addr) & 7:
        raise RoundLoopUnavailable(f"affine store: mod {int(st.mod)} / addr 0x{int(st.addr):x} (8-byte aligned, mod >= 1)")
    return Op(OP_HOST, a=affine_store_fn(L), b=ctypes.addressof(st), name=name)


class PauseC(ctypes.Structure):  # FormhpRlPause (formhp_round_loop.h, cxx-dauerschleife-1105 §14; formhp-runwake-1109: the wake fields)
    _fields_ = [("req", u64), ("at", u64), ("resume", u64), ("timeout_ns", u64), ("waits", u64), ("wait_ns", u64),
                ("wake_fd1", i32), ("pad_", i32), ("ring_host", u64), ("slot_bytes", u64), ("ring_n", u64), ("consumed", u64), ("wakes", u64),
                ("door", u64)]


def pause_fn(L: Optional[ctypes.CDLL] = None) -> int:
    return int(ctypes.cast((L or lib()).formhp_rl_host_pause, vp).value)


def pause_op(p: PauseC, L: Optional[ctypes.CDLL] = None) -> Op:
    """The built-in round-boundary pause (``p`` must outlive the program: keep it in Program.keep): a HOST op with a C function -- the
    first round >= ``p.req`` waits before any of its ops until ``p.resume`` >= round + 1 (no Python, no stream op)."""
    return Op(OP_HOST, a=pause_fn(L), b=ctypes.addressof(p), name="run.pause")


POST_ITEMS = 8  # FORMHP_RL_POST_ITEMS


class PostItemC(ctypes.Structure):  # FormhpRlPostItem (formhp-handbacknopause-1108)
    _fields_ = [("dst", u64), ("src", u64), ("bytes", u64), ("graph", u64)]


class PostC(ctypes.Structure):  # FormhpRlPost (formhp-handbacknopause-1108, stamp fields: formhp-round-stamp-1111 step 2)
    _fields_ = [("seq", u64), ("done", u64), ("round", u64), ("ops", u64), ("stream", u64), ("event", u64), ("n", u64), ("posts", u64),
                ("by_python", u64), ("errors", u64), ("last_rc", ctypes.c_int64), ("ns_max", u64), ("ns_sum", u64),
                ("at_round", u64), ("late", u64), ("deferred", u64), ("item", PostItemC * POST_ITEMS),
                # formhp-nohalt-1120: the HELD post's words, behind item[] (every older offset stands; sizeof names an old library)
                ("head", u64), ("holds", u64), ("hold_ns", u64), ("hold_ns_max", u64), ("hold_limit_ns", u64), ("voided", u64)]


#: formhp-nohalt-1120: the bits of ``PostC.at_round`` (FORMHP_RL_POST_* in formhp_round_loop.h) -- the round is the low 61 bits
POST_STRICT = 1 << 63
POST_HELD = 1 << 62
POST_VOID = 1 << 61
POST_ROUND_MASK = (1 << 61) - 1


def post_abi_expected() -> Tuple[int, ...]:
    """review handbacknopause-1108 A8: sizes, the item count and the offsets of the scalar fields (their order) and of an item's graph;
    formhp-round-stamp-1111 step 2 adds the stamp field and its late word (11 entries)."""
    return (ctypes.sizeof(PostC), ctypes.sizeof(PostItemC), POST_ITEMS, PostC.item.offset, PostC.done.offset, PostC.ops.offset, PostC.event.offset,
            PostC.n.offset, PostItemC.graph.offset, PostC.at_round.offset, PostC.late.offset)


def post_fn(L: Optional[ctypes.CDLL] = None) -> int:
    return int(ctypes.cast((L or lib()).formhp_rl_native_post, vp).value)


def post_op(p: PostC, L: Optional[ctypes.CDLL] = None) -> Op:
    """formhp-handbacknopause-1108: the round-head post (``p`` must outlive the program: keep it in Program.keep) -- a NATIVE op with a C function behind the
    steady gate: a post Python completed (``seq`` > ``done``) is issued on the engine's stream at this round's head (H2D + graph launches + the event), else
    two loads. No Python, no host wait, no pause."""
    return Op(OP_NATIVE, a=post_fn(L), b=ctypes.addressof(p), name="run.post")


def post_apply(p: PostC, L: Optional[ctypes.CDLL] = None) -> int:
    """Issue a pending post from Python -- ONLY where no engine op of a RUN can run (a pause, a RUN's end). 1 = issued, 0 = nothing pending, < 0 = error."""
    return int((L or lib()).formhp_rl_post_apply(ctypes.addressof(p)))


def gate_load_fn(L: Optional[ctypes.CDLL] = None) -> int:
    return int(ctypes.cast((L or lib()).formhp_rl_gate_load, vp).value)


def gate_load_op(gl: GateLoadC, L: Optional[ctypes.CDLL] = None) -> Op:
    """S-E1: the successor program's FIRST op (FIRST_ONLY): the composition's gate parameters over the live gate (``gl`` + both gates must outlive the program)."""
    return Op(OP_HOST, a=gate_load_fn(L), b=ctypes.addressof(gl), flags=F_FIRST_ONLY, name="run.gate_load")


# ---- S-E1 step 3: the COMMIT op (formhp_round_loop.h "COMMIT"; s-e3-schnittstelle C.2-C.5) ----------------------------------------------------------
CMD_SWITCH, CMD_LEND, CMD_RETURN, CMD_MAP = 1, 2, 3, 4
EV_APPLIED, EV_LENT, EV_RETURNED, EV_ERROR, EV_WARN = 1, 2, 3, 4, 5
EV_NAMES = {EV_APPLIED: "APPLIED", EV_LENT: "LENT", EV_RETURNED: "RETURNED", EV_ERROR: "ERROR", EV_WARN: "WARN"}
TIER_HOST = 0   # the LENT code is formhp_placement.lent_tier(n_peers): handed to Commit (lent_code / tier_map)
CM_SNAPS = 8
COMMIT_STATS = ("commits", "switch", "lend", "return", "map_refused", "lend_entries", "discarded", "waits", "discard_spin_ns", "ret_applied", "ret_skipped",
                "ret_pending", "snaps", "errors", "commit_ns_max", "commit_ns_sum", "events_dropped", "open_ret_gen", "slot_mismatch", "redo", "epoch", "calls", "lend_norow", "pending", "spin_slow", "lent_cells", "lease")


class LendEntryC(ctypes.Structure):  # FormhpRlLendEntry (8 bytes)
    _fields_ = [("layer", ctypes.c_uint8), ("kind", ctypes.c_uint8), ("expert", ctypes.c_uint16), ("slot", ctypes.c_int16), ("reserved", ctypes.c_uint16)]


class LendDeltaC(ctypes.Structure):  # FormhpRlLendDelta
    _fields_ = [("magic", u32), ("epoch", u32), ("lend_gen", u32), ("n_entries", u32), ("ws_ptr", u64), ("ws_bytes", u64), ("entries", vp)]


class RetEntryC(ctypes.Structure):  # FormhpRlRetEntry (12 bytes)
    _pack_ = 1
    _fields_ = [("layer", ctypes.c_uint8), ("pad", ctypes.c_uint8), ("expert", ctypes.c_uint16), ("slot", ctypes.c_int16), ("chunk", ctypes.c_uint16), ("nbytes", u32)]


class RetListC(ctypes.Structure):  # FormhpRlRetList
    _fields_ = [("magic", u32), ("ret_gen", u32), ("lend_gen", u32), ("n_entries", u32), ("n_chunks", u32), ("pad", u32), ("entries", vp)]


class CommitCfgC(ctypes.Structure):  # FormhpRlCommitCfg
    _fields_ = [("engine", vp), ("ops", vp), ("gate", vp), ("layers", i32), ("experts", i32), ("tier_of", u64), ("slot_of", u64), ("lend_gen_of", u64),
                ("dev_tier", u64), ("dev_slot", u64), ("dev_lend", u64), ("snap_base", u64), ("snap_stride", u64), ("land_gen", u64),
                ("chunk_state", u64), ("chunk_event", u64), ("n_chunks", u32), ("scan_budget", u32), ("spin_limit_ns", u64),
                ("cpu_row", u64), ("dev_cpu_row", u64), ("row_of", u64), ("lent_code", u32), ("pad2_", u32), ("ret_gen_open", u64), ("strict_lent", u32), ("mutant", u32)]


class EventC(ctypes.Structure):  # FormhpRlEvent
    _fields_ = [("seq", u64), ("type", u32), ("pad", u32), ("round", u64), ("a", u64), ("b", u64), ("c", u64), ("d", u64)]


CH_PENDING, CH_CLAIMED, CH_DISCARDED, CH_ISSUED = 0, 1, 2, 3
GEN_MASK = 0x3FFFFF


def chunk_word(gen: int, state: int) -> int:
    """s-e3 C.16: the u32 chunk-state word = (ret_gen & 0x3FFFFF) << 2 | state; every CAS compares the WHOLE word with the generation of the list it means."""
    return ((int(gen) & GEN_MASK) << 2) | (int(state) & 3)


def u32_cas(addr: int, expected: int, desired: int, L: Optional[ctypes.CDLL] = None) -> int:
    """The copier's / the tests' atomic compare-and-swap on a chunk word (seq_cst, the same one the commit op uses); returns the word observed (== expected: swapped)."""
    return int((L or lib()).formhp_rl_u32_cas(int(addr), int(expected) & 0xFFFFFFFF, int(desired) & 0xFFFFFFFF))


def lend_delta(entries: Sequence[Tuple[int, int, int]], lend_gen: int, epoch: int = 0, ws_ptr: int = 0, ws_bytes: int = 0) -> Tuple[LendDeltaC, Any]:
    """A LendDelta over ``entries`` = [(layer, expert, slot)] (s-e3 C.2). Returns (delta, entries array): keep both alive until the APPLIED event."""
    arr = (LendEntryC * max(1, len(entries)))()
    for i, (l, e, sl) in enumerate(entries):
        arr[i].layer, arr[i].kind, arr[i].expert, arr[i].slot = int(l), 1, int(e), int(sl)
    d = LendDeltaC(0x444E454C, int(epoch), int(lend_gen), len(entries), int(ws_ptr), int(ws_bytes), ctypes.addressof(arr))
    return d, arr


def ret_list(entries: Sequence[Tuple[int, int, int, int]], ret_gen: int, lend_gen: int, n_chunks: int = 0) -> Tuple[RetListC, Any]:
    """A RetList over ``entries`` = [(layer, expert, slot, chunk)] in the order R formed the chunks (hottest first). Keep both alive until RETURNED."""
    arr = (RetEntryC * max(1, len(entries)))()
    for i, (l, e, sl, ch) in enumerate(entries):
        arr[i].layer, arr[i].expert, arr[i].slot, arr[i].chunk = int(l), int(e), int(sl), int(ch)
    r = RetListC(0x4C544552, int(ret_gen), int(lend_gen), len(entries), int(n_chunks or (max((x[3] for x in entries), default=-1) + 1)), 0, ctypes.addressof(arr))
    return r, arr


class Commit:
    """The COMMIT op's handle (one per engine + RunDriver). ``gate`` = the driver's SteadyGateC (its ``epoch`` is E), ``tables`` = numpy-free raw addresses
    of the LIVE map mirrors (tier u8, slot i16, lend_gen u32, each layers x experts) -- the op is their only writer from here on. Events are drained by
    :meth:`events` (the scheduler thread, O(events)); :meth:`push` is O(1)."""

    def __init__(self, engine: Any, gate: SteadyGateC, driver_ops: Any, *, layers: int = 0, experts: int = 0, tier_of: int = 0, slot_of: int = 0,
                 lend_gen_of: int = 0, dev_tier: int = 0, dev_slot: int = 0, dev_lend: int = 0, snap_base: int = 0, snap_stride: int = 0,
                 land_gen: int = 0, chunk_state: int = 0, chunk_event: int = 0, n_chunks: int = 0, scan_budget: int = 0, spin_limit_ns: int = 0,
                 cpu_row: int = 0, dev_cpu_row: int = 0, row_of: int = 0, lent_code: int = 0, tier_map: Any = None, ret_gen_open: int = 0, strict_lent: bool = True, mutant: int = 0, L: Optional[ctypes.CDLL] = None):
        self.L = L or engine.lib
        self.engine, self.gate, self.ops = engine, gate, driver_ops
        self.tier_map = tier_map          # the ExpertTierMap whose ``lent_active`` this op keeps (set at a lend's push, cleared when no cell is on loan any more)
        self.lent_code = int(lent_code or getattr(tier_map, "lent_code", 0) or 0)
        cfg = CommitCfgC(engine.h, ctypes.addressof(driver_ops), ctypes.addressof(gate), int(layers), int(experts), int(tier_of), int(slot_of), int(lend_gen_of),
                         int(dev_tier), int(dev_slot), int(dev_lend), int(snap_base), int(snap_stride), int(land_gen), int(chunk_state), int(chunk_event),
                         int(n_chunks), int(scan_budget), int(spin_limit_ns), int(cpu_row), int(dev_cpu_row), int(row_of), self.lent_code, 0, int(ret_gen_open), 1 if strict_lent else 0, int(mutant))
        err = ctypes.create_string_buffer(256)
        self.h = self.L.formhp_rl_commit_create(ctypes.byref(cfg), err, 256)
        if not self.h:
            raise RoundLoopUnavailable(f"commit: {err.value.decode(errors='replace')}")
        self.cfg = cfg
        # what the engine reads until its event arrives: ('lend', seq) -> (delta, entries) until APPLIED(seq); ('ret', ret_gen) -> (list, entries) until RETURNED(ret_gen) (a protected list
        # lives to its copier's complete). NEVER trimmed by age: a full table is a named line + a counter, never a silent release.
        self._keep: Dict[Any, Any] = {}
        self.keep_limit = 4096
        self.keep_peak = 0
        self.keep_overflow = 0
        self.log: List[EventC] = []      # every drained event (instrument, bounded)
        self._buf = (EventC * 64)()

    def ops_pair(self) -> List[Op]:
        """[COMMIT host op (first op of the round), apply native op (behind the gate)] -- ``RunDriver.install`` places them."""
        return [self.host_op(), self.apply_op()]

    def host_op(self) -> Op:
        return Op(OP_HOST, a=int(ctypes.cast(self.L.formhp_rl_host_commit, vp).value), b=int(self.h), name="run.commit")

    def apply_op(self) -> Op:
        return Op(OP_NATIVE, a=int(ctypes.cast(self.L.formhp_rl_native_commit_apply, vp).value), b=int(self.h), name="run.commit_apply")

    def push(self, type_: int, a: int = 0, b: int = 0, at_round: int = 0, d: int = 0, keep: Any = None) -> int:
        """One prepared command; its seq (> 0) or -1 = the ring is full (the caller tries again at its next iteration, never waits)."""
        seq = int(self.L.formhp_rl_commit_push(self.h, int(type_), int(a), int(b), int(at_round), int(d)))
        if seq > 0 and keep is not None:
            key = ("ret", int(keep[0].ret_gen)) if type_ == CMD_RETURN else ("lend", seq)
            self._keep[key] = keep
            self.keep_peak = max(self.keep_peak, len(self._keep))
            if len(self._keep) > self.keep_limit:
                self.keep_overflow += 1
                if self.keep_overflow == 1 or self.keep_overflow % 256 == 0:
                    logger.error("%s DEFECT commit_keep_full n=%d entries=%d limit=%d (the commit's lists / deltas are held until their event: nothing is released early; a list whose "
                                 "RETURNED never comes -- a copier that never completes -- is the cause)", MARK, self.keep_overflow, len(self._keep), self.keep_limit)
        return seq

    def push_switch(self, pid: int, flags: int = 0, at_round: int = 0) -> int:
        return self.push(CMD_SWITCH, int(pid), int(flags), int(at_round))

    def push_lend(self, delta: LendDeltaC, entries: Any, at_round: int = 0) -> int:
        tm = self.tier_map
        if tm is not None and not (getattr(tm, "lent_enabled", False) and getattr(tm, "lent_decode_ready", False)):
            # S-E3 Sitz K, hard gate (07.11.): the captured decode window has NO GPU path for a LENT row yet -- its lookups would contribute nothing (silently wrong tokens). A lend
            # through the commit way is refused by name until the boot says the classify kernels carry the LENT row (``lent_enabled``) AND the window's spin-on-landing path stands
            # (``lent_decode_ready``, set by the GPU-tested decode path, never by this op)
            self.lend_refused = getattr(self, "lend_refused", 0) + 1
            if self.lend_refused == 1 or self.lend_refused % 256 == 0:
                logger.error("%s DEFECT commit_lend_disabled lent_enabled=%s lent_decode_ready=%s n=%d (no lend through the commit way before the decode path for LENT stands)",
                             MARK, getattr(tm, "lent_enabled", False), getattr(tm, "lent_decode_ready", False), self.lend_refused)
            return -3
        if self.tier_map is not None:
            self.tier_map.lent_active = True      # conservative: BEFORE the commit can apply it (a classify that runs in between must already carry the lent mask)
        return self.push(CMD_LEND, ctypes.addressof(delta), 0, at_round, keep=(delta, entries))

    def push_return(self, lst: RetListC, entries: Any, at_round: int = 0) -> int:
        return self.push(CMD_RETURN, ctypes.addressof(lst), 0, at_round, keep=(lst, entries))

    def pending(self) -> bool:
        """A snapshot H2D / GL-1 wait is decided but not issued (the round that decided it was declined by the gate): :meth:`RunDriver.flush_commit` carries it out."""
        return bool(self.stats().get("pending", 0))

    def mark_dirty(self) -> None:
        """The mirrors were edited from outside (the cascade's pause commit): the next commit snapshots them to the device tables and counts one epoch."""
        self.L.formhp_rl_commit_mark_dirty(self.h)

    def ret_complete(self, ret_gen: int) -> None:
        self.L.formhp_rl_commit_ret_complete(self.h, int(ret_gen))

    def events(self) -> List[EventC]:
        out: List[EventC] = []
        while True:
            n = int(self.L.formhp_rl_commit_events(self.h, self._buf, len(self._buf)))
            for i in range(n):
                e = EventC()
                ctypes.memmove(ctypes.addressof(e), ctypes.addressof(self._buf[i]), ctypes.sizeof(EventC))
                out.append(e)
            if n < len(self._buf):
                break
        for e in out:       # the engine is done with these (their events are FIFO behind the work): release
            if int(e.type) == EV_APPLIED and int(e.b) == CMD_LEND:
                self._keep.pop(("lend", int(e.seq)), None)
            elif int(e.type) == EV_RETURNED and int(e.c) in (0, 0xFFFFFFFF):
                # nothing pending (done) or superseded-and-dropped; a list reported with entries still pending STAYS open in the engine: its arrays stay held
                self._keep.pop(("ret", int(e.a)), None)
        self.log.extend(out)
        if len(self.log) > 1024:
            del self.log[:512]
        if self.tier_map is not None and out and any(int(e.type) in (EV_LENT, EV_RETURNED) for e in out):
            self.tier_map.lent_active = bool(self.stats().get("lent_cells", 0))   # no cell on loan (and no lend pushed since): classify is exactly what it was
        return out

    def stats(self) -> Dict[str, int]:
        arr = (u64 * len(COMMIT_STATS))()
        n = int(self.L.formhp_rl_commit_stats(self.h, arr, len(COMMIT_STATS)))
        return {COMMIT_STATS[i]: int(arr[i]) for i in range(max(0, n))}

    def close(self) -> None:
        if self.h:
            self.L.formhp_rl_commit_destroy(self.h)
            self.h = None


def steady_gate_op(gate: SteadyGateC, L: Optional[ctypes.CDLL] = None) -> Op:
    """The built-in steady gate as the first op of a RUN program (``gate`` must outlive the program: keep it in Program.keep)."""
    fn = ctypes.cast((L or lib()).formhp_rl_gate_steady, vp).value
    return Op(OP_GATE, a=int(fn), b=ctypes.addressof(gate), name="gate.steady")


# ---- cxx-dauerschleife-1105 S2b (PLE in the RUN): the built-in ROUND NOTE (formhp_round_loop.h FormhpRlNote) -------------------------
NOTE_FDS, NOTE_BYTES, NOTE_RING = 64, 64, 256


class NoteSlotC(ctypes.Structure):  # FormhpRlNoteSlot
    _fields_ = [("note", u64), ("msg", ctypes.c_uint8 * NOTE_BYTES)]


class NoteC(ctypes.Structure):  # FormhpRlNote
    _fields_ = [("fds", i32 * NOTE_FDS), ("nfds", i32), ("len", i32), ("msg", ctypes.c_uint8 * NOTE_BYTES), ("seq_off", u64),
                ("seq_add", u64), ("launch_host", u64), ("event_record", u64), ("stream_wait", u64), ("side_stream", u64), ("event", u64),
                ("posts", u64), ("refused", u64), ("pos", u64), ("ring", NoteSlotC * NOTE_RING)]


def note_op(note: NoteC, name: str = "native.note", L: Optional[ctypes.CDLL] = None) -> Op:
    """A NATIVE op that sends ``note.msg`` with the u64 at ``seq_off`` = round + ``seq_add`` to ``note.fds`` once the round's stream work
    queued before it has completed (``note`` must outlive the program: keep it in Program.keep)."""
    if int(note.len) <= 0 or int(note.len) > NOTE_BYTES or int(note.seq_off) + 8 > int(note.len) or not 0 < int(note.nfds) <= NOTE_FDS:
        raise RoundLoopUnavailable(f"round note: len {int(note.len)} seq_off {int(note.seq_off)} nfds {int(note.nfds)}")
    fn = ctypes.cast((L or lib()).formhp_rl_native_note, vp).value
    return Op(OP_NATIVE, a=int(fn), b=ctypes.addressof(note), name=name)


# ---- qwen-v100-1223 (FORMHP-GDN-ASIDE): a graph of the round on a stream of its own (formhp_round_loop.h FormhpRlAside) ---------------------------------
class AsideC(ctypes.Structure):  # FormhpRlAside
    _fields_ = [("graph_launch", u64), ("event_record", u64), ("stream_wait", u64), ("stream", u64), ("go", u64), ("done", u64), ("beside", u64), ("here", u64), ("whole", u64),
                ("rounds_beside", u64), ("rounds_whole", u64), ("refused", u64)]


def aside_op(args: AsideC, name: str = "native.aside", L: Optional[ctypes.CDLL] = None) -> Op:
    """A NATIVE op: ``beside`` on ``args.stream`` behind what the round's stream holds so far, ``here`` on the round's stream; with ``args.stream`` 0 ``whole`` on the round's stream.
    ``args`` must outlive the program (Program.keep); its ``stream`` may be rewritten while a RUN goes on."""
    fn = ctypes.cast((L or lib()).formhp_rl_native_aside, vp).value
    return Op(OP_NATIVE, a=int(fn), b=ctypes.addressof(args), name=name)


if __name__ == "__main__":   # formhp-runwake-1109: ``python -m flliper.srt.speculative.formhp_round_loop --prebuild DIR`` (delta_apply.sh)
    import argparse
    import sys

    _ap = argparse.ArgumentParser(description="build libformhp_round_loop into a directory (the image's prebuild)")
    _ap.add_argument("--prebuild", metavar="DIR", required=True)
    _a = _ap.parse_args()
    _so = prebuild(_a.prebuild)
    print(f"{MARK} prebuilt {_so}")
    sys.exit(0 if os.path.exists(_so) else 1)
