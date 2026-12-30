# SPDX-License-Identifier: Apache-2.0
"""Form B spin-door runtime, Python side (WP15c: loader, mailbox memory, CPU-tier wiring, epoch restart).

What this module is
-------------------
WP15a built the C++ poller (``formhp_csrc/formhp_door_poller.cpp``) and the CUDA door kernels; WP5 built the AVX2 NVFP4
CPU tier (``formhp_cpu_tier.CpuTier`` over ``csrc/formhp_nvfp4_avx2.cpp``). This module is the glue between them that needs
no GPU:

* :func:`build_poller_library` / :func:`poller_lib` -- builds ``libformhp_door_poller.so`` through the Makefile next to the
  sources (``make POLLER_SO=<cache>/...``, g++ fallback), cached by source hash, one build under a file lock, and loads it
  with ctypes. The ctypes structs below are the ONE Python mirror of ``FormhpPollerCfg/Status/TierCall``; the library
  reports its ``sizeof``s (``formhp_poller_abi``) and the loader refuses a drift.
* :class:`HostMemory` / :class:`DoorBlock` -- the mailbox memory: ``cudaHostAlloc(Portable|Mapped)`` when CUDA is present
  (device pointer via ``cudaHostGetDevicePointer``), a plain page-aligned ``mmap`` with the same layout otherwise (CPU tests).
  One block holds the group's abort-mirror lines and every door's :class:`~formhp_door.MailboxLayout`.
* :class:`Door`, :class:`LayerDoor` -- per-door and per-layer views (seq of (round, layer), slot addresses, the endpoint
  spec the GPU launcher bakes into the capture, the decoded abort record).
* :class:`DoorCpuTier` -- binds a :class:`CpuTier` (the per-CCD pools) to a C++ *tier adapter* (``formhp_door_tier_fn`` in
  ``csrc/formhp_nvfp4_avx2.cpp``) that IS the poller's ``FormhpCpuTierFn``: it turns one door request into one batched
  (rows, expert) AVX2 NVFP4 run, applies the routing weights and writes the f32 partial rows. It never calls into Python
  (no GIL on the poller thread). Experts are registered per (layer, expert id).
* :class:`DoorRuntime` -- builds doors + tiers + pollers, runs them, reports status, and implements the **epoch restart**.

Topology (WP15a said "pool = one poller per CCD pool / door"; the choice is made here and stated)
----------------------------------------------------------------------------------------------
``topology="shared"`` (DEFAULT): ONE door, ONE poller thread, ONE :class:`CpuTier` spanning every active CCD. For each request
the poller calls the adapter, which runs the group: both phases of every expert are cut at BYTE positions over the pools
(equal bytes on two equal CCDs, WP5's planner), the pools synchronise between the gate/up and the down phase inside the C++
group, and the poller publishes ``DONE`` once, AFTER BOTH pools finished. Reason: the number of cold experts per layer is
0.75-3.5 [design 3.2] -- an expert-granular split over doors would leave one CCD idle most of the time, a row-granular
split inside one expert halves every expert's latency whatever the hit pattern. ``topology="per_pool"``: one door and one
poller per CCD pool, each with its own :class:`CpuTier` on that CCD; the PRODUCER decides which experts go to which door by
masking ids (ids not owned by the door are -1, :func:`assign_experts_to_doors` gives a byte-balanced static table), and sums
the partials of all doors. That mode exists for the case of several independent producers or when a door must be able to
fail alone; its balance is only as good as the static table. All pollers share ONE abort-mirror group, so any abort stops all
doors (one epoch for the whole runtime).

Epoch restart (:meth:`DoorRuntime.restart_epoch`)
-------------------------------------------------
After any abort (deadline, protocol, overflow, CPU-tier error, watchdog) every participant of the epoch has left or will leave
without publishing, and the mirrors are STICKY inside an epoch. The way back is a new epoch: the caller quiesces the producer
(no kernel of the old graph in flight; ``producer_quiesced=True`` is a required acknowledgement), then
1. the post-mortem is read (abort word -> reason/who/seq, diag record, REQ/DONE/beat, poller outcome) and logged as
   ``FORMHP-DOOR-EPOCH-RESTART`` (one line per door),
2. the pollers are stopped (orderly ``HOST_RELEASE`` if still running) and joined,
3. mailbox control words, payload slots, diag records and mirrors are zeroed, the optional ``on_reset`` hook runs (the GPU
   side zeroes ``d_state`` there), the epoch counter is incremented,
4. fresh pollers start with ``first_seq = 1``; the producer restarts its round counter at 0.
The CPU-tier expert table survives (it is not part of the protocol state).

NOT done here (stated): the CUDA launchers (``formhp_door_launch_*``) are bound by the GPU window code; this module only
produces what they need (:meth:`LayerDoor.endpoint_spec`, device pointers). ``cudaHostAlloc`` is exercised on CPU only through
an injected fake runtime; its real behaviour is a window item.
"""

from __future__ import annotations

import ctypes
import dataclasses
import fcntl
import hashlib
import logging
import mmap
import os
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from flliper.srt.layers.moe import formhp_door as D

logger = logging.getLogger("flliper.formhp.door")

CSRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "formhp_csrc")
POLLER_SOURCES = tuple(
    os.path.join(CSRC_DIR, n) for n in ("formhp_door_poller.cpp", "formhp_door_poller.hpp", "formhp_door_common.h", "Makefile")
) + (D.header_path(),)

C = D.C
ALIGN = 4096  # door regions inside a block start on a page


# =========================================================================================================
# 1. Library build + ctypes mirror
# =========================================================================================================
u32, u64, i32 = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32


class Geom(ctypes.Structure):
    _fields_ = [("max_rows", u32), ("hidden", u32), ("topk", u32), ("nslot", u32)]


class TierCall(ctypes.Structure):
    _fields_ = [("seq", u64), ("layer", u32), ("n_rows", u32), ("x", ctypes.c_void_p), ("ids", ctypes.c_void_p),
                ("w", ctypes.c_void_p), ("out", ctypes.c_void_p), ("geom", Geom)]


TIER_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(TierCall))
MAX_POLLER_CPUS = 64


class PollerCfg(ctypes.Structure):
    _fields_ = [("door", ctypes.c_void_p), ("geom", Geom), ("mirrors", ctypes.c_void_p * C["FORMHP_ABORT_MAX_PARTICIPANTS"]),
                ("n_mirrors", i32), ("self", i32), ("layers_per_round", u64), ("first_seq", u64), ("deadline_req_ns", u64),
                ("spin_ns", u64), ("sleep_ns", u64), ("probe_mask", u64), ("n_cpus", i32), ("cpus", i32 * MAX_POLLER_CPUS),
                ("nice", i32), ("tier", TIER_FN), ("tier_user", ctypes.c_void_p)]


class PollerStatusC(ctypes.Structure):
    _fields_ = [("outcome", i32), ("tid", i32), ("setup_errno", i32), ("nice_errno", i32), ("abort_reason", u64),
                ("abort_word_seen", u64), ("next_seq", u64), ("last_done_seq", u64), ("served", u64), ("spin_reads", u64),
                ("sleeps", u64)]


class PollerOptsC(ctypes.Structure):  # FormhpPollerOpts (formhp-o-1025): additive to cfg/status, the older struct sizes are unchanged
    _fields_ = [("inround_spin", i32), ("sched_fifo_prio", i32), ("resp_flush", i32), ("trace_cap", u32)]


class PollerStatsExC(ctypes.Structure):
    _fields_ = [("sched_policy", i32), ("rt_errno", i32), ("inround_spin_active", i32), ("resp_flush_active", i32),
                ("max_gap_ns", u64), ("max_gap_seq", u64), ("gaps_gt_1ms", u64), ("gaps_gt_10ms", u64), ("max_req_seen", u64),
                ("reqs_after_nap", u64), ("tier_ns_sum", u64), ("tier_ns_max", u64), ("flush_ns_sum", u64)]


class PollerTraceRecC(ctypes.Structure):
    _fields_ = [("seq", u64), ("t_seen_ns", u64), ("t_tier0_ns", u64), ("t_tier1_ns", u64), ("t_done_ns", u64)]


# FormhpPollerOutcome
POLLER_RUNNING, POLLER_EXIT_RELEASED, POLLER_EXIT_ABORTED_SELF, POLLER_EXIT_PRECHECK, POLLER_EXIT_STOPPED, POLLER_EXIT_ERROR = range(6)
POLLER_OUTCOME_NAMES = {0: "running", 1: "released", 2: "aborted_self", 3: "precheck", 4: "stopped", 5: "error"}

# TierErr of csrc/formhp_nvfp4_avx2.cpp (the return codes of formhp_door_tier_fn; they end up in the abort record's LAST_VALUE)
TIER_ERRORS = ("ok", "layer", "id_range", "no_expert", "geometry", "kernel", "not_sent")


@dataclasses.dataclass(frozen=True)
class PollerStatsEx:
    """The poller thread's own instruments (formhp-o-1025). ``max_gap_ns`` ~ the in-round deadline at a DEADLINE abort = the poller thread was
    not running (stall); a small ``max_gap_ns`` with ``max_req_seen == want - 1`` = it ran and never saw the request (lost wakeup)."""
    sched_policy: int            # 0 SCHED_OTHER, 1 SCHED_FIFO
    rt_errno: int
    inround_spin_active: bool
    resp_flush_active: bool
    max_gap_ns: int
    max_gap_seq: int
    gaps_gt_1ms: int
    gaps_gt_10ms: int
    max_req_seen: int
    reqs_after_nap: int
    tier_ns_sum: int
    tier_ns_max: int
    flush_ns_sum: int


@dataclasses.dataclass(frozen=True)
class PollerStatus:
    outcome: int
    tid: int
    setup_errno: int
    nice_errno: int
    abort_reason: int
    abort_word_seen: int
    next_seq: int
    last_done_seq: int
    served: int
    spin_reads: int
    sleeps: int

    @property
    def outcome_name(self) -> str:
        return POLLER_OUTCOME_NAMES.get(self.outcome, str(self.outcome))

    @property
    def running(self) -> bool:
        return self.outcome == POLLER_RUNNING


def _lib_cache_dir() -> str:
    d = os.environ.get("FLLIPER_FORMHP_DOOR_LIB_DIR") or os.path.join(tempfile.gettempdir(), "flliper_formhp_door_lib")
    os.makedirs(d, exist_ok=True)
    return d


def _sources_tag() -> str:
    h = hashlib.sha256()
    for p in POLLER_SOURCES:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def build_poller_library(force: bool = False) -> str:
    """Build ``libformhp_door_poller.so`` through the Makefile (``POLLER_SO`` = a path in the cache dir), once per source
    hash; concurrent builders (several ranks) serialise on a file lock. Returns the .so path."""
    out_dir = _lib_cache_dir()
    so = os.path.join(out_dir, f"libformhp_door_poller_{_sources_tag()}.so")
    if os.path.exists(so) and not force:
        return so
    with open(os.path.join(out_dir, ".build.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if os.path.exists(so) and not force:
            return so
        tmp = f"{so}.{os.getpid()}.tmp"
        if shutil.which("make") is not None:
            cmd = ["make", "-C", CSRC_DIR, f"POLLER_SO={tmp}", tmp]
        else:
            cxx = os.environ.get("CXX") or shutil.which("g++")
            if cxx is None:
                raise RuntimeError("neither make nor g++ found; the door poller cannot be built")
            cmd = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread", "-fPIC", "-shared",
                   os.path.join(CSRC_DIR, "formhp_door_poller.cpp"), "-o", tmp]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"door poller build failed ({' '.join(cmd)}):\n{r.stdout}\n{r.stderr}")
        os.replace(tmp, so)
    return so


_POLLER_LIB: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()


def poller_lib() -> ctypes.CDLL:
    """The loaded poller library (built on first use) with argtypes set and the struct sizes verified."""
    global _POLLER_LIB
    with _LIB_LOCK:
        if _POLLER_LIB is not None:
            return _POLLER_LIB
        L = ctypes.CDLL(build_poller_library())
        vp = ctypes.c_void_p
        L.formhp_poller_abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
        L.formhp_poller_abi.restype = ctypes.c_int
        buf = (u64 * 5)()
        L.formhp_poller_abi(buf, 5)
        want = (ctypes.sizeof(PollerCfg), ctypes.sizeof(PollerStatusC), ctypes.sizeof(TierCall), ctypes.sizeof(Geom),
                C["FORMHP_DOOR_PROTOCOL_VERSION"])
        if tuple(buf) != want:
            raise RuntimeError(f"door poller ABI drift: library (cfg,status,call,geom,version)={tuple(buf)} python={want}")
        L.formhp_poller_cfg_defaults.argtypes = [ctypes.POINTER(PollerCfg)]
        L.formhp_abort_external.argtypes = [vp, ctypes.POINTER(vp), i32, u64, u64]
        L.formhp_pool_create.restype = vp
        L.formhp_pool_add.argtypes = [vp, ctypes.POINTER(PollerCfg)]
        L.formhp_pool_add.restype = ctypes.c_int
        for n in ("start_all", "request_stop_all", "join_all", "destroy"):
            getattr(L, f"formhp_pool_{n}").argtypes = [vp]
        L.formhp_pool_start_all.restype = ctypes.c_int
        L.formhp_pool_status.argtypes = [vp, ctypes.c_int, ctypes.POINTER(PollerStatusC)]
        L.formhp_pool_status.restype = ctypes.c_int
        # formhp-o-1025 additive API (opts / stats_ex / trace); same ABI discipline as above
        L.formhp_poller_opts_abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
        L.formhp_poller_opts_abi.restype = ctypes.c_int
        obuf = (u64 * 3)()
        L.formhp_poller_opts_abi(obuf, 3)
        owant = (ctypes.sizeof(PollerOptsC), ctypes.sizeof(PollerStatsExC), ctypes.sizeof(PollerTraceRecC))
        if tuple(obuf) != owant:
            raise RuntimeError(f"door poller opts ABI drift: library (opts,stats_ex,trace)={tuple(obuf)} python={owant}")
        L.formhp_pool_poller.argtypes = [vp, ctypes.c_int]
        L.formhp_pool_poller.restype = vp
        L.formhp_poller_opts_defaults.argtypes = [ctypes.POINTER(PollerOptsC)]
        L.formhp_poller_set_opts.argtypes = [vp, ctypes.POINTER(PollerOptsC)]
        L.formhp_poller_set_opts.restype = ctypes.c_int
        L.formhp_poller_stats_ex.argtypes = [vp, ctypes.POINTER(PollerStatsExC)]
        L.formhp_poller_trace_read.argtypes = [vp, ctypes.POINTER(PollerTraceRecC), ctypes.c_int]
        L.formhp_poller_trace_read.restype = ctypes.c_int
        _POLLER_LIB = L
        return L


# =========================================================================================================
# 2. Mailbox memory
# =========================================================================================================
def _align(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


def load_u64(addr: int) -> int:
    return ctypes.c_uint64.from_address(addr).value


def store_u64(addr: int, value: int) -> None:
    ctypes.c_uint64.from_address(addr).value = value & D.U64_MASK


CUDA_HOST_ALLOC_PORTABLE = 0x01
CUDA_HOST_ALLOC_MAPPED = 0x02


class CudaRt:
    """The three cudart calls the mailbox needs, through ctypes (``torch.cuda.cudart()`` does not expose cudaHostAlloc).
    A test substitutes any object with the same three methods (``host_alloc(nbytes, flags) -> ptr``,
    ``host_device_ptr(ptr) -> ptr``, ``free_host(ptr)``)."""

    def __init__(self, path: Optional[str] = None):
        import ctypes.util

        cands = [path] if path else []
        found = ctypes.util.find_library("cudart")
        cands += [found] if found else []
        cands += ["/usr/local/cuda/lib64/libcudart.so", "libcudart.so.12", "libcudart.so"]
        err = None
        self._so = None
        for c in cands:
            try:
                self._so = ctypes.CDLL(c)
                break
            except OSError as e:
                err = e
        if self._so is None:
            raise RuntimeError(f"libcudart not found ({err})")

    def _check(self, rc: int, what: str) -> None:
        if rc != 0:
            raise RuntimeError(f"{what} failed: cudaError {rc}")

    def host_alloc(self, nbytes: int, flags: int) -> int:
        p = ctypes.c_void_p()
        self._check(self._so.cudaHostAlloc(ctypes.byref(p), ctypes.c_size_t(nbytes), ctypes.c_uint(flags)), "cudaHostAlloc")
        return int(p.value)

    def host_device_ptr(self, ptr: int) -> int:
        d = ctypes.c_void_p()
        self._check(self._so.cudaHostGetDevicePointer(ctypes.byref(d), ctypes.c_void_p(ptr), ctypes.c_uint(0)),
                    "cudaHostGetDevicePointer")
        return int(d.value)

    def free_host(self, ptr: int) -> None:
        self._check(self._so.cudaFreeHost(ctypes.c_void_p(ptr)), "cudaFreeHost")


def cuda_present() -> bool:
    """True when a CUDA device is visible to this process (honours CUDA_VISIBLE_DEVICES; creates no context)."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class HostMemory:
    """One zero-initialised host buffer, page aligned. ``backend``: ``"cuda"`` = cudaHostAlloc(Portable|Mapped) with
    ``dev_ptr`` from cudaHostGetDevicePointer (write-combining is NOT requested: the poller reads this memory);
    ``"mmap"`` = anonymous private mmap, ``dev_ptr == ptr`` is meaningless there (no device). ``"auto"`` picks cuda iff a
    CUDA device is visible."""

    def __init__(self, nbytes: int, backend: str = "auto", cudart=None):
        if backend == "auto":
            backend = "cuda" if cuda_present() else "mmap"
        if backend not in ("cuda", "mmap"):
            raise ValueError(f"unknown backend {backend!r}")
        self.nbytes = _align(nbytes)
        self.backend = backend
        self._cudart = None
        self._mm = None
        self._anchor = None
        if backend == "cuda":
            self._cudart = cudart if cudart is not None else CudaRt()
            self.ptr = self._cudart.host_alloc(self.nbytes, CUDA_HOST_ALLOC_PORTABLE | CUDA_HOST_ALLOC_MAPPED)
            self.dev_ptr = self._cudart.host_device_ptr(self.ptr)
        else:
            self._mm = mmap.mmap(-1, self.nbytes)
            self._anchor = ctypes.c_char.from_buffer(self._mm)
            self.ptr = ctypes.addressof(self._anchor)
            self.dev_ptr = self.ptr
        self.zero()

    def zero(self) -> None:
        ctypes.memset(self.ptr, 0, self.nbytes)

    def close(self) -> None:
        if self.ptr is None:
            return
        if self.backend == "cuda":
            self._cudart.free_host(self.ptr)
        else:
            self._anchor = None
            try:
                self._mm.close()
            except BufferError:
                pass  # a ctypes view is still alive; the mapping is released with it
        self.ptr = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


@dataclasses.dataclass(frozen=True)
class AbortRecord:
    """Decoded abort record of one door + the group's mirrors (the post-mortem)."""

    door: int
    claim: int
    published: int
    complete: bool          # PUBLISHED word nonzero = the diag fields are valid
    reason: int
    reason_name: str
    who: int
    seq: int
    beat: int
    req_seen: int
    done_seen: int
    want: int
    elapsed_ns: int
    last_value: int
    req_now: int
    done_now: int
    beat_now: int
    mirrors: Tuple[int, ...]

    @property
    def aborted(self) -> bool:
        return self.claim != 0 or any(self.mirrors)


class Door:
    """One door: a MailboxLayout at an offset inside a :class:`DoorBlock`."""

    def __init__(self, block: "DoorBlock", index: int, offset: int, layout: D.MailboxLayout, layers_per_round: int):
        self.block, self.index, self.offset, self.layout, self.layers_per_round = block, index, offset, layout, layers_per_round

    @property
    def base(self) -> int:
        return self.block.mem.ptr + self.offset

    @property
    def dev_base(self) -> int:
        return self.block.mem.dev_ptr + self.offset

    @property
    def nbytes(self) -> int:
        return self.layout.total_bytes

    def geom(self) -> Geom:
        L = self.layout
        return Geom(L.max_rows, L.hidden, L.topk, L.nslot)

    # control words
    def req(self) -> int:
        return load_u64(self.base + D.OFF_REQ)

    def done(self) -> int:
        return load_u64(self.base + D.OFF_DONE)

    def beat(self) -> int:
        return load_u64(self.base + D.OFF_BEAT)

    def diag(self, word: int) -> int:
        return load_u64(self.base + D.OFF_DIAG + 8 * word)

    def layer(self, layer: int) -> "LayerDoor":
        return LayerDoor(self, layer)

    def zero(self) -> None:
        ctypes.memset(self.base, 0, self.nbytes)

    def abort_record(self) -> AbortRecord:
        published = self.diag(D.DIAG_PUBLISHED)
        claim = self.diag(D.DIAG_CLAIM)
        word = published or claim
        reason, who, seq = D.decode_abort_word(word) if word else (0, 0, 0)
        mirrors = tuple(self.block.mirror(i) for i in range(self.block.n_mirror_slots))
        return AbortRecord(
            door=self.index, claim=claim, published=published, complete=published != 0, reason=reason,
            reason_name=D.ABORT_REASON_NAMES.get(reason, str(reason)), who=who, seq=seq,
            beat=self.diag(D.DIAG_BEAT), req_seen=self.diag(D.DIAG_REQ_SEEN), done_seen=self.diag(D.DIAG_DONE_SEEN),
            want=self.diag(D.DIAG_WANT), elapsed_ns=self.diag(D.DIAG_ELAPSED_NS), last_value=self.diag(D.DIAG_LAST_VALUE),
            req_now=self.req(), done_now=self.done(), beat_now=self.beat(), mirrors=mirrors,
        )


class LayerDoor:
    """The door as seen by one MoE layer: the same door and the same slot for every layer (NSLOT = 1, lockstep), the layer
    only enters through ``seq = round * layers_per_round + layer + 1``."""

    def __init__(self, door: Door, layer: int):
        if not 0 <= layer < door.layers_per_round:
            raise ValueError(f"layer {layer} outside 0..{door.layers_per_round - 1}")
        self.door, self.layer = door, layer

    def seq(self, round_idx: int) -> int:
        return D.door_seq(round_idx, self.layer, self.door.layers_per_round)

    def req_slot(self, seq: int) -> int:
        return self.door.base + self.door.layout.req_slot_off(seq)

    def resp_slot(self, seq: int) -> int:
        return self.door.base + self.door.layout.resp_slot_off(seq)

    def endpoint_spec(self, *, deadline_ns: int, probe_mask: int = C["FORMHP_DOOR_PROBE_MASK"], load_mode: int = C["FORMHP_LD_ACQUIRE"],
                      claim_mode: int = C["FORMHP_CLAIM_LOADSTORE"], self_index: int = C["FORMHP_PARTICIPANT_HOST"]) -> dict:
        """The fields of ``FormhpDoorEndpoint`` (formhp_door_device.cuh) for this layer's kernels, with DEVICE-visible
        addresses. ``d_state`` (VRAM) is added by the GPU launcher code. Pure data: nothing is launched here."""
        blk = self.door.block
        return dict(door=self.door.dev_base, mirrors=[blk.dev_mirror(i) for i in range(blk.n_mirror_slots)],
                    geom=dataclasses.asdict(self.door.layout),
                    deadline_ns=deadline_ns, layers_per_round=self.door.layers_per_round, self=self_index,
                    n_mirrors=blk.n_mirror_slots, probe_mask=probe_mask, load_mode=load_mode, claim_mode=claim_mode,
                    layer=self.layer)


class DoorBlock:
    """One host allocation: ``[abort mirrors: 8 x 128 B][door 0][door 1]...`` (door regions page aligned). The abort mirrors
    are shared by every door of the runtime (an abort of any door is an abort of the group)."""

    def __init__(self, layout: D.MailboxLayout, n_doors: int, layers_per_round: int, backend: str = "auto", cudart=None):
        D.check_layout(layout)
        self.n_mirror_slots = C["FORMHP_ABORT_MAX_PARTICIPANTS"]
        self.mirror_bytes = C["FORMHP_ABORT_MIRROR_BYTES"]
        self.layout = layout
        offs, o = [], _align(self.n_mirror_slots * self.mirror_bytes)
        for _ in range(n_doors):
            offs.append(o)
            o += _align(layout.total_bytes)
        self.mem = HostMemory(o, backend, cudart)
        self.doors = [Door(self, i, offs[i], layout, layers_per_round) for i in range(n_doors)]

    def mirror_ptr(self, i: int) -> int:
        return self.mem.ptr + i * self.mirror_bytes

    def dev_mirror(self, i: int) -> int:
        return self.mem.dev_ptr + i * self.mirror_bytes

    def mirror(self, i: int) -> int:
        return load_u64(self.mirror_ptr(i))

    def zero(self) -> None:
        self.mem.zero()

    def close(self) -> None:
        self.mem.close()


# =========================================================================================================
# 3. CPU tier adapter binding
# =========================================================================================================
class DoorCpuTier:
    """A :class:`CpuTier` plus the C++ adapter that serves door requests from it (the poller's ``FormhpCpuTierFn``).

    ``fn_ptr`` / ``user_ptr`` go into ``PollerCfg.tier`` / ``tier_user``. Experts are registered per (layer, id); the Python
    side keeps them alive until :meth:`unregister` returned (it blocks for at most one in-flight request).
    """

    def __init__(self, tier, n_layers: int, n_experts: int):
        from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

        self._k = k
        self.tier = tier
        self.n_layers, self.n_experts = n_layers, n_experts
        L = k.lib()
        self._h = L.formhp_tier_adapter_create(tier.group_handle, n_layers, n_experts)
        if not self._h:
            raise ValueError("tier adapter refused (bad dimensions)")
        self._experts: Dict[Tuple[int, int], object] = {}
        self.fn_ptr = int(ctypes.cast(L.formhp_door_tier_fn, ctypes.c_void_p).value)
        self.user_ptr = int(self._h)
        self.nstats = L.formhp_tier_adapter_nstats()
        self.warm = None   # formhp-cpuwarm-1026: formhp_cpu_warm.CpuWarm once warm_install ran (None = never installed)
        #: the recorded rounds send this tier the rows it has an expert for, and no others (formhp_graph_ops.predictor)
        self.only_its_rows = False

    def set_beat_word(self, addr: Optional[int]) -> None:
        """formhp-cpucold2: the door's heartbeat word (host address of BEAT). The adapter ticks it whenever a request's run made
        progress, so the GPU's DONE wait tells a SLOW request (beat advances: wait on, FORMHP-DOOR-LATE) from a stuck / dead
        poller (beat stands: deadline_done). The adapter runs on the poller thread only: one writer thread for the word."""
        self._k.lib().formhp_tier_adapter_set_beat(self._h, ctypes.c_void_p(addr) if addr else None)

    def register(self, layer: int, expert: int, e) -> None:
        if not (e.gu.is_contiguous() and e.down.is_contiguous()):
            raise ValueError("expert buffers must be contiguous")
        ref = self._k.ExpertRef(e.gu.data_ptr(), e.down.data_ptr(), e.sg, e.su, e.sd, e.n_embd, e.n_ff, self._k.fmt_word(e))
        if self._k.lib().formhp_tier_adapter_register(self._h, layer, expert, ctypes.byref(ref)) != 0:
            raise ValueError(f"expert ({layer}, {expert}) refused: index out of range or geometry not supported by the kernel")
        self._experts[(layer, expert)] = e

    def register_layer(self, layer: int, experts: Dict[int, object]) -> None:
        for eid, e in experts.items():
            self.register(layer, eid, e)

    def unregister(self, layer: int, expert: int) -> None:
        if self._k.lib().formhp_tier_adapter_register(self._h, layer, expert, None) != 0:
            raise ValueError(f"expert ({layer}, {expert}) out of range")
        self._experts.pop((layer, expert), None)

    def registered(self) -> int:
        return int(self._k.lib().formhp_tier_adapter_registered(self._h))

    def stats(self) -> dict:
        buf = (ctypes.c_uint64 * self.nstats)()
        self._k.lib().formhp_tier_adapter_stats(self._h, buf)
        names = ("calls", "rows", "unique_experts", "bytes", "compute_ns", "max_compute_ns", "errors", "last_err")
        return dict(zip(names, list(buf)))

    def cost_hist(self):
        """formhp-cpucost-1026: lifetime per-request cost histogram of this adapter: ``(counts [17, 136], ns sums [17])``,
        row = distinct experts of the request (16 = 16+), column = log time bin (:func:`cost_bin_us`). Deltas of two reads feed
        :func:`cost_fit` (FORMHP-GRAPHCLOCK ``door_cost_*``)."""
        import numpy as np

        buf = (ctypes.c_uint64 * (COST_N * COST_BINS + COST_N))()
        shape = self._k.lib().formhp_tier_adapter_cost_hist(self._h, buf, len(buf))
        if shape != COST_N * 1000 + COST_BINS:
            raise RuntimeError(f"cost histogram ABI drift: {shape}")
        a = np.frombuffer(buf, dtype=np.uint64).astype(np.int64)
        return a[: COST_N * COST_BINS].reshape(COST_N, COST_BINS), a[COST_N * COST_BINS :].copy()

    def set_seat_state(self, seat_running: bool):
        return self.tier.set_seat_state(seat_running)

    # -- formhp-cpuwarm-1026: the next-layer warm-up (Basalt CpuWarm) ---------------------------------------------------
    def warm_install(self, routers, row_of, *, topk: int, max_sel: Optional[int] = None, selftest: bool = True,
                     pred_cpus: Optional[Sequence[int]] = None, exclude_cpus: Sequence[int] = (),
                     router_bits: Optional[int] = None, expert_bytes_hint: int = 0) -> dict:
        """Install the warm-up on this adapter: ``routers`` = every MoE layer's router weight [E, H], ``row_of`` = the [L, E]
        int32 table global expert -> CPU arena row (< 0 = a GPU holds it; keep it alive, edits in place are seen). Env
        FLLIPER_FORMHP_CPU_WARM (default on) / FLLIPER_FORMHP_CPU_WARM_MAX (0 = auto from the L3 size). Logs one
        FORMHP-CPU-WARM line (on / fallback=off / off)."""
        from flliper.srt.environ import envs
        from flliper.srt.layers.moe import formhp_cpu_warm as cw

        if not envs.FLLIPER_FORMHP_CPU_WARM.get():
            line = "FORMHP-CPU-WARM off (FLLIPER_FORMHP_CPU_WARM=0): no next-layer reads"
            logger.info(line)
            return {"mode": "off", "line": line}
        if self.only_its_rows:
            line = "FORMHP-CPU-WARM fallback=off reason=the rounds are recorded, and do not send the rows it reads"
            logger.warning(line)
            return {"mode": "off", "line": line}
        if max_sel is None:
            max_sel = int(envs.FLLIPER_FORMHP_CPU_WARM_MAX.get() or 0)
        any_e = next((e for e in self._experts.values()), None)
        expert_bytes = int(any_e.gu.numel() + any_e.down.numel()) if any_e is not None else 0
        if expert_bytes <= 0 and int(expert_bytes_hint) > 0:
            # formhp-v100-standby-1106: an empty CPU tier registers no expert at boot (the reserve rows hold no byte yet) -- the row
            # geometry of the arenas sizes the auto selection instead of 0 bytes (max_sel 1)
            expert_bytes = int(expert_bytes_hint)
        cpus = [c for _, cs in self.tier.pool_cpus for c in cs]
        pools = self.tier.pool_cpus
        self.warm = cw.CpuWarm(self._k.lib(), self._h, self.n_layers, n_pools=len(pools),
                               n_ccd_l3=len({ccd for ccd, _ in pools}))
        if pred_cpus is None:
            pred_cpus = self.predictor_cpus(int(envs.FLLIPER_FORMHP_CPU_WARM_PRED_THREADS.get() or 0), exclude=exclude_cpus)
        st = self.warm.install(routers, row_of, topk=topk, expert_bytes=expert_bytes, max_sel=max_sel,
                               worker_cpu=cpus[0] if cpus else 0, selftest=selftest, pred_cpus=pred_cpus,
                               router_bits=router_bits)   # formhp-e1-cpuwarm-1103: None = FLLIPER_FORMHP_CPU_WARM_ROUTER_BITS
        if st.get("mode") == "on" and pred_cpus:
            from flliper.srt.layers.moe.formhp_cpu_tier import release_cpus, reserve_cpus

            release_cpus(getattr(self, "_reserved_pred_cpus", ()))
            self._reserved_pred_cpus = tuple(pred_cpus)
            reserve_cpus(self._reserved_pred_cpus)   # background threads (swap staging) keep off the predictor's cpus
        return st

    def predictor_cpus(self, n: int, exclude: Sequence[int] = ()) -> List[int]:
        """formhp-cputuer-1027: cpus for ``n`` warm-up predictor threads: allowed cpus of the worker CCDs that are neither a
        worker, the door poller's choice (:func:`choose_poller_cpus`, the same rule the runtime applies) nor reserved by another
        CPU-tier thread; spread round-robin over the CCDs, highest cpu first (the poller takes the lowest free one). Fewer
        free cpus -> fewer threads. ``exclude``: further cpus to keep off (an explicitly configured poller cpu)."""
        from flliper.srt.layers.moe.formhp_cpu_tier import detect_ccds, reserved_cpus

        if n <= 0:
            return []
        from flliper.srt.formhp_bg_pin import process_cpus

        allowed = process_cpus()  # formhp-schedcore-1104: never the scheduler's own core (nor an affinity inherited from it)
        workers = [c for _, cs in self.tier.pool_cpus for c in cs]
        ccds = getattr(self.tier, "ccds", None) or detect_ccds()
        taken = set(workers) | set(choose_poller_cpus(workers, allowed, ccds)) | set(reserved_cpus()) | {int(c) for c in exclude}
        worker_ccds = sorted({ccd for ccd, _ in self.tier.pool_cpus})
        by_ccd = []
        for c in ccds:
            if c.index not in worker_ccds:
                continue
            by_ccd.append([x for x in sorted(c.cpus, reverse=True) if x in allowed and x not in taken])
        out: List[int] = []
        while len(out) < n and any(by_ccd):
            for lst in by_ccd:
                if lst and len(out) < n:
                    out.append(lst.pop(0))
        return sorted(out)

    def warm_set_rows(self, row_of) -> bool:
        return self.warm.set_rows(row_of) if self.warm is not None else False

    def warm_stats(self) -> Optional[dict]:
        return self.warm.stats() if self.warm is not None else None

    def close(self) -> None:
        """Adapter first (it points at the tier's group), then the tier; the poller must be stopped before."""
        if self._h:
            self._k.lib().formhp_tier_adapter_destroy(self._h)   # stops the warm-up before its tables go
            self._h = None
        self.warm = None
        self._experts.clear()
        self.tier.close()


#: formhp-cpucost-1026: the adapter's cost histogram geometry (csrc/formhp_nvfp4_avx2.cpp kCostN / kCostBins / cost_bin)
COST_N, COST_BINS, COST_BINS_PER_OCTAVE = 17, 136, 8


def cost_bin_us(b: int) -> float:
    """Representative request time (us) of histogram bin ``b``: the geometric middle of [2^((b-1)/8), 2^(b/8)), bin 0 = < 1 us."""
    return 0.5 if b <= 0 else 2.0 ** ((b - 0.5) / COST_BINS_PER_OCTAVE)


def cost_fit(hist, sums, min_requests: int = 4) -> Optional[Dict[str, object]]:
    """``t = fixed + per_expert x n`` over the requests of a histogram (delta), n = distinct experts of a request (1..15; the
    16+ row has no exact n and is left out). Two weighted least-squares fits (weight = requests per n): on the per-n MEDIAN
    (the typical request: bandwidth + fixed overhead) and on the per-n MEAN (what the window pays: the tails included).
    None without two usable expert counts. Returns fixed/per_expert of both, the request count and the n range."""
    import numpy as np

    hist = np.asarray(hist, dtype=np.float64)
    sums = np.asarray(sums, dtype=np.float64)
    ns, med, mean, w = [], [], [], []
    for n in range(1, COST_N - 1):
        c = float(hist[n].sum())
        if c < min_requests:
            continue
        cum = np.cumsum(hist[n])
        b = int(np.searchsorted(cum, c / 2.0))
        ns.append(float(n)); w.append(c); med.append(cost_bin_us(b)); mean.append(sums[n] / c / 1e3)
    if len(ns) < 2:
        return None
    x, wt = np.asarray(ns), np.asarray(w)

    def wls(y):
        y = np.asarray(y)
        xm, ym = np.average(x, weights=wt), np.average(y, weights=wt)
        vx = float(np.average((x - xm) ** 2, weights=wt))
        b = float(np.average((x - xm) * (y - ym), weights=wt) / vx) if vx > 0 else 0.0
        return ym - b * xm, b

    a_med, b_med = wls(med)
    a_mean, b_mean = wls(mean)
    return {"fixed_med_us": a_med, "per_expert_med_us": b_med, "fixed_mean_us": a_mean, "per_expert_mean_us": b_mean,
            "requests": int(sum(w)), "n_min": int(min(ns)), "n_max": int(max(ns))}


def assign_experts_to_doors(expert_bytes: Sequence[int], n_doors: int) -> List[int]:
    """Byte-balanced static owner table for ``topology="per_pool"``: ``owner[e]`` = door of expert ``e`` (greedy
    largest-first onto the lightest door, ties to the lower door; deterministic). The producer masks every id whose owner
    is not the door it publishes to. Equal-size experts reduce to round robin by id."""
    if n_doors < 1:
        raise ValueError("n_doors must be >= 1")
    load = [0] * n_doors
    owner = [0] * len(expert_bytes)
    for e in sorted(range(len(expert_bytes)), key=lambda i: (-expert_bytes[i], i)):
        d = min(range(n_doors), key=lambda j: (load[j], j))
        owner[e] = d
        load[d] += expert_bytes[e]
    return owner


def probe_sched_fifo(prio: int = 1) -> int:
    """0 if a thread of this process may become SCHED_FIFO (``prio``), else the errno (EPERM: no CAP_SYS_NICE in the container -- docker
    needs ``--cap-add SYS_NICE`` -- or, under cgroup v1, no RT runtime budget in the cgroup). The probe thread exits at once; nothing runs."""
    res: List[int] = []

    def _try() -> None:
        try:
            os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(prio))  # pid 0 = the calling THREAD on Linux
            res.append(0)
        except OSError as e:
            res.append(e.errno or 1)

    t = threading.Thread(target=_try)
    t.start()
    t.join()
    return res[0] if res else 1


# =========================================================================================================
# 4. Poller placement
# =========================================================================================================
def choose_poller_cpus(worker_cpus: Sequence[int], allowed: Sequence[int], ccds: Optional[Sequence] = None) -> List[int]:
    """The poller must not share a core with a pool worker (a worker running while the poller spins would deschedule it
    inside a round). Pick the lowest allowed cpu that is NOT a worker cpu, preferring the CCD of the first worker (with
    ``smt=False`` workers use one thread per core, so this is normally the SMT sibling of a worker core). No free cpu ->
    ``[]`` (unpinned) and a warning: the caller can still run, but R6 (descheduling) is then not excluded."""
    from flliper.srt.formhp_bg_pin import sched_core_cpus

    workers = set(worker_cpus) | set(sched_core_cpus())  # formhp-schedcore-1104: the scheduler's own core is never the poller's
    free = [c for c in sorted(set(allowed)) if c not in workers]
    if not free:
        logger.warning("FORMHP-DOOR-POLLER-CPU: no allowed cpu outside the pool workers %s; the poller runs UNPINNED", sorted(workers))
        return []
    if ccds and worker_cpus:
        first = sorted(workers)[0]
        for c in ccds:
            if first in c.cpus:
                same = [x for x in free if x in c.cpus]
                if same:
                    return [same[0]]
    return [free[0]]


# =========================================================================================================
# 5. Runtime
# =========================================================================================================
@dataclasses.dataclass
class DoorConfig:
    layout: D.MailboxLayout = dataclasses.field(default_factory=D.MailboxLayout)
    layers_per_round: int = C["FORMHP_DOOR_LAYERS_PER_ROUND"]
    topology: str = "shared"                       # "shared" | "per_pool" (module doc)
    deadline_req_ns: int = C["FORMHP_DOOR_DEADLINE_REQ_NS"]
    spin_ns: int = C["FORMHP_DOOR_POLLER_SPIN_NS"]
    sleep_ns: int = C["FORMHP_DOOR_POLLER_SLEEP_NS"]
    probe_mask: int = C["FORMHP_DOOR_POLLER_PROBE_MASK"]
    poller_cpus: Optional[Sequence[int]] = None    # None = choose_poller_cpus
    poller_nice: int = 5                           # the poller yields to the scheduler (WDSPIN-1023); selftest default
    # formhp-o-1025 latency options, ON except resp_flush (see formhp_door_poller.hpp FormhpPollerOpts): SCHED_FIFO prio for a pinned poller (0 = off),
    # no nap inside a round (a pinned poller spins until the in-round deadline), per-request trace ring (0 = off); response write-back (clwb) is OFF (net loss)
    poller_rt_prio: int = 1
    poller_inround_spin: bool = True
    resp_flush: bool = False  # measured net loss (formhp-s): clwb before DONE costs more than the snoop it saves
    poller_trace_cap: int = 0
    n_mirrors: int = C["FORMHP_PARTICIPANT_CPU"] + 1
    backend: str = "auto"
    # CPU tier (CpuTier kwargs)
    pools_per_ccd: int = 1
    smt: bool = False
    threads_per_ccd: Optional[int] = None
    ccd_bytes_per_s: Optional[float] = None
    seat_running: Optional[bool] = None            # None = not told (all usable CCDs)

    @staticmethod
    def from_env(**over) -> "DoorConfig":
        """Every ``FLLIPER_FORMHP_DOOR_*`` / ``FLLIPER_FORMHP_CPU_*`` knob (environ.py); 0 / "" = the protocol constant."""
        from flliper.srt.environ import envs

        kw: dict = dict(topology=envs.FLLIPER_FORMHP_DOOR_TOPOLOGY.get())
        mr = envs.FLLIPER_FORMHP_DOOR_MAX_ROWS.get()
        if mr:
            kw["layout"] = D.MailboxLayout(max_rows=mr)
        for field, env in (("deadline_req_ns", envs.FLLIPER_FORMHP_DOOR_DEADLINE_REQ_NS), ("spin_ns", envs.FLLIPER_FORMHP_DOOR_POLLER_SPIN_NS),
                           ("sleep_ns", envs.FLLIPER_FORMHP_DOOR_POLLER_SLEEP_NS)):
            v = env.get()
            if v:
                kw[field] = v
        cpus = envs.FLLIPER_FORMHP_DOOR_POLLER_CPUS.get()
        if cpus:
            from flliper.srt.layers.moe.formhp_cpu_tier import _parse_cpulist

            kw["poller_cpus"] = _parse_cpulist(cpus)
        kw["poller_nice"] = envs.FLLIPER_FORMHP_DOOR_POLLER_NICE.get()
        kw["poller_rt_prio"] = envs.FLLIPER_FORMHP_DOOR_POLLER_RT_PRIO.get()
        kw["poller_inround_spin"] = bool(envs.FLLIPER_FORMHP_DOOR_INROUND_SPIN.get())
        kw["resp_flush"] = bool(envs.FLLIPER_FORMHP_DOOR_RESP_FLUSH.get())
        kw["poller_trace_cap"] = envs.FLLIPER_FORMHP_DOOR_POLLER_TRACE_CAP.get()
        kw["smt"] = envs.FLLIPER_FORMHP_CPU_SMT.get()
        kw["pools_per_ccd"] = max(1, envs.FLLIPER_FORMHP_CPU_POOLS_PER_CCD.get())
        t = envs.FLLIPER_FORMHP_CPU_THREADS_PER_CCD.get()
        if t:
            kw["threads_per_ccd"] = t
        g = envs.FLLIPER_FORMHP_CPU_CCD_GBPS.get()
        if g:
            kw["ccd_bytes_per_s"] = g * 1e9
        seat = envs.FLLIPER_FORMHP_CPU_SEAT.get().strip()
        if seat:
            kw["seat_running"] = seat.lower() in ("1", "true", "yes", "y")
        kw.update(over)
        return DoorConfig(**kw)


@dataclasses.dataclass(frozen=True)
class EpochRecord:
    """What a restart found (one entry per door) and what it did."""

    old_epoch: int
    new_epoch: int
    cause: str
    records: Tuple[AbortRecord, ...]
    outcomes: Tuple[str, ...]
    served: Tuple[int, ...]
    wall_ms: float


class DoorEpochError(RuntimeError):
    pass


class DoorRuntime:
    """Doors + CPU tiers + pollers of one host card's Form B window. See the module docstring (topology, epoch)."""

    def __init__(self, cfg: DoorConfig, tiers: Sequence[DoorCpuTier], ccds: Optional[Sequence] = None):
        if cfg.topology not in ("shared", "per_pool"):
            raise ValueError(f"topology must be 'shared' or 'per_pool', not {cfg.topology!r}")
        if not tiers:
            raise ValueError("at least one DoorCpuTier is required")
        if cfg.topology == "shared" and len(tiers) != 1:
            raise ValueError("topology 'shared' = exactly one tier/door")
        from flliper.srt.formhp_rows import DOOR_ADAPTER_MAX_ROWS as _max_rows

        if cfg.layout.max_rows > _max_rows:
            raise ValueError(f"max_rows > {_max_rows}: the adapter groups at most {_max_rows} rows per expert in one item")
        self.cfg = cfg
        self.tiers = list(tiers)
        self.ccds = ccds
        self.epoch = 0
        self.epochs: List[EpochRecord] = []
        self.block = DoorBlock(cfg.layout, len(self.tiers), cfg.layers_per_round, cfg.backend)
        self.doors = self.block.doors
        self._pool = None
        self._cfgs: List[PollerCfg] = []
        self._closed = False
        self._lock = threading.Lock()
        if cfg.seat_running is not None:
            for t in self.tiers:
                t.set_seat_state(cfg.seat_running)

    # -- construction helper -------------------------------------------------------------------------------------
    @classmethod
    def create(cls, cfg: DoorConfig, n_layers: int, n_experts: int, ccds: Optional[Sequence] = None) -> "DoorRuntime":
        """Build the CPU tier(s) the topology asks for: shared = one CpuTier over all CCDs, per_pool = one CpuTier per CCD
        (``ccds`` = a topology override, e.g. a fake split of CCD0 for a test)."""
        from flliper.srt.layers.moe import formhp_cpu_tier as ct

        topo = list(ccds) if ccds is not None else ct.detect_ccds()
        kw = dict(pools_per_ccd=cfg.pools_per_ccd, smt=cfg.smt, threads_per_ccd=cfg.threads_per_ccd,
                  ccd_bytes_per_s=cfg.ccd_bytes_per_s)
        tiers: List[DoorCpuTier] = []
        try:
            if cfg.topology == "shared":
                tiers.append(DoorCpuTier(ct.CpuTier(ccds=topo, **kw), n_layers, n_experts))
            else:
                from flliper.srt.formhp_bg_pin import process_cpus

                allowed = set(process_cpus())  # formhp-schedcore-1104
                for c in topo:
                    if not any(x in allowed for x in (c.cpus if cfg.smt else c.physical)):
                        logger.warning("FORMHP-DOOR: CCD %d has no allowed cpu, no door for it", c.index)
                        continue
                    tiers.append(DoorCpuTier(ct.CpuTier(ccds=[c], **kw), n_layers, n_experts))
        except Exception:
            for t in tiers:
                t.close()
            raise
        # formhp-cpuw4a16-1029: the arithmetic of the door's pools, checked in the real pool path (one FORMHP-CPU-W4A16 line per tier)
        from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as _k16

        for i, t in enumerate(tiers):
            try:
                ok, why = ct.arith_selftest(t.tier)
            except Exception as exc:  # noqa: BLE001 -- named, never a dead boot
                ok, why = False, f"{type(exc).__name__}: {exc}"
            if ok:
                logger.info("%s pool selftest=PASSED tier %d: %s (%s)", _k16.MARK_W4A16, i, why, _k16.tier_kernel_why())
                ct.prompt_selftest(t.tier)                   # (gguf-cpu16-1229: a prompt's finer arithmetic, or a line why it has none)
            else:
                # formhp-zca16-1029 (Q1 SOLL 1): the door's pools are not the kernel (= not the zero-copy assist): stop by name
                logger.error("%s pool selftest=FAILED tier %d: %s -- the door's results are not the kernel's: STOP (the door and the "
                             "zero-copy assist would compute different bits)", _k16.MARK_W4A16, i, why)
                for t in tiers:
                    try:
                        t.close()
                    except Exception:  # noqa: BLE001
                        pass
                raise _k16.FormhpW4A16Failed(f"{_k16.MARK_W4A16} pool selftest=FAILED tier {i}: {why}")
        return cls(cfg, tiers, topo)

    # -- pollers -------------------------------------------------------------------------------------------------
    def _poller_cfg(self, i: int) -> PollerCfg:
        cfg, door, tier = self.cfg, self.doors[i], self.tiers[i]
        pc = PollerCfg()
        poller_lib().formhp_poller_cfg_defaults(ctypes.byref(pc))
        pc.door = door.base
        pc.geom = door.geom()
        for m in range(cfg.n_mirrors):
            pc.mirrors[m] = self.block.mirror_ptr(m)
        pc.n_mirrors = cfg.n_mirrors
        pc.self = C["FORMHP_PARTICIPANT_CPU"]
        pc.layers_per_round = cfg.layers_per_round
        pc.first_seq = 1
        pc.deadline_req_ns, pc.spin_ns, pc.sleep_ns, pc.probe_mask = cfg.deadline_req_ns, cfg.spin_ns, cfg.sleep_ns, cfg.probe_mask
        if cfg.poller_cpus is not None:
            cpus = list(cfg.poller_cpus)
        else:
            workers = [c for _, cs in tier.tier.pool_cpus for c in cs]
            from flliper.srt.formhp_bg_pin import process_cpus

            # formhp-schedcore-1104: an epoch restart runs on the pinned scheduler-main (affinity = its own core): the base is the process
            cpus = choose_poller_cpus(workers, process_cpus(), self.ccds)
        pc.n_cpus = len(cpus)
        for j, c in enumerate(cpus[:MAX_POLLER_CPUS]):
            pc.cpus[j] = c
        pc.nice = cfg.poller_nice
        pc.tier = ctypes.cast(ctypes.c_void_p(tier.fn_ptr), TIER_FN)
        pc.tier_user = tier.user_ptr
        return pc

    def start(self) -> "DoorRuntime":
        with self._lock:
            self._start_locked()
        return self

    def _start_locked(self) -> None:
        if self._closed:
            raise DoorEpochError("runtime is closed")
        if self._pool is not None:
            raise DoorEpochError("pollers already running; stop or restart_epoch first")
        L = poller_lib()
        for door, tier in zip(self.doors, self.tiers):  # formhp-cpucold2: the adapter ticks the door's heartbeat while it computes
            set_beat = getattr(tier, "set_beat_word", None)
            if set_beat is not None:
                set_beat(door.base + D.OFF_BEAT)
        self._cfgs = [self._poller_cfg(i) for i in range(len(self.doors))]
        pool = L.formhp_pool_create()
        for idx, pc in enumerate(self._cfgs):
            if L.formhp_pool_add(pool, ctypes.byref(pc)) < 0:
                L.formhp_pool_destroy(pool)
                raise DoorEpochError("poller refused its configuration")
            opts = PollerOptsC()
            L.formhp_poller_opts_defaults(ctypes.byref(opts))
            opts.inround_spin = int(bool(self.cfg.poller_inround_spin))
            opts.sched_fifo_prio = int(self.cfg.poller_rt_prio)
            opts.resp_flush = int(bool(self.cfg.resp_flush))
            opts.trace_cap = int(self.cfg.poller_trace_cap)
            if L.formhp_poller_set_opts(L.formhp_pool_poller(pool, idx), ctypes.byref(opts)) != 0:
                L.formhp_pool_destroy(pool)
                raise DoorEpochError("poller refused its latency options")
        if L.formhp_pool_start_all(pool) != 0:
            L.formhp_pool_destroy(pool)
            raise DoorEpochError("poller thread did not start")
        self._pool = pool
        from flliper.srt.layers.moe.formhp_cpu_tier import release_cpus, reserve_cpus

        release_cpus(getattr(self, "_reserved_poller_cpus", ()))
        self._reserved_poller_cpus = tuple(c for pc in self._cfgs for c in list(pc.cpus)[: pc.n_cpus])
        reserve_cpus(self._reserved_poller_cpus)  # formhp-cpucold2: background threads keep off the poller's cpu
        self._report_poller_sched_locked()
        logger.info("FORMHP-DOOR-EPOCH-START epoch=%d topology=%s doors=%d poller_cpus=%s layers_per_round=%d deadline_req_ms=%.1f",
                    self.epoch, self.cfg.topology, len(self.doors),
                    [list(pc.cpus)[: pc.n_cpus] for pc in self._cfgs], self.cfg.layers_per_round, self.cfg.deadline_req_ns / 1e6)

    def _report_poller_sched_locked(self) -> None:
        """Say once per epoch what scheduling the poller threads really got (they set it themselves, asynchronously: wait for the first
        thread-setup). A wanted SCHED_FIFO that was refused is a WARNING with the reason: the poller then keeps nice and can be starved for
        tens of ms by a busy core-mate, which the 50 ms deadline of WP15 turned into soak aborts."""
        want_rt = self.cfg.poller_rt_prio > 0
        for i in range(len(self.doors)):
            t0 = time.monotonic()
            while time.monotonic() - t0 < 1.0 and self.status(i).tid == 0:
                time.sleep(0.001)
            time.sleep(0.002)  # the tid is stored first, the scheduling class a few syscalls later
            x, s = self.status_ex(i), self.status(i)
            pinned = bool(self._cfgs[i].n_cpus)
            if want_rt and pinned and x.sched_policy != 1:
                import errno as _errno
                logger.warning("FORMHP-DOOR-POLLER-SCHED door=%d wanted SCHED_FIFO prio %d but got policy=%d: %s (CAP_SYS_NICE / cgroup RT budget; nice=%d stays)",
                               i, self.cfg.poller_rt_prio, x.sched_policy, _errno.errorcode.get(x.rt_errno, x.rt_errno), self.cfg.poller_nice)
            else:
                logger.info("FORMHP-DOOR-POLLER-SCHED door=%d policy=%s pinned=%d inround_spin=%d resp_flush=%d nice_errno=%d", i,
                            "fifo" if x.sched_policy == 1 else "other", int(pinned), int(x.inround_spin_active), int(x.resp_flush_active), s.nice_errno)

    def status(self, i: int = 0) -> PollerStatus:
        if self._pool is None:
            raise DoorEpochError("pollers are not running")
        s = PollerStatusC()
        if poller_lib().formhp_pool_status(self._pool, i, ctypes.byref(s)) != 0:
            raise IndexError(i)
        return PollerStatus(s.outcome, s.tid, s.setup_errno, s.nice_errno, s.abort_reason, s.abort_word_seen, s.next_seq,
                            s.last_done_seq, s.served, s.spin_reads, s.sleeps)

    def status_ex(self, i: int = 0) -> PollerStatsEx:
        """The poller's own instruments: scheduling class actually obtained, hiccup meter, request census (see :class:`PollerStatsEx`)."""
        if self._pool is None:
            raise DoorEpochError("pollers are not running")
        L = poller_lib()
        p = L.formhp_pool_poller(self._pool, i)
        if not p:
            raise IndexError(i)
        x = PollerStatsExC()
        L.formhp_poller_stats_ex(p, ctypes.byref(x))
        return PollerStatsEx(x.sched_policy, x.rt_errno, bool(x.inround_spin_active), bool(x.resp_flush_active), x.max_gap_ns, x.max_gap_seq,
                             x.gaps_gt_1ms, x.gaps_gt_10ms, x.max_req_seen, x.reqs_after_nap, x.tier_ns_sum, x.tier_ns_max, x.flush_ns_sum)

    def poller_trace(self, i: int = 0, max_records: int = 4096) -> List[Tuple[int, int, int, int, int]]:
        """The last ``max_records`` per-request records ``(seq, t_seen, t_tier0, t_tier1, t_done)`` (CLOCK_MONOTONIC ns); empty unless
        ``DoorConfig.poller_trace_cap`` > 0."""
        if self._pool is None:
            raise DoorEpochError("pollers are not running")
        L = poller_lib()
        p = L.formhp_pool_poller(self._pool, i)
        if not p:
            raise IndexError(i)
        buf = (PollerTraceRecC * max_records)()
        n = L.formhp_poller_trace_read(p, buf, max_records)
        return [(r.seq, r.t_seen_ns, r.t_tier0_ns, r.t_tier1_ns, r.t_done_ns) for r in buf[:n]]

    #: formhp-winfix-1102: records the array reader leaves out of a full ring -- the poller may overwrite the OLDEST slots while the copy runs (no seqlock)
    TRACE_TORN_MARGIN = 64

    def poller_trace_array(self, i: int = 0, max_records: int = 1 << 20, buf=None):
        """The last records of door ``i``'s trace ring as ONE ``(n, 5)`` uint64 array ``(seq, t_seen, t_tier0, t_tier1, t_done)`` (CLOCK_MONOTONIC ns) over a
        reusable ctypes buffer -- no per-record Python objects, no new buffer per call (``poller_trace`` allocates and unpacks 4096 tuples). Returns
        ``(array, buf)``; the array is a view of ``buf``: use it before the next call with the same buffer. At most ``ring - TRACE_TORN_MARGIN``
        records are taken, so a slot the poller overwrites during the copy is never one of them. ``(None, buf)`` = ring off / nothing recorded."""
        import numpy as np

        if self._pool is None:
            raise DoorEpochError("pollers are not running")
        cap = int(self.cfg.poller_trace_cap)
        if cap <= 0:
            return None, buf
        ring = 2
        while ring < cap and ring < (1 << 24):
            ring <<= 1
        take = max(1, min(int(max_records), ring - self.TRACE_TORN_MARGIN if ring > 2 * self.TRACE_TORN_MARGIN else ring))
        L = poller_lib()
        p = L.formhp_pool_poller(self._pool, i)
        if not p:
            raise IndexError(i)
        if buf is None or len(buf) < take:
            buf = (PollerTraceRecC * take)()
        n = int(L.formhp_poller_trace_read(p, buf, take))
        if n <= 0:
            return None, buf
        return np.frombuffer(buf, dtype=np.uint64, count=n * 5).reshape(n, 5), buf

    def next_round_layer(self, i: int = 0) -> Tuple[int, int]:
        """(round, layer) of the request door ``i``'s poller waits for next (from its next_seq): the epoch's round counter as the
        consumer sees it. A restarted epoch starts at (0, 0)."""
        return D.split_seq(self.status(i).next_seq, self.cfg.layers_per_round)

    def statuses(self) -> List[PollerStatus]:
        return [self.status(i) for i in range(len(self.doors))]

    def wait_until(self, pred: Callable[[], bool], timeout: float = 5.0, step: float = 0.001) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if pred():
                return True
            time.sleep(step)
        return pred()

    def any_exited(self) -> bool:
        return self._pool is not None and any(not s.running for s in self.statuses())

    def abort_records(self) -> List[AbortRecord]:
        return [d.abort_record() for d in self.doors]

    def watchdog_abort(self, reason: int, seq: int = 0) -> None:
        """The out-of-band watchdog entry (mirrors + diag only, never REQ/DONE) on every door."""
        L = poller_lib()
        arr = (ctypes.c_void_p * self.cfg.n_mirrors)(*[self.block.mirror_ptr(m) for m in range(self.cfg.n_mirrors)])
        for d in self.doors:
            L.formhp_abort_external(d.base, arr, self.cfg.n_mirrors, reason, seq)

    def set_seat_state(self, seat_running: bool) -> None:
        for t in self.tiers:
            t.set_seat_state(seat_running)

    def stats(self) -> List[dict]:
        return [t.stats() for t in self.tiers]

    # -- epoch ---------------------------------------------------------------------------------------------------
    def _stop_pollers_locked(self, orderly: bool) -> None:
        if self._pool is None:
            return
        L = poller_lib()
        if orderly and any(s.running for s in self.statuses()):
            L.formhp_pool_request_stop_all(self._pool)  # HOST_RELEASE through the mirrors: the other participants leave too
        L.formhp_pool_join_all(self._pool)
        L.formhp_pool_destroy(self._pool)
        self._pool = None

    def restart_epoch(self, *, producer_quiesced: bool, cause: str = "", on_reset: Optional[Callable[[int], None]] = None) -> EpochRecord:
        """Epoch restart after an abort (module docstring). ``producer_quiesced`` must be True: the caller guarantees that no
        kernel/thread of the old epoch still touches the mailbox (zeroing under a live producer would be a second writer).
        ``on_reset(new_epoch)`` runs after the mailbox is zeroed and before the pollers start (GPU: zero ``d_state``)."""
        if not producer_quiesced:
            raise DoorEpochError("restart_epoch needs producer_quiesced=True: the producer must be idle before the mailbox is zeroed")
        with self._lock:
            if self._closed:
                raise DoorEpochError("runtime is closed")
            t0 = time.monotonic()
            old = self.epoch
            records = tuple(self.abort_records())
            if self._pool is not None:
                sts = self.statuses()
            else:
                sts = []
            outcomes = tuple(s.outcome_name for s in sts)
            served = tuple(s.served for s in sts)
            exs = [self.status_ex(i) for i in range(len(sts))]  # stall-vs-lost-wakeup evidence, read BEFORE the pollers are stopped
            self._stop_pollers_locked(orderly=True)
            for i, r in enumerate(records):
                logger.warning(
                    "FORMHP-DOOR-EPOCH-RESTART epoch=%d->%d door=%d cause=%s reason=%s who=%d seq=%d record_complete=%d "
                    "req_seen=%d done_seen=%d beat=%d want=%d elapsed_ms=%.3f last_value=%d mirrors=%s poller=%s served=%s "
                    "poller_max_gap_ms=%s poller_max_req_seen=%s poller_sched=%s",
                    old, old + 1, r.door, cause or "unnamed", r.reason_name, r.who, r.seq, int(r.complete), r.req_seen, r.done_seen,
                    r.beat, r.want, r.elapsed_ns / 1e6, r.last_value, [hex(m) for m in r.mirrors if m],
                    outcomes[i] if i < len(outcomes) else "n/a", served[i] if i < len(served) else "n/a",
                    "%.3f" % (exs[i].max_gap_ns / 1e6) if i < len(exs) else "n/a", exs[i].max_req_seen if i < len(exs) else "n/a",
                    ("fifo" if exs[i].sched_policy == 1 else "other") if i < len(exs) else "n/a")
            self.block.zero()
            self.epoch = old + 1
            if on_reset is not None:
                on_reset(self.epoch)
            self._start_locked()
            rec = EpochRecord(old, self.epoch, cause, records, outcomes, served, (time.monotonic() - t0) * 1e3)
            self.epochs.append(rec)
            return rec

    # -- shutdown ------------------------------------------------------------------------------------------------
    def stop(self) -> List[PollerStatus]:
        """Orderly stop (HOST_RELEASE); returns the final statuses. The runtime can be started again only through
        :meth:`restart_epoch` (the mailbox still carries the release)."""
        with self._lock:
            if self._pool is None:
                return []
            L = poller_lib()
            L.formhp_pool_request_stop_all(self._pool)
            L.formhp_pool_join_all(self._pool)
            sts = self.statuses()
            L.formhp_pool_destroy(self._pool)
            self._pool = None
            return sts

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._pool is not None:
                poller_lib().formhp_pool_destroy(self._pool)  # local stop + join, aborts nobody
                self._pool = None
            for t in self.tiers:
                t.close()
            self.block.close()
            from flliper.srt.layers.moe.formhp_cpu_tier import release_cpus

            release_cpus(getattr(self, "_reserved_poller_cpus", ()))
            self._reserved_poller_cpus = ()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def install_from_env(n_layers: int, n_experts: int, **over) -> Optional[DoorRuntime]:
    """The env consumer of the door/CPU tier: ``None`` (nothing built, nothing started) unless ``FLLIPER_FORMHP`` is set, so a
    tree that never passes ``--formhp`` is untouched. Returns a built, NOT started runtime (the caller registers the cold
    experts first, then :meth:`DoorRuntime.start`)."""
    from flliper.srt.environ import envs

    if not envs.FLLIPER_FORMHP.get():
        return None
    return DoorRuntime.create(DoorConfig.from_env(**over), n_layers, n_experts)
