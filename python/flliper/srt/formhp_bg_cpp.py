# SPDX-License-Identifier: Apache-2.0
"""formhp-pkgf-1027 (package F): background work of the TP0 scheduler process in C++, without the GIL (layers/moe/csrc/formhp_bg.cpp).

Measured (FORMHP-DSTEP rank=0 thr=,
CPU-ms per decode round, NF Form B boots 1027_092407 / 222110 / 224750): corridor-trace 0.5-5.7 ms, s108-turn-end-copier
0.8-3.2 ms (max 11), pdflip-l3-write-behind 0.7-1.4 ms.

Parts, each with its own switch (default ON; ``0`` = the old Python way; a build/load/start failure is
named once on a ``FORMHP-BG-CPP <part> OFF`` line and the old way runs):

* ``FLLIPER_FORMHP_BG_CPP_TRACE``  -- the corridor sampler: NVML straight from libnvidia-ml in a C++ thread, samples into a
  shared ring (numpy arrays), Python reads them only on demand (:mod:`flliper.srt.mem_ledger.corridor_trace`).
* ``FLLIPER_FORMHP_BG_CPP_COPIER`` -- the turn-end copier's wait for its copy: a sleeping cuEventQuery poll instead of the
  spin in torch's ``Event.synchronize`` (:func:`flliper.srt.pdflip.d_turn_end_l2.wait_finish`).

Build/load like formhp_plan_cpp / formhp_cpu_nvfp4_avx2 (g++ once per source hash, ctypes, no torch headers, no CUDA
headers: libnvidia-ml and libcuda are bound by dlopen at run time).
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
import threading
from typing import Any, Dict, Optional

from flliper.srt import formhp_cpu_lib_cache as _libs

logger = logging.getLogger(__name__)

#: the C++ source sits with the other Form B host kernels (layers/moe/csrc); this loader sits beside formhp_bg_pin so an
#: instrument (mem_ledger) can import it without the moe package's torch imports
CSRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "layers", "moe", "csrc", "formhp_bg.cpp")
CXXFLAGS = ["-O2", "-std=c++17", "-shared", "-fPIC", "-pthread"]
LDLIBS = ["-ldl"]

ENV_TRACE = "FLLIPER_FORMHP_BG_CPP_TRACE"
ENV_COPIER = "FLLIPER_FORMHP_BG_CPP_COPIER"

#: CTR_STATE values: 1 running, 2 stopped, 3 parked (formhp-z4c-1114: blocked at the host's idle, resumed on the BUSY edge)
#: counter slots of the sampler (mirror of ``enum Ctr`` in csrc/formhp_bg.cpp; checked against formhp_bg_ctr_n())
CTR_WRITTEN, CTR_COST_TOTAL_NS, CTR_COST_MAX_NS, CTR_OVERRUNS, CTR_TID, CTR_ERRORS, CTR_LAST_ERR, CTR_STATE, \
    CTR_PROC_READS, CTR_SELF_BYTES, CTR_CPU_NS = range(11)
CTR_N = 11

_LIB: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()
_BROKEN: Dict[str, str] = {}


def switch_on(env_name: str) -> bool:
    """Default ON; ``0`` / ``off`` / ``false`` / ``no`` = the old Python way."""
    raw = os.environ.get(env_name)
    if raw is None:
        return True
    return str(raw).strip().lower() not in ("0", "off", "false", "no")


def _cache_dir(cxx: str) -> str:
    """The CPU libraries' one directory, bound to the compiler (formhp_cpu_lib_cache: stdlib only, as this module)."""
    return _libs.lib_dir(cxx)


def build_library(force: bool = False) -> str:
    cxx = os.environ.get("CXX") or shutil.which("g++")
    if cxx is None:
        raise RuntimeError("g++ not found")
    with open(CSRC, "rb") as f:
        src = f.read()
    tag = hashlib.sha256(src + " ".join(CXXFLAGS + LDLIBS).encode()).hexdigest()[:16]
    so = os.path.join(_cache_dir(cxx), f"libformhp_bg_{tag}.so")
    if not _libs.ready(so, force):
        tmp = so + f".{os.getpid()}.{threading.get_ident()}.tmp"
        subprocess.run([cxx, *CXXFLAGS, CSRC, "-o", tmp, *LDLIBS], check=True, capture_output=True, text=True)
        _libs.publish(tmp, so)
    return so


def lib() -> ctypes.CDLL:
    """The library, built and loaded once per process. review hybwait-1028 #3: under a lock -- two threads (a lane and
    the copier) asking at once used to build in parallel into the same pid-named tmp file."""
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        _LIB = _load()
        return _LIB


def _load() -> ctypes.CDLL:
    L = _libs.load(build_library)
    vp, i64, ci, cs = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_char_p
    L.formhp_bg_ctr_n.restype = ci
    if L.formhp_bg_ctr_n() != CTR_N:
        raise RuntimeError("formhp_bg counter ABI drift")
    L.formhp_bg_trace_start.restype = vp
    # lib_path, uuid, period_us, cap, proc_every, pid, t, free, self, torch_res, torch_alloc, arena, host_slots, ctr, err
    L.formhp_bg_trace_start.argtypes = [cs, cs, i64, i64, i64, i64, vp, vp, vp, vp, vp, vp, vp, vp, vp]
    L.formhp_bg_trace_stop.restype = None
    L.formhp_bg_trace_stop.argtypes = [vp]
    L.formhp_bg_trace_pause.restype = None  # formhp-z4c-1114 (Z4C17): park / resume the sampler at the host's idle edges
    L.formhp_bg_trace_pause.argtypes = [vp, ci]
    L.formhp_bg_cuda_bind.restype = ci
    L.formhp_bg_cuda_bind.argtypes = [cs]
    L.formhp_bg_event_wait.restype = ci
    L.formhp_bg_event_wait.argtypes = [vp, i64, i64, i64, vp]
    L.formhp_bg_event_spin.restype = ci  # formhp-hybwait-1028
    L.formhp_bg_event_spin.argtypes = [vp, i64, vp]
    return L


def broken(part: str, why: str) -> None:
    """Name a part's failure ONCE; the caller runs the old Python way."""
    if part in _BROKEN:
        return
    _BROKEN[part] = why
    logger.warning("FORMHP-BG-CPP %s OFF: %s -- the Python way runs (named once)", part, why)


def is_broken(part: str) -> bool:
    return part in _BROKEN


def available(part: str, env_name: str) -> Optional[ctypes.CDLL]:
    """The library when the part's switch is on and it builds/loads; else None (a failure is named once)."""
    if not switch_on(env_name) or part in _BROKEN:
        return None
    try:
        return lib()
    except Exception as exc:  # noqa: BLE001 -- the Python way is exact; C++ is the GIL-free path
        broken(part, f"{type(exc).__name__}: {str(exc)[:200]}")
        return None


def place_native_thread(tid: int, name: str) -> str:
    """:func:`flliper.srt.formhp_bg_pin.pin_background_thread` for a NATIVE thread of this process (a C++ thread cannot
    call it from inside): affinity = this process's allowed cpus minus the CPU tier's reserved ones, nice raised -- the
    same rule, the same line, applied by tid. Nothing changes when no cpu is reserved. Never raises."""
    try:
        from flliper.srt import formhp_bg_pin as pin
        from flliper.srt.environ import envs

        if not envs.FLLIPER_FORMHP_BG_PIN.get():
            return f"FORMHP-BG-PIN thread={name} off"
        nice = envs.FLLIPER_FORMHP_BG_NICE.get()
        reserved = pin.reserved_cpus()
        if not reserved:
            return f"FORMHP-BG-PIN thread={name} unchanged (no CPU-tier cpus reserved in this process)"
        free = pin.background_cpus()
        if not free:
            line = f"FORMHP-BG-PIN thread={name} unchanged: every allowed cpu is a CPU-tier cpu {list(reserved)} (no free cpu)"
        else:
            try:
                os.sched_setaffinity(int(tid), free)
                line = f"FORMHP-BG-PIN thread={name} tid={int(tid)} cpus={free} (CPU-tier cpus {list(reserved)} excluded)"
            except OSError as e:
                line = f"FORMHP-BG-PIN thread={name} affinity refused ({e}); unchanged"
        if nice:
            try:
                os.setpriority(os.PRIO_PROCESS, int(tid), max(os.getpriority(os.PRIO_PROCESS, int(tid)), int(nice)))
                line += f" nice={os.getpriority(os.PRIO_PROCESS, int(tid))}"
            except OSError as e:
                line += f" nice refused ({e})"
        logger.info(line)
        return line
    except Exception as exc:  # noqa: BLE001 -- a placement failure never stops the thread
        return f"FORMHP-BG-PIN thread={name} pin raised {type(exc).__name__}"


# ---------------------------------------------------------------------------------------------------------------------
# the copier's wait (FLLIPER_FORMHP_BG_CPP_COPIER)
# ---------------------------------------------------------------------------------------------------------------------
#: env hook for tests: the CUDA driver library to bind ("" = the libcuda.so.1 this process already loaded, RTLD_NOLOAD)
CUDA_LIB_ENV = "FLLIPER_FORMHP_BG_CPP_CUDA_LIB"
#: the sleep between two cuEventQuery polls grows from MIN to MAX microseconds (completion is seen at most MAX later)
WAIT_MIN_SLEEP_US = 20
WAIT_MAX_SLEEP_US = 200
_CUDA_BOUND: Optional[bool] = None
#: [queries, waited ns, CPU ns] summed over every native wait of this process (an instrument; read by the copier lines)
WAIT_STATS = None


def _bind_cuda(part: str) -> bool:
    """Bind cuEventQuery once per process (the binding is process-wide in the library). A failure is named once for
    ``part`` and every later caller of any part sees it as unbound."""
    global _CUDA_BOUND
    if _CUDA_BOUND is not None:
        return _CUDA_BOUND
    L = lib()
    try:
        rc = int(L.formhp_bg_cuda_bind(os.environ.get(CUDA_LIB_ENV, "").encode()))
    except Exception as exc:  # noqa: BLE001
        rc = -9
        broken(part, f"cuda bind raised {type(exc).__name__}: {exc}")
    _CUDA_BOUND = rc == 0
    if rc != 0:
        broken(part, f"cuEventQuery not bindable (rc={rc}: libcuda not loaded in this process / symbol missing)")
    else:
        logger.info("FORMHP-BG-CPP cuEventQuery bound (by %s): the turn-end copier (FLLIPER_FORMHP_BG_CPP_COPIER, "
                    "sleep %d..%d us) and the hybrid spin-then-block waits (FLLIPER_FORMHP_HYBWAIT) poll in C++ "
                    "without the GIL", part, WAIT_MIN_SLEEP_US, WAIT_MAX_SLEEP_US)
    return _CUDA_BOUND


def event_wait_native(event_ptr: int) -> int:
    """Wait for a CUDA event (raw ``cudaEvent_t``) in C++ without spinning and without the GIL.

    0 = complete. Non-zero = the caller runs its old wait (``Event.synchronize``), which also raises any CUDA error the
    way it always did: -1 = not available (switch off, library or driver binding failed -- named once), >0 = the error
    cuEventQuery returned."""
    global WAIT_STATS
    L = available("COPIER", ENV_COPIER)
    if L is None:
        return -1
    if not _bind_cuda("COPIER"):
        return -1
    if WAIT_STATS is None:
        WAIT_STATS = (ctypes.c_int64 * 3)()
    if not event_ptr:
        return -1
    return int(L.formhp_bg_event_wait(ctypes.c_void_p(int(event_ptr)), WAIT_MIN_SLEEP_US, WAIT_MAX_SLEEP_US, 0,
                                      WAIT_STATS))


# ---------------------------------------------------------------------------------------------------------------------
# formhp-hybwait-1028: the spin half of formhp_blocking_sync's spin-then-block waits
# ---------------------------------------------------------------------------------------------------------------------
#: the hybrid wait's switch (shared with formhp_blocking_sync: ``0`` = park at once, the formhp-blocksync-1027 behaviour)
ENV_HYBWAIT = "FLLIPER_FORMHP_HYBWAIT"
#: formhp_bg_event_spin: a CUDA error e comes back as SPIN_ERR_BASE + e (review hybwait-1028 #2: never 1 = "park")
SPIN_ERR_BASE = 1000


def event_spin_native(event_ptr: int, spin_ns: int, out: Any = None) -> int:
    """Poll a CUDA event (raw ``cudaEvent_t``) for at most ``spin_ns`` in C++ (cuEventQuery + pause, no GIL).

    0 = complete inside the spin; 1 = still running (the caller parks on its blocking event); ``SPIN_ERR_BASE + e`` = the
    CUDA error ``e`` cuEventQuery returned (the caller parks, its ``synchronize`` raises it as before); -1 = not available
    (no handle, switch off, library or driver binding failed -- named once). ``out``: a ``(c_int64 * 2)`` for [queries,
    ns spent]."""
    if not event_ptr:
        return -1
    L = available("HYBWAIT", ENV_HYBWAIT)
    if L is None or not _bind_cuda("HYBWAIT"):
        return -1
    return int(L.formhp_bg_event_spin(ctypes.c_void_p(int(event_ptr)), int(spin_ns), out))


__all__ = ["ENV_TRACE", "ENV_COPIER", "available", "broken", "is_broken", "lib", "switch_on", "build_library",
           "place_native_thread", "event_wait_native", "event_spin_native", "ENV_HYBWAIT"]
