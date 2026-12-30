# SPDX-License-Identifier: Apache-2.0
"""Form B host waits that park the thread instead of spinning a core (formhp-blocksync-1027).

WHY
---
Nobody in the tree sets a CUDA wait mode: there is no ``cudaSetDeviceFlags`` anywhere, so every context runs
``cudaDeviceScheduleAuto``, which SPINS whenever the process has fewer active contexts than the host has logical CPUs --
always on this rig. Every host synchronisation (``stream.synchronize()``, ``torch.cuda.synchronize()``, a plain
``Event.synchronize()``, and every IMPLICIT one: a D2H into pageable memory, ``.tolist()`` / ``.cpu()`` of a device
tensor, a pageable H2D without ``non_blocking``) burns a full core for as long as the card needs. Measured on Form B:
``proc_cpu`` 320-427 ms per decode round (~11 cores); the 3080 peers' swap thread alone spun 278-554 ms per PREPARE job
(``formhp_swap_cascade.SwapMailbox.put_block_runs``). The same class was fixed once for ONE thread (WDSPIN-1023, the
barlink watchdog: ``barlink_abort_gate.make_poll_wait_event``) and once for the peer's round waiter
(``formhp_peer_graph._RoundWaiter``, 3cbf09c09); this module is the general form.

WHAT
----
1. ``arm_peer_blocking_sync`` -- the Form B PEER processes (TP1/TP2, the 3080s): ``cudaDeviceScheduleBlockingSync`` on the
   primary context of the rank's card BEFORE the context exists (``run_scheduler_process``, first statement). Driver API
   through ctypes (``libcuda.so.1``: ONE driver per process, whichever libcudart copy torch bundles; the runtime's
   ``cudaSetDeviceFlags`` would need ``cudaSetDevice`` first, which since CUDA 12 CREATES the context, and it acts on the
   calling runtime copy's current device, not torch's). ``cuDevicePrimaryCtxGetState`` reads the current flags without
   creating a context; ``cuDevicePrimaryCtxSetFlags_v2`` replaces ONLY the three scheduling bits (the coredump bits a
   driver or a witness may have put there stay). A context that already exists is named
   (``FORMHP-PEER-BLOCKSYNC CONTEXT-ALREADY-ACTIVE``) and never aborts the boot. Switch
   ``FLLIPER_FORMHP_PEER_BLOCKING_SYNC`` (default ON). ``report_peer_blocking_sync`` reads the flags back once the
   Scheduler is up (``FORMHP-PEER-BLOCKSYNC verified``). The arm runs BEFORE the logger is configured, so its own lines
   are kept (``formhp-blocksynclog-1108``, the FORMHP-TRITON-CACHE pattern of d564f1fa1) and
   ``report_armed_blocking_sync`` re-emits them once the logger stands; warning lines count the same way.
2. ``wait_stream`` / ``sync_device`` / ``predrain`` -- every OTHER thread (the host's staging thread, its parallel lanes,
   the peers' ``formhp-swap-peer*`` threads) and every thread of a peer waits on a ``cudaEventBlockingSync`` event
   recorded on the stream it would have synchronised: the same work, the thread parked in the driver. An implicit sync is
   preceded by ``predrain`` (the stream drained by the blocking event first, so the implicit wait finds nothing left).
   Switch ``FLLIPER_FORMHP_BG_BLOCKING_WAIT`` (default ON).
3. NOT the host's (TP0) main thread: a parked thread wakes 10-50 us later than a spinning one, and the scheduler thread
   is the decode round's critical path. There every helper keeps the old ``stream.synchronize()`` exactly (an A/B is
   for a later boot). ``h2d_small`` is the exception that costs nothing anywhere: a small pageable H2D (index lists,
   headers, scale vectors) is copied from page-locked memory without ``non_blocking=False``'s stream sync -- the stream
   order is unchanged, only the host wait goes.

HYBRID (formhp-hybwait-1028, default ON, ``FLLIPER_FORMHP_HYBWAIT``; ``0`` = park at once, the 1027 behaviour above)
------------------------------------------------------------------------------------------------------------------
Measured on the device (formb139 c0f947cf77, same load, DSTEP wall ms per round, blocksync off -> on): bs2 28.2 -> 39.2,
bs3 38.1 -> 42.4, bs4 47.4 -> 55.7, bs5 59.3 -> 60.1, bs6 64.1 -> 56.1; prefill <1024 504 -> 429 tok/s, 1024-4096
1631 -> 1426. Parking costs the wake latency (10-50 us, review K7) on every wait -- ~480 waits per prefill chunk --
and it only pays where spinning threads steal cpu (bs6). So every wait of this module is SPIN-THEN-BLOCK now:

1. the event is recorded as before (a ``cudaEventBlockingSync`` event of this thread);
2. SPIN: ``formhp_bg_event_spin`` (csrc/formhp_bg.cpp) polls ``cuEventQuery`` with ``pause`` between two polls -- never
   ``sched_yield`` (formhp-doorspin-1027: a yield hands the cpu to a runnable stranger) -- for at most the site's BUDGET,
   in C++ with the GIL released (a Python poll loop would hold the GIL between two queries and stall the scheduler
   thread);
3. BLOCK: still running after the budget -> ``Event.synchronize()`` on the blocking event: parked, exactly as in 1027.

The BUDGET is learned per wait site (``site`` argument, else the caller's code location), :func:`spin_budget_ns`: an
EWMA (1/8) of the measured wait durations that ended within the cap and an EWMA of the fraction that did. A site whose
waits are short gets ``2 x EWMA + floor`` (glibc's adaptive mutex rule, ``PTHREAD_MUTEX_ADAPTIVE_NP``: spin ~2x the
average that used to succeed), capped at ``FLLIPER_FORMHP_HYBWAIT_CAP_US`` (150); a site whose waits are mostly longer
than the cap spins only the floor (``FLLIPER_FORMHP_HYBWAIT_FLOOR_US``, 5): spinning cannot shorten a wait that outlasts
the cap, the park costs the same wake either way. UNDER CPU PRESSURE the budget shrinks: the runnable count of
``/proc/loadavg`` against the process's cpus (affinity), both minus the CPU tier's reserved cpus (its pinned door workers spin there
and are always runnable; sampled at most every 10 ms), scales it linearly from 1 at 50 % to 0 at 100 % (``_P_LO`` /
``_P_HI``),
and at most ``FLLIPER_FORMHP_HYBWAIT_MAX_SPINNERS`` (2) threads of the process spin at once (a third parks at once) --
the bs6 case, where the park measured faster, parks again. The swap engine's C++ wait (``formhp_swap_wait_spin``) takes
its budget from the same site table (site ``swap_engine``). A spinner slot is held for the SPIN only (``release_spin``
before the park); a floor-only spin holds none.

PEER CONTEXT (``FLLIPER_FORMHP_PEER_BLOCKING_SYNC``) stays cudaDeviceScheduleBlockingSync: the flag only decides the
waits NOT routed through here (torch's implicit syncs, the C++ peer loop's body wait, which parks on purpose -- 30 ms of
device work, the next request ms behind). The peer's critical-path wait (the arm phase of formhp_peer_loop.cpp) spins on
its own word + cuEventQuery and never consults the flag. ScheduleYield is the sched_yield storm (doorspin-1027),
ScheduleAuto = spin on this rig (fewer contexts than cpus): both bring the unbounded spin back for every unrouted sync.
The routed peer waits (swap thread, COMMIT, predrain, PLE verify) are spin-then-block like every other.

One ``FORMHP-HYBWAIT`` line per minute per process (the first wait after 60 s writes it): per site n, spin_hits,
park_hits, mean wait us, current budget us; pressure and the spinner high-water mark.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

PEER_ENV = "FLLIPER_FORMHP_PEER_BLOCKING_SYNC"
BG_ENV = "FLLIPER_FORMHP_BG_BLOCKING_WAIT"
#: driver API (cuda.h): the three scheduling bits of a context's flags; BLOCKING_SYNC == cudaDeviceScheduleBlockingSync
CU_CTX_SCHED_MASK = 0x07
CU_CTX_SCHED_AUTO = 0x00
CU_CTX_SCHED_SPIN = 0x01
CU_CTX_SCHED_YIELD = 0x02
CU_CTX_SCHED_BLOCKING_SYNC = 0x04
_SCHED_NAME = {CU_CTX_SCHED_AUTO: "auto", CU_CTX_SCHED_SPIN: "spin", CU_CTX_SCHED_YIELD: "yield",
               CU_CTX_SCHED_BLOCKING_SYNC: "blocking_sync"}

#: process state: ``peer`` = this process is a Form B peer with the switch on (its main thread waits blocking too);
#: ``verdict`` = what arm_peer_blocking_sync did ("" = not called)
_STATE: Dict[str, Any] = {"peer": False, "verdict": "", "gpu_id": None, "tp_rank": None}
#: instrument: waits that parked on a blocking event / that kept the stream synchronize
#: formhp-hybwait-1028: spin_hits = the event completed inside the spin budget, park_hits = parked after it
STATS: Dict[str, int] = {"blocking": 0, "spin": 0, "predrain": 0, "event_failed": 0, "spin_hits": 0, "park_hits": 0}
_TL = threading.local()


def _env_bool(name: str, default: bool = True) -> bool:
    """EnvBool parsing (environ.py) without the registry: unit tests and the pre-import call site read it the same way."""
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return default
    v = v.strip().lower()
    if v in ("true", "1", "yes", "y", "on"):
        return True
    if v in ("false", "0", "no", "n", "off"):
        return False
    return default


def peer_switch_on() -> bool:
    return _env_bool(PEER_ENV, True)


def bg_switch_on() -> bool:
    return _env_bool(BG_ENV, True)


def is_formb_peer(tp_rank: int) -> bool:
    """A Form B peer rank: ``FLLIPER_FORMHP`` on, the peer detach requested (default on), TP rank != 0 (the host is TP0 --
    the same rule ``formhp_detach.detach_after_scheduler_init`` falls back to before the boot agreement exists)."""
    return _env_bool("FLLIPER_FORMHP", False) and _env_bool("FLLIPER_FORMHP_PEER_DETACH", True) and int(tp_rank) != 0


def sched_name(flags: int) -> str:
    return _SCHED_NAME.get(int(flags) & CU_CTX_SCHED_MASK, f"0x{int(flags) & CU_CTX_SCHED_MASK:x}")


class LibCuda:
    """The four driver calls, through ctypes on ``libcuda.so.1``. A test substitutes any object with the same methods."""

    def __init__(self, lib: Any = None):
        self.lib = lib if lib is not None else ctypes.CDLL("libcuda.so.1")
        # CUDA >= 11: the _v2 entry accepts an ACTIVE primary context (the v1 one refuses it with
        # CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE); cuda.h maps cuDevicePrimaryCtxSetFlags to _v2 the same way
        self._set = getattr(self.lib, "cuDevicePrimaryCtxSetFlags_v2", None) or self.lib.cuDevicePrimaryCtxSetFlags

    def init(self) -> int:
        return int(self.lib.cuInit(ctypes.c_uint(0)))

    def device_get(self, ordinal: int) -> Tuple[int, int]:
        d = ctypes.c_int(0)
        rc = int(self.lib.cuDeviceGet(ctypes.byref(d), ctypes.c_int(int(ordinal))))
        return rc, int(d.value)

    def primary_state(self, dev: int) -> Tuple[int, int, int]:
        f = ctypes.c_uint(0)
        a = ctypes.c_int(0)
        rc = int(self.lib.cuDevicePrimaryCtxGetState(ctypes.c_int(int(dev)), ctypes.byref(f), ctypes.byref(a)))
        return rc, int(f.value), int(a.value)

    def primary_set_flags(self, dev: int, flags: int) -> int:
        return int(self._set(ctypes.c_int(int(dev)), ctypes.c_uint(int(flags))))


def _ordinal(gpu_id: Any) -> int:
    return int(getattr(gpu_id, "index", gpu_id) or 0)


#: formhp-blocksynclog-1108: the lines arm_peer_blocking_sync wrote in THIS process. The arm runs first in
#: run_scheduler_process, before configure_logger/configure_scheduler_process set the logger up -- there an INFO/WARNING
#: line goes nowhere and only the later "verified" line of report_peer_blocking_sync shows (same loss as FORMHP-TRITON-
#: CACHE, fixed there in d564f1fa1). The lines are kept here; report_armed_blocking_sync() re-emits them once the logger
#: stands. Warning lines (CONTEXT-ALREADY-ACTIVE, FAILED) are kept exactly like the info lines.
_ARMED_LINES: List[Tuple[str, str, tuple]] = []


def _note(log: Any, level: str, msg: str, *args: Any) -> None:
    """Log now (a configured logger keeps working as before) and keep the line for the late report."""
    _ARMED_LINES.append((level, msg, args))
    getattr(log, level)(msg, *args)


def arm_peer_blocking_sync(tp_rank: int, gpu_id: Any, *, driver: Any = None, log: Any = None) -> str:
    """``run_scheduler_process``, before anything of the rank can create its CUDA context: on a Form B peer, the primary
    context of ``gpu_id`` (the ordinal torch's ``set_device`` will use, under the process's CUDA_VISIBLE_DEVICES) gets
    ``CU_CTX_SCHED_BLOCKING_SYNC``. Never raises. Returns the verdict: ``not_peer`` / ``off`` / ``set`` /
    ``set_active`` (the context already existed: named, the flags written anyway) / ``failed``."""
    log = log or logger
    _STATE.update(tp_rank=int(tp_rank), gpu_id=gpu_id)
    if not is_formb_peer(tp_rank):
        _STATE.update(peer=False, verdict="not_peer")
        return "not_peer"
    if not peer_switch_on():
        _STATE.update(peer=False, verdict="off")
        _note(log, "info",
              "FORMHP-PEER-BLOCKSYNC off (%s=0): TP%d keeps cudaDeviceScheduleAuto -- every host sync of this peer "
              "spins a core", PEER_ENV, int(tp_rank))
        return "off"
    _STATE["peer"] = True  # the waits of this process (main thread included) take the blocking events from here on
    ordinal = _ordinal(gpu_id)
    try:
        drv = driver if driver is not None else LibCuda()
        rc = drv.init()
        if rc != 0:
            raise RuntimeError(f"cuInit rc={rc}")
        rc, dev = drv.device_get(ordinal)
        if rc != 0:
            raise RuntimeError(f"cuDeviceGet({ordinal}) rc={rc}")
        rc, flags, active = drv.primary_state(dev)
        if rc != 0:
            raise RuntimeError(f"cuDevicePrimaryCtxGetState rc={rc}")
        new = (int(flags) & ~CU_CTX_SCHED_MASK) | CU_CTX_SCHED_BLOCKING_SYNC
        if active:
            _note(log, "warning",
                "FORMHP-PEER-BLOCKSYNC CONTEXT-ALREADY-ACTIVE TP%d cuda:%d flags=0x%x sched=%s: the primary context was "
                "created before run_scheduler_process could set the wait mode (something earlier initialised this card) "
                "-- the flags are written anyway, their effect on a live context is not guaranteed; the swap / staging "
                "waits of this peer still park on blocking events (%s). No abort.",
                int(tp_rank), ordinal, int(flags), sched_name(flags), BG_ENV)
        rc = drv.primary_set_flags(dev, new)
        if rc != 0:
            raise RuntimeError(f"cuDevicePrimaryCtxSetFlags(0x{new:x}) rc={rc}")
        verdict = "set_active" if active else "set"
        _STATE["verdict"] = verdict
        _note(log, "info",
              "FORMHP-PEER-BLOCKSYNC %s TP%d cuda:%d flags 0x%x(%s) -> 0x%x(%s)%s: every host sync of this peer parks "
                 "its thread in the driver instead of spinning a core (%s=0 = the old spin)", verdict, int(tp_rank),
                 ordinal, int(flags), sched_name(flags), new, sched_name(new),
                 " on an ACTIVE context" if active else " before its primary context exists", PEER_ENV)
        return verdict
    except Exception as exc:  # noqa: BLE001 -- a wait mode never stops a rank
        _STATE["verdict"] = "failed"
        _note(log, "warning",
              "FORMHP-PEER-BLOCKSYNC FAILED TP%d cuda:%d: %s: %s -- the context keeps cudaDeviceScheduleAuto (spin); "
                    "the swap / staging waits still park on blocking events. No abort.", int(tp_rank), ordinal,
                    type(exc).__name__, exc)
        return "failed"


def report_armed_blocking_sync(log: Any = None) -> int:
    """Re-emit the lines the early ``arm_peer_blocking_sync`` noted, once the logger stands (called after
    ``configure_scheduler_process`` in ``run_scheduler_process``). Warning lines (CONTEXT-ALREADY-ACTIVE, FAILED) count
    exactly like the info lines. The silent cases stay silent: ``not_peer`` never logged, and an arm that never ran has
    nothing to say -- no line is invented here. Returns the number of lines emitted. Never raises."""
    log = log or logger
    n = 0
    try:
        for level, msg, args in list(_ARMED_LINES):
            getattr(log, level)(msg, *args)
            n += 1
    except Exception:  # noqa: BLE001 -- a log line never stops a rank
        return n
    return n


def report_peer_blocking_sync(*, driver: Any = None, log: Any = None) -> Optional[str]:
    """After the Scheduler is up (the context exists): the flags the driver reports for the peer's card, one line.
    None when this process is no armed peer. Never raises."""
    log = log or logger
    if not _STATE.get("peer") or _STATE.get("verdict") not in ("set", "set_active", "failed"):
        return None
    ordinal = _ordinal(_STATE.get("gpu_id"))
    try:
        drv = driver if driver is not None else LibCuda()
        rc, dev = drv.device_get(ordinal)
        if rc != 0:
            raise RuntimeError(f"cuDeviceGet({ordinal}) rc={rc}")
        rc, flags, active = drv.primary_state(dev)
        if rc != 0:
            raise RuntimeError(f"cuDevicePrimaryCtxGetState rc={rc}")
        ok = (int(flags) & CU_CTX_SCHED_MASK) == CU_CTX_SCHED_BLOCKING_SYNC
        log.info("FORMHP-PEER-BLOCKSYNC %s TP%s cuda:%d flags=0x%x sched=%s active=%d (armed: %s)",
                 "verified" if ok else "NOT-IN-EFFECT", _STATE.get("tp_rank"), ordinal, int(flags), sched_name(flags),
                 int(active), _STATE.get("verdict"))
        return "verified" if ok else "not_in_effect"
    except Exception as exc:  # noqa: BLE001 -- an instrument
        log.warning("FORMHP-PEER-BLOCKSYNC check failed: %s: %s", type(exc).__name__, exc)
        return "check_failed"


def is_peer_process() -> bool:
    return bool(_STATE.get("peer"))


def formb_peer_role() -> bool:
    """formhp-peerdeadlock-1103: this process IS a Form B peer rank (``is_formb_peer`` of the TP rank ``arm_peer_blocking_sync`` recorded) --
    independent of the blocking-sync switch, unlike :func:`is_peer_process`. False before the arming ran."""
    tr = _STATE.get("tp_rank")
    try:
        return tr is not None and is_formb_peer(int(tr))
    except Exception:  # noqa: BLE001
        return False


def blocking_wanted() -> bool:
    """Should the CALLING thread wait on a blocking event? Off the main thread: ``FLLIPER_FORMHP_BG_BLOCKING_WAIT``. On
    the main thread: only in an armed Form B peer -- never on the host's (TP0) scheduler thread (wake latency on the
    decode's critical path, item 3 of formhp-blocksync-1027)."""
    if threading.current_thread() is threading.main_thread():
        return bool(_STATE.get("peer"))
    return bg_switch_on()


def _event_for(stream: Any) -> Any:
    import torch

    cache = getattr(_TL, "events", None)
    if cache is None:
        cache = _TL.events = {}
    key = (getattr(stream, "device_index", None), int(getattr(stream, "cuda_stream", 0) or 0) or id(stream))
    ev = cache.get(key)
    if ev is None:
        ev = torch.cuda.Event(blocking=True)
        cache[key] = ev
    return ev


# ---------------------------------------------------------------------------------------------------------------------
# formhp-hybwait-1028: spin-then-block
# ---------------------------------------------------------------------------------------------------------------------
HYB_ENV = "FLLIPER_FORMHP_HYBWAIT"
HYB_CAP_ENV = "FLLIPER_FORMHP_HYBWAIT_CAP_US"
HYB_FLOOR_ENV = "FLLIPER_FORMHP_HYBWAIT_FLOOR_US"
HYB_SPINNERS_ENV = "FLLIPER_FORMHP_HYBWAIT_MAX_SPINNERS"
HYB_P_LO_ENV = "FLLIPER_FORMHP_HYBWAIT_P_LO"
HYB_P_HI_ENV = "FLLIPER_FORMHP_HYBWAIT_P_HI"
DEFAULT_CAP_US = 150.0
DEFAULT_FLOOR_US = 5.0
DEFAULT_MAX_SPINNERS = 2
EWMA_ALPHA = 1.0 / 8.0
#: below this EWMA fraction of waits that ended within the cap a site only spins the floor
SHORT_FRAC_MIN = 0.25
#: CPU pressure (runnable tasks / host cpus): full budget up to P_LO, linearly down to 0 at P_HI
P_LO, P_HI = 0.5, 1.0
PRESSURE_EVERY_S = 0.010
LOG_EVERY_S = 60.0


def hybrid_on() -> bool:
    return _env_bool(HYB_ENV, True)


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    try:
        return float(v) if v not in (None, "") else default
    except ValueError:
        return default


class SiteStats:
    """One wait site: the learned state of :func:`spin_budget_ns` and the minute window's counters."""

    __slots__ = ("ewma_short_ns", "short_frac", "n", "spin_hits", "park_hits", "wait_ns", "last_budget_ns")

    def __init__(self, cap_ns: float):
        # optimistic start: a new site spins the full cap until its waits say otherwise
        self.ewma_short_ns = cap_ns / 2.0
        self.short_frac = 1.0
        self.n = self.spin_hits = self.park_hits = self.wait_ns = 0
        self.last_budget_ns = 0

    def learn(self, wait_ns: float, cap_ns: float) -> None:
        short = wait_ns <= cap_ns
        self.short_frac += EWMA_ALPHA * ((1.0 if short else 0.0) - self.short_frac)
        if short:
            self.ewma_short_ns += EWMA_ALPHA * (float(wait_ns) - self.ewma_short_ns)


def pressure_factor(pressure: float, lo: Optional[float] = None, hi: Optional[float] = None) -> float:
    """1 up to ``lo`` (P_LO), 0 from ``hi`` (P_HI) on, linear between."""
    lo = P_LO if lo is None else lo
    hi = P_HI if hi is None else hi
    if pressure <= lo:
        return 1.0
    if pressure >= hi or hi <= lo:
        return 0.0
    return (hi - pressure) / (hi - lo)


def spin_budget_ns(st: SiteStats, *, cap_ns: float, floor_ns: float, pressure: float = 0.0, spinners: int = 0,
                   max_spinners: int = DEFAULT_MAX_SPINNERS, p_lo: Optional[float] = None,
                   p_hi: Optional[float] = None) -> int:
    """How long the next wait of this site polls before it parks (ns). Pure: the site's state, the knobs, the load.

    * mostly-long site (short_frac < SHORT_FRAC_MIN): the floor -- spinning cannot shorten a wait beyond the cap;
    * else ``2 x EWMA(short waits) + floor``, capped (glibc adaptive mutex: spin ~2x what used to succeed);
    * x :func:`pressure_factor` (CPU load); 0 once ``max_spinners`` threads of this process already spin."""
    if spinners >= max_spinners or cap_ns <= 0:
        return 0
    floor_ns = max(0.0, min(floor_ns, cap_ns))
    if st.short_frac < SHORT_FRAC_MIN:
        b = floor_ns
    else:
        b = min(cap_ns, 2.0 * st.ewma_short_ns + floor_ns)
    return int(b * pressure_factor(pressure, p_lo, p_hi))


def _affinity_cpus() -> int:
    try:
        from flliper.srt.formhp_bg_pin import process_cpus

        # formhp-schedcore-1104: the process's cpus (an import on the pinned scheduler-main would otherwise see its own core alone)
        return max(1, len(process_cpus(include_core=True)))
    except Exception:  # noqa: BLE001 -- no affinity API: every cpu of the host
        return max(1, os.cpu_count() or 1)


class _Hyb:
    """Process-wide state of the hybrid waits: the site table, the spinner count, the pressure sample, the minute line."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.sites: Dict[str, SiteStats] = {}
        self.spinners = 0
        self.spinners_hw = 0
        self.pressure = 0.0
        self.pressure_t = float("-inf")
        self.ncpu = _affinity_cpus()  # review hybwait-1028 #4: the cpus this process may run on
        self.log_t = time.monotonic()
        self.cap_ns = _env_float(HYB_CAP_ENV, DEFAULT_CAP_US) * 1000.0
        self.floor_ns = _env_float(HYB_FLOOR_ENV, DEFAULT_FLOOR_US) * 1000.0
        self.max_spinners = int(_env_float(HYB_SPINNERS_ENV, DEFAULT_MAX_SPINNERS))
        self.p_lo = _env_float(HYB_P_LO_ENV, P_LO)
        self.p_hi = _env_float(HYB_P_HI_ENV, P_HI)


_H = _Hyb()
#: test hook: the clock of the pressure sample and the minute line
_clock: Callable[[], float] = time.monotonic


def _read_runnable() -> Optional[int]:
    """The runnable scheduling entities right now (4th field of /proc/loadavg, ``running/total``)."""
    try:
        with open("/proc/loadavg", "rb") as f:
            return int(f.read().split()[3].split(b"/")[0])
    except Exception:  # noqa: BLE001 -- no pressure reading: no shrink
        return None


def _reserved_n() -> int:
    """The CPU tier's reserved cpus (formhp_bg_pin): its pinned door workers are runnable whenever they spin, on cpus no
    wait of this module runs on -- counted out of both sides of the pressure."""
    try:
        from flliper.srt.formhp_bg_pin import reserved_cpus

        return len(reserved_cpus())
    except Exception:  # noqa: BLE001
        return 0


def cpu_pressure(now: Optional[float] = None) -> float:
    """(runnable - reserved) / (host cpus - reserved), sampled at most every PRESSURE_EVERY_S (one small read of
    /proc/loadavg). ``reserved`` = the CPU tier's cpus (:func:`_reserved_n`)."""
    t = _clock() if now is None else now
    if t - _H.pressure_t >= PRESSURE_EVERY_S:
        r = _read_runnable()
        if r is None:
            _H.pressure = 0.0
        else:
            res = min(_reserved_n(), _H.ncpu - 1)
            _H.pressure = max(0, r - res) / float(_H.ncpu - res)
        _H.pressure_t = t
    return _H.pressure


def caller_site(depth: int = 2) -> str:
    """``function:line`` of the frame ``depth`` levels above this function (2 = the caller's caller)."""
    try:
        f = sys._getframe(depth)
        return f"{f.f_code.co_name}:{f.f_lineno}"
    except Exception:  # noqa: BLE001
        return "?"


def _site(name: str) -> SiteStats:
    st = _H.sites.get(name)
    if st is None:
        with _H.lock:
            st = _H.sites.get(name)
            if st is None:
                st = _H.sites[name] = SiteStats(_H.cap_ns)
    return st


def _holds_slot(budget_ns: int) -> bool:
    """A spin longer than the floor holds a spinner slot; a floor-only spin (a mostly-long site) never does."""
    return budget_ns > _H.floor_ns


def begin_spin(site: str) -> int:
    """The spin budget (ns) of the next wait at ``site``. A budget above the floor holds a spinner slot for the SPIN only:
    the caller gives it back with :func:`release_spin` right after the spin, before it parks (review hybwait-1028 #1: a
    slot held through the park let two parked lane waits make every short critical wait park at once)."""
    if not hybrid_on():
        return 0
    st = _site(site)
    with _H.lock:
        b = spin_budget_ns(st, cap_ns=_H.cap_ns, floor_ns=_H.floor_ns, pressure=cpu_pressure(),
                           spinners=_H.spinners, max_spinners=_H.max_spinners, p_lo=_H.p_lo, p_hi=_H.p_hi)
        if _holds_slot(b):
            _H.spinners += 1
            _H.spinners_hw = max(_H.spinners_hw, _H.spinners)
    st.last_budget_ns = b
    return b


def release_spin(budget_ns: int) -> None:
    """The spin of a wait begun with ``budget_ns`` is over: its spinner slot (if it held one) is free again. Call exactly
    once per :func:`begin_spin`, BEFORE the park."""
    if not _holds_slot(budget_ns):
        return
    with _H.lock:
        _H.spinners = max(0, _H.spinners - 1)


def end_spin(site: str, budget_ns: int, wait_ns: float, spin_hit: bool) -> None:
    """Account one finished wait of ``site``: learn its duration, count spin/park, the minute line. Holds no slot (that
    went back with :func:`release_spin`); ``budget_ns`` is kept for the call sites' symmetry."""
    del budget_ns
    st = _site(site)
    with _H.lock:
        st.learn(wait_ns, _H.cap_ns)
        st.n += 1
        st.wait_ns += int(wait_ns)
        if spin_hit:
            st.spin_hits += 1
            STATS["spin_hits"] += 1
        else:
            st.park_hits += 1
            STATS["park_hits"] += 1
    _maybe_log()


def _maybe_log(now: Optional[float] = None, log: Any = None) -> Optional[str]:
    """The FORMHP-HYBWAIT line once per LOG_EVERY_S (written by the first wait after it); the window resets."""
    t = _clock() if now is None else now
    if t - _H.log_t < LOG_EVERY_S:
        return None
    with _H.lock:
        if t - _H.log_t < LOG_EVERY_S:
            return None
        span = t - _H.log_t
        _H.log_t = t
        parts: List[str] = []
        for name, st in sorted(_H.sites.items(), key=lambda kv: -kv[1].n):
            if st.n == 0:
                continue
            parts.append(f"{name} n={st.n} spin={st.spin_hits} park={st.park_hits} "
                         f"mean_us={st.wait_ns / st.n / 1000.0:.1f} budget_us={st.last_budget_ns / 1000.0:.0f}")
            st.n = st.spin_hits = st.park_hits = st.wait_ns = 0
        hw = _H.spinners_hw
        _H.spinners_hw = _H.spinners
    line = (f"FORMHP-HYBWAIT {span:.0f}s mode={'hybrid' if hybrid_on() else 'park'} cap_us={_H.cap_ns / 1000.0:.0f} "
            f"pressure={_H.pressure:.2f} spinners_hw={hw} | " + (" | ".join(parts) if parts else "no waits"))
    (log or logger).info(line)
    return line


_BG: Any = None


def _native_spin(ev: Any, budget_ns: int, out: Any) -> int:
    """The C++ spin (formhp_bg_cpp.event_spin_native): 0 done, 1 park, >1 CUDA error, -1 unavailable."""
    try:
        ptr = int(getattr(ev, "cuda_event", 0) or 0)
    except Exception:  # noqa: BLE001
        ptr = 0
    if not ptr:
        return -1
    global _BG
    try:
        if _BG is None:
            from flliper.srt import formhp_bg_cpp as _bg

            _BG = _bg
        return _BG.event_spin_native(ptr, budget_ns, out)
    except Exception:  # noqa: BLE001 -- the park below is exact
        return -1


def wait_event(ev: Any, site: Optional[str] = None) -> bool:
    """Spin-then-block on a RECORDED event: poll it in C++ for the site's budget (GIL released), then park on
    ``ev.synchronize()`` (a ``cudaEventBlockingSync`` event parks; any other waits as its context's flags say). Without
    the native spin (no raw handle, library/driver unavailable) one ``query()`` and the park. Switch off
    (``FLLIPER_FORMHP_HYBWAIT=0``): the park at once. Returns True when the event was seen done without parking."""
    name = site or caller_site(2)
    t0 = time.perf_counter_ns()
    budget = begin_spin(name)
    hit = False
    rc = -1
    try:
        if budget > 0:
            rc = _native_spin(ev, budget, None)  # the wait is timed here; the C++ counters are not needed
            hit = rc == 0
    finally:
        release_spin(budget)  # the slot is the SPIN's: free before the park (review hybwait-1028 #1)
    try:
        if rc == -1 and hybrid_on():  # no native spin: one query (~1 us) saves the park when the work is already done
            q = getattr(ev, "query", None)
            if q is not None:
                try:
                    hit = bool(q())
                except Exception:  # noqa: BLE001 -- the synchronize below raises it the way it always did
                    hit = False
        if not hit:
            ev.synchronize()
    finally:
        end_spin(name, budget, time.perf_counter_ns() - t0, hit)
    return hit


#: (thread, function, look) or None: what the CARD may be waiting for from that thread (:func:`owe`)
_OWED: List[Any] = [None]
#: the thread that has ever owed the card a word in this process: it will again (:func:`may_empty_card`)
_OWER: List[Optional[int]] = [None]
#: s a wait of that thread lasts before the function is called, and between two calls of it
OWED_AFTER_S, OWED_EVERY_S = 5e-4, 2e-5
#: s :func:`nothing_owed` waits for its moment (a round takes some 80 ms at the most), and between two looks of a thread that owes nothing itself
OWED_WAIT_S, OWED_LOOK_S = 0.2, 2e-4


def owe(fn: Optional[Callable[[], Any]], open_: Callable[[], Any] = lambda: True) -> None:
    """``fn()`` hands the card what it may be waiting for from the CALLING thread, if that is due, -> True when nothing is left to hand over; None = nothing any more. Called again and again while this thread
    waits for the card in :func:`wait_stream`: otherwise the two wait for each other. ``open_()`` = something is left to hand over; any thread may ask. (DeepSeek-V4.1: behind every round its drafter waits on the
    card for the embedding row of the token the round has named, and the scheduler's thread lays it when it takes the round over. Where that thread waited for a word it had sent the card meanwhile -- more rows of
    the 5090 are lent, formhp_row_guard --, both stood for 3.6 s, until the drafter gave up.)"""
    if fn is not None:
        _OWER[0] = threading.get_ident()
    _OWED[0] = None if fn is None else (threading.get_ident(), fn, open_)


def nothing_owed(wait_s: Optional[float] = None) -> bool:
    """In front of a call that waits until the card is EMPTY (the list below): does no kernel on the card wait for a word of this process? The thread that owes one hands it over here, as soon as it is due; any other waits for a moment without one. False = not within ``wait_s`` (:data:`OWED_WAIT_S`): leave the call
    for later. Where nobody owes anything (:func:`owe`) it is one look at a list. For a thread that owes nothing itself the moment may pass before its call begins: then the call waits a round longer, and the
    thread that owes the word is not held up by it.

    WHICH CALLS THOSE ARE, measured on a 5090 (driver 580, CUDA 13.0) beside a kernel of 400 ms on another stream (test/manual/probe_empty_card.py):
      * the first launch of a kernel (its module is loaded), ``cudaDeviceSynchronize``: the calling thread stands until the card is empty, copies of other threads go through;
      * ``cuMemFree`` (so ``torch.cuda.empty_cache``), ``cudaHostUnregister``: as well, AND what other threads send the card meanwhile runs only behind it.
    Not: a kernel that has run before, copies, a memset, cuMemCreate / Map / SetAccess / Unmap / Release, cuMemAlloc, cudaHostAlloc (20 ms) and cudaHostRegister (18 ms) of 64 MB, cudaFreeHost, a new stream."""
    owed = _OWED[0]
    if owed is None:
        return True
    mine, end = owed[0] == threading.get_ident(), time.perf_counter() + (OWED_WAIT_S if wait_s is None else float(wait_s))
    while True:
        if owed[1]() if mine else not owed[2]():
            return True
        if time.perf_counter() >= end:
            return False
        time.sleep(OWED_EVERY_S if mine else OWED_LOOK_S)
        owed = _OWED[0]
        if owed is None:
            return True


def may_empty_card() -> bool:
    """For a thread that could do without the call that waits until the card is EMPTY (:func:`nothing_owed` has the list), and that holds locks the scheduler's thread takes in every round: may it make it? Never beside a
    thread that hands the card words (:func:`owe`): that one may be standing at such a lock, where it cannot hand anything over. That no word is out right now says nothing: torch gives its blocks back one by one, each
    waits for the card again, and the next round may be launched between two of them. The thread that hands over the words makes the call itself, in a turn of its own (mem_cache.kv_vmm_backing.give_blocks)."""
    return _OWER[0] is None or _OWER[0] == threading.get_ident()


def wait_done(done: threading.Event, timeout: Optional[float] = None) -> bool:
    """``done.wait(timeout)`` for a thread the card may be waiting for (:func:`owe`): what it owes is handed over as soon as it is due, while it waits. Who sets ``done`` may stand in a call that waits until the
    card is empty (a page thread that gives torch's unused blocks back), the card in a kernel that waits for the word, and this thread for ``done``: until the drafter gave up nobody moved. Who owes nothing just waits."""
    owed = _OWED[0]
    if owed is None or owed[0] != threading.get_ident():
        return done.wait(timeout)
    end = None if timeout is None else time.perf_counter() + float(timeout)
    left = lambda: None if end is None else max(0.0, end - time.perf_counter())  # noqa: E731
    step = OWED_AFTER_S
    while not done.wait(step if end is None else min(step, left())):
        if end is not None and left() <= 0.0:
            return False
        if owed[1]():
            return done.wait(left())                             # nothing is left to hand over, and this thread starts nothing while it waits
        step = OWED_LOOK_S
    return True


def before_empty_card(holds_others: bool) -> None:
    """What every such call of this process goes through (formhp_capture_gate.install_foreign_guard): it is made in any case, behind :func:`nothing_owed`. ``holds_others`` False: it keeps nobody waiting but the
    thread that makes it, so only the one that owes the word has to see to it."""
    owed = _OWED[0]
    if owed is not None and (holds_others or owed[0] == threading.get_ident()):
        nothing_owed()


def _wait_owing(stream: Any, fn: Callable[[], Any]) -> None:
    ev = _event_for(stream)
    ev.record(stream)
    t0 = time.perf_counter()
    while not ev.query():
        if time.perf_counter() - t0 > OWED_AFTER_S:
            if fn():
                stream.synchronize()                 # nothing owed: the wait it always was
                return
            time.sleep(OWED_EVERY_S)                 # (off the interpreter's lock: other threads go on)


def wait_stream(stream: Any, *, blocking: Optional[bool] = None, site: Optional[str] = None) -> bool:
    """Wait for everything queued on ``stream`` so far. Blocking (``blocking`` None = :func:`blocking_wanted`): a
    ``cudaEventBlockingSync`` event of this thread, recorded on ``stream`` now and waited spin-then-block
    (:func:`wait_event`, formhp-hybwait-1028) -- exactly the work ``stream.synchronize()`` would wait for, a bounded
    spin, then parked. Else (or when no event can be made) the stream synchronize. Returns True when the event path
    ran (spin or park)."""
    b = blocking_wanted() if blocking is None else bool(blocking)
    if b:
        ev = None
        try:
            ev = _event_for(stream)
            ev.record(stream)
        except Exception as exc:  # noqa: BLE001 -- degrade to the spinning wait, named once
            ev = None
            STATS["event_failed"] += 1
            if STATS["event_failed"] == 1:
                logger.warning("FORMHP-BLOCKSYNC no blocking wait event (%s: %s): the stream synchronize (spin) instead",
                               type(exc).__name__, exc)
        if ev is not None:
            wait_event(ev, site or caller_site(2))
            STATS["blocking"] += 1
            return True
    owed = _OWED[0]
    if owed is not None and owed[0] == threading.get_ident():
        _wait_owing(stream, owed[1])
    else:
        stream.synchronize()
    STATS["spin"] += 1
    return False


def _cuda_dev(dev: Any) -> Any:
    import torch

    if isinstance(dev, torch.device) and dev.type == "cuda":
        return dev
    if isinstance(dev, str) and dev.startswith("cuda"):
        return torch.device(dev)
    return None


def sync_device(dev: Any, *, blocking: Optional[bool] = None, site: Optional[str] = None) -> bool:
    """``torch.cuda.current_stream(dev).synchronize()`` through :func:`wait_stream`; a non-CUDA device is a no-op."""
    d = _cuda_dev(dev)
    if d is None:
        return False
    import torch

    return wait_stream(torch.cuda.current_stream(d), blocking=blocking, site=site or caller_site(2))


def predrain(dev: Any, *, blocking: Optional[bool] = None, site: Optional[str] = None) -> bool:
    """Before an IMPLICIT sync (a D2H into pageable memory, ``.tolist()`` / ``.cpu()`` of a device tensor): drain the
    current stream of ``dev`` on a blocking event, so the implicit wait that follows finds nothing left to spin on.
    A no-op where blocking is not wanted (the host's main thread: the implicit sync stays exactly as it was) and on a
    non-CUDA device. Returns True when it drained."""
    b = blocking_wanted() if blocking is None else bool(blocking)
    if not b or _cuda_dev(dev) is None:
        return False
    STATS["predrain"] += 1
    return sync_device(dev, blocking=True, site=site or ("predrain@" + caller_site(2)))


def pf2b_nosync(part: str) -> bool:
    """formhp-pf2b-nosync-1124 (101) / (107): is ``part`` of "the pass's thread does not wait for the card" on in THIS process? Read per call (three
    dict reads) -- the runtime switch file isolates a part on the rig.
    FLLIPER_FORMHP_PF2B_NOSYNC=0: every part off. FLLIPER_FORMHP_PF2B_NOSYNC_PARTS: the parts that are on, a comma list of ``cache`` (the block's spec
    and ids once per block and pass), ``h2d`` (page-locked index copies of the hand-over / collect path), ``arg`` (the put's argument block),
    ``fill`` (StageMeta.fill from page-locked memory), ``noread`` (the tier map without its range read), ``osize`` (repeat_interleave's size from
    the host), ``fla`` ((113) the GDN chunk tables from the host's lengths), ``reqs`` ((113) the QSA layers' request slots from the host);
    unset / ``all`` = every part. FLLIPER_FORMHP_PF2B_NOSYNC_SIDE: ``host`` / ``stage`` = only in that kind of process (the 5090's
    scheduler / a partner card's worker); unset = both."""
    if (os.environ.get("FLLIPER_FORMHP_PF2B_NOSYNC", "1") or "1").strip() == "0":
        return False
    side = (os.environ.get("FLLIPER_FORMHP_PF2B_NOSYNC_SIDE", "") or "").strip().lower()
    if side in ("host", "stage"):
        try:
            peer = bool(formb_peer_role())      # independent of the blocking-sync switch
        except Exception:  # noqa: BLE001 -- unknown: the host
            peer = False
        if (side == "host") == peer:
            return False
    parts = (os.environ.get("FLLIPER_FORMHP_PF2B_NOSYNC_PARTS", "") or "").strip().lower()
    return (not parts) or parts == "all" or str(part) in [x.strip() for x in parts.split(",")]


def h2d_small(t: Any, dev: Any) -> Any:
    """A small HOST tensor (an index list, a header block, a scale vector) on ``dev``. A pageable H2D with
    ``non_blocking=False`` is a ``cudaMemcpyAsync`` plus a full stream synchronize (torch's copy kernel) -- a spin on
    every thread for whatever the stream still holds. Here the bytes go through torch's page-locked host cache and
    ``non_blocking=True``: same stream order (every kernel queued after it reads the copied values), no host wait; the
    cache keeps the pinned block until the copy retired (``CachingHostAllocator`` records the event). Any failure: the
    old copy."""
    import torch

    d = _cuda_dev(dev)
    if d is None or not isinstance(t, torch.Tensor) or t.device.type != "cpu":
        return t.to(dev) if isinstance(t, torch.Tensor) else torch.as_tensor(t, device=dev)
    try:
        return t.pin_memory().to(d, non_blocking=True)
    except Exception:  # noqa: BLE001 -- page-locked memory refused: the synchronising copy, as before
        return t.to(d)


def state() -> Dict[str, Any]:
    """Tests / instruments: a copy of the process state."""
    return dict(_STATE)


def _reset_for_tests() -> None:
    _STATE.update(peer=False, verdict="", gpu_id=None, tp_rank=None)
    del _ARMED_LINES[:]
    for k in STATS:
        STATS[k] = 0
    if hasattr(_TL, "events"):
        _TL.events = {}
    global _H
    _H = _Hyb()
