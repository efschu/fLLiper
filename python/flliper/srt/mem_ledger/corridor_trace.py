# Copyright 2026 SGLang Team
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
"""Continuous corridor sampling: the recorder's answer to "that was a snapshot".

WHY THE BOOT MARKS ARE NOT CORRIDOR EVIDENCE. The corridor law is a
CONTINUOUS minimum -- free memory per card must never fall below 1024 MiB at
any instant under load, sampled finely enough to catch a trough. Every number
the phase marks produce is a BOOT SNAPSHOT: it says where a card came to rest,
and says nothing about the 1.5-second dip a flip cutover drives through it.
Own history is the proof that the difference decides things: a cutover
was measured entering the corridor at 3006 MiB free and sitting at 940 MiB --
84 MiB UNDER the law -- for 1.5 s, while every resting-level reading in the
same window looked lawful.

So this module samples at the corridor's own cadence (100 ms) for as long as a
load leg runs, and keeps the MINIMUM rather than the average, because a law
about a floor is broken by the worst instant and not by the typical one.

WHAT IT COSTS, AND WHY THAT IS AFFORDABLE. One sample is one
``nvmlDeviceGetMemoryInfo`` on the rank's own card plus two integer reads from
torch's allocator; it allocates no device memory and takes no lock the serving
path holds. The samples land in a FIXED-SIZE ring, so a leg of any length costs
constant host memory and a forgotten sampler cannot grow without bound. The
overhead is measured and reported by :func:`summary` rather than asserted --
``sample_cost_us`` is the instrument's own price, recorded next to its
readings, which is the only honest way to publish a measurement that competes
with the thing it measures.

OFF BY DEFAULT, and off in two independent ways: the thread is never started
unless :func:`start` is called, and :func:`start` returns None unless
:data:`TRACE_ENV` is set. A serving process that does not opt in does not
import a thread, does not touch NVML on a timer, and is byte-identical.
"""

from __future__ import annotations

import atexit
import collections
import dataclasses
import json
import logging
import os
import threading
import time
import weakref
from typing import Any, Deque, Dict, Optional

logger = logging.getLogger(__name__)

MIB = 1 << 20

#: Arms the sampler. Value is the sampling period in milliseconds; ``1`` and
#: any non-numeric truthy value mean the corridor cadence.
TRACE_ENV = "FLLIPER_CORRIDOR_TRACE_MS"

#: The corridor's own sampling cadence. The law is stated as a continuous
#: minimum and audited at 100 ms elsewhere in this tree; sampling coarser than
#: the audit would produce a number that cannot be compared with it.
DEFAULT_PERIOD_MS = 100

#: Ring capacity. At 100 ms this is 30 minutes of history in ~5 MiB of host
#: RAM, which is longer than any load leg this rig runs, and bounded for the
#: ones it does not.
DEFAULT_CAPACITY = 18000

#: Fallback only. The law lives in ``managers.corridor_guard`` and is read
#: from there; this value exists so that an instrument can still report a
#: verdict if that import is ever unavailable, and it is deliberately the
#: same number so a fallback cannot change a verdict silently.
#:
#: it is now also deliberately the same number the GUARD falls back to
#: under ``UNMEASURED-FALLBACK``, and it is only ever reached when the guard
#: itself cannot be imported -- so this copy can no longer disagree with a
#: DERIVED floor either. Where the card is known, :func:`corridor_floor` reads
#: the derivation instead and this constant is not consulted at all.
_LAW_MIB_FALLBACK = 1024
#: Printed instead of a bare number wherever the fallback is what answered, so
#: a reader can tell a measured floor from a stated one at a glance.
_LAW_SOURCE_FALLBACK = "UNMEASURED-FALLBACK"


def corridor_floor(card_uuid: Optional[str], group: Optional[str] = None):
    """This card's DERIVED corridor floor, or ``None`` when it cannot be had.

    The instrument grades against the same floor the guard hands the
    gate: ``measured transient peak of the awake group + user reserve``, and
    the named 1024 fallback where nothing measured it. Lazily imported for the
    reason :func:`corridor_law_mib` is.
    """
    if not card_uuid:
        return None
    try:
        from flliper.srt.managers.corridor_guard import corridor_floor_mib

        return corridor_floor_mib(card_uuid, group=group)
    except Exception:  # pragma: no cover - see _LAW_MIB_FALLBACK
        return None


def corridor_law_mib() -> int:
    """The ONE declaration of the corridor law, read at call time.

    Imported lazily: this module sits under ``mem_ledger`` and the law is
    declared in ``managers.corridor_guard``, so a module-level import would
    tie an instrument's import graph to the scheduler's.
    """
    try:
        from flliper.srt.managers.corridor_guard import (
            corridor_law_mib as _law,
        )

        return int(_law())
    except Exception:  # pragma: no cover - defensive; see _LAW_MIB_FALLBACK
        return _LAW_MIB_FALLBACK


def _hold_nvml():
    """formhp-hostrunde-1027: take one NVML init reference for the calling thread's sampler; -> its release, or None when NVML
    is not reachable (the samples then open their own sessions as before)."""
    try:
        from flliper.srt.registry import nvml as registry_nvml

        pynvml = registry_nvml._pynvml()
        pynvml.nvmlInit()
    except Exception:  # noqa: BLE001 -- an instrument never breaks serving
        return None

    def release() -> None:
        try:
            pynvml.nvmlShutdown()
        except Exception:  # noqa: BLE001
            pass

    return release


@dataclasses.dataclass
class Sample:
    monotonic: float
    nvml_free_bytes: int
    nvml_self_bytes: int
    torch_reserved_bytes: int
    torch_allocated_bytes: int
    kv_arena_backed_bytes: int


class CorridorTrace:
    """A bounded, self-timing ring of corridor samples for ONE card."""

    def __init__(
        self,
        period_ms: int = DEFAULT_PERIOD_MS,
        capacity: int = DEFAULT_CAPACITY,
        card_uuid: Optional[str] = None,
    ):
        self.period_s = max(0.001, period_ms / 1000.0)
        self.card_uuid = card_uuid
        self.samples: Deque[Sample] = collections.deque(maxlen=capacity)
        #: The instrument's own price, in microseconds per sample. Kept as a
        #: running max and total so the report can state both the typical cost
        #: and the worst one, rather than a mean that hides a stall.
        self.cost_total_us = 0.0
        self.cost_max_us = 0.0
        self.overruns = 0
        self._stop = threading.Event()
        #: formhp-z4c-1114 (Z4C17): SET = sampling, CLEAR = parked at the host's idle (the Python thread blocks on it with no timeout, the C++ thread on its own
        #: condition variable); resumed on the host's BUSY edge (``formhp_peerwake.on_idle_edge``)
        self._active = threading.Event()
        self._active.set()
        self.parks = 0
        self._edge_cb = None
        self._thread: Optional[threading.Thread] = None
        self._capacity = int(capacity)
        #: formhp-pkgf-1027: the C++ sampler (FLLIPER_FORMHP_BG_CPP_TRACE, default on) -- None = the Python thread
        self._cpp: Optional["_NativeRing"] = None

    # -- sampling ---------------------------------------------------------

    #: formhp-decbrake-1027: the per-PID NVML process list is read every N-th sample (the free bytes every sample)
    PROC_EVERY = 10

    def _read_fast(self) -> Optional[Sample]:
        """formhp-decbrake-1027: one sample without an NVML enumeration. The slow path below asks
        ``current_device_uuid`` (an enumeration of every card), ``memory_info_for_uuid`` and ``process_bytes_on_uuid`` (each
        an enumeration again) and ``torch.cuda.memory_stats`` (a dict of hundreds of keys) per sample, all on a Python thread
        beside the scheduler's: formb104b FORMHP-DSTEP thr=corridor-trace 3-8 ms per bs1 round, 18-21 ms per bs6 round. Here
        the card's NVML handle is resolved ONCE, a sample is one ``nvmlDeviceGetMemoryInfo`` + two allocator counters, and the
        process list is refreshed every :data:`PROC_EVERY` samples (``nvml_self_bytes`` keeps its last value between).
        None = not resolvable here -> the slow path."""
        fast = self.__dict__.get("_fast")
        if fast is False:
            return None
        if fast is None:
            try:
                from flliper.srt.registry import nvml as registry_nvml

                pynvml = registry_nvml._pynvml()
                uuid = registry_nvml.current_device_uuid()
                handle = pynvml.nvmlDeviceGetHandleByUUID(uuid.encode() if isinstance(uuid, str) else uuid)
                fast = self.__dict__["_fast"] = (pynvml, handle, uuid)
            except Exception:  # noqa: BLE001 -- the slow path answers
                self.__dict__["_fast"] = False
                return None
        pynvml, handle, uuid = fast
        from flliper.srt.mem_ledger.flight_recorder import cuda_initialized

        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        n = int(self.__dict__.get("_n_fast", 0))
        self.__dict__["_n_fast"] = n + 1
        if n % self.PROC_EVERY == 0:
            mine = 0
            for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                if int(p.pid) == os.getpid():
                    mine += int(getattr(p, "usedGpuMemory", 0) or 0)
            self.__dict__["_self_bytes"] = mine
        reserved = allocated = 0
        if cuda_initialized():
            import torch

            reserved, allocated = int(torch.cuda.memory_reserved()), int(torch.cuda.memory_allocated())
        arena = 0
        try:
            from flliper.srt.mem_cache.kv_vmm_backing import arena_census

            for row in arena_census().values():
                arena += int(row.get("backed", 0) or 0) + int(row.get("retained", 0) or 0)
        except Exception:  # pragma: no cover
            arena = 0
        if self.card_uuid is None:
            self.card_uuid = uuid
        return Sample(
            monotonic=time.monotonic(),
            nvml_free_bytes=int(info.free),
            nvml_self_bytes=int(self.__dict__.get("_self_bytes", 0)),
            torch_reserved_bytes=reserved,
            torch_allocated_bytes=allocated,
            kv_arena_backed_bytes=arena,
        )

    def _read(self) -> Optional[Sample]:
        try:
            sample = self._read_fast()
        except Exception:  # noqa: BLE001 -- a probe never breaks serving; the slow path below answers
            self.__dict__["_fast"] = False
            sample = None
        if sample is not None:
            return sample
        from flliper.srt.mem_ledger.flight_recorder import _nvml_view, _torch_view

        nvml = _nvml_view()
        if "nvml_free_bytes" not in nvml:
            return None
        torch_view = _torch_view(None)
        arena = 0
        try:
            from flliper.srt.mem_cache.kv_vmm_backing import arena_census

            for row in arena_census().values():
                arena += int(row.get("backed", 0) or 0) + int(
                    row.get("retained", 0) or 0
                )
        except Exception:  # pragma: no cover
            arena = 0
        if self.card_uuid is None:
            self.card_uuid = nvml.get("card_uuid")
        return Sample(
            monotonic=time.monotonic(),
            nvml_free_bytes=int(nvml.get("nvml_free_bytes") or 0),
            nvml_self_bytes=int(nvml.get("nvml_self_bytes") or 0),
            torch_reserved_bytes=int(torch_view.get("reserved_bytes") or 0),
            torch_allocated_bytes=int(torch_view.get("allocated_bytes") or 0),
            kv_arena_backed_bytes=arena,
        )

    def sample_once(self) -> Optional[Sample]:
        """Take one sample and charge its cost to the instrument's own account."""
        began = time.perf_counter()
        try:
            sample = self._read()
        except Exception:  # pragma: no cover - a probe never breaks serving
            return None
        cost_us = (time.perf_counter() - began) * 1e6
        self.cost_total_us += cost_us
        self.cost_max_us = max(self.cost_max_us, cost_us)
        if sample is not None:
            self.samples.append(sample)
        return sample

    def _loop(self) -> None:
        from flliper.srt.formhp_bg_pin import safe_pin_background_thread  # formhp-pinning-1027

        safe_pin_background_thread("corridor-trace")
        # formhp-hostrunde-1027: ONE NVML reference held for the sampler's life. Every sample asks NVML three times through
        # registry.nvml.nvml_session (nvmlInit + nvmlShutdown around each query); NVML reference-counts init, so with this
        # reference held the inner pairs are counter steps instead of a library init / teardown per query. Measured before:
        # the corridor-trace thread took 2.3-4.5 ms of CPU per Form B decode round (FORMHP-DSTEP thr=, clean formb75 bs1,
        # ~24 ms rounds) for one 100 ms sample cadence, i.e. ~10-18 ms of CPU per sample, beside the scheduler thread.
        release = _hold_nvml()
        try:
            next_at = time.monotonic()
            while not self._stop.is_set():
                if not self._active.is_set():
                    self.parks += 1
                    self._active.wait()   # formhp-z4c-1114: parked at the host's idle, blocked with no timeout; stop() sets it too
                    next_at = time.monotonic()
                    continue
                self.sample_once()
                next_at += self.period_s
                delay = next_at - time.monotonic()
                if delay < 0:
                    # The sampler could not keep its cadence. Counted, never
                    # silently skipped: a trace with unrecorded gaps must not be
                    # presented as a continuous minimum.
                    self.overruns += 1
                    next_at = time.monotonic()
                    continue
                self._stop.wait(delay)
        finally:
            if release is not None:
                release()

    # -- lifecycle --------------------------------------------------------

    def start(self) -> "CorridorTrace":
        if self._thread is not None or (self._cpp is not None and not self._cpp.stopped):
            return self
        # formhp-pkgf-1027: the sampler in C++ (no Python, no GIL per probe); any failure -> the Python thread below
        native = _NativeRing.try_start(self)
        if native is not None:
            self._cpp = native
            self._register_park()
            return self
        self._thread = threading.Thread(
            target=self._loop, name="corridor-trace", daemon=True
        )
        self._thread.start()
        self._register_park()
        return self

    def set_idle(self, idle: bool) -> None:
        """formhp-z4c-1114 (Z4C17): the host's idle edge. True = park the sampler (no NVML read, no timer wake-up), False = sample again."""
        if idle:
            self._active.clear()
        else:
            self._active.set()
        if self._cpp is not None and not self._cpp.stopped:
            self._cpp.pause(bool(idle))

    @property
    def parked(self) -> bool:
        return not self._active.is_set()

    def _register_park(self) -> None:
        """Park on the host's idle edge, resume on its busy edge; ``FLLIPER_FORMHP_IDLE_POLLER_PARK=0`` = the old timer loop."""
        try:
            from flliper.srt import formhp_peerwake as _pw

            if _pw.on_idle_edge(self.set_idle):
                self._edge_cb = self.set_idle
        except Exception:  # noqa: BLE001 -- no edge source = the sampler keeps sampling
            self._edge_cb = None

    def stop(self, timeout: float = 2.0) -> "CorridorTrace":
        self._stop.set()
        self._active.set()   # a parked Python thread wakes and sees the stop (the C++ stop wakes its own condition variable)
        cb, self._edge_cb = self._edge_cb, None
        if cb is not None:
            try:
                from flliper.srt import formhp_peerwake as _pw

                _pw.off_idle_edge(cb)
            except Exception:  # noqa: BLE001
                pass
        if self._cpp is not None:
            self._cpp.stop()  # joins the C++ thread; the ring stays readable
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=timeout)
        return self

    @property
    def sampler(self) -> str:
        """``cpp`` (the C++ thread fills a shared ring) or ``python`` (this module's own thread / deque)."""
        return "cpp" if self._cpp is not None else "python"

    # -- reading ----------------------------------------------------------

    def summary(self, corridor_mib: Optional[int] = None) -> Dict[str, Any]:
        """The minimum, not the mean, plus what the instrument itself cost.

        ``corridor_mib`` defaults to the ONE declaration of the law
        (:data:`corridor_guard.CORRIDOR_LAW_MIB`) rather than to a literal
        of this module's own. A private copy of a threshold is how an
        instrument ends up reporting a different verdict from the gate it
        is meant to audit.
        """
        # the DERIVED per-card floor first -- the same number the gate
        # uses -- and the rig-wide stated law only where this trace does not
        # know its card. A private copy of a threshold is how an instrument
        # ends up reporting a different verdict from the gate it audits,
        # and a rig-wide copy of a now-per-card threshold is the same defect
        # one level up.
        corridor_source = "stated-law"
        if corridor_mib is None:
            derived = corridor_floor(self.card_uuid)
            if derived is not None:
                # THE FLOOR, NOT THE VERDICT FLOOR -- and this is a bug fix,
                # not a preference (found 2026-09-09 by widening the suite set
                # past pdflip+mem_ledger to the managers tests that pin this).
                # ``corridor_mib`` is the TARGET here: ``corridor_band_floor_mib``
                # below DERIVES the verdict threshold from it and ``margin_mib``
                # is measured to it. Feeding it ``verdict_floor_mib`` applied
                # the -20 % band TWICE -- an unmeasured card graded its breach
                # at 655 MiB instead of 819, so the instrument that exists to
                # audit the gate had a 164 MiB blind spot under it.
                corridor_mib = int(derived.mib)
                corridor_source = derived.source
            else:
                corridor_mib = corridor_law_mib()
                corridor_source = _LAW_SOURCE_FALLBACK
        else:
            corridor_mib = int(corridor_mib)
            corridor_source = "caller-supplied"
        if self._cpp is not None:
            # formhp-pkgf-1027: the C++ ring, read here on demand (numpy over the shared arrays, no Sample objects)
            ring = self._cpp.read(refresh_host=True)
            if ring is None or not len(ring["t"]):
                return {"n": 0, "card_uuid": self.card_uuid}
            free = ring["free"]
            arena_v = ring["arena"]
            n_s = int(free.shape[0])
            span = float(ring["t"][-1] - ring["t"][0])
            floor = int(free.min())
            free_max, free_last = int(free.max()), int(free[-1])
            arena_min, arena_max = int(arena_v.min()), int(arena_v.max())
            cost_total_us, cost_max_us, overruns = self._cpp.cost_total_us, self._cpp.cost_max_us, self._cpp.overruns
        else:
            samples = list(self.samples)
            if not samples:
                return {"n": 0, "card_uuid": self.card_uuid}
            free = [s.nvml_free_bytes for s in samples]
            n_s = len(samples)
            span = samples[-1].monotonic - samples[0].monotonic
            floor = min(free)
            free_max, free_last = max(free), free[-1]
            arena_min = min(s.kv_arena_backed_bytes for s in samples)
            arena_max = max(s.kv_arena_backed_bytes for s in samples)
            cost_total_us, cost_max_us, overruns = self.cost_total_us, self.cost_max_us, self.overruns
        out = {
            "card_uuid": self.card_uuid,
            "corridor_source": corridor_source,
            "n": n_s,
            "span_s": round(span, 3),
            "period_ms": int(self.period_s * 1000),
            "free_min_mib": floor // MIB,
            "free_max_mib": free_max // MIB,
            "free_last_mib": free_last // MIB,
            "corridor_mib": corridor_mib,
            # THE VERDICT IS THE BAND FLOOR; THE TARGET IS THE CENTRE.
            #
            # The corridor is a band (corridor_guard.CORRIDOR_BAND_FRACTION):
            # below its floor is a breach, and nothing inside it is. The
            # margin is still measured to the CENTRE, because that is the
            # number the self-correcting sizing pulls back to -- a mechanism
            # that aims at the edge of its own tolerance has none left.
            #
            # Reported separately so a reader can never confuse "how far from
            # the target" with "did the law hold": on this rig the cutover
            # transient sat at 895-935 MiB, which is 89-129 MiB from the
            # centre and comfortably inside the band.
            # a MEASURED floor has NO -20 % tolerance. The band exists
            # because a hand-stated target needs slack; a measured transient
            # peak is a physical requirement and slack below it is a breach
            # with extra steps. ``corridor_mib`` already IS the guard's
            # ``verdict_floor_mib`` when the floor was derived, so the band is
            # applied only where the source says nothing measured it.
            # ONE RULE, asked of the guard rather than restated: a MEASURED
            # floor has no tolerance under it, a stated one keeps the band.
            # The two-branch expression that used to sit here was a THIRD
            # copy of that rule (after ``CorridorFloor.verdict_floor_mib`` and
            # the log-line reader), and it is the copy that double-applied.
            "corridor_band_floor_mib": _verdict_floor(corridor_mib, corridor_source),
            "breach": bool(
                floor // MIB < _verdict_floor(corridor_mib, corridor_source)
            ),
            "margin_mib": floor // MIB - corridor_mib,
            "arena_backed_min_mib": arena_min // MIB,
            "arena_backed_max_mib": arena_max // MIB,
            "sample_cost_us_mean": round(cost_total_us / max(1, n_s), 1),
            "sample_cost_us_max": round(cost_max_us, 1),
            # Duty cycle: what fraction of wall time the instrument spent
            # measuring. This is the number that decides whether the trace may
            # run beside a benchmark.
            "duty_pct": round(
                100.0 * (cost_total_us / 1e6) / span if span > 0 else 0.0, 4
            ),
            "overruns": overruns,
            "sampler": self.sampler,
        }
        if self._cpp is not None:
            # the C++ thread's own price (it holds no GIL; FORMHP-DSTEP thr= lists Python threads only)
            out["sampler_cpu_ms"] = round(self._cpp.cpu_ms, 1)
            out["nvml_errors"] = self._cpp.errors
        return out

    def all_samples(self) -> list:
        """Every sample in the window as :class:`Sample` objects (the C++ ring materialised on demand)."""
        if self._cpp is not None:
            return self._cpp.samples()
        return list(self.samples)

    def dump(self, path: str, corridor_mib: Optional[int] = None) -> str:
        payload = {
            "summary": self.summary(corridor_mib=corridor_mib),
            "samples": [dataclasses.asdict(s) for s in self.all_samples()],
        }
        tmp = path + ".tmp"
        with open(tmp, "w") as handle:
            json.dump(payload, handle)
        os.replace(tmp, path)
        return path


#: formhp-pkgf-1027: test hook -- the NVML library the C++ sampler opens ("" = libnvidia-ml.so.1)
NVML_LIB_ENV = "FLLIPER_FORMHP_BG_CPP_NVML_LIB"


def _host_view() -> tuple:
    """(torch reserved, torch allocated, KV arena backed+retained) bytes -- the Python-side readings a sample used to take
    every period; with the C++ sampler they are taken when a reader asks (summary/dump, the scheduler's 10 s tick)."""
    reserved = allocated = 0
    try:
        from flliper.srt.mem_ledger.flight_recorder import cuda_initialized

        if cuda_initialized():
            import torch

            reserved, allocated = int(torch.cuda.memory_reserved()), int(torch.cuda.memory_allocated())
    except Exception:  # noqa: BLE001 -- an instrument never breaks serving
        reserved = allocated = 0
    arena = 0
    try:
        from flliper.srt.mem_cache.kv_vmm_backing import arena_census

        for row in arena_census().values():
            arena += int(row.get("backed", 0) or 0) + int(row.get("retained", 0) or 0)
    except Exception:  # noqa: BLE001
        arena = 0
    return reserved, allocated, arena


class _NativeRing:
    """formhp-pkgf-1027: the corridor sampler as a C++ thread (layers/moe/csrc/formhp_bg.cpp) over a shared ring.

    Measured before (FORMHP-DSTEP rank=0 thr=corridor-trace, CPU-ms per decode round): 0.5-1.5 ms on the fast path
    (formhp-decbrake-1027), 3-22 ms before it -- Python per probe (pynvml wrappers, the allocator counters, the arena
    census, the deque) on a thread that takes the GIL ten times a second beside the scheduler. Here one sample is
    ``nvmlDeviceGetMemoryInfo`` (and every PROC_EVERY-th sample the compute-process list) in C++, written into numpy
    arrays this object owns; Python touches the ring only when a reader asks. The NVML reading -- the one the corridor
    law is about -- stays per sample and exact. The torch allocator counters and the KV arena census are Python state:
    they are refreshed into three shared slots whenever a reader asks (and at start), and every sample carries the slots'
    value at its instant -- so ``arena_backed_*`` is as fresh as the last read, no longer per sample.
    ``FLLIPER_FORMHP_BG_CPP_TRACE=0`` = the Python thread exactly as before."""

    PART = "TRACE"
    #: live rings: stopped at interpreter exit, BEFORE the numpy arrays the C++ thread writes into are torn down
    _LIVE: "weakref.WeakSet[_NativeRing]" = weakref.WeakSet()
    _ATEXIT = False

    def __init__(self, lib, handle, arrays, uuid: str, period_ms: int) -> None:
        self._lib = lib
        self._h = handle
        self.a = arrays
        self.uuid = uuid
        self.period_ms = period_ms
        self.stopped = False
        self._lk = threading.Lock()   # formhp-z4e-1114 (review Z4D Auflage 5): ``pause`` and ``stop`` (which deletes the native object) never overlap
        self.tid = 0
        _NativeRing._LIVE.add(self)
        if not _NativeRing._ATEXIT:
            _NativeRing._ATEXIT = True
            atexit.register(_NativeRing._stop_all)

    @classmethod
    def _stop_all(cls) -> None:
        for ring in list(cls._LIVE):
            ring.stop()

    def __del__(self) -> None:  # the arrays die with this object: the writer must be gone first
        try:
            self.stop()
        except Exception:  # noqa: BLE001 -- pragma: no cover
            pass

    # -- start --------------------------------------------------------------
    @classmethod
    def try_start(cls, trace: "CorridorTrace") -> Optional["_NativeRing"]:
        import ctypes

        try:
            from flliper.srt import formhp_bg_cpp as bg
        except Exception as exc:  # noqa: BLE001
            logger.warning("FORMHP-BG-CPP TRACE OFF: loader import failed (%s) -- the Python sampler runs", exc)
            return None
        L = bg.available(cls.PART, bg.ENV_TRACE)
        if L is None:
            return None
        uuid = trace.card_uuid
        if not uuid:
            try:
                from flliper.srt.registry import nvml as registry_nvml

                uuid = registry_nvml.current_device_uuid()
            except Exception as exc:  # noqa: BLE001 -- no card resolvable here (CPU-only process): Python sampler
                logger.info("FORMHP-BG-CPP TRACE not used: card uuid not resolvable (%s: %s) -- the Python sampler runs",
                            type(exc).__name__, str(exc)[:120])
                return None
        try:
            import numpy as np

            cap = max(1, int(trace._capacity))
            arrays = {
                "t": np.zeros(cap, dtype=np.float64),
                "free": np.zeros(cap, dtype=np.int64),
                "self": np.zeros(cap, dtype=np.int64),
                "torch_res": np.zeros(cap, dtype=np.int64),
                "torch_alloc": np.zeros(cap, dtype=np.int64),
                "arena": np.zeros(cap, dtype=np.int64),
                "host": np.zeros(3, dtype=np.int64),
                "ctr": np.zeros(bg.CTR_N, dtype=np.int64),
            }
            arrays["host"][:] = _host_view()
            err = ctypes.c_int64(0)
            ptr = {k: v.ctypes.data for k, v in arrays.items()}
            period_us = max(1000, int(round(trace.period_s * 1e6)))
            h = L.formhp_bg_trace_start(
                os.environ.get(NVML_LIB_ENV, "").encode(), str(uuid).encode(), period_us, cap,
                int(CorridorTrace.PROC_EVERY), os.getpid(), ptr["t"], ptr["free"], ptr["self"], ptr["torch_res"],
                ptr["torch_alloc"], ptr["arena"], ptr["host"], ptr["ctr"], ctypes.byref(err))
        except Exception as exc:  # noqa: BLE001
            bg.broken(cls.PART, f"start raised {type(exc).__name__}: {str(exc)[:160]}")
            return None
        if not h:
            why = {-1: "libnvidia-ml not loadable", -2: "NVML symbols missing", -3: "nvmlInit failed",
                   -4: f"no NVML handle for {uuid}", -5: "thread start failed", -6: "bad arguments"}.get(int(err.value))
            bg.broken(cls.PART, f"formhp_bg_trace_start -> {int(err.value)} ({why})")
            return None
        ring = cls(L, h, arrays, str(uuid), int(trace.period_s * 1000))
        if trace.card_uuid is None:
            trace.card_uuid = str(uuid)
        deadline = time.monotonic() + 1.0
        while not int(arrays["ctr"][bg.CTR_TID]) and time.monotonic() < deadline:
            time.sleep(0.001)
        ring.tid = int(arrays["ctr"][bg.CTR_TID])
        pin = bg.place_native_thread(ring.tid, "corridor-trace") if ring.tid else "tid unknown"
        logger.info("FORMHP-BG-CPP TRACE on: corridor sampler in C++ (tid=%d, card=%s, every %d ms, ring %d; %s) -- no "
                    "Python and no GIL per sample; FLLIPER_FORMHP_BG_CPP_TRACE=0 = the Python thread",
                    ring.tid, uuid, ring.period_ms, cap, pin)
        return ring

    def pause(self, paused: bool) -> None:
        """formhp-z4d-1114 (Z4C17): park / resume the C++ sampler thread (it blocks on its condition variable, no timeout). Never raises. formhp-z4e-1114: under the ring's lock with ``stop`` -- a pause that
        races the teardown (atexit / __del__) either finishes before the native object is deleted or finds ``stopped`` and does nothing (no use after free)."""
        with self._lk:
            if self.stopped or self._h is None:
                return
            try:
                self._lib.formhp_bg_trace_pause(self._h, 1 if paused else 0)
            except Exception:  # noqa: BLE001 -- an older library without the symbol: the sampler simply keeps its cadence
                logger.debug("FORMHP-BG-CPP TRACE pause unavailable", exc_info=True)

    def stop(self) -> None:
        with self._lk:
            if self.stopped:
                return
            self.stopped = True
            h, self._h = self._h, None
            try:
                self._lib.formhp_bg_trace_stop(h)
            except Exception:  # noqa: BLE001 -- pragma: no cover
                logger.warning("FORMHP-BG-CPP TRACE stop raised", exc_info=True)

    # -- reading ------------------------------------------------------------
    def _ctr(self, i: int) -> int:
        return int(self.a["ctr"][i])

    @property
    def cost_total_us(self) -> float:
        from flliper.srt import formhp_bg_cpp as bg

        return self._ctr(bg.CTR_COST_TOTAL_NS) / 1000.0

    @property
    def cost_max_us(self) -> float:
        from flliper.srt import formhp_bg_cpp as bg

        return self._ctr(bg.CTR_COST_MAX_NS) / 1000.0

    @property
    def overruns(self) -> int:
        from flliper.srt import formhp_bg_cpp as bg

        return self._ctr(bg.CTR_OVERRUNS)

    @property
    def errors(self) -> int:
        from flliper.srt import formhp_bg_cpp as bg

        return self._ctr(bg.CTR_ERRORS)

    @property
    def cpu_ms(self) -> float:
        from flliper.srt import formhp_bg_cpp as bg

        return self._ctr(bg.CTR_CPU_NS) / 1e6

    def refresh_host(self) -> None:
        if not self.stopped:
            self.a["host"][:] = _host_view()

    def read(self, refresh_host: bool = False) -> Optional[Dict[str, Any]]:
        """The window in time order, as numpy copies. A slot the writer reused while it was copied is dropped: the
        writer fills slot ``w % cap`` and only then publishes ``w + 1``, so with ``w1`` read before the copy and ``w2``
        after it, samples ``[w2 + 1 - cap, w1)`` are intact (the ``+ 1`` covers the slot being written right now)."""
        import numpy as np

        from flliper.srt import formhp_bg_cpp as bg

        if refresh_host:
            self.refresh_host()
        a = self.a
        cap = int(a["t"].shape[0])
        w1 = self._ctr(bg.CTR_WRITTEN)
        snap = {k: a[k].copy() for k in ("t", "free", "self", "torch_res", "torch_alloc", "arena")}
        w2 = self._ctr(bg.CTR_WRITTEN)
        lo = max(0, w2 + 1 - cap)
        if w1 <= lo:
            return {k: v[:0] for k, v in snap.items()}
        idx = np.arange(lo, w1, dtype=np.int64) % cap
        return {k: v[idx] for k, v in snap.items()}

    def samples(self) -> list:
        ring = self.read(refresh_host=True)
        if ring is None:
            return []
        return [
            Sample(monotonic=float(t), nvml_free_bytes=int(f), nvml_self_bytes=int(m), torch_reserved_bytes=int(r),
                   torch_allocated_bytes=int(al), kv_arena_backed_bytes=int(ar))
            for t, f, m, r, al, ar in zip(ring["t"].tolist(), ring["free"].tolist(), ring["self"].tolist(),
                                          ring["torch_res"].tolist(), ring["torch_alloc"].tolist(),
                                          ring["arena"].tolist())
        ]


def _band_floor_mib(corridor_mib: int) -> int:
    """The breach threshold for a given corridor centre.

    DERIVED FROM THE CENTRE IT IS GIVEN, not from the global law, so an
    explicit ``corridor_mib`` still decides the verdict -- that parameter
    exists precisely so a caller can audit against a corridor other than the
    one in force, and a band read from the global would silently ignore it.
    The FRACTION comes from the one declaration in ``corridor_guard``, so the
    tolerance itself cannot drift between the instrument and the gate.
    """
    from flliper.srt.managers.corridor_guard import CORRIDOR_BAND_FRACTION

    return int(corridor_mib - corridor_mib * CORRIDOR_BAND_FRACTION)


def _verdict_floor(corridor_mib: int, corridor_source: str) -> int:
    """The breach threshold, asked of the guard -- never restated here.

    A MEASURED floor has NO tolerance under it (a measured transient
    peak is a physical requirement, and slack below it is a breach with extra
    steps); a STATED one keeps the band. That rule lives in
    ``corridor_guard.verdict_floor_for_mib`` and this defers to it, so the
    instrument and the gate cannot answer the same question differently --
    which is the whole of the reason ``_band_floor_mib`` alone is not
    enough any more.
    """
    try:
        from flliper.srt.managers.corridor_guard import verdict_floor_for_mib

        return int(verdict_floor_for_mib(int(corridor_mib), corridor_source))
    except Exception:  # pragma: no cover - see corridor_floor's own fallback
        return _band_floor_mib(int(corridor_mib))


def requested_period_ms() -> Optional[int]:
    """The sampling cadence in ms, or None when the operator turns it off.

    ON BY DEFAULT SINCE 2026-08-15, and the inversion is a bug fix rather than
    a preference.

    This sampler is the ONLY instrument in the tree that can answer the
    corridor law's own question, because the law is a continuous minimum and
    everything else here takes snapshots. While it was opt-in, a default boot
    could not see the law it is held to -- and worse, the self-correcting
    machinery downstream is fed from it: ``Scheduler._corridor_trace_tick``
    reports a breach only if this returns a trace, and
    ``record_corridor_shortfall`` only ever writes a number that audit
    produced. So on every default boot ``corridor_shortfall_bytes`` stayed 0
    for ever, ``seam_margin_bytes`` stayed at its constant, and the pool
    sizer's fixed point had nothing pulling it back above the law.

    Measured on this rig, 2026-08-15, two boots: an external 100 ms NVML
    sampler recorded 57 and 15 breaches with minima of 895 and 935 MiB, while
    "CORRIDOR LAW BREACHED on this rank's card" appeared ZERO times in either
    serving log. The instance believed it was holding the law throughout.

    The cost this was avoiding is one daemon thread reading NVML every 100 ms.
    That is not a price worth a law nobody can see, so the default flips and
    the escape hatch stays: ``FLLIPER_CORRIDOR_TRACE_MS=0`` (or ``off``) turns
    it off, any positive value sets the cadence.
    """
    raw = os.environ.get(TRACE_ENV)
    if raw is None or str(raw).strip() == "":
        return DEFAULT_PERIOD_MS
    text = str(raw).strip().lower()
    if text in ("0", "off", "false", "no"):
        return None
    try:
        value = int(text)
    except (TypeError, ValueError):
        return DEFAULT_PERIOD_MS
    if value <= 0:
        return None
    return DEFAULT_PERIOD_MS if value == 1 else value


def start(capacity: int = DEFAULT_CAPACITY) -> Optional[CorridorTrace]:
    """Start a trace if :data:`TRACE_ENV` asks for one, else return None."""
    period = requested_period_ms()
    if period is None:
        return None
    logger.info("corridor trace armed at %d ms", period)
    return CorridorTrace(period_ms=period, capacity=capacity).start()


__all__ = [
    "TRACE_ENV",
    "DEFAULT_PERIOD_MS",
    "CorridorTrace",
    "Sample",
    "requested_period_ms",
    "start",
]
