# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-visibility-1107 FORMHP-RDMA-VIS: the VISIBILITY step on the RECEIVER of a BAR1 transfer with a V100 end.

Stdlib + torch: the V100 peer (formhp_v100_peer.py, /opt/flliper/v100, driver 580, lean hull v100_rank.py) and the host (cu130 flliper) import this very module
(einecode S2: one tree).

Why. A BAR1 transfer is two steps and the sender's code has only the first (``pdflip/bar1_lanes.py`` "Fix A (22.10.)"):

1. ARRIVAL (sender): payload, then a 4..16-byte NON-posted read of the same window on the same stream, then the flag / header. A PCIe read does not
   pass a posted write on its path, so when the read completes every write ahead of it has reached the receiving card (the PF1 fence).
2. VISIBILITY (receiver): ``cudaDeviceFlushGPUDirectRDMAWrites(current device, cudaFlushGPUDirectRDMAWritesToOwner)`` after the flag and before the
   first read of the payload -- NVIDIA's documented way to make third-party writes that have ARRIVED visible to the owning card's engines / SMs when
   ``cudaDevAttrGPUDirectRDMAWritesOrdering`` is below OWNER (measured: RTX 3080 NONE, RTX 5090 OWNER, FlushWritesOptions HOST on both).

The V100 end had arrival (fence) but no visibility step. This module is that step, the same call as Fix A, on the same attribute test:
:meth:`RdmaVis.flush` is a host call, so it belongs to the EAGER receivers only (the swap thread, the eager prefill round, the host's UP landing);
it is NEVER issued inside a CUDA-graph capture (a skipped call is counted, named ``capture``). The captured decode edges (request wait kernel on the
V100, partial wait kernel on the 5090) have no host in the loop; they stay covered by the per-boot FORMHP-PEER-ORDER probe (every payload word after
the flag, uncached, late / persistent rescan) -- see the commit message.

Cost: ONE host call per receive event: a swap job's LAND / check_zone, and on the V100's EAGER round one per (layer x chunk) of a prefill window
(the flag of every chunk of every layer is a receive event); never per layer of a captured decode round. The per-path flush time (p50 / max over the
last 1024 calls) is in the FEATURE-EFFECT line.

Cards whose WritesOrdering is already OWNER (RTX 5090: CUDA documents that its own threads consume remote writes in order) do NOT flush: the call is
skipped and counted (``skip_owner``), the re-read stays. A ``reread_ok`` on such a card means "arrived late" (the bytes were not there yet at the first
look), not "made visible by the flush".

Events, no polls: nothing here sleeps or loops on a clock. A failed check re-reads ONCE after a flush (the flush IS the event), then refuses.

Notbremse (named, default ON): ``FLLIPER_FORMHP_RDMA_VIS=0`` = the old behaviour exactly: no flush AND none of the re-reads this module added (the
callers ask :attr:`RdmaVis.rereads_on`); the old stream-sync re-read of the V100 lane checksum stays. The counters still run, so A/B is clean.
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-RDMA-VIS"
ENV = "FLLIPER_FORMHP_RDMA_VIS"

#: cudaDeviceAttr (runtime) = CUdevice_attribute (driver): GPUDirectRDMASupported / FlushWritesOptions / WritesOrdering
ATTR_RDMA_SUPPORTED, ATTR_FLUSH_OPTIONS, ATTR_WRITES_ORDERING = 116, 117, 118
#: cudaFlushGPUDirectRDMAWritesOptions bits: HOST = cudaDeviceFlushGPUDirectRDMAWrites() is supported, MEMOPS = the stream-mem-op flush is
FLUSH_HOST, FLUSH_MEMOPS = 1, 2
#: cudaFlushGPUDirectRDMAWritesTarget (CurrentDevice = 0) / Scope (ToOwner = 100, AllDevices = 200), driver_types.h
TARGET_CURRENT_DEVICE, SCOPE_TO_OWNER = 0, 100
WO_NAMES = {0: "NONE", 100: "OWNER", 200: "ALL_DEVICES"}


def switch_on(env: Optional[Dict[str, str]] = None) -> bool:
    e = os.environ if env is None else env
    return str(e.get(ENV, "1")).strip().lower() not in ("0", "off", "false", "no")


def _find_cudart() -> Any:
    """The libcudart this process already runs on (torch's): its path out of /proc/self/maps, then the usual names."""
    cands = []
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                if "libcudart" in line:
                    p = line.split()[-1]
                    if p not in cands:
                        cands.append(p)
    except OSError:
        pass
    cands += ["libcudart.so.12", "libcudart.so.13", "libcudart.so"]
    last: Optional[Exception] = None
    for c in cands:
        try:
            return ctypes.CDLL(c)
        except OSError as exc:
            last = exc
    raise OSError(f"no libcudart could be loaded ({last})")


class RdmaVis:
    """The visibility step of ONE receiving card (``ordinal`` = the CUDA device of this process). All counters are plain ints (GIL-atomic enough
    for an effect line); ``flush`` is thread-safe (each thread sets the device it flushes)."""

    def __init__(self, ordinal: int, label: str = "", *, cudart: Any = None, enabled: Optional[bool] = None,
                 log: Optional[Callable[[str], None]] = None):
        self.ordinal = int(ordinal)
        self.log: Callable[[str], None] = log if log is not None else (lambda m: logger.info("%s", m))
        self.label = str(label or f"cuda:{ordinal}")
        self.enabled = switch_on() if enabled is None else bool(enabled)
        self.supported: Optional[int] = None
        self.flush_options: Optional[int] = None
        self.ordering: Optional[int] = None
        self.why_off = "" if self.enabled else f"{ENV}=0"
        self._lk = threading.Lock()
        self._rt = cudart
        self.n: Dict[str, int] = {"flush": 0, "flush_ns": 0, "flush_ns_max": 0, "flush_fail": 0, "skip_capture": 0, "skip_off": 0,
                                  "skip_owner": 0, "reread": 0, "reread_ok": 0, "reread_fail": 0}
        self.by_path: Dict[str, Dict[str, int]] = {}
        #: per path: the last 1024 flush times (ns) -> p50 / max in the effect line
        self.ns_by_path: Dict[str, Deque[int]] = {}
        self.last_error = ""
        self._probe()

    # -- the card's own facts -------------------------------------------------------------------------------------------------
    def _runtime(self) -> Any:
        if self._rt is None:
            self._rt = _find_cudart()
        return self._rt

    def _clear_error(self, rt: Any = None) -> None:
        """A failed runtime call leaves its code LATCHED in this thread's last-error slot; torch's next launch check would raise it far from the call
        (xsn71 pattern, weight_exchange_transport._check). Reading the slot clears it -- the failure is reported HERE, once."""
        try:
            fn = getattr(rt if rt is not None else self._rt, "cudaGetLastError", None)
            if callable(fn):
                fn()
        except Exception:  # noqa: BLE001 -- a runtime without the symbol (a fake): nothing latched by us
            pass

    def _attr(self, attr: int) -> Optional[int]:
        try:
            rt = self._runtime()
            val = ctypes.c_int(-1)
            rt.cudaDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
            rc = int(rt.cudaDeviceGetAttribute(ctypes.byref(val), int(attr), self.ordinal))
            if rc != 0:
                self.last_error = f"cudaDeviceGetAttribute({attr}) rc={rc}"
                self._clear_error(rt)
                return None
            return int(val.value)
        except Exception as exc:  # noqa: BLE001 -- unknown stays unknown, named below
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None

    def _probe(self) -> None:
        if not self.enabled:
            return
        self.supported = self._attr(ATTR_RDMA_SUPPORTED)
        self.flush_options = self._attr(ATTR_FLUSH_OPTIONS)
        self.ordering = self._attr(ATTR_WRITES_ORDERING)
        if self.flush_options is None:
            self.why_off = f"flush options unreadable ({self.last_error or 'cudaDeviceGetAttribute failed'})"
        elif not (self.flush_options & FLUSH_HOST):
            self.why_off = f"FlushWritesOptions={self.flush_options} has no HOST bit: cudaDeviceFlushGPUDirectRDMAWrites unsupported on this card"

    @property
    def can_flush(self) -> bool:
        """The card CAN take the call (switch on, HOST bit set)."""
        return self.enabled and not self.why_off and self.flush_options is not None and bool(self.flush_options & FLUSH_HOST)

    @property
    def needed(self) -> bool:
        """The card NEEDS it: WritesOrdering below OWNER, or unknown (then the call is the safe side)."""
        return self.ordering is None or int(self.ordering) < 100

    @property
    def rereads_on(self) -> bool:
        """The re-reads this module added are on exactly when the switch is (FLLIPER_FORMHP_RDMA_VIS=0 = the old behaviour)."""
        return self.enabled

    # -- the step -------------------------------------------------------------------------------------------------------------
    def flush(self, path: str = "") -> bool:
        """The visibility step on this card: True = flushed. False = not done (switch off / card cannot / inside a graph capture / the call failed),
        each counted; never raises (a failed flush leaves the caller with its checksum + re-read, the old behaviour)."""
        pb = self.by_path.setdefault(path or "?", {"flush": 0, "skipped": 0, "reread": 0, "reread_ok": 0, "reread_fail": 0})
        if not self.can_flush:
            self.n["skip_off"] += 1
            pb["skipped"] += 1
            return False
        if not self.needed:  # WritesOrdering >= OWNER: the owning card consumes remote writes in order (CUDA docs) -- no call
            self.n["skip_owner"] += 1
            pb["skipped"] += 1
            return False
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                self.n["skip_capture"] += 1
                pb["skipped"] += 1
                return False
            t0 = time.perf_counter_ns()
            rt = self._runtime()
            rt.cudaDeviceFlushGPUDirectRDMAWrites.argtypes = [ctypes.c_int, ctypes.c_int]
            import contextlib

            with (torch.cuda.device(self.ordinal) if torch.cuda.is_available() else contextlib.nullcontext()):
                rc = int(rt.cudaDeviceFlushGPUDirectRDMAWrites(TARGET_CURRENT_DEVICE, SCOPE_TO_OWNER))
            dt = time.perf_counter_ns() - t0
        except Exception as exc:  # noqa: BLE001
            self.n["flush_fail"] += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            self._clear_error()
            return False
        first = False
        with self._lk:
            if rc != 0:
                self.n["flush_fail"] += 1
                self.last_error = f"cudaDeviceFlushGPUDirectRDMAWrites rc={rc}"
                self._clear_error(rt)
                return False
            self.n["flush"] += 1
            self.n["flush_ns"] += dt
            self.n["flush_ns_max"] = max(self.n["flush_ns_max"], dt)
            pb["flush"] += 1
            self.ns_by_path.setdefault(path or "?", deque(maxlen=1024)).append(dt)
            first = self.n["flush"] == 1
        if first:  # the first real flush of this card: the first measured price, on the line the moment it exists
            self._emit(self.effect_line())
        return True

    def _emit(self, msg: str) -> None:
        try:
            self.log(msg)
        except Exception:  # noqa: BLE001 -- a log sink must never break a transfer
            pass

    def note_reread(self, path: str, ok: bool, ctx: str = "", on_ok: str = "lane stays ON", on_bad: str = "FALLBACK") -> None:
        """A check failed once, was repeated (behind a flush where the card takes one): ``ok`` = the second look was clean (a transfer the old code
        refused). Logs the evidence line BEFORE the caller raises, then the FEATURE-EFFECT line."""
        pb = self.by_path.setdefault(path or "?", {"flush": 0, "skipped": 0, "reread": 0, "reread_ok": 0, "reread_fail": 0})
        with self._lk:
            self.n["reread"] += 1
            pb["reread"] += 1
            k = "reread_ok" if ok else "reread_fail"
            self.n[k] += 1
            pb[k] += 1
        what = ("clean after flush" if self.needed else "clean on the 2nd look (arrived late; this card needs no flush)") if ok else "still bad"
        self._emit(f"{MARK} REREAD {ctx + '/' if ctx else ''}{path}: {what} -> {on_ok if ok else on_bad}")
        self._emit(self.effect_line())

    def _pct(self, path: Optional[str] = None) -> str:
        if path is None:
            xs = sorted(x for d in self.ns_by_path.values() for x in d)
        else:
            xs = sorted(self.ns_by_path.get(path, ()))
        if not xs:
            return "p50 -/max -"
        return f"p50 {xs[len(xs) // 2] / 1e3:.1f}/max {xs[-1] / 1e3:.1f} us"

    # -- reporting ------------------------------------------------------------------------------------------------------------
    def facts(self) -> str:
        wo = "?" if self.ordering is None else f"{WO_NAMES.get(self.ordering, str(self.ordering))}({self.ordering})"
        fo = "?" if self.flush_options is None else str(self.flush_options)
        return f"{self.label} writes_ordering={wo} flush_options={fo} rdma_supported={self.supported if self.supported is not None else '?'}"

    def on_line(self) -> str:
        """The ON line (once at construction): is the step live, and on what facts."""
        if not self.can_flush:
            state = f"OFF ({self.why_off or 'unknown'})"
        elif not self.needed:
            state = "NOT NEEDED (writes_ordering >= OWNER: no flush, the re-read stays)"
        else:
            state = "ON"
        return (f"{MARK} {state}: {self.facts()}; visibility step = cudaDeviceFlushGPUDirectRDMAWrites(ToOwner) after the flag / record and before the first "
                f"read of the payload on the eager receivers (swap lane LAND / UP check, eager prefill round); captured decode edges stay on the "
                f"FORMHP-PEER-ORDER probe [switch {ENV}]")

    def effect_line(self) -> str:
        """FEATURE-EFFECT: flushes (+ p50 / max over the last 1024 calls), re-reads and what they saved, per path."""
        n = self.n
        paths = " ".join(f"[{p}: flush={v['flush']} ({self._pct(p)}) skipped={v['skipped']} reread={v['reread']} ok={v['reread_ok']} fail={v['reread_fail']}]"
                         for p, v in sorted(self.by_path.items()))
        ok_txt = "clean after the flush" if self.needed else "clean on the 2nd look, arrived late"
        return (f"FEATURE-EFFECT {MARK} {self.label}: flush={n['flush']} ({self._pct()}) flush_fail={n['flush_fail']} "
                f"skipped(off={n['skip_off']} owner={n['skip_owner']} capture={n['skip_capture']}) reread={n['reread']} "
                f"({ok_txt}={n['reread_ok']}, still bad={n['reread_fail']}) {paths}".rstrip())

    def snapshot(self) -> Dict[str, Any]:
        return {"label": self.label, "ordinal": self.ordinal, "ordering": self.ordering, "flush_options": self.flush_options,
                "supported": self.supported, "can_flush": self.can_flush, "needed": self.needed, "why_off": self.why_off, **self.n,
                "paths": {p: dict(v) for p, v in self.by_path.items()}}
