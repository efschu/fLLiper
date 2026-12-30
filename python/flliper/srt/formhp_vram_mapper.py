# SPDX-License-Identifier: Apache-2.0
"""formhp-vram-mapper-1110 (Image C, architekt-review 3.2 / 3.3): the ONE door of the ``vram`` component for the card -- reading its free memory and reconciling the book with it.

Scope of this first step (the rest of the review's list moves in later commits, module by module, each call naming a post of the Hauptverteiler):
  * ``frei(card, why)``  the ONE place that reads a card's free VRAM: the host card through ``torch.cuda.mem_get_info`` (no sync), a partner card through
    ``formhp_peer_vram.nvml_free_mib`` (NVML of the physical card, read NOW at the planning event; a V100's reading is the vramask ask, ``formhp_vram_haus`` keeps it in its snapshot).
    Counted per ``why``; the last reading and its time are kept for the reconcile. None = not readable (never a guessed number).
  * ``abgleich(card, why)``  FORMHP-VRAM-ABGLEICH at an event: the BOOK (the CardLedger's entries booked up to the serve phase) against the CARD (NVML total - free): ``diff`` over
    ``TOL_MIB`` (256) is booked as the post ``unbekannt`` and named; never a refusal, never a gate. Rate-limited by an interval; the line is said when the diff moved by
    more than a step or every ``SAY_EVERY_S``.
Pure Python, no CUDA import at module level; every function never raises.
"""
from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

MIB = float(1 << 20)
MARK = "FORMHP-VRAM-ABGLEICH"
TOL_MIB = 256.0
MIN_INTERVAL_S = 2.0       # one reconcile per card per interval (events can come in bursts of dozens per second)
SAY_STEP_MIB = 128.0
SAY_EVERY_S = 60.0

_LOCK = threading.Lock()
READS: Dict[str, int] = {}                 # why -> reads
LAST: Dict[int, Dict[str, float]] = {}     # card -> {"free_mib", "t"}
ABG: Dict[int, Dict[str, float]] = {}      # card -> {"buch", "karte", "diff", "unbekannt", "t", "said_diff", "said_t", "n"}
LINES: list = []                           # tests read the lines here (capped)


def reset_for_tests() -> None:
    with _LOCK:
        READS.clear()
        LAST.clear()
        ABG.clear()
        CALLS.clear()
        del LINES[:]


def frei(card: int = 0, why: str = "") -> Optional[float]:
    """The driver's free MiB of ``card`` read NOW (see module doc). Counted under ``why``. None = not readable."""
    try:
        card = int(card)
        v: Optional[float] = None
        if card == 0:
            import sys

            tc = sys.modules.get("torch")
            if tc is not None and tc.cuda.is_available():
                v = float(int(tc.cuda.mem_get_info()[0])) / MIB
        else:
            from flliper.srt import formhp_peer_vram as _pv

            r = _pv.nvml_free_mib(card) if hasattr(_pv, "nvml_free_mib") else None
            v = None if r is None else float(r)
        with _LOCK:
            READS[str(why)] = READS.get(str(why), 0) + 1
            if v is not None:
                LAST[card] = {"free_mib": v, "t": time.monotonic()}
        return v
    except Exception:  # noqa: BLE001 -- unreadable: no figure
        return None


def abgleich(card: int = 0, why: str = "", *, free_mib: Optional[float] = None, now: Optional[float] = None) -> Optional[Dict[str, float]]:
    """FORMHP-VRAM-ABGLEICH for ``card``: -> {buch, karte, diff, unbekannt} (MiB) or None (rate-limited, no ledger for the card, not readable). ``free_mib`` = a reading the caller just
    took at this event (no second read)."""
    try:
        card = int(card)
        t = time.monotonic() if now is None else float(now)
        with _LOCK:
            st = ABG.get(card)
            if st is not None and (t - st["t"]) < MIN_INTERVAL_S:
                return None
        from flliper.srt import formhp_vram_ledger as _l

        led = _l.current()
        if led is None or int(getattr(led, "card", -1)) != card:
            return None
        free = float(free_mib) if free_mib is not None else frei(card, "abgleich")
        if free is None:
            return None
        karte = float(led.nvml_total_mib) - free
        buch = float(led.booked_mib("serve"))
        try:   # (396) the lent room's rows that are still mapped beyond the lent uses: on the card, in no booking (formhp_vram_ledger.alias_idle_mib)
            buch += float(led.alias_idle_mib())
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        diff = karte - buch
        unbekannt = diff if diff > TOL_MIB else 0.0
        out = {"buch": buch, "karte": karte, "diff": diff, "unbekannt": unbekannt}
        with _LOCK:
            st = ABG.setdefault(card, {"t": -1e18, "said_diff": 1e18, "said_t": -1e18, "n": 0.0})
            st.update(t=t, **out)
            st["n"] += 1
            say = abs(diff - st["said_diff"]) >= SAY_STEP_MIB or (t - st["said_t"]) >= SAY_EVERY_S
            if say:
                st["said_diff"], st["said_t"] = diff, t
        if say:
            line = (f"{MARK} card={card} buch={buch:.0f} karte={karte:.0f} diff={diff:+.0f} unbekannt={unbekannt:.0f} tol={TOL_MIB:.0f} "
                    f"({'ok' if abs(diff) <= TOL_MIB else 'ABWEICHUNG: ungebucht' if diff > 0 else 'ABWEICHUNG: ueberbucht'}; buch = Ledger-Posten bis serve, karte = NVML-Total - frei) why={why}")
            logger.info("%s", line)
            with _LOCK:
                LINES.append(line)
                del LINES[:-200]
        return out
    except Exception:  # noqa: BLE001 -- an instrument
        return None


CALLS: Dict[str, Dict[str, float]] = {}     # ``f"{op}:{post}"`` -> {"n", "ms", "fail"}: every saver pause/resume and cache trim runs THIS door, so its counts are the whole picture


def _note(op: str, post: str, ms: float, ok: bool) -> None:
    """Count one call under ``op`` for the named ``post`` (the post's name is what the Hauptverteiler's table shows). Never raises."""
    try:
        with _LOCK:
            st = CALLS.setdefault(f"{op}:{post}", {"n": 0.0, "ms": 0.0, "fail": 0.0})
            st["n"] += 1
            st["ms"] += float(ms)
            st["fail"] += 0.0 if ok else 1.0
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def pause(adapter: Any, tag: str, post: str, card: int = 0) -> float:
    """The saver's PAUSE of ``tag`` through the one door (``card`` names whose post this is). -> the call's milliseconds. An exception of the adapter is counted and passed through
    unchanged -- what a failed pause means is the caller's decision."""
    t0 = time.perf_counter()
    try:
        adapter.pause(tag)
    except BaseException:  # noqa: BLE001 -- count it, then let the caller's handling stand
        _note("pause", post, (time.perf_counter() - t0) * 1e3, False)
        raise
    ms = (time.perf_counter() - t0) * 1e3
    _note("pause", post, ms, True)
    return ms


def resume(adapter: Any, tag: str, post: str, card: int = 0) -> int:
    """The saver's RESUME through the one door -> the CODE: an adapter with ``resume_rc`` answers with it (an out-of-memory map comes back rc 2 with the tag rolled back), an adapter
    without it resumes as before (rc 0). A non-zero rc is NOT raised here -- the caller decides. Exceptions are counted and passed through unchanged."""
    t0 = time.perf_counter()
    try:
        fn = getattr(adapter, "resume_rc", None)
        if callable(fn):
            rc = int(fn(tag) or 0)
        else:
            adapter.resume(tag)
            rc = 0
    except BaseException:  # noqa: BLE001 -- count it, then let the caller's handling stand
        _note("resume", post, (time.perf_counter() - t0) * 1e3, False)
        raise
    ms = (time.perf_counter() - t0) * 1e3
    _note("resume", post, ms, rc == 0)
    return rc


def trim(why: str, torch: Any = None) -> float:
    """``torch.cuda.empty_cache()`` through the one door -> the call's milliseconds (0.0 = nothing was trimmed: no torch in the process, no CUDA, or a swallowed failure)."""
    tc = torch or sys.modules.get("torch")
    if tc is None:
        return 0.0
    t0 = time.perf_counter()
    try:
        if not tc.cuda.is_available():
            return 0.0
        tc.cuda.empty_cache()
    except Exception:  # noqa: BLE001 -- a trim is never a decision: named by the count, the caller keeps its own figure
        _note("trim", why, (time.perf_counter() - t0) * 1e3, False)
        return 0.0
    ms = (time.perf_counter() - t0) * 1e3
    _note("trim", why, ms, True)
    return ms


def effect() -> Dict[str, float]:
    e: Dict[str, float] = {f"reads_{k or 'x'}": float(v) for k, v in READS.items()}
    for c, st in sorted(ABG.items()):
        e[f"abgleich_diff_c{c}"], e[f"unbekannt_c{c}"], e[f"abgleich_n_c{c}"] = float(st.get("diff", 0.0)), float(st.get("unbekannt", 0.0)), float(st.get("n", 0.0))
    for k, st in sorted(CALLS.items()):
        key = k.replace(" ", "_").replace(":", "_")
        e[f"call_{key}_n"], e[f"call_{key}_ms"], e[f"call_{key}_fail"] = float(st.get("n", 0.0)), float(st.get("ms", 0.0)), float(st.get("fail", 0.0))
    return e


# ---------------------------------------------------------------------------------------------------------------
# the ctypes driver layer for the VMM calls (cuMem*), at ONE place: every component that maps pages through the
# driver reaches it here (``ctypes.CDLL`` only inside ``VmmDriver.__init__``, never at module import)
# ---------------------------------------------------------------------------------------------------------------

# CUDA driver API constants (cuda.h 12.9)
_CU_MEM_ALLOCATION_TYPE_PINNED = 0x1
_CU_MEM_LOCATION_TYPE_DEVICE = 0x1
_CU_MEM_LOCATION_TYPE_HOST_NUMA = 0x3
_CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 0x3
_CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0x0
_CU_DEVICE_ATTRIBUTE_VMM_SUPPORTED = 102
_CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID = 134
_CU_DEVICE_ATTRIBUTE_HOST_NUMA_VMM_SUPPORTED = 141


class _Loc(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _AllocFlags(ctypes.Structure):
    _fields_ = [("compressionType", ctypes.c_ubyte), ("gpuDirectRDMACapable", ctypes.c_ubyte),
                ("usage", ctypes.c_ushort), ("reserved", ctypes.c_ubyte * 4)]


class _Prop(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("requestedHandleTypes", ctypes.c_int), ("location", _Loc),
                ("win32HandleMetaData", ctypes.c_void_p), ("allocFlags", _AllocFlags)]


class _Access(ctypes.Structure):
    _fields_ = [("location", _Loc), ("flags", ctypes.c_int)]


def _card_changed(why: str) -> None:
    """pd-v100 1223: a page of the card came or went through this layer -- the side thread's free figure from before it is void (``formhp_side_mem.invalidate``; a round-path decision takes a sample up to
    0.1 s old). Only the TMS arenas said so (``TmsSpans.set_spans``): a seat pair's state pages and ring (702 MiB, on the map thread) did not, and with the map's end the pair is no longer "on its way"
    either -- the next pass could count them once more. By name, no import (this module loads before everything else); O(1), any thread, never raises."""
    m = sys.modules.get("flliper.srt.formhp_side_mem")
    if m is not None:
        m.invalidate(why)


class VmmDriver:
    """The handful of driver calls the placement needs. Tests inject a fake with the same methods."""

    #: what a failed call raises, and the name in front of its line -- a component narrows both on its subclass
    error = RuntimeError
    mark = "FORMHP-VRAM-MAPPER"

    def __init__(self, lib: Any = None):
        self.lib = lib if lib is not None else ctypes.CDLL("libcuda.so.1")
        L = self.lib
        u64, sz = ctypes.c_ulonglong, ctypes.c_size_t
        L.cuInit.argtypes = [ctypes.c_uint]
        L.cuCtxGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
        L.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        L.cuMemAddressReserve.argtypes = [ctypes.POINTER(u64), sz, sz, u64, u64]
        L.cuMemCreate.argtypes = [ctypes.POINTER(u64), sz, ctypes.POINTER(_Prop), u64]
        L.cuMemMap.argtypes = [u64, sz, sz, u64, u64]
        L.cuMemSetAccess.argtypes = [u64, sz, ctypes.POINTER(_Access), sz]
        L.cuMemGetAllocationGranularity.argtypes = [ctypes.POINTER(sz), ctypes.POINTER(_Prop), ctypes.c_int]
        L.cuMemRelease.argtypes = [u64]
        L.cuMemUnmap.argtypes = [u64, sz]
        L.cuMemAddressFree.argtypes = [u64, sz]
        L.cuGetErrorName.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]

    def _ok(self, rc: int, what: str) -> None:
        rc = int(rc)
        _note("vmm", what.split("(")[0], 0.0, rc == 0)          # one count per driver call, under the driver's own name
        if rc != 0:
            name = ctypes.c_char_p()
            try:
                self.lib.cuGetErrorName(rc, ctypes.byref(name))
            except Exception:  # noqa: BLE001
                pass
            raise self.error(f"{self.mark}: {what} failed: CUresult {rc} "
                             f"{(name.value or b'?').decode(errors='replace')}")

    def device(self, ordinal: Optional[int] = None) -> int:
        """The CUdevice of ``ordinal`` (the runtime's index -- the same visible-device enumeration), else of the current
        context, else ordinal 0."""
        self._ok(self.lib.cuInit(0), "cuInit")
        d = ctypes.c_int(-1)
        if ordinal is None and int(self.lib.cuCtxGetDevice(ctypes.byref(d))) == 0:
            return int(d.value)
        self._ok(self.lib.cuDeviceGet(ctypes.byref(d), int(ordinal or 0)), "cuDeviceGet")
        return int(d.value)

    def attr(self, attr: int, dev: int) -> int:
        v = ctypes.c_int(0)
        self._ok(self.lib.cuDeviceGetAttribute(ctypes.byref(v), int(attr), int(dev)), f"cuDeviceGetAttribute({attr})")
        return int(v.value)

    @staticmethod
    def _prop(device: bool, loc_id: int) -> _Prop:
        p = _Prop()
        p.type = _CU_MEM_ALLOCATION_TYPE_PINNED
        p.requestedHandleTypes = 0
        p.location = _Loc(_CU_MEM_LOCATION_TYPE_DEVICE if device else _CU_MEM_LOCATION_TYPE_HOST_NUMA, int(loc_id))
        return p

    def granularity(self, device: bool, loc_id: int) -> int:
        g = ctypes.c_size_t(0)
        p = self._prop(device, loc_id)
        self._ok(self.lib.cuMemGetAllocationGranularity(ctypes.byref(g), ctypes.byref(p),
                                                         _CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                 "cuMemGetAllocationGranularity")
        return int(g.value)

    def reserve(self, size: int, align: int) -> int:
        ptr = ctypes.c_ulonglong(0)
        self._ok(self.lib.cuMemAddressReserve(ctypes.byref(ptr), int(size), int(align), 0, 0), "cuMemAddressReserve")
        return int(ptr.value)

    def create(self, size: int, device: bool, loc_id: int) -> int:
        h = ctypes.c_ulonglong(0)
        p = self._prop(device, loc_id)
        self._ok(self.lib.cuMemCreate(ctypes.byref(h), int(size), ctypes.byref(p), 0),
                 f"cuMemCreate({'device' if device else 'host NUMA'} {int(size) >> 20} MiB)")
        if device:
            _card_changed("page made")
        return int(h.value)

    def map(self, ptr: int, size: int, handle: int) -> None:
        self._ok(self.lib.cuMemMap(int(ptr), int(size), 0, int(handle), 0), "cuMemMap")

    def set_access(self, ptr: int, size: int, dev: int) -> None:
        a = _Access(_Loc(_CU_MEM_LOCATION_TYPE_DEVICE, int(dev)), _CU_MEM_ACCESS_FLAGS_PROT_READWRITE)
        self._ok(self.lib.cuMemSetAccess(int(ptr), int(size), ctypes.byref(a), 1), "cuMemSetAccess")

    def set_access_host(self, ptr: int, size: int, dev: int, numa: int) -> None:
        """Both views of a HOST range in one call: the device reads it (the kernels, UVA) AND the CPU reads it
        (``k_buffer`` is read on torch paths -- arena_pool.py reads the host copy directly; a DEVICE-only entry leaves
        the CPU on the page-array fallback). Two ``_Access`` entries: Location DEVICE ``dev`` + Location HOST_NUMA
        ``numa``, both PROT_READWRITE. ``set_access`` stays unchanged for the device-only statecache zones."""
        arr = (_Access * 2)(
            _Access(_Loc(_CU_MEM_LOCATION_TYPE_DEVICE, int(dev)), _CU_MEM_ACCESS_FLAGS_PROT_READWRITE),
            _Access(_Loc(_CU_MEM_LOCATION_TYPE_HOST_NUMA, int(numa)), _CU_MEM_ACCESS_FLAGS_PROT_READWRITE))
        self._ok(self.lib.cuMemSetAccess(int(ptr), int(size), arr, 2), "cuMemSetAccess")

    def release(self, handle: int) -> None:
        self._ok(self.lib.cuMemRelease(int(handle)), "cuMemRelease")

    def unmap(self, ptr: int, size: int) -> None:
        self._ok(self.lib.cuMemUnmap(int(ptr), int(size)), "cuMemUnmap")
        _card_changed("page gone")

    def address_free(self, ptr: int, size: int) -> None:
        self._ok(self.lib.cuMemAddressFree(int(ptr), int(size)), "cuMemAddressFree")
