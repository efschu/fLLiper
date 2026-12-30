# SPDX-License-Identifier: Apache-2.0
"""Directed BAR1 landing regions for caller-owned bytes (Form B exchange window, WP11c).

``BarlinkBar1Transport`` exports two regions per card (payload slots, flag lines) that its own kernels address by
fixed offsets and it needs EVERY directed pair of its group to bind; a caller that wants to put bytes of its own
through the aperture (Form B's exchange: rows + ids + weights out, sequence flags) cannot use its ``put`` (that writes
into the collectives' slots), and on the Form B rig the full mesh does not exist: measured 25.10.2026
(formb-gpu-window-1025.md, "Nach Reboot 2") 5090 -> 3080 works through the 3080's static BAR1 window, 3080 -> 5090 does
NOT (the 5090 has no static BAR1 window, PAT WC conflict in its first 32 MiB). So this module is STANDALONE and
DIRECTED: it needs only the group's gloo ``cpu_group`` and this rank's card, reuses the transport's building blocks
(``_Cuda`` VMM/dma-buf helpers, ``Holder``, ``BarlinkBar1Transport._bind_region`` through a small binder object, the
dma-buf fd exchange) and binds ONLY the edges the caller names.

``open_directed_region(cpu_group, device, sizes, edges)`` is COLLECTIVE with a group vote after every phase (the
verdict is the same on every rank; it never raises for a local failure, the caller owns the fallback): precondition
(libcuda, holder module), alloc + export (every rank, the non-owners a one-granule dummy because the fd exchange
needs a uniform count), bind of the named edges, first-use prefault (Fix A, 22.10.), byte check per edge, zero of
the check area. ``DirectedRegion.put`` is a posted write into the destination's region (``put`` contract),
``fence`` a 4-byte non-posted read-back behind the posted writes, ``close`` the teardown in the transport's order.

NOT verified on metal: the GPU probe ``scripts/formhp/formhp_transport_probe.py`` is the first run.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

__all__ = [
    "USER_REGION_CHECK_SLOT",
    "edges_precondition_why",
    "DirectedRegion",
    "user_region_check_pattern",
    "open_directed_region",
]

#: Slot each rank gets in every peer's user region for the bring-up byte check; the check area is zeroed again
#: before the region is handed out (the exchange's flag area starts from zero).
USER_REGION_CHECK_SLOT = 64 * 1024


def edges_precondition_why(sizes: Sequence[int], edges: Sequence[Tuple[int, int]], world: int) -> str:
    """formhp-pfwidth-1109 F-A: the edge part of ``open_directed_region``'s precondition as a PURE function (no CUDA, no group): '' when every
    edge names two distinct ranks of the group and its destination region holds the ``world x USER_REGION_CHECK_SLOT`` byte-check area,
    else the reason text the open would fail with. ``formhp_pf2b_boot`` evaluates the same rule at PLAN time (a region that cannot open is
    not booked) -- one rule, so the plan and the open cannot drift apart."""
    sizes = tuple(int(x) for x in sizes)
    world = int(world)
    if any(int(a) == int(b) or not (0 <= int(a) < world and 0 <= int(b) < world) or sizes[int(b)] < world * USER_REGION_CHECK_SLOT
           for a, b in edges):
        return f"edges {[(int(a), int(b)) for a, b in edges]} do not name valid owners of >= {world * USER_REGION_CHECK_SLOT} bytes"
    return ""


def user_region_check_pattern(src: int, dst: int, nbytes: int):
    """The deterministic bring-up pattern rank ``src`` writes into rank ``dst``'s region (a CPU uint8 tensor).
    Non-constant and different per directed pair, so a stale / misplaced / zero landing cannot pass as a delivery.
    Same function as ``formhp_transport.check_pattern``."""
    import torch

    i = torch.arange(nbytes, dtype=torch.int64)
    return ((i * 31 + src * 7 + dst * 13 + 1) % 251).to(torch.uint8)


class _CudaArrayView:
    """Minimal ``__cuda_array_interface__`` producer over a raw device pointer (this card's VMM region), so
    ``torch.as_tensor`` aliases it."""

    __slots__ = ("__cuda_array_interface__", "_keep")

    def __init__(self, ptr: int, nbytes: int, keep: Any = None):
        self.__cuda_array_interface__ = {
            "shape": (int(nbytes),), "typestr": "|u1", "data": (int(ptr), False), "version": 3, "strides": None,
        }
        self._keep = keep


class _Binder:
    """What ``BarlinkBar1Transport._bind_region`` / ``_resolve_region`` read of ``self`` (they are plain methods
    that touch only these attributes): lets the directed region reuse the exact peer-binding code without a
    transport object (which needs the full mesh)."""

    def __init__(self, cuda: Any, holder: Any, bdfs: List[str], rank: int):
        from flliper.srt.distributed.device_communicators.barlink_bar1 import BarlinkBar1Transport

        self._cuda, self._holder, self.bdfs, self.rank = cuda, holder, bdfs, rank
        self.patch_state = BarlinkBar1Transport.patch_state
        self._bind = BarlinkBar1Transport._bind_region
        self._resolve = BarlinkBar1Transport._resolve_region

    def _bind_region(self, *a, **k):
        return self._bind(self, *a, **k)

    def _resolve_region(self, m):
        return self._resolve(self, m)


@dataclass
class DirectedRegion:
    """The opened regions of one rank. ``tensor`` is this rank's OWN region as a CUDA uint8 tensor (None when
    this rank is no owner), ``peers[r]`` maps rank r's region for writing (only for the edges this rank sources)."""

    name: str
    sizes: tuple
    edges: tuple
    rank: int
    device: Any
    own: tuple                      # (dptr, handle, size) of the VMM allocation (dummy for a non-owner)
    peers: dict                     # dst rank -> barlink_bar1.Mapping
    tensor: Any                     # uint8 CUDA tensor over the owned region, or None
    dmabuf_fd: int
    foreign_fds: list
    cuda: Any = None
    holder: Any = None
    binder: Any = None
    hold_fds: list = field(default_factory=list)
    fence_word: Any = None
    ledger: str = ""
    closed: bool = False
    #: formhp-push-1026 (formb67): VA ranges reserved over this region's foreign BAR1 mappings (shadow_reserve), freed at close
    va_shadow: list = field(default_factory=list)

    # -- data path -----------------------------------------------------------------------------------------------
    def put(self, dst: int, source_ptr: int, nbytes: int, offset: int = 0, stream: Optional[int] = None) -> None:
        """Posted write of ``nbytes`` (a device pointer on THIS card) into rank ``dst``'s region at ``offset``."""
        from flliper.srt.distributed.device_communicators.barlink_bar1 import Bar1Unavailable

        if self.closed:
            raise Bar1Unavailable(f"region {self.name!r} is closed")
        z = self.peers.get(dst)
        if z is None:
            raise Bar1Unavailable(f"region {self.name!r}: rank {self.rank} has no bound edge to rank {dst} "
                                  f"(edges {list(self.edges)})")
        if offset < 0 or offset + nbytes > self.sizes[dst]:
            raise Bar1Unavailable(f"put({dst}): {offset}+{nbytes} exceeds the region of {self.sizes[dst]} bytes")
        if stream is None:
            import torch

            stream = torch.cuda.current_stream(self.device).cuda_stream
        self.cuda.memcpy_async(z.dev_ptr + offset, source_ptr, nbytes, stream)

    def get(self, src: int, offset: int, out_ptr: int, nbytes: int, stream: Optional[int] = None) -> None:
        """formhp-pfbal-1026 (R1): a READ of ``nbytes`` from rank ``src``'s region at ``offset`` through this rank's mapping of
        it (the aperture of an edge this rank sources) into ``out_ptr`` (device memory on THIS card), on ``stream``. The
        5090 cannot be written by a 3080 on this rig (no static 5090 BAR1 window), but it can read a 3080's window -- the
        exchange's fence and the swap-P2P UP lane (formhp_swap_cascade.open_swap_bar1) are such reads."""
        from flliper.srt.distributed.device_communicators.barlink_bar1 import Bar1Unavailable

        if self.closed:
            raise Bar1Unavailable(f"region {self.name!r} is closed")
        z = self.peers.get(src)
        if z is None:
            raise Bar1Unavailable(f"region {self.name!r}: rank {self.rank} has no mapping of rank {src}'s region "
                                  f"(edges {list(self.edges)})")
        if offset < 0 or offset + nbytes > self.sizes[src]:
            raise Bar1Unavailable(f"get({src}): {offset}+{nbytes} exceeds the region of {self.sizes[src]} bytes")
        if stream is None:
            import torch

            stream = torch.cuda.current_stream(self.device).cuda_stream
        self.cuda.memcpy_async(int(out_ptr), int(z.dev_ptr) + int(offset), int(nbytes), stream)

    def peer_ptr(self, src: int, offset: int, nbytes: int) -> int:
        """formhp-prefill2-1027 FORMHP-PFPULL: the device pointer (``cudaHostGetDevicePointer`` of the registered aperture) of
        ``nbytes`` at ``offset`` in rank ``src``'s region -- a kernel of THIS card loads the peer's bytes from it directly."""
        from flliper.srt.distributed.device_communicators.barlink_bar1 import Bar1Unavailable

        if self.closed:
            raise Bar1Unavailable(f"region {self.name!r} is closed")
        z = self.peers.get(src)
        if z is None:
            raise Bar1Unavailable(f"region {self.name!r}: rank {self.rank} has no mapping of rank {src}'s region")
        if offset < 0 or offset + nbytes > self.sizes[src]:
            raise Bar1Unavailable(f"peer_ptr({src}): {offset}+{nbytes} exceeds the region of {self.sizes[src]} bytes")
        return int(z.dev_ptr) + int(offset)

    def fence(self, dst: int, stream: Optional[int] = None) -> None:
        """Read-back fence: a 4-byte NON-posted read from rank ``dst``'s region on ``stream``. A read cannot pass the
        posted writes ahead of it on the same path, so a flag put enqueued after this call should not overtake the
        payload put before it. Whether that is enough on this rig's switch (relaxed ordering on) is what the GPU
        probe measures; the exchange also verifies the header after a wake-up."""
        from flliper.srt.distributed.device_communicators.barlink_bar1 import Bar1Unavailable

        z = self.peers.get(dst)
        if z is None:
            raise Bar1Unavailable(f"region {self.name!r}: rank {self.rank} has no bound edge to rank {dst}")
        if stream is None:
            import torch

            stream = torch.cuda.current_stream(self.device).cuda_stream
        self.cuda.memcpy_async(int(self.fence_word.data_ptr()), z.dev_ptr, 4, stream)

    # -- teardown (the transport's order: mappings, attachments, own allocation last) --------------------------------
    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            from flliper.srt.distributed.device_communicators import barlink_matrix_transport as ledger

            if self.ledger:
                ledger.ledger_debit(self.device, self.ledger)
        except Exception:       # noqa: BLE001
            pass
        self.tensor = None
        self.fence_word = None
        _unbind(self.binder, self.peers)
        self.peers = {}
        for lo, size in self.va_shadow:     # only after the IO mappings are gone: the range is then really free
            try:
                import ctypes

                self.cuda.drv.cuMemAddressFree(ctypes.c_ulonglong(lo), ctypes.c_size_t(size))
            except Exception:  # noqa: BLE001
                pass
        self.va_shadow = []
        _free_parts(self.cuda, (0, 0, 0), self.dmabuf_fd, self.foreign_fds)
        if self.holder is not None:
            self.holder.close()
            self.holder = None
        for f in self.hold_fds:           # /dev/nvidiactl etc. only now: RM must outlive the peers' mappings
            try:
                os.close(f)
            except OSError:
                pass
        self.hold_fds = []
        if self.cuda is not None and self.own[2]:
            self.cuda.vmm_free(*self.own)
            self.own = (0, 0, 0)


def _vote(cpu_group, world: int, ok: bool, label: str) -> List[bool]:
    """Group-wide verdict of one bring-up phase (also a barrier): every rank gets the same list."""
    import torch.distributed as dist

    from flliper.srt.distributed.device_communicators.barlink_liveness import check_peers

    check_peers(f"bar1 directed region: {label}")
    carrier: List[object] = [None] * world
    dist.all_gather_object(carrier, bool(ok), group=cpu_group)
    return [bool(x) for x in carrier]


def _bad(votes: List[bool]) -> List[int]:
    return [r for r, v in enumerate(votes) if not v]


#: cudaError codes worth naming when one is found pending after a phase (formhp-push-1026, formb64)
_CUDA_ERR_NAMES = {208: "cudaErrorAlreadyMapped", 712: "cudaErrorHostMemoryAlreadyRegistered", 1: "cudaErrorInvalidValue",
                   2: "cudaErrorMemoryAllocation", 800: "cudaErrorNotPermitted", 801: "cudaErrorNotSupported"}


_LOADED_CUDARTS: Optional[list] = None


def loaded_cudarts() -> list:
    """formhp-push-1026 (formb65): EVERY libcudart instance this process has loaded (from ``/proc/self/maps``), opened with
    RTLD_NOLOAD -- the same handles torch, barlink and the C++ helpers use. formb65 showed why this matters: the formb64 check
    peeked ``cuda.rt`` (barlink's ``CDLL("libcudart.so")``, possibly a SECOND instance with its own per-thread error state) and
    ``torch.cuda.cudart()`` (which has no ``cudaPeekAtLastError``), so torch's pending 208 was invisible to it."""
    global _LOADED_CUDARTS
    import ctypes

    if _LOADED_CUDARTS is not None:
        return _LOADED_CUDARTS
    out, seen = [], set()
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 6 and "libcudart" in parts[-1] and parts[-1] not in seen:
                    seen.add(parts[-1])
                    try:
                        out.append(ctypes.CDLL(parts[-1], mode=getattr(os, "RTLD_NOLOAD", 4) | getattr(os, "RTLD_LAZY", 1)))
                    except OSError:
                        pass
    except OSError:
        pass
    if out:  # cache only a non-empty answer (torch may load its runtime later)
        _LOADED_CUDARTS = out
    return out


def checkpoint(step: str, *, device: Any = None, rts: Optional[Sequence[Any]] = None, log: Any = None) -> str:
    """formhp-push-1026 (formb64/65: a pending 'resource already mapped' killed both 3080s in the first torch.zeros of
    init_cuda_graphs): peek every loaded libcudart's pending error of THIS thread (and synchronize ``device``); a found error is
    CONSUMED and logged ERROR with ``step`` -- the boot goes on and the log names the window it appeared in (between the last
    clean checkpoint and this one), instead of an unrelated allocation dying with it. Returns the error text ("" = clean)."""
    found = []
    on_cuda = device is not None and getattr(device, "type", None) == "cuda"
    # no CUDA device in play (CPU tests, CUDA_VISIBLE_DEVICES=""): a loaded runtime would only report cudaErrorNoDevice
    for rt in (rts if rts is not None else (loaded_cudarts() if on_cuda else [])):
        peek = getattr(rt, "cudaPeekAtLastError", None)
        if peek is None:
            continue
        try:
            rc = int(getattr(peek(), "value", peek()))
        except Exception:  # noqa: BLE001
            continue
        if rc:
            found.append(rc)
            try:
                rt.cudaGetLastError()
            except Exception:  # noqa: BLE001
                pass
    sync = ""
    try:
        import torch

        if device is not None and getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
    except Exception as e:  # noqa: BLE001
        sync = f"device synchronize raised {type(e).__name__}: {e}"
    text = ", ".join(f"{rc} ({_CUDA_ERR_NAMES.get(rc, 'cudaError')})" for rc in found)
    if sync:
        text = f"{text}; {sync}" if text else sync
    if text:
        (log or logger.error)("FORMHP-CUDA-PENDING step=%s err=%s -- a CUDA runtime error was left pending by a call since the "
                              "previous checkpoint; consumed here so it cannot surface in an unrelated allocation", step, text)
    if rts is None and on_cuda:
        probe208(step, device)  # formhp-int-1027: fresh operations at every named step (FORMHP-208-FIRST)
    return text


# ---------------------------------------------------------------------------------------------------------------------
# formhp-int-1027 FORMHP-208-PROBE: which step first makes a FRESH allocation / a first kernel launch answer 208
# ---------------------------------------------------------------------------------------------------------------------
#: formb64..68 + formb72 (2 MiB-guarded BAR1 slice, io_align2MiB=yes): the 3080s still die with 'resource already mapped' in
#: the first torch.zeros of the eager runners, while every checkpoint finds NO pending error. So the 208 is the answer of a
#: FRESH driver operation (a new allocator segment or a lazily loaded kernel module), not an inherited one. The probe does
#: exactly those operations at every named step -- raw cudaMalloc of new segments (the runtime's, below torch's caching
#: allocator and the memory-saver hook), cuMemAlloc through the driver, the first launch of a kernel this process has not
#: launched yet, cuCtxSynchronize -- and names the FIRST step at which one of them answers 208 (FORMHP-208-FIRST). Nothing is
#: switched off: the push path runs as is. FLLIPER_FORMHP_208_PROBE (default 1; 0 = no probe).
PROBE_ENV = "FLLIPER_FORMHP_208_PROBE"
_PROBE_SIZES = (2 << 20, 32 << 20)
#: dtypes whose fill kernel is (most likely) not launched before the probe: each probe launches the NEXT one, so a lazy
#: module load happens AT that step (CUDA_MODULE_LOADING=LAZY is the default)
_PROBE_DTYPES = ("complex64", "complex128", "float64", "int16", "uint16", "uint32", "uint64", "float8_e5m2", "int8",
                 "bool", "float16", "bfloat16", "int64", "float32", "int32", "uint8")
_probe_state = {"n": 0, "first": "", "last_clean": "", "launch_i": 0}
_LIBCUDA: list = []


def probe208_enabled() -> bool:
    return str(os.environ.get(PROBE_ENV, "1") or "1").strip().lower() not in ("0", "off", "no", "false")


def _libcuda() -> Any:
    import ctypes

    if not _LIBCUDA:
        try:
            _LIBCUDA.append(ctypes.CDLL("libcuda.so.1"))
        except OSError:
            _LIBCUDA.append(None)
    return _LIBCUDA[0]


def probe208(step: str, device: Any = None, *, log: Any = None, sync: bool = True) -> str:
    """Fresh driver operations at ``step`` (see above); ``""`` = no 208, else the text of the operation that got it. One
    ``FORMHP-208-PROBE`` line per step, ``FORMHP-208-FIRST`` (ERROR) once, at the first step with a 208. Never raises; every
    tolerated code is cleared from the last-error slots (utils.cuda_tolerated). ``sync=False`` where a device spin may be
    armed (after the peer prearm): a context synchronize -- and cudaFree / cuMemFree, which synchronize -- would wait for
    it; only the launch canary runs then."""
    import ctypes

    if not probe208_enabled() or device is None or getattr(device, "type", None) != "cuda":
        return ""
    try:
        import torch

        if not torch.cuda.is_available():
            return ""
    except Exception:  # noqa: BLE001
        return ""
    from flliper.srt.utils.cuda_tolerated import clear_last_error, error_name

    res: List[str] = []
    hit = ""
    rts = [rt for rt in loaded_cudarts() if getattr(rt, "cudaMalloc", None) is not None]
    try:
        torch.cuda.set_device(device)
    except Exception:  # noqa: BLE001
        pass
    # 1) raw cudaMalloc of NEW segments (the runtime torch links; below the caching allocator and the saver hook) -- cudaFree
    # synchronizes the device, so not where a spin may be armed (sync=False)
    if rts and sync:
        rt = rts[0]
        for sz in _PROBE_SIZES:
            p = ctypes.c_void_p(0)
            try:
                rc = int(rt.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(sz)))
            except Exception as e:  # noqa: BLE001
                rc = -1
                res.append(f"cudaMalloc{sz >> 20}M=raise:{type(e).__name__}")
                continue
            res.append(f"cudaMalloc{sz >> 20}M={rc}" + (f"@{int(p.value or 0):#x}" if rc == 0 else f"({error_name(rc, rts)})"))
            if rc == 208 and not hit:
                hit = f"cudaMalloc({sz} B)"
            if rc == 0 and p.value:
                try:
                    rt.cudaFree(p)
                except Exception:  # noqa: BLE001
                    pass
    # 2) cuMemAlloc through the driver
    drv = _libcuda()
    if drv is not None and sync:  # cuMemFree synchronizes as well
        d = ctypes.c_ulonglong(0)
        try:
            rc = int(drv.cuMemAlloc_v2(ctypes.byref(d), ctypes.c_size_t(_PROBE_SIZES[0])))
        except Exception:  # noqa: BLE001
            rc = -1
        res.append(f"cuMemAlloc2M={rc}" + (f"@{int(d.value):#x}" if rc == 0 else ""))
        if rc == 208 and not hit:
            hit = "cuMemAlloc_v2(2 MiB)"
        if rc == 0:
            try:
                drv.cuMemFree_v2(d)
            except Exception:  # noqa: BLE001
                pass
    # 3) the first launch of a kernel not launched yet (a lazy module load now) + 4) a fresh caching-allocator block
    names = _PROBE_DTYPES
    i = _probe_state["launch_i"] % len(names)
    _probe_state["launch_i"] += 1
    dt = getattr(torch, names[i], None)
    try:
        if dt is not None:
            torch.zeros(3 + i, dtype=dt, device=device)
        res.append(f"launch[{names[i]}]=ok")
    except Exception as e:  # noqa: BLE001 -- the answer is the probe's result
        txt = str(e).splitlines()[0][:120]
        res.append(f"launch[{names[i]}]={type(e).__name__}:{txt}")
        if ("already mapped" in txt or "208" in txt) and not hit:
            hit = f"first launch of the {names[i]} fill kernel"
    # 5) cuCtxSynchronize (an asynchronous error of the step)
    if drv is not None and sync:
        try:
            rc = int(drv.cuCtxSynchronize())
        except Exception:  # noqa: BLE001
            rc = -1
        res.append(f"cuCtxSynchronize={rc}")
        if rc == 208 and not hit:
            hit = "cuCtxSynchronize"
    left = clear_last_error()
    if left:
        res.append(f"cleared={left}")
    _probe_state["n"] += 1
    emit = log or logger.info
    emit("FORMHP-208-PROBE step=%s %s%s", step, " ".join(res), f" -> 208 at {hit}" if hit else "")
    if hit and not _probe_state["first"]:
        _probe_state["first"] = step
        logger.error("FORMHP-208-FIRST step=%r op=%s previous_clean_step=%r -- the first step after which a FRESH driver "
                     "operation answers 208 'resource already mapped'; the cause lies between the two steps (probe %d)",
                     step, hit, _probe_state["last_clean"] or "-", _probe_state["n"])
    elif not hit:
        _probe_state["last_clean"] = step
    return hit


def io_device_range(z: Any) -> Tuple[int, int]:
    """The DEVICE VA range a foreign BAR1 ``Mapping`` occupies in this process: the registration covers the lead-in too
    (``reg_address`` .. ``host_address`` is host VA, the region starts ``lead_in`` bytes into it), so it reaches from
    ``dev_ptr - lead_in`` to ``dev_ptr + length``. -> ``(start, length)``."""
    host = int(getattr(z, "host_address", 0) or 0)
    reg = int(getattr(z, "reg_address", 0) or 0)
    lead = host - reg if host and reg and host >= reg else 0
    return int(z.dev_ptr) - lead, int(z.length) + lead


def shadow_reserve(region: Any) -> str:
    """formhp-push-1026 (formb67): claim the device VA of every foreign BAR1 mapping of ``region`` in the CUDA VA allocator
    (``cuMemAddressReserve`` with the mapping's range as the requested address). If the allocator hands out EXACTLY that range,
    it had considered it FREE although the IO registration maps it -- the formb67 class: a later reserve + map of fresh VA
    (torch_memory_saver, pdflip/tms_csrc/core.cpp:160-161) lands on it and cuMemMap answers 208 'resource already mapped'.
    The claim is then KEPT (freed at the region's close), so the allocator never hands that range out again. If the allocator
    returns another range, it already knew the mapping: that reserve is freed at once. -> a log text naming which it was."""
    import ctypes

    peers = getattr(region, "peers", None) or {}
    if not peers:
        return "no foreign BAR1 mapped"
    cuda = region.cuda
    dev = region.device
    ordinal = dev.index if getattr(dev, "index", None) is not None else 0
    gran = int(cuda.granularity(ordinal))
    out = []
    for dst, z in peers.items():
        a, n = io_device_range(z)
        b = a + n
        lo = (a // gran) * gran
        size = -(-(b - lo) // gran) * gran
        d = ctypes.c_ulonglong(0)
        try:
            cuda._d("cuMemAddressReserve", ctypes.byref(d), ctypes.c_size_t(size), ctypes.c_size_t(gran),
                    ctypes.c_ulonglong(lo), ctypes.c_ulonglong(0))
        except Exception as e:  # noqa: BLE001
            out.append(f"dst {dst}: reserve [{lo:#x},+{size}) refused ({e}) -- the allocator knows the range")
            continue
        got = int(d.value)
        if got == lo:
            region.va_shadow.append((lo, size))
            out.append(f"dst {dst}: [{lo:#x},{lo + size:#x}) was FREE to the VA allocator although mapped -> claimed")
        else:
            try:
                cuda.drv.cuMemAddressFree(ctypes.c_ulonglong(got), ctypes.c_size_t(size))
            except Exception:  # noqa: BLE001
                pass
            out.append(f"dst {dst}: the allocator gave {got:#x} for {lo:#x} -- it knows the mapping")
    return "; ".join(out)


#: formhp-push-1026 (formb67): the probe sizes after a region mapped a FOREIGN card's BAR1 into this process
VA_PROBE_SIZES = (64 << 20, 1 << 30)


def va_probe(region: Any, *, sizes: Sequence[int] = VA_PROBE_SIZES, torch_probe: bool = True) -> Tuple[str, str]:
    """formhp-push-1026 (formb67: no error was pending -- the first torch.zeros of init_cuda_graphs ITSELF got 208
    'resource already mapped' on both 3080s, and only with the 5090's BAR1 mapped into them; torch's allocations go through
    the torch_memory_saver preload, ``cuMemAddressReserve(.., addr=0)`` + ``cuMemMap`` (pdflip/tms_csrc/core.cpp:160-161), so
    the map of a FRESHLY reserved VA range collided with a mapping the VA allocator did not know about). After a region bound a
    foreign BAR1 (``region.peers`` non-empty): reserve each of ``sizes`` the way that allocator does, check the range against
    every BAR1 mapping of this region (``Mapping.dev_ptr`` / ``length``), map one granule at its start and its end, release;
    then (``torch_probe``) one torch allocation of the smallest size. -> ``(error, info)``: ``error`` names the collision /
    the 208, ``""`` = clean; ``info`` lists the VAs (the boot log's evidence either way)."""
    import ctypes

    peers = getattr(region, "peers", None) or {}
    if not peers:
        return "", "no foreign BAR1 mapped in this process"
    cuda = region.cuda
    dev = region.device
    ordinal = dev.index if getattr(dev, "index", None) is not None else 0
    io = [io_device_range(z) + (int(getattr(z, "reg_address", 0) or 0),) for z in peers.values()]
    info = ["io=" + ",".join(f"dev[{a:#x},{a + n:#x})hostreg={r:#x}" for a, n, r in io)]
    # formhp-va208-1026: the guarded 2 MiB-aligned host VA of each slice (barlink_iomap) -- the boot log's evidence that no
    # other mapping can share a 2 MiB block with the IoMemory registration; 'unguarded' names a mapping made without it
    from flliper.srt.distributed.device_communicators.barlink_iomap import IO_VA_ALIGN

    for a, n, _r in io:
        info.append(f"io_align2MiB={'yes' if a % IO_VA_ALIGN == 0 else 'NO'}")
    for z in peers.values():
        d = getattr(getattr(z, "mmap_obj", None), "describe", None)
        info.append(d() if callable(d) else "iomap=unguarded")
    err = ""
    try:
        gran = int(cuda.granularity(ordinal))
    except Exception as e:  # noqa: BLE001
        return f"granularity: {e}", " ".join(info)
    for sz in sizes:
        size = -(-int(sz) // gran) * gran
        d = ctypes.c_ulonglong(0)
        try:
            cuda._d("cuMemAddressReserve", ctypes.byref(d), ctypes.c_size_t(size), ctypes.c_size_t(gran),
                    ctypes.c_ulonglong(0), ctypes.c_ulonglong(0))
        except Exception as e:  # noqa: BLE001
            err = err or f"cuMemAddressReserve({size}) failed: {e}"
            continue
        lo, hi = int(d.value), int(d.value) + size
        info.append(f"reserve{size >> 20}MiB=[{lo:#x},{hi:#x})")
        for a, n, _r in io:
            if lo < a + n and a < hi:
                err = err or (f"VA collision: a fresh cuMemAddressReserve of {size} B returned [{lo:#x},{hi:#x}), which "
                              f"overlaps the foreign BAR1 mapping [{a:#x},{a + n:#x}) of region {getattr(region, 'name', '?')!r}")
        h = ctypes.c_ulonglong(0)
        created = False
        try:
            p = cuda._prop(ordinal)
            cuda._d("cuMemCreate", ctypes.byref(h), ctypes.c_size_t(gran), ctypes.byref(p), ctypes.c_ulonglong(0))
            created = True
            for at in (lo, hi - gran):
                try:
                    cuda._d("cuMemMap", ctypes.c_ulonglong(at), ctypes.c_size_t(gran), ctypes.c_size_t(0), h,
                            ctypes.c_ulonglong(0))
                except Exception as e:  # noqa: BLE001
                    err = err or f"cuMemMap of a granule at {at:#x} in a fresh reserve failed: {e}"
                    continue
                try:
                    cuda.drv.cuMemUnmap(ctypes.c_ulonglong(at), ctypes.c_size_t(gran))
                except Exception:  # noqa: BLE001
                    pass
        except Exception as e:  # noqa: BLE001
            err = err or f"probe cuMemCreate: {e}"
        finally:
            if created:
                try:
                    cuda.drv.cuMemRelease(h)
                except Exception:  # noqa: BLE001
                    pass
            try:
                cuda.drv.cuMemAddressFree(ctypes.c_ulonglong(lo), ctypes.c_size_t(size))
            except Exception:  # noqa: BLE001
                pass
    if torch_probe:
        try:
            import torch

            if getattr(dev, "type", None) == "cuda":
                x = torch.empty(int(min(sizes)), dtype=torch.uint8, device=dev)
                info.append(f"torch{int(min(sizes)) >> 20}MiB={x.data_ptr():#x}")
                del x
                torch.cuda.synchronize(dev)
        except Exception as e:  # noqa: BLE001
            from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

            note_poison("barlink_user_region.va_probe", e)
            if "already mapped" in str(e) or "208" in str(e):
                err = err or f"torch allocation after the BAR1 map: {e}"
            else:
                info.append(f"torch probe: {type(e).__name__}")
    return err, " ".join(info)


def pending_cuda_error(cuda: Any, device: Any = None, *, consume: bool = True) -> str:
    """formhp-push-1026 (formb64: both 3080s died in the first torch.zeros of init_cuda_graphs with 'CUDA error: resource
    already mapped', a runtime error left PENDING by an earlier call): the CUDA runtime's pending error of THIS thread, read
    through the libcudart the region's helper uses (``cuda.rt``, which may be the very instance torch uses) and through
    torch's own, plus a device synchronize (an asynchronous error). ``""`` = clean. A found error is CONSUMED (``consume``),
    so it cannot surface in an unrelated later allocation -- the caller names it with region and phase instead."""
    found = []
    on_cuda = device is not None and getattr(device, "type", None) == "cuda"
    for rt in [getattr(cuda, "rt", None), _torch_cudart()] + (loaded_cudarts() if on_cuda else []):
        if rt is None:
            continue
        peek = getattr(rt, "cudaPeekAtLastError", None)
        get = getattr(rt, "cudaGetLastError", None)
        try:
            rc = int(getattr(peek(), "value", peek())) if peek is not None else 0
        except Exception:  # noqa: BLE001
            rc = 0
        if rc:
            found.append(rc)
            if consume and get is not None:
                try:
                    get()
                except Exception:  # noqa: BLE001
                    pass
    try:
        import torch

        if device is not None and getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
    except Exception as e:  # noqa: BLE001 -- an asynchronous error of this phase: named, not handed on
        return f"device synchronize raised {type(e).__name__}: {e}"
    if not found:
        return ""
    return ", ".join(f"{rc} ({_CUDA_ERR_NAMES.get(rc, 'cudaError')})" for rc in found)


def _torch_cudart() -> Any:
    try:
        import torch

        return torch.cuda.cudart() if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


def open_directed_region(cpu_group: Any, device: Any, sizes: Sequence[int], edges: Sequence[Tuple[int, int]], *,
                         name: str = "user", group: str = "", report: Optional[dict] = None) -> Optional[DirectedRegion]:
    """Open the directed regions. COLLECTIVE over ``cpu_group``: every rank calls it with the same ``sizes`` (bytes
    per rank, 0 = this rank owns no landing region), ``edges`` ((src, dst) pairs that get bound: src writes into
    dst's region; dst must have a nonzero size) and ``name``. Returns a ``DirectedRegion`` on all ranks, or ``None``
    on all ranks with ``stage`` / ``reason`` in ``report``."""
    import torch
    import torch.distributed as dist

    from flliper.srt.distributed.device_communicators import barlink_bar1 as bb
    from flliper.srt.distributed.device_communicators.barlink_matrix import bdf_of_card

    rep = report if report is not None else {}
    world = dist.get_world_size(cpu_group)
    rank = dist.get_rank(cpu_group)
    sizes = tuple(int(x) for x in sizes)
    edges = tuple((int(a), int(b)) for a, b in edges)

    def fail(stage: str, reason: str):
        rep["stage"], rep["reason"] = stage, reason
        logger.warning("barlink-BAR1: directed region %r NOT opened (%s: %s)", name, stage, reason)
        return None

    # 0. precondition (local facts, one vote)
    why = ""
    cuda = holder = None
    if len(sizes) != world:
        why = f"{len(sizes)} sizes for {world} ranks"
    elif edges_precondition_why(sizes, edges, world):
        why = edges_precondition_why(sizes, edges, world)
    elif not torch.cuda.is_available():
        why = "no CUDA device in this process"
    else:
        try:
            cuda = bb._Cuda()
            holder = bb.Holder()
        except Exception as e:      # noqa: BLE001 -- libcuda / the dmabuf_holder module: a reason, not a crash
            why = f"{type(e).__name__}: {e}"
    votes = _vote(cpu_group, world, not why, f"{name}: precondition")
    if not all(votes):
        if holder is not None:
            holder.close()
        return fail("precondition", why or f"rank(s) {_bad(votes)} cannot open it (libcuda / dmabuf_holder / CUDA)")

    ordinal = device.index if getattr(device, "index", None) is not None else torch.cuda.current_device()
    # 1. identity + allocate + export (every rank; non-owners a one-granule dummy: the fd exchange needs a uniform count)
    own = (0, 0, 0)
    fd = -1
    hold: list = []
    err = ""
    bdf = ""
    try:
        bdf = bdf_of_card(device)
        own, fd, hold = _own_export(cuda, ordinal, sizes[rank])
    except Exception as e:      # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    if not err:
        pend = pending_cuda_error(cuda, device)
        probe208(f"region {name}: after alloc + dma-buf export", device)
        if pend:
            err = f"CUDA error pending after alloc/export of region {name!r}: {pend}"
    gathered: List[object] = [None] * world
    dist.all_gather_object(gathered, (bool(not err), bdf), group=cpu_group)
    votes = [bool(g[0]) for g in gathered]  # type: ignore[index]
    if not all(votes):
        _free_parts(cuda, own, fd)
        for f in hold:
            os.close(f)
        holder.close()
        return fail("alloc", err or f"rank(s) {_bad(votes)} could not allocate/export")
    bdfs = [str(g[1]) for g in gathered]  # type: ignore[index]
    binder = _Binder(cuda, holder, bdfs, rank)

    # 2. fd exchange + bind of the named edges this rank sources
    foreign: list = [[] for _ in range(world)]
    peers: dict = {}
    err = ""
    try:
        foreign = bb._exchange_fds(cpu_group, rank, world, [fd])
        for src, dst in edges:
            if src == rank:
                peers[dst] = binder._bind_region(dst, bdfs[dst], foreign[dst][0], f"user:{name}", sizes[dst])
    except Exception as e:      # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    if not err:
        pend = pending_cuda_error(cuda, device)
        probe208(f"region {name}: after the bind (dma-buf attach + BAR1 mmap + cudaHostRegister IoMemory, edges "
                 f"{sorted(peers)})", device)
        if pend:
            err = f"CUDA error pending after the bind (dma-buf attach + BAR1 mmap + cudaHostRegister) of region {name!r}: {pend}"
    votes = _vote(cpu_group, world, not err, f"{name}: bind")
    region = DirectedRegion(name=name, sizes=sizes, edges=edges, rank=rank, device=device, own=own, peers=peers,
                            tensor=None, dmabuf_fd=fd, foreign_fds=foreign, cuda=cuda, holder=holder, binder=binder,
                            hold_fds=list(hold))
    if not all(votes):
        region.close()
        return fail("bind", err or f"rank(s) {_bad(votes)} could not bind a destination region")

    # 3. views + prefault (first use of an aperture area must not happen inside the exchange: Fix A)
    err = ""
    try:
        if sizes[rank] > 0:
            region.tensor = torch.as_tensor(_CudaArrayView(own[0], sizes[rank], keep=region), device=device)
        region.fence_word = torch.zeros(1, dtype=torch.int32, device=device)
        _prefault(region)
    except Exception as e:      # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    if not err:
        pend = pending_cuda_error(cuda, device)
        probe208(f"region {name}: after the views + prefault (first writes through the aperture)", device)
        if pend:
            err = f"CUDA error pending after the prefault of region {name!r}: {pend}"
    votes = _vote(cpu_group, world, not err, f"{name}: prefault")
    if not all(votes):
        region.close()
        return fail("prefault", err or f"rank(s) {_bad(votes)} failed the prefault")

    # 4. byte check per edge: write, vote (= barrier), verify, vote
    err = ""
    try:
        _write_check(region)
    except Exception as e:      # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    if not err:
        pend = pending_cuda_error(cuda, device)
        probe208(f"region {name}: after the byte-check write", device)
        if pend:
            err = f"CUDA error pending after the byte-check write of region {name!r}: {pend}"
    votes = _vote(cpu_group, world, not err, f"{name}: check written")
    if not all(votes):
        region.close()
        return fail("byte_check", err or f"rank(s) {_bad(votes)} could not write the check pattern")
    bad = _verify_check(region)
    if not bad:
        pend = pending_cuda_error(cuda, device)
        probe208(f"region {name}: after the byte-check read", device)
        if pend:
            bad = f"CUDA error pending after the byte-check read of region {name!r}: {pend}"
    votes = _vote(cpu_group, world, not bad, f"{name}: check verified")
    if not all(votes):
        region.close()
        return fail("byte_check", bad or f"rank(s) {_bad(votes)} read a wrong pattern (non-delivery or "
                    "mis-placement through the aperture)")
    if region.tensor is not None:   # the check area becomes the exchange's flag area: back to zero, locally
        region.tensor[: world * USER_REGION_CHECK_SLOT].zero_()
        torch.cuda.current_stream(device).synchronize()
    _vote(cpu_group, world, True, f"{name}: open")
    if sizes[rank] > 0:
        from flliper.srt.distributed.device_communicators import barlink_matrix_transport as ledger

        region.ledger = f"{group}/user:{name}"
        ledger.ledger_credit(device, region.ledger, own[2])
    rep["stage"], rep["reason"] = "ok", ""
    logger.info("barlink-BAR1: directed region %r open on rank %d: own %s MiB, bound edges %s, byte check passed",
                name, rank, sizes[rank] / 2**20, sorted(peers))
    return region


def _own_export(cuda: Any, ordinal: int, size: int) -> Tuple[tuple, int, list]:
    """This rank's own region and the fd it hands the others: ``(own, fd, hold_fds)``.

    An OWNER (``size > 0``) allocates through VMM and exports the region as a dma-buf, as always. A rank that owns NO landing region (``size == 0``) used to allocate a one-granule dummy
    and export THAT, only because the fd exchange needs a uniform count of fds per rank (``barlink_bar1._exchange_fds``: any fd travels in SCM_RIGHTS, the table of a size-0 rank is never
    bound: ``edges`` name only destinations with a nonzero size). That dummy export is not harmless on a card whose driver cannot export dma-bufs: the 580 module of the V100 members answers
    NV_ERR_NOT_SUPPORTED (kernel-v-barlink/nvidia/nv-dmabuf.c:27-32), the collective vote then failed for EVERY rank and the host -> 3080 landing zones were lost with it (formhp-einecode
    13.11., open item 3c). A size-0 rank now takes a placeholder fd (``/dev/null``) and does no CUDA work here at all."""
    if int(size) > 0:
        own = cuda.vmm_alloc(ordinal, int(size))
        cuda.memset_d8(own[0], 0, own[2])
        fd, hold, _route = cuda.dmabuf_fd(own[0], own[1], own[2], ordinal)
        return own, int(fd), list(hold)
    return (0, 0, 0), os.open(os.devnull, os.O_RDONLY), []


def _prefault(region: DirectedRegion) -> None:
    """Zero every bound destination region once through the aperture."""
    import torch

    if os.environ.get("FLLIPER_BARLINK_BAR1_PREFAULT", "1") in ("0", "off", "no", "false"):
        return
    piece = 16 << 20
    stream = torch.cuda.Stream(device=region.device)
    stream.wait_stream(torch.cuda.current_stream(region.device))
    zero = torch.zeros(piece, dtype=torch.uint8, device=region.device)
    for dst, z in region.peers.items():
        n = region.sizes[dst]
        off = 0
        while off < n:
            k = min(piece, n - off)
            region.cuda.memcpy_async(int(z.dev_ptr) + off, int(zero.data_ptr()), k, int(stream.cuda_stream))
            off += k
    stream.synchronize()


def _write_check(region: DirectedRegion) -> None:
    import torch

    keep = []
    stream = torch.cuda.Stream(device=region.device)
    for dst, z in region.peers.items():
        pat = user_region_check_pattern(region.rank, dst, USER_REGION_CHECK_SLOT).to(region.device)
        keep.append(pat)
        region.cuda.memcpy_async(int(z.dev_ptr) + region.rank * USER_REGION_CHECK_SLOT, int(pat.data_ptr()),
                                 USER_REGION_CHECK_SLOT, int(stream.cuda_stream))
    stream.synchronize()


def _verify_check(region: DirectedRegion) -> str:
    import torch

    torch.cuda.current_stream(region.device).synchronize()
    for src, dst in region.edges:
        if dst != region.rank:
            continue
        got = region.tensor[src * USER_REGION_CHECK_SLOT:(src + 1) * USER_REGION_CHECK_SLOT].cpu()
        want = user_region_check_pattern(src, dst, USER_REGION_CHECK_SLOT)
        if not torch.equal(got, want):
            return f"rank {src} -> rank {dst}: {int((got != want).sum())} of {USER_REGION_CHECK_SLOT} bytes differ"
    return ""


def _unbind(binder: Any, peers: dict) -> None:
    for m in peers.values():
        try:
            binder._resolve_region(m)
        except Exception:       # noqa: BLE001 -- teardown must not mask the cause
            pass


def _free_parts(cuda: Any, own: tuple, fd: int, foreign: Optional[list] = None) -> None:
    for items in foreign or ():
        for f in items or ():
            if f is not None and f >= 0 and f != fd:
                try:
                    os.close(f)
                except OSError:
                    pass
    if fd is not None and fd >= 0:
        try:
            os.close(fd)
        except OSError:
            pass
    if own[2] and cuda is not None:
        cuda.vmm_free(*own)


# ---------------------------------------------------------------------------------------------------------------------
# formhp-p2pdirect-1028: ADOPTED regions -- caller-owned VMM allocations (the 3080's expert arena) exported and bound
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class AdoptedRegions:
    """Every owner rank's adopted allocations, bound on the source ranks. ``ptr(owner, i)`` = this (source) rank's device
    pointer of the owner's allocation ``i`` through the owner's BAR1; ``own_tensor(i)`` = this (owner) rank's allocation
    ``i`` as a uint8 CUDA tensor; ``fence(owner)`` = a 4-byte non-posted read on the owner's path. ``close`` unbinds and
    closes the fds -- the owned memory is NEVER freed here (it is the caller's: the arena lives on)."""

    name: str
    rank: int
    device: Any
    sizes: list                     # sizes[r] = [bytes of allocation i of rank r]
    own: list                       # this rank's (dptr, handle, size, check_off)
    peers: dict                     # (owner, i) -> barlink_bar1.Mapping
    cuda: Any = None
    holder: Any = None
    binder: Any = None
    fds: list = field(default_factory=list)       # every fd this rank holds (own exports, received, dummies)
    hold_fds: list = field(default_factory=list)  # /dev/nvidiactl ... of the ioctl export path: outlive the mappings
    fence_word: Any = None
    closed: bool = False
    #: formhp-p2ppeers-1123: the OPTIONAL source ranks that bound every other owner too (``open_adopted_regions(optional_sources=...)``);
    #: [] = none asked for, or one of them could not (``report['peer_reason']``) -- then NONE of them holds such a mapping
    opt_sources: list = field(default_factory=list)
    #: karten-1229: {(owner, i): its export as this process was given it}, mapped here or not; {i: [this owner's export of its allocation, the files its driver's client lives by]}; {(owner, i): a mapping taken down for now}
    given: dict = field(default_factory=dict)
    lent: dict = field(default_factory=dict)
    gone: dict = field(default_factory=dict)

    def ptr(self, owner: int, i: int) -> int:
        z = self.peers.get((int(owner), int(i)))
        if z is None or self.closed:
            from flliper.srt.distributed.device_communicators.barlink_bar1 import Bar1Unavailable

            raise Bar1Unavailable(f"region {self.name!r}: rank {self.rank} has no mapping of allocation {i} of rank {owner}")
        return int(z.dev_ptr)

    def own_tensor(self, i: int):
        import torch

        dptr, _h, size, _c = self.own[int(i)]
        return torch.as_tensor(_CudaArrayView(int(dptr), int(size), keep=self), device=self.device)

    def fence(self, owner: int, stream: Optional[int] = None) -> None:
        import torch

        if stream is None:
            stream = torch.cuda.current_stream(self.device).cuda_stream
        self.cuda.memcpy_async(int(self.fence_word.data_ptr()), self.ptr(owner, 0), 4, stream)

    # -- karten-1229 (formhp_card_leave): an owner's card gives its memory back while the process goes on ----------------------
    def _shut(self, fds: Sequence[int]) -> None:
        """Files of this process, out of its books and closed."""
        for f in fds:
            for book in (self.fds, self.hold_fds):
                if f in book:
                    book.remove(f)
            os.close(int(f))

    def _has(self, o: int, i: int) -> bool:
        from flliper.srt.distributed.device_communicators.barlink_iomap import stands

        m = self.gone.get((o, i))
        return (o, i) in self.peers or (o, i) in self.given or m is not None and (stands(m) or m.holder_handle is not None)

    def pieces(self, owner: int, which: Sequence[int]) -> int:
        """How many of the owner's allocations this process has something of."""
        return sum(self._has(int(owner), i) for i in which)

    def going(self, owner: int, which: Sequence[int]):
        """This process lets go of the owner's allocations ``which``, a generator that yields behind each how many are left, and returns what is still here, in words. Its mapping first, then the attachment that keeps them in the
        owner's BAR1, then the export it was given: whoever has one open, mapped or not, has the owner's driver keep the memory. The addresses stay this process's (``barlink_iomap.vacate``)."""
        from flliper.srt.distributed.device_communicators.barlink_iomap import vacate

        o, left, todo = int(owner), [], [i for i in which if self._has(int(owner), i)]
        for i in todo:
            if (o, i) in self.peers:                         # (from the first step on nobody gets an address of it)
                self.gone[(o, i)] = self.peers.pop((o, i))
        for k, i in enumerate(todo):
            m = self.gone.get((o, i))
            why = vacate(self.cuda, m) if m is not None else ""
            if why:
                left.append(f"piece {i}: {why}")
            else:
                if m is not None and m.holder_handle is not None:
                    self.holder.release(m.holder_handle)
                    m.holder_handle = None
                if (o, i) in self.given:
                    self._shut([self.given.pop((o, i))])
            yield len(todo) - 1 - k
        return left

    def coming(self, owner: int, exports: Mapping[int, Tuple[int, int]]):
        """The owner's new ``exports`` {i: (its process, the file there)} mapped where the ones before lay, a generator like :meth:`going`; a process that had not mapped them has nothing to do. One that would not go is there as it was:
        its owner has not given it back then. Raises, and nothing of them is left."""
        from flliper.srt.distributed.device_communicators import barlink_bar1 as bb
        from flliper.srt.distributed.device_communicators.barlink_iomap import occupy, whole

        o, bdf = int(owner), self.binder.bdfs[int(owner)]
        for i in exports:
            m = self.gone.get((o, i))
            if m is not None and whole(m) and m.holder_handle is not None:
                self.peers[(o, i)] = self.gone.pop((o, i))
        todo = [i for i in exports if (o, i) in self.gone]
        left = [w for i in todo if self._has(o, i) for w in _ended(self.going(o, [i]))]                    # (half gone: all the way, and then anew)
        if left:
            raise bb.Bar1Unavailable("; ".join(left))
        try:
            for k, i in enumerate(todo):
                m, size, fd = self.gone[(o, i)], int(self.sizes[o][i]), fetch_fd(*exports[i])
                self.fds.append(fd)
                self.given[(o, i)] = fd
                m.holder_handle, sg, _n = self.holder.hold(fd, self.binder.bdfs[self.rank])
                window = bb.bar1_window(bdf)
                start, length, _run = bb.bar1_contiguous_prefix(sg, window)
                if length < size:
                    raise bb.Bar1Unavailable(f"allocation {i} of rank {o}: {length} of {size} B lie in one piece in its BAR1")
                res = os.open(f"/sys/bus/pci/devices/{bdf}/resource1_wc", os.O_RDWR | os.O_SYNC)
                try:
                    occupy(self.cuda, m, res, int(start) - int(window.base))
                finally:
                    os.close(res)
                self.peers[(o, i)] = self.gone.pop((o, i))
                yield len(todo) - 1 - k
        except Exception:
            _ended(self.going(o, list(exports)))
            raise

    def withdraw(self, which: Sequence[int]) -> None:
        """The owner's own exports of its allocations ``which``: the last ones open, when every reader has let go."""
        for i in which:
            self._shut(self.lent.pop(i, ()))

    def renew(self, i: int, handle: int, lent: Sequence[int] = ()) -> None:
        """The owner has made its allocation ``i`` anew, at its address; ``lent`` = its export and the files that keep it, if this region is to look after them."""
        dptr, _h, size, c = self.own[i]
        self.own[i] = (dptr, int(handle), size, c)
        if lent:
            self.lent[i] = [int(f) for f in lent]
            self.fds.append(self.lent[i][0])
            self.hold_fds.extend(self.lent[i][1:])

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.fence_word = None
        _unbind(self.binder, self.peers)
        self.peers = {}
        for f in self.fds:
            try:
                os.close(f)
            except OSError:
                pass
        self.fds = []
        if self.holder is not None:
            self.holder.close()
            self.holder = None
        for f in self.hold_fds:
            try:
                os.close(f)
            except OSError:
                pass
        self.hold_fds = []


def _ended(steps: Any) -> Any:
    """What a generator returns, all its steps at once."""
    while True:
        try:
            next(steps)
        except StopIteration as end:
            return end.value


def fetch_fd(pid: int, fd: int) -> int:
    """karten-1229: a copy of file ``fd`` of process ``pid``, in this one (``pidfd_getfd``, Linux 5.6): the fd exchange of the start (``barlink_bar1._exchange_fds``) needs every rank at the same call, a server that runs has none.
    The process needs CAP_SYS_PTRACE for it, as the ranks of one container have. Raises ``OSError``."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)

    def call(number: int, *a: int) -> int:                      # (434 and 438 on every architecture)
        r = int(libc.syscall(ctypes.c_long(number), *(ctypes.c_long(int(x)) for x in a)))
        if r < 0:
            e = ctypes.get_errno()
            raise OSError(e, f"{'pidfd_open' if number == 434 else 'pidfd_getfd'}(process {pid}, file {fd}): {os.strerror(e)}")
        return r

    p = call(434, pid, 0)
    try:
        return call(438, p, fd, 0)
    finally:
        os.close(p)


def open_adopted_regions(cpu_group: Any, device: Any, owned: Sequence[Tuple[int, int, int, int]], *,
                         sources: Sequence[int], name: str = "adopted", group: str = "",
                         report: Optional[dict] = None, optional_sources: Sequence[int] = ()) -> Optional[AdoptedRegions]:
    """COLLECTIVE over ``cpu_group``. ``owned`` = this rank's ``(dptr, handle, size, check_off)`` VMM allocations (the caller
    allocated and FILLED them -- e.g. ``barlink_bar1._Cuda.vmm_alloc``; empty on a non-owner); every rank in ``sources``
    binds every allocation of every other owner through that owner's BAR1. Phases with a group vote after each (the verdict
    is uniform; never raises for a local failure): precondition, export (one dma-buf per allocation), fd exchange (padded to
    a uniform count with /dev/null fds), bind, byte check at ``check_off`` (``world x USER_REGION_CHECK_SLOT`` bytes the
    caller reserved; zeroed again after). No prefault: a zero write through the aperture would wipe the owner's bytes.
    Returns the regions on every rank or None on every rank (``stage`` / ``reason`` in ``report``).

    formhp-p2ppeers-1123:
    ``optional_sources`` = ranks that bind every other owner's allocations TOO, in a phase of its own AFTER
    the mandatory one stands (bind, the same byte check in the same check area, a fence before the owner reads). Its verdict
    is uniform and never the region's: all of them bound and checked -> ``region.opt_sources``; one could not -> every
    optional mapping is unbound again, ``opt_sources == []``, the reason in ``report['peer_reason']`` -- the mandatory
    sources keep what they have."""
    import torch
    import torch.distributed as dist

    from flliper.srt.distributed.device_communicators import barlink_bar1 as bb
    from flliper.srt.distributed.device_communicators.barlink_iomap import TURNS
    from flliper.srt.distributed.device_communicators.barlink_matrix import bdf_of_card

    rep = report if report is not None else {}
    world = dist.get_world_size(cpu_group)
    rank = dist.get_rank(cpu_group)
    srcs = sorted({int(s) for s in sources})

    def fail(stage: str, reason: str):
        rep["stage"], rep["reason"] = stage, reason
        logger.warning("barlink-BAR1: adopted regions %r NOT opened (%s: %s)", name, stage, reason)
        return None

    why = ""
    cuda = holder = None
    try:
        cuda = bb._Cuda()
        holder = bb.Holder()
    except Exception as e:  # noqa: BLE001
        why = f"{type(e).__name__}: {e}"
    if any(int(c) < int(world) * USER_REGION_CHECK_SLOT or int(o) + int(world) * USER_REGION_CHECK_SLOT > int(s)
           for _p, _h, s, o in owned for c in (s - o,)):
        why = why or f"an allocation of rank {rank} has no {world} x {USER_REGION_CHECK_SLOT} B check area at its check_off"
    votes = _vote(cpu_group, world, not why, f"{name}: precondition")
    if not all(votes):
        if holder is not None:
            holder.close()
        return fail("precondition", why or f"rank(s) {_bad(votes)} cannot open it")
    ordinal = device.index if getattr(device, "index", None) is not None else torch.cuda.current_device()
    # 1. identity + export of every owned allocation
    fds: List[int] = []
    hold: List[int] = []
    lent: dict = {}
    err, bdf = "", ""
    try:
        bdf = bdf_of_card(device)
        for dptr, handle, size, _c in owned:
            fd, h, _route = cuda.dmabuf_fd(int(dptr), int(handle), int(size), ordinal)
            lent[len(fds)] = [int(fd), *(int(x) for x in h)]
            fds.append(int(fd))
            hold.extend(int(x) for x in h)
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    if not err:
        pend = pending_cuda_error(cuda, device)
        if pend:
            err = f"CUDA error pending after the export of the adopted allocations: {pend}"
    gathered: List[object] = [None] * world
    dist.all_gather_object(gathered, (not err, bdf, [int(o[2]) for o in owned], [int(o[3]) for o in owned]), group=cpu_group)
    if not all(bool(g[0]) for g in gathered):  # type: ignore[index]
        for f in fds + hold:
            try:
                os.close(f)
            except OSError:
                pass
        holder.close()
        return fail("export", err or f"rank(s) {[r for r, g in enumerate(gathered) if not g[0]]} could not export")
    bdfs = [str(g[1]) for g in gathered]  # type: ignore[index]
    sizes = [list(g[2]) for g in gathered]  # type: ignore[index]
    checks = [list(g[3]) for g in gathered]  # type: ignore[index]
    count = max(len(s) for s in sizes)
    pad = [os.open(os.devnull, os.O_RDONLY) for _ in range(count - len(fds))]
    binder = _Binder(cuda, holder, bdfs, rank)
    region = AdoptedRegions(name=name, rank=rank, device=device, sizes=sizes, own=list(owned), peers={}, cuda=cuda,
                            holder=holder, binder=binder, fds=list(fds) + pad, hold_fds=list(hold), lent=lent)
    # 2. fd exchange (uniform count) + bind on the source ranks
    err = ""
    t0, waited = time.monotonic(), TURNS.waited
    try:
        foreign = bb._exchange_fds(cpu_group, rank, world, list(fds) + pad)
        for o in range(world):
            if o == rank:
                continue
            region.fds.extend(int(f) for f in foreign[o])
            region.given.update({(o, i): int(foreign[o][i]) for i in range(len(sizes[o]))})
            if rank in srcs:
                for i, size in enumerate(sizes[o]):
                    region.peers[(o, i)] = binder._bind_region(o, bdfs[o], foreign[o][i], f"user:{name}:{i}", int(size))
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    if not err:
        pend = pending_cuda_error(cuda, device)
        if pend:
            err = f"CUDA error pending after the bind of the adopted allocations: {pend}"
    if region.peers and time.monotonic() - t0 > 1.0:
        logger.info("barlink-BAR1: adopted regions %r on rank %d: %d mapping(s) took %.1f s, %.1f of them behind another process whose driver is as slow at it (%.2f us a page)", name, rank, len(region.peers),
                    time.monotonic() - t0, TURNS.waited - waited, 1e6 * (TURNS.page_s or 0.0))
    votes = _vote(cpu_group, world, not err, f"{name}: bind")
    if not all(votes):
        region.close()
        return fail("bind", err or f"rank(s) {_bad(votes)} could not bind")
    # 3. byte check in each allocation's check area (the source writes, the owner verifies, the owner zeroes)
    err = ""
    keep = []
    try:
        region.fence_word = torch.zeros(1, dtype=torch.int32, device=device)
        if rank in srcs:
            st = torch.cuda.Stream(device=device)
            for (o, i), z in region.peers.items():
                pat = user_region_check_pattern(rank, o, USER_REGION_CHECK_SLOT).to(device)
                keep.append(pat)
                cuda.memcpy_async(int(z.dev_ptr) + int(checks[o][i]) + rank * USER_REGION_CHECK_SLOT, int(pat.data_ptr()),
                                  USER_REGION_CHECK_SLOT, int(st.cuda_stream))
            st.synchronize()
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    votes = _vote(cpu_group, world, not err, f"{name}: check written")
    if not all(votes):
        region.close()
        return fail("byte_check", err or f"rank(s) {_bad(votes)} could not write the check pattern")
    bad = ""
    try:
        torch.cuda.current_stream(device).synchronize()
        for i, (dptr, _h, size, c) in enumerate(owned):
            t = region.own_tensor(i)
            for s in srcs:
                if s == rank:
                    continue
                got = t[int(c) + s * USER_REGION_CHECK_SLOT:int(c) + (s + 1) * USER_REGION_CHECK_SLOT].cpu()
                want = user_region_check_pattern(s, rank, USER_REGION_CHECK_SLOT)
                if not torch.equal(got, want):
                    bad = (f"allocation {i}: rank {s} -> rank {rank}: {int((got != want).sum())} of "
                           f"{USER_REGION_CHECK_SLOT} bytes differ")
                    break
            t[int(c):int(c) + world * USER_REGION_CHECK_SLOT].zero_()
            if bad:
                break
        torch.cuda.current_stream(device).synchronize()
    except Exception as e:  # noqa: BLE001
        bad = f"{type(e).__name__}: {e}"
    votes = _vote(cpu_group, world, not bad, f"{name}: check verified")
    if not all(votes):
        region.close()
        return fail("byte_check", bad or f"rank(s) {_bad(votes)} read a wrong pattern")
    rep["stage"], rep["reason"] = "ok", ""
    logger.info("barlink-BAR1: adopted regions %r open on rank %d: own %d allocation(s) %.1f MiB, bound %d, byte check passed",
                name, rank, len(owned), sum(int(o[2]) for o in owned) / 2**20, len(region.peers))
    opt = [r for r in sorted({int(x) for x in optional_sources}) if r not in srcs and 0 <= r < world]
    if opt:
        _bind_optional(cpu_group, region, opt, foreign, bdfs, sizes, checks, owned, world, rank, device, name, rep)
    return region


def _bind_optional(cpu_group: Any, region: "AdoptedRegions", opt: List[int], foreign: Any, bdfs: List[str], sizes: List[list],
                   checks: List[list], owned: Sequence[Tuple[int, int, int, int]], world: int, rank: int, device: Any, name: str,
                   rep: dict) -> None:
    """formhp-p2ppeers-1123: the optional sources' phase of :func:`open_adopted_regions` (see there). COLLECTIVE; never raises
    and never closes the region."""
    import torch
    import torch.distributed as dist

    cuda, binder = region.cuda, region.binder
    mine: dict = {}
    err = ""
    if rank in opt:
        try:
            for o in range(world):
                if o == rank:
                    continue
                for i, size in enumerate(sizes[o]):
                    mine[(o, i)] = binder._bind_region(o, bdfs[o], foreign[o][i], f"user:{name}:peer:{i}", int(size))
        except Exception as e:  # noqa: BLE001 -- a local failure is this phase's verdict, never an exception
            err = f"{type(e).__name__}: {e}"
        pend = pending_cuda_error(cuda, device)       # consumed either way: it must not surface in a later allocation
        if pend and not err:
            err = f"CUDA error pending after the optional bind: {pend}"
        if not err:
            try:
                keep = []
                on_card = getattr(device, "type", "cpu") == "cuda"     # a CPU device: the tests' stand-in copies are synchronous
                st = torch.cuda.Stream(device=device) if on_card else None
                sh = int(st.cuda_stream) if st is not None else 0
                for (o, i), z in mine.items():
                    pat = user_region_check_pattern(rank, o, USER_REGION_CHECK_SLOT).to(device)
                    keep.append(pat)
                    cuda.memcpy_async(int(z.dev_ptr) + int(checks[o][i]) + rank * USER_REGION_CHECK_SLOT, int(pat.data_ptr()),
                                      USER_REGION_CHECK_SLOT, sh)
                for o in sorted({o for o, _i in mine}):   # a non-posted read on each owner's path: the patterns have landed
                    cuda.memcpy_async(int(region.fence_word.data_ptr()), int(mine[(o, 0)].dev_ptr), 4, sh)
                if st is not None:
                    st.synchronize()
                del keep
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
    got: List[object] = [None] * world
    dist.all_gather_object(got, str(err), group=cpu_group)
    why = next((f"rank {r}: {g}" for r, g in enumerate(got) if g), "")
    bad = ""
    if not why:
        try:
            if getattr(device, "type", "cpu") == "cuda":
                torch.cuda.current_stream(device).synchronize()
            for i, (_dptr, _h, _size, c) in enumerate(owned):
                t = region.own_tensor(i)
                for s_ in opt:
                    if s_ == rank or bad:
                        continue
                    seen = t[int(c) + s_ * USER_REGION_CHECK_SLOT:int(c) + (s_ + 1) * USER_REGION_CHECK_SLOT].cpu()
                    want = user_region_check_pattern(s_, rank, USER_REGION_CHECK_SLOT)
                    if not torch.equal(seen, want):
                        bad = (f"allocation {i}: rank {s_} -> rank {rank}: {int((seen != want).sum())} of "
                               f"{USER_REGION_CHECK_SLOT} bytes differ")
                t[int(c):int(c) + world * USER_REGION_CHECK_SLOT].zero_()
            if getattr(device, "type", "cpu") == "cuda":
                torch.cuda.current_stream(device).synchronize()
        except Exception as e:  # noqa: BLE001
            bad = f"{type(e).__name__}: {e}"
    got = [None] * world
    dist.all_gather_object(got, str(bad), group=cpu_group)
    why = why or next((f"rank {r}: {g}" for r, g in enumerate(got) if g), "")
    if why:
        _unbind(binder, mine)
        pending_cuda_error(cuda, device)
        rep["peer_reason"] = why
        logger.warning("barlink-BAR1: adopted regions %r: the optional sources %s did NOT bind (%s) -- the mandatory sources keep "
                       "their mappings, no rank holds an optional one", name, opt, why)
        return
    region.peers.update(mine)
    region.opt_sources = list(opt)
    rep["peer_reason"] = ""
    logger.info("barlink-BAR1: adopted regions %r on rank %d: optional sources %s bound every other owner too (%d mapping(s) "
                "here, byte check passed)", name, rank, opt, len(mine))
