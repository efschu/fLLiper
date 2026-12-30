"""formhp-hostmem-1027 FORMHP-HOSTMEM: the Form B host's RAM per minute, split by CAUSE, so a boot names what grows.

formb75 (boot_..._753fd0c404_1026_225716.D.log, PDFLIP-MEM-RANK role=TP0): ``malloc_use_mib`` 970 -> 48734 -> 68940 -> 68848
-> 118001 MiB, swap 0 -> 12128 MiB, d_majflt 26115/min, while
``malloc_free_mib`` stayed <= 618 (no fragmentation), ``pyblocks`` rose only 7994296 -> 8059270 (few Python objects),
``pin_torch_held_mib`` stayed <= 770 (FORMHP-PINCACHE's pinned cache is NOT it) and ``shmem_mib`` stayed ~26 GB. The
same commit's previous boot (``..._225109``) went 8058 -> 93591 MiB in ONE minute; every boot
before 753fd0c40 (``..._da041cf993_1026_223949``, ``..._2ad5834163_1026_222559``, ``..._e25f027265_1026_220312``) stayed
at 3.2-4.6 GB under the same kind of load. Only TP0 grows (TP1/TP2 1447 MiB flat). ``malloc_use`` is ``uordblks +
hblkhd`` in ONE number, so that line cannot tell a few huge buffers from many small ones, and nothing names the owner.

This line splits it, every ``FLLIPER_FORMHP_HOSTMEM_EVERY_S`` (60) s, on a daemon thread of the host rank::

    FORMHP-HOSTMEM up_s=.. rss=.. anon=.. shmem=.. swap=.. threads=.. | heap_use=.. heap_free=.. mmap_chunks=N/..MiB
        arenas_mib=.. | d: heap_use=+.. heap_free=+.. mmap_chunks=+N/+..MiB new_chunk_mib=.. pinned=+.. shmem=+..
        anon_other=+.. regions=+.. | pinned held=.. posts=.. | regions name=rss/size .. | grew=<cause> trim=..

* ``mmap_chunks`` = glibc's mmapped chunks (``hblks`` / ``hblkhd``: every allocation above the mmap threshold, i.e. torch
  CPU tensors and numpy arrays of MBs). ``new_chunk_mib`` = d(hblkhd) / d(hblks): the SIZE of the blocks that came and
  stayed this minute -- the fingerprint of the allocation (2.64 MiB = one ggml expert, 6.57 MiB = one Marlin payload,
  168 MiB = a [16384, 2560] fp32 chunk, ...).
* ``heap_use`` / ``heap_free`` = the arenas (``uordblks`` / ``fordblks``): small and medium allocations in use / free
  chunks glibc keeps (fragmentation, many threads' arenas). ``trim`` = ``malloc_trim(0)`` ran because heap_free was above
  ``FLLIPER_FORMHP_HOSTMEM_TRIM_GIB`` (1): what it gave back -- and each trim feeds the FEATURE-EFFECT window line
  ``name=glibc_heap_trim`` (RSS before/after, given back, trim_ms; hostram audit 1103 glibc row).
* ``pinned`` = torch's pinned-host cache (``allocated_bytes.current``, FORMHP-PINCACHE's key); ``posts`` = the planned
  pinned host posts.
* ``regions`` = named host mappings their owners registered (:func:`register_region`: the KV elastic RESERVE rows, the CPU
  tier arenas) with their resident bytes (``mincore``; ``/proc/self/smaps`` as the fallback); ``anon_other`` = the anon
  growth neither malloc nor a region explains.
* ``grew=`` names the biggest of these terms when the process grew by more than ``FLLIPER_FORMHP_HOSTMEM_NAME_MIB`` (256)
  in the interval -- resident + swapped, or malloc in use (big blocks count there before they are touched: formb75 grew
  malloc +49 GB against +29.5 GB anon + swap); ``shrank:-X`` when it gave memory back, ``flat``
  otherwise. heap_free counts what a malloc_trim of the same sample gave back as not resident.
* CENSUS (``FORMHP-HOSTMEM census``), ON REQUEST ONLY (``FLLIPER_FORMHP_HOSTMEM_CENSUS_GIB=4``; 0 = none, the default): ``gc.get_objects()``
  from a second thread can end the scheduler (``mem_rank.CENSUS_ENV`` says how). When malloc in use grew by that many GiB since the last
  census (at most once per ``FLLIPER_FORMHP_HOSTMEM_CENSUS_EVERY_S``, 60 s -- formhp-hostram2-1027, was 600: formb94's
  +20 GiB minute came 3 min after the first census and went unnamed; a census costs ~6 ms of GIL), the torch CPU tensors alive in the process
  are counted by storage (views deduplicated), grouped by (dtype, shape, pinned), the five biggest groups named, and for
  the biggest one the owner chain of one sample (who holds it: class / attribute). It holds the GIL for ``cost_ms``; numpy
  arrays and bytes are not gc-tracked, so ``torch_cpu_mib`` against the malloc growth says whether torch tensors explain it.

HARD PROPERTIES: reads only (``/proc/self``, ``mallinfo2``, torch's stats); decides nothing a rank's behaviour depends on
(``malloc_trim`` returns FREE pages only); never raises (a failed reader prints -1); default ON,
``FLLIPER_FORMHP_HOSTMEM=0`` switches it off. Host RAM is never a refusal reason: nothing here refuses.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import os
import sys
import threading
import time
import weakref
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-HOSTMEM"
MIB = 1 << 20
GIB = 1 << 30

#: last trim's figures (given_back / rss before+after / trim_ms / heap_free), one shared record per process; the
#: FEATURE-EFFECT verdict reads it
_FE_LAST: Dict[str, float] = {}


def _fe_verdict(feat, win_s: float):
    """The window's verdict for ``glibc_heap_trim`` from the last trim (see :meth:`HostMemSampler._effect`)."""
    gb = _FE_LAST.get("given", 0.0)
    extra = (f"last_rss_before_mib={_FE_LAST.get('rss_b', -1):.0f} last_rss_after_mib={_FE_LAST.get('rss_a', -1):.0f} "
             f"last_trim_ms={_FE_LAST.get('ms', -1.0):.1f} last_heap_free_mib={_FE_LAST.get('hf', -1):.0f}")
    if _FE_LAST.get("no_trim_sym", 0):
        return "NO_EFFECT", "malloc_trim symbol missing nothing to hand back", extra
    if gb > 0:
        return "OK", f"trim gave back {gb:.0f} MiB rss", extra
    return "NO_EFFECT", "trim ran but rss did not drop", extra


# ----------------------------------------------------------------------------------------------------------------------
# readers (each one returns None / -1 on failure, never raises)
# ----------------------------------------------------------------------------------------------------------------------
class _Mallinfo2(ctypes.Structure):
    _fields_ = [(n, ctypes.c_size_t) for n in (
        "arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")]


_LIBC: Any = False  # False = not looked up, None = unavailable


def _libc() -> Any:
    global _LIBC
    if _LIBC is False:
        try:
            lib = ctypes.CDLL(None)
            fn = getattr(lib, "mallinfo2", None)
            if fn is not None:
                fn.restype = _Mallinfo2
                fn.argtypes = []
            tr = getattr(lib, "malloc_trim", None)
            if tr is not None:
                tr.restype = ctypes.c_int
                tr.argtypes = [ctypes.c_size_t]
            _LIBC = lib if (fn is not None) else None
        except Exception:  # noqa: BLE001 -- no glibc: the malloc terms print -1
            _LIBC = None
    return _LIBC


def read_mallinfo() -> Optional[Dict[str, int]]:
    """glibc ``mallinfo2`` as a dict (heap_use = uordblks, heap_free = fordblks, mmap_n = hblks, mmap_bytes = hblkhd,
    arena = bytes the arenas hold from the OS, keep = keepcost), or None."""
    lib = _libc()
    if lib is None:
        return None
    try:
        mi = lib.mallinfo2()
        return {"heap_use": int(mi.uordblks), "heap_free": int(mi.fordblks), "mmap_n": int(mi.hblks),
                "mmap_bytes": int(mi.hblkhd), "arena": int(mi.arena), "keep": int(mi.keepcost)}
    except Exception:  # noqa: BLE001
        return None


def malloc_trim() -> bool:
    lib = _libc()
    tr = getattr(lib, "malloc_trim", None) if lib is not None else None
    if tr is None:
        return False
    try:
        return bool(tr(0))
    except Exception:  # noqa: BLE001
        return False


def read_status(path: str = "/proc/self/status") -> Dict[str, int]:
    """RssAnon / RssShmem / RssFile / VmSwap / VmRSS in bytes, Threads as a count (absent keys missing)."""
    out: Dict[str, int] = {}
    keys = {"VmRSS": "rss", "RssAnon": "anon", "RssShmem": "shmem", "RssFile": "file", "VmSwap": "swap"}
    try:
        with open(path, "r") as f:
            for line in f:
                k, _, v = line.partition(":")
                if k in keys:
                    out[keys[k]] = int(v.split()[0]) * 1024
                elif k == "Threads":
                    out["threads"] = int(v.split()[0])
    except Exception:  # noqa: BLE001
        pass
    return out


def read_pinned() -> Tuple[int, int]:
    """(torch pinned-host held bytes, planned pinned posts bytes); -1 when unknown. Never imports torch."""
    held = -1
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                held = int(torch.cuda.memory.host_memory_stats().get("allocated_bytes.current", -1))
        except Exception:  # noqa: BLE001
            held = -1
    posts = -1
    mod = sys.modules.get("flliper.srt.mem_cache.pinned_host_budget")
    if mod is not None:
        try:
            posts = sum(int(getattr(p, "nbytes", 0)) for p in list(getattr(mod, "_registered", {}).values()))
        except Exception:  # noqa: BLE001
            posts = -1
    return held, posts


# ----------------------------------------------------------------------------------------------------------------------
# named regions (owners register their big host mappings: the RESERVE rows, the CPU tier arenas)
# ----------------------------------------------------------------------------------------------------------------------
_REGIONS: Dict[str, List[Tuple[int, int]]] = {}
_REG_LOCK = threading.Lock()


def _addr_of(obj: Any) -> int:
    if isinstance(obj, int):
        return int(obj)
    dp = getattr(obj, "data_ptr", None)
    if callable(dp):
        return int(dp())
    # an mmap / bytearray / any writable buffer: its address through ctypes (keeps no reference)
    buf = (ctypes.c_char * 1).from_buffer(obj)
    return ctypes.addressof(buf)


def register_region(name: str, obj: Any, nbytes: int) -> bool:
    """Name a host mapping ``[addr, addr + nbytes)`` (``obj``: an address, a tensor or a writable buffer such as an mmap).
    The line then reports its resident bytes under ``name``. Never raises; False = not registered."""
    try:
        a = _addr_of(obj)
        n = int(nbytes)
        if a <= 0 or n <= 0:
            return False
        with _REG_LOCK:
            _REGIONS.setdefault(str(name), []).append((a, a + n))
        return True
    except Exception:  # noqa: BLE001
        return False


def replace_regions(name: str, obj: Any, nbytes: int) -> bool:
    """formhp-hostram-1027: ``name`` now means ONLY ``[addr, addr + nbytes)`` -- the owner moved its bytes (formb91: the
    CPU tier's private store mappings were closed by the relocation into the shared memfd, and ``cpu_arena=7924/13232``
    kept reading the dead ranges by mincore while smaps showed the memfd 12.92 GiB resident). Never raises."""
    try:
        a = _addr_of(obj)
        n = int(nbytes)
        if a <= 0 or n <= 0:
            return False
        with _REG_LOCK:
            _REGIONS[str(name)] = [(a, a + n)]
        return True
    except Exception:  # noqa: BLE001
        return False


def clear_regions() -> None:
    with _REG_LOCK:
        _REGIONS.clear()


_PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def read_regions_mincore() -> Optional[Dict[str, Tuple[int, int]]]:
    """name -> (resident bytes, registered bytes) by ``mincore(2)`` over each registered range: cost grows with the
    regions' size (one byte per page, the syscall releases the GIL), NOT with the process's mapping count -- a leak of
    tens of thousands of mmapped chunks would make a full ``/proc/self/smaps`` parse a per-minute GIL stall. Swapped
    pages count as not resident. None when mincore is unavailable."""
    lib = _libc()
    fn = getattr(lib, "mincore", None) if lib is not None else None
    if fn is None:
        return None
    try:
        import numpy as np
    except Exception:  # noqa: BLE001
        return None
    fn.restype = ctypes.c_int
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    with _REG_LOCK:
        regs = [(nm, a, b) for nm, rs in _REGIONS.items() for a, b in rs]
    out: Dict[str, List[int]] = {}
    for nm, a, b in regs:
        a0 = a - (a % _PAGE)
        n = (b - a0 + _PAGE - 1) // _PAGE
        vec = np.zeros(n, dtype=np.uint8)
        if fn(ctypes.c_void_p(a0), ctypes.c_size_t(n * _PAGE), vec.ctypes.data_as(ctypes.c_void_p)) != 0:
            return None  # an unmapped range (owner released it): the smaps reader attributes what is still there
        acc = out.setdefault(nm, [0, 0])
        acc[0] += int(np.count_nonzero(vec & 1)) * _PAGE
        acc[1] += b - a
    return {nm: (v[0], v[1]) for nm, v in out.items()}


def read_regions(path: str = "/proc/self/smaps") -> Dict[str, Tuple[int, int]]:
    """``mincore`` first (:func:`read_regions_mincore`); the smaps walk below only when that is unavailable."""
    got = read_regions_mincore()
    if got is not None:
        return got
    return read_regions_smaps(path)


def read_regions_smaps(path: str = "/proc/self/smaps") -> Dict[str, Tuple[int, int]]:
    """name -> (resident + swapped bytes, registered bytes) from ``/proc/self/smaps``, attributing each VMA's Rss + Swap to
    the registered ranges it overlaps (proportionally: a merged VMA may hold a region and its neighbour)."""
    with _REG_LOCK:
        regs = [(nm, a, b) for nm, rs in _REGIONS.items() for a, b in rs]
    if not regs:
        return {}
    size_of = {nm: sum(b - a for a, b in rs) for nm, rs in _REGIONS.items()}
    got: Dict[str, float] = {nm: 0.0 for nm, _a, _b in regs}
    try:
        with open(path, "r") as f:
            lo = hi = 0
            rss = swap = 0
            have = False

            def flush():
                if not have or hi <= lo:
                    return
                span = float(hi - lo)
                for nm, a, b in regs:
                    ov = min(hi, b) - max(lo, a)
                    if ov > 0:
                        got[nm] += (rss + swap) * (ov / span)

            for line in f:
                c = line[0]
                if ("0" <= c <= "9") or ("a" <= c <= "f"):
                    head = line.split(None, 1)[0]
                    if "-" in head and ":" not in head:
                        flush()
                        s, e = head.split("-")
                        lo, hi = int(s, 16), int(e, 16)
                        rss = swap = 0
                        have = True
                        continue
                if line.startswith("Rss:"):
                    rss = int(line.split()[1]) * 1024
                elif line.startswith("Swap:"):
                    swap = int(line.split()[1]) * 1024
            flush()
    except Exception:  # noqa: BLE001
        return {nm: (-1, size_of.get(nm, 0)) for nm in got}
    return {nm: (int(v), int(size_of.get(nm, 0))) for nm, v in got.items()}


# ----------------------------------------------------------------------------------------------------------------------
# the census of torch CPU tensors (on growth only; holds the GIL)
# ----------------------------------------------------------------------------------------------------------------------
def _owner_chain(obj: Any, depth: int = 2, width: int = 3) -> str:
    """Who holds ``obj``: up to ``width`` referrers per level, ``depth`` levels, as type names (a dict that is an instance's
    attribute dict is named ``Class.attr``). Expensive (each level is a full heap scan): one sample only."""
    seen = {id(obj)}
    frontier = [obj]
    parts: List[str] = []
    for _lvl in range(depth):
        nxt: List[Any] = []
        names: List[str] = []
        for o in frontier:
            for r in gc.get_referrers(o):
                if id(r) in seen or r is frontier or r is nxt or type(r).__name__ == "frame":
                    continue
                seen.add(id(r))
                nm = type(r).__name__
                if isinstance(r, dict):
                    key = None
                    for k_, v_ in list(r.items()):  # a loop, not a genexp: a genexp would capture o in a cell (a fake owner)
                        if v_ is o:
                            key = k_
                            break
                    nm = f"dict[{key!r}]" if key is not None else f"dict(len={len(r)})"
                elif isinstance(r, (list, tuple)):
                    nm = f"{nm}(len={len(r)})"
                else:
                    mod = getattr(type(r), "__module__", "")
                    nm = f"{mod.rsplit('.', 1)[-1]}.{type(r).__qualname__}" if mod else nm
                names.append(nm)
                nxt.append(r)
                if len(names) >= width:
                    break
            if len(names) >= width:
                break
        if not names:
            break
        parts.append(" | ".join(names))
        frontier = nxt
    return " <- ".join(parts) if parts else "-"


def torch_cpu_census(top: int = 5, min_bytes: int = 1 << 20, owner: bool = True) -> Optional[Dict[str, Any]]:
    """Live torch CPU tensors (storage-deduplicated) grouped by (dtype, shape, pinned): total bytes, the ``top`` biggest
    groups, and the owner chain of one sample of the biggest. None when torch is not loaded."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    t0 = time.perf_counter()
    groups: Dict[Tuple[str, Tuple[int, ...], bool], List[Any]] = {}
    seen_storage = set()
    owned: List[Tuple[int, int, str]] = []
    total = 0
    n = 0
    tt = torch.Tensor
    for o in gc.get_objects():
        ty = type(o)  # not isinstance: a lazy proxy's __class__ property may warn or import
        if ty is not tt and not issubclass(ty, tt):
            continue
        try:
            if o.device.type != "cpu":
                continue
            st = o.untyped_storage()
            key_s = int(st.data_ptr())
            nb = int(st.nbytes())
            if nb < min_bytes or key_s in seen_storage or key_s == 0:
                continue
            seen_storage.add(key_s)
            pinned = bool(o.is_pinned())
            g = groups.setdefault((str(o.dtype).replace("torch.", ""), tuple(int(x) for x in o.shape), pinned), [0, 0, None])
            if nb >= (64 << 20):  # formhp-hostram2-1027: big storages, matched to the anonymous blocks (big_anon_maps)
                owned.append((key_s, nb, f"{str(o.dtype).replace('torch.', '')}{list(o.shape)}"))
            g[0] += 1
            g[1] += nb
            if g[2] is None:
                try:  # a weak reference: the census' own tables must not show up as the sample's owner
                    g[2] = weakref.ref(o)
                except TypeError:
                    g[2] = None
            total += nb
            n += 1
        except Exception:  # noqa: BLE001 -- a tensor that cannot say its storage is skipped
            continue
    o = None  # the loop variable must not keep the last tensor alive / referenced
    ranked = sorted(groups.items(), key=lambda kv: -kv[1][1])[:top]
    chain = "-"
    if owner and ranked:
        ref = ranked[0][1][2]
        sample = ref() if ref is not None else None
        if sample is not None:
            try:
                chain = _owner_chain(sample)
            except Exception as exc:  # noqa: BLE001
                chain = f"owner scan failed: {type(exc).__name__}"
            del sample
    out = {
        "n": n, "bytes": total,
        "top": [(f"{k[0]}{list(k[1])}{'/pinned' if k[2] else ''}", v[0], v[1]) for k, v in ranked],
        "owner": chain, "cost_ms": (time.perf_counter() - t0) * 1e3, "owned": owned,
    }
    for _k, v in ranked:
        v[2] = None
    return out


def _resident_bytes(lo: int, size: int) -> int:
    """Resident bytes of ``[lo, lo + size)`` by ``mincore(2)`` (swapped / never touched = not resident); -1 on failure."""
    lib = _libc()
    fn = getattr(lib, "mincore", None) if lib is not None else None
    if fn is None:
        return -1
    try:
        import numpy as np

        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        n = (size + _PAGE - 1) // _PAGE
        vec = np.zeros(n, dtype=np.uint8)
        if fn(ctypes.c_void_p(lo), ctypes.c_size_t(n * _PAGE), vec.ctypes.data_as(ctypes.c_void_p)) != 0:
            return -1
        return int(np.count_nonzero(vec & 1)) * _PAGE
    except Exception:  # noqa: BLE001
        return -1


def big_anon_maps(min_bytes: int = 256 << 20, path: str = "/proc/self/maps", top: int = 8,
                  owned: Optional[Sequence[Tuple[int, int, str]]] = None, resident: bool = True) -> Optional[Dict[str, Any]]:
    """formhp-hostram2-1027: the process's big ANONYMOUS mappings (no backing path: glibc's mmapped chunks, our own
    ``mmap(-1)`` reserves, C/C++ heaps above the mmap threshold) of at least ``min_bytes``, minus the registered regions.
    formb94 (5e3fb5873) grew glibc's mmapped chunks 6544 -> 33168 MiB (+2 blocks averaging 10240 MiB,
    then +6144 MiB at an unchanged block count) while the census' gc-visible torch CPU tensors were 406 MiB: the census cannot
    see numpy arrays, C/C++ vectors or storages held from C++. This lists the blocks themselves -- size and, when a torch CPU
    storage starts inside one (``owned``: (addr, nbytes, label) from the tensor census), that label; ``owner=?`` = not a
    gc-visible torch tensor (numpy / C / C++). Adjacent anonymous VMAs with the same flags may be merged by the kernel: a
    printed size can be two blocks; numpy's big arrays are split by its MADV_HUGEPAGE into a small head VMA and the block (an
    owner pointer up to 2 MiB before a block names it). ``resident``: each listed block's resident bytes (``mincore``) --
    the CUDA driver's rw VA reservation is a big anonymous VMA with ~0 resident. Never raises (None on failure)."""
    try:
        with _REG_LOCK:
            regs = [(a, b) for rs in _REGIONS.values() for a, b in rs]
        out: List[Tuple[int, int, str]] = []
        n_big = 0
        total = 0
        with open(path, "r") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 6:
                    continue  # a named mapping (file, [heap], [stack], /dev/zero, memfd): not an anonymous block
                lo_s, _, hi_s = parts[0].partition("-")
                lo, hi = int(lo_s, 16), int(hi_s, 16)
                if hi - lo < min_bytes:
                    continue
                if any(min(hi, b) - max(lo, a) > 0 for a, b in regs):
                    continue  # a registered region (kv_reserve, cpu_arena): named on the main line already
                lab = "?"
                for a, nb, label in (owned or ()):
                    if lo - (2 << 20) <= a < hi:
                        lab = label
                        break
                out.append((lo, hi - lo, lab))
                n_big += 1
                total += hi - lo
        out.sort(key=lambda t: -t[1])
        spans = out[:top]
        res = [(_resident_bytes(lo, sz) if resident else -1) for lo, sz, _lab in spans]
        return {"n": n_big, "bytes": total, "top": [(sz, lab) for _lo, sz, lab in spans], "spans": spans, "resident": res}
    except Exception:  # noqa: BLE001
        return None


# ----------------------------------------------------------------------------------------------------------------------
# the sampler
# ----------------------------------------------------------------------------------------------------------------------
def _env(name: str, default: float) -> float:
    try:
        from flliper.srt.environ import envs

        return float(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- env layer not up: the process env, then the default
        try:
            return float(os.environ.get(name, default))
        except Exception:  # noqa: BLE001
            return float(default)


def enabled() -> bool:
    return _env("FLLIPER_FORMHP_HOSTMEM", 1.0) != 0.0


def _heap_walk_swap_mib() -> str:
    try:
        from flliper.srt.pdflip.mem_rank import HEAP_WALK_SWAP_MIB

        return f"{HEAP_WALK_SWAP_MIB:.0f}"
    except Exception:  # noqa: BLE001
        return "?"


def _mib(b: Optional[float]) -> str:
    return "-1" if b is None or b < 0 else f"{b / MIB:.0f}"


def _dmib(b: Optional[float]) -> str:
    return "?" if b is None else f"{b / MIB:+.0f}"


class HostMemSampler:
    """One sample per call of :meth:`sample`; the line and the census decision. Readers are injectable for the tests."""

    def __init__(self, *, mallinfo: Callable[[], Optional[Dict[str, int]]] = read_mallinfo,
                 status: Callable[[], Dict[str, int]] = read_status,
                 pinned: Callable[[], Tuple[int, int]] = read_pinned,
                 regions: Callable[[], Dict[str, Tuple[int, int]]] = read_regions,
                 census: Callable[[], Optional[Dict[str, Any]]] = torch_cpu_census,
                 maps: Callable[..., Optional[Dict[str, Any]]] = big_anon_maps,
                 trim: Callable[[], bool] = malloc_trim,
                 clock: Callable[[], float] = time.monotonic,
                 trim_bytes: Optional[int] = None, name_bytes: Optional[int] = None,
                 census_bytes: Optional[int] = None, census_every_s: Optional[float] = None,
                 role: str = "host"):
        self.mallinfo, self.status, self.pinned, self.regions = mallinfo, status, pinned, regions
        self.census, self.trim, self.clock = census, trim, clock
        self.maps = maps
        self.trim_bytes = int(_env("FLLIPER_FORMHP_HOSTMEM_TRIM_GIB", 1.0) * GIB) if trim_bytes is None else int(trim_bytes)
        self.name_bytes = int(_env("FLLIPER_FORMHP_HOSTMEM_NAME_MIB", 256.0) * MIB) if name_bytes is None else int(name_bytes)
        self.census_bytes = int(_env("FLLIPER_FORMHP_HOSTMEM_CENSUS_GIB", 0.0) * GIB) if census_bytes is None \
            else int(census_bytes)
        self.census_every_s = _env("FLLIPER_FORMHP_HOSTMEM_CENSUS_EVERY_S", 60.0) if census_every_s is None \
            else float(census_every_s)
        self.role = role
        self.t0 = float(clock())
        self.prev: Optional[Dict[str, Any]] = None
        self.census_base: Optional[int] = None   # malloc in use at the last census (or at the first sample)
        self.census_at = -1e18
        self.trims = 0
        self.trimmed = 0
        self.last_line = ""
        self.last_census_line = ""
        self.samples = 0

    def _read(self) -> Dict[str, Any]:
        st = self.status() or {}
        mi = self.mallinfo()
        held, posts = self.pinned()
        regs = self.regions() or {}
        return {"st": st, "mi": mi, "held": held, "posts": posts, "regs": regs}

    @staticmethod
    def _malloc_in_use(mi: Optional[Dict[str, int]]) -> Optional[int]:
        return None if mi is None else int(mi["heap_use"]) + int(mi["mmap_bytes"])

    def _effect(self, ok: bool, given_mib: float, rss_b: float, rss_a: float, trim_ms: float, hf_mib: float) -> None:
        """FEATURE-EFFECT ``glibc_heap_trim`` (hostram audit 1103 row 'rank_processes': TP0 held ~3.2 GiB of free chunks
        in glibc's arenas; the periodic trim hands back what is fully free, the rest stays as arena fragmentation).
        One observe per trim; the window line carries RSS before/after and trim_ms (review 1104 follow-up). The trim
        itself runs on this module's daemon thread -- never on the scheduler thread (the IdleCensus trim covers the
        idle side from pdflip/idle_census.py). The last-trim values live in the module dict ``_FE_LAST`` (one shared
        record per process; the feature is registered once and its verdict reads that dict)."""
        try:
            from flliper.srt import feature_effect as fe

            _FE_LAST.update({"given": float(given_mib), "rss_b": float(rss_b), "rss_a": float(rss_a),
                             "ms": float(trim_ms), "hf": float(hf_mib), "no_trim_sym": 0 if ok else 1})
            fe.register("glibc_heap_trim", metric="given_back_mib_per_trim", target=1.0, physics=None,
                        cost="malloc_trim under the glibc arena lock on the HOSTMEM daemon thread "
                             "(boot 1104_062551: trim_ms 70 with cost_ms 70/min, first sample 690)",
                        lower_is_better=False,
                        physics_src="fully-free heap pages only; fragmented chunks stay in the arenas",
                        verdict_fn=_fe_verdict)
            fe.observe("glibc_heap_trim", float(given_mib))
            fe.set_active("glibc_heap_trim", self.trims)
        except Exception:  # noqa: BLE001 -- an instrument never breaks its sampler
            pass

    def sample(self) -> str:
        t_read = time.perf_counter()
        cur = self._read()
        mi = cur["mi"]
        trim_note = "-"
        trim_got = 0
        if mi is not None and self.trim_bytes > 0 and mi["heap_free"] >= self.trim_bytes:
            before = mi["heap_free"]
            rss_b = int(cur["st"].get("rss", -1))
            t_trim0 = time.perf_counter()
            ok = self.trim()
            trim_ms = (time.perf_counter() - t_trim0) * 1e3
            after_mi = self.mallinfo()
            if after_mi is not None:
                cur["mi"] = mi = after_mi
            st_after = self.status() or {}
            self.trims += 1
            rss_a = int(st_after.get("rss", rss_b))
            got = max(0, rss_b - rss_a) if rss_b >= 0 and rss_a >= 0 else 0
            self.trimmed += got
            trim_got = got
            trim_note = (f"malloc_trim({'ok' if ok else 'nothing'}) heap_free {_mib(before)}->{_mib(mi['heap_free'])} "
                         f"rss -{got / MIB:.0f}MiB n={self.trims}")
            if st_after:
                cur["st"] = st_after
            self._effect(ok, got / MIB, rss_b / MIB, rss_a / MIB, trim_ms, mi["heap_free"] / MIB)
        st = cur["st"]
        up = float(self.clock()) - self.t0
        parts = [f"{MARK} role={self.role} up_s={up:.0f} rss={_mib(st.get('rss'))} anon={_mib(st.get('anon'))} "
                 f"shmem={_mib(st.get('shmem'))} swap={_mib(st.get('swap'))} threads={st.get('threads', -1)}"]
        if mi is not None:
            parts.append(f"| heap_use={_mib(mi['heap_use'])} heap_free={_mib(mi['heap_free'])} "
                         f"mmap_chunks={mi['mmap_n']}/{_mib(mi['mmap_bytes'])}MiB arenas_mib={_mib(mi['arena'])}")
        else:
            parts.append("| malloc=-1 (no mallinfo2)")
        grew = "flat"
        p = self.prev
        if p is not None:
            pm = p["mi"]
            d: Dict[str, Optional[float]] = {}
            d["heap_use"] = (mi["heap_use"] - pm["heap_use"]) if (mi and pm) else None
            d["heap_free"] = (mi["heap_free"] - pm["heap_free"]) if (mi and pm) else None
            d_n = (mi["mmap_n"] - pm["mmap_n"]) if (mi and pm) else None
            d["mmap"] = (mi["mmap_bytes"] - pm["mmap_bytes"]) if (mi and pm) else None
            d["pinned"] = (cur["held"] - p["held"]) if (cur["held"] >= 0 and p["held"] >= 0) else None
            d["shmem"] = (st.get("shmem", 0) - p["st"].get("shmem", 0)) if ("shmem" in st and "shmem" in p["st"]) else None
            reg_now = sum(v[0] for v in cur["regs"].values() if v[0] >= 0)
            reg_prev = sum(v[0] for v in p["regs"].values() if v[0] >= 0)
            d["regions"] = float(reg_now - reg_prev)
            anon_d = (st.get("anon", 0) + st.get("swap", 0)) - (p["st"].get("anon", 0) + p["st"].get("swap", 0)) \
                if ("anon" in st and "anon" in p["st"]) else None
            # free chunks a malloc_trim of THIS sample handed back stay counted by mallinfo but are no longer resident
            free_res = None if d["heap_free"] is None else d["heap_free"] - trim_got
            malloc_d = None if (d["heap_use"] is None or d["mmap"] is None) else d["heap_use"] + free_res + d["mmap"]
            d["anon_other"] = None if (anon_d is None or malloc_d is None) else anon_d - malloc_d - d["regions"]
            new_chunk = (d["mmap"] / d_n) if (d_n and d["mmap"] is not None and d_n > 0 and d["mmap"] > 0) else None
            parts.append(
                f"| d: heap_use={_dmib(d['heap_use'])} heap_free={_dmib(d['heap_free'])} "
                f"mmap_chunks={'?' if d_n is None else f'{d_n:+d}'}/{_dmib(d['mmap'])}MiB "
                f"new_chunk_mib={'-' if new_chunk is None else f'{new_chunk / MIB:.2f}'} pinned={_dmib(d['pinned'])} "
                f"shmem={_dmib(d['shmem'])} anon_other={_dmib(d['anon_other'])} regions={_dmib(d['regions'])}")
            total_d = None
            if "rss" in st and "rss" in p["st"]:
                total_d = (st["rss"] + st.get("swap", 0)) - (p["st"]["rss"] + p["st"].get("swap", 0))
            cand = {"mmap_chunks": d["mmap"], "heap_use": d["heap_use"], "heap_free(arenas)": free_res,
                    "pinned_cache": d["pinned"], "shmem": d["shmem"], "regions": d["regions"], "anon_other": d["anon_other"]}
            best = max(((k, v) for k, v in cand.items() if v is not None), key=lambda kv: kv[1], default=None)
            in_use_d = None if (d["heap_use"] is None or d["mmap"] is None) else d["heap_use"] + d["mmap"]
            # a cause is named only when the process GREW (resident + swapped, or malloc in use -- untouched big blocks
            # count there before they are touched); a minute that gave memory back is 'shrank', never a growth verdict
            grew_any = (total_d is not None and total_d >= self.name_bytes) or \
                (in_use_d is not None and in_use_d >= self.name_bytes)
            if grew_any and best is not None and best[1] >= self.name_bytes:
                grew = f"{best[0]}:{best[1] / MIB:+.0f}MiB"
            elif total_d is not None and total_d <= -self.name_bytes:
                grew = f"shrank:{total_d / MIB:+.0f}MiB"
        parts.append(f"| pinned held={_mib(cur['held'])} posts={_mib(cur['posts'])}")
        if cur["regs"]:
            parts.append("| regions " + " ".join(f"{nm}={_mib(v[0])}/{_mib(v[1])}" for nm, v in sorted(cur["regs"].items())))
        parts.append(f"| grew={grew} trim={trim_note} cost_ms={(time.perf_counter() - t_read) * 1e3:.1f}")
        line = " ".join(parts)
        self.last_line = line
        self.samples += 1
        self.prev = cur
        logger.info("%s", line)
        self._maybe_census(mi, st.get("swap"))
        return line

    def _maybe_census(self, mi: Optional[Dict[str, int]], swap_bytes: Optional[int] = None) -> None:
        now_use = self._malloc_in_use(mi)
        if now_use is None or self.census_bytes <= 0:
            return
        if self.census_base is None:
            self.census_base = now_use
            return
        now = float(self.clock())
        if now_use - self.census_base < self.census_bytes or now - self.census_at < self.census_every_s:
            return
        try:
            from flliper.srt.pdflip.mem_rank import heap_walk_skip

            skip = heap_walk_skip(None if swap_bytes is None else int(swap_bytes) // 1024)
        except Exception:  # noqa: BLE001 -- no gate: the census as before
            skip = None
        if skip is not None:
            # formhp-memrank-1028: the census walks gc.get_objects() (every tracked object) under the GIL -- with the heap in
            # swap a page-in per object while the scheduler thread stands still (the PDFLIP-MEM-RANK pyblocks class);
            # it waits for a resident heap, its baseline stays (the growth is counted at the next allowed census)
            self.census_skips = getattr(self, "census_skips", 0) + 1
            if self.census_skips == 1 or self.census_skips % 60 == 0:
                logger.info("%s census skipped (%s MiB in swap > %s MiB: a gc.get_objects walk would page the heap in "
                            "under the GIL); skips=%d", MARK, skip.split(":")[-1], _heap_walk_swap_mib(), self.census_skips)
            return
        grown = now_use - self.census_base
        self.census_base = now_use
        self.census_at = now
        try:
            c = self.census()
        except Exception as exc:  # noqa: BLE001 -- an instrument never takes the rank down
            logger.warning("%s census failed: %s: %s", MARK, type(exc).__name__, exc)
            return
        if c is None:
            line = f"{MARK} census malloc_in_use=+{grown / MIB:.0f}MiB since the last census: torch not loaded"
        else:
            tops = " ".join(f"{nm}:{cnt}x/{b / MIB:.0f}MiB" for nm, cnt, b in c["top"]) or "-"
            share = (c["bytes"] / now_use) if now_use > 0 else 0.0
            line = (f"{MARK} census malloc_in_use={now_use / MIB:.0f}MiB (+{grown / MIB:.0f} since the last census) "
                    f"torch_cpu_tensors={c['n']} torch_cpu_mib={c['bytes'] / MIB:.0f} ({100.0 * share:.0f}% of malloc in use) "
                    f"top={tops} owner_of_top={c['owner']} cost_ms={c['cost_ms']:.0f} (storage-deduplicated torch CPU tensors "
                    f">= 1 MiB; numpy arrays and bytes are not gc-tracked: the rest of malloc in use is theirs or C/C++'s)")
            # formhp-hostram2-1027: the blocks themselves -- which big anonymous mappings exist and whether torch owns them
            bm = self.maps(owned=c.get("owned") or ())
            if bm is not None:
                res = bm.get("resident") or [-1] * len(bm["top"])
                blocks = " ".join(f"{sz / MIB:.0f}MiB(rss {_mib(r)}):{lab}" for (sz, lab), r in zip(bm["top"], res)) or "-"
                line += (f" | anon_blocks n={bm['n']} mib={bm['bytes'] / MIB:.0f} top={blocks} (anonymous mappings >= 256 MiB "
                         f"outside the named regions; owner '?' = not a gc-visible torch tensor: numpy / C / C++)")
        self.last_census_line = line
        logger.info("%s", line)


# ----------------------------------------------------------------------------------------------------------------------
# the daemon thread (started once per process by the host's scheduler tick)
# ----------------------------------------------------------------------------------------------------------------------
_THREAD: Optional[threading.Thread] = None
_SAMPLER: Optional[HostMemSampler] = None
_STOP = threading.Event()


def poke_period_s() -> float:
    """``FLLIPER_FORMHP_KV_RESERVE_HOST_POKE_S`` (default 5; 0 = only with the per-minute line): how often this thread reads MemAvailable
    for the host account's idle poke (``formhp_kv_elastic.host_idle_poke``: one /proc/meminfo read, no line). Device Z1E55 = (426), 30.11.
    under 4.9 GiB of outside pressure: MemAvailable swung 3070 / 958 / 1126 / 2627 / 2008 / 1361 / 853 / 619 / 2150 MiB in
    6-s steps (the kernel swaps, the dip returns) -- the per-minute look fell on 2.0-2.6 GiB and asked nothing while the
    server sat quiet below its floor for most of that minute."""
    return max(0.0, _env("FLLIPER_FORMHP_KV_RESERVE_HOST_POKE_S", 5.0))


def _host_poke() -> None:
    """The host below its account's floor while the server idles -> its RESERVE copies are asked back (426). Never raises."""
    try:
        import sys as _sys

        _ke = _sys.modules.get("flliper.srt.formhp_kv_elastic")
        _poke = getattr(_ke, "host_idle_poke", None) if _ke is not None else None
        if callable(_poke):
            _poke()
    except Exception:  # noqa: BLE001 -- an attachment
        pass
    try:   # formhp-ankerzone-1130 (431): free anchor groups of the state cache are asked back the same way
        import sys as _sys2

        _sc = _sys2.modules.get("flliper.srt.formhp_statecache")
        _apoke = getattr(_sc, "anchor_idle_poke", None) if _sc is not None else None
        if callable(_apoke):
            _apoke()
    except Exception:  # noqa: BLE001 -- an attachment
        pass


def run_loop(stop: Any, period: float, sample_fn: Any, poke_fn: Any = None, poke_s: Optional[float] = None) -> None:
    """The thread's body: ``sample_fn`` every ``period`` s (the per-minute line), ``poke_fn`` every ``poke_s`` s in between (427) --
    one wait per step, the line's cadence unchanged. ``stop.wait(step)`` True ends it."""
    poke_fn = _host_poke if poke_fn is None else poke_fn
    ps = poke_period_s() if poke_s is None else max(0.0, float(poke_s))
    step = min(float(period), ps) if ps > 0 else float(period)
    due = float(period)
    while not stop.wait(step):
        due -= step
        if due <= 1e-9:
            due = float(period)
            try:
                sample_fn()
            except Exception as exc:  # noqa: BLE001 -- an instrument never takes the rank down
                logger.warning("%s sample failed: %s: %s", MARK, type(exc).__name__, exc)
        poke_fn()


def start(role: str = "host", every_s: Optional[float] = None) -> bool:
    """Start the per-minute line on a daemon thread (idempotent). False when off or already running."""
    global _THREAD, _SAMPLER
    if _THREAD is not None or not enabled():
        return False
    period = _env("FLLIPER_FORMHP_HOSTMEM_EVERY_S", 60.0) if every_s is None else float(every_s)
    if period <= 0:
        return False
    try:
        _SAMPLER = HostMemSampler(role=role)
        _SAMPLER.sample()   # the base line (deltas start at the next one)

        def run():
            from flliper.srt.formhp_bg_pin import safe_pin_background_thread  # formhp-pinning-1027

            safe_pin_background_thread("formhp-hostmem")
            run_loop(_STOP, period, _SAMPLER.sample)   # (426)/(427): the line every ``period``, the host account's idle poke every few seconds

        _THREAD = threading.Thread(target=run, name="formhp-hostmem", daemon=True)
        _THREAD.start()
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s not started: %s: %s", MARK, type(exc).__name__, exc)
        return False


_TRIED = [False]


def scheduler_tick(role: str = "host") -> None:
    """The Form B scheduler loop (``role`` = the rank, e.g. TP0): starts the thread on the first call (one list check
    afterwards). Never raises."""
    if _TRIED[0]:
        return
    _TRIED[0] = True
    try:
        start(role=role)
    except Exception:  # noqa: BLE001
        pass
