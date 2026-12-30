"""FORMHP-PLE-RESIDENT (formhp-pleresident-1107): the pages of the checkpoint-mapped PLE table stay in memory, and every prefill window says so.

Why. gpucore.789 (230v5m, rev 2e8632409d) and gpucore.1286 (230v5r, rev 31ddc0f8b5, no PF1) are the SAME fault: Xid 13 / 31 in
``_gather_ple_embedding_gated_kernel`` (block 340, ``errorpc = @P2 LDG.E.U8 [R10.64]``, the ``from_table`` load), at the same ROW of the table (the four
block addresses of the two cores differ by exactly one page-aligned base shift, 0xC584A00000). That row belongs to the prefill graph's seeded reference
gather (bucket 64 = 1024 rows, no scheduler hint, below the 2048-row pread range): the only reader that touches the table through the GPU's HMM page
fault on a page nobody has read before. Eight other boots served that fault; the two that died found the page COLD -- fincore on the host: the 50 GB
``model-fp8-mtp-ple.safetensors`` was 62 MB resident (the other model files 70-75 %), 15 GB of swap in use. Nothing in the tree kept those pages: the table is
``np.memmap(mode="r")`` + ``madvise(MADV_RANDOM)`` (qwen4_exp_ple_table.map_ple_table_from_checkpoint), no mlock, no MAP_LOCKED, no populate.
NVIDIA documents file-backed mmap under HMM as supported (CUDA Programming Guide, Unified Memory: no atomics, no access-based migration); it says nothing
about a fault that needs I/O being served within the GPU fault window, and the Xid 31 (UNRECOGNIZED_CLIENT / FAULT / ACCESS_TYPE) is the signature of a fault
the driver did not serve. So the cause on our side is the cold page; the fix is that no page of the table is ever cold when the GPU reads it.

What it does.
1. AT THE MMAP (``pin_resident``, called where ``map_ple_table_from_checkpoint`` creates the mapping, not in the gather path): ``mlock`` in 1 GiB slices
   (reads the pages in, takes them out of reclaim and swap). If the locked-memory limit refuses (RLIMIT_MEMLOCK / no CAP_IPC_LOCK) the rest is read in with
   ``madvise(MADV_POPULATE_READ)`` (Linux >= 5.14: resident now, but reclaimable) and the residency keeper below repairs what the kernel drops later.
   One named line says which (``FORMHP-PLE-RESIDENT PIN``: mode, MiB locked / populated, seconds, the limit, the errno).
2. BEFORE EVERY HMM GATHER (``warm_rows``, called from ``Qwen4ExpPinnedHostEmbedding._gather_rows`` for the gathers BELOW the pread range -- the
   ones that still reach the HMM kernel -- on the HOST, eager only, never inside a capture, never for an armed verify round): the pages of the rows
   are made resident before the kernel launches (``mincore`` finds the cold ones, ``madvise(MADV_POPULATE_READ)`` on a thread pool reads them through the
   mapping itself, ``pread`` as the fallback), and the call WAITS for it. One line per window with cold pages: ``FORMHP-PLE-WARM rows=.. pages=..
   cold_before=.. still_cold=.. warm_ms=..``. A fully locked table (``pin`` above) needs no read of the ids at all (no sync): the gather is skipped by
   one dictionary lookup and the line says ``locked``.
3. THE CENSUS: ``FORMHP-PLE-RESIDENT`` at boot (after the pin) and every ``FLLIPER_QWEN4_PLE_RESIDENT_EVERY_S`` (60 s) seconds on its own thread: resident /
   total MiB of the mapping from ``mincore``; an unlocked mapping that shows cold pages is re-populated there (``repaired_mib``), so even the fallback
   mode converges. Nothing of this runs on the scheduler thread.
4. formhp-plewarm-lock-1107 (M1, boot 230v5s: still_cold 300-800 of ~1065 pages -- the host, swapping ~170 MB/s at boot, evicted the pages the populate had just
   read before the GPU read them): the pages of a gather are LOCKED (``mlock``, coalesced runs) after they are read in, in a LRU of gathers with a budget
   (``FLLIPER_QWEN4_PLE_WARM_LOCK_MIB`` 1024, ``FLLIPER_QWEN4_PLE_WARM_LOCK_RUNS`` 8192 -- a planning target, never a run-time gate: the oldest gathers are
   ``munlock``-ed beyond it, the current gather is never evicted). A refused mlock is named once (errno) and the pages stay populated; locking then rests
   10 s. The runs cap exists because every isolated locked page splits the mapping's VMA (vm.max_map_count).
5. formhp-plewarm-capture-1107 (M2): the ids are read back to the host (a D2H + sync) ONLY outside every capture: own stream capturing -> skip; a capture held
   by ANOTHER thread (formhp_capture_gate.CAPTURE_GATE, the process-wide exclusion every recorder takes as writer) -> the read-back is a gate READER: it waits
   (<= the gate's reader bound) until the capture ended, and is skipped (named) if one is still running. Never a D2H beside a capture.
Switches (default ON): ``FLLIPER_QWEN4_PLE_TABLE_RESIDENT`` = warm (default: 2. + 3. without pin and repair) | lock | populate | off, ``FLLIPER_QWEN4_PLE_WARM_BEFORE_GATHER``,
``FLLIPER_QWEN4_PLE_RESIDENT_REPAIR``, ``FLLIPER_QWEN4_PLE_RESIDENT_EVERY_S`` (60).

Fremdprojekte: ``vmtouch`` (BSD-3: mincore / mlock of a file tree) is the manual form of exactly this; its idea (mincore census, mlock) is taken over, no code.
"""

from __future__ import annotations

import collections
import ctypes
import ctypes.util
import errno as _errno
import logging
import os
import queue
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-PLE-RESIDENT"
PAGE = int(os.sysconf("SC_PAGE_SIZE")) if hasattr(os, "sysconf") else 4096
MADV_POPULATE_READ = 22
SLICE_BYTES = 1 << 30
MIB = float(1 << 20)

_LIBC: Optional[ctypes.CDLL] = None
#: the mappings of the PLE table: (label, address, nbytes) -- set by :func:`register`, read by the sampler
_MAPS: List[Tuple[str, int, int]] = []
_PIN: Dict[str, Any] = {"mode": "none", "locked": 0, "populated": 0, "seconds": 0.0, "errno": 0, "limit": None}


def _libc() -> Optional[ctypes.CDLL]:
    global _LIBC
    if _LIBC is None:
        try:
            _LIBC = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
        except OSError:
            return None
    return _LIBC


def _env(name: str, default: Any) -> Any:
    try:
        from flliper.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 -- bare unit context
        raw = os.environ.get(name)
        if raw is None or raw == "":
            return default
        try:
            return type(default)(raw)
        except Exception:  # noqa: BLE001
            return default


def mode() -> str:
    """``FLLIPER_QWEN4_PLE_TABLE_RESIDENT``: warm (default) | lock | populate | off (0 / false / no).

    warm (default): no whole-file pin, no whole-file populate, no census repair -- only the pages a gather is about to
    read are made resident before it (``warm_rows``). Measured why: the container's RLIMIT_MEMLOCK is unlimited (memlock -1), so ``lock`` WOULD pin all
    53.7 GB while the host had MemAvailable 28.7 GB during serving (Shmem 41.9 GB) -- a host OOM by construction; and a whole-file read is evicted again
    at once under the boot's pressure (``cat`` of the file during a boot left 12-14 of 53.7 GB resident). lock / populate stay as the
    operator's explicit choice."""
    m = str(_env("FLLIPER_QWEN4_PLE_TABLE_RESIDENT", "warm")).strip().lower()
    if m in ("0", "false", "no", "off"):
        return "off"
    return m if m in ("warm", "lock", "populate") else "warm"


def _round_up(n: int) -> int:
    return (int(n) + PAGE - 1) // PAGE * PAGE


def resident_bytes(addr: int, nbytes: int, *, mincore=None) -> int:
    """Bytes of ``[addr, addr + nbytes)`` in the page cache (``mincore``), slice by slice; -1 when mincore is not available."""
    libc = _libc() if mincore is None else None
    fn = mincore if mincore is not None else (None if libc is None else libc.mincore)
    if fn is None:
        return -1
    total = 0
    off = 0
    while off < nbytes:
        n = min(SLICE_BYTES, nbytes - off)
        pages = (n + PAGE - 1) // PAGE
        vec = (ctypes.c_ubyte * pages)()
        rc = fn(ctypes.c_void_p(addr + off), ctypes.c_size_t(n), vec)
        if rc != 0:
            return -1
        total += int((np.frombuffer(vec, dtype=np.uint8) & 1).sum()) * PAGE
        off += n
    return min(total, int(nbytes))


def _memlock_limit() -> Optional[Tuple[int, int]]:
    try:
        import resource

        return resource.getrlimit(resource.RLIMIT_MEMLOCK)
    except Exception:  # noqa: BLE001
        return None


def _raise_memlock(need: int) -> Optional[Tuple[int, int]]:
    """Soft limit up to the hard limit (a process may; the lock itself is still refused beyond the HARD limit without CAP_IPC_LOCK)."""
    lim = _memlock_limit()
    if lim is None:
        return None
    soft, hard = lim
    try:
        import resource

        if soft != resource.RLIM_INFINITY and soft < need:
            want = need if hard == resource.RLIM_INFINITY else min(need, hard)
            resource.setrlimit(resource.RLIMIT_MEMLOCK, (want, hard))
    except Exception:  # noqa: BLE001
        pass
    return _memlock_limit()


def pin_resident(addr: int, nbytes: int, label: str, *, mlock=None, madvise=None) -> Dict[str, Any]:
    """Make ``[addr, addr + nbytes)`` (a file mapping) resident: mlock in slices, then POPULATE_READ for what the lock refused. Never raises; returns the stats."""
    m = mode()
    st: Dict[str, Any] = {"mode": m, "locked": 0, "populated": 0, "seconds": 0.0, "errno": 0, "limit": _memlock_limit(), "bytes": int(nbytes)}
    if m in ("off", "warm"):
        logger.info("%s PIN %s (FLLIPER_QWEN4_PLE_TABLE_RESIDENT=%s): %s %.1f GiB stays pageable, no whole-file lock/populate; %s; the residency line "
                    "still reports it", MARK, m, m, label, nbytes / 2**30,
                    "every HMM gather warms its own pages first" if m == "warm" else "nothing warms its pages")
        _PIN.update(st)
        return st
    libc = _libc()
    if libc is None:
        logger.warning("%s PIN failed: no libc (%s)", MARK, label)
        _PIN.update(st)
        return st
    ml = mlock if mlock is not None else libc.mlock
    ma = madvise if madvise is not None else libc.madvise
    t0 = time.monotonic()
    total = _round_up(nbytes)
    off = 0
    if m == "lock":
        st["limit"] = _raise_memlock(total)
        while off < total:
            n = min(SLICE_BYTES, total - off)
            if ml(ctypes.c_void_p(addr + off), ctypes.c_size_t(n)) != 0:
                st["errno"] = ctypes.get_errno()
                break
            st["locked"] += n
            off += n
    while off < total:                       # lock refused (or populate mode): read the rest in, reclaimable
        n = min(SLICE_BYTES, total - off)
        if ma(ctypes.c_void_p(addr + off), ctypes.c_size_t(n), ctypes.c_int(MADV_POPULATE_READ)) != 0:
            st["errno"] = st["errno"] or ctypes.get_errno()
            break
        st["populated"] += n
        off += n
    st["seconds"] = time.monotonic() - t0
    st["mode"] = "lock" if st["locked"] >= total else ("lock+populate" if st["locked"] else ("populate" if st["populated"] else "none"))
    lvl = logger.info if (st["locked"] + st["populated"]) >= total else logger.warning
    lvl("%s PIN %s: %s %.1f GiB: locked %.1f GiB, populated (reclaimable) %.1f GiB in %.1f s; RLIMIT_MEMLOCK=%s errno=%d%s "
        "(FLLIPER_QWEN4_PLE_TABLE_RESIDENT=lock|populate|off; the residency line follows every prefill window)",
        MARK, st["mode"], label, total / 2**30, st["locked"] / 2**30, st["populated"] / 2**30, st["seconds"], st["limit"], st["errno"],
        "" if (st["locked"] + st["populated"]) >= total else " -- NOT fully resident: the keeper repairs what the kernel drops")
    _PIN.update(st)
    return st


def register(label: str, addr: int, nbytes: int) -> None:
    _MAPS.append((str(label), int(addr), int(nbytes)))


def sample() -> Dict[str, Any]:
    """The table's residency now: ``{resident, total, cold, locked, mincore_ms}`` in bytes (resident -1 = unknown)."""
    t0 = time.perf_counter()
    res = tot = 0
    for _lab, addr, n in list(_MAPS):
        r = resident_bytes(addr, n)
        if r < 0:
            res = -1
            tot += n
            continue
        res = res + r if res >= 0 else res
        tot += n
    return {"resident": res, "total": tot, "cold": (tot - res) if res >= 0 else -1, "locked": int(_PIN.get("locked", 0)),
            "mincore_ms": (time.perf_counter() - t0) * 1000.0}


def repair(limit_bytes: int = 0) -> int:
    """Re-populate the cold slices of every unlocked mapping (POPULATE_READ), at most ``limit_bytes`` (0 = all); bytes asked for."""
    libc = _libc()
    if libc is None:
        return 0
    done = 0
    for _lab, addr, n in list(_MAPS):
        off = 0
        while off < n:
            sl = min(SLICE_BYTES, n - off)
            r = resident_bytes(addr + off, sl)
            if 0 <= r < sl:
                if libc.madvise(ctypes.c_void_p(addr + off), ctypes.c_size_t(_round_up(sl)), ctypes.c_int(MADV_POPULATE_READ)) == 0:
                    done += sl - r
            off += sl
            if limit_bytes and done >= limit_bytes:
                return done
    return done


class ResidencyClock:
    """The census thread: boot line, then one line every ``FLLIPER_QWEN4_PLE_RESIDENT_EVERY_S`` seconds; an unlocked cold mapping is repaired there."""

    def __init__(self) -> None:
        self.thread: Optional[threading.Thread] = None
        self.stop = threading.Event()
        self.lines = 0
        self.lock = threading.Lock()

    def start(self) -> None:
        if self.thread is not None:
            return
        with self.lock:
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, name="formhp-ple-resident", daemon=True)
                self.thread.start()

    def _run(self) -> None:
        first = True
        while not self.stop.is_set():
            try:
                self.line("boot" if first else "periodic")
            except Exception as exc:  # noqa: BLE001 -- an instrument
                logger.warning("%s census failed: %s: %s", MARK, type(exc).__name__, str(exc)[:160])
            first = False
            self.stop.wait(max(1.0, float(_env("FLLIPER_QWEN4_PLE_RESIDENT_EVERY_S", 60.0))))

    def line(self, why: str) -> str:
        s = sample()
        fixed = 0
        if (s["cold"] > 0 and s["locked"] < s["total"] and _PIN.get("mode") in ("populate", "lock+populate", "lock")
                and bool(_env("FLLIPER_QWEN4_PLE_RESIDENT_REPAIR", True))):
            fixed = repair()
        res = s["resident"]
        msg = (f"{MARK} {why}: resident_mib={'?' if res < 0 else int(res / MIB)} of {int(s['total'] / MIB)} "
               f"({'?' if res < 0 else f'{100.0 * res / max(1, s['total']):.1f}'} %) cold_mib={'?' if res < 0 else int(s['cold'] / MIB)} "
               f"locked_mib={int(s['locked'] / MIB)} pin={_PIN.get('mode')} mincore_ms={s['mincore_ms']:.0f} repaired_mib={int(fixed / MIB)} "
               f"(mincore of the PLE table's pages; a cold page is what the GPU's HMM fault cannot always serve: gpucore.789 / .788 / .1286)")
        (logger.warning if (s["cold"] > 0 and res >= 0 and fixed == 0 and _PIN.get("mode") not in ("warm", "off")) else logger.info)(msg)
        self.lines += 1
        return msg


_CLOCK = ResidencyClock()
WARM: Dict[str, Any] = {"calls": 0, "rows": 0, "pages": 0, "cold_before": 0, "still_cold": 0, "warm_ms": 0.0, "locked_skips": 0, "last_log": 0.0,
                        "locked_new": 0, "evicted": 0, "lock_fail": 0, "capture_skips": 0, "ids_ms": 0.0, "last_skip_log": 0.0}
_POOL: Optional[Any] = None

#: the gather LRU (formhp-plewarm-lock-1107): page address -> generation of the LAST gather that used it; ``_GENS`` = (generation, pages, new runs), oldest first
_LOCKLOCK = threading.Lock()
_LGEN: Dict[int, int] = {}
_GENS: "collections.deque" = collections.deque()
_LSTATE: Dict[str, Any] = {"gen": 0, "runs": 0, "off_until": 0.0, "last_errno": 0}


def start_census() -> None:
    _CLOCK.start()


def _pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        _POOL = ThreadPoolExecutor(max_workers=int(_env("FLLIPER_QWEN4_PLE_WARM_THREADS", 16)), thread_name_prefix="ple-warm")
    return _POOL


def _fully_locked() -> bool:
    tot = sum(n for _l, _a, n in _MAPS)
    return bool(_MAPS) and int(_PIN.get("locked", 0)) >= _round_up(tot) - PAGE * len(_MAPS)


def _page_cold(page_addr: int, mincore=None) -> bool:
    libc = _libc()
    fn = mincore if mincore is not None else (None if libc is None else libc.mincore)
    if fn is None:
        return False
    v = (ctypes.c_ubyte * 1)()
    return fn(ctypes.c_void_p(page_addr), ctypes.c_size_t(PAGE), v) == 0 and (v[0] & 1) == 0


def _populate_page(page_addr: int, madvise=None) -> bool:
    libc = _libc()
    fn = madvise if madvise is not None else (None if libc is None else libc.madvise)
    if fn is None:
        return False
    return fn(ctypes.c_void_p(page_addr), ctypes.c_size_t(PAGE), ctypes.c_int(MADV_POPULATE_READ)) == 0


def row_pages(table: Any, flat_ids: Any, vocab_start: int = 0, vocab_end: Optional[int] = None) -> np.ndarray:
    """The distinct page addresses (of THIS process's mapping) of the table rows ``flat_ids`` name, as int64 numpy; out-of-range ids name nothing."""
    ids = np.asarray(flat_ids, dtype=np.int64).reshape(-1)
    hi = int(table.total_rows if vocab_end is None else min(int(vocab_end), int(table.total_rows)))
    ids = ids[(ids >= max(0, int(vocab_start))) & (ids < hi)]
    if ids.size == 0:
        return np.zeros(0, dtype=np.int64)
    shard = ids // int(table.shard_rows)
    local = ids - shard * int(table.shard_rows)
    bases = np.asarray(table.bases, dtype=np.int64)[shard]
    rb = int(table.row_bytes)
    start = bases + local * rb
    end = start + (rb - 1)
    mask = ~np.int64(PAGE - 1)
    return np.unique(np.concatenate([start & mask, end & mask]))


def runs_of(pages: np.ndarray) -> List[Tuple[int, int]]:
    """Sorted distinct page addresses -> maximal runs ``(address, page count)`` (one mlock / munlock call each)."""
    pages = np.asarray(pages, dtype=np.int64).reshape(-1)
    if pages.size == 0:
        return []
    brk = np.nonzero(np.diff(pages) != PAGE)[0] + 1
    starts = np.concatenate(([0], brk))
    ends = np.concatenate((brk, [pages.size]))
    return [(int(pages[a]), int(b - a)) for a, b in zip(starts, ends)]


def lock_budget_pages() -> int:
    """The configured budget in pages, held to half of a FINITE ``RLIMIT_MEMLOCK`` (the other locked memory of the process counts against the same limit; the
    container of the rig has it unlimited, so there the configured MiB stand)."""
    n = max(0, int(float(_env("FLLIPER_QWEN4_PLE_WARM_LOCK_MIB", 1024)) * MIB // PAGE))
    lim = _memlock_limit()
    if lim is not None and lim[0] not in (-1, ctypes.c_ulong(-1).value) and lim[0] > 0:
        n = min(n, int(lim[0]) // 2 // PAGE)
    return n


def lock_state() -> Dict[str, Any]:
    with _LOCKLOCK:
        return {"locked_pages": len(_LGEN), "runs": int(_LSTATE["runs"]), "gens": len(_GENS)}


def _err_name(e: int) -> str:
    return _errno.errorcode.get(int(e), str(e))


def lock_gather(pages: np.ndarray, *, mlock=None, munlock=None, now: Optional[float] = None) -> Dict[str, Any]:
    """Lock the pages of ONE gather (``mlock``, coalesced runs) and keep them in the LRU; the oldest gathers are unlocked (``munlock``) while the pages exceed
    ``FLLIPER_QWEN4_PLE_WARM_LOCK_MIB`` or the runs ``FLLIPER_QWEN4_PLE_WARM_LOCK_RUNS`` -- never this gather's own pages. A refused mlock is named
    (errno) and leaves the pages populated; locking then rests 10 s. Never raises. Returns ``{locked_new, evicted, failed, errno, pages, runs}``."""
    out: Dict[str, Any] = {"locked_new": 0, "evicted": 0, "failed": 0, "errno": 0, "pages": 0, "runs": 0}
    budget = lock_budget_pages()
    if budget <= 0 or pages.size == 0:
        return out
    libc = _libc()
    ml = mlock if mlock is not None else (None if libc is None else libc.mlock)
    mu = munlock if munlock is not None else (None if libc is None else libc.munlock)
    if ml is None:
        return out
    t = time.monotonic() if now is None else now
    cap_runs = max(1, int(_env("FLLIPER_QWEN4_PLE_WARM_LOCK_RUNS", 8192)))
    with _LOCKLOCK:
        gen = int(_LSTATE["gen"]) + 1
        _LSTATE["gen"] = gen
        mine = [int(p) for p in pages]
        need = np.asarray([p for p in mine if p not in _LGEN], dtype=np.int64)
        for p in mine:
            if p in _LGEN:
                _LGEN[p] = gen                       # touched: this gather keeps it
        new_runs = 0

        def _evict_oldest() -> int:
            """Unlock the oldest gather (never one the current gather touched: those carry ``gen``); pages freed."""
            g, gpages, gruns = _GENS.popleft()
            ev = np.asarray(sorted(p for p in set(gpages) if _LGEN.get(p) == g), dtype=np.int64)
            for addr, n in runs_of(ev):
                if mu is not None and mu(ctypes.c_void_p(addr), ctypes.c_size_t(n * PAGE)) != 0:
                    logger.warning("FORMHP-PLE-WARM munlock failed at %#x (%d pages): errno=%s", addr, n, _err_name(ctypes.get_errno()))
            for p in ev:
                _LGEN.pop(int(p), None)
            _LSTATE["runs"] = max(0, int(_LSTATE["runs"]) - int(gruns))
            out["evicted"] += int(ev.size)
            return int(ev.size)

        # make room BEFORE locking: the peak (older gathers + this one) must not pass the budget, and with a finite RLIMIT_MEMLOCK not the limit
        while _GENS and (len(_LGEN) + int(need.size) > budget or int(_LSTATE["runs"]) + len(runs_of(need)) > cap_runs):
            _evict_oldest()
        if need.size and t >= float(_LSTATE["off_until"]):
            ok_pages: List[int] = []
            todo = runs_of(need)
            for attempt in (0, 1):
                failed_at = None
                for i, (addr, n) in enumerate(todo):
                    if ml(ctypes.c_void_p(addr), ctypes.c_size_t(n * PAGE)) != 0:
                        failed_at = (i, addr, n, ctypes.get_errno())
                        break
                    ok_pages.extend(int(addr + k * PAGE) for k in range(n))
                    new_runs += 1
                if failed_at is None:
                    break
                i, addr, n, e = failed_at
                if attempt == 0 and _GENS:
                    # ENOMEM / EAGAIN: the limit (RLIMIT_MEMLOCK, vm.max_map_count) is what the OLDER gathers hold -- release them all, try the rest once more
                    while _GENS:
                        _evict_oldest()
                    todo = todo[i:]
                    continue
                out["errno"] = e
                out["failed"] = int(need.size) - len(ok_pages)
                _LSTATE["off_until"] = t + 10.0
                _LSTATE["last_errno"] = e
                logger.warning("FORMHP-PLE-WARM mlock refused at %#x (%d pages): errno=%s (%s) RLIMIT_MEMLOCK=%s locked_pages=%d runs=%d -- the gather's pages stay "
                               "POPULATED (reclaimable), locking rests 10 s (FLLIPER_QWEN4_PLE_WARM_LOCK_MIB / _RUNS)", addr, n, e, _err_name(e), _memlock_limit(),
                               len(_LGEN), int(_LSTATE["runs"]))
                break
            for p in ok_pages:
                _LGEN[p] = gen
            out["locked_new"] = len(ok_pages)
        elif need.size:
            out["failed"] = int(need.size)           # resting after a refusal
        _GENS.append((gen, mine, new_runs))
        _LSTATE["runs"] = int(_LSTATE["runs"]) + new_runs
        while len(_GENS) > 1 and (len(_LGEN) > budget or int(_LSTATE["runs"]) > cap_runs):
            _evict_oldest()
        out["pages"] = len(_LGEN)
        out["runs"] = int(_LSTATE["runs"])
    return out


def warm_rows(table: Any, flat_ids: Any, *, vocab_start: int = 0, vocab_end: Optional[int] = None, rows: Optional[int] = None,
              mincore=None, madvise=None, pool=None, mlock=None, munlock=None, ids_ms: float = 0.0) -> Optional[Dict[str, Any]]:
    """Make the pages of ``flat_ids`` (a HOST int tensor / array) resident, wait for it, LOCK them (budgeted LRU, :func:`lock_gather`), and say so. The caller
    has checked that this is an eager, non-armed gather and read the ids to the host without a capture running (:func:`warm_gather`; not needed when the
    table is fully locked: :func:`warm_needed`)."""
    t0 = time.perf_counter()
    pages = row_pages(table, flat_ids.numpy() if hasattr(flat_ids, "numpy") else flat_ids, vocab_start, vocab_end)
    cold = [int(p) for p in pages if _page_cold(int(p), mincore)]
    done = 0
    if cold:
        ex = pool if pool is not None else _pool()
        chunk = max(1, (len(cold) + 15) // 16)
        futs = [ex.submit(lambda part: sum(1 for p in part if _populate_page(p, madvise)), cold[i:i + chunk]) for i in range(0, len(cold), chunk)]
        done = sum(f.result() for f in futs)
    # read in (populate, parallel), now held: no page of this gather is left to the host's reclaim before the GPU reads it
    lk = lock_gather(pages, mlock=mlock, munlock=munlock)
    still = sum(1 for p in cold if _page_cold(p, mincore)) if cold else 0
    ms = (time.perf_counter() - t0) * 1000.0
    st = {"rows": int(rows if rows is not None else np.asarray(flat_ids).size), "pages": int(pages.size), "cold_before": len(cold), "populated": int(done),
          "still_cold": int(still), "warm_ms": ms, "locked_new": lk["locked_new"], "locked_pages": lk["pages"], "lock_runs": lk["runs"],
          "evicted": lk["evicted"], "lock_failed": lk["failed"], "lock_errno": lk["errno"], "ids_ms": float(ids_ms)}
    WARM["calls"] += 1
    WARM["rows"] += st["rows"]
    WARM["pages"] += st["pages"]
    WARM["cold_before"] += st["cold_before"]
    WARM["still_cold"] += st["still_cold"]
    WARM["warm_ms"] += ms
    WARM["locked_new"] += st["locked_new"]
    WARM["evicted"] += st["evicted"]
    WARM["lock_fail"] += 1 if st["lock_failed"] else 0
    WARM["ids_ms"] += float(ids_ms)
    now = time.monotonic()
    # at most one line per 30 s, or at once when a page is still cold after the warm-up / the lock was refused
    if still or st["lock_failed"] or (now - float(WARM["last_log"])) >= 30.0:
        WARM["last_log"] = now
        (logger.warning if (still or st["lock_failed"]) else logger.info)(
            "FORMHP-PLE-WARM rows=%d pages=%d cold_before=%d populated=%d still_cold=%d locked_pages=%d budget=%d (MiB %s) evicted=%d lock_runs=%d lock_failed=%d warm_ms=%.2f ids_ms=%.2f "
            "(an HMM gather below the pread range: its pages are read in and LOCKED on the host BEFORE the kernel; totals calls=%d cold_before=%d still_cold=%d "
            "locked_new=%d evicted=%d lock_fail=%d capture_skips=%d warm_ms=%.1f)", st["rows"], st["pages"], st["cold_before"], st["populated"], st["still_cold"],
            st["locked_pages"], lock_budget_pages() * PAGE // (1 << 20), _env("FLLIPER_QWEN4_PLE_WARM_LOCK_MIB", 1024), st["evicted"], st["lock_runs"], st["lock_failed"],
            ms, st["ids_ms"], WARM["calls"], WARM["cold_before"], WARM["still_cold"], WARM["locked_new"], WARM["evicted"], WARM["lock_fail"], WARM["capture_skips"], WARM["warm_ms"])
    return st


def host_ids(flat_ids: Any) -> Tuple[Optional[np.ndarray], str]:
    """The gather's ids as a host int64 array, WITHOUT a D2H beside a capture (formhp-plewarm-capture-1107). ``(None, why)`` = not read.

    * a host tensor: no copy to wait for;
    * a CUDA tensor while THIS stream captures, or while this thread holds the capture gate: None (the call would run inside the capture);
    * a CUDA tensor while ANOTHER thread's capture holds :data:`formhp_capture_gate.CAPTURE_GATE` (every recorder takes it as the writer; torch captures in
      cudaStreamCaptureModeGlobal / thread_local and a foreign thread's synchronizing call invalidates it in every mode, formhp_capture_gate doc): the read-back
      is a gate READER -- it waits until that capture ended (<= the gate's reader bound) and runs after it; None if a capture is still active after the bound.
    """
    import torch

    if not getattr(flat_ids, "is_cuda", False):
        return flat_ids.detach().to(torch.int64).reshape(-1).numpy(), "host"
    if torch.cuda.is_current_stream_capturing():
        return None, "capture on this stream"
    from flliper.srt import formhp_capture_gate as G

    gate = G.CAPTURE_GATE
    if gate.held_by_me():
        return None, "capture held by this thread"
    with gate.foreign("ple-warm ids D2H"):
        if gate.capture_active() and not gate.held_by_me():
            return None, "capture of another thread still active after the gate's reader bound"
        return flat_ids.detach().cpu().to(torch.int64).reshape(-1).numpy(), "d2h"


def warm_gather(table: Any, flat_ids: Any, *, vocab_start: int = 0, vocab_end: Optional[int] = None, **inject: Any) -> Optional[Dict[str, Any]]:
    """The call site of ``_gather_rows``: read the ids (:func:`host_ids`, capture-safe), then :func:`warm_rows`. A gather that cannot be warmed (a capture
    runs) reads through HMM as before, named (at most one line per 30 s) and counted (``capture_skips``). Never raises past the caller's try."""
    if not warm_needed():
        return None
    t0 = time.perf_counter()
    ids, why = host_ids(flat_ids)
    ids_ms = (time.perf_counter() - t0) * 1000.0
    if ids is None:
        WARM["capture_skips"] += 1
        now = time.monotonic()
        if (now - float(WARM["last_skip_log"])) >= 30.0:
            WARM["last_skip_log"] = now
            logger.warning("FORMHP-PLE-WARM skipped (%s): the ids are not read back beside a capture, this gather reads through HMM unwarmed (capture_skips=%d, "
                           "waited %.1f ms)", why, WARM["capture_skips"], ids_ms)
        return None
    return warm_rows(table, ids, vocab_start=vocab_start, vocab_end=vocab_end, ids_ms=ids_ms, **inject)


def warm_enabled() -> bool:
    return bool(_env("FLLIPER_QWEN4_PLE_WARM_BEFORE_GATHER", True)) and mode() != "off" and bool(_MAPS)


def warm_needed() -> bool:
    """False when there is nothing to do or the table is fully locked (then no read of the ids, no sync, one counter)."""
    if not warm_enabled():
        return False
    if _fully_locked():
        WARM["locked_skips"] += 1
        return False
    return True


def reset_for_tests() -> None:
    global _CLOCK, _POOL
    _CLOCK.stop.set()
    _MAPS.clear()
    _PIN.update(mode="none", locked=0, populated=0, seconds=0.0, errno=0, limit=None)
    _CLOCK = ResidencyClock()
    WARM.update(calls=0, rows=0, pages=0, cold_before=0, still_cold=0, warm_ms=0.0, locked_skips=0, last_log=0.0,
                locked_new=0, evicted=0, lock_fail=0, capture_skips=0, ids_ms=0.0, last_skip_log=0.0)
    _POOL = None
    with _LOCKLOCK:
        _LGEN.clear()
        _GENS.clear()
        _LSTATE.update(gen=0, runs=0, off_until=0.0, last_errno=0)
