# SPDX-License-Identifier: Apache-2.0
"""formhp-roomalias-1111 FORMHP-ROOM-ALIAS: the process singleton around the C pluggable allocator for the host's PASS POOL.

The pass pool (prefill) allocates out of the arena rows' VA ranges that stay mapped (the arena does NOT unmap / re-map them); the rows are lent as
plain (ptr, nbytes) ranges and the C first-fit allocator of ``formhp_peer_rows.ALLOC_SRC`` hands blocks out of them. This module is the ONE Python
side around that allocator for this process: register ranges (set_ranges / add), read the counters, hand torch a MemPool (allocator()/make_pool()).

The C source is IMPORTED from formhp_peer_rows (never copied); it is compiled under its OWN file name and cache sub-folder ("room_alias",
fhra_<sha1[:12]>.so), because dlopen of the SAME path shares the C statics (ranges, block lists) with the peer instance built from the same source
-- two instances of one source need two paths.

Switch FLLIPER_FORMHP_ROOM_ALIAS (default ON; 0 = get() returns None, the old give-back path stays).
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional, Sequence, Tuple

from .formhp_peer_rows import ALLOC_SRC

logger = logging.getLogger(__name__)

MARK = "FORMHP-ROOM-ALIAS"
#: returned by set_ranges() while blocks still live (fhpr_reset() says 0): nothing changes, the caller keeps the old table and asks again later
EBUSY = 16
#: Python-side cap for one registration (the C table is MAXR = 4096; the pre-count keeps a refused batch away from a half-filled table)
MAX_RANGES = 4000

#: the process singleton + the once-flag of the unavailable line
_SINGLETON: Dict[str, Any] = {"obj": None, "said": False}


def enabled() -> bool:
    """``FLLIPER_FORMHP_ROOM_ALIAS`` (default ON)."""
    try:
        from .environ import envs

        return bool(envs.FLLIPER_FORMHP_ROOM_ALIAS.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        return str(os.environ.get("FLLIPER_FORMHP_ROOM_ALIAS", "1")).strip().lower() not in ("0", "false", "off", "no")


def build_allocator(cache_dir: Optional[str] = None) -> Tuple[Optional[str], str]:
    """Compile ALLOC_SRC (gcc, cached by source hash) -> (path to the .so or None, why).

    Own sub-folder "room_alias" and own file prefix fhra_ ON PURPOSE: dlopen of one path yields ONE set of C statics, so this instance must not
    share the file name the peer_rows instance of the same source uses (formhp_peer_rows.build_allocator writes fhpr_<hash>.so under peer_rows/).
    """
    h = hashlib.sha1(ALLOC_SRC.encode()).hexdigest()[:12]
    d = cache_dir or os.path.join(os.environ.get("FLLIPER_CACHE_DIR", os.path.join(tempfile.gettempdir(), "flliper-cache")), "room_alias")
    path = os.path.join(d, f"fhra_{h}.so")
    if os.path.exists(path):
        return path, "cached"
    try:
        os.makedirs(d, exist_ok=True)
        # nemochonk-1224: a source of this process's own. The ranks of a boot build at the same moment; with one name for all, one of them emptied the file while the other's compiler read it: a
        # library without a single symbol, and that card's rows were not registered (Qwen, 24.12.2026)
        src = os.path.join(d, f"fhra_{h}.{os.getpid()}.c")
        with open(src, "w") as fh:
            fh.write(ALLOC_SRC)
        tmp = f"{path}.{os.getpid()}.tmp"
        r = subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", tmp, src, "-lpthread", "-ldl"], capture_output=True, text=True, timeout=60)
        os.unlink(src)
        if r.returncode != 0:
            return None, f"gcc failed: {r.stderr.strip()[:200]}"
        os.replace(tmp, path)
        return path, "compiled"
    except Exception as exc:  # noqa: BLE001 -- no allocator: get() stays None (named once), the old give-back path stays
        return None, f"{type(exc).__name__}: {exc}"


def _load(path: str) -> Any:
    """ctypes handle with the C signatures the seam needs (same shapes formhp_peer_rows._load sets)."""
    lib = ctypes.CDLL(path)
    lib.fhpr_add.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    lib.fhpr_add.restype = ctypes.c_int
    lib.fhpr_reset.restype = ctypes.c_int
    for fn in ("fhpr_live", "fhpr_peak", "fhpr_fails", "fhpr_total", "fhpr_spill_live", "fhpr_spill_peak", "fhpr_spills", "fhpr_maxreq", "fhpr_frees"):
        getattr(lib, fn).restype = ctypes.c_size_t
    if hasattr(lib, "fhpr_small_spills"):
        lib.fhpr_small_spills.restype = ctypes.c_size_t
    lib.fhpr_remove_many.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
    lib.fhpr_remove_many.restype = ctypes.c_int
    lib.fhpr_blocks.restype = ctypes.c_int
    lib.fhpr_spill_blocks.restype = ctypes.c_int
    lib.fhpr_malloc.argtypes = [ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p]
    lib.fhpr_malloc.restype = ctypes.c_void_p
    #: formhp-roomalias-1111 fixes: the additive C seam (remove / usable / live census) -- argtypes + restypes like the entries above
    lib.fhpr_remove.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    lib.fhpr_remove.restype = ctypes.c_int
    #: B7: the true range count of the C table (cuts SPLITS, so the Python pre-count follows this); an older cached .so
    #: without the symbol keeps the arithmetic fallback (``getattr`` returns None there)
    try:
        lib.fhpr_nranges.restype = ctypes.c_int
    except AttributeError:
        pass
    if hasattr(lib, "fhpr_add_joined"):
        lib.fhpr_add_joined.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
        lib.fhpr_add_joined.restype = ctypes.c_int
    lib.fhpr_live_in.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    lib.fhpr_live_in.restype = ctypes.c_int
    lib.fhpr_free_usable.argtypes = [ctypes.c_size_t]
    lib.fhpr_free_usable.restype = ctypes.c_size_t
    lib.fhpr_malloc_spill.argtypes = [ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p]
    lib.fhpr_malloc_spill.restype = ctypes.c_void_p
    lib.fhpr_free.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p]
    lib.fhpr_free.restype = None
    #: the test seam of the C source: fake cudaMalloc/cudaFree for the spill path (the C default is dlsym)
    lib.fhpr_set_cuda.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.fhpr_set_cuda.restype = None
    return lib


def _merge(ranges: Sequence[Tuple[int, int]]) -> list:
    """Sort by start and fuse touching ranges (b1 + n1 == b2) into one; inside one list only -- set_ranges() replaces the whole table so the
    fused list IS the new table, add() fuses only WITHIN its new list and keeps the old entries as they are."""
    out = []
    for b, n in sorted(((int(b), int(n)) for b, n in ranges), key=lambda r: r[0]):
        if out and b <= out[-1][0] + out[-1][1]:
            pb, pn = out[-1]
            out[-1] = (pb, max(pn, b + n - pb))
        else:
            out.append((b, n))
    return out


def small_spill_bytes() -> int:
    """formhp-central-1118 jj ``FLLIPER_FORMHP_ROOM_ALIAS_SMALL_SPILL_MIB`` (default 2 = torch's small-pool segment; 0 = off): alias blocks up to this size go to the
    cudaMalloc spill, never into a lent expert row. The pass pool's price is unchanged (torch counts the segment in the pool's reserved either way)."""
    try:
        return max(0, int(float(os.environ.get("FLLIPER_FORMHP_ROOM_ALIAS_SMALL_SPILL_MIB", "2")) * (1 << 20)))
    except ValueError:
        return 2 << 20


def topdown_on() -> bool:
    """formhp-alias-busy-1112 ``FLLIPER_FORMHP_ROOM_ALIAS_TOPDOWN`` (default ON; 0 = the old first fit from the bottom, bisect only): the alias' blocks are placed at the TOP end of
    the held ranges (highest range first), so a partial give-back -- which the arena hands back from the LOW end of every range -- finds no live block in its way."""
    return str(os.environ.get("FLLIPER_FORMHP_ROOM_ALIAS_TOPDOWN", "1")).strip().lower() not in ("0", "false", "off", "no")


class RoomAlias:
    """One C first-fit allocator instance: the registered ranges (path/lib) + the counters; the process singleton behind get()."""

    def __init__(self, path: str = "", lib: Any = None) -> None:
        self.path = str(path)
        #: an injected lib (a test's fake) wins; otherwise load the built .so
        self.lib = lib if lib is not None else _load(self.path)
        #: the registered-range count, kept in Python: fhpr_blocks() counts BLOCKS, the C side exposes no range count, and the pre-counts in
        #: set_ranges()/add() must refuse a too-big batch BEFORE touching the table (nothing half-registered)
        self._nr = 0
        self._alloc: Optional[Any] = None
        self._alloc_tried = False
        self._said = False
        # formhp-alias-busy-1112 F1: this instance places its blocks top-down (a lib without the seam keeps first fit: an injected fake / an old .so)
        try:
            fn = getattr(self.lib, "fhpr_set_topdown", None)
            if fn is not None:
                fn(1 if topdown_on() else 0)
        except Exception:  # noqa: BLE001 -- the old placement stays
            pass
        # formhp-central-1118 jj: torch's small-pool segments never go into a lent row (they lived minutes there and capped every partial give-back)
        try:
            fn = getattr(self.lib, "fhpr_set_small_spill", None)
            if fn is not None:
                fn.argtypes = [ctypes.c_size_t]
                fn(int(small_spill_bytes()))
        except Exception:  # noqa: BLE001 -- the old placement stays
            pass

    # -- registration --------------------------------------------------------------------------
    def set_ranges(self, ranges: Sequence[Tuple[int, int]]) -> int:
        """Replace ALL registered ranges with ``ranges`` ((ptr, nbytes), ptr+nbytes exclusive); neighbours fuse first.
        -> 0 ok | EBUSY (blocks still live, NOTHING changed) | -2 (> MAX_RANGES fused entries, nothing registered, old table stays)."""
        fused = _merge(ranges)
        if len(fused) > MAX_RANGES:
            return -2
        #: fhpr_reset clears the table (nr=0, peak=0) ONLY when no block lives; a 0 means "live blocks, nothing was touched" -- keep the old table
        if int(self.lib.fhpr_reset()) == 0:
            return EBUSY
        for b, n in fused:
            self.lib.fhpr_add(b, n)
        self._nr = len(fused)
        return 0

    def _count(self) -> int:
        """The TRUE range count of the C table (``fhpr_nranges`` -- B7: a cut SPLITS, so the batch arithmetic alone would
        drift); ``_nr`` without the seam."""
        try:
            fn = getattr(self.lib, "fhpr_nranges", None)
            if fn is not None:
                return int(fn())
        except Exception:  # noqa: BLE001 -- old lib without the seam: the Python counter
            pass
        return self._nr

    def add(self, ranges: Sequence[Tuple[int, int]], join: bool = False) -> int:
        """Append ranges WITHOUT a reset (works while blocks live); fusion happens INSIDE the new list only.
        -> 0 | -2 (table would overflow; NONE of the new ranges is registered). B7 (review 1112): the pre-count reads the
        TRUE table count (``fhpr_nranges``, like the Zähler job of set_ranges) so a too-big batch is refused BEFORE the
        first write, and every ``fhpr_add`` return is checked -- a table that filled anyway between pre-count and walk
        refuses the rest (-2) instead of registering half of it silently. ``join`` (nemochonk-1223): a new range becomes one with a registered one it touches."""
        fused = _merge(ranges)
        cur = self._count()
        self._nr = cur
        if cur + len(fused) > MAX_RANGES:
            return -2
        done = 0
        put = (getattr(self.lib, "fhpr_add_joined", None) if join else None) or self.lib.fhpr_add
        for b, n in fused:
            if not int(put(b, n)):  # fhpr_add says 0 ONLY when the C table is full (MAXR) -- B7: checked
                break
            done += 1
        self._nr = self._count()
        if done < len(fused):
            return -2
        return 0

    def remove(self, ranges: Sequence[Tuple[int, int]]) -> int:
        """formhp-roomalias-1111 A7/A5: cut ``(ptr, nbytes)`` ranges OUT of the registered table when the arena hands cells back --
        the all-or-nothing ``set_ranges`` would reset the whole table (and every other lent row with it), this one touches only
        the listed ranges (a range the cut crosses stays as its two sides). A5: the census of EVERY range and all cuts run as ONE
        C call (``fhpr_remove_many``) under a single mutex -- no other writer slips between census and cut, and an overflowing
        batch rolls back whole. -> 0 removed | EBUSY (nothing changed) | -2 (nothing changed)."""
        lst = [(int(b), int(n)) for b, n in ranges]
        try:
            many = getattr(self.lib, "fhpr_remove_many", None)
            if many is None:  # old lib without the batch seam: the per-range walk (census first, then cuts)
                return self._remove_walk(lst)
            arr_t = ctypes.c_size_t * len(lst)
            bs = arr_t(*[b for b, _n in lst])
            ns_ = arr_t(*[n for _b, n in lst])
            rc = int(many(bs, ns_, len(lst)))
            if rc != 0:
                return rc if rc < 0 else EBUSY
            #: B7: a cut SPLITS the range it crosses -- ONE removed range can leave TWO, so subtracting the batch length
            #: would drift; _nr follows the TRUE count of the C table (fhpr_nranges). An old lib without that seam keeps
            #: the arithmetic fallback (an over-count only refuses an add early, never corrupts).
            fn = getattr(self.lib, "fhpr_nranges", None)
            try:
                self._nr = int(fn()) if fn is not None else max(0, self._nr - len(lst))
            except Exception:  # noqa: BLE001 -- unreadable counter: keep the arithmetic
                self._nr = max(0, self._nr - len(lst))
            return 0
        except Exception as exc:  # noqa: BLE001 -- a dead handle reads like a busy one: change nothing, ask again later
            logger.info("%s remove failed (%s: %s)", MARK, type(exc).__name__, exc)
            return EBUSY

    def _remove_walk(self, lst: Sequence[Tuple[int, int]]) -> int:
        """The pre-A5 form kept for an old lib: census every range (fhpr_live_in), then cut each (fhpr_remove)."""
        live_in = getattr(self.lib, "fhpr_live_in", None)
        cut = getattr(self.lib, "fhpr_remove", None)
        if cut is None or live_in is None:  # noqa: SIM108 -- old lib without the additive seam: nothing to cut
            return 0
        for b, n in lst:
            if int(live_in(b, n)) > 0:
                return EBUSY
        removed = 0
        for b, n in lst:
            rc = int(cut(b, n))
            if rc != 0:
                return rc if rc < 0 else EBUSY
            removed += 1
        #: B7: same as remove() -- follow the TRUE C count when the seam is there, arithmetic only as the old-lib fallback
        fn = getattr(self.lib, "fhpr_nranges", None)
        try:
            self._nr = int(fn()) if fn is not None else max(0, self._nr - removed)
        except Exception:  # noqa: BLE001 -- unreadable counter: keep the arithmetic
            self._nr = max(0, self._nr - removed)
        return 0

    # -- counters --------------------------------------------------------------------------------
    def total_bytes(self) -> int:
        return int(self.lib.fhpr_total())

    def live_bytes(self) -> int:
        return int(self.lib.fhpr_live())

    def free_bytes(self) -> int:
        return max(0, self.total_bytes() - self.live_bytes())

    def usable_bytes(self, minblock: Optional[int] = None) -> int:
        """formhp-roomalias-1111 B3: the room a NEW block really finds -- WHOLE gaps of the registered ranges at least
        ``minblock`` wide (fhpr_free_usable, on the same 512 grid the first fit allocates on). ``minblock`` defaults to the
        largest SINGLE request the allocator saw (fhpr_maxreq, kept across lends; 64 MiB when it saw none): total-minus-live
        counts shards too, and first fit never splits a gap, so shards are not room. Falls back to total-minus-live on a lib
        without the seam."""
        try:
            fn = getattr(self.lib, "fhpr_free_usable", None)
            if fn is None:
                return self.free_bytes()
            mb = minblock
            if mb is None:
                mb = int(self.lib.fhpr_maxreq()) or (64 << 20)
            return int(fn(int(mb)))
        except Exception:  # noqa: BLE001 -- unreadable: the plain figure
            return self.free_bytes()

    def maxreq_bytes(self) -> int:
        """The largest SINGLE allocation this allocator has seen (fhpr_maxreq, kept across lends); 0 without the seam."""
        try:
            fn = getattr(self.lib, "fhpr_maxreq", None)
            return int(fn()) if fn is not None else 0
        except Exception:  # noqa: BLE001
            return 0

    def frees(self) -> int:
        """formhp-roomalias-1111 B5(1): how many alias blocks have RETURNED (fhpr_frees -- every fhpr_free of a registered-table
        block, never the spill or unknown pointers). This is the EVENT the arena's busy latch hangs on: handing a block back
        moves the epoch by itself, no manual note needed."""
        try:
            fn = getattr(self.lib, "fhpr_frees", None)
            return int(fn()) if fn is not None else 0
        except Exception:  # noqa: BLE001
            return 0

    def live_blocks(self) -> int:
        return int(self.lib.fhpr_blocks())

    def topdown(self) -> bool:
        """formhp-alias-busy-1112: this instance places top-down (False without the seam)."""
        try:
            fn = getattr(self.lib, "fhpr_topdown", None)
            return bool(int(fn())) if fn is not None else False
        except Exception:  # noqa: BLE001
            return False

    def live_in(self, ranges: Sequence[Tuple[int, int]]) -> int:
        """formhp-alias-busy-1112 F2: the number of LIVE blocks cutting any of ``(ptr, nbytes)`` -- the census of ``remove`` without the cut (``fhpr_live_in`` per range, each
        under the C mutex). -1 = no seam / unreadable (the caller treats it as busy: nothing is assumed free)."""
        try:
            fn = getattr(self.lib, "fhpr_live_in", None)
            if fn is None:
                return -1
            return sum(int(fn(int(b), int(n))) for b, n in ranges)
        except Exception:  # noqa: BLE001
            return -1

    def spill_bytes(self) -> int:
        return int(self.lib.fhpr_spill_live())

    def stats(self) -> Dict[str, float]:
        """The pool's figures like formhp_peer_rows.pool_stats() forms them for one lib."""
        lib = self.lib
        return {"range_mib": float(lib.fhpr_total()) / (1 << 20), "live_mib": float(lib.fhpr_live()) / (1 << 20),
                "peak_mib": float(lib.fhpr_peak()) / (1 << 20), "fails": float(lib.fhpr_fails()), "spills": float(lib.fhpr_spills()),
                "spill_live_mib": float(lib.fhpr_spill_live()) / (1 << 20), "spill_peak_mib": float(lib.fhpr_spill_peak()) / (1 << 20),
                "maxreq_mib": (float(lib.fhpr_maxreq()) / (1 << 20)) if hasattr(lib, "fhpr_maxreq") else 0.0}

    # -- torch seam ------------------------------------------------------------------------------
    def allocator(self) -> Optional[Any]:
        """The torch pluggable allocator over this instance: fhpr_malloc_spill first fits the ranges, the rest goes over the driver (cudaMalloc in
        the C source) like today (user point 4). Built once and remembered; any failure -> None, named ONCE, never raises."""
        if self._alloc_tried:
            return self._alloc
        self._alloc_tried = True
        try:
            import torch

            self._alloc = torch.cuda.memory.CUDAPluggableAllocator(self.path, "fhpr_malloc_spill", "fhpr_free")
        except Exception as exc:  # noqa: BLE001 -- no pool: the caller stays on the old path (named once)
            if not self._said:
                logger.warning("%s allocator unavailable (%s): the old give-back path stays", MARK, exc)
                self._said = True
        return self._alloc

    def make_pool(self) -> Optional[Any]:
        """``torch.cuda.MemPool`` over allocator(); None when the allocator is not there. Never raises."""
        alloc = self.allocator()
        if alloc is None:
            return None
        try:
            import torch

            return torch.cuda.MemPool(alloc.allocator())
        except Exception:  # noqa: BLE001
            return None


def get(create: bool = True) -> Optional[RoomAlias]:
    """The process singleton; None when the switch is off or build/load fails (the unavailable line is said ONCE, then stays quiet).
    ``create=False`` only reads what exists."""
    obj = _SINGLETON["obj"]
    if obj is not None:
        return obj
    if not create or not enabled():
        return None
    path, how = build_allocator()
    if path is None:
        if not _SINGLETON["said"]:
            logger.warning("%s unavailable (%s): the old give-back path stays", MARK, how)
            _SINGLETON["said"] = True
        return None
    try:
        obj = RoomAlias(path)
    except OSError as exc:  # noqa: BLE001 -- CDLL raises OSError on a bad .so
        if not _SINGLETON["said"]:
            logger.warning("%s unavailable (%s): the old give-back path stays", MARK, exc)
            _SINGLETON["said"] = True
        return None
    _SINGLETON["obj"] = obj
    return obj


def total_bytes() -> int:
    """Registered bytes of the singleton's ranges; 0 without a singleton or without registered ranges. Creates NOTHING."""
    obj = _SINGLETON["obj"]
    if obj is None or obj._nr == 0:
        return 0
    return obj.total_bytes()


def live_bytes() -> int:
    obj = _SINGLETON["obj"]
    return obj.live_bytes() if obj is not None else 0


def free_bytes() -> int:
    obj = _SINGLETON["obj"]
    return obj.free_bytes() if obj is not None else 0


def usable_bytes(minblock: Optional[int] = None) -> int:
    """The singleton's usable room (see :meth:`RoomAlias.usable_bytes`); 0 without a singleton -- the call creates NOTHING
    (the pool side reads at its own boot, a cold reader stays on the plain driver figure). Reads the C table directly (not
    ``_nr``): a range that :meth:`RoomAlias.remove` only CUT keeps its sides -- they are room, and an approximated counter
    must not hide them."""
    obj = _SINGLETON["obj"]
    if obj is None:
        return 0
    try:
        return obj.usable_bytes(minblock)
    except Exception:  # noqa: BLE001 -- unreadable: no alias room counted
        return 0


#: formhp-roomalias-1111 B5: the pool side bumps this counter at every event that CAN free alias room (stage buffers freed,
#: pools dropped). The arena's busy latch from a refused hand-back hangs on the EVENT, not on a census: the latch records the
#: epoch, a moved epoch clears it -- no repeated live-block census per decision, no timer. Never raises, never blocks.
_EV: Dict[str, Any] = {"epoch": 0, "why": ""}


#: formhp-alias-busy-1112 F3: callables told about every pool-side event (``fn(why)``) -- the arena's wake: a give-back that stands on the busy latch asks again at the EVENT
#: (the executor requests a safe point) instead of at the next unrelated decision. Never a timer; a listener must not raise (it is guarded anyway).
_LISTENERS: list = []


def add_listener(fn: Any) -> None:
    """Register one event listener (idempotent per callable)."""
    if fn not in _LISTENERS:
        _LISTENERS.append(fn)


def note_event(why: str) -> None:
    """Mark one pool-side event: bump the epoch, remember ``why`` for the line and tell the listeners. Never raises."""
    try:
        _EV["epoch"] = int(_EV["epoch"]) + 1
        _EV["why"] = str(why)
    except Exception:  # noqa: BLE001 -- an instrument, never a refusal
        pass
    for fn in list(_LISTENERS):
        try:
            fn(str(why))
        except Exception:  # noqa: BLE001 -- a listener never breaks the pool side
            pass


_FREES_SEEN: Dict[str, int] = {"n": 0}


def note_frees_moved(why: str) -> bool:
    """formhp-alias-busy-1112 (review A4): ``fhpr_free`` -- a block handed back by ``empty_cache`` -- moves the C counter but calls no Python listener. At a point where the executor knows
    segments were just returned (the side empty_cache's result) it asks here: when ``fhpr_frees`` moved since the last ask, ONE event goes to the listeners (``note_event``). -> True when it
    did. Never raises."""
    try:
        obj = _SINGLETON["obj"]
        n = int(obj.frees()) if obj is not None else 0
        if n != int(_FREES_SEEN["n"]):
            _FREES_SEEN["n"] = n
            note_event(why)
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def epoch() -> int:
    """formhp-roomalias-1111 B5(1): the event counter -- the SUM of the C return-counter (fhpr_frees: every alias block that
    handed itself back moves it by itself) and the Python note_event counter. The arena's busy latch hangs on THIS: a freed
    pool block opens the latch without any manual note; no timer, no poll. Never raises."""
    tot = 0
    try:
        tot += int(_EV["epoch"])
    except Exception:  # noqa: BLE001 -- unreadable note counter: the C half alone still moves
        pass
    try:
        obj = _SINGLETON["obj"]
        if obj is not None:
            tot += int(obj.frees())
    except Exception:  # noqa: BLE001 -- old lib without the seam: the note counter alone
        pass
    return tot


def reset_for_tests() -> None:
    """Drop the singleton, the once-flag and the event counter (test isolation only)."""
    _SINGLETON["obj"] = None
    _SINGLETON["said"] = False
    _EV["epoch"] = 0
    _EV["why"] = ""
    _FREES_SEEN["n"] = 0
    del _LISTENERS[:]
