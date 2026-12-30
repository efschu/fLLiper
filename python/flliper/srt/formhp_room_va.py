# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 FORMHP-ROOM-VA: the 5090's lendable expert rows a second time, in ONE contiguous address range -- a prompt's buffers lie in them while nothing is unmapped.

WHY (the Qwen's operation of 7.-18.12., boot 410cbeae7e, 1 995 lends and 1 388 returns a decode waited for). A prompt borrows 1-8 GiB of the 5090's expert rows. Their
2-MiB pages were unmapped and given back to the driver before the pass and made anew behind it: 493 s of 756 s of all lends were the unmap, and a return waited a median 206 ms for the map-up,
84 % of it the driver's access right, 82 us a page however it is bundled. The decode stands still for all of it (it starts when every expert is back).
The way without a page change exists since 11.11. (formhp_room_alias, ArenaRows._alias_hold_for): the lent rows stay mapped and the pass pool allocates in them. It carried nothing behind the first
pass of a boot -- six weeks, unnoticed: a pool needs one contiguous range for its largest request, the arena is 192 separate allocations of 77 MiB, and an area below the largest request ever seen
is not held (``_alias_floor_bytes``).

WHAT. Every page of the arena has its own handle. ``cuMemRetainAllocationHandle`` gives the handle of a mapped page, ``cuMemMap`` maps it a second time at an address of this range (CUDA guide,
"virtual aliasing"; the 5090 did it on 8.11., same bytes, a write through one address seen through the other). The pages lie in the order in which the levels
of the arena free them, the level freed last first: what a lend takes is one contiguous piece. Design. Basalt needs none of this, its expert cache is one
allocation and the prompt's buffers are a pointer into its tail (prefill/lifecycle.cpp:190-200).

RULES
  * a page the arena really gives up must not stay mapped here -- the driver would never get it back. :meth:`drop` runs in front of EVERY unmap of the saver (ArenaRows._apply_plans_body and
    alias_release, the only two places that call it).
  * the order is the arena's level order at the time of :meth:`build`; the heat ladder must not change under it (HostKvElastic.refresh_ladder asks :func:`active`).
  * a page dropped here comes back only in :meth:`fill`, never inside a round.
  * a lend that kept nothing mapped says so (:func:`note_lend`): the way before this one was off for six weeks and the log did not tell.

Fremdprojekte: CUDA samples (vectorAddMMAP / memMapIPCDrv, the calls), vLLM CuMemAllocator (Apache-2.0, a pluggable allocator over own addresses -- the pool side here is formhp_room_alias),
Basalt (MIT, the idea: the prompt lives in the expert cache). Nothing ported."""
from __future__ import annotations

import bisect
import logging
import os
import time
from collections import deque
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-ROOM-VA"
ENV = "FLLIPER_FORMHP_ROOM_VA"
#: levels directly below the boot rows that get no second mapping: a wide pass takes about this much from the driver beside its pool (December: cut of the hold median 783, p90 1 112 MiB)
ENV_TOP = "FLLIPER_FORMHP_ROOM_VA_PLAIN_MIB"
ENV_CHECK = "FLLIPER_FORMHP_ROOM_VA_CHECK"
#: 1 = the driver gets of a lend what it is short of for the pass, 0 = the levels of ENV_TOP, always
ENV_NEED = "FLLIPER_FORMHP_ROOM_VA_NEED"
MIB = 1 << 20
#: what a pass takes from the driver beside its pool, by its width (upper edge): the last ``KEEP`` passes of a width are asked, from ``SURE`` on they are believed (:func:`beside_bytes`)
EDGES, KEEP, SURE = (256, 512, 1024, 2048, 4096, 8192, 12288, 1 << 62), 16, 3
BESIDE: Dict[int, Deque[int]] = {}
#: the lowest level a lend reaches: a room takes at most 85 % of the arena (Basalt's plan_lend ceiling, formhp_chunk_fit)
LEND_MOST = 0.86


def on() -> bool:
    """``FLLIPER_FORMHP_ROOM_VA`` (default ON). Read at every lend: 0 = the next lend unmaps as before, whatever stands here (the first one takes its pages out of the range as well, and none
    comes back while it is off). A lend that stands goes home the way it was made, whatever the switches say by then. Back to 1: the pages return while nothing runs (:meth:`RoomVa.missing`)."""
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def check_on() -> bool:
    """``FLLIPER_FORMHP_ROOM_VA_CHECK=1`` (on in the first run on the device): a lend fills the scales of the lent experts with "not a number" and keeps them out of the pass pool --
    any kernel that computes with a lent expert gives no finite result, at once. Costs the scales' share of a lend (a ninth); a pass gets that much narrower."""
    return str(os.environ.get(ENV_CHECK, "0") or "0").strip().lower() in ("1", "true", "on", "yes")


def plain_mib() -> int:
    try:
        return max(0, int(float(os.environ.get(ENV_TOP, "") or 1200)))
    except ValueError:
        return 1200


def by_need() -> bool:
    """``FLLIPER_FORMHP_ROOM_VA_NEED`` (default ON; read at every lend): the range goes up to the arena's top, and a lend unmaps from the top down only what the driver is short of for the pass that comes
    (:func:`beside_bytes` + the card's floor - what the driver has). 0: :func:`plain_mib` under the top go to the driver at every lend, also where it has enough."""
    return str(os.environ.get(ENV_NEED, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def top_mib() -> int:
    """So much under the arena's top is never kept mapped."""
    return 0 if by_need() else plain_mib()


def note_beside(rows: int, nbytes: int) -> None:
    """A prompt's pass of ``rows`` rows has ended: so much more than its pool it took from the driver (``ChunkFit._note_took_pool``)."""
    e = next(x for x in EDGES if int(rows) <= x)
    BESIDE.setdefault(e, deque(maxlen=KEEP)).append(max(0, int(nbytes)))


def beside_bytes(rows: int) -> Tuple[int, int]:
    """What the driver must have for a pass of up to ``rows`` rows beside its pool: the most the last passes of its width and of the narrower ones took (a wider pass takes no less). Until ``SURE`` passes of its width have
    ended it is never less than :func:`plain_mib`. -> (bytes, passes of its width that were asked)

    Over 1 787 passes of a running Qwen (6c092b03fc's base) 45 took more than this said, by 342 MiB at the most: less than the floor that is left free on top (400)."""
    e = next(x for x in EDGES if int(rows) <= x)
    seen = len(BESIDE.get(e, ()))
    most = max((max(v) for x, v in list(BESIDE.items()) if x <= e and v), default=0)
    return (most if seen >= SURE else max(most, plain_mib() * MIB)), seen


class RoomFault(BaseException):
    """A lent place in use, or an expert that never came home to its place. Not an ``Exception``: the hooks around the return and the pass survive those by design, and this must end the server
    instead of answering with a buffer's bytes."""


class Driver:
    """The driver calls of this module over formhp_vram_mapper's one ctypes layer. Tests inject the same methods."""

    def __init__(self, ordinal: int = 0):
        import ctypes

        from flliper.srt.formhp_vram_mapper import VmmDriver

        self._ct, self._d = ctypes, VmmDriver()
        self._d.mark = MARK
        self._dev = self._d.device(ordinal)
        L, u64 = self._d.lib, ctypes.c_ulonglong
        L.cuMemRetainAllocationHandle.argtypes = [ctypes.POINTER(u64), ctypes.c_void_p]

    def reserve(self, size: int, align: int) -> int:
        return self._d.reserve(size, align)

    def alias(self, src: int, dst: int, size: int) -> None:
        """The page(s) mapped at ``src`` (one handle, ``size`` bytes) mapped a second time at ``dst``. The handle taken here is given back at once: the mapping keeps the memory."""
        h = self._ct.c_ulonglong(0)
        self._d._ok(self._d.lib.cuMemRetainAllocationHandle(self._ct.byref(h), int(src)), "cuMemRetainAllocationHandle")
        try:
            self._d.map(dst, size, int(h.value))
        finally:
            self._d.release(int(h.value))

    def access(self, dst: int, size: int) -> None:
        self._d.set_access(dst, size, self._dev)

    def unmap(self, dst: int, size: int) -> None:
        self._d.unmap(dst, size)

    def free(self, dst: int, size: int) -> None:
        self._d.address_free(dst, size)

    def free_bytes(self) -> int:
        import torch

        return int(torch.cuda.mem_get_info()[0])


def cells_by_level(arena: Any, k_lo: int, k_hi: int) -> List[Tuple[int, int, int, int]]:
    """``(level, allocation base, lo, hi)`` of every page the arena frees between level ``k_hi`` and ``k_lo``: a page of level k is mapped at k and gone at k - 1. The last level freed comes first."""
    out: List[Tuple[int, int, int, int]] = []
    for b, size, ms in arena._allocs:
        rows = {k: tuple(int(arena.rows_of(t.layer, k)) for t in ms) for k in range(int(k_lo), int(k_hi) + 1)}
        for k in range(int(k_hi), int(k_lo), -1):
            if rows[k] == rows[k - 1]:
                continue
            below = set(arena._plan(size, ms, k - 1))
            out.extend((k, int(b), int(lo), int(hi)) for lo, hi in arena._plan(size, ms, k) if (lo, hi) not in below)
    out.sort()
    return out


class RoomVa:
    """One boot's second mapping. ``build`` and ``fill`` off the round path; ``images`` and ``drop`` are dictionary walks."""

    def __init__(self, drv: Any, align: int = 2 * MIB):
        self.drv, self.align = drv, int(align)
        self.base = self.size = 0
        #: allocation base -> (sorted cell starts, {start: (offset in the range, bytes, level)})
        self._cells: Dict[int, Tuple[List[int], Dict[int, Tuple[int, int, int]]]] = {}
        self._bases: List[int] = []
        self._there: Dict[int, Tuple[int, int]] = {}          # arena address of a page -> (address here, bytes), only the pages mapped here NOW
        #: ``k_hi`` = the level the range is WANTED to; its address space goes on to the highest level the arena can ever stand at (:meth:`build`), so it follows the arena up without moving
        self.k_lo = self.k_hi = 0
        self.k_plain = 0                                      # .. and where it ends for a lend that gives the driver always the same (:func:`plain_mib`), by the arena's height when nothing ran
        self._pages: Dict[int, int] = {}                      # level -> pages it has
        self._here: Dict[int, int] = {}                       # level -> how many of them are mapped here now
        self._memo: Dict[Tuple[Tuple[int, int], ...], Optional[List[Tuple[int, int]]]] = {}
        self.stats: Dict[str, float] = {"built": 0, "dropped": 0, "refilled": 0, "ms": 0.0, "failed": 0}

    # -- making it --------------------------------------------------------------------------------------------------------
    def build(self, arena: Any, k_lo: int, k_hi: int, slice_cells: int = 512, k_end: Optional[int] = None) -> int:
        """Reserve the range and map every page freed between ``k_hi`` and ``k_lo``; the pages of the levels up to ``k_end`` get their addresses behind them and are mapped when the arena has them
        (:meth:`missing`). -> bytes mapped. Raises with nothing left behind."""
        cells = cells_by_level(arena, k_lo, max(int(k_hi), int(k_end or 0)))
        if not any(c[0] <= int(k_hi) for c in cells):
            return 0
        off, by = 0, {}
        for lvl, b, lo, hi in cells:
            by.setdefault(b, {})[lo] = (off, hi - lo, lvl)
            self._pages[lvl] = self._pages.get(lvl, 0) + 1
            off += hi - lo
        self.size = off
        self.base = int(self.drv.reserve(off, self.align))
        self._cells, self._bases = {b: (sorted(d), d) for b, d in by.items()}, sorted(by)
        self.k_lo, self.k_hi = int(k_lo), int(k_hi)
        first = [(b + lo, hi - lo) for k, b, lo, hi in cells if k <= int(k_hi)]
        try:
            got = self.fill(first, slice_cells)
        except BaseException:
            self.close()
            raise
        self.stats["built"] = len(first)
        return got

    def _cell(self, addr: int) -> Optional[Tuple[int, int, int, int]]:
        """(allocation base, offset here, bytes, level) of the page that starts at the arena address ``addr``."""
        for b, (_s, d) in self._cells.items():
            got = d.get(int(addr) - b)
            if got is not None:
                return (b, *got)
        return None

    def lacks(self, top: Optional[int] = None) -> int:
        """How many pages of the levels up to ``top`` (``k_hi``) are not here: :meth:`missing` without the walk -- the idle loop asks every iteration."""
        top = self.k_hi if top is None else int(top)
        return sum(n - self._here.get(k, 0) for k, n in self._pages.items() if k <= top)

    def missing(self, top: Optional[int] = None) -> List[Tuple[int, int]]:
        """These pages, the lowest level first."""
        top = self.k_hi if top is None else int(top)
        out = [(k, o, b + lo, n) for b, (_s, d) in self._cells.items() for lo, (o, n, k) in d.items() if k <= top and b + lo not in self._there]
        out.sort()
        return [(a, n) for _k, _o, a, n in out]

    def reaches(self) -> int:
        """The highest level up to which every page is here, from the lowest on."""
        k = int(self.k_lo)
        for lvl in sorted(self._pages):
            if lvl > int(self.k_hi) or self._here.get(lvl, 0) < self._pages[lvl]:
                break
            k = lvl
        else:
            k = int(self.k_hi)
        return k

    def run(self, k: int, end: int) -> Tuple[int, int]:
        """The longest row of levels above ``k``, up to ``end``, of which every page is here. -> (the level it lies above, its highest one); two equal ones: there is none."""
        k, end, best = max(int(k), int(self.k_lo)), int(end), (int(k), int(k))
        a = k
        for lvl in range(k + 1, end + 1):
            if self._here.get(lvl, 0) < self._pages.get(lvl, 0):
                a = lvl
            elif lvl - a > best[1] - best[0]:
                best = (a, lvl)
        return best

    def fill(self, pages: Iterable[Tuple[int, int]], slice_cells: int = 512) -> int:
        """Map ``pages`` ((arena address, bytes); mapped in the arena now) here too, the access right a contiguous piece at a time. -> bytes. A page that fails leaves the ones before it usable."""
        t0, todo, lvl = time.perf_counter(), [], {}
        for a, n in pages:
            c = self._cell(a)
            if c is not None and int(a) not in self._there:
                todo.append((c[1], int(a), int(n)))
                lvl[int(a)] = c[3]
        todo.sort()
        done = 0
        for i in range(0, len(todo), max(1, int(slice_cells))):
            part, mapped = todo[i:i + max(1, int(slice_cells))], []
            try:
                for o, a, n in part:
                    self.drv.alias(a, self.base + o, n)
                    mapped.append((o, a, n))
                for lo, hi in _runs((o, o + n) for o, _a, n in part):
                    self.drv.access(self.base + lo, hi - lo)
            except BaseException:
                self.stats["failed"] += 1
                for o, _a, n in mapped:                    # no access right, or half a slice: these pages are not here
                    self.drv.unmap(self.base + o, n)
                raise
            for o, a, n in part:
                self._there[a] = (self.base + o, n)
                self._here[lvl[a]] = self._here.get(lvl[a], 0) + 1
                done += n
            self._memo.clear()
        self.stats["ms"] += (time.perf_counter() - t0) * 1e3
        self.stats["refilled"] += len(todo)
        return done

    def close(self) -> None:
        for _a, (p, n) in sorted(self._there.items()):
            self.drv.unmap(p, n)
        self._there.clear()
        self._memo.clear()
        if self.base:
            self.drv.free(self.base, self.size)
        self._cells, self._bases, self.base, self.size, self._pages, self._here = {}, [], 0, 0, {}, {}

    # -- using it ---------------------------------------------------------------------------------------------------------
    def base_of(self, addr: int) -> int:
        """The allocation of the arena the address lies in (the ones that have pages here)."""
        i = bisect.bisect_right(self._bases, int(addr)) - 1
        return self._bases[i] if i >= 0 else -1

    def bytes_here(self) -> int:
        return sum(n for _p, n in self._there.values())

    def whole(self, b: int, lo: int, hi: int) -> bool:
        """Is every page of ``[lo, hi)`` of the allocation ``b`` mapped here?"""
        return self._walk(b, lo, hi) is not None

    def _walk(self, b: int, lo: int, hi: int) -> Optional[List[Tuple[int, int]]]:
        got = self._cells.get(int(b))
        if got is None:
            return None
        starts, d = got
        out, cur, i = [], int(lo), bisect.bisect_left(starts, int(lo))
        while cur < int(hi):
            if i >= len(starts) or starts[i] != cur:
                return None
            here = self._there.get(int(b) + cur)
            if here is None:
                return None
            out.append((here[0], here[0] + here[1]))
            cur, i = cur + d[starts[i]][1], i + 1
        return out if cur == int(hi) else None

    def images(self, ranges: Sequence[Tuple[int, int]]) -> Optional[List[Tuple[int, int]]]:
        """The arena ranges ``(address, bytes)`` as ranges of this mapping, contiguous ones joined; None when one page of them is not here."""
        key = tuple((int(a), int(n)) for a, n in ranges)
        if key not in self._memo:
            if len(self._memo) >= 16:
                self._memo.clear()
            self._memo[key] = self._images(key)
        got = self._memo[key]
        return None if got is None else list(got)

    def _images(self, ranges: Sequence[Tuple[int, int]]) -> Optional[List[Tuple[int, int]]]:
        out: List[Tuple[int, int]] = []
        for a, n in ranges:
            b = self.base_of(a)
            got = self._walk(b, int(a) - b, int(a) - b + int(n)) if b >= 0 else None
            if got is None:
                return None
            out.extend(got)
        return [(lo, hi - lo) for lo, hi in _runs(out)]

    def drop(self, b: int, keep: Sequence[Tuple[int, int]]) -> int:
        """In front of the saver's ``set_spans(b, keep)``: every page of the allocation that is not wholly inside a kept range leaves this mapping. -> bytes."""
        got = self._cells.get(int(b))
        if got is None:
            return 0
        (starts, d), gone = got, 0
        cur = starts[0] if starts else 0
        for lo, hi in _runs((int(x), int(y)) for x, y in keep) + [(1 << 62, 1 << 62)]:
            for i in range(bisect.bisect_left(starts, cur), bisect.bisect_left(starts, lo)):      # the pages between two kept pieces
                here = self._there.pop(int(b) + starts[i], None)
                if here is not None:
                    self._here[d[starts[i]][2]] -= 1
                    self.drv.unmap(here[0], here[1])
                    gone += here[1]
                    self.stats["dropped"] += 1
            cur = max(cur, hi)
        if gone:
            self._memo.clear()
        return gone


class Through:
    """The alias' allocator (formhp_room_alias.RoomAlias) for ranges of the arena that lie in ``rv``: what it registers, cuts and counts are the ranges of the second mapping."""

    def __init__(self, alias: Any, rv: RoomVa, skip: Iterable[int] = ()):
        self._alias, self._rv, self._skip = alias, rv, frozenset(int(b) for b in skip)

    def _im(self, ranges: Sequence[Tuple[int, int]]) -> Optional[List[Tuple[int, int]]]:
        return self._rv.images(ranges if not self._skip else [r for r in ranges if self._rv.base_of(r[0]) not in self._skip])

    def add(self, ranges: Sequence[Tuple[int, int]]) -> int:
        im = self._im(ranges)
        return -1 if im is None else self._alias.add(im, join=True) if im else 0          # (the next lend of the same room lies right below the one before)

    def remove(self, ranges: Sequence[Tuple[int, int]]) -> int:
        im = self._im(ranges)
        return 16 if im is None else self._alias.remove(im) if im else 0          # (EBUSY: nothing changed, the caller asks again)

    def live_in(self, ranges: Sequence[Tuple[int, int]]) -> int:
        im = self._im(ranges)
        return -1 if im is None else self._alias.live_in(im)         # (unreadable = busy)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._alias, name)


# -- the scales of a lent place ---------------------------------------------------------------------------------------------------
def _side_stream(dev: Any) -> Any:
    import torch

    st = _SIDE.get(str(dev))
    if st is None:
        st = _SIDE[str(dev)] = torch.cuda.Stream(device=dev)
    return st


_SIDE: Dict[str, Any] = {}


def _is_f8(v: Any) -> bool:
    return "float8" in str(v.dtype)


def poison(views: Sequence[Any]) -> int:
    """Every row of ``views`` "not a number" (fp8 e4m3fn has one pattern, 0x7f), waited for: whoever writes these rows next writes behind it. -> rows"""
    import torch

    if not views:
        return 0
    cuda = views[0].device.type == "cuda"
    ctx = torch.cuda.stream(_side_stream(views[0].device)) if cuda else _Null()
    with ctx, torch.no_grad():
        for v in views:
            v.view(torch.uint8).fill_(0x7F) if _is_f8(v) else v.fill_(float("nan"))
    if cuda:
        _side_stream(views[0].device).synchronize()
    return sum(int(v.shape[0]) for v in views)


def not_finite(views: Sequence[Any]) -> List[Any]:
    """A row of flags a view (numpy bool): the rows with a value that is not finite. One read of the card for all of them."""
    import torch

    if not views:
        return []
    cuda = views[0].device.type == "cuda"
    ctx = torch.cuda.stream(_side_stream(views[0].device)) if cuda else _Null()
    with ctx, torch.no_grad():
        flags = [((v.view(torch.uint8) & 0x7F) == 0x7F if _is_f8(v) else ~torch.isfinite(v)).reshape(int(v.shape[0]), -1).any(dim=1) for v in views]
        all_ = torch.cat(flags).cpu().numpy()
    out, at = [], 0
    for v in views:
        out.append(all_[at:at + int(v.shape[0])])
        at += int(v.shape[0])
    return out


class _Null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *a: Any) -> None:
        return None


# -- what it carried, and when it did not ---------------------------------------------------------------------------------------
#: lends of a room so far, the ones that kept nothing mapped by their reason, bytes; ``said`` = reason -> (when its line came last, how many since)
LENDS: Dict[str, Any] = {"n": 0, "bytes": 0, "held": 0, "bare": {}, "said": {}}
SAY_EVERY_S = 60.0


def note_lend(asked: int, held: int, why: str) -> None:
    """One lend of a room: ``asked`` bytes taken from the experts, ``held`` of them still mapped for the pass pool. A lend that holds nothing says why, a line a minute and reason with the count
    (such a thing must not be off for six weeks again without anybody seeing it)."""
    L = LENDS
    L["n"], L["bytes"], L["held"] = L["n"] + 1, L["bytes"] + int(asked), L["held"] + int(held)
    if held > 0 or asked <= 0:
        return
    why = why or "unknown"
    L["bare"][why] = L["bare"].get(why, 0) + 1
    now, (t, n) = time.monotonic(), L["said"].get(why, (-1e18, 0))
    if now - t < SAY_EVERY_S:
        L["said"][why] = (t, n + 1)
        return
    L["said"][why] = (now, 0)
    logger.warning("%s this room lend of %d MiB kept NOTHING mapped: %s (%d more since the last line; %d of %d lends so far kept nothing) -- its pages went to the driver and are made anew at the "
                   "return, ~0.1 ms each", MARK, int(asked) >> 20, why, n, sum(L["bare"].values()), L["n"])


def text() -> str:
    L = LENDS
    return "room_va=lends:%d,held_pct:%.0f,bare:%s" % (L["n"], 100.0 * L["held"] / max(1, L["bytes"]), "+".join(f"{k.split(' ')[0]}:{v}" for k, v in sorted(L["bare"].items())) or "0")


def reset_for_tests() -> None:
    BESIDE.clear()
    LENDS.update(n=0, bytes=0, held=0, bare={}, said={})


def _runs(ranges: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for lo, hi in sorted(ranges):
        if out and out[-1][1] == lo:
            out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return out
