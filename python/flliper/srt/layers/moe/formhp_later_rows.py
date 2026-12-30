# SPDX-License-Identifier: Apache-2.0
"""FORMHP-LATER-ROWS: rows of the experts' shared file in host RAM (``formhp_peer_cold.ColdShare``) that get their memory while the server runs, and give it back.

WHY. A partner card can leave the running server: its experts then live in RAM, where the processor computes them and every card can fetch them. The file is made at the start, every process maps it at an address of its
own, and copies name a row by its place in the file. So it cannot grow, and a second file would be one nobody's copies know.

WHAT. Behind the rows the start fills, the file has an area for every partner card, as large as the experts it is born with, a stretch a layer. A file of shared memory takes no RAM where nobody has written: the areas
cost addresses and nothing else. The rows the start fills, their places and their registrations are what they are without this.

    bring(card, need)    the pages, in small steps, by threads of their own; :class:`Short` or :class:`Stopped`, and nothing is left behind
    hold / let_go        every process: its own driver is told of the area, or forgets it, a few rows at a time: whoever launches a round asks the same driver. What it does not take stays readable, through its staging
                         buffer. Forgetting waits until the card is EMPTY: on a partner card the round loop does it, between two rounds (``formhp_card_orders``)
    rows(card, need)     the host, between two rounds: they are rows of the CPU tier like all others, empty
    close(card)          nobody new comes into them; :meth:`empty` = nobody lives there any more
    back(card)           the pages go back, once EVERY process has let go of them: a page a driver holds stays with it, whatever becomes of the file

The pages are small ones on purpose: for a large one the kernel may stop and move others about, while rounds run.

``FLLIPER_FORMHP_LATER_ROWS`` (default 1, read at the start; 0 = no areas, no card can leave). ``FLLIPER_FORMHP_CARDS_KEEP_GIB`` (default 8): so much RAM stays free, or the card does not leave. Nothing third-party: hole punching and populating are the kernel's (madvise(2))."""
from __future__ import annotations

import ctypes
import json
import logging
import mmap
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, peer_seat

logger = logging.getLogger(__name__)

MARK, ENV = "FORMHP-LATER-ROWS", "FLLIPER_FORMHP_LATER_ROWS"
#: (also in the switch file, read when a card is to leave)
ENV_KEEP, KEEP_GIB = "FLLIPER_FORMHP_CARDS_KEEP_GIB", 8.0
HOLD, LET_GO = "later_hold", "later_let_go"
#: rows a layer more than the card has experts at the start: one that is on its way to it when it leaves, and the card's free one
SPARE = 2
PAGE, HUGE, PIECE = mmap.PAGESIZE, 2 << 20, 16 << 20
#: bytes the driver is told of in one call: 40 ms a GiB to tell it, and to forget them it waits until the card is empty, every time, however few they are
KNOWN = 512 << 20
THREADS = 4
MADV_REMOVE, MADV_NOHUGEPAGE, MADV_POPULATE_WRITE, MLOCK_ONFAULT = 9, 15, 23, 1

Areas = Dict[int, Dict[int, Tuple[int, int]]]                # {card: {layer: (offset in the file, rows)}}
Ranges = List[Tuple[int, int]]                               # [(offset in the file, bytes)]


class Short(RuntimeError):
    """There is not that much RAM."""


class Stopped(RuntimeError):
    """Whoever asked for it does not want it any more."""


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _up(n: int, a: int) -> int:
    return (int(n) + a - 1) // a * a


def experts_of(tables: Any, cards: Sequence[int]) -> Dict[int, Dict[int, int]]:
    """{card's tier: {layer: experts}} by the tables of the start."""
    T = np.asarray(tables.tier_of)
    return {int(t): {l: int(n) for l, n in enumerate((T == int(t)).sum(axis=1)) if n} for t in cards}


def step_of(layout: Mapping[str, Any], l: int) -> int:
    """Bytes from one row of an area to the next: a row begins on a page, so no row lies across two registrations -- a copy over two of them is no page-locked one to the driver."""
    return _up(int(layout["regions"][l][4]), PAGE)


def rows_more(rows: Mapping[int, int], experts: Mapping[int, Mapping[int, int]], most: int) -> Dict[int, Dict[int, int]]:
    """{card: {layer: rows}} of the areas. ``rows`` = the rows each layer has anyway; ``most`` = the experts of a layer, for so many rows the processor's tables are made."""
    out: Dict[int, Dict[int, int]] = {}
    for l in sorted(rows):
        want = {t: int(e[l]) for t, e in sorted(experts.items()) if e.get(l)}
        spare = max(0, min(SPARE, (int(most) - int(rows[l]) - sum(want.values())) // max(1, len(want))))
        for t, n in want.items():
            if int(rows[l]) + sum(want.values()) <= int(most):
                out.setdefault(t, {})[l] = n + spare
    return out


def rows_for(layout: Mapping[str, Any], card: int, experts: Mapping[int, int]) -> Dict[int, int]:
    """{layer: rows to borrow} for a card on which ``experts`` = {layer: experts} live: :data:`SPARE` more than they are, as far as the area goes. As many as they are is too few where another card gives somebody up meanwhile:
    one whose buffer row is taken, in a layer whose rows in RAM are all in use. It takes a borrowed row, and the last one of this card finds none, for good: DeepSeek-V4.1, 1 966 rows for the 1 966 of a V100, two of the first
    3080's went into them, two of the V100's stayed, and after a minute the card was told to stay."""
    area = (layout.get("later") or {}).get(int(card)) or {}
    return {int(l): max(int(n), min(int(n) + SPARE, int(area[l][1]) if l in area else 0)) for l, n in experts.items() if n}


class Passing(Dict[int, Set[int]]):
    """{layer: rows in RAM that will be gone again when a card comes back}, the driver's ``cpu_rows_passing``. Everybody may live there. But nobody from there goes into a LENT row of a card (formhp_lend_rows,
    formhp_partner_lend): his row in RAM would be his standby, with his bytes, for as long as he lives on that card, and a prompt sends him back onto it without a copy."""

    def __init__(self) -> None:
        super().__init__()
        self._at: Optional[np.ndarray] = None

    def note(self, l: int, rows: Sequence[int], on: bool) -> None:
        now = self.get(int(l), set()) | set(rows) if on else self.get(int(l), set()) - set(rows)
        self.pop(int(l), None)
        if now:
            self[int(l)] = now
        self._at = None

    def there(self, T: np.ndarray, cpu_row: np.ndarray, cpu_tier: int) -> np.ndarray:
        """[layers, experts]: who lives in such a row."""
        at = self._at
        if at is None:
            at = np.zeros((len(T), max(max(r) for r in self.values()) + 2), np.bool_)          # (the last column: whoever has no row, or one behind these)
            for l, rows in self.items():
                at[l, sorted(rows)] = True
            self._at = at
        R = np.asarray(cpu_row)
        return (np.asarray(T) == int(cpu_tier)) & at[np.arange(len(at))[:, None], np.where((R >= 0) & (R < at.shape[1]), R, at.shape[1] - 1)]


def passing(drv: Any, T: np.ndarray, cpu_row: np.ndarray, cpu_tier: int) -> Optional[np.ndarray]:
    """[layers, experts]: who lives in a row that will be gone again; None = nobody does, every card is in."""
    p = getattr(drv, "cpu_rows_passing", None)
    return p.there(T, cpu_row, cpu_tier) if p else None


def wanted(model_dir: str) -> bool:
    """A model whose cards may leave: DeepSeek-V4.1 with GGUF experts, whose rows in RAM are all there is to an expert, as they lie on a card."""
    from flliper.srt import formhp_expert_format as EF

    if not on() or not model_dir or str(getattr(EF.current(), "name", "")) != "gguf":
        return False
    try:
        with open(os.path.join(model_dir, "config.json")) as f:
            return (json.load(f).get("architectures") or [""])[0] == "DeepseekV41ForCausalLM"
    except (OSError, ValueError):
        return False


def at_start(tables: Any, cpu: Mapping[int, Sequence[Any]], model_dir: str) -> Optional[Dict[int, Dict[int, int]]]:
    """The host, in front of the file: how many rows its areas get (:func:`rows_more`). None = none; whatever goes wrong is told and none, too: the start does without."""
    try:
        if not wanted(model_dir):
            return None
        T = np.asarray(tables.tier_of)
        cards = [int(t) for t in np.unique(T) if int(t) not in (TIER_HOST, TIER_CPU) and peer_seat(int(t)) is not None]
        more = rows_more({l: len(v) for l, v in cpu.items()}, experts_of(tables, cards), int(T.shape[1]))
        logger.info("%s areas for the experts of a card that leaves: %s (%s=0 = none); they take no RAM until then", MARK, ", ".join(f"card tier {t} {sum(n.values())} rows" for t, n in more.items()) or "none", ENV)
        return more or None
    except Exception as exc:  # noqa: BLE001 -- the file is made without them, no card can leave
        logger.warning("%s no areas in this start: %s: %s", MARK, type(exc).__name__, str(exc)[:200])
        return None


def lay_out(regions: Mapping[int, Sequence[Any]], end: int, more: Mapping[int, Mapping[int, int]]) -> Tuple[Areas, int]:
    """-> (the areas behind ``end``, the end of the last). ``regions`` = the layout's: {layer: (offset, rows, gate / up shape, down shape, bytes a row)}."""
    at, areas = _up(end, HUGE), {}                           # type: int, Areas
    for t in sorted(more):
        for l in sorted(more[t]):
            if l in regions:
                areas.setdefault(int(t), {})[int(l)] = (at, int(more[t][l]))
                at = _up(at + int(more[t][l]) * _up(int(regions[l][4]), PAGE), HUGE)
    return areas, (at if areas else int(end))


def ranges(layout: Mapping[str, Any], card: int, need: Mapping[int, int]) -> Ranges:
    """The stretches of ``card``'s area for the first ``need[layer]`` rows of each layer, whole rows, :data:`KNOWN` bytes of them at the most (or one row)."""
    out = []
    for l, (at, n) in sorted(((layout.get("later") or {}).get(int(card)) or {}).items()):
        k = int(need.get(l, 0))
        if k > n:
            raise ValueError(f"layer {l}: {k} rows for card tier {card}, its area has {n}")
        step = step_of(layout, l) if k else 1
        some = max(1, KNOWN // step)
        out += [(at + r * step, min(some, k - r) * step) for r in range(0, k, some)]
    return out


def nbytes(layout: Mapping[str, Any], card: int, need: Mapping[int, int]) -> int:
    return sum(n for _at, n in ranges(layout, card, need))


def small_pages(mm: Any, layout: Mapping[str, Any]) -> None:
    """Behind the mapping of the file, in every process."""
    a, b = int(layout["size"]), int(layout.get("map_size", layout["size"]))
    if b > a:
        try:
            mm.madvise(MADV_NOHUGEPAGE, _up(a, PAGE), b - _up(a, PAGE))
        except (OSError, AttributeError) as exc:             # (a kernel without large pages has none to refuse)
            logger.info("%s large pages are not kept out of the areas: %s", MARK, exc)


# ---- one process and its driver --------------------------------------------------------------------------------------------------------------------------
_HELD: Dict[Tuple[int, int], Ranges] = {}                    # (the mapping's address, card) -> what this process has registered of its area
_HELD_LOCK = threading.Lock()


def hold(share: Any, card: int, need: Mapping[int, int], register: Optional[Callable[[int, int], bool]] = None, free: Optional[Callable[[], int]] = None) -> Dict[str, Any]:
    """This process's card is told of the area: from here on it copies out of it and into it by itself. A layer at a time, so that nobody else who asks the driver waits long, and only as far as the driver has room beside
    what is still to come. -> {"bytes", "of", "ranges", "why"}: ``why`` = what kept the rest out ("" = all of it)."""
    if register is None:
        from flliper.srt.layers.moe.formhp_transport import register_host_range as register
    if free is None:
        free = lambda: _room_for(card)  # noqa: E731
    base, some = int(share.base_ptr()), ranges(share.layout, card, need)
    key, why = (base, int(card)), ""
    with _HELD_LOCK:
        have = _HELD.setdefault(key, [])
        room = int(free())
        for at, n in some:
            if (at, n) in have:
                continue
            if n > room:
                why = f"this card's driver has room for {max(0, room) / 2**30:.2f} GiB more"
                break
            if not register(base + at, n):
                why = "the driver refused"
                break
            have.append((at, n))
            room -= n
        got = sum(n for _at, n in have)
    of = sum(n for _at, n in some)
    (logger.warning if why else logger.info)("%s this card holds %.2f of the %.2f GiB of card tier %d's area%s", MARK, got / 2**30, of / 2**30, int(card),
                                             f": {why}; copies of the others go through the driver's own buffer" if why else "")
    return {"bytes": got, "of": of, "ranges": len(_HELD[key]), "why": why}


def _room_for(card: int) -> int:
    """What this process's driver may be told of now, so that it takes the memory of every card that is out when that comes back (``formhp_card_leave.may_borrow``): that is seen through a registration, or not at all, while a row
    in RAM it does not know is only slower."""
    from flliper.srt.formhp_pd_room import _driver_free
    from flliper.srt.layers.moe import formhp_card_leave as CL

    p = CL.HERE["paths"]
    p = p() if callable(p) else p
    return int(_driver_free()) if p is None else CL.may_borrow(p, peer_seat(int(card)), int(_driver_free()), held())


def held() -> Dict[int, int]:
    """{card's seat: bytes of the RAM its experts have borrowed that this process's driver knows}"""
    out: Dict[int, int] = {}
    for (_base, card), some in list(_HELD.items()):
        out[peer_seat(card)] = out.get(peer_seat(card), 0) + sum(n for _at, n in list(some))
    return out


def letting_go(share: Any, card: int, unregister: Optional[Callable[[int], Any]] = None, known: Optional[Callable[[int, int], bool]] = None) -> Iterator[None]:
    """The reverse, before the pages go back, a stretch a step. Raises where the driver keeps one: then they may not. (A second call asks for what the first left.) Its value: {"bytes"}."""
    if unregister is None:
        from flliper.srt.layers.moe.formhp_transport import unregister_host_range as unregister
    if known is None:
        known = _pinned
    base, n = int(share.base_ptr()), 0
    have = _HELD.get((base, int(card)), [])
    while have:
        with _HELD_LOCK:
            at, size = have[-1]
            unregister(base + at)
            if known(base + at, size):
                raise RuntimeError(f"the driver still holds {size / 2**20:.0f} MiB at {at:#x} of the file")
            have.pop()
        n += size
        yield
    _forget_near(base, ranges_of_area(share.layout, card))
    return {"bytes": n}


def let_go(share: Any, card: int, before: Callable[[], Any] = lambda: None, **driver: Any) -> Dict[str, Any]:
    """:func:`letting_go` in one go; ``before()`` in front of every step (the host: ``formhp_blocking_sync.nothing_owed``)."""
    steps = letting_go(share, card, **driver)
    while True:
        before()
        try:
            next(steps)
        except StopIteration as end:
            return end.value


def ranges_of_area(layout: Mapping[str, Any], card: int) -> Ranges:
    return ranges(layout, card, {l: n for l, (_at, n) in ((layout.get("later") or {}).get(int(card)) or {}).items()})


def _pinned(at: int, _n: int) -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    from flliper.srt.formhp_pin_lock import pinned_by_cuda

    return bool(pinned_by_cuda(at))


def _forget_near(base: int, some: Ranges) -> None:
    """FORMHP-RAM-FAR remembers which rows the driver knows; these it does not any more."""
    import sys

    m = sys.modules.get("flliper.srt.layers.moe.formhp_ram_far")
    near = getattr((getattr(m, "_MINE", None) or {}).get("far"), "_near", None)
    if near:
        for a in [a for a in list(near) if any(base + at <= a < base + at + n for at, n in some)]:
            near.discard(a)


# ---- the host --------------------------------------------------------------------------------------------------------------------------------------------
class Memory:
    """The kernel's part: pages for a stretch of the mapping, and back."""

    def __init__(self) -> None:
        self.libc = ctypes.CDLL(None, use_errno=True)

    def _call(self, name: str, at: int, n: int, *more: int) -> int:
        """-> 0 or the error's number (the interpreter's lock is off meanwhile)."""
        return 0 if getattr(self.libc, name)(ctypes.c_void_p(at), ctypes.c_size_t(n), *(ctypes.c_int(m) for m in more)) == 0 else ctypes.get_errno()

    def lock(self, at: int, n: int) -> None:
        self._call("mlock2", at, n, MLOCK_ONFAULT)           # (a page's mark for the kernel's compaction, FORMHP-PIN-LOCK; without it they are pages all the same)

    def bring(self, at: int, n: int) -> None:
        err = self._call("madvise", at, n, MADV_POPULATE_WRITE)
        if err:
            raise Short(f"the kernel gives no pages: {os.strerror(err)}")

    def back(self, at: int, n: int) -> None:
        for _ in range(20):                                  # (FORMHP-PIN-LOCK's thread may be marking this very stretch: a marked one is not given back)
            self._call("munlock", at, n)
            err = self._call("madvise", at, n, MADV_REMOVE)
            if not err:
                return
            time.sleep(0.01)
        raise OSError(err, f"{n / 2**20:.0f} MiB were not given back: {os.strerror(err)}")


def free_ram() -> int:
    """Bytes of RAM this server may still take: the host's, or its container's where that is less."""
    from flliper.srt.formhp_room_copy import _mem_avail_mib

    return int(_mem_avail_mib() * 2**20)


class LaterRows:
    """Of the host's process. ``store.cpu`` = {layer: its rows in RAM}; ``claims`` = {layer: rows nobody new comes into}, the driver's own book (``pinned_cpu_rows``)."""

    def __init__(self, share: Any, cpu: Dict[int, List[Any]], claims: Dict[int, set], memory: Any = None, free: Callable[[], int] = free_ram, threads: int = THREADS,
                 note: Optional[Callable[[int], None]] = None):
        self.share, self.cpu, self.claims, self.memory, self.free, self.threads = share, cpu, claims, memory or Memory(), free, max(1, int(threads))
        self.note = note or _note
        self.there: Dict[int, Ranges] = {}                   # card -> the stretches that have pages
        self.index: Dict[int, Dict[int, List[int]]] = {}     # card -> {layer: the numbers of its area's rows in the CPU tier}
        self.open: Dict[int, Dict[int, int]] = {}            # card -> {layer: rows that are in use}
        self.passing = Passing()                             # .. of every card that is out: the driver's ``cpu_rows_passing``

    @property
    def cards(self) -> Tuple[int, ...]:
        return tuple(sorted(self.share.layout.get("later") or {}))

    def fits(self, card: int, need: Mapping[int, int]) -> str:
        """Has the area that many rows? "" = yes."""
        area = (self.share.layout.get("later") or {}).get(int(card)) or {}
        short = [(l, n, area.get(l, (0, 0))[1]) for l, n in sorted(need.items()) if n > area.get(l, (0, 0))[1]]
        return "" if not short else f"layer {short[0][0]} has {short[0][1]} experts to take in and an area of {short[0][2]} rows ({len(short)} layers like that)"

    def bring(self, card: int, need: Mapping[int, int], stop: Callable[[], bool] = lambda: False, told: Callable[[float], None] = lambda _part: None) -> Dict[str, float]:
        """Any thread but the scheduler's. The RAM is asked once more in front of every step: whoever else takes some meanwhile was faster, and this one goes without."""
        some, base, t0 = ranges(self.share.layout, card, need), int(self.share.base_ptr()), time.perf_counter()
        if self.there.get(int(card)):
            raise RuntimeError(f"card tier {card}'s area has its pages already")
        total, done, lock = sum(n for _at, n in some), [0], threading.Lock()
        self.there[int(card)] = some
        pieces = iter([(at + o, min(PIECE, n - o)) for at, n in some for o in range(0, n, PIECE)])

        def work() -> None:
            while True:
                with lock:
                    if stop():
                        raise Stopped("not wanted any more")
                    one = next(pieces, None)
                    if one is not None and self.free() < one[1] * self.threads:
                        raise Short(f"{self.free() / 2**30:.1f} GiB of RAM are left, {(total - done[0]) / 2**30:.1f} are still to come")
                if one is None:
                    return
                self.memory.bring(base + one[0], one[1])
                with lock:
                    done[0] += one[1]
                    told(done[0] / total)

        try:
            for at, n in some:
                self.memory.lock(base + at, n)
            with ThreadPoolExecutor(self.threads, thread_name_prefix="formhp-later-rows") as pool:
                for f in [pool.submit(work) for _ in range(self.threads)]:
                    f.result()
        except BaseException:
            self.back(card)
            raise
        s = time.perf_counter() - t0
        self.note(sum(n for v in self.there.values() for _at, n in v))
        logger.info("%s %.2f GiB of RAM for card tier %d's experts in %.2f s (%.1f GiB/s, %d threads), %.1f GiB are left", MARK, total / 2**30, int(card), s, total / 2**30 / max(s, 1e-9), self.threads,
                    self.free() / 2**30)
        return {"bytes": float(total), "s": s}

    def rows(self, card: int, need: Mapping[int, int]) -> int:
        """The scheduler's thread, between two rounds: the area's first rows belong to the CPU tier, empty, and anybody may come into them. -> rows."""
        from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import row_view

        sh, area, index = self.share, self.share.layout["later"][int(card)], self.index.setdefault(int(card), {})
        n = 0
        for l, k in sorted(need.items()):
            if not k:
                continue
            at, most = area[l]
            (gs, ds, _pitch, doff), pitch = sh.geometry_of(l), step_of(sh.layout, l)
            ng, nd = int(np.prod(gs)), int(np.prod(ds))
            if l not in index:                               # (once: a row keeps its number, and the layer's list its length, for as long as the server runs)
                first = len(self.cpu.setdefault(l, []))
                if first + most > sh.R:
                    raise RuntimeError(f"layer {l}: {first} rows and {most} more, the file's board has {sh.R}")
                for r in range(most):
                    a = at + r * pitch
                    self.cpu[l].append(_empty(row_view(l, sh.flat[a: a + ng].view(gs), sh.flat[a + doff: a + doff + nd].view(ds), 0.0, 0.0, 0.0), sh))
                    sh.offs[l, first + r] = (a, a + doff)
                    sh.scales[l, first + r] = (1.0, 1.0)
                index[l] = list(range(first, first + most))
                self.claims[l] = set(self.claims.get(l, ())) | set(index[l])
            self.claims[l] = set(self.claims.get(l, ())) - set(index[l][:k])
            self.passing.note(l, index[l][:k], True)
            n += k
        self.open[int(card)] = {l: int(k) for l, k in need.items() if k}
        return n

    def close(self, card: int) -> None:
        """Nobody new comes into them. (The scheduler's thread.)"""
        for l, rows in self.index.get(int(card), {}).items():
            self.claims[l] = set(self.claims.get(l, ())) | set(rows)

    def reopen(self, card: int) -> None:
        for l, k in self.open.get(int(card), {}).items():
            self.claims[l] = set(self.claims.get(l, ())) - set(self.index[int(card)][l][:k])

    def left(self, card: int, tables: Any, cpu_tier: int) -> List[Tuple[int, int, int]]:
        """[(layer, expert, row)] of those who live in the area now."""
        T, R, out = np.asarray(tables.tier_of), np.asarray(tables.cpu_row), []
        for l, rows in self.index.get(int(card), {}).items():
            e = np.flatnonzero((T[l] == int(cpu_tier)) & (R[l] >= rows[0]) & (R[l] <= rows[-1]))
            out += [(int(l), int(x), int(R[l, x])) for x in e]
        return out

    def forget(self, card: int, tables: Any, cpu_tier: int, holder: Optional[Dict[int, Dict[int, int]]] = None) -> None:
        """The scheduler's thread, nobody lives there and no round reads them any more: what is noted of their bytes is void. Raises where somebody does: :func:`give` takes only rows that were forgotten."""
        left = self.left(card, tables, cpu_tier)
        if left:
            raise RuntimeError(f"{len(left)} experts live in the rows of card tier {int(card)}'s area")
        for l, rows in self.index.get(int(card), {}).items():
            self.passing.note(l, rows, False)
            for r in rows:
                self.cpu[l][r]._filled = False
                if holder is not None:
                    holder.get(l, {}).pop(r, None)
        self.open.pop(int(card), None)

    def back(self, card: int) -> int:
        """Any thread, once every process has let go of the area. -> bytes."""
        base, n = int(self.share.base_ptr()), 0
        have = self.there.get(int(card), [])
        while have:
            at, size = have[-1]
            self.memory.back(base + at, size)
            have.pop()
            n += size
        self.there.pop(int(card), None)
        self.note(sum(k for v in self.there.values() for _at, k in v))
        if n:
            logger.info("%s %.2f GiB of RAM of card tier %d's area are the host's again, %.1f GiB are free", MARK, n / 2**30, int(card), self.free() / 2**30)
        return n


def kept_free() -> int:
    """Bytes of RAM that stay free when a card leaves, for whatever is to run on it and for the conversations in RAM (:data:`ENV_KEEP`)."""
    try:
        return int(max(0.0, float(str(os.environ.get(ENV_KEEP, "") or "").strip() or KEEP_GIB)) * 2**30)
    except ValueError:
        return int(KEEP_GIB * 2**30)


def too_little(need: int, back: int = 0, free: Callable[[], int] = free_ram) -> Dict[str, Any]:
    """Is there RAM for ``need`` bytes, ``back`` of which this server gives back itself first? -> {"why": "" = yes, "ram_needed_mib", "available_mib", "keep_free_mib"}. Asked before anything is touched."""
    have, keep, g = int(free()) + int(back), kept_free(), 2.0**30
    why = "" if have - int(need) >= keep else f"it takes {need / g:.1f} GiB of RAM, {have / g:.1f} are free and {keep / g:.1f} are to stay free"
    return {"why": why, "ram_needed_mib": int(need) >> 20, "available_mib": have >> 20, "keep_free_mib": keep >> 20}


def take(later: LaterRows, card: int, need: Mapping[int, int], orders: Any, ranks: Sequence[int], *, stop: Callable[[], bool] = lambda: False, told: Callable[[float], None] = lambda _p: None,
         wait_s: float = 60.0, driver: Mapping[str, Any] = {}) -> Dict[str, Any]:
    """Any thread but the scheduler's: the pages, then every process's driver (``ranks`` = the partner cards that compute). The rows are nobody's yet (:meth:`LaterRows.rows`). Whatever goes wrong: all of it back, and raised."""
    why = later.fits(card, need)
    if why:
        raise ValueError(why)
    later.bring(card, need, stop, told)
    try:
        if stop():
            raise Stopped("not wanted any more")
        mine = hold(later.share, card, need, **_only(driver, HOLD))
        said = orders.all(ranks, HOLD, wait_s, card=int(card), need={str(l): int(n) for l, n in need.items()})
        bad = {r: a["why"] for r, a in said.items() if not a["ok"]}
        if bad:
            raise RuntimeError("; ".join(f"card {r}: {w}" for r, w in sorted(bad.items())))
        return {"host": mine, **{r: a["got"] for r, a in said.items()}}
    except BaseException as exc:
        try:
            give(later, card, orders, ranks, wait_s=wait_s, driver=driver)
        except Exception as more:  # noqa: BLE001 -- the pages stay, and are asked for again before the next card leaves
            raise RuntimeError(f"{exc}; and its RAM is not back: {more}") from exc
        raise


def give(later: LaterRows, card: int, orders: Any, ranks: Sequence[int], *, wait_s: float = 60.0, driver: Mapping[str, Any] = {}) -> int:
    """The reverse, once nobody lives there and no round that was launched names one of the rows. EVERY process lets go and says so, and only then do the pages go: otherwise a card would write into pages of its own that
    nobody reads any more, and the processor would compute with the zeros of an empty file. Raises where one does not say so: the pages stay, with their bytes. -> bytes."""
    if later.open.get(int(card)):
        raise RuntimeError(f"{sum(later.open[int(card)].values())} rows of card tier {int(card)}'s area are the CPU tier's: they are to be forgotten first")
    said = orders.all(ranks, LET_GO, wait_s, card=int(card))
    bad = {r: a["why"] for r, a in said.items() if not a["ok"]}
    try:
        let_go(later.share, card, _nothing_owed, **_only(driver, LET_GO))
    except Exception as exc:  # noqa: BLE001 -- the host's own driver
        bad[0] = f"{type(exc).__name__}: {exc}"
    if bad:
        raise RuntimeError("; ".join(f"card {r} has not let go of it: {w}" for r, w in sorted(bad.items())))
    return later.back(card)


def _only(driver: Mapping[str, Any], what: str) -> Dict[str, Any]:
    return {k: v for k, v in driver.items() if k in (("register", "free") if what == HOLD else ("unregister", "known"))}


def _nothing_owed() -> None:
    from flliper.srt.formhp_blocking_sync import nothing_owed

    nothing_owed()                                           # (a kernel of the host's card that waits for a word of this process: the word first, or the call below holds up everybody)


def hands(share: Any, driver: Mapping[str, Any] = {}) -> Tuple[Dict[str, Callable[..., Any]], Dict[str, Callable[..., Any]]]:
    """What a partner card's process does of this when the host asks: beside its rounds, and between them (``formhp_card_orders.Hands``: ``do``, ``between``). ``driver`` = its own calls, for a test."""
    return ({HOLD: lambda card, need: hold(share, int(card), {int(l): int(n) for l, n in need.items()}, **_only(driver, HOLD))},
            {LET_GO: lambda card: letting_go(share, int(card), **_only(driver, LET_GO))})


def _empty(row: Any, share: Any) -> Any:
    """A row without an expert whose memory and registration are the FILE's: whoever fills it registers nothing, whoever gives rows of the start back leaves it alone."""
    row._reserve = row._reserve_pin = row._placed = row._arena_pinned = row._row_pinned = row._pin_settled = True
    row._filled, row._pin_addr = False, None
    row._arena = share.keep if share.keep is not None else share.buf
    return row


def _note(n: int) -> None:
    from flliper.srt.formhp_host_konto import konto

    try:
        konto().note_post("later_rows", int(n), f"{MARK}: rows for the experts of cards that are out")
    except Exception:  # noqa: BLE001 -- a ledger, never the rows
        pass
