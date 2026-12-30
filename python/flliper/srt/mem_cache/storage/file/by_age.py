# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3D POT: a store of the file backend (HiCacheFile), as somebody sees it who makes room there by the files' times.

formhp_l3d_pot takes what nobody has used for the longest time out of the stores of several models, and of a conversation its end before its beginning. This is the part of a store it needs (the same calls :class:`formhp_l3d.Store`
answers), for two who ask: the server of another model while this one's does not run (:class:`AgedFiles`), and the store's own evictor, which wants to know what goes next (:class:`OwnFiles`).

WHAT A FILE IS says its name, ``<64 hex><rest>``: a state (``.mamba``), with its sums in a file beside it (``.crc706``); of a page the K/V, and the index of its keys (``.qsa_indexer``). Which names are read, and which are from a rule before,
say the records the store's own server leaves (``L3_SUFFIXES.*.json``, l3_key_rule). A file no record knows counts and stays.

HOW OLD IT IS says its time. The store's server gives the files of a section one time when their conversation has been used (``HiCacheFile.l3_used``; formhp_l3d.when_of): one state and the pages behind the state in front of it. So they go
together, the state first, the deeper section before the one in front of it. Pages without a state of their time go with the next older one, or behind it: whoever needs them is no younger than they are. And where a build before has renewed
a state without its pages they are as young as it is (formhp_l3d.settled).
A file nobody has used since such times are given has its own (``HiCacheFile`` puts the journal's into it where that is later): it goes by itself, a page with its index.

WHAT GOES is written to a journal of the store (store_journal, a line behind each unlink), so its next start finds an index that is right and does not walk through the folder. Nothing else is written, and nothing is read out of a file."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from typing import Any, List, Optional, Sequence, Tuple

from flliper.srt import formhp_l3d as L3
from flliper.srt import formhp_l3d_pot as _pot

logger = logging.getLogger(__name__)

SUMS = ".crc706"
#: a store's files lie in folders named by the first two digits of theirs
FOLDER = re.compile(r"[0-9a-f]{2}")
STATE, PAGE, OLD, NONE = 0, 1, 2, 3
#: ns, whole seconds of them: so much younger than its files say is a conversation that goes on
IN_USE = 4 * 10**18


def endings(root: str) -> Optional[Tuple[Tuple[str, ...], Tuple[str, ...]]]:
    """What the names of a store's files end in: (those that are read, all of any rule, and of any shape its server had before). None: no server has said."""
    from flliper.srt.mem_cache import l3_key_rule as R
    from flliper.srt.pdflip import launcher as L

    every = L.l3_registered_suffixes(root)
    return None if not every else (tuple(dict.fromkeys(y for x in R.present(L.l3_registered_suffixes(root, ("suffixes",)) or ()) for y in R.read_under(x))), tuple(every))


def kind_of(rest: str, ends: Tuple[Tuple[str, ...], Tuple[str, ...]]) -> int:
    name = rest[: -len(SUMS)] if rest.endswith(SUMS) else rest
    if not name.endswith(".bin"):
        return NONE
    if name[:-4].endswith(ends[0]):
        return STATE if ".mamba" in name else PAGE
    return OLD if name[:-4].endswith(ends[1]) else NONE


def _key64(hashes: Any) -> Any:
    """The first 16 digits of each hash as a number."""
    import numpy as np

    d = hashes[:, :16].astype(np.uint64)
    d = np.where(d >= 97, d - 87, d - 48).astype(np.uint64)
    out = np.zeros(len(d), np.uint64)
    for i in range(16):
        out = (out << np.uint64(4)) | d[:, i]
    return out


class AgedFiles:
    """``nat``: l3d_native. Nobody else uses the store meanwhile (formhp_l3d_pot.alone)."""

    thinned, unsettled = (0, 0), False
    short_of, free, coming, last = L3.Store.short_of, L3.Store.free, 0, False

    def __init__(self, root: str, nat: Any, stop: Any = None):
        self.root, self.nat, self.stop, self.held = str(root).rstrip("/"), nat, stop, None
        self.budget = self.min_free = 0
        self.lock = threading.Lock()
        #: what lies there in the order in which it goes, and so much of it has been asked for
        self.order, self.k, self.goes = None, 0, None

    def take_stock(self, mine: bool = False, ends: Any = None, in_use: Any = None) -> None:
        """``in_use``: (pages of conversations that go on, states from which a request goes on that is being answered, turns of what the evictor may not take, as :meth:`OwnFiles._named` calls them): these conversations come behind all
        others, whatever their files say, each in its own order."""
        import numpy as np

        got, ends = self.nat.listing(self.root, self.stop), ends or endings(self.root)
        if got is None or ends is None:
            raise RuntimeError("nobody has said what its files are called" if ends is None else "left off")
        self.rests, self.hashes, self.rest, when, size = got
        kinds = np.array([kind_of(r, ends) for r in self.rests] + [NONE], np.int8)[self.rest]            # (-1: the last one)
        # what of a page or a state goes first: the K/V before its index, the state before its sums
        last = np.array([2 if r.endswith(SUMS) else 0 if r.startswith("_") or ".mamba" in r else 1 for r in self.rests] + [3], np.int8)[self.rest]
        sums = last == 2                                                 # (they are read by whoever reads the state, in any way: their time says nothing)
        old = np.flatnonzero(kinds == OLD)
        self.old = old[np.argsort(when[old], kind="stable")]
        self.when, self.size = when, size
        names, whens, sizes, states, files, counts = [], [], [], [], [], []
        for kind in (STATE, PAGE):                                       # (the files of one page, or of one state, are one thing: they go together, and are as old as the youngest of them)
            at = np.flatnonzero(kinds == kind)
            keys, whose = np.unique(_key64(self.hashes[at]), return_inverse=True)
            names.append(keys)
            w = np.zeros(len(keys), np.int64)
            np.maximum.at(w, whose, np.where(sums[at], 0, when[at]))
            whens.append(w)
            sizes.append(np.bincount(whose, weights=size[at], minlength=len(keys)).astype(np.int64))
            states.append(np.full(len(keys), kind == STATE))
            order = np.lexsort((last[at], whose))
            files.append(at[order])
            counts.append(np.bincount(whose, minlength=len(keys)))
        self.whens, self.sizes, self.states, self.files = np.concatenate(whens), np.concatenate(sizes), np.concatenate(states), np.concatenate(files)
        self.first = np.concatenate([[0], np.cumsum(np.concatenate(counts))]).astype(np.int64)      # (of each its first file)
        self._settle(*names)
        if in_use is not None and any(in_use):
            keys, (pages, live) = np.concatenate(names), (np.fromiter((int(h[:16], 16) for h in x), np.uint64, len(x)) for x in in_use[:2])
            turns = self._turns(self.whens)                              # (all sections of a conversation have the second of its last use)
            self.whens[np.isin(keys, pages) | np.isin(turns, np.concatenate([turns[self.states & np.isin(keys, live)], np.array(in_use[2], np.int64)]))] += IN_USE
        self.order, self.k = np.lexsort((~self.states, self.whens)), 0
        self.goes = self.whens[self.order]                               # (the times in that order)

    def refresh(self) -> None:
        """(It was looked through when it was opened.)"""

    @staticmethod
    def _ours(whens: Any) -> Any:
        return L3.SEC - 1 - whens % L3.SEC < L3.DEEPEST

    def _turns(self, whens: Any) -> Any:
        """The turn that used a file last, by its time: the same for all sections of a conversation. (One that is not ours is known by its own time alone.)"""
        import numpy as np

        return np.where(self._ours(whens), whens // L3.SEC, -whens)

    def _settle(self, states: Any, pages: Any) -> int:
        """The pages go by the times formhp_l3d.settled gives them."""
        import numpy as np

        if not self.states.any():                                        # (nobody goes on from anywhere: they go as they are)
            return 0
        mine, theirs = self.whens[~self.states], self.whens[self.states]
        whens = L3.settled(mine, theirs, L3.times_of(pages, mine, states))      # (a state is called like the last page in front of it)
        n = int(np.count_nonzero(whens != mine))
        self.whens[~self.states] = whens
        return n

    def _paths(self, files: Any) -> List[str]:
        names = [bytes(self.hashes[i]).decode() + self.rests[self.rest[i]] for i in files.tolist()]
        return [f"{self.root}/{n[:2]}/{n}" for n in names]

    def oldest(self, unread: bool) -> int:
        whens = self.when[self.old] if unread else self.whens[self.states]
        return int(whens.min()) if len(whens) else 1 << 62

    def ages(self):
        return self.whens, self.sizes

    def _old_first(self, want: int) -> Tuple[List[str], int]:
        """Files no server reads any more, the oldest first."""
        import numpy as np

        upto = np.cumsum(self.size[self.old])
        k = min(len(upto), int(np.searchsorted(upto, want)) + 1) if want > 0 else 0
        go, self.old = self.old[:k], self.old[k:]
        return self._paths(go), int(upto[k - 1]) if k else 0

    def _thin(self, want: int) -> Tuple[List[str], int]:
        """(Which states lie behind each other nobody says here. The store's own server takes some of them out of the middle, by rules of its own: l3_anchor_policy.)"""
        return [], 0

    def _sections(self, want: int) -> Tuple[List[str], int]:
        """Whole sections, the oldest first, until ``want`` bytes are found. -> (files, bytes)"""
        import numpy as np

        if want <= 0 or not len(self.whens):
            return [], 0
        upto = np.cumsum(self.sizes[self.order])
        paths = self._go(min(len(self.order), int(np.searchsorted(upto, want)) + 1))
        return paths, int(upto[self.k - 1])

    def _go(self, k: int) -> List[str]:
        """The files of what goes next, up to the ``k``-th of all and the rest of its section."""
        import numpy as np

        whens = self.goes
        if self._ours(whens[k - 1]):
            k = int(np.searchsorted(whens, whens[k - 1], side="right"))
        go, whens, self.k = self.order[self.k: k], whens[self.k: k], k
        counts = self.first[go + 1] - self.first[go]
        files = self.files[np.repeat(self.first[go], counts) + np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)]
        self.went = files, np.repeat(whens, counts)
        return self._paths(files)

    def write_links(self) -> None:
        """(Nobody writes any here.)"""

    def gone(self, paths: Sequence[str], status: Sequence[int]) -> None:
        """These were to go, and those of status 0 have: the store's index hears of it, or its next start would look for them."""
        from flliper.srt.mem_cache.storage.file import store_journal as J

        stems = [os.path.basename(p)[:-4] for p, s in zip(paths, status) if s == 0 and p.endswith(".bin")]
        if stems and J.enabled():
            jn = J.JournalWriter(self.root, "pot", epoch=int(time.time()))
            jn.write_many("E", time.time(), 0, stems)
            jn.sync()
            jn.close()


class OwnFiles(AgedFiles):
    """The store of a server that runs, for its evictor (LRUFileEvictor): what is to go next is asked of the disk each time room is short, and the evictor takes it, by its own step and with all it keeps to."""

    def __init__(self, evictor: Any, nat: Any, stop: Any = None):
        super().__init__(evictor.file_path, nat, stop)
        self.evictor, self.min_free = evictor, evictor.min_free_bytes
        self.ahead = 0                                                   # (so much room it wants in front of its limit)
        self.blind = False                                               # (it cannot be looked through)
        #: how often it has been looked through
        self.looks = 0
        #: what goes next, in its order: (the turn that used it last: the same for all sections of a conversation; the file's time; its name without the ending)
        self.next: List[Tuple[int, int, str]] = []

    def refresh(self) -> None:
        self.next = []
        self.evictor.pot_looks()                                         # (whoever has been used by now, and waits for his times, gets them first)
        look = AgedFiles(self.root, self.nat, self.stop)                 # (it takes a while, and until it is through :meth:`more` goes by the last one)
        look.take_stock(ends=self._endings(), in_use=self.evictor.pot_in_use())
        with self.lock:
            for x in ("rests", "hashes", "rest", "old", "when", "size", "whens", "sizes", "states", "files", "first", "order", "goes", "k"):
                setattr(self, x, getattr(look, x))
            self.looks, self.blind = self.looks + 1, False

    def _sections(self, want: int) -> Tuple[List[str], int]:
        paths, b = super()._sections(want)
        self.next = self._named(paths) if paths else []
        return paths, b

    def _named(self, paths: List[str]) -> List[Tuple[int, int, str]]:
        files, whens = self.went
        turns = self._turns(whens)
        return [(t, own, os.path.basename(p)[:-4]) for t, own, p in zip(turns.tolist(), self.when[files].tolist(), paths) if p.endswith(".bin")]

    def more(self, some: int = 64) -> List[Tuple[int, int, str]]:
        """What goes behind the last ones named, in the same order, as it was when somebody looked. [] = nobody has, or that was all."""
        out: List[Tuple[int, int, str]] = []
        if not self.lock.acquire(blocking=False):                        # (the pot is at it this very moment, and may be waiting for the evictor's lock, which is held here)
            return out
        try:
            while not out and self.order is not None and self.k < len(self.order):
                out = self._named(self._go(min(len(self.order), self.k + some)))
            return out
        finally:
            self.lock.release()

    def _endings(self) -> Optional[Tuple[Tuple[str, ...], Tuple[str, ...]]]:
        ev = self.evictor
        return (*ev._new_suffixes, *ev._good_tails), tuple(ev._scan_suffixes)

    def bytes_used(self) -> int:
        with self.evictor._lock:
            return self.evictor._directory_bytes_locked() + self.ahead

    def short_of(self, used: int) -> int:
        """``used`` has the room in it that it wants in front of its limit (``ahead``), and what goes makes that room, and not once more so much: down to the mark the evictor stops at, also where stores nobody may touch lie beside it.
        (Where a server that ends wants more than that, it is what it still has to write, and no more goes than that.)"""
        want = L3.Store.short_of(self, used)
        return want and want - _pot.headroom(self.budget) + max(0, _pot.headroom(_pot.limit()) - self.ahead)

    def alone(self) -> None:
        """What lies beside it cannot be looked at: the room is made here (:meth:`evict_plan`), in the same order. If this folder cannot be looked through either, the evictor goes by the order of its index."""
        try:
            self.refresh()
        except Exception as exc:  # noqa: BLE001 -- what this server writes has to stay within its limit all the same
            if self.stop is not None and self.stop.is_set():             # (left off: what was known of it holds)
                return
            self.order, self.blind = None, True
            logger.warning("%s cannot be looked through (%s: %s): what goes there goes by the order of the index", self.root, type(exc).__name__, exc)

    def evict_plan(self) -> Tuple[List[str], int, int]:
        paths, b = self._sections(self.short_of(self.bytes_used())) if self.order is not None else ([], 0)
        return paths, len(paths), b
