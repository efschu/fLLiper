# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3D: one pot on the disk for the conversations of several models.

Every model has a store of its own: its folder, the shape of its files, its identity. What they share is the room. With ``FLLIPER_L3_POT_GB`` all stores in one folder, one below it for each model, take no more than so many GB (10^9)
together, and what nobody has used for the longest time goes first, whichever model it is of. So the model that runs has the room of those that rest, and they get it back the same way.

HOW. The time of a file says all there is to know (formhp_l3d): the files of a section have one time, of a conversation the deeper section the older one, and no page is older than a state that needs it. So whoever goes through the files
of a store by their times takes them away as its own server would, without knowing what is in them. One point in time holds for all stores: nobody keeps an older section than one that goes elsewhere. The order is the store's own
(:meth:`formhp_l3d.Store.evict_plan`), a step for all of them before the next one: files no build reads any more; every second state of conversations that rest; whole sections.

WHO TOUCHES WHAT
* A server makes room in its own store and in those of models that do not run. It holds its store as long as it lives (:func:`formhp_l3d.hold`), and who wants to make room in another one has to have that one alone (:func:`alone`).
* The file that is held (``L3_HELD``) says as well that a server which does so has opened the store. Without it a server of an older build may be using it, which nobody can see from the disk, or somebody has put it aside.
  ``scripts/serve/join_pot.py`` puts it into the stores that are there, once, while no server runs: then the oldest go first from the first start on.
  (After a step back to a build before the file is still there. While that one runs beside a newer server its store counts as free: what goes there it computes again.)
* Only stores whose files it can tell apart: by the shape their identity says (formhp_l3d), or, where that is lost, a page and a state do (:func:`formhp_l3d.shape_found`); or by the endings a store of the file backend (HiCacheFile) has
  on record (mem_cache/storage/file/by_age). All others count, for they take room, and stay as they are: folders moved aside (``.replaced-``, ``.revoked``), those no such server has opened yet, those that look like a store and nobody can say more.
  They leave the rest the less room, and none where they fill the pot: it is never larger than it may be. (As long as it was not, they leave the store of a server that starts at least what it has.)
* A folder with nothing of a store in it is none: it is named, with its size, and does not count (somebody has put a model's weights beside them). Nor is one on another disk part of the pot.
* A file that has been used since the look at it stays (``l3d_unlink_unused``).
* Of another model's files nothing is read, and nothing is written but the attribute that says for how many states one stands.
* The limit holds at every moment: room is made before something is written, half of :func:`headroom` always ahead. (Two servers that write at once know of each other what they have seen last.)
* The end of a server comes first (:class:`Stop`): it leaves off between two files. What it still writes has to fit into what is free: the last conversation from its first token on, as far as it goes.

Without the switch each store has its own limit (``FLLIPER_FORMHP_L3D_GIB``), and nobody looks at what lies beside it.

Third-party projects: none taken. Bazel's disk cache collector (Apache-2.0) has the same frame -- the oldest first by the files' times, a lock, a second look before a file goes -- for files that do not need one another."""

from __future__ import annotations

import ctypes
import fcntl
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-L3D POT"
#: GB (10^9) that all stores in one folder may take together, at no moment more: what was not used for the longest time goes first, whichever model it is of. Unset or 0 = each store has its own limit (default)
ENV_GB = "FLLIPER_L3_POT_GB"
#: s behind which the folders are looked at again while the server of another model writes into one of them
LOOK_S = 1800.0
# why nobody here may make room in a folder
RUNS, CLEARED = "its server runs", "another server makes room in it"
ASIDE, KIND, UNSEEN, NO_STORE = "moved aside", "of a kind this server does not know", "no server that says when it uses its store has opened it yet", "no store"


def limit() -> int:
    """Bytes; 0 = there is no pot."""
    try:
        return max(0, int(float(os.environ.get(ENV_GB, "") or 0) * 1e9))
    except ValueError:
        return 0


def headroom(budget: int) -> int:
    """So much more goes than has to: not every turn evicts."""
    return max(int(budget // 50), min(1 << 30, max(1, int(budget) // 10)))


class Stop(threading.Event):
    """An event that the walks through a folder (l3d.c) see as well, between two files or two folders. ``at``: where they look."""

    def __init__(self) -> None:
        super().__init__()
        self._cell = ctypes.c_int32(0)                                   # (not ``_flag``: that is the event's own)
        self.at = ctypes.addressof(self._cell)

    def set(self) -> None:
        self._cell.value = 1
        super().set()

    def clear(self) -> None:
        self._cell.value = 0
        super().clear()


class _Ends(Exception):
    """The server ends: what has not begun does not begin."""


def alone(root: str) -> Optional[Any]:
    """The store in ``root`` is this process's alone, to make room in it, until the answer is closed (its server waits for that when it starts, some seconds at the most). None = somebody uses it, or nobody can tell."""
    from flliper.srt.formhp_l3d import HELD

    f = None
    try:
        f = open(os.path.join(root, HELD), "rb")
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except OSError:
        if f is not None:
            f.close()
        return None


def held_by(root: str) -> str:
    """Why nobody else may make room in the store in ``root`` just now; "" = somebody may."""
    from flliper.srt.formhp_l3d import HELD

    try:
        with open(os.path.join(root, HELD), "rb") as f:
            for how, why in ((fcntl.LOCK_EX, ""), (fcntl.LOCK_SH, RUNS)):
                try:
                    fcntl.flock(f, how | fcntl.LOCK_NB)
                    return why
                except BlockingIOError:
                    pass
            return CLEARED
    except FileNotFoundError:
        return UNSEEN
    except OSError as exc:
        return f"it cannot be held: {exc}"


def shares(ages: Sequence[Tuple[Any, Any]], want: int) -> List[int]:
    """``ages``: (times, bytes) of every file, store by store. -> the bytes each store has to give, so that it is ``want`` together and nobody keeps an older file than one that goes."""
    import numpy as np

    whens, sizes = (np.concatenate([a[i] for a in ages]) for i in (0, 1))
    whose, order = np.repeat(np.arange(len(ages)), [len(a[0]) for a in ages]), np.argsort(whens, kind="stable")
    go = order[: int(np.searchsorted(np.cumsum(sizes[order]), want)) + 1]
    return [int(x) for x in np.bincount(whose[go], weights=sizes[go], minlength=len(ages))]


class Pot:
    """``own``: this server's store (:class:`formhp_l3d.Store`), open; ``stop``: the server ends. The write thread's alone."""

    def __init__(self, own: Any, stop: Optional[Stop] = None):
        self.own, self.stop, self.parent = own, stop or Stop(), os.path.dirname(own.root)
        #: store -> (bytes, why nobody here may make room in it, "" = somebody may)
        self.beside: Dict[str, Tuple[int, str]] = {}
        self.told, self.looked = "", None
        #: folders that are no stores: their bytes, counted once
        self.others: Dict[str, int] = {}
        #: the bytes the stores beside it leave the own one, as :meth:`clear` has found them; none until it has, so nothing is written on the chance that they leave some
        self.left, self.known = 0, False
        #: what the own store gives this time, step -> (files, bytes): they have left its index, so they have to go whatever happens; and how many of them, of how many bytes, are states out of the middle of conversations
        self.mine: Dict[str, Tuple[List[str], int]] = {}
        self.thinned = (0, 0)
        #: the bytes the stores beside it have given in this :meth:`clear`; None: nobody was asked, or it was left off
        self.gave: Optional[int] = None

    def _go_on(self) -> None:
        if self.stop.is_set():
            raise _Ends()

    def _kind(self, path: str) -> Tuple[Optional[Callable[[int], Any]], str]:
        """What looks through a store of its kind (given its bytes), or None and why it is left alone."""
        from flliper.srt import formhp_l3d as L3
        from flliper.srt.mem_cache.storage.file import by_age
        from flliper.srt.pdflip import l3_root_cap as C
        from flliper.srt.pdflip import solo_l3 as S

        if any(x in os.path.basename(path) for x in (S.REPLACED_SUFFIX, C.REVOKED_SUFFIX)):
            return None, ASIDE
        whose = S.owner(path) or {}
        geo = L3.shape_of(whose.get("l3d")) or L3.shape_found(path)
        if geo is not None:
            return lambda b: L3.Store(path, geo, b + geo.page_file, 0, self.own.nat), ""
        if by_age.endings(path):
            return lambda b: by_age.AgedFiles(path, self.own.nat), ""
        with os.scandir(path) as it:
            one = any((e.name in ("kv", "st") or by_age.FOLDER.fullmatch(e.name)) and e.is_dir(follow_symlinks=False) for e in it)
        return None, KIND if whose or one else NO_STORE

    def look(self) -> None:
        """What lies beside the own store, and what that leaves for the stores room can be made in: the own one's ``budget`` says it for all of them."""
        found, none, dev = {}, {}, os.stat(self.own.root).st_dev
        with os.scandir(self.parent) as it:
            folders = sorted(e.path for e in it if e.is_dir(follow_symlinks=False))
        for path in folders:
            try:
                if os.path.samefile(path, self.own.root) or os.stat(path).st_dev != dev:
                    continue
                why = self._kind(path)[1]
            except FileNotFoundError:                                    # (it has gone since)
                continue
            except Exception as exc:  # noqa: BLE001 -- what can be seen of it takes room all the same, and the others are to be looked at
                why = f"it cannot be looked at: {type(exc).__name__}: {exc}"
            b = self.others.get(path) if why == NO_STORE else None
            if b is None:
                b = self.own.nat.bytes_below(path, self.stop)[0]
                self._go_on()
            if why == NO_STORE:
                none[path] = self.others[path] = b
            else:
                found[path] = b, why or held_by(path)
        whys = [why for _b, why in found.values()]
        self.beside, self.looked, all_of_it = found, None if CLEARED in whys else time.monotonic(), limit()
        fixed = sum(b for b, why in found.values() if why)
        self.own.budget = max(0, all_of_it - fixed)
        said = ", ".join(f"{os.path.basename(p)} {b / 1e9:.1f} GB" + (f" ({why}: counted, not touched)" if why else "") for p, (b, why) in found.items())
        if (said, none) != self.told:
            self.told = said, none
            logger.info("%s %.0f GB for all stores in %s: this one %.1f GB; beside it %s", MARK, all_of_it / 1e9, self.parent, self.own.bytes_used() / 1e9, said or "none")
            if none:
                logger.warning("%s no stores of conversations, so not counted and not touched: %s", MARK, ", ".join(f"{os.path.basename(p)} {b / 1e9:.1f} GB" for p, b in none.items()))
            if UNSEEN in whys:
                logger.warning("%s until then the oldest conversations stay there, and younger ones go elsewhere: stop all servers and call scripts/serve/join_pot.py, once", MARK)
            if fixed > all_of_it - all_of_it // 10:
                logger.warning("%s %.1f of the %.0f GB belong to stores nobody here may make room in: %.1f GB are left for all others, and conversations somebody could still go on with have to go for that", MARK, fixed / 1e9, all_of_it / 1e9,
                               self.own.budget / 1e9)

    def may_give(self) -> bool:
        """Somebody may make room in a store beside the own one, as far as the last look knows."""
        return any(b and not why for b, why in self.beside.values())

    def _short(self) -> int:
        with self.own.lock:
            return self.own.short_of(self.own.bytes_used() + sum(b for b, why in self.beside.values() if not why))

    def clear(self) -> Tuple[List[str], int, int, Tuple[int, int]]:
        """Room, where it is needed. What goes elsewhere has gone when this returns. -> the own store's files that go: (paths, files, bytes, (states out of the middle of conversations, their bytes)). Never raises."""
        others: List[Any] = []
        self.mine, self.thinned, self.gave = {}, (0, 0), None
        try:
            self._go_on()
            if self.looked is None or any(why == RUNS for _b, why in self.beside.values()) and time.monotonic() - self.looked > LOOK_S:
                self.look()
            if self._short() > 0:
                since = time.time_ns()
                self.look()                                              # (somebody may have made room meanwhile, or a server have ended)
                want = self._short()
                if want > 0 and self.looked is not None:                 # (another server makes room this very moment: what is still missing behind that is for the next turn)
                    self.own.refresh()
                    self.gave = 0
                    for path, (_b, why) in self.beside.items():
                        st = None if why else self._visit(path)
                        if st is not None:
                            others.append(st)
                    self._clear(want, others, since)
            self.left, self.known = self.own.budget - sum(b for b, why in self.beside.values() if not why), True
        except _Ends:
            self._left_off()
        except Exception as exc:  # noqa: BLE001 -- what this server writes has to stay within its limit all the same
            if self.stop.is_set():                                       # (in the middle of a folder)
                self._left_off()
            else:
                self._by_itself(exc)
        finally:
            for st in others:
                st.held.close()
        paths = [p for some, _b in self.mine.values() for p in some]
        return paths, len(paths), sum(b for _some, b in self.mine.values()), self.thinned

    def _left_off(self) -> None:
        """(What has left the own index goes all the same, or what is still written would count without it.)"""
        self.gave = None
        if self.known:
            self.left = self.own.budget - sum(b for b, why in self.beside.values() if not why)

    def _by_itself(self, exc: Exception) -> None:
        """The own store makes all of the room, whatever is wrong beside it: what the others have is known from the last look. If nobody has ever seen it, nothing is written until somebody has."""
        logger.warning("%s the stores beside this one cannot be looked at (%s: %s): %s", MARK, type(exc).__name__, exc, "it makes the room in its own" if self.told else "nothing is written until they can be")
        if not self.told:
            return
        self.own.alone()
        self.gave = self.gave or 0
        with self.own.lock:
            for_all = self.own.budget
            self.own.budget = self.left = max(0, for_all - sum(b for b, why in self.beside.values() if not why))
            self.known = True
            try:
                paths, _n, b = self.own.evict_plan()
            finally:
                self.own.budget = for_all
        self.mine["plan"] = paths, b
        if paths:
            self.thinned = tuple(x + y for x, y in zip(self.thinned, self.own.thinned))

    def _visit(self, path: str) -> Optional[Any]:
        """Another model's store, this process's alone until its ``held`` is closed."""
        f = alone(path)
        if f is None:
            return None
        try:
            st = self._kind(path)[0](self.beside[path][0])
            st.stop = self.stop
            st.take_stock(mine=False)
            st.held = f
            return st
        except Exception as exc:  # noqa: BLE001 -- it stays as it is, and the others make the room
            f.close()
            self._go_on()
            logger.warning("%s %s cannot be looked through (%s: %s): it stays as it is", MARK, path, type(exc).__name__, exc)
            return None

    def _clear(self, want: int, others: List[Any], since: int) -> None:
        stores, left = [self.own, *others], want
        steps = {"_old_first": "no build reads any more", "_thin": "states out of the middle of conversations that rest", "_sections": "whole sections"}
        took: List[Dict[str, Tuple[List[str], int]]] = [self.mine, *({} for _ in others)]
        for step in ("_old_first", "_thin"):
            for i in sorted(range(len(stores)), key=lambda i: stores[i].oldest(unread=step == "_old_first")):
                self._go_on()
                if left > 0:
                    with stores[i].lock:
                        took[i][step] = getattr(stores[i], step)(left)
                    left -= took[i][step][1]
        some, b = self.mine.get("_thin", ([], 0))
        self.thinned = len(some), b
        if left > 0:
            ages = []
            for st in stores:
                with st.lock:
                    if st.unsettled:
                        st._settle()
                    ages.append(st.ages())
            self._go_on()
            for st, theirs, share in zip(stores, took, shares(ages, left)):
                with st.lock:
                    theirs["_sections"] = st._sections(share)
        for st, theirs in zip(others, took[1:]):
            paths = [p for step in steps for p in theirs.get(step, ((), 0))[0]]
            if not paths:
                continue
            self._go_on()
            st.write_links()
            b, status = self.own.nat.unlink_unused(paths, since, self.stop)
            self.gave += b
            st.gone(paths, status)
            self.beside[st.root] = (max(0, self.beside[st.root][0] - b), "")
            logger.info("%s ROOM %.2f GB wanted, %s gives %.2f: %s%s", MARK, want / 1e9, os.path.basename(st.root), b / 1e9, ", ".join(f"{len(theirs[x][0])} files ({what})" for x, what in steps.items() if theirs.get(x, ((), 0))[0]),
                        f"; {len(status) - status.count(0)} of them stay: used since, the disk keeps them, or this server ends" if any(status) else "")
        self._go_on()
