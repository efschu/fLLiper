# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3-OWN (qwen-1224): what our own measuring requests compute does not go to the disk store.

WHY. Half an hour of measuring runs writes seven times what a store of 20 GB holds (138 GB, 1 014 states of 115 MB among them), and every older file, real conversations' too, makes room for it.

THE RULE. ``FLLIPER_FORMHP_L3D_PERSIST`` (the name Nano and 422B read, too), live from the switch file:

* ``1`` (default): a page goes to the disk unless only our own requests can have made it;
* ``0``: nothing goes to the disk, at the shutdown neither. What a real conversation got meanwhile and the host RAM still holds is written once the switch is back at 1, what our own requests got never is;
* ``2``: everything, as before -- for a measurement that reads back from the disk.

A request is our own if its rid or its salt (``cache_salt``, the beginning of its cache namespace) begins with one of ``FLLIPER_FORMHP_L3_OWN_RIDS`` (default :data:`OWN`: the probes, the start's own
prompts, the health check). A request without either is a real one.

HOW. The one writer (``HiCacheFile.l3_write_behind_pass``) sees pages of the host RAM -- a slot and its generation -- not requests. It judges a page the FIRST time it sees it, and for good:

* WANTED while a real request is under way or ended less than :data:`GRACE_S` ago -- but for a page a measurement of ours has named at its end (:func:`turn_end`) --, and any time if a real conversation has been
  through the page (:data:`_REAL`: a copy the turn's end had no room for comes minutes later, from the idle sweep). The budget of a pass may leave it for later; no measurement that begins meanwhile takes it off the list;
* WANTED, too, before the first request of our own: who calls the writer without a server sees no difference;
* else NOT WANTED: it is not written, and it may leave the host RAM without a copy (``l3_secured.secured`` / ``_unsecured_census``), as if the store's cap had taken its file at once. The tree knows that state;
  so that the sweep does not take a recurrent state that left like this for one that is still to be saved, it asks by name (:func:`unwanted`, ``copy_again``: without that 1.6 TB were copied in three idle minutes).

A real request that goes on from such pages wants them (:func:`turn_end`): the writer takes the marks off (:func:`take_chains`), and a page the host RAM has dropped by then is no longer called stored, so that the same
turn's end copies it from the card again (S108). Its conversation has no gap on the disk.

Memory only; nothing here reads a file or waits. The scheduler's thread pays a string comparison a request and one walk over the chain's nodes at a real turn's end."""
from __future__ import annotations

import collections
import itertools
import logging
import math
import os
import re
import time
from typing import Any, Callable, Iterable, List, Optional

import numpy as np

from flliper.srt.constants import HEALTH_CHECK_RID_PREFIX

logger = logging.getLogger(__name__)

MARK, ENV, RIDS_ENV = "FORMHP-L3-OWN", "FLLIPER_FORMHP_L3D_PERSIST", "FLLIPER_FORMHP_L3_OWN_RIDS"
OWN = ("probe-", "pdv100-", "formhp-", "boot-warmup-", "flush-", HEALTH_CHECK_RID_PREFIX)
#: the copies of a turn are finished some time behind its end, and the writer comes every 2 s
GRACE_S = 30.0
#: a request whose end was never told (aborted in the queue) counts no longer than this
LIVE_MAX_S = 7200.0
#: pages of real conversations kept by name, and as many of our own: 12.8 million tokens each, about 20 MB
REAL_MAX = 200_000
SAY_EVERY_S = 60.0
NOTHING, REAL_ONLY, EVERYTHING = 0, 1, 2

_WANTED, _OFF = "_l3own_wanted", "_l3own_off"            # per arena: slot -> the generation that was judged so
_PAGE = re.compile(r"[._]")                              # a page's file is {hash}{.kind}{_model}; the kinds of one page share the hash
_live: dict = {}
_REAL: dict = {}                                         # the writer's; the scheduler's thread only looks a name up
_OURS: dict = {}                                         # ... likewise: the pages judged NOT WANTED, by name
_last = {"real": -math.inf, "own": False, "mode": None, "said": -math.inf}
_chains: "collections.deque" = collections.deque(maxlen=4096)
_our_chains: "collections.deque" = collections.deque(maxlen=4096)   # ... the pages our own requests went through, as their ends name them
STATS: "collections.Counter[str]" = collections.Counter()
clock = time.monotonic


def mode() -> int:
    v = (os.environ.get(ENV) or "1").strip().lower()
    return NOTHING if v in ("0", "false", "no", "off") else EVERYTHING if v == "2" else REAL_ONLY


def own(rid: Any, salt: Any = None) -> bool:
    names = os.environ.get(RIDS_ENV)
    names = OWN if names is None else tuple(n.strip() for n in names.split(",") if n.strip())
    return any(isinstance(x, str) and x.startswith(names) for x in (rid, salt))


# -- the scheduler's thread ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def begin(rid: Any, salt: Any = None) -> None:
    """A request enters the queue."""
    if own(rid, salt):
        _last["own"] = True
        return
    _last["real"] = clock()
    if rid is not None:
        _live[rid] = _last["real"]


def end(rid: Any, salt: Any = None) -> None:
    """A request is through or aborted."""
    if not own(rid, salt):
        _live.pop(rid, None)
        _last["real"] = clock()


def turn_end(rid: Any, chain: Iterable[Any], controller: Any = None, salt: Any = None) -> None:
    """Before a turn's end copies its chain to the host RAM: a real conversation wants every page of it on the disk, whoever computed it. One of our own names its pages as ours: they stay off the disk
    beside a real request, too."""
    nodes = [n for n in chain if getattr(n, "hash_value", None)]
    if own(rid, salt):
        if nodes:
            _our_chains.append([n.hash_value for n in nodes])
        return
    if nodes:
        _chains.append([n.hash_value for n in nodes])
    if not _last["own"]:
        return
    try:
        be = getattr(controller, "storage_backend", None)
        if be is None:
            return
        for n in nodes:
            kv = n.component_data[0]                                              # (ComponentType.FULL)
            if n.l3_present and kv.value is not None and kv.host_value is None and n.hash_value[-1] not in _REAL and not all(be.l3_listed([be._get_suffixed_key(h) for h in n.hash_value])):
                n.l3_present = False                                              # (as formhp_chash._repair_at does it: the publish that follows backs it up from the card)
                STATS["again"] += 1
    except Exception as exc:  # noqa: BLE001 -- a turn's end goes on without it: that page is computed again after a restart
        if not STATS["raised"]:
            logger.warning("%s turn end: %s: %s (said once)", MARK, type(exc).__name__, exc)
        STATS["raised"] += 1


# -- the writer's thread --------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def real_about(now: Optional[float] = None) -> bool:
    now = clock() if now is None else now
    return now - _last["real"] < GRACE_S or any(now - t < LIVE_MAX_S for t in list(_live.values()))


def _marks(arena: Any, name: str) -> np.ndarray:
    a = getattr(arena, name, None)
    if a is None:
        a = np.full(int(getattr(arena, "slots_max", 0) or arena.slots), -1, dtype=np.int64)      # (the count of the file, not the active one)
        setattr(arena, name, a)
    return a


def names_of(arena: Any, slots: Iterable[int]) -> List[str]:
    """The pages' hashes, whatever the kind of their files."""
    return [_PAGE.split(arena.slot_stem(int(s)) or "", maxsplit=1)[0] for s in slots]


def _of_real(arena: Any, slots: Iterable[int]) -> List[bool]:
    return [n in _REAL for n in names_of(arena, slots)]


def _keep(book: dict, names: Iterable[str]) -> None:
    """The latest last, and no more than :data:`REAL_MAX`."""
    for h in names:
        book.pop(h, None)
        book[h] = None
    over = len(book) - REAL_MAX
    for h in list(itertools.islice(book, over)) if over > 0 else ():
        del book[h]


def judge(arena: Any, slots: np.ndarray, gens: np.ndarray, new: np.ndarray, tot: dict) -> np.ndarray:
    """Of the pages without a copy (``new``: places in the census ``slots`` / ``gens``) those the writer shall write now."""
    m = mode()
    if not new.shape[0] or (m != NOTHING and getattr(arena, _OFF, None) is None and (m == EVERYTHING or not _last["own"])):
        return new
    s, g = slots[new], gens[new]
    wanted, off = _marks(arena, _WANTED), _marks(arena, _OFF)
    fresh = np.nonzero((wanted[s] != g) & (off[s] != g))[0]
    if fresh.shape[0]:
        if m == EVERYTHING or not _last["own"]:
            real = np.ones(fresh.shape, dtype=bool)
        else:
            names, about = names_of(arena, s[fresh]), real_about()
            real = np.asarray([n in _REAL or (about and n not in _OURS) for n in names], dtype=bool)
            _keep(_OURS, [n for n, r in zip(names, real) if not r])
        wanted[s[fresh[real]]] = g[fresh[real]]
        ours = fresh[~real]
        off[s[ours]] = g[ours]
        STATS["pages"] += int(ours.shape[0])
        STATS["bytes"] += int(ours.shape[0]) * int(arena.slot_bytes)
        tot["own_off"] = int(tot.get("own_off", 0)) + int(ours.shape[0])
    go = wanted[s] == g
    if m == NOTHING:
        tot["own_waits"] = int(tot.get("own_waits", 0)) + int(go.sum())
        return new[:0]
    return new[go]


def take_chains(arenas: Iterable[Any], heard: Optional[Callable[[Any, set], Any]] = None) -> int:
    """Before a pass: the pages real conversations went through are wanted from now on, and those of our own requests are known by name. Returns the marks taken off. ``heard(arenas, names)`` gets the
    pages of the real ones (l3_secured.used_again)."""
    while _our_chains:
        for hashes in _our_chains.popleft():
            _keep(_OURS, hashes)
    got: set = set()
    while _chains:
        chain = _chains[0]
        for hashes in chain:
            _keep(_REAL, hashes)
            got.update(hashes)
        if _chains[0] is chain:                                                   # (only now: ``unwanted`` finds the name in one of the two)
            _chains.popleft()
    if not got:
        return 0
    if heard is not None:
        heard(arenas, got)
    back = 0
    for arena in arenas:
        off = getattr(arena, _OFF, None)
        if off is None:
            continue
        slots, gens = arena.complete_census()[:2]
        at = np.nonzero(off[slots] == gens)[0]
        hit = at[np.asarray(_of_real(arena, slots[at]), dtype=bool)] if at.shape[0] else at
        _marks(arena, _WANTED)[slots[hit]] = gens[hit]
        off[slots[hit]] = -1
        back += int(hit.shape[0])
    STATS["back"] += back
    return back


def say(now: Optional[float] = None) -> None:
    """After a pass: one line at a change of the switch, and one a minute while pages are kept off the disk."""
    now, m = clock() if now is None else now, mode()
    if m == _last["mode"] and (now - _last["said"] < SAY_EVERY_S or STATS["pages"] == STATS["said"]):
        return
    _last["mode"], _last["said"], STATS["said"] = m, now, STATS["pages"]
    logger.info("%s %s=%d (%s): since the start %d pages, %.1f GB of our own requests kept off the disk; %d pages wanted back by a real conversation, %d nodes copied from the card again for one", MARK, ENV, m,
                ("nothing goes to the disk", "a real conversation's pages go to the disk, our own requests' do not", "everything goes to the disk")[m], STATS["pages"], STATS["bytes"] / 1e9, STATS["back"],
                STATS["again"])


# -- who asks whether a page may leave the host RAM --------------------------------------------------------------------------------------------------------------------------------------------
def any_free(arena: Any) -> bool:
    return mode() == NOTHING or getattr(arena, _OFF, None) is not None


def free_mask(arena: Any, slots: np.ndarray, gens: np.ndarray) -> Optional[np.ndarray]:
    """True where a page needs no copy on the disk to leave the host RAM; None = no such page (the common case, one attribute read)."""
    if mode() == NOTHING:
        return np.ones(np.shape(slots), dtype=bool)
    off = getattr(arena, _OFF, None)
    if off is None:
        return None                                      # (see any_free)
    ok = (slots >= 0) & (slots < off.shape[0]) & (gens >= 0)
    return ok & (off[np.where(ok, slots, 0)] == gens)


def unwanted(name: Any) -> bool:
    """The scheduler's thread: does the page of this hash stay off the disk, as things stand? Any page at 0, a page of our own requests at 1 -- unless a real conversation has been through it, the writer not yet told."""
    m = mode()
    return m == NOTHING or (m == REAL_ONLY and name in _OURS and name not in _REAL and not any(name == hashes[-1] for chain in list(_chains) for hashes in chain))


def past_the_arenas() -> bool:
    """The writer that has bytes from the card and no slot (``HiCacheFile._batch_set_each``): does it leave them now?"""
    m = mode()
    return m == NOTHING or (m == REAL_ONLY and _last["own"] and not real_about())


def reset_for_tests() -> None:
    _live.clear(), _REAL.clear(), _OURS.clear(), _chains.clear(), _our_chains.clear(), STATS.clear()
    _last.update(real=-math.inf, own=False, mode=None, said=-math.inf)
