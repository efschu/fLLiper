# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3-LAST: in which order a server that ends writes what the disk does not have yet (``HiCacheFile`` behind ``l3_final_drain``).

It has seconds for it, and the limit of the store holds to the last moment: nobody looks for room in other models' stores any more (formhp_l3d_pot). The pass of the write-behind takes the states of all conversations first, the
search index behind them, and the pages in the order of their places in host RAM. As long as everything gets there in the end that is as good as any. Where the room or the time is over before, what lies on the disk then has gaps, and nobody
can go on from it.

So at the end a conversation goes section by section, the beginning first: the pages up to a state, and that state. Whenever it ends, the conversation can be gone on with from the last section that is whole. The one used last comes first.
What belongs together the tree says (nobody changes it any more), and which places have no copy yet the record of the write-behind (l3_secured). What no section has, pages behind the last state above all, comes behind all of them, as before.

What does not fit has room made for it once, in all stores of the pot and by the same rules as ever, if there is time (``LRUFileEvictor.last_look``): the oldest go for the youngest here, too. A section that does not fit then is not
begun, and nothing behind it: the log says how far the conversation goes, and whoever takes it up again computes the rest."""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np

from flliper.srt.mem_cache import l3_own_requests, l3_secured

logger = logging.getLogger(__name__)

MARK = "FORMHP-L3-LAST"
#: conversations that are taken one by one, those used last (a server has eight seats at the most)
TALKS = 64


class Section:
    """``places``: id(arena) -> of its files those without a copy, ``bytes`` of them; it goes from ``begin`` to ``end`` tokens of its conversation."""

    __slots__ = ("places", "bytes", "begin", "end")

    def __init__(self, begin: int):
        self.places: Dict[int, List[int]] = {}
        self.bytes, self.begin, self.end = 0, begin, begin

    def add(self, files: List[Tuple[Any, int]]) -> None:
        for arena, place in files:
            self.places.setdefault(id(arena), []).append(place)
            self.bytes += int(arena.slot_bytes)


def _open(be: Any) -> Tuple[Dict[str, List[Tuple[Any, int]]], Dict[str, List[Tuple[Any, int]]], set]:
    """What host RAM has and the disk has not. -> (by the page's hash its places in the arenas of pages and of the search index, the same of the states, the hashes of all states that are there, with a copy or without)"""
    least, index = be._l3wb_anchor_min_bytes(), getattr(be, "canonical_qsa_page", None)
    index = int(index.total_bytes) if index is not None else None
    pages: Dict[str, List[Tuple[Any, int]]] = {}
    states: Dict[str, List[Tuple[Any, int]]] = {}
    known: set = set()
    for arena in [a for a in list((getattr(be, "_arenas", None) or {}).values()) if a is not None]:
        got = l3_secured._unsecured_census(arena, be)
        if got is None:
            continue
        slots, bare = got[0], got[2]
        state = least > 0 and int(arena.slot_bytes) >= least and int(arena.slot_bytes) != index
        if state:
            known.update(l3_own_requests.names_of(arena, slots.tolist()))
        mine = slots[bare].tolist()
        for name, place in zip(l3_own_requests.names_of(arena, mine), mine):
            (states if state else pages).setdefault(name, []).append((arena, place))
    return pages, states, known


def _paths(be: Any) -> Iterator[List[Tuple[int, List[str]]]]:
    """The conversations in the trees of this store, the one used last first: [(tokens to the end of a node, the hashes of its pages)], the beginning first."""
    from flliper.srt.mem_cache import unified_radix_cache as urc

    for tree in list(urc._PDFLIP_ARMED_TREES):
        if getattr(getattr(tree, "cache_controller", None), "storage_backend", None) is not be:
            continue
        ends, stack = [], [tree.root_node]
        while stack:
            node = stack.pop()
            below = list(node.children.values())
            stack += below
            if not below and node is not tree.root_node:
                ends.append(node)
        for node in sorted(ends, key=lambda n: -n.last_access_time)[:TALKS]:
            path: List[Tuple[int, Any]] = []
            while node is not None and node is not tree.root_node:
                path.append((len(node.key), node.hash_value or []))
                node = node.parent
            depth, out = 0, []
            for n, hashes in reversed(path):
                depth += n
                out.append((depth, hashes))
            yield out


def sections(be: Any) -> Iterator[Tuple[int, List[Section]]]:
    """Of each conversation that has something without a copy: (its tokens, its sections, the first one first). What two of them have in common is the later one's."""
    pages, states, known = _open(be)
    if not pages and not states:
        return
    for path in _paths(be):
        out, now, a = [], Section(0), 0
        for b, hashes in path:
            page = (b - a) // len(hashes) if len(hashes) else 0
            for i, h in enumerate(hashes):
                now.add(pages.pop(h, []))
                if h in known:
                    now.add(states.pop(h, []))
                    now.end = a + (i + 1) * page
                    if now.bytes:
                        out.append(now)
                    now = Section(now.end)
            a = b
        if out:
            yield a, out
        if not pages and not states:
            return


def in_order(be: Any, cycle: Callable[[], str]) -> bool:
    """``cycle()``: one pass of the write-behind over whatever :attr:`HiCacheFile._l3wb_only` lets it see; it says why it did not come to its end, or "". -> everything that has an order is written; False: the room or the time was over"""
    whole, looked = True, False
    try:
        for tokens, parts in sections(be):
            for k, part in enumerate(parts):
                over, why = "", "they do not fit within the limit of the store, and there was no time to look for more room"
                if not looked and not be._evictor.room_for(part.bytes):
                    looked = True
                    be._evictor.last_look(sum(p.bytes for p in parts[k:]), be._l3_look_until - time.monotonic())
                if be._evictor.room_for(part.bytes):
                    be._l3wb_only = part.places
                    over = why = cycle()
                if why:
                    whole = False
                    logger.warning("%s CUT: at least the first %d of the %d tokens of a conversation are on the disk, %.2f GB behind them are not: %s. Whoever goes on with it from there computes the rest once more", MARK, part.begin,
                                   tokens, sum(p.bytes for p in parts[k:]) / 1e9, why)
                    break
            if over:
                break
    finally:
        be._l3wb_only = None
    return whole


def only(arena: Any, slots: np.ndarray, new: np.ndarray, places: Optional[Dict[int, List[int]]]) -> np.ndarray:
    """Of the pages without a copy (``new``: places in the census ``slots``) those of the section that is next; all where there is none."""
    return new if places is None or not new.shape[0] else new[np.isin(slots[new], np.asarray(places.get(id(arena), ()), dtype=np.int64))]
