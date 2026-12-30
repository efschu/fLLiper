# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3-RETURN (qwen-1226): one line a request: what was read from the disk for it, and was it checked.

WHY. FORMHP-PAGE-SUM counts for the whole process since its start. Whether this conversation came back checked, page by page and with its recurrent state, no line said.

WHAT. At the end of a request for which something was read, and only then:

``FORMHP-L3-RETURN rid=.. pages right=.. without_sum=.. part=.. wrong=.. again=.. | states right=.. without_sum=.. wrong=.. way=.. | sums=on``

``pages``: K/V and index pages of the store, ``right`` = they have the checksum they were written with, ``without_sum`` = written before there were any, taken as they are, ``part`` = a piece of a page, not checked, ``wrong`` = a miss, computed again;
``again`` = wrong past the page cache and ``right`` when read the ordinary way (they are among ``right``). ``states``: recurrent states, ``wrong`` = the checksum in the file beside them does not fit, or a number in them is none. ``way``: ``host-ram`` = read into
its store of them, ``past`` = that was full, read past it. ``sums=OFF``: the switch, or no C helper: pages are read unchecked and none is counted. A page that lay in host RAM, because another request had read it, was not read from the disk for this one.

HOW. Who reads for a request says so (:func:`of`), and the library counts the pages of that thread's reads besides, for it alone, whatever others read at the same moment (pageio.c, ``hicache_sum_mine``). A page that is only opened for a request and read when
its rows are loaded (KV-DURCHLAUF) remembers for whom."""
from __future__ import annotations

import contextlib
import ctypes
import logging
import threading
from collections import OrderedDict
from typing import Any, List, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-L3-RETURN"
PAGES, STATES = 7, ("right", "without_sum", "wrong")                     # (so many numbers has pageio.SUM_COUNTS)
#: requests whose end was never told (dropped in the queue): the oldest are forgotten
MOST = 4096

_tl, _lock = threading.local(), threading.Lock()
_book: "OrderedDict[str, Got]" = OrderedDict()


class Got:
    """What came for one request."""

    __slots__ = ("pages", "states", "ways")

    def __init__(self) -> None:
        self.pages, self.states, self.ways = (ctypes.c_int64 * PAGES)(), dict.fromkeys(STATES, 0), set()


def now() -> Optional[Got]:
    """For whom this thread reads; None = for nobody."""
    return getattr(_tl, "got", None)


@contextlib.contextmanager
def to(got: Optional[Got]):
    """What this thread reads meanwhile comes for ``got``."""
    was = now()
    _tl.got = got
    try:
        yield
    finally:
        _tl.got = was


def of(rid: Any):
    """What this thread reads meanwhile comes for the request ``rid``."""
    if rid is None:
        return to(None)
    with _lock:
        got = _book.get(str(rid))
        if got is None:
            got = _book[str(rid)] = Got()
            while len(_book) > MOST:
                _book.popitem(last=False)
    return to(got)


def carried(fn):
    """``fn`` for the threads of a pool: they read for whom this thread does."""
    got = now()
    if got is None:
        return fn

    def run(*args):
        with to(got):
            return fn(*args)

    return run


def by_request(whose: List[Optional[Got]]) -> List[List[int]]:
    """The positions of pages opened for the same request, together."""
    out: dict = {}
    for i, got in enumerate(whose):
        out.setdefault(id(got), []).append(i)
    return list(out.values())


def state(how: str, way: Optional[str] = None) -> None:
    """A recurrent state was read by this thread and looked at."""
    got = now()
    if got is not None:
        with _lock:
            got.states[how] += 1
            if way:
                got.ways.add(way)


def end(rid: Any) -> Optional[str]:
    """The request's end (the scheduler's thread; for most a look into an empty dict)."""
    if not _book:
        return None
    with _lock:
        got = _book.pop(str(rid), None)
    if got is None:
        return None
    from flliper.srt.mem_cache.storage.file import pageio

    n = dict(zip(pageio.SUM_COUNTS, got.pages))
    if not any(got.states.values()) and not any(n[k] for k in ("right", "bare", "part", "wrong")):
        return None
    line = ("%s rid=%s pages right=%d without_sum=%d part=%d wrong=%d again=%d | states right=%d without_sum=%d wrong=%d way=%s | sums=%s" % (
        MARK, rid, n["right"], n["bare"], n["part"], n["wrong"], n["again"], *(got.states[k] for k in STATES), "+".join(sorted(got.ways)) or "-",
        "on" if pageio.page_sum_on() and pageio.load() is not None else "OFF"))
    logger.info(line)
    return line
