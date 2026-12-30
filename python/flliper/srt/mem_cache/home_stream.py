# SPDX-License-Identifier: Apache-2.0
"""FORMHP-HOME-STREAM (qwen-1226): the cache's numbers live on the planner's stream, and whoever works on them works there.

WHAT LIVES THERE. The rows of keys and values and the slots of recurrent states a tree node holds, the free lists of the allocators, the table of the requests' rows: small tensors on the card, made, read
and dropped by the scheduler's thread. torch hands a block that was dropped to the next tensor made on the SAME stream at once; the stream's own order is what makes that right. Work on such a tensor that
is queued on another stream stands outside that order: the block has a new owner, and new contents, before the other stream has come to read it.

WHAT HAPPENED. The rows a decode run needs are reserved while the forward's stream is current (formhp_round_run_sched, dflash_info_v2). With the pool nearly full the reservation clears the tree there, and the
planner's stream did not wait for it. On bea1fae7ff, 97 % of the rows in use, the slot number of a node that was cleared (45) had been overwritten when the forward's stream read it: 32 769 went back to the
free list, the filler of a page release on the planner's stream (number of pages + 1). That number names no slot and was caught. Any other small number would have given a slot away that somebody else holds.
A list made over there and read at home without a wait is the same fault the other way round.

WHAT HOLDS NOW
* :func:`at_home` -- what works on the cache's numbers runs on the planner's stream, whoever calls: that stream comes behind what the caller has queued, the caller behind what was done.
* :func:`keep_home` -- the allocators' ways in, the clearing of the tree and the release of a request's rows go through it. At home that costs one comparison. Away from home it is right all the same, and
  said once a place (:data:`AWAY` counts), so a new caller on a strange stream shows itself by name and not by a wrong answer.
* :func:`read_here` -- a tensor made on a third stream is announced where it is read (``record_stream``): its block stays out of the pool until the reading is through.

Nothing here waits for the card. No home (no card, a rank without this scheduler, before its loop runs): everything as before.

Fremdprojekte: SGLang (Apache-2.0) has the same reservation, asked for by its planner on the planner's own stream (read on its main branch, 12/2026): right there; the caller on the forward's stream is this
fork's. torch.cuda._sanitizer (BSD-3) names such pairs; its rules are the ones the tests run by (formhp_card_sim)."""
from __future__ import annotations

import contextlib
import functools
import logging
import sys
import types
from typing import Any, Callable, Dict, Iterator, List, Optional

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-HOME-STREAM"
_HOME: List[Any] = [None]
#: place -> how often it was asked for on another stream than the planner's
AWAY: Dict[str, int] = {}


def settle(stream: Any) -> None:
    """The scheduler's loop begins on ``stream`` (None = there is no card)."""
    _HOME[0] = stream


def stream() -> Optional[Any]:
    return _HOME[0]


def away() -> Optional[Any]:
    """The current stream where it is not the planner's; None = at home, or there is no home."""
    home = _HOME[0]
    if home is None:
        return None
    cur = torch.cuda.current_stream()
    return None if cur == home else cur


def _said(what: str) -> None:
    n = AWAY[what] = AWAY.get(what, 0) + 1
    if n == 1 or (n >= 1024 and n & (n - 1) == 0):
        f, at = sys._getframe(2), []
        while f is not None and len(at) < 5:
            name = f.f_code.co_filename.rsplit("/", 1)[-1]
            if f.f_code is not FRAME and name != "contextlib.py":
                at.append(f"{name}:{f.f_lineno} {f.f_code.co_name}")
            f = f.f_back
        logger.info("%s n=%d: %s was asked for on another stream than the planner's; it runs on the planner's, each behind the other (%s)", MARK, n, what, " < ".join(at))


@contextlib.contextmanager
def at_home(what: str) -> Iterator[Optional[Any]]:
    """The body runs on the planner's stream. Yields the caller's stream where that was another one (what is handed to it is lent: :func:`lend`)."""
    cur = away()
    if cur is None or torch.cuda.is_current_stream_capturing():
        yield None
        return
    _said(what)
    home = _HOME[0]
    home.wait_stream(cur)               # the caller's lengths and rows are read here
    try:
        with torch.cuda.stream(home):
            yield cur
    finally:
        cur.wait_stream(home)           # ... and what is made here is read over there


def lend(made: Any, to: Any) -> None:
    """Tensors made at home and handed to a caller on ``to``: their blocks stay out of the pool until ``to`` is through with them, whenever the last reference goes."""
    for t in made if isinstance(made, (tuple, list)) else (made,):
        if isinstance(t, torch.Tensor) and t.is_cuda:
            t.record_stream(to)


def read_here(*tensors: Any) -> None:
    """The current stream reads ``tensors`` and the caller may drop them right behind it: one made on another stream keeps its block until this one is through. (On its own stream torch does nothing.)"""
    if _HOME[0] is None:
        return
    cur = None
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.is_cuda:
            cur = cur or torch.cuda.current_stream()
            t.record_stream(cur)


def homely(fn: Callable[..., Any], what: str) -> Callable[..., Any]:
    """``fn`` at home, whoever calls; what a caller elsewhere brings is announced here, what it takes along is lent to it."""

    @functools.wraps(fn)
    def run(*a: Any, **k: Any) -> Any:
        if _HOME[0] is None or away() is None:
            return fn(*a, **k)
        with at_home(what) as caller:
            read_here(*a, *k.values())
            made = fn(*a, **k)
        if caller is not None:
            lend(made, caller)
        return made

    return run


#: the frame :func:`homely` puts on the stack of everything it wraps: who walks the stack to name a caller steps over it (``f.f_code is FRAME``)
FRAME = next(c for c in homely.__code__.co_consts if isinstance(c, types.CodeType) and c.co_name == "run")


def at_home_call(what: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """:func:`homely` as a decorator."""
    return lambda fn: homely(fn, what)


def keep_home(cls: type, *names: str) -> type:
    """The methods ``names`` of ``cls`` run at home."""
    for n in names:
        setattr(cls, n, homely(vars(cls)[n], f"{cls.__name__}.{n}"))
    return cls
