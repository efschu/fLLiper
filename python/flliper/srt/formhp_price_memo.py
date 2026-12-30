# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: one width decision works every price out once.

WHY (run 8, 9a82c284cd, 23.12.): between two pieces of a prompt the width decision took 24-28 ms of the scheduler thread (45 gaps, median) while every card stood still; the 95B's takes 5-10. A profile
over what a server has learned after an hour: a decision asks for ~30 widths (the search, the search with the kept pool dropped, the guards, the hold, the line) and for each of them
``formhp_pfpool.price_parts`` two or three times; every price cuts the pass into its wavefront ranges eight times (``planned_form``: 172 x a decision) and reads the environment ~60 times (1 900 x).

WHAT. While a decision is open (:func:`decision` around it, :func:`begin` once it has learned from the pass before), a function marked :func:`once` answers the same question with the same answer. The
prices are functions of what the server has learned, of the kept pools and of the switches; none of them moves inside a decision but the three that ``_drop_option`` and the kept pools move -- they are part of
the question (``key``). Outside a decision, on another thread, and after it nothing is kept. ``FLLIPER_FORMHP_PRICE_MEMO=0``: every price is worked out anew, as before.

Fremdprojekte: functools.lru_cache keeps for the process and shares between threads -- here an answer is right for one decision only; nothing else needed."""
from __future__ import annotations

import functools
import os
import threading
from typing import Any, Callable, Optional

ENV = "FLLIPER_FORMHP_PRICE_MEMO"


class _Here(threading.local):
    depth = 0
    memo: Optional[dict] = None


_HERE = _Here()
STATS = {"decisions": 0, "asked": 0, "worked_out": 0}


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def decision(fn: Callable) -> Callable:
    """The function that decides: whatever happens in it, nothing is kept behind it."""

    @functools.wraps(fn)
    def run(*a: Any, **kw: Any) -> Any:
        before, _HERE.memo = _HERE.memo, None
        _HERE.depth += 1
        try:
            return fn(*a, **kw)
        finally:
            _HERE.depth -= 1
            _HERE.memo = before

    return run


def begin() -> None:
    """From here to the end of the decision the prices stand still (what the pass before taught is learned, what was to be given back is given back)."""
    if _HERE.depth > 0 and on():
        _HERE.memo = {}
        STATS["decisions"] += 1


def once(key: Optional[Callable[[], Any]] = None) -> Callable:
    """The answer of a decision's first question is the answer of all of them; ``key`` = what may move inside a decision."""

    def mark(fn: Callable) -> Callable:
        name = fn.__qualname__

        @functools.wraps(fn)
        def ask(*a: Any, **kw: Any) -> Any:
            memo = _HERE.memo
            if memo is None:
                return fn(*a, **kw)
            q = (name, a, tuple(sorted(kw.items())) if kw else (), key() if key is not None else None)
            STATS["asked"] += 1
            got = memo.get(q, memo)
            if got is memo:
                STATS["worked_out"] += 1
                got = memo[q] = fn(*a, **kw)
            return got

        return ask

    return mark
