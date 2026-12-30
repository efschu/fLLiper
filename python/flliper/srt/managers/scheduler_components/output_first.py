# SPDX-License-Identifier: Apache-2.0
"""FORMHP-OUTPUT-FIRST (nemochonk-1223): the tokens of a result leave the scheduler first, the cache hears of them behind that.

Both result functions booked before they spoke: the prompt's result went into the tree (insert, a second walk, the anchors' cap, the locks) and only then the first token went to the detokenizer; a request's last
tokens waited for its release the same way. The 95B, state 2b6a79557a, 23.12.2026, one follow-up question of 300 new tokens: 13 to 15 ms of the 154 ms to its first token, growing with the conversation
(``FORMHP-REQ-DONE`` / ``MAMBA-EVICT t_ms`` against the end of the pass), about 5 ms in front of an answer's last tokens. Nothing the output reads is written by a booking.

* The bookings run on the same thread, in the order they came, inside the same call and before its free group closes: whatever the loop takes up next -- the next question of the same conversation, too -- finds the tree
  as it did before. The scheduler reads no message in between.
* A booking the tree DECLINES (no slot for the state) is what it was: the request keeps its own rows, the answer goes on, the next question finds what the tree had. A booking that fails before anything was handed to
  the tree is declined the same way, by name (``UnifiedRadixCache.cache_unfinished_req``); one that fails inside the insert is raised as before: whose rows they are is not known then, and going on would answer wrongly.
* Off where the output reads the tree (a P/D group's finishing outputs, ``tp_prefill_max_tokens``), with hisparse, an offloaded session or a disaggregated server.

``FLLIPER_FORMHP_OUTPUT_FIRST`` = 1 (default) | 0 (book first, as before); also in the switch file."""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

from flliper.srt.environ import envs

logger = logging.getLogger(__name__)

STATS: Dict[str, int] = {"results": 0, "bookings": 0}


class Later:
    """The bookings of ONE result, to be run behind its output."""

    __slots__ = ("todo",)

    def __init__(self) -> None:
        self.todo: List[Callable[[], Any]] = []

    def add(self, fn: Callable[..., Any], *args: Any, **kw: Any) -> None:
        self.todo.append(lambda: fn(*args, **kw))

    def run(self) -> None:
        todo, self.todo = self.todo, []
        if todo:
            STATS["results"] += 1
            STATS["bookings"] += len(todo)
        for fn in todo:
            fn()


def later(proc: Any) -> Optional[Later]:
    """The list of this result's bookings, or None: book first. ``proc`` = the batch result processor."""
    if not envs.FLLIPER_FORMHP_OUTPUT_FIRST.get():
        return None
    sa = proc.server_args
    if (int(getattr(sa, "tp_prefill_max_tokens", 0) or 0) > 0 or getattr(sa, "enable_hisparse", False) or getattr(sa, "disaggregation_decode_enable_offload_kvcache", False)
            or getattr(proc, "kv_session_offload", None) is not None or str(getattr(proc.disaggregation_mode, "value", "null")).lower() != "null"):
        return None
    return Later()
