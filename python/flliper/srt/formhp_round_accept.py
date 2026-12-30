# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222: the last look at a decode round before its tokens are used.

When a captured round fails on the card -- a 3080's partial or the CPU tier's answer did not arrive in time, a protocol error, a router id outside the map -- its
kernels set a sticky word and every later round runs through without waiting for anyone: the sums lack experts, the tokens are wrong. The host read that word at
the next launch, and only when the copy of the LAST launched round was complete. Since the host launches one round ahead that is never the case while a decode runs:
the check slept from round to round until the decode paused. Measured (FORMHP-HEAT-FEED, the same read): up to 3208 rounds in a row (77940b7d7f, bs1, ~35 s), 2022 on
787479362f -- and nothing bounds it but the end of the answer. Until then every token of the failed round and of all rounds behind it went to the client, their
K/V into the cache.

``accept(result)`` is called by the scheduler right after the wait for a decode round's result. The state words of that round were copied to the host behind its graph
and before its result (one stream), so the verdict is there without another wait: one look at two words in pinned memory. A verdict is raised by name
(``FormhpGraphRuntime.accept_round``) BEFORE a token of the round is taken over. No switch: a wrong token is never an option.
"""
from __future__ import annotations

import weakref
from typing import Any, Optional

_GRAPH: Optional["weakref.ref[Any]"] = None


def install(graph: Optional[Any]) -> None:
    """The captured window's runtime of this process's host (``FormhpGraphRuntime.__init__``); None = none (tests)."""
    global _GRAPH
    _GRAPH = weakref.ref(graph) if graph is not None else None


def accept(result: Any) -> None:
    """Before the tokens of ``result`` are taken over. Raises by name when the card gave up one of its rounds; without a Form B host one global read."""
    r = _GRAPH
    if r is None:
        return
    g = r()
    if g is not None:
        g.accept_round()
