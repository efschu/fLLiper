# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224 FORMHP-PROBES: a round that only answers a probe teaches the placement of the experts nothing.

An idle Nano (f0e88afad1, 24.12.2026) was asked for its health 574 times and by nobody for anything else. The 1 148 rounds of those answers were counted like any other: 1 560 moves of experts,
28 of the 5090's 154 a layer exchanged for the ones the health token uses; what the last conversation had taught was aged with every round, and the heat file of the next boot collects them too. A health
question asks far less often since (``FLLIPER_HEALTH_GENERATE_EVERY_S``), but any other short self-test would do the same.

A probe is a request with no answer to place experts for: the server's own health question, or one of at most :data:`ROWS` tokens that asks for one token at most (a ping). A pass or a round whose requests
are ALL probes is computed as ever; its routing goes to no heat, no counter and no clock of the exchange (formhp_graph_window: the decode's takes; formhp_construct ``prefill_counts``: a prompt's). As soon
as a real request runs beside it everything counts. ``FLLIPER_FORMHP_PROBE_HEAT=1`` = probes count, as before."""
from __future__ import annotations

import logging
import os
from typing import Any, Dict

logger = logging.getLogger(__name__)

MARK = "FORMHP-PROBES"
ENV = "FLLIPER_FORMHP_PROBE_HEAT"
#: a prompt of more tokens is read for something (a client that warms its cache asks for one token too)
ROWS = 64
#: are the requests of the batch that runs now all probes? Written by :func:`note_batch` on the scheduler thread in front of every forward, read inside it and at its launch
NOW = [False]
STATS: Dict[str, int] = {"takes": 0, "rounds": 0, "prompts": 0}


def count_on() -> bool:
    return str(os.environ.get(ENV, "") or "0").strip().lower() in ("1", "true", "on", "yes")


def is_probe(req: Any) -> bool:
    from flliper.srt.constants import HEALTH_CHECK_RID_PREFIX

    if str(getattr(req, "rid", "") or "").startswith(HEALTH_CHECK_RID_PREFIX):
        return True
    n = getattr(getattr(req, "sampling_params", None), "max_new_tokens", None)
    ids = getattr(req, "origin_input_ids", None)
    return n is not None and int(n) <= 1 and ids is not None and len(ids) <= ROWS


def note_batch(batch: Any) -> bool:
    """The one funnel in front of every forward (``formhp_scheduler_hooks.chunk_fit_note_forward``). A batch with a real request in front costs one look. Never raises: unreadable = it counts."""
    try:
        reqs = getattr(batch, "reqs", None) or ()
        NOW[0] = bool(reqs) and all(is_probe(r) for r in reqs) and not count_on()
    except Exception as exc:  # noqa: BLE001
        NOW[0] = False
        logger.debug("%s a batch was not readable: %s: %s", MARK, type(exc).__name__, exc)
    return NOW[0]


def left_out(kind: str, rounds: int = 0) -> None:
    """One take (``takes``) or one prompt's window (``prompts``) that reached no heat; a line at the 1st, 2nd, 4th ... take."""
    STATS[kind] += 1
    STATS["rounds"] += int(rounds)
    n = STATS["takes"]
    if kind == "takes" and n & (n - 1) == 0:
        logger.info("%s %d take(s) of %d round(s) that answered nothing but a probe (a health question, a one-token ping) and %d prompt window(s) of such are in no heat: the placement stays with what the "
                    "conversations taught (%s=1 = they count, as before)", MARK, n, STATS["rounds"], STATS["prompts"], ENV)
