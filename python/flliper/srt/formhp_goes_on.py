# SPDX-License-Identifier: Apache-2.0
"""A forward that computes a whole prompt says after every piece of it that it goes on.

One forward may run for minutes: DeepSeek-V4.1 reads a prompt of a million tokens in a single one (``deepseek_v41_server._wide_pieces``). The scheduler counts forwards where they begin (``forward_ct``), and two watchers take a
counter that stands still for a forward that hangs: after 30 s a line and the stack (``invariant_checker.check_forward_hang_once``), after ``--watchdog-timeout``, 300 s unless somebody says otherwise, the end of the process
(``create_scheduler_watchdog``). They read :func:`count` and :func:`last` beside it. Only a piece that is through counts, so a forward that hangs says nothing and is found as before, behind its last piece.

Only the host's process counts, and only it has to. The partner cards' processes leave the scheduler at the boot (``formhp_detach``): from then on they have no batch (``Scheduler.cur_batch_for_debug`` stays None, which both watchers
ask first) and stand in ``FormhpPeerRuntime.serve_forever``, whether a round of an ordinary pass is under way there or their stage of the pipeline is computed beside it on a thread of its own (``formhp_pd_stage.Service``). What watches
them is the board of the detach and the stage's own steps. Where the detach is off or refused they do run a batch with the host's; but then nobody comes through ``serve_forever``, so no stage is rehearsed and no prompt goes through all
cards. Who computes a stage inside a scheduler's forward has to count its pieces there, too."""

from __future__ import annotations

import logging
import time
from typing import Optional, Tuple

logger = logging.getLogger(__name__)
MARK = "FORMHP-GOES-ON"
#: a forward shorter than this is not worth a line
LONG_S = 30.0


class _Said:
    pieces, at = 0, 0.0                                      # (of the whole process; time.monotonic() of the last one, 0 = none yet)
    began, since, first, longest = 0.0, 0.0, 0, 0.0          # (of the forward in hand)
    far: Tuple[str, int, int] = ("", 0, 0)                   # (of the prompt in hand: the request, tokens through, tokens in all)


def begins() -> None:
    """The pieces of a forward begin. (That says nothing yet: a forward may hang in front of its first one.)"""
    _Said.began = _Said.since = time.monotonic()
    _Said.first, _Said.longest = _Said.pieces, 0.0


def piece(rid: str = "", through: int = 0, whole: int = 0) -> None:
    """One of them is through, and what comes behind it goes on from there: ``through`` of the ``whole`` tokens of request ``rid`` are computed. (The one place where that is known while the scheduler is in the forward:
    whoever publishes it does it here.)"""
    now = time.monotonic()
    _Said.far = str(rid), int(through), int(whole)
    _Said.longest, _Said.since = max(_Said.longest, now - _Said.since), now
    _Said.pieces, _Said.at = _Said.pieces + 1, now


def over(who: str) -> None:
    """All that this forward computes in pieces is through."""
    took, n = time.monotonic() - _Said.began, _Said.pieces - _Said.first
    if n and took >= LONG_S:
        logger.info("%s %s: one forward of %.0f s with %d pieces, at most %.1f s from one to the next; the scheduler's watchdog counts from the last piece, not from the forward's beginning", MARK, who, took, n, _Said.longest)


def count() -> int:
    return _Said.pieces


def last() -> Optional[float]:
    return _Said.at or None


def how_far() -> Tuple[str, int, int]:
    return _Said.far
