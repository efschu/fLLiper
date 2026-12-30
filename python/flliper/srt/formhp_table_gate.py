# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (condition 1 for the stamped switch record): no result of a round is used before every 3080 has said with WHICH expert table it
computed it.

A 3080 changes its table at a round boundary only, one record at a time, and acks the record with the map digest and the round before which it applied it
(``formhp_control.KIND_F_ROUND_ACK``). So "record n before round R" from every card, compared with the host's own R, is the table version of every round. The host
launches one round ahead: the ack is normally read by the check after the next launch (``HostControl.verify(block=False)``). This module is the last chance -- the
scheduler asks it before it takes a result over (``Scheduler.process_batch_result``), also when no further round is launched: the last request finished or aborted.

``launched(result)`` right after a launch writes the round count into the result; ``accept(result)`` lets it pass when no record due at one of its rounds is still
unverified, else :meth:`HostControl.require_round` waits for the acks (they are on the link before the card's first partial of that round) and raises by name when a
round or a map differs. Cost without such a record: two attribute reads.
"""
from __future__ import annotations

import sys
from typing import Any, Callable, Optional

_CTL: Optional[Any] = None
_ROUND_NO: Optional[Callable[[], int]] = None
ATTR = "_formhp_round_end"


def install(control: Any, round_no: Callable[[], int]) -> None:
    """The host's control channel and its round counter (``formhp_construct``)."""
    global _CTL, _ROUND_NO
    _CTL, _ROUND_NO = control, round_no


def installed(control: Any) -> bool:
    return _CTL is not None and _CTL is control


def reset_for_tests() -> None:
    install(None, None)   # type: ignore[arg-type]


def launched(result: Any) -> None:
    """``result`` = what the launch just returned: its rounds are below the cursor's round now. (One that names its last round itself keeps that: another was launched since, formhp_rounds_ahead.)"""
    if _CTL is None or result is None or _ROUND_NO is None or getattr(result, ATTR, None) is not None:
        return
    try:
        setattr(result, ATTR, int(_ROUND_NO()))
    except AttributeError:   # a result type without a __dict__: it is asked for at once in ``accept`` (no round count = every round so far)
        pass


def accept(result: Any) -> None:
    """Before ``result`` is taken over. Raises ``FormhpTierMapDivergence`` / ``FormhpControlError`` -- the result is not used."""
    ctl = sys.modules.get("flliper.srt.layers.moe.formhp_control")
    if ctl is not None:
        ctl.end_if_torn()      # (several rounds are taken over between two ticks of the scheduler, and a table that broke off sent no record this gate could ask for)
    c = _CTL
    if c is None or not getattr(c, "_round_ack", 0) or getattr(c, "expected_fp", None) is None:
        return
    end = getattr(result, ATTR, None)
    c.require_round(int(end) if end is not None else int(_ROUND_NO()))   # type: ignore[misc]


def landed() -> None:
    """Right behind the wait for a result, in front of its tokens: whatever the cards have said of a record that named no round (the exchange at rest, the ladder of the K/V, a V100 that answers with its next round) is compared
    now. Such a record is looked at behind the launch of the round after it, when the round before is often still computed, and the answers were not there yet; behind the result they are: a card answers in front of its first
    partial. Raises as :func:`accept` does. Without a record outstanding: a few attribute reads; with one: a bounded read a card, and what is not there is asked for again with the next result."""
    c = _CTL
    if c is not None:
        fn = getattr(c, "look_behind_a_result", None)
        if fn is not None:
            fn()
