"""# Make SIGTERM converge -- refuse the refill, and bound the drain.

THE DEFECT. ``TokenizerManager.sigterm_watchdog`` drains in-flight requests
before it asks the schedulers to exit. That drain had no deadline and no
admission gate, so it could be kept alive forever by traffic that arrived
AFTER the shutdown began. Specimen
``$FLLIPER_RIG_ROOT/evidence-665-f1/window4A_teardown_hang_2114/``, 2026-08-23 21:15:

    Remaining number of requests 4   [fa8d, ed7c, fcc9, fab8]
    Remaining number of requests 3   [fa8d,       fcc9, fab8]
    Remaining number of requests 4   [fa8d,       fcc9, fab8, 873e]
    Remaining number of requests 3   [fa8d,       fcc9, fab8]

``873e...`` is admitted ten seconds into the shutdown. The count is not
converging; it is being refilled.

WHY THAT HOLDS THE GPUs. ``ShutdownReq`` is dispatched to the schedulers only
after the drain loop breaks. A scheduler checks ``gracefully_exit`` once per
event-loop iteration and sets it only when that request is dequeued, so a drain
that never breaks means a scheduler that never leaves its loop -- and the
``finally`` that runs ``release_distributed`` (the thing
``--scheduler-distributed-teardown`` arms) is downstream of exactly that. The
observed consequence is the one the window protocol pays for: SIGTERM to the
parent frees nothing, and the cards come back only after an explicit TERM to
each rank PID.

TWO HALVES, and neither is sufficient alone. Bounding the drain without the
gate turns every shutdown under load into a timeout, discarding requests that
would have finished. Gating admissions without the bound leaves a request that
genuinely never completes able to hold the instance forever. Together they give
the property the shutdown was always supposed to have: it converges, and it
converges quickly, and the deadline is a backstop rather than the mechanism.

This module is deliberately dependency-free so both halves can be tested
without constructing a server.
"""

from __future__ import annotations

import asyncio
import logging
from http import HTTPStatus
from typing import Any

logger = logging.getLogger(__name__)

# The drain loop's poll cadence, in seconds. Named here rather than written as
# a literal at the call site so the shutdown suite can drive many drain ticks
# without sleeping minutes of wall clock. (nemochonk-1223: 5.0 before -- a
# server with nothing open noticed its SIGTERM up to 5 s late, and a request's
# end the same; every restart paid for it.)
DRAIN_POLL_INTERVAL_S = 0.25
# How often the drain says what is still open while that number stays the same.
DRAIN_SAY_S = 5.0

# How long the drain may run before it stops waiting, in seconds.
#
# Chosen to be longer than any request this server answers in practice and far
# shorter than "forever". The gate above is what makes an ordinary shutdown
# finish in seconds; this is only reached when something in flight will not
# complete, which before was an unbounded hang.
#
# nemochonk-1223: 30 instead of 120. Whoever stops a server has a patience of
# their own (`docker stop -t 30` to `-t 100` here), and SIGKILL at its end cut
# every open stream without a word. The server's own end (:func:`end_open`) has
# to come first.
DEFAULT_DRAIN_TIMEOUT_S = 30.0

# From the named end of the open requests to the schedulers' ShutdownReq: the
# answers are written by the loop the drain runs in (milliseconds; the rest is
# for a slow client), and the schedulers take the ended requests off the cards.
END_OPEN_GRACE_S = 1.0

END_OPEN_REASON = ("The server is being restarted and this request did not finish in time. Send it again when the server is back: "
                   "what was computed of its prompt is kept.")


async def end_open(tm: Any) -> int:
    """nemochonk-1223 (a restart is allowed at any time): END_OPEN -- the drain's
    budget is over, every request still open ends with a named 503 (a stream gets its error event, a plain request its error answer:
    ``formhp_named_end``, the way a failed rank's requests end) instead of a cut line, and the schedulers drop them. -> how many.

    NOT the plain ``/abort_request`` alone: that ends a stream with finish_reason "abort" and half a text, which a client takes for an
    answer. A 503 it sends again. The prompt's finished chunks are in the tree and on the disk tier already (``formhp_l3d``), so the
    repeated request goes on where this one was. Never raises: the server's end must come."""
    try:
        from flliper.srt import formhp_named_end
        from flliper.srt.managers.schedule_batch import FINISH_ABORT

        n = formhp_named_end.end_open(tm, FINISH_ABORT(END_OPEN_REASON, HTTPStatus.SERVICE_UNAVAILABLE).to_json())
        tm.abort_request(abort_all=True)
        await asyncio.sleep(END_OPEN_GRACE_S)
        return n
    except Exception:  # noqa: BLE001 -- the server's end must come
        logger.warning("shutdown: the open requests could not be ended by name", exc_info=True)
        return 0


class ServerShuttingDown(ValueError):
    """A request arrived after SIGTERM started the drain.

    ``ValueError`` by inheritance ON PURPOSE. Every request entrypoint in this
    tree already has an ``except ValueError`` arm, so this refusal reaches the
    client as a proper response on every route the day it lands -- including
    routes added later that have never heard of this type. Entrypoints that DO
    know about it upgrade the status to 503 (Service Unavailable, which is what
    a shutting-down server owes a load balancer); the rest still refuse, with
    400. Refusing with the wrong status is a cosmetic defect. NOT refusing is
    the defect this class exists for, and it is the one that costs the cards.
    """


def drain_timeout_s(server_args: Any) -> float:
    """The drain budget in seconds; ``0.0`` means the unbounded loop.

    ``getattr`` with a default rather than attribute access: this is read on
    the shutdown path, where an older or partial ``ServerArgs`` must degrade to
    the shipped default instead of raising and leaving the instance up.

    An explicit ``0`` survives as ``0`` -- it is the documented bisecting mode,
    and a falsy-default here would silently turn it into the bounded one, which
    is precisely the kind of substitution that makes a bisect lie. A negative
    value means the same thing as zero; there is no wait shorter than none.
    """
    value = getattr(server_args, "shutdown_drain_timeout_s", None)
    if value is None:
        return float(DEFAULT_DRAIN_TIMEOUT_S)
    value = float(value)
    return value if value > 0.0 else 0.0
