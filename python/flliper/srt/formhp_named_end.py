# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222: the server ends -- every open request hears why, before it does.

When a rank fails (a card gave a decode round up: ``formhp_round_accept``; a CUDA error; an OOM; a rank the kernel killed) the HTTP process gets SIGQUIT. It ran the
crash diagnostics, which block its event loop, and then killed the process tree: every client hung (19.12., 73 s) and then lost its connection
without a word.

Now the HTTP process -- the one place that knows ALL open requests: running, waiting, parked, still in a prefill -- ends them first with a named 503 (a stream gets its
error event, a plain request its error answer), gives its own loop ``GRACE_S`` to write them out, and only then runs the diagnostics and the kill as before.

The reason is the failed rank's own words (:func:`tell`, one ``AbortReq(abort_all)`` ahead of the signal). They come by socket, the signal does not: words still under way
have ``WORDS_S`` to arrive, then a general text goes out (a rank the kernel killed says nothing).

Nothing of these requests reaches the cache or the disk tier: both are fed by the scheduler's result path alone, and that has ended; a round the card gave up never enters
it (its tokens are not taken over). No request is served on after a card gave up: a clean end is better than a wrong text.
"""
from __future__ import annotations

import asyncio
import logging
from http import HTTPStatus
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-NAMED-END"
#: how long the failed rank's own words may still be under way when the signal is here
WORDS_S = 0.2
#: from the signal to the kill: the error answers are written by the loop the handler runs in (milliseconds; the rest is for a slow client)
GRACE_S = 1.0
GENERAL = "a process of the server ended"


def reason(what: str) -> Dict[str, Any]:
    from flliper.srt.managers.schedule_batch import FINISH_ABORT

    return FINISH_ABORT(f"The server stopped: {what}. This request ended early and is not cached; send it again when the server is back.",
                        HTTPStatus.SERVICE_UNAVAILABLE).to_json()


def tell(scheduler: Optional[Any], exc: Optional[BaseException]) -> bool:
    """The failed rank, right before it signals its parent: its reason to the HTTP process. Never raises (a rank without the socket: nothing)."""
    try:
        from flliper.srt.managers.io_struct import AbortReq

        text = " ".join(str(exc).split())[:400]
        scheduler.ipc_channels.send_to_tokenizer.send_output(AbortReq(abort_all=True, finished_reason=reason(f"{type(exc).__name__}: {text}")))
        return True
    except Exception as e:  # noqa: BLE001 -- the general text goes out instead
        logger.warning("%s: the failed rank could not name its reason (%s: %s)", MARK, type(e).__name__, e)
        return False


def _open(tm: Any) -> List[str]:
    return [rid for rid, st in list(tm.rid_to_state.items()) if not getattr(st, "finished", False)]


def end_open(tm: Any, finished_reason: Optional[Dict[str, Any]] = None) -> int:
    """The HTTP process: every open request ends with ``finished_reason`` (``TokenizerManager._handle_abort_req``, the path of any abort). -> how many."""
    from flliper.srt.managers.io_struct import AbortReq

    fr, n = finished_reason or reason(GENERAL), 0
    if getattr(tm, "crash_dump_folder", None):
        return 0                                         # the crash dump lists the OPEN requests: written first, the end as before
    try:
        fr = dict(fr, status_code=HTTPStatus(int(fr.get("status_code") or 503)))   # (msgpack brings the bare number; a stream's error event asks for the type)
    except ValueError:
        fr = dict(fr, status_code=HTTPStatus.SERVICE_UNAVAILABLE)
    for rid in _open(tm):
        try:
            tm._handle_abort_req(AbortReq(rid=rid, finished_reason=dict(fr)))
            n += 1
        except Exception:  # noqa: BLE001 -- one request never keeps the others from their answer
            logger.warning("%s rid=%s: not ended by name", MARK, rid, exc_info=True)
    if n:
        tm.__dict__["_named_end_n"] = tm.__dict__.get("_named_end_n", 0) + n      # their answers are still to be written out (before_kill waits)
        logger.error("%s %d open request(s) ended with %s: %s", MARK, n, fr.get("status_code"), fr.get("message"))
    return n


def before_kill(tm: Any, kill: Callable[[], None]) -> None:
    """SIGQUIT's handler, in the HTTP process's event loop: the open requests get their answer, then ``kill`` (the diagnostics and the end, as before). Without a running
    loop, or with no request open and none ended by the failed rank's words a moment ago, ``kill`` runs at once; a second signal (the other ranks fail too) finds the
    end already on its way."""
    try:
        if tm.__dict__.get("_named_end_on_its_way", False):
            return
        loop = asyncio.get_running_loop()
        waits = bool(_open(tm) or tm.__dict__.get("_named_end_n")) and not getattr(tm, "crash_dump_folder", None)
        if waits:
            loop.call_later(WORDS_S, end_open, tm)
            loop.call_later(GRACE_S, kill)
            tm.__dict__["_named_end_on_its_way"] = True
    except Exception:  # noqa: BLE001 -- nothing here may keep the server from ending
        waits = False
    if not waits:
        kill()
