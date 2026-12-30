# SPDX-License-Identifier: Apache-2.0
"""FORMHP-QUEUE-WAIT (nemochonk-1223, pd-v100): a request waited beside a free seat -- how long, and what kept it.

Device, 23.12. (4ced88539f): eight requests at once, and two of them waited eight seconds although two seats were open. The reason stood in the log only because a summary line carried
the last pass's note by chance. In December's eleven-day log requests waited beside a free seat 157 times; for most of them no reason is written anywhere.

The host's admission leaves a note when a pass takes nobody (``Scheduler._admission_decline_note``), the adder a stamp when it refuses one request. This book adds up, for every waiting request,
the time in which a seat was free, under the word of the pass that left it waiting -- a pass's word holds until the next pass, a C++ decode run in between is part of it -- and writes ONE line when
the wait ends:

  FORMHP-QUEUE-WAIT rid=.. new=46 waited_s=10.35 beside_a_free_seat_s=7.90 why=full(no_allocatable_reqs_gate):7.90 end=admitted seats=8 running=6 queue=0 n=1

from ``FLLIPER_FORMHP_QUEUE_WAIT_S`` (default 1.0 s) beside a free seat on; 0 = off. A request that still waits after ten times that gets one line of its own (``end=still_waiting``), so that one
nobody ever takes is seen as well. The words: full(X) = the batch's "full" memo, written by X; refused:X = the adder refused this request (its gate); skipped:X = the pass passed over it;
prompt = another request's prompt was read; no_pass_yet = it arrived and no pass had looked at it; every other word is the gate that ended the pass.

It only watches: no admission, no timer, nothing per decode round (a pass runs between two decode runs), one length test while nobody waits. What it names is a breach of SCHEDULER_RULES R2 (a short
request at once) or R7 (a request D cannot take is a defect); it changes neither.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-QUEUE-WAIT"
ATTR = "_formhp_queue_wait"      # on the scheduler: one book a scheduler
STILL = 10.0                     # times the limit: a request nobody takes is said before its end


def limit_s() -> float:
    """``FLLIPER_FORMHP_QUEUE_WAIT_S`` (read once a scheduler)."""
    from flliper.srt.environ import envs

    return max(0.0, float(envs.FLLIPER_FORMHP_QUEUE_WAIT_S.get()))


class _Wait:
    __slots__ = ("t0", "why", "by", "free", "said", "new")

    def __init__(self, t0: float, new: Any):
        self.t0, self.why, self.by, self.free, self.said, self.new = t0, "no_pass_yet", {}, 0.0, False, new

    def add(self, s: float) -> None:
        self.free += s
        self.by[self.why] = self.by.get(self.why, 0.0) + s


class _Book:
    __slots__ = ("limit", "open", "t", "free", "setter", "refused", "n", "errors")

    def __init__(self, limit: float):
        self.limit, self.open, self.t, self.free, self.setter, self.refused, self.n, self.errors = limit, {}, None, False, "-", {}, 0, 0


def _seats(sched: Any) -> int:
    """The seats a request can take now: the mapped ones of the seat ladder, without a ladder all of the server's."""
    from flliper.srt import formhp_seats

    n = formhp_seats.granted_seats()
    return int(n if n is not None else getattr(sched, "max_running_requests", 0) or 0)


def _word(sched: Any, book: _Book, admitted: bool) -> str:
    """What this pass says to those it left waiting."""
    if admitted:
        return "prompt"
    note = str(getattr(sched, "_admission_decline_note", None) or "")
    if note.startswith("gate=batch_full_or_empty_queue(batch_is_full=1"):
        return f"full({book.setter})"
    if note.startswith("loop_skips("):
        return "skipped:" + "+".join(sorted(set(re.findall(r"(\w+)=\d+\(first=", note)))) if "=" in note else "skipped"
    if note.startswith("gate="):
        return note[5:].split("(", 1)[0]
    return note.replace("=", ":") or "no_word"


def _say(book: _Book, rid: str, w: _Wait, now: float, end: str, seats: int, running: int, queue: int) -> None:
    book.n += 1
    why = ",".join(f"{k}:{v:.2f}" for k, v in sorted(w.by.items(), key=lambda x: -x[1])[:5])
    logger.info("%s rid=%s new=%s waited_s=%.2f beside_a_free_seat_s=%.2f why=%s end=%s seats=%d running=%d queue=%d n=%d%s", MARK, rid, w.new, now - w.t0, w.free, why, end, seats, running,
                queue, book.n, "" if book.n > 2 else " (seconds under each word, the longest first; full(X) = the memo X wrote, refused:X = the adder's gate for this request)")


def note_refusal(sched: Any, req: Any, adder: Any) -> None:
    """The adder refused ``req`` in this pass (``formhp_scheduler_hooks.note_admit_refused``): its own gate counts, not the pass's word."""
    book = sched.__dict__.get(ATTR)
    if book is None:
        return
    from flliper.srt.pdflip.d_admit_refusal import STAMP_ATTR

    rid, st = str(getattr(req, "rid", "")), getattr(adder, STAMP_ATTR, None)
    book.refused[rid] = "refused:" + (str(st[1]) if isinstance(st, tuple) and len(st) == 4 and st[0] == rid else "unstamped")


def note_pass(sched: Any, new_batch: Any, running_batch: Any, now: Optional[float] = None) -> None:
    """Behind every decision of ``Scheduler.get_next_batch_to_run`` (Form B host), whatever it was: a prompt pass, a pass that took nobody, or none at all. Never raises."""
    book: Optional[_Book] = sched.__dict__.get(ATTR)
    try:
        if book is None:
            book = sched.__dict__[ATTR] = _Book(limit_s())
        if book.limit <= 0.0:
            return
        now = time.perf_counter() if now is None else now
        _pass(sched, book, new_batch, running_batch, now)
    except Exception as e:  # noqa: BLE001 -- it only watches; named once, then counted
        if book is not None:
            book.errors += 1
        if book is None or book.errors == 1:
            logger.warning("%s failed: %s: %s", MARK, type(e).__name__, e)


def _entry(req: Any, now: float) -> float:
    """When it began to wait: its entry into the queue; one that ran before and came back waits from now on."""
    ts = getattr(req, "time_stats", None)
    t = float(getattr(ts, "wait_queue_entry_time", 0.0) or 0.0)
    return t if 0.0 < t <= now and not float(getattr(ts, "forward_entry_time", 0.0) or 0.0) > 0.0 else now


def _pass(sched: Any, book: _Book, new_batch: Any, running_batch: Any, now: float) -> None:
    setter = getattr(sched, "_pp_batch_full_setter", None)
    if setter:
        book.setter = str(setter)
    taken = {str(r.rid): r for r in new_batch.reqs} if new_batch is not None else {}
    queue = {str(r.rid): r for r in (sched.waiting_queue or ())}
    running = len(running_batch.reqs) if running_batch is not None and running_batch.reqs is not None else 0
    busy = running + (len(taken) if taken else int(getattr(sched, "chunked_req", None) is not None))
    seats = _seats(sched)
    if book.open or taken:
        for rid, r in taken.items():                       # its first pass takes it: the way there is a wait as well (a decode run that nobody ended)
            if rid not in book.open and book.free:
                w = _Wait(_entry(r, now), _new(r))
                w.add(now - w.t0)
                if w.free >= book.limit:
                    _say(book, rid, w, now, "admitted", seats, running, len(queue))
        for rid, w in list(book.open.items()):
            if book.free and book.t is not None:
                w.add(now - book.t)
            if rid not in queue:
                del book.open[rid]
                if w.free >= book.limit:
                    _say(book, rid, w, now, "admitted" if rid in taken else "gone", seats, running, len(queue))
            elif w.free >= STILL * book.limit and not w.said:
                w.said = True
                _say(book, rid, w, now, "still_waiting", seats, running, len(queue))
    if queue:
        word = _word(sched, book, bool(taken))
        for rid, r in queue.items():
            w = book.open.get(rid)
            if w is None:
                w = book.open[rid] = _Wait(_entry(r, now), _new(r))
                if book.free:
                    w.add(now - w.t0)
            w.why = book.refused.get(rid) or (f"held_after:{w.why.split(':', 1)[-1]}" if word == "pdflip_d_head_hold" and w.why != "no_pass_yet" else word)
    if book.refused:
        book.refused.clear()
    book.t, book.free = now, seats > busy


def _new(req: Any) -> Any:
    try:
        return len(req.origin_input_ids)
    except Exception:  # noqa: BLE001
        return "-"
