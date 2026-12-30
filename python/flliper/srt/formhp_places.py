# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PLACES: a prompt is admitted when its conversation has a place on the card, not before.

A model whose conversations have places of their own on the card (DeepSeek-V4.1, models/deepseek_v41_keep) says which one the next prompt gets, and whether its memory and its rows are there yet. While they come beside the
rounds of the others the prompt stays in the queue, and the others go on: the scheduler asks again in its next turn. Only the first in the queue is asked for; one prompt a pass (``--prefill-max-requests 1``).

And a prompt that has begun is read to its end before another one begins (:func:`one_prompt`): what lies between two of its pieces lies in buffers there are once, whatever places there are, and its middle runs through all
cards ahead of the runtime (deepseek_v41_pd). A short request that had a pass of its own between two pieces, as formhp_short_first gives it, left the long prompt nothing to go on from. It comes behind the prompt that is
being read, and in front of the next long one (``formhp_short_first.short_before_long``).

AN ANSWER THAT WAITS. Several answers may grow beyond what the card has, also when the experts have given what they can. Then the one that began last waits (:func:`pause`): it leaves the batch the way the runtime retracts a
request, but its pages stay in the tree and its rows are in host RAM. It is the first in the queue from then on, in front of every new prompt, and nobody is admitted before it is. When there is room for all of it and for the
next chunk of everybody else, it is read again: a token or two, for the rest is known. Nothing it has said is said again, and its client gets what a client gets while a long prompt is read.

WHO DOES NOT FIT ALONE EITHER. What the owner of the card keeps free for others is nobody's (formhp_talks). Beside other answers a prompt that would need it waits. If nobody else is served, nothing is on its way back and the experts
have had :data:`GIVE_UP_S` to leave, it is refused (:func:`turn_away`): how much is missing, and what helps. An answer that is alone and cannot grow ends in front of the end of its memory, as one that has had all its tokens
(:func:`_ends_in_time`)."""

from __future__ import annotations

import logging
import time
from http import HTTPStatus
from typing import Any

from flliper.srt import formhp_vram_rest as rest

logger = logging.getLogger(__name__)
MARK = "FORMHP-PLACES"
#: on a request: its answer waits for room on the card; when that began (time.monotonic); how often it has
PAUSED, SINCE, TIMES = "_places_paused", "_places_since", "_places_times"
#: rows a prompt's pass can have at the least beside all conversations, for one that has as many left: a pass of 2 000 rows takes 1 GiB, one of twice as many 2.5. Narrower ones fit in less, and a long prompt is read in
#: thousands of them while everybody's answer stands
PASS_ROWS = 2048
#: s a prompt waits, with nobody else served, for memory that has to come from experts, before it is refused; and after which they are told to go and are waited for
GIVE_UP_S, GO_S = rest.GIVE_UP_S, 1.0
OUT = "_places_out"


def _model(sched: Any) -> Any:
    return getattr(getattr(getattr(sched, "tp_worker", None), "model_runner", None), "model", None)


def keeper_of(sched: Any) -> Any:
    """Who gives the places; None = this model's conversations have none, or there is one only."""
    k = getattr(_model(sched), "keeper", None)
    return k if getattr(k, "several", False) is True else None


def one_prompt(sched: Any) -> bool:
    """Nobody else's prompt may come between two pieces of one. (With one place nobody else has a request slot meanwhile.)"""
    talks = getattr(getattr(_model(sched), "fixed", None), "talks", 1)
    return isinstance(talks, int) and talks > 1


def _tables(sched: Any) -> Any:
    """The conversations' memory where it grows with them (formhp_talks.Talks), else None."""
    t = getattr(getattr(_model(sched), "fixed", None), "tables", None)
    return t if hasattr(t, "kept") else None


def _tokens(req: Any) -> int:
    return len(req.origin_input_ids) + len(getattr(req, "output_ids", None) or ())


def _somebody_runs(sched: Any) -> bool:
    return bool(getattr(getattr(sched, "running_batch", None), "reqs", None)) or getattr(sched, "chunked_req", None) is not None


def waits(sched: Any) -> bool:
    """The next prompt cannot be read yet. (A prompt that has begun goes on in the place it has.)"""
    waiting, k = getattr(sched, "waiting_queue", None), keeper_of(sched)
    if not waiting or getattr(sched, "chunked_req", None) is not None:
        return False
    req, t = waiting[0], _tables(sched)
    if k is not None:
        out = k.room(req) is None
    else:                                                    # (one place: its memory is asked for by the tables' own turn, and only what somebody keeps free makes a prompt wait for it)
        out = t is not None and not _somebody_runs(sched) and t.kept() > 0 and t.there(0) < min(t.most, _tokens(req))
    if out and t is not None and not _somebody_runs(sched):
        _alone_and_out(sched, req, t, k)
    elif hasattr(req, OUT):
        delattr(req, OUT)
    return out


def _alone_and_out(sched: Any, req: Any, t: Any, k: Any) -> None:
    """Nobody else is served and the prompt has no room: experts may be on their way out. Then they are told to go; then it is refused."""
    s = None if k is None else k.seat_of(req)
    lacks = 0 if k is not None and s is None else t.lacks(0 if s is None else s.talk, _tokens(req))
    if t.leaving or not lacks:
        if hasattr(req, OUT):
            delattr(req, OUT)
        return
    now = time.monotonic()
    since, told, least = getattr(req, OUT, None) or (now, False, lacks)
    if lacks < least:                                        # (they are going: his time begins behind the last one)
        since, least = now, lacks
    if now - since >= GO_S and not told:
        t.experts_go(lacks)
        told = True
    setattr(req, OUT, (since, told, least))
    if now - since >= GIVE_UP_S:
        turn_away(sched, req, rest.no_room(_tokens(req), -(-int(lacks) // 2**20)), MARK)


def turn_away(sched: Any, req: Any, why: str, mark: str, half: bool = False) -> None:
    """The first of the queue, or the prompt that is ``half`` read, is answered with ``why`` and does not wait any longer (formhp_vram_rest.refuse: the same answer for every model)."""
    if half:                                                 # (it is in no queue: its rows are given back in front of the next turn, the answer goes out with that)
        from flliper.srt.managers.io_struct import AbortReq

        logger.error("%s REFUSED rid=%s, half read: %s", mark, req.rid, why)
        sched.abort_request(AbortReq(finished_reason={"type": "abort", "status_code": HTTPStatus.SERVICE_UNAVAILABLE, "message": why}, rid=req.rid))
        return
    rest.refuse(sched, req, why, mark)
    t, k = _tables(sched), keeper_of(sched)
    if t is not None and k is None:                          # (with several places the keeper's next turn gives back what had come for him)
        one = getattr(_model(sched), "keeper", None)
        if one is None or one.closed:
            t.close(0, None, ())


def pass_bytes(sched: Any, req: Any, now: bool = False) -> int:
    """The price of the pass this request is read with, or of one of :data:`PASS_ROWS` rows if that is less, and what the card keeps free beside a pass (formhp_chunk_fit). 0 = nobody has a price. The rows are those the tree
    does not have: whoever was never held against it, or not since his answer had to wait, is now -- all but a row or two of that one are known, and he would stand in the queue until a pass of all of them fits.
    ``now``: the place is about to be promised, by what the tree has at this moment."""
    fit = getattr(sched, "_formhp_chunk_fit", None)
    if fit is None:
        return 0
    try:
        from flliper.srt import formhp_chunk_fit as cf
        from flliper.srt import formhp_scheduler_hooks as hooks

        waiting = getattr(sched, "waiting_queue", None)
        if waiting and waiting[0] is req:
            hooks.head_match_ahead(sched)
            if now:
                hooks.match_again(sched)
        rows, hull = max(1, min(PASS_ROWS, cf.uncached_rows(req))), fit.demand_fit()
        need = int(cf.effective_need_bytes(rows, fit.sample, mib_per_row=fit.demand_mib_per_row, fit=hull))
        return need + max(0, int((cf.NEAR_OOM_MIB - rest.no_second_try_mib()) * 2**20))      # (the user's reserve and what gets no second try are off the card's room already: formhp_talks.Talks.card_spare)
    except Exception:  # noqa: BLE001 -- the pass is priced again when it is decided, and gets the width that fits
        logger.exception("%s the pass of the next prompt has no price: its place is given without one", MARK)
        return 0


def nobody_comes(sched: Any) -> bool:
    """Somebody waits, and nobody can be read yet: all places are taken, or the card has no room. For the lend that is a decode with nobody waiting: what a prompt's pass needs goes back when one has been promised a place."""
    waiting, k = getattr(sched, "waiting_queue", None), keeper_of(sched)
    return bool(waiting) and k is not None and getattr(sched, "chunked_req", None) is None and not k.comes(waiting[0])


def _ends_in_time(sched: Any, batch: Any) -> None:
    """In front of every round: nobody could wait for anybody, and an answer is a few rounds in front of the end of its memory. What the others give back is waited for; then it ends, with all it has said, and nothing breaks off."""
    import torch

    t = _tables(sched)
    if t is None or any(getattr(r, "to_finish", None) is not None for r in batch.reqs):          # (whoever is given up has one round left, and his memory comes)
        return
    model = _model(sched)
    for r in batch.reqs:
        n, few = _tokens(r), 3 * int(getattr(model.fixed, "wide", 1))                            # (the round under way, the next one, and the one behind that: he hears of his end with its tokens)
        talk = int(getattr(getattr(model, "_states", {}).get(int(r.req_pool_idx) if r.req_pool_idx is not None else -1), "talk", 0) or 0)
        if t.upto[talk] is None or t.upto[talk] >= min(t.most, n + few):
            continue
        try:
            t.open(talk, min(t.most, n + few), beside=True)
        except torch.OutOfMemoryError as exc:
            from flliper.srt.managers.schedule_batch import FINISH_LENGTH

            r.to_finish = FINISH_LENGTH(length=len(r.output_ids))
            logger.error("%s ENDS rid=%s at %d tokens, %d of them its answer, as one that has had all its tokens: nobody else is served who could wait, and the card has no room for its next rows (%s)", MARK,
                         getattr(r, "rid", None), n, len(r.output_ids), str(exc)[:400])


def pause(sched: Any, batch: Any) -> int:
    """In front of every round: whose answer has to wait for the others leaves ``batch`` and goes to the front of the queue. -> how many did"""
    k = keeper_of(sched)
    if not batch.reqs:
        return 0
    n = 0 if k is None else _pause(sched, batch, k)
    if not n:
        _ends_in_time(sched, batch)
    return n


def _pause(sched: Any, batch: Any, k: Any) -> int:
    out = k.pauses(batch.reqs)
    for r in out:
        i, n = next(i for i, o in enumerate(batch.reqs) if o is r), len(r.origin_input_ids) + len(r.output_ids)
        batch.release_req(i, len(batch.reqs) - 1, sched.server_args, retain=True)
        batch.filter_batch(keep_indices=[j for j in range(len(batch.reqs)) if j != i])
        setattr(r, PAUSED, True), setattr(r, SINCE, time.monotonic()), setattr(r, TIMES, getattr(r, TIMES, 0) + 1)
        k.count["paused"] += 1
        most, sched.max_queued_requests = getattr(sched, "max_queued_requests", None), None          # (a full queue turns new prompts away, not an answer that is being given)
        try:
            sched._add_request_to_queue(r, is_retracted=True)
        finally:
            sched.max_queued_requests = most
        q = sched.waiting_queue
        at = next((j for j, o in enumerate(q) if o is r), None)
        if at:
            q.insert(0, q.pop(at))
        logger.warning("%s PAUSE rid=%s at %d tokens (%d of them its answer), for the %s time: the card has no room for the next rows of all %d answers, %s; it goes on, first of all, when there is (no. %d since the start)", MARK,
                       getattr(r, "rid", None), n, len(r.output_ids), getattr(r, TIMES), len(batch.reqs) + 1, k.room_said(), k.count["paused"])
    return len(out)


def goes_on(req: Any, keeper: Any, tokens: int, cached: int) -> None:
    """The model begins with a request: did its answer wait?"""
    if getattr(req, PAUSED, False):
        setattr(req, PAUSED, False)
        logger.warning("%s GOES ON rid=%s at %d tokens after %.1f s, %d of them still known; %s", MARK, getattr(req, "rid", None), tokens, time.monotonic() - getattr(req, SINCE), cached, keeper.room_said())
