# SPDX-License-Identifier: Apache-2.0
"""FORMHP-RESERVE: no pass of a prompt takes what the owner of the card keeps free for others (``--rank-user-reserve-mib``, RESERVE_MIB).

Rows, pages and conversations ask for it where they are laid. A prompt's pass did not: its width was worked out with the lent expert levels counted as given back, and it was launched when they had not come after some seconds;
and one page of rows was let through whatever it takes. Here the pass that has just been sized is held against what the card has at that moment, before a batch is made of it (:func:`holds`):

1. It fits: nothing else happens. That is what everybody asks for who keeps nothing free, and nobody asks further there.
2. Levels are still lent: they are asked back and waited for, as in front of every pass. If they do not come they are no longer counted, and the next turn sizes a pass for what is there (``LendRows.late``): narrower, but it runs.
3. Not one page fits: the prompt stays where it is and those who are served go on. After :data:`GO_S` everything that can go is told to -- every lent level, the kept pool of the passes and torch's unused blocks, and then rows of
   experts; the pages of conversations that are over have gone at once -- and the log says who has the card. If nobody else has been served for :data:`GIVE_UP_S`, and nothing has become less for as long, everything is told to go
   once more, and then the prompt is refused with what is missing.
4. Who waits beside others gets his turn (:func:`in_turn`): the queue's order may put others in front of him who fit, and after a minute it does not any more. Nobody waits for ever.

The plan line and the near-OOM line are not asked here: what a pass takes of those, it takes. Scheduler thread, no round in flight."""

from __future__ import annotations

import logging
import sys
import time
from typing import Any, Dict, FrozenSet

from flliper.srt import formhp_vram_rest as rest

logger = logging.getLogger(__name__)
MARK = "FORMHP-RESERVE"
#: s without anything becoming less: after which everything that can go is told to and the log names who has the card; after which a prompt is refused, and the same while something is still on its way
GO_S, GIVE_UP_S, ON_ITS_WAY_S = 1.0, rest.GIVE_UP_S, 20.0
#: s a prompt waits until it gets its turn: the same as for a picture (pdflip.vision_rank_runner.AIR_TURN_S)
TURN_S = 60.0
#: nobody looked at a prompt for longer than GO_S: others had the server, or it stood still. So often that counts for them; a server whose turns are all as slow as that still answers
UNSEEN = 3
#: who waits, by rid: since when; since when nothing has become less, and what was missing then; since when nobody else has been served; the last look, and how often nobody had looked since then; when everything was told to go;
#: who ran when its minute was over and still does
_WAITS: Dict[str, Dict[str, Any]] = {}
_ASKED = [-1e9]
STATS = {"held": 0, "waited": 0, "narrower": 0, "refused": 0, "taken": 0}


def holds(sched: Any) -> bool:
    """Behind the width of the coming pass. -> True: no prompt is read in this turn. (A half-read one is not held by that: it stays where it is and takes no rows, ``HAUS_CHAIN['park']``.)"""
    kept = rest.user_reserve_mib()
    fit = getattr(sched, "_formhp_chunk_fit", None) if kept > 0.0 else None
    sized = getattr(fit, "sized", None)
    if sized is None:
        return False
    half = req = getattr(sched, "chunked_req", None)
    if req is None:                                          # (not one whose picture waits for room, nor who is held up behind it: no pass is read for them, and what they lack is said and answered in a place of its own)
        from flliper.srt.formhp_scheduler_hooks import reads_next

        req = next(iter(reads_next(sched)), None)
    if req is None:
        return False
    fit.sized, fit.passed = None, sized
    short = fit.lacks(sized)
    if short <= 0:
        return _over(req)
    if _pages(short):                                        # (they cost nobody an expert)
        short = fit.lacks(sized)
        if short <= 0:
            return _over(req)
    now, others = time.monotonic(), _served(sched)
    st = _waits(sched, req, now, short)
    if others:
        st.update(alone=now, unseen=0)
    elif now - st["seen"] > GO_S and st["unseen"] < UNSEEN:
        st.update(alone=now, unseen=st["unseen"] + 1)
    if not others or now - _ASKED[0] >= GO_S:                # (it is waited for: not in every turn while others are served)
        _ASKED[0] = now
        from flliper.srt import formhp_scheduler_hooks as hooks

        hooks._lend_before_prefill()
        short = fit.lacks(sized)
        if short <= 0:
            return _over(req)
    lend = _lend()
    if lend is not None and lend.lent_levels() > 0 and lend.late is None:
        lend.late = lend.lent_levels()                       # (not counted any more: the next turn sizes a pass for what is there)
        STATS["narrower"] += 1
        logger.warning("%s %d lent levels have not come back for a pass that needs %d MiB more beside the %.0f MiB kept free: the next one is sized without them%s", MARK, lend.late, _mib(short), kept, _who())
    now = time.monotonic()
    if short < st["least"]:
        st.update(since=now, least=short)
    STATS["held"] += 1
    quiet = 0.0 if others else now - max(st["since"], st["alone"])
    last = quiet >= (ON_ITS_WAY_S if _on_its_way() else GIVE_UP_S)
    if last or (now - st["since"] >= GO_S if st["told"] is None else quiet >= GO_S and st["told"] < st["alone"]):
        if st["told"] is None:
            STATS["waited"] += 1
            logger.warning("%s rid=%s waits: its next pass needs %d MiB more than the card has beside the %.0f MiB kept free%s; what can go is told to", MARK, req.rid, _mib(short), kept, _who())
        st["told"] = now
        _everything_goes(sched, fit, sized)
        short = fit.lacks(sized)
        if short <= 0:
            return _over(req)
    st["seen"] = time.monotonic()                            # (behind all that was waited for in here)
    if half is not None:
        from flliper.srt.formhp_scheduler_hooks import HAUS_CHAIN

        HAUS_CHAIN["park"] = True
    if last:
        _refuse(sched, req, half is not None, _mib(short), kept, f"; its next {fit.rows_priced()} are priced at {_mib(sized[0])} MiB, {'measured' if fit.sample is not None else 'by the plan'}")
    return half is None


def _served(sched: Any) -> FrozenSet[str]:
    """Whose answers are being written."""
    return frozenset(str(getattr(r, "rid", "")) for r in getattr(getattr(sched, "running_batch", None), "reqs", None) or ())


def _waits(sched: Any, req: Any, now: float, short: int) -> Dict[str, Any]:
    """The books of who waits; whoever has left the server is forgotten."""
    here = {str(r.rid) for q in (getattr(sched, "waiting_queue", None), getattr(sched, "_pdflip_vision_parked_reqs", None), [getattr(sched, "chunked_req", None)]) for r in q or () if r is not None}
    for rid in [k for k in _WAITS if k not in here]:
        del _WAITS[rid]
    return _WAITS.setdefault(str(req.rid), {"t0": now, "since": now, "least": short, "alone": now, "seen": now, "unseen": 0, "told": None, "front": None})


def in_turn(sched: Any) -> None:
    """Behind the queue's order, in front of the coming pass's width: who has waited for :data:`TURN_S` goes to the head, the longest first, and as long as he does not fit nobody is read who came later. As for a picture
    (``vision_rank_runner._turn``) that begins when nobody runs any more who ran at that moment: as long as one of those writes a long answer it is he who holds the prompt up, and who fits and stands in front goes past."""
    if not _WAITS:
        return
    now, run, first = time.monotonic(), _served(sched), []
    for r in sched.waiting_queue:
        st = _WAITS.get(str(r.rid))
        if st is not None and now - st["t0"] >= TURN_S:
            new = st["front"] is None
            st["front"] = run if new else st["front"] & run
            if not st["front"]:
                first.append((st["t0"], r))
    if not first:
        return
    first = [r for _, r in sorted(first, key=lambda x: x[0])]
    ids = {id(r) for r in first}
    sched.waiting_queue[:] = first + [r for r in sched.waiting_queue if id(r) not in ids]


def launched(sched: Any) -> None:
    """In front of a pass's launch, behind the lend's give-back: its batch may carry more rows than were foreseen and be booked at more since (ChunkFit._booked_as). Nobody is held here, the requests have their seats; if it takes
    of what is kept free after all the log says so, and it is the forecast that is wrong."""
    fit = getattr(sched, "_formhp_chunk_fit", None)
    sized = getattr(fit, "passed", None)
    if sized is None:
        return
    fit.passed = None
    if rest.user_reserve_mib() <= 0.0:
        return
    short = fit.lacks((sized[0] + int(fit._booked_as[4]) - sized[2], sized[1]))
    if short > 0:
        STATS["taken"] += 1
        logger.error("%s the pass of %s takes %d MiB of what is kept free (no. %d)%s", MARK, fit.rows_priced(), _mib(short), STATS["taken"], _who())


def _over(req: Any) -> bool:
    """It is read. For whoever else waits that is somebody who is served."""
    if _WAITS:
        now, st = time.monotonic(), _WAITS.pop(str(req.rid), None)
        if st is not None and st["told"] is not None:
            logger.info("%s rid=%s goes on after %.1f s", MARK, req.rid, now - st["t0"])
        for other in _WAITS.values():
            other.update(alone=now, unseen=0)
    return False


def _mib(n: int) -> int:
    return max(1, -(-int(n) // (1 << 20)))


def _lend() -> Any:
    lr = sys.modules.get("flliper.srt.formhp_lend_rows")
    return lr.installed() if lr is not None else None


def _pages(short: int) -> int:
    """Pages of conversations that are over go to the driver. -> bytes"""
    ki = sys.modules.get("flliper.srt.formhp_kv_index_vmm")
    return int(ki.room_bytes(give=short)) if ki is not None else 0


def _who() -> str:
    """Who has the card, for the log: the lent levels and whose answer they wait for, and the largest posts of the books."""
    out = ""
    try:
        lend = _lend()
        if lend is not None and lend.lent_levels() > 0:
            from flliper.srt import formhp_lend_rows as lr
            from flliper.srt import formhp_scheduler_hooks as hooks

            out += f"; {lend.lent_levels()} levels of experts are lent, {lend.lent_levels() * lend.level_bytes >> 20} MiB{lr._owed(hooks._armed_exchange_driver())}"
        from flliper.srt import formhp_vram_ledger as ledger

        most = ledger.top_entries(4)
        out += "; the largest posts: " + ", ".join(f"{name} {mib:.0f} MiB" for name, mib in most) if most else ""
    except Exception:  # noqa: BLE001 -- a line of the log
        logger.debug("%s nobody can say who has the card", MARK, exc_info=True)
    return out


def _on_its_way() -> bool:
    """Something of the card is still being mapped or given back beside the rounds."""
    from flliper.srt import formhp_chunk_fit as cf

    ki = sys.modules.get("flliper.srt.formhp_kv_index_vmm")
    return cf.ceiling_mapup_pending_bytes() + cf.seat_map_pending_bytes() + cf.fill_transient_bytes() > 0 or int(getattr(ki._STATE["arena"] if ki is not None else None, "leaving", 0) or 0) > 0


def _everything_goes(sched: Any, fit: Any, sized: Any) -> None:
    """No round is in flight and nobody may go on without: whatever the card can do without goes to the driver. Each on its own: one that cannot is said and does not keep the others."""
    import torch

    from flliper.srt import formhp_scheduler_hooks as hooks

    def levels() -> None:
        lend = _lend()
        if lend is not None and lend.claimed_levels() > 0:
            from flliper.srt import formhp_lend_rows as lr

            drv = hooks._armed_exchange_driver() if lend.lent_levels() > 0 else None
            lr.before_prefill(drv, poll=None if drv is None else lambda: hooks._advance(drv), need_mib=None)

    def blocks() -> None:
        from flliper.srt import formhp_pfpool as pool
        from flliper.srt.formhp_blocking_sync import nothing_owed

        if nothing_owed():
            if pool.on() and not pool.active():
                pool.release("what the owner of the card keeps free")
            torch.cuda.empty_cache()

    def experts() -> None:
        """Where they are lent as a room and not as levels (KVELASTIC): asked as for a picture's encode (``formhp_scheduler_hooks.room_for_a_picture``). A pass asks for a room itself and is content with what comes at once; here
        the copies a room needs are waited for. Beside others only if they can give all that is missing: less helps nobody, and those would write without them. The household takes what is free above the plan line for there
        already: so it is asked for that as well. And a room that stands between two passes it takes for a part of what is asked, the first time: it is in use then, and the second ask comes beside it."""
        ask, short = getattr(fit, "lend_extern", None), fit.lacks(sized)
        ex = getattr(sys.modules.get("flliper.srt.formhp_kv_elastic"), "installed", lambda: None)()
        if short <= 0 or ask is None or ex is None or _served(sched) and (hooks.experts_give_mib(sched) or 0.0) * (1 << 20) < short:
            return
        from flliper.srt.formhp_chunk_fit import plan_line_mib

        had = held = int(getattr(ex, "transient", 0) or 0)
        note, free = "", int(torch.cuda.mem_get_info()[0]) - (int(plan_line_mib()) << 20)
        for _ask in range(2):
            if held < had + short:
                held, note = ask("a prompt beside what is kept free", max(0, short + free))
        logger.warning("%s rows of experts for the %d MiB that are missing: the room %d -> %d MiB (%s)", MARK, _mib(short), had >> 20, int(held) >> 20, note)

    for f in (levels, blocks, experts):
        try:
            f()
        except Exception as exc:  # noqa: BLE001
            if hooks.tables_torn(exc):
                raise
            logger.warning("%s %s did not go: %s: %s", MARK, f.__name__, type(exc).__name__, str(exc)[:200])


def _refuse(sched: Any, req: Any, half: bool, short: int, kept: float, price: str) -> None:
    logger.error("%s rid=%s has had %.0f s and no pass%s%s", MARK, req.rid, time.monotonic() - _WAITS.pop(str(req.rid))["t0"], price, _who())
    STATS["refused"] += 1
    from flliper.srt import formhp_places

    formhp_places.turn_away(sched, req, rest.no_room(len(req.origin_input_ids), short, kept), MARK, half=half)


def reset_for_tests() -> None:
    _WAITS.clear()
    _ASKED[0] = -1e9
    STATS.update(dict.fromkeys(STATS, 0))
