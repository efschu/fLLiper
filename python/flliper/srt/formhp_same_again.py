# SPDX-License-Identifier: Apache-2.0
"""FORMHP-SAME-AGAIN: a long prompt's passes are worked out once, and again when something has changed.

Between two passes of a prompt every card stands while the host's thread decides how many rows the next one takes: what the card has, what a pass takes, which room it needs of the experts' places. A prompt
of 524 915 tokens on 5ef74690f2 was read in 33 passes; the decision and the room took 24 to 44 ms of every pause of 181 and came out the same each time (15 936 rows, a room of 4 560 MiB, "+0"), and in front
of every pass the allocator gave 680 MiB back to the driver which the pass took again. (Basalt lays a prompt's pieces out once, src/models/qwen4exp/prefill/run.cpp.)

A pass that is the one before it once more takes that one's width and room. Asked is, in front of every pass (:func:`_changed`, :meth:`ChunkFit.again`):

  the prompt    the same request, its next piece, more left than one piece (its last one is sized: the room goes back in front of it). A prompt that begins anew (a YaRN stage) or is gone does not pass here
  the others    the same requests wait and run, nobody has decoded in between, no pipeline of five cards, no read beside the seats
  the room      none is being lent, handed back or asked for; the reserve the user set is the same
  the cards     the main card has no less than the decision left over, and beside the pass pool what a pass takes there; the partner cards carry the width
  the price     the pass before it is measured as ever, and what it teaches leaves the price as it was; the booking of the pass stands. An allocation the card refused in it makes the next one narrower

Whoever answers no is worked out the way it always was. One line a prompt says how often it was worked out and why, and how long its passes were apart (:func:`note_end`).
"""
from __future__ import annotations

import logging
import os
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-SAME-AGAIN"
ENV = "FLLIPER_FORMHP_SAME_AGAIN"
#: narrower passes are a prompt's rest or a question's: theirs is another way (FORMHP-SHORT-REST)
ROWS = 1024
#: the pass the next one is held against; None = the next one is worked out
_REC: Dict[str, Any] = {"rec": None}
#: the prompt that is being read: its passes, how many were worked out and why, the pauses in front of them (ms), the pieces its K/V prefix lay in
PROMPT: Dict[str, Any] = {}
#: a prompt of fewer passes gets no line
LINE_PASSES = 3


def on() -> bool:
    """``FLLIPER_FORMHP_SAME_AGAIN`` (default on; read at every pass: also in the switch file)."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_SAME_AGAIN.get())


def _mod(name: str) -> Any:
    return sys.modules.get("flliper.srt." + name)


def facts(sched: Any, fit: Any) -> Tuple[Any, ...]:
    """What two passes of one prompt share as long as nobody comes or goes, nobody decodes in between and no room changes hands."""
    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_scheduler_hooks as hooks

    ke, pf2b, pdc = _mod("formhp_kv_elastic"), _mod("formhp_pf2b_exec"), _mod("formhp_pdconc")
    ex = ke.installed() if ke is not None else None
    return (tuple(str(getattr(r, "rid", id(r))) for r in sched.waiting_queue or ()), len(getattr(getattr(sched, "running_batch", None), "reqs", None) or ()), int(cf.DECODE_SEQ[0]),
            int(getattr(ex, "transient", 0) or 0), getattr(ex, "_handback", None) is None, bool(hooks.HAUS_CHAIN["park"]), int(cf.user_reserve_bytes()),
            pf2b is not None and bool(pf2b.run_ready() or pf2b.attempt_in_prep()), pdc is not None and bool(pdc.side_read_active()), int(getattr(fit, "_decide_seq", 0) or 0))


def _changed(sched: Any, fit: Any, raw: int, rec: Optional[Dict[str, Any]]) -> str:
    """"" = the next pass of this prompt is the last one once more; else what is not as it was."""
    cr = sched.chunked_req
    done = int(len(cr.prefix_indices))
    from flliper.srt.formhp_chunk_fit import rest_rows

    left = int(rest_rows(cr))
    if rec is None or rec["req"] is not cr:
        return "nothing to go by yet"
    width, ran = int(rec["width"]), fit._ran
    if done != rec["done"] + width or ran is None or int(ran[1]) != width or int(ran[0]) != int(sched.forward_ct) or int(ran[0]) <= rec["ct"]:
        return "not that pass's next"
    if left <= width:
        return "the last"
    if width > int(raw):                                    # a prompt alone is read in wider pieces than the scheduler's (FORMHP-PIECE): as long as such a one may run
        from flliper.srt import formhp_piece as piece
        from flliper.srt import formhp_scheduler_hooks as hooks

        if width > piece.cap(int(raw), left, lambda: hooks.pass_table_read(sched), piece.company(sched)):
            return "the scheduler's piece"
    if facts(sched, fit) != rec["facts"]:
        return "others or the room"
    return ""


def width(sched: Any, fit: Any, raw: int) -> Optional[int]:
    """In front of a pass: its rows when it is the one before it once more, None = work it out."""
    cr = getattr(sched, "chunked_req", None)
    if cr is None:
        _REC["rec"] = None
        return None
    if not on():
        _REC["rec"] = None
        _told(sched, "the switch")
        return None
    rec = _REC["rec"]
    try:
        why = _changed(sched, fit, raw, rec)
        if not why:
            from flliper.srt import formhp_chunk_fit as cf
            from flliper.srt import formhp_scheduler_hooks as hooks

            why = fit.again(int(sched.forward_ct), rec, hooks.pass_prefix_forecast(sched), hooks.pass_staging_forecast(sched), int(cf.rest_rows(cr)))
    except Exception as exc:  # noqa: BLE001 -- worked out as ever, named
        why = f"{type(exc).__name__}: {str(exc)[:120]}"
    _told(sched, why)
    if why:
        _REC["rec"] = None
        return None
    rec.update(done=int(len(cr.prefix_indices)), ct=int(sched.forward_ct))
    return int(rec["width"])


def note(sched: Any, fit: Any, rows: int) -> None:
    """A pass has been worked out, ``rows`` wide: what the next one is held against. Nothing where it is no piece of the prompt's own (a virtual window, a room that is only now being lent, a fixed one)."""
    _REC["rec"] = None
    cr = getattr(sched, "chunked_req", None)
    if cr is None or int(rows) < ROWS or not on():
        return
    try:
        left = fit.again_note()
        if left is not None:
            _REC["rec"] = dict(left, req=cr, width=int(rows), done=int(len(cr.prefix_indices)), ct=int(sched.forward_ct), cap=int(fit.cap), facts=facts(sched, fit))
    except Exception as exc:  # noqa: BLE001 -- the next one is worked out as ever
        logger.warning("%s nothing is kept of this pass: %s: %s", MARK, type(exc).__name__, exc)


# ---- allocations the card refused --------------------------------------------------------------------------------------------------------------------------
OOM_MARK = "FORMHP-PROMPT-OOM"
#: the pieces of the prompt that is being read: (rows, allocations refused in it), and the count in front of the piece that runs
PIECES: Dict[str, Any] = {"rid": None, "tokens": 0, "ran": [], "seen": None}


def refused(torch: Any = None) -> int:
    """Allocations this card has refused since the process began, whoever caught them (torch's ``num_ooms``; without its counters the ones FORMHP-OOM-RETRY caught)."""
    try:
        from flliper.srt import formhp_side_mem as sm

        return int(sm.raw_counters(torch)["num_ooms"])
    except (KeyError, TypeError, ValueError):
        pass
    r = _mod("formhp_oom_retry")
    return 0 if r is None else int(r.STATS.get("caught", 0))


def begins(sched: Any, fit: Any) -> None:
    """In front of every pass: whose piece it is, and what the card had refused before it (a round of the decode in between is none of the prompt's)."""
    cr = getattr(sched, "chunked_req", None)
    fit.half_read = None if cr is None else str(getattr(cr, "rid", id(cr)))
    PIECES["seen"] = refused()


def note_piece(sched: Any, rows: int) -> None:
    """ds41-1227: a piece of ``rows`` rows has run. When its prompt is read and the card refused allocations on the way there is ONE line about it, with the width of each such piece and of the one behind it (start
    44: thirty lines of the retry among six thousand others, and nobody saw them)."""
    n, was = refused(), PIECES["seen"]
    PIECES["seen"] = n
    PIECES["ran"].append((int(rows), 0 if was is None else max(0, n - int(was))))
    cr = getattr(sched, "chunked_req", None)
    if cr is not None:
        from flliper.srt.formhp_chunk_fit import fill_rows

        PIECES.update(rid=str(getattr(cr, "rid", "?")), tokens=fill_rows(cr))
        return
    ran, rid, tokens = PIECES["ran"], PIECES["rid"], PIECES["tokens"]
    PIECES.update(rid=None, tokens=0, ran=[])
    hit = [i for i, (_r, k) in enumerate(ran) if k]
    if hit:
        said = ", ".join(f"piece {i + 1}: {ran[i][1]} in {ran[i][0]} rows, then {ran[i + 1][0] if i + 1 < len(ran) else 'the end'}" for i in hit[:12])
        logger.warning("%s rid=%s tokens=%d: the card refused %d allocations in %d of %d pieces, each was caught (%s%s). A pass took more than it was booked for: the pieces behind it are narrower, the booking "
                       "is what has to be found", OOM_MARK, rid or "-", tokens or sum(r for r, _k in ran), sum(k for _r, k in ran), len(hit), len(ran), said, f", {len(hit) - 12} more" if len(hit) > 12 else "")


# ---- one line a prompt -----------------------------------------------------------------------------------------------------------------------------------
def _told(sched: Any, why: str) -> None:
    """A pass of the half-read prompt is about to go: worked out for ``why``, or not ("")."""
    cr = sched.chunked_req
    if PROMPT.get("req") is not cr:
        from flliper.srt.formhp_chunk_fit import fill_rows

        PROMPT.clear()
        PROMPT.update(req=cr, rid=str(getattr(cr, "rid", "?")), rows=fill_rows(cr), cached=int(getattr(cr, "cached_tokens", 0) or 0), passes=1, again=0, why={"the first": 1}, pauses=[],
                      pieces=[], ahead=[])                              # its first pass has run: it is half read since then
    PROMPT["passes"] += 1
    if why:
        PROMPT["why"][why] = PROMPT["why"].get(why, 0) + 1
    else:
        PROMPT["again"] += 1


def note_pause(ms: float) -> None:
    """The first window of a pass opens ``ms`` behind the last window of the one before it (the prefill clock)."""
    if PROMPT and ms >= 0.0 and len(PROMPT["pauses"]) < PROMPT["passes"] - 1:
        PROMPT["pauses"].append(float(ms))


def note_pieces(pieces: int, ahead: int, layers: int) -> None:
    """The prompt's K/V prefix lay in ``pieces`` runs of pages in this pass; ``ahead`` of ``layers`` layers had it on the card before they asked."""
    if PROMPT:
        PROMPT["pieces"].append(int(pieces))
        PROMPT["ahead"].append((int(ahead), int(layers)))


def note_end(sched: Any) -> None:
    """A prefill pass is over. Was it its prompt's last, the prompt's line is written."""
    try:
        ran = getattr(getattr(sched, "_formhp_chunk_fit", None), "_ran", None)
        if ran is not None:
            note_piece(sched, int(ran[1]))
    except Exception as exc:  # noqa: BLE001 -- a line, never the pass
        logger.warning("%s this piece is not counted: %s: %s", OOM_MARK, type(exc).__name__, exc)
    if not PROMPT or getattr(sched, "chunked_req", None) is PROMPT["req"]:
        return
    p = dict(PROMPT)
    PROMPT.clear()
    if p["passes"] < LINE_PASSES:
        return
    g: List[float] = p["pauses"]
    kv = ""
    if p["pieces"]:
        a, n = sum(x[0] for x in p["ahead"]), sum(x[1] for x in p["ahead"])
        kv = f" kv_pieces={min(p['pieces'])}..{max(p['pieces'])} kv_ahead={a}/{n}"
    more = "".join(f() for f in LINE_MORE)
    logger.info("%s PROMPT rid=%s tokens=%d cached=%d passes=%d planned=%d pause_ms=%.0f pause_ms_med=%.0f pause_ms_max=%.0f%s%s (worked out: %s; the pauses: between the last expert window of a pass and "
                "the first of the next; %s=0 = every pass is worked out)", MARK, p["rid"], p["rows"], p["cached"], p["passes"], p["passes"] - p["again"], sum(g), statistics.median(g) if g else 0.0, max(g, default=0.0),
                kv, more, ", ".join(f"{k} {v}" for k, v in sorted(p["why"].items(), key=lambda x: -x[1])) or "never", ENV)


#: more words for that line (callables -> " name=value ...", emptied by the call)
LINE_MORE: List[Any] = []


def say_on() -> str:
    return f"{MARK} {'ON' if on() else 'OFF'} ({ENV}={os.environ.get(ENV, '') or 'unset'})"
