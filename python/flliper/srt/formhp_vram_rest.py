# SPDX-License-Identifier: Apache-2.0
"""FORMHP-VRAM-REST: what stays free on the 5090 beside bytes that are booked. Measured, not a round number.

The plan line (1 024 MiB) is right where a start is planned. Beside a pass or a decode whose bytes are booked it leaves memory lying: expert rows go for it, a prompt takes more passes. What really has to stay is

* what gets no second try when the driver refuses it (:func:`no_second_try_mib`): cuBLAS's pool for a thread that multiplies for the first time, 56 MiB on the 5090. Everything of torch gives the unused blocks back
  and asks again by itself, and so does a page (mem_cache/kv_vmm_backing);
* beside a prompt's pass also the most a pass has taken over its booking (:func:`pass_rest_mib`): begun with what the starts so far have shown for this model, raised by every pass of this run that takes more. A pass
  can surprise its price: a kept pool that grows once more at the same width, a prompt with more distinct cold experts than any before it.

ds41-1229, A MODEL WHOSE PASSES ARE PRICED KIND BY KIND (plan profile ``pass_missed``; DeepSeek-V4.1 so far) has no such figure and nothing that is raised. What is free beside its passes is the hard line
(:data:`NEAR_OOM_MIB`), always. What a pass takes beyond its price is looked for and booked, as an item of the price of just that kind of pass (:func:`missed_mib`), by its name (:func:`missed_name`).

WHY. 316 MiB were kept beside every pass of it, and more behind each that went over: one pass of the Qwen's. By five starts (313 passes, each against what was booked for the rows that ran) this model's passes stay under their
booking in a kept pool (100 of them, the nearest by 100 MiB) and in a new one of up to 4 096 rows (87, by 18). In a new one above that 11 of 126 went over, by 491 MiB at the most. The next pass of that width was priced by what
the last one took already: what was raised on top was counted twice.

What runs beside it at that moment (the exchange's staging, a copy-down) is a booking of its own and not in here, nor is the memory the user keeps free for others (:func:`user_reserve_mib`): whoever asks takes that
off, too. Standard library only; asked from the scheduler thread, but for :func:`leaving`."""

from __future__ import annotations

import contextlib
import logging
import sys
import time
from typing import Any, ContextManager, Dict, List, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-VRAM-REST"
#: The most a wide pass took over its booking before this run (MiB), for a model whose plan profile names none (``pass_over_mib``). The Qwen: six starts of 24.12.2026, some 700 wide passes; one took 316 more (a kept
#: pool of 4 306 MiB grew by 1 122 at the width it had been cut for), one 84, no other.
PASS_OVER_MIB = 316.0
#: qwen-1229 (FORMHP-PRICE-LEAST): what passes took at the most in the starts behind this model's table (:func:`begin_with`): ``took`` (up to so many rows, MiB) .., rising, a pass of up to 4 096 rows in all; ``beside`` the same for
#: what one takes beside a kept pool, over what is booked for others there. Empty = the model has none
_LEAST: Dict[str, Tuple[Tuple[int, float], ...]] = {}

_PASS: Dict[str, Any] = {"over": None, "n": 0, "more": 0, "worst": None}
#: the hard line, MiB (formhp_chunk_fit.NEAR_OOM_MIB: a test holds the two together)
NEAR_OOM_MIB = 400.0
#: ds41-1229: (began a pool of its own, wide: the profile's ``from_rows``) -> (rows, MiB) of the passes of this run that took more than was booked for them; none of them is priced under it again
_OVER: Dict[Tuple[bool, bool], List[Tuple[int, float]]] = {}
#: another program's memory has moved when it is so many MiB more or less than at the last question
MOVED_MIB = 64.0
_HELD: Dict[str, float] = {}
_NUDGE = [float("-inf")]


def others_held_mib() -> float:
    """MiB other programs hold on this card (``registry.others``). Without a reserve nobody looks for them all the time: what the last look said, for which :func:`nudge_others` is there."""
    cf = sys.modules.get("flliper.srt.formhp_chunk_fit")
    try:
        from flliper.srt.registry import others

        reserve = int(cf._USER_RESERVE["bytes"]) if cf is not None else 0
        return (others.held(None, reserve) if reserve > 0 else others.known()) / float(1 << 20)
    except Exception:  # noqa: BLE001 -- a stand-in without it
        return 0.0


#: MiB kept free beside another program that has more than the user's part of the card and took some of it within the last so many s: it is loading, and the next piece is refused by the driver if it finds no room
AHEAD_MIB, AHEAD_S = 512.0, 30.0


def ahead_mib() -> float:
    """What stays free for the next piece of such a program. 0 where no reserve is set (nobody asked for room beside the server), while the program stays within its part (that costs the server nothing), and once it has
    grown no more for AHEAD_S."""
    if reserve_set_mib() <= 0 or others_held_mib() <= float(reserve_set_mib()):
        return 0.0
    try:
        from flliper.srt.registry.others import growing

        return AHEAD_MIB if growing(AHEAD_S) else 0.0
    except Exception:  # noqa: BLE001 -- a stand-in without it
        return 0.0


def others_moved(who: str) -> bool:
    """Has another program taken or given back memory of the card since ``who`` asked last? For whoever remembers the MOST that was taken, by the driver's free bytes: a game's memory is in it then, and stays in it when
    the game has long gone."""
    now = others_held_mib()
    was = _HELD.setdefault(str(who), now)
    if abs(now - was) < MOVED_MIB:
        return False
    _HELD[str(who)] = now
    return True


def nudge_others(now: Optional[float] = None) -> None:
    """More of the card is gone than anybody here is known to take: somebody else's? Asked at most once a second, answered a moment later (:func:`others_held_mib`)."""
    t = time.monotonic() if now is None else float(now)
    if t - _NUDGE[0] < 1.0:
        return
    _NUDGE[0] = t
    try:
        from flliper.srt.registry.others import nudge

        nudge()
    except Exception:  # noqa: BLE001 -- a stand-in without it
        pass


def no_second_try_mib() -> float:
    """MiB of the largest allocation that ends a request when the driver refuses it; 0 without the module that knows it."""
    m = sys.modules.get("flliper.srt.formhp_pf_overlap")
    try:
        return float(m.cublas_default_pool_bytes()) / float(1 << 20) if m is not None else 0.0
    except Exception:  # noqa: BLE001 -- a stand-in without the figure
        return 0.0


def reserve_set_mib() -> int:
    """The reserve as the user set it (``--rank-user-reserve-mib``), whoever holds a part of it now; 0 = none."""
    m = sys.modules.get("flliper.srt.formhp_chunk_fit")
    try:
        return int(m._USER_RESERVE["bytes"]) >> 20 if m is not None else 0
    except Exception:  # noqa: BLE001 -- a stand-in without it
        return 0


def user_reserve_mib() -> float:
    """MiB of this card that still have to stay free for others: the user's reserve less what they hold of it already."""
    m = sys.modules.get("flliper.srt.formhp_chunk_fit")
    try:
        return float(m.user_reserve_bytes()) / float(1 << 20) if m is not None else 0.0
    except Exception:  # noqa: BLE001 -- a stand-in without it
        return 0.0


#: s nobody may be served and nothing move until a request that waits for memory is refused (:func:`refuse`): one figure, one sentence and one HTTP status for every model
GIVE_UP_S = 5.0


def no_room(tokens: Any, short_mib: float, kept_mib: Optional[float] = None) -> str:
    """What a client is told whose request does not fit on the card with nobody else served: how much is missing, and what helps. ``tokens``: of the conversation; None = not known. ``kept_mib``: what still has to
    stay free; the figure to change is the one that was set, of which others may hold a part."""
    kept, short = int(user_reserve_mib() if kept_mib is None else kept_mib), max(1, -(-int(float(short_mib) * 1024) // 1024))
    asked, held = max(kept, reserve_set_mib()), int(others_held_mib())
    helps = [f"RESERVE_MIB={asked - short} instead of {asked} at the start (--rank-user-reserve-mib)"] if kept >= short else []
    if held > 0:
        helps.append(f"what other programs hold of the card now ({held} MiB)")
    return (f"This conversation{'' if tokens is None else f' of {int(tokens)} tokens'} does not fit on the main card, also with nobody else served: {short} MiB are missing"
            + (f" beside the {kept} MiB that are kept free for other programs" if kept > 0 else "") + f". What helps: {', or '.join(helps + ['a shorter conversation'])}.")


def refuse(sched: Any, req: Any, why: str, mark: str) -> None:
    """A request of the queue is answered with HTTP 503 and ``why``, and leaves it. (503: it is right as it is, and may fit later or on a server that keeps less free.)"""
    from http import HTTPStatus

    from flliper.srt.formhp_kv_elastic import _abort_waiting

    logger.error("%s REFUSED rid=%s: %s", mark, getattr(req, "rid", None), why)
    _abort_waiting(sched, req, HTTPStatus.SERVICE_UNAVAILABLE, why)


def begin_with(table: Optional[Mapping[str, Tuple[Tuple[int, float], ...]]]) -> None:
    """The boot plan says what passes of the model that starts have taken before (formhp_construct.passes_least); None = nobody knows."""
    _LEAST.clear()
    _LEAST.update(table or {})


def least(what: str) -> Tuple[Tuple[int, float], ...]:
    return tuple(_LEAST.get(what) or ())


def _begun_with() -> float:
    m = sys.modules.get("flliper.srt.formhp_plan")
    try:
        v = m.model_profile().get("pass_over_mib") if m is not None else None
        return PASS_OVER_MIB if v is None else max(0.0, float(v))
    except Exception:  # noqa: BLE001 -- no profile: the figure above
        return PASS_OVER_MIB


def carried_mib() -> float:
    """qwen-1229: how far a pass may go over its price from the first one on: the part of :func:`pass_rest_mib` that is there for it. It does not move with the run, so no price falls because a pass took more."""
    return _begun_with()


def pass_over_mib() -> float:
    seen = _PASS["over"]
    return max(_begun_with(), float(seen) if seen is not None else 0.0)


def missed() -> Optional[Mapping[str, Any]]:
    """ds41-1229: what the model's plan profile says of passes that took more than their price (``pass_missed``: ``from_rows``, ``mib``, ``name``); None = it has none, and what stays free beside a pass is measured
    and raised as above."""
    m = sys.modules.get("flliper.srt.formhp_plan")
    try:
        return (m.model_profile().get("pass_missed") if m is not None else None) or None
    except Exception:  # noqa: BLE001 -- no profile
        return None


def seen() -> Mapping[str, Any]:
    """ds41-1229: what the model's plan profile says passes of up to 4 096 rows took at the most (``took``, ``streamed``: formhp_chunk_fit.measured_price_bytes): beside the items of ``pass_missed``, or alone (``passes_took``) where
    what stays free beside a pass is measured. {} = it says nothing."""
    m = sys.modules.get("flliper.srt.formhp_plan")
    try:
        prof = m.model_profile() if m is not None else {}
        return next((t for t in (prof.get("pass_missed"), prof.get("passes_took")) if t and t.get("took")), {})
    except Exception:  # noqa: BLE001 -- no profile
        return {}


def all_rows() -> Mapping[str, Any]:
    """ds41-1229: what a pass takes more whose every row is asked for (plan profile ``all_rows``: ``row_bytes`` a row and ``mib`` a pass). {} = the model does not say."""
    m = sys.modules.get("flliper.srt.formhp_plan")
    try:
        return (m.model_profile() if m is not None else {}).get("all_rows") or {}
    except Exception:  # noqa: BLE001 -- no profile
        return {}


def missed_mib(rows: int, new_pool: bool) -> float:
    """The item of the price of a pass of ``rows`` rows (``new_pool``: it begins a pool of its own): what such passes have taken beyond it. 0 for every other kind, and for a model without the table."""
    m = missed()
    return float(m["mib"]) if m is not None and new_pool and int(rows) >= int(m["from_rows"]) else 0.0


def missed_name() -> str:
    return str((missed() or {}).get("name") or "")


def _kind(rows: int, new_pool: bool, m: Mapping[str, Any]) -> Tuple[bool, bool]:
    return bool(new_pool), int(rows) >= int(m["from_rows"])


def took_mib(rows: int, new_pool: bool) -> float:
    """The most a pass of this kind and of no more rows took in this run, of those that took more than was booked for them (a wider one takes no less). 0 = none did."""
    m = missed()
    if m is None or not _OVER:
        return 0.0
    return max((t for r, t in _OVER.get(_kind(rows, new_pool, m), ()) if r <= int(rows)), default=0.0)


def pass_rest_mib() -> float:
    """MiB that stay free beside a pass whose price and whose side bookings are taken off already."""
    if missed() is not None:
        return max(NEAR_OOM_MIB, no_second_try_mib())
    return no_second_try_mib() + pass_over_mib()


def note_pass(rows: int, booked_mib: Optional[float], took_mib: float) -> None:
    """A pass of ``rows`` rows ended: ``took_mib`` = by how much the driver's free bytes stood lower at its highest point than at its decision (a pool it gave back first counts for it), ``booked_mib`` = its need and
    what was booked beside it."""
    if booked_mib is None:
        return
    over = float(took_mib) - float(booked_mib)
    _PASS["n"] += 1
    _PASS["worst"] = over if _PASS["worst"] is None else max(float(_PASS["worst"]), over)
    known = pass_over_mib()
    if over > known + 0.5:
        _PASS["over"], _PASS["more"] = over, int(_PASS["more"]) + 1
        logger.warning("%s a pass of %d rows took %.0f MiB, %.0f over its booking (the most before it: %.0f): %.0f MiB stay free beside the next ones (no. %d of %d passes)", MARK, int(rows), float(took_mib), over,
                       known, pass_rest_mib(), int(_PASS["more"]), int(_PASS["n"]))


def note_missed(rows: int, new_pool: bool, booked_mib: float, took: float, own: float, beside: str) -> None:
    """ds41-1229: a pass of ``rows`` rows ended whose model has a table of kinds. ``booked_mib`` = what was booked for the rows that ran and beside them, ``took`` = by how much the driver's free bytes stood lower,
    ``own`` = the pass's own, what it began to use of a pool it found and what was booked beside it not in it; ``beside`` = who took the card's memory beside its pool. More than was booked: said by name, and the price of
    such a pass is never under ``own`` again (:func:`took_mib`). What stays free beside a pass does not move."""
    m = missed()
    if m is None:
        return
    over = float(took) - float(booked_mib)
    _PASS["n"] += 1
    _PASS["worst"] = over if _PASS["worst"] is None else max(float(_PASS["worst"]), over)
    if over <= 0.5:
        return
    kind = _kind(rows, new_pool, m)
    was = _OVER.setdefault(kind, [])
    if not any(r <= int(rows) and t >= float(own) for r, t in was):
        was[:] = [(r, t) for r, t in was if r < int(rows) or t > float(own)] + [(int(rows), float(own))]
    _PASS["more"] = int(_PASS["more"]) + 1
    logger.warning("%s a pass of %d rows (%s pool, %s) took %.0f MiB, %.0f over what was booked for it. Beside its pool: %s. No pass of this kind and of as many rows is priced under its %.0f MiB again; %.0f MiB stay free beside "
                   "a pass as before (no. %d of %d passes)", MARK, int(rows), "a new" if new_pool else "a kept", f"{'from' if kind[1] else 'under'} {int(m['from_rows'])} rows", float(took), over, beside, float(own),
                   pass_rest_mib(), int(_PASS["more"]), int(_PASS["n"]))


def leaving() -> ContextManager[None]:
    """Pages made in here leave what the user keeps free for others where it is (mem_cache/kv_vmm_backing.leaving); keeps he nothing, nobody is asked. Any thread."""
    n = int(user_reserve_mib() * (1 << 20))
    if n <= 0:
        return contextlib.nullcontext()
    from flliper.srt import formhp_swallowed  # noqa: F401 -- (the pages' look names an error of the card there, if it is loaded)
    from flliper.srt.mem_cache.kv_vmm_backing import leaving as pages

    return pages(n)


def text() -> str:
    w = _PASS["worst"]
    if missed() is not None:
        return f"pass rest {pass_rest_mib():.0f} MiB, it never moves (this run: {'-' if w is None else format(float(w), '.0f')} over a booking at the most in {int(_PASS['n'])} passes)"
    return f"pass rest {pass_rest_mib():.0f} MiB = {no_second_try_mib():.0f} without a second try + {pass_over_mib():.0f} over a booking (this run: {'-' if w is None else format(float(w), '.0f')} in {int(_PASS['n'])} passes)"


def reset_for_tests() -> None:
    _PASS.update(over=None, n=0, more=0, worst=None)
    _OVER.clear()
    _LEAST.clear()
    _HELD.clear()
    _NUDGE[0] = float("-inf")
