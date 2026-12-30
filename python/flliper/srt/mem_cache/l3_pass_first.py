# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3-PASS-FIRST (qwen-1226): the disk store's writing and deleting wait while a prompt is computed.

WHY. Two threads of the scheduler's process keep the store: the write-behind (every page of the host RAM gets its copy) and the evictor (the cap). They need no card, but the interpreter's lock and a core, and they
come whenever they are through with something -- also in the 100 to 700 ms in which a follow-up question's prompt is planned and computed. Measured beside prompt passes: 6 ms of the writer in the mean and more than 50 in
one pass of 25, 5 ms of the evictor and once 671 (a store of 100 GB, full); 100 and 120 ms where the store was small.

THE RULE (``FLLIPER_FORMHP_L3_PASS_FIRST``, live from the switch file; 0 = as before). Between two pieces of work -- 25 ms of the writer, 5 ms of the evictor -- both ask, and stand while somebody waits for his first
token: from the moment a request comes (its planning counts, too) until its token is known and the first rounds of the answer are on their way (:data:`SETTLE_S`). Who waits for a free seat holds nobody up: he counts for
:data:`WAITS_S` behind his arrival and behind the last pass. What was left is done in the pauses and while answers are written.

They work beside a prompt all the same

* ``limit``: when they have stood for :data:`MAX_WAIT_S`, for :data:`OPEN_S` -- so prompts without a pause leave no more than that much without a copy;
* ``room``: when a claim of host RAM just failed on pages that have no copy yet (:func:`need`), or a read from the disk waits for such a page to go;
* ``cap``: when the directory is full to its cap (the evictor's own question).

Where the scheduler looks for itself (FORMHP-L2-ROOM, ``l2_room.others_first``, at every chunk of a prompt), its word goes: something without a copy has to leave the card for the rest of this prompt (:func:`need`), or nothing
has (:func:`fits`), and then nobody works beside it, however long it takes: what waits is safe where it is. A chunk or a turn's end that finds no place does not call there; its rows stay on the card.

:func:`say` tells once a minute how often they stood, how long, and what they did in spite of it. And what their work costs the answers it was put off to: how long the rounds are while the writer writes, and how long in its
pauses (:func:`answer_round`). Memory only; the scheduler's thread pays a dict entry a request."""
from __future__ import annotations

import collections
import logging
import threading
import time
from typing import Any, Callable, Dict, Optional

from flliper.srt import formhp_f2gil as _slices                # when the writer worked (it loads nothing but the standard library)

logger = logging.getLogger(__name__)

MARK, WHY = "FORMHP-L3-PASS-FIRST", "prompt"
WAITS_S, SETTLE_S = 0.5, 0.3
MAX_WAIT_S, OPEN_S, NEED_S = 10.0, 1.0, 1.0
SAY_EVERY_S = 60.0
#: rounds of an answer are compared with those the writer let alone so shortly before or after: whatever else makes them longer is the same for both
BESIDE_S = 1.0
#: a request whose end, a pass whose result was never told counts no longer
FORGET_S = 60.0

clock = time.monotonic
_cv = threading.Condition()
_waiting: Dict[Any, float] = {}                          # rid -> when it came; the scheduler's thread writes, the others read a copy
_st: Dict[str, Any] = {}
STATS: "collections.Counter[str]" = collections.Counter()


def _reset() -> None:
    _waiting.clear(), STATS.clear()
    _st.update(flight=0, begun=float("-inf"), last=float("-inf"), ended=float("-inf"), standing=0, open=float("-inf"), need=float("-inf"), fits=float("-inf"), said=clock())


_reset()


def on() -> bool:
    from flliper.srt.environ import envs

    return envs.FLLIPER_FORMHP_L3_PASS_FIRST.get()


# -- the scheduler's thread ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def asked(rid: Any) -> None:
    """A request enters the queue."""
    now = clock()
    if len(_waiting) > 64:
        for r in [r for r, t in _waiting.items() if now - t > FORGET_S]:
            _waiting.pop(r, None)
    _waiting[rid] = _st["last"] = now


def answered(rid: Any) -> None:
    """Its first token is known, or it is gone."""
    _waiting.pop(rid, None)


def pass_begin(batch: Any) -> None:
    if batch.forward_mode.is_extend():
        _st["flight"], _st["begun"] = _st["flight"] + 1, clock()


def pass_end(batch: Any) -> None:
    """The pass's result is taken in."""
    if batch.forward_mode.is_extend():
        _st["flight"] = max(0, _st["flight"] - 1)
        _st["last"] = _st["ended"] = clock()


def need(seconds: float = NEED_S) -> None:
    """A claim of host RAM failed on pages without a copy: the one event a thread that stands is woken for. (Behind a pass it would only find that the first rounds are on their way, just when this thread is
    wanted most: it looks by itself ten times a second.) From now on they work beside a prompt for ``seconds``. While nobody waits for a first token they work anyway, and the prompt that comes next is not to find them at it."""
    now = clock()
    if not busy(now):
        return
    _st["need"] = max(_st["need"], now + seconds)
    if _st["standing"]:
        with _cv:
            _cv.notify_all()


def fits(seconds: float) -> None:
    """The scheduler has looked: for the rest of this prompt nothing without a copy has to leave the card. For ``seconds`` nobody works beside it, not at the time limit either."""
    _st["fits"], _st["need"] = clock() + seconds, float("-inf")


def answer_round(end_ns: int, ms: float) -> None:
    """A round of an answer was ``ms`` long and ended then (the monotonic clock, as ``time.perf_counter`` has it here). Did the writer work meanwhile, at least half of the time, or not at all?"""
    t1 = end_ns / 1e9
    t0 = t1 - ms / 1e3
    beside = _slices.overlap(t0, t1)["ms"]
    how = "with" if beside >= ms / 2 else "without" if not beside and _slices.overlap(t0 - BESIDE_S, t1)["n"] else None
    if how is not None:
        STATS["rounds_" + how] += 1
        STATS["rounds_us_" + how] += int(ms * 1e3)


# -- the store's threads ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def busy(now: Optional[float] = None) -> bool:
    """Is a prompt planned or computed, or did one just end?"""
    now = clock() if now is None else now
    if _st["flight"] > 0 and now - _st["begun"] < FORGET_S or now - _st["ended"] < SETTLE_S:
        return True
    return bool(_waiting) and now - _st["last"] < WAITS_S and any(now - t < FORGET_S for t in list(_waiting.values()))


def quiet_for(now: Optional[float] = None) -> float:
    """Seconds since anybody waited for a first token; 0 while somebody does."""
    now = clock() if now is None else now
    return 0.0 if busy(now) else now - max(_st["last"], _st["ended"])


def _in_spite(now: float, forced: Optional[Callable[[], Optional[str]]]) -> Optional[str]:
    from flliper.srt.mem_cache import l3_write_behind as _wb

    if _st["fits"] <= now < _st["open"]:
        return "limit"
    if now < _st["need"] or _wb.room_starved():
        return "room"
    return forced() if forced is not None else None


def hold(forced: Optional[Callable[[], Optional[str]]] = None) -> bool:
    """Has the next piece of work to stand?"""
    if not on():
        return False
    now = clock()
    return busy(now) and _in_spite(now, forced) is None


def turn(who: str, forced: Optional[Callable[[], Optional[str]]] = None, stop: Optional[Callable[[], bool]] = None) -> float:
    """In front of a piece of work: stands while a prompt is computed. -> the seconds it stood"""
    t0 = now = clock()
    why = None
    while busy(now) and on() and not (stop is not None and stop()):
        why = _in_spite(now, forced)
        if why is None and now - t0 >= MAX_WAIT_S and now >= _st["fits"]:
            _st["open"], why = now + OPEN_S, "limit"
        if why is not None:
            STATS["beside_" + why] += 1
            break
        with _cv:
            _st["standing"] += 1
            try:
                if busy(clock()):
                    _cv.wait(0.1)                          # (woken by the scheduler; the limits come with the time alone)
            finally:
                _st["standing"] -= 1
        now = clock()
    stood = now - t0
    if stood > 0:
        STATS["stood"] += 1
        STATS["stood_" + who] += 1
        STATS["ms"] += int(stood * 1e3)
        STATS["longest"] = max(STATS["longest"], int(stood * 1e3))
    return stood


def say(behind: Optional[Callable[[], Any]] = None) -> Optional[str]:
    """Once a minute, if one stood or worked beside a prompt. ``behind()``: (pages, bytes) without a copy now."""
    now = clock()
    if now - _st["said"] < SAY_EVERY_S or busy(now):                        # (``behind`` counts every page: not beside a prompt)
        return None
    _st["said"] = now
    if not STATS:
        return None
    s = dict(STATS)
    STATS.clear()
    n, b = behind() if behind is not None else (0, 0)
    with_, without = s.get("rounds_with", 0), s.get("rounds_without", 0)
    line = ("%s in the last minute the disk store's threads stood %d times for a prompt (the writer %d, the evictor %d), %.1f s together, %d ms at the longest; beside a prompt all the same: %d pieces at the time limit, "
            "%d because host RAM was wanted, %d because the directory was full; without a copy now: %d pages, %.0f MiB; rounds of answers while the writer worked: %d of %.2f ms, in its pauses: %d of %.2f ms" % (
                MARK, s.get("stood", 0), s.get("stood_write", 0), s.get("stood_evict", 0), s.get("ms", 0) / 1e3, s.get("longest", 0), s.get("beside_limit", 0), s.get("beside_room", 0), s.get("beside_cap", 0), n, b / 2 ** 20,
                with_, s.get("rounds_us_with", 0) / 1e3 / max(1, with_), without, s.get("rounds_us_without", 0) / 1e3 / max(1, without)))
    logger.info(line)
    return line
