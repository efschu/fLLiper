# SPDX-License-Identifier: Apache-2.0
"""FORMHP-WRONG-SUM: an answer in which an expert counted twice, or not at all, ends with an error, and nothing of it stays in a cache.

WHO SAYS SO. FORMHP-PASS-TALLY (the passes of a prompt) and FORMHP-ROUND-TALLY (the recorded rounds it looks at) add up who computed which expert of which row. They do it behind the pass, on threads of their own: its
tokens may be out by then, the answer may have ended, the next question of the same conversation may stand on it already. This module knows who was in that pass or round, and all of that ends just the same.

WHAT A WRONG SUM DOES, as FORMHP-WRONG-READ does it (formhp_answer_guard):
* a request that still runs ends with 503 and a text that says why; from there on none of its tokens is handed over;
* from the position on from which it computed itself nothing of it stays in the prefix tree, on the card or in the RAM, also where the answer is over; whoever goes on from such a node ends, too
  (``formhp_nan_purge.queue_external``). A second wrong sum within the hour takes the request's whole text out;
* what this server has written to the disk since that pass began leaves it, and the disk takes nothing until the nodes are gone (:class:`Disk`). From the second time on it takes nothing until the next start: once is
  an accident whose pages are known, twice is a cause nobody knows;
* it ends the requests whose rows did not come out, where the tally names the rows, else everybody in that pass. A request beside them goes on: its rows were added up and are right.
The server goes on, and the lent rows stay as they are: no row has lost its memory.

WHO WAS IN IT. The scheduler's thread keeps a book: from this round on these requests are on the cards (:func:`launching` in front of every launch, :func:`run_round` for the rounds of a RUN, which Python does not launch).
A prompt's pass takes its page along as it begins (:func:`latest`), a recorded round is named by the host's count. The book holds a request by a weak reference beside the lists its text is in: the request itself would
keep memory of the card.

WHERE IT IS TAKEN UP. By the scheduler's thread, in front of the next result (:func:`formhp_answer_guard.look`) or between two rounds (``formhp_scheduler_hooks.round_tick``), whichever comes first; the disk stands and
gives back at once, from the tally's thread.

``FLLIPER_FORMHP_WRONG_SUM=0`` (also in the switch file): a wrong sum is said, the answer goes on."""
from __future__ import annotations

import logging
import os
import time
import types
import weakref
from collections import OrderedDict, deque
from typing import Any, Deque, Dict, List, NamedTuple, Optional, Sequence, Tuple

from flliper.srt import formhp_table_gate as _gate

logger = logging.getLogger(__name__)

MARK, ENV = "FORMHP-WRONG-SUM", "FLLIPER_FORMHP_WRONG_SUM"
#: who was on the cards is remembered so long behind the next change (a sum is known within some seconds; the texts of all these requests stay in memory meanwhile), and no more changes than this; so many requests with
#: the position they first computed
BOOK_S, BOOK, KEPT = 30.0, 2048, 4096
#: a round of a RUN that nobody has consumed is waited for so long; a round's pages may have gone to the disk this long before its sum is known; a second hit within
LATE_S, DISK_S, AGAIN_S = 1.0, 10.0, 3600.0
#: whoever writes to the disk waits so long for the tallies (they wait up to 5 s for a partner's counts)
JUDGED_S = 10.0


class Who:
    """A request as the book holds it."""

    __slots__ = ("ref", "rid", "ids", "out", "key")

    def __init__(self, r: Any):
        self.ref, self.rid, self.ids, self.out, self.key = weakref.ref(r), str(r.rid), r.origin_input_ids, r.output_ids, getattr(r, "extra_key", None)

    def path(self) -> Any:
        """What its path in the tree is made of, prompt and answer, whatever became of the request."""
        return types.SimpleNamespace(rid=self.rid, origin_input_ids=self.ids, output_ids=self.out, full_untruncated_fill_ids=None, extra_key=self.key, req_pool_idx=None, last_node=None, finished=lambda: True)

    def now(self) -> Any:
        """The request while it runs, :meth:`path` behind its end."""
        r = self.ref()
        return r if r is not None and not r.finished() else self.path()


class Entry(NamedTuple):
    at: int                             # the first round these are on the cards
    t: float
    who: Tuple[Who, ...]
    lens: Optional[Tuple[int, ...]]     # a prompt's pass: the rows of each; None = decode
    per: int                            # decode: the rows of each, 0 = not known


class Found(NamedTuple):
    t: float
    mark: str
    round: int
    rows: int
    bad: Optional[Tuple[int, ...]]      # the rows that do not come out, None = not known
    entry: Optional[Entry]              # who was in it, where the tally kept that itself
    disk: "Disk"


_BOOK: Deque[Entry] = deque(maxlen=BOOK)
_FIRST: "OrderedDict[str, int]" = OrderedDict()
_ENDED: "OrderedDict[str, bool]" = OrderedDict()
_FOUND: Deque[Found] = deque()
_ST: Dict[str, Any] = {"upto": None, "last": None, "hits": 0, "disk": 0, "said": set()}


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def _failed(what: str, exc: BaseException) -> None:
    if what not in _ST["said"]:
        _ST["said"].add(what)
        logger.error("%s %s failed, named once: %s: %s", MARK, what, type(exc).__name__, str(exc)[:200])


# -- the book: the scheduler's thread -------------------------------------------------------------------------------------------------
def _note(at: int, reqs: Sequence[Any], lens: Optional[Tuple[int, ...]], per: int) -> None:
    e = _BOOK[-1] if _BOOK else None
    if e is not None and lens is None and e.lens is None and e.per == per and len(e.who) == len(reqs) and all(w.ref() is r for w, r in zip(e.who, reqs)):
        return
    now = time.monotonic()
    _BOOK.append(Entry(int(at), now, tuple(Who(r) for r in reqs), lens, per))
    while _BOOK[0] is not _BOOK[-1] and _BOOK[1].t < now - BOOK_S:
        _BOOK.popleft()


def launching(batch: Any) -> None:
    """In front of every launch by Python: from the round the host sends next this batch is on the cards."""
    if _gate._ROUND_NO is None:
        return                                                  # (no host of Form B)
    try:
        _ST["upto"], reqs, lens = None, batch.reqs or (), None
        if batch.forward_mode.is_extend():
            lens = tuple(int(x) for x in batch.extend_lens or ())
            for r, p in zip(reqs, batch.prefix_lens or ()):
                rid = str(r.rid)
                if rid in _ENDED and getattr(r, "to_finish", None) is None and not r.finished():
                    del _ENDED[rid]                             # (asked again, under the same name)
                _FIRST[rid] = min(int(p), _FIRST.pop(rid, int(p)))
            while len(_FIRST) > KEPT:
                _FIRST.popitem(last=False)
        _note(int(_gate._ROUND_NO()), reqs, lens, 0)
    except Exception as exc:  # noqa: BLE001 -- the launch goes on; a wrong sum of it ends whoever runs
        _BOOK.clear()
        _failed("the book of the launches", exc)


def run_round(at: int, batch: Any, per: int) -> None:
    """A RUN of the round engine: round ``at`` (the cards' count) is consumed, or is the first one of the RUN; ``batch`` = who is in it, ``per`` = the rows of each."""
    try:
        _ST["upto"] = int(at)
        _note(int(at), batch.reqs, None, int(per))
    except Exception as exc:  # noqa: BLE001 -- the round goes on; a wrong sum of it ends whoever runs
        _BOOK.clear()
        _failed("the book of a RUN", exc)


def latest() -> Optional[Entry]:
    """Who is in the pass that begins now, on the thread that launches it."""
    return _BOOK[-1] if _BOOK else None


def _who(round_no: int) -> Optional[Entry]:
    for e in reversed(list(_BOOK)):
        if e.at <= round_no:
            return e
    return None


def _of_rows(e: Entry, rows: int, bad: Optional[Sequence[int]]) -> Tuple[Who, ...]:
    """Those of ``e`` whose rows are among ``bad``; everybody where the rows cannot be told apart."""
    each = list(e.lens) if e.lens is not None else [e.per] * len(e.who)
    if not bad or len(each) != len(e.who) or 0 in each or (sum(each) != rows if e.lens is not None else sum(each) > rows):
        return e.who
    hit, lo = [], 0
    for w, n in zip(e.who, each):
        if any(lo <= r < lo + n for r in bad):
            hit.append(w)
        lo += n
    return tuple(hit) or e.who


# -- a wrong sum: a tally's thread ----------------------------------------------------------------------------------------------------
def found(mark: str, round_no: int, rows: int, bad: Optional[Sequence[int]] = None, entry: Optional[Entry] = None) -> None:
    """Round ``round_no`` does not come out. ``bad``: its rows (None = nobody knows which); ``entry``: :func:`latest` as it began (None = the book is asked by the round's number)."""
    if not on() or _gate._ROUND_NO is None:
        return
    try:
        now, e, bad = time.monotonic(), entry or _who(int(round_no)), None if bad is None else tuple(sorted({int(r) for r in bad}))
        _FOUND.append(Found(now, mark, int(round_no), int(rows), bad, entry, Disk(now - DISK_S if e is None or e.lens is None else e.t)))
    except Exception as exc:  # noqa: BLE001 -- the tally's thread goes on
        _failed("a finding", exc)


def judged(seconds: float = JUDGED_S) -> bool:
    """For whoever is about to write to the disk, on a thread of his own: it waits until every pass and round he may have something of has been added up. What was found wrong has closed the disk by then (:class:`Disk`), so what is
    written behind this and behind ``formhp_nan_response.kv_l3_blocked`` was computed right, also if the server ends the moment after. False: nobody can say, and he leaves it. (Some milliseconds; nothing else waits for them.)"""
    if not on() or _gate._ROUND_NO is None:
        return True
    from flliper.srt import formhp_pass_tally, formhp_round_tally

    asks, until = [formhp_pass_tally.up_to_here(), formhp_round_tally.up_to_here()], time.monotonic() + seconds
    while asks := [over for over in asks if not over()]:
        if time.monotonic() > until:
            return False
        time.sleep(0.001)
    return True


class Disk:
    """What was computed from ``since`` on is wrong, and nobody has said yet whose it is: the disk takes nothing from here on, what this server wrote since then leaves it. Made on any thread, also by formhp_answer_guard. Called
    once, when the nodes are out of the tree and the RAM (``out``) or will not be: what was written until the disk stood goes, too, and it takes pages again. It stays closed until the next start where something wrong may be
    left, and from the second time on. ``anew`` False: not another time, the same thing seen twice."""

    def __init__(self, since: float):
        from flliper.srt.layers.moe import formhp_nan_response

        formhp_nan_response.hold_disk(1)
        self.since, self.t0, self.gone, self.kept, self.over = since, time.monotonic(), 0, 0, False
        self._take(since)

    def _take(self, since: float) -> None:
        from flliper.srt import formhp_pool_rebuild

        try:
            n, self.kept = formhp_pool_rebuild.take_back(since)
            self.gone += n
        except Exception as exc:  # noqa: BLE001 -- the disk stays closed then
            self.kept = max(1, self.kept)
            _failed("taking files off the disk", exc)

    def __call__(self, out: bool, anew: bool = True) -> None:
        if self.over:
            return
        self.over = True
        from flliper.srt.layers.moe import formhp_nan_response

        self._take(self.since if self.kept else self.t0)
        _ST["disk"] += int(anew)
        why = f"{self.kept} file(s) did not leave it" if self.kept else "not every node left the caches" if not out else "the second time in this start" if anew and _ST["disk"] > 1 else ""
        if why:
            formhp_nan_response.close_disk()
        formhp_nan_response.hold_disk(-1)
        if anew or why:
            logger.error("%s the disk: %d file(s) written since that pass began are off it, it stood for %.2f s and %s", MARK, self.gone, time.monotonic() - self.t0,
                         f"STAYS CLOSED UNTIL THE NEXT START ({why}): no conversation is stored any more, those that are there are still read" if why else "takes pages again")


# -- .. and what it does: the scheduler's thread --------------------------------------------------------------------------------------
def pending() -> bool:
    return bool(_FOUND) and _gate._ROUND_NO is not None


def ended(rid: Any) -> bool:
    return str(rid) in _ENDED


def take(sched: Any) -> int:
    """In front of a result, or between two rounds. -> the requests that were ended"""
    n = 0
    while _FOUND:
        f = _FOUND[0]
        if f.entry is None and _ST["upto"] is not None and f.round > _ST["upto"] and time.monotonic() - f.t < LATE_S:
            return n                                            # a round of the RUN nobody has consumed yet: who is in it is known then
        _FOUND.popleft()
        try:
            n += _end(sched, f)
        except Exception as exc:  # noqa: BLE001 -- the scheduler goes on; said every time: an answer that is wrong goes on, too
            logger.error("%s round %d: its answers could not be ended: %s: %s", MARK, f.round, type(exc).__name__, str(exc)[:200], exc_info=exc)
            f.disk(False)
    return n


def _end(sched: Any, f: Found) -> int:
    from flliper.srt.layers.moe import formhp_nan_purge as P

    e = f.entry or _who(f.round)
    who = _of_rows(e, f.rows, f.bad) if e is not None else tuple(Who(r) for r in P._live_reqs(sched) if getattr(r, "req_pool_idx", None) is not None)
    who = [w for w in who if w.rid not in _ENDED]
    if not who:
        f.disk(True, anew=False)                                # (the finding before has ended them)
        return 0
    now = time.monotonic()
    whole = _ST["last"] is not None and now - _ST["last"] < AGAIN_S
    _ST["last"], _ST["hits"] = now, _ST["hits"] + 1
    what = f"one of its experts did not count exactly once ({f.mark})"
    start: Dict[str, Optional[int]] = {w.rid: 0 if whole else _FIRST.get(w.rid, 0) for w in who}
    reqs: List[Any] = []
    n = 0
    for w in who:
        _ENDED[w.rid] = True
        r = w.now()
        reqs.append(r)
        if not r.finished():
            r.finished_len = len(r.output_ids)                  # what comes behind is never handed over
            n += int(P._abort(sched, r, f"the answer was ended: {what}; please ask again", mark=MARK))
    while len(_ENDED) > KEPT:
        _ENDED.popitem(last=False)
    if not P.queue_external(start, what, "wrong-read", now=now, reqs=reqs, done=f.disk, walk={w.rid: w.path() for w in who}):
        P.wants_restart("nobody takes anything out of the caches (FLLIPER_FORMHP_NAN_PURGE=0): what was computed wrong is still found")
        f.disk(False)
    logger.error("%s #%d round %d of %d rows (%s): %d of %d request(s) in it end with an error%s: %s; nothing of theirs stays in a cache%s. The server goes on", MARK, _ST["hits"],
                 f.round, f.rows, f.mark, n, len(e.who) if e is not None else len(who), f", {len(who) - n} had ended already" if n < len(who) else "", ", ".join(f"{rid[:8]} from position {p}" for rid, p in start.items()),
                 " (the whole text: the second one within an hour)" if whole else "")
    return n


def status() -> Dict[str, Any]:
    """For ``/server_info`` (``internal_states[0]["formhp_wrong_sum"]``) and whoever watches the server. ``found``: wrong sums so far, each of which has ended its answers. ``restart_server``: something of them is left in the
    caches (mostly nobody finds it any more; ``why`` says so where somebody may). ``disk``: ``open``; ``stands`` until what was wrong is out; ``closed``: it takes no conversation until the next start, those that are there are read."""
    from flliper.srt.layers.moe import formhp_nan_purge as P
    from flliper.srt.layers.moe import formhp_nan_response as R

    why, held = P.restart_due(), int(R._POISON.get("held", 0)) > 0 and R._POISON.get("since") is None and R._POISON.get("hit_t") is None
    return {"on": on(), "found": int(_ST["hits"]), "restart_server": bool(why), "why": why, "disk": "open" if not R.kv_l3_blocked() else "stands" if held else "closed"}


def reset_for_tests() -> None:
    from flliper.srt.layers.moe import formhp_nan_response

    formhp_nan_response._POISON.pop("held", None)               # (a finding nobody took up holds the disk)
    for x in (_BOOK, _FIRST, _ENDED, _FOUND):
        x.clear()
    _ST.clear()
    _ST.update(upto=None, last=None, hits=0, disk=0, said=set())
