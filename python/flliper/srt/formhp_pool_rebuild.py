# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (FORMHP-POOL-REBUILD): at the first number in a free list that is foreign or stands there twice, nobody new gets a place, and the lists are made anew.

Foreign and doubled numbers must not only be reported (24.12.2026): at the first find the server gives no new place out of that list until it is made anew.
Start 16 (74b8a40c1e) had said four times that pages stood twice on the free list and had taken the second entry out; then a K/V row number came out of the list of the state slots and the
server died on it. A page that is free twice has had two owners: what one of them wrote stands under the other's name, in the tree and in its copies in host RAM. Which ones, no list says. So nobody's is kept:

  1. :func:`lost` (any thread; where a finding is made: ``KV-FREE-TRAIL``, the page door's words, ``FORMHP-MAMBA-SLOT-OOR``) closes the door: no prompt is admitted while :func:`closed`.
  2. :func:`tick` (scheduler thread, between two rounds) ends every request there is by name (503, ask again); nothing of theirs goes into the tree.
  3. Once nothing runs and no copy is under way (``Scheduler.is_fully_idle``) the tree, the row table, the page lists and the state slots are made anew -- the reset ``flush_cache`` uses.
  4. A page's copy is found again by its CONTENT's name, whatever became of the tree: in the host arenas and on the disk. So the arenas are emptied, and the files go that THIS server wrote since page lists and
     state slots were last counted and right (:func:`note_written`, :func:`note_clean`); nothing is written there meanwhile. If they have not been right once in this start, nobody can say since when they are
     wrong: then nothing is deleted, the files of this start get a name no server reads (``l3_key_rule.LOCKED``). Files of another start, or that were there when this one came to write them, are never touched.
  5. The door opens. The line about it says what went, and of the files how many, from when to when, and why off the disk or locked.

Costs one attribute read a round while nothing is wrong. ``FLLIPER_FORMHP_POOL_REBUILD=0``: findings are said and mended as before.

K/V WRITTEN AT ANOTHER REQUEST'S POSITION (:func:`wrong_cells`; where a decode RUN's last guard strikes the server cleans up by itself, and never gives wrong K/V to another conversation). The
same steps, but for the disk: nothing more is written there for the rest of this process, and what it holds is right: its writers take no page while a decode RUN's first round has not been looked at
(:func:`first_round`), so none that was copied behind a wrong one; those that make room in a full arena take its oldest pages, which stood there before.

EVERY BOOT SHOWS IT ONCE (it ends requests and makes tree and lists anew, and no card had seen it). Behind the warm phases, with the boot's hold still up -- no foreign request is in --
:func:`prove` asks a question about a list, lets a long answer run, has a finding SAID (:data:`FINDING`: no list is touched) and looks: the running answer ends by name, the lists are new and every number stands in them
once, a fresh question is answered right, and so is the first conversation when it comes back -- from the disk store as far as it stood there at the last clean count, else computed again. If it does not get as far as the reset, the way is switched off
for this run and the server goes on without it (:data:`SWITCH_OFF`). If an answer is wrong BEHIND the reset, the server is not let on the air: start it with ``FLLIPER_FORMHP_POOL_REBUILD=0``.
``FLLIPER_FORMHP_POOL_REBUILD_PROOF=0``: no proof."""

from __future__ import annotations

import logging
import os
import random
import re
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from flliper.srt import formhp_seats as _seats  # loaded with the scheduler, before there is a second thread (stdlib only): taken from sys.modules it was half loaded once, and the boot's proof failed over it

logger = logging.getLogger(__name__)

MARK, ENV = "FORMHP-POOL-REBUILD", "FLLIPER_FORMHP_POOL_REBUILD"
SAY_S, AGAIN_S = 10.0, 5.0
#: a page in a host arena that a reader still holds is waited for this long (the writer to disk holds a slice's pages for some 25 ms), then it is taken from him: its generation moves on, his release is refused by name.
#: A file whose write has not ended is waited for as long, then judged when it has
HELD_S = 5.0
_ST: Dict[str, Any] = {"why": None, "t0": 0.0, "said": 0.0, "ended": 0, "n": 0, "off": False, "failed": 0, "again": 0.0, "count": {}, "foreign_in": False, "lists": None, "host": False, "gone": 0, "disk": None,
                       "first_round": False, "files": "", "off_disk": 0, "since": None, "span": None, "said_files": ""}
#: the files this server has written, as long as the lists were not counted and right behind them: {id(store): (store, [(when, name)], oldest first)}; a store stays in it with none
_NEW: Dict[int, Tuple[Any, Deque[Tuple[float, str]]]] = {}
#: files whose write had not ended when the lists were made anew, and what becomes of them as soon as it does
_LATE: Dict[str, str] = {}
#: what was written last, (when, which store, name): :func:`take_back`
_RECENT: Deque[Tuple[float, int, str]] = deque(maxlen=1 << 16)              # (a server writes up to a thousand files a second)
#: when the idle check last found the K/V's page lists and the state slots right; None = not once in this start
_CLEAN: Dict[str, Optional[float]] = {"pages": None, "states": None}
#: so many files in one call to the store, and so long at most in one step (the door is closed meanwhile, but the scheduler thread is the one that answers)
FILES, FILES_S = 64, 0.25


def on() -> bool:
    return not _ST["off"] and str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def closed() -> bool:
    return _ST["why"] is not None


def watch(store: Any) -> None:
    """A file store that will say what it writes, before its first file (any thread). It has ``drop_named(names, lock)`` and ``in_flight()``: ``LRUFileEvictor`` behind the tree's controller, ``formhp_l3d.Store``."""
    _NEW.setdefault(id(store), (store, deque()))


def note_written(store: Any, name: str, written: bool = True) -> str:
    """The write of a page or a state has ended (a file store, any thread). ``written``: with this server's bytes on the disk -- not where it failed or found the file there. -> "drop" / "lock": they must not be
    read, the lists they were computed with were found damaged while it was under way."""
    way = _LATE.pop(name, "")
    if not written:
        return ""
    if way:
        logger.error("%s: 1 more file %s, written until %s: its write ended behind the finding (%s)", MARK, "off the disk" if way == "drop" else "LOCKED, no server reads it", _at(time.monotonic()), name[:24])
    else:
        if id(store) not in _NEW:
            watch(store)
        now = time.monotonic()
        _NEW[id(store)][1].append((now, name))
        _RECENT.append((now, id(store), name))
    return way


def note_written_many(store: Any, written: List[str], there: List[str]) -> Dict[str, str]:
    """:func:`note_written` for the pages of one write: those this server has written, and those whose file was there. -> what it says of those that must not be read"""
    if _LATE:
        for name in there:
            note_written(store, name, False)
        return {name: way for name in written if (way := note_written(store, name))}
    watch(store)
    now = time.monotonic()
    _NEW[id(store)][1].extend([(now, name) for name in written])
    _RECENT.extend([(now, id(store), name) for name in written])
    return {}


def take_back(since: float) -> Tuple[int, int]:
    """(formhp_wrong_sum, any thread) What this server has written to the disk from ``since`` on leaves it, and what is being written at this moment as soon as that has ended. -> (files gone, files the disk did not let go of)"""
    gone, lock = 0, _ST["files"] == "lock"                                       # (a finding in the lists that is being mended says "lock": nothing is deleted then)
    left = int(len(_RECENT) == _RECENT.maxlen and _RECENT[0][0] > since)        # (the list does not reach back that far: nobody knows how many)
    for key, (store, _names) in list(_NEW.items()):
        marked = store.in_flight()
        for name in marked:
            _LATE.setdefault(name, "lock" if lock else "drop")
        names, later = [name for t, k, name in list(_RECENT) if k == key and t >= since], []           # behind the marks: a write that ends in between is on this list
        for i in range(0, len(names), FILES):                                   # (the store's lock is let go in between)
            done, again = store.drop_named(names[i:i + FILES], lock=lock)
            gone, later = gone + len(done), later + again
        writing = set(store.in_flight())
        for name in marked:
            if name not in writing:
                _LATE.pop(name, None)                                           # (its write ended between the two looks: the next page of this name is a right one)
        for i in range(0, len(later), FILES):                                   # what was being written just then, or the disk did not let go of: once more, and what stays now is said
            done, again = store.drop_named(later[i:i + FILES], lock=lock)
            gone, left = gone + len(done), left + len(again)
    return gone, left


def _clean_since() -> Optional[float]:
    """The last moment at which both had been found right."""
    return None if None in _CLEAN.values() else min(_CLEAN.values())


def note_clean(what: str) -> None:
    """The idle check has counted "pages" (the K/V's lists) or "states" (the state slots) and they are right. What was on the disk when both were is no concern any more: it was computed with right lists."""
    if _ST["why"] is not None:
        return
    _CLEAN[what] = time.monotonic()
    t = _clean_since()
    for _store, names in list(_NEW.values()) if t is not None else ():
        while names and names[0][0] <= t:
            names.popleft()


def _at(t: Optional[float]) -> str:
    return "-" if t is None else time.strftime("%H:%M:%SZ", time.gmtime(time.time() - (time.monotonic() - t)))


def lost(why: str, files: bool = True) -> bool:
    """A free list is not to be trusted any more. -> True: this was the finding that closed the door. ``files``: what this server has written since the last clean count goes, too."""
    if not on() or _ST["why"] is not None:
        return False
    since = _clean_since()
    _ST.update(why=str(why)[:200], t0=time.monotonic(), said=0.0, ended=0, gone=0, host=True, files="" if not files else "lock" if since is None else "drop", off_disk=0, since=since, span=None)
    logger.error("%s: %s -- no new request gets a place until the lists are made anew; the running ones are ended by name", MARK, _ST["why"])
    return True


def wrong_cells(why: str) -> bool:
    """K/V was written at positions that are not its writer's: everything on the card and in host RAM goes, the disk store takes nothing any more. -> True: that is under way; False: the way is switched off, and whoever found
    it has to end the server (nothing else keeps those cells from the next conversation)."""
    _ST["disk"] = str(why)[:200]
    if not on():
        return False
    if not lost(why, files=False):
        _ST["host"] = True                                                      # (somebody else's finding is being mended already)
    return True


def first_round(out: bool) -> None:
    """A decode RUN's first round is on the card and its result has not been looked at (``DfRun``): no page goes to the disk store meanwhile (some 15 ms, once a RUN)."""
    _ST["first_round"] = bool(out)


def disk_closed() -> bool:
    """For the rest of this process: cells were written at positions that are not their writer's."""
    return _ST["disk"] is not None


def disk_waits() -> Optional[str]:
    """Why no page may go to the disk store now (``l3_write_behind.quiet_reason``, asked before every slice), None = it may. Any thread; three dict reads."""
    return "wrong-cells" if _ST["disk"] is not None else "lists-lost" if _ST["why"] is not None else "a-run's-first-round" if _ST["first_round"] else None


def _in_flight(sched: Any) -> set:
    """What the file stores are writing at this moment."""
    back = getattr(getattr(getattr(sched.tree_cache, "cache_controller", None), "storage_backend", None), "_evictor", None)
    return {x for s in [s for s, _names in list(_NEW.values())] + ([back] if id(back) not in _NEW else []) for x in getattr(s, "in_flight", list)()}


def _files_step(sched: Any, force: bool) -> bool:
    """-> True: nothing that this server wrote since the last clean count can be read any more. What it is writing at this moment is from before the lists were made anew (nobody got a place since): it is judged when its write
    ends, whenever that is, and waited for unless ``force``."""
    _LATE.update(dict.fromkeys(_in_flight(sched), _ST["files"]))
    n, left = _clear_files(force)
    _ST["off_disk"] = int(_ST["off_disk"]) + n
    if left:
        return False
    writing = _in_flight(sched)
    for name in [x for x in list(_LATE) if x not in writing]:                    # (its write ended between the two looks: it was on the list)
        _LATE.pop(name, None)
    return force or not writing


def _clear_files(force: bool = False) -> Tuple[int, int]:
    """What this server wrote since the last clean count leaves the disk, or stays there unread (behind the arenas: nothing wrong is left that could follow). -> (files gone or locked, names still to go: the step's time
    is up, or the disk did not let go of one)"""
    end, n, left = time.monotonic() + FILES_S, 0, 0
    for store, names in list(_NEW.values()):
        again: List[Tuple[float, str]] = []
        while names:
            part = [names[i] for i in range(min(FILES, len(names)))]
            done, later = store.drop_named([x for _t, x in part], lock=_ST["files"] == "lock")     # (raises: they stay on the list)
            for _ in part:
                names.popleft()                                                 # (a writer may have put one behind them meanwhile)
            n, again = n + len(done), again + [p for p in part if p[1] in later and not (force and p[1] in _LATE)]      # (being written at this moment: the next step asks again; ``force``: judged when that ends)
            when = [t for t, x in part if x in done] + list(_ST["span"] or ())
            _ST["span"] = (min(when), max(when)) if when else None
            if time.monotonic() >= end:
                break
        names.extendleft(reversed(again))
        left += len(names)
    return n, left


def _said_files() -> str:
    """How many files, from when to when, and what became of them."""
    n, way = int(_ST["off_disk"]), _ST["files"]
    if not way or not _NEW:                                                     # (:func:`wrong_cells`; or no file store tells what it writes)
        return ""
    right = f"the lists were last counted and right at {_at(_ST['since'])}" if way == "drop" else "the lists had not been counted and right once in this start"
    if not n:
        return f"; no file on the disk that this server wrote since ({right})"
    return (f"; {n} file(s) this server wrote from {_at(_ST['span'][0])} to {_at(_ST['span'][1])} "
            + ("off the disk" if way == "drop" else "LOCKED on the disk: no server reads them any more, nothing was deleted") + f" ({right})")


def _empty_host(sched: Any, force: bool) -> Tuple[int, int]:
    """Take every page out of the host arenas (K/V, its index, the states). Behind the tree's reset nobody refers to one but a reader that is just at it. -> (pages out, pages somebody still holds; ``force`` takes them, too)"""
    store = getattr(getattr(sched.tree_cache, "cache_controller", None), "storage_backend", None)
    gone = left = 0
    for arena in list((getattr(store, "_arenas", None) or {}).values()):
        if arena is None:
            continue
        slots, gens, _lo, _hi = arena.complete_census()
        if len(slots):
            gone += int((arena.drop_unreferenced_gen(slots, gens, reason="wrong_cells") == 1).sum())
        held = arena.complete_census()[0]
        if len(held) and force:
            logger.error("%s: %d page(s) in %s are held by somebody for more than %.0f s: taken from him", MARK, len(held), getattr(arena, "path", "?"), HELD_S)
            arena.free_slots([int(x) for x in held], reason="wrong_cells_held")
            gone += len(held)
            held = arena.complete_census()[0]
        left += len(held)
    return gone, left


def tick(sched: Any, now: Optional[float] = None) -> bool:
    """One step, between two rounds. -> True: the lists are new, the door is open. An error in here leaves the door closed and is said (never a server that goes on with lists nobody trusts)."""
    if _ST["why"] is None:
        return False
    from flliper.srt.layers.moe import formhp_nan_purge as purge

    now = time.monotonic() if now is None else float(now)
    for r in purge._live_reqs(sched):
        if getattr(r, "to_finish", None) is None and purge._abort(sched, r, f"the server's memory lists were damaged ({_ST['why']}); ask again", mark=MARK):
            _ST["ended"] += 1
    if now < float(_ST["again"]) or not sched.is_fully_idle():
        if now - float(_ST["said"]) >= SAY_S:
            _ST["said"] = now
            logger.warning("%s: waiting for %s (%d request(s) ended, %.1f s)", MARK, ", ".join(sched.idle_blockers()) or "?", int(_ST["ended"]), now - float(_ST["t0"]))
        return False
    t = time.perf_counter()
    try:
        if _ST["lists"] is None:
            sched.tree_cache.reset()
            sched.req_to_token_pool.clear()                                     # (with the state slots: HybridReqToTokenPool.clear)
            sched.token_to_kv_pool_allocator.clear()
            _ST["count"] = c = count(sched)
            if c["twice"] or c["foreign"]:
                raise RuntimeError(f"the lists made anew are not clean: {c}")
            _ST["lists"] = now
        if _ST["host"]:
            gone, left = _empty_host(sched, force=now - float(_ST["lists"]) >= HELD_S)
            _ST["gone"] = int(_ST["gone"]) + gone
            if left:
                return False                                                    # the lists are new, the door stays closed: the next step looks again
        if _ST["files"] and not _files_step(sched, force=now - float(_ST["lists"]) >= HELD_S):
            return False
    except Exception:
        _ST.update(failed=int(_ST["failed"]) + 1, again=now + AGAIN_S)           # (not once a loop: the idle loop comes back in no time)
        raise
    _ST["n"] += 1
    _ST["said_files"] = _said_files()
    c, host = _ST["count"], (f"; {int(_ST['gone'])} page(s) taken out of host RAM" if _ST["host"] else "") + _ST["said_files"]
    logger.error("%s: done -- tree, row table, page lists and state slots are new (%.0f ms; %d pages and %d state slots free, each once%s); %d request(s) ended, closed for %.1f s because of: %s%s", MARK,
                 (time.perf_counter() - t) * 1e3, c["pages"], c["slots"], host, int(_ST["ended"]), now - float(_ST["t0"]), _ST["why"],
                 " -- no page goes to the disk store until the next start" if _ST["disk"] is not None else "")
    _ST.update(lists=None, host=False, files="")
    _CLEAN.update(dict.fromkeys(_CLEAN, time.monotonic()))                       # (:func:`count` has just found the new lists right)
    _ST["why"] = None
    return True


def count(sched: Any) -> Dict[str, int]:
    """The free lists read once: how many K/V pages and state slots stand in them, how many of the numbers twice, how many outside their list's range."""
    import torch

    kv = sched.token_to_kv_pool_allocator
    st = getattr(sched.req_to_token_pool, "mamba_allocator", None)
    lists = [(torch.cat((kv.free_pages, kv.release_pages)), int(kv.num_pages) if hasattr(kv, "num_pages") else int(kv.size))]
    if st is not None:
        lists.append((st.free_slots, int(st.size)))
    out = {"pages": int(lists[0][0].numel()), "slots": int(lists[-1][0].numel()) if st is not None else 0, "twice": 0, "foreign": 0}
    for ids, last in lists:
        ids = ids.detach().to("cpu", dtype=torch.int64)
        out["twice"] += int(ids.numel() - torch.unique(ids).numel())
        out["foreign"] += int(((ids < 1) | (ids > last)).sum())
    return out


def status(sched: Any = None) -> Dict[str, Any]:
    """For ``/get_server_info``: how often the lists were made anew, whether the door is closed, what the server still waits for."""
    try:
        waits = list(sched.idle_blockers()) if sched is not None else []
    except Exception as exc:  # noqa: BLE001 -- a reading
        waits = [f"unreadable ({type(exc).__name__})"]
    return {"on": on(), "n": int(_ST["n"]), "closed": closed(), "failed": int(_ST["failed"]), "ended": int(_ST["ended"]), "count": dict(_ST["count"]), "waits": waits, "host_pages": int(_ST["gone"]),
            "files": int(_ST["off_disk"]), "said_files": str(_ST["said_files"]), "rows": _seats.table_rows()}


def reset_for_tests() -> None:
    _ST.update(why=None, t0=0.0, said=0.0, ended=0, n=0, off=False, failed=0, again=0.0, count={}, foreign_in=False, lists=None, host=False, gone=0, disk=None,
               first_round=False, files="", off_disk=0, since=None, span=None, said_files="")
    _NEW.clear(), _LATE.clear(), _RECENT.clear(), _CLEAN.update(pages=None, states=None)


# ------------------------------------------------------------------------------------------------------------- the boot's proof
PROOF_ENV = "FLLIPER_FORMHP_POOL_REBUILD_PROOF"
#: the rids of the proof's requests: formhp_cxxwarm.RID_PREFIX in front, so the boot's hold lets them through and nobody else's
PROOF = "formhp-cxxwarm-rebuild-"
FINDING, SWITCH_OFF, SEATS = PROOF + "finding-", PROOF + "off-", PROOF + "seats-"
LINES = 240


def note_request_in(rid: Any) -> None:
    """The scheduler's intake (``Scheduler.handle_generate_request``), every request. The proof's orders are taken until the first request that is not the boot's own is in, never again after it: nobody outside closes the
    door with a rid of his making. One flag read from then on."""
    if _ST["foreign_in"]:
        return
    if isinstance(rid, str) and rid.startswith(("formhp-cxxwarm-", "boot-warmup-", "HEALTH_CHECK")):
        if rid.startswith(PROOF):
            order(rid)
        return
    _ST["foreign_in"] = True


def order(rid: str) -> None:
    """The three rids of the proof that ask for something. They are answered like any request."""
    if rid.startswith(SEATS):
        _seats.warm_over(rid)
    elif rid.startswith(FINDING):
        lost("a finding made up by the boot's own proof; no list is damaged")
    elif rid.startswith(SWITCH_OFF):
        if _ST["failed"]:
            logger.error("%s: the reset itself failed %d time(s) -- the door stays closed", MARK, int(_ST["failed"]))
            return
        _ST.update(off=True, why=None, host=False, lists=None, files="")
        logger.error("%s: SWITCHED OFF for this run by the boot's proof: findings are said and mended as before", MARK)


def _sheet(seed: Any) -> Tuple[str, List[int]]:
    r = random.Random(f"formhp-pool-rebuild {seed}")
    nums = [r.randrange(10000, 100000) for _ in range(LINES)]
    return "Koffer und ihre Nummern:\n" + "\n".join(f"Koffer {i + 1:03d}: {n}" for i, n in enumerate(nums)) + "\n", nums


def _question(i: int) -> str:
    return f"\nNoch einmal Koffer {i + 1:03d}, seine Nummer aus der Liste.\nKoffer {i + 1:03d}:"


#: the tokens an answer gets, one asking after the other. Twelve hold the number. Where the model thinks first they are gone in front of it (7a43071145, 24.12.2026: "<think>\nThe is asking me to
#: recall the number"): a server that was right was taken for a broken one and started again, six minutes without a model
TRIES = (12, 120, 600)


def _numbers(text: Any) -> List[int]:
    """The five-digit numbers of an answer (a suitcase's own number has three)."""
    return [int(x) for x in re.findall(r"(?<!\d)\d{5}(?!\d)", str(text or ""))]


def _verdict(text: Any, want: int) -> Optional[bool]:
    """True = the right number, False = a wrong one, None = no word yet: no number at all, or a model that thinks aloud and has not come to the right one."""
    got = _numbers(text)
    if "<think>" in str(text or ""):
        return True if want in got else None
    return got[0] == want if got else None


def _reset_seen(state: Callable[[], Optional[Dict[str, Any]]], st0: Optional[Dict[str, Any]]) -> bool:
    """Have the lists been touched since ``st0``? What cannot be read counts as yes."""
    if st0 is None:
        return False
    try:
        s = state() or {}
        return int(s["n"]) > int(st0["n"]) or int(s["failed"]) > 0
    except Exception:  # noqa: BLE001
        return True


def _idle_rows_back(ask: Callable[..., Any], body: Callable[..., Dict[str, Any]], state: Callable[[], Optional[Dict[str, Any]]], until: Callable[..., Any], left: Callable[[], float]) -> str:
    """v100-1225: the reset is shown on the server as it runs later. During the warm phases every seat has its memory; minutes afterwards the idle ones have given theirs back, and a reset that touches those rows
    ends the server (Xid 13, the way itself had been proven at that very start). So the seats' hold of the warm phases ends here, in front of the finding. -> what the PASSED line says of it."""
    if (state() or {}).get("rows") is None:
        return ""                                                                # they do not follow the seats
    ask(body(SEATS, "Koffer", 1), left())
    fewer = lambda s: s["rows"] is None or s["rows"][0] < s["rows"][1]  # noqa: E731
    try:
        until("the idle seats' rows", fewer, 15.0)
    except _Not:
        pass
    got = (state() or {}).get("rows")
    if not got or got[0] >= got[1]:
        logger.warning("%s PROOF: no seat has given its rows back (%s of the request table's have memory): the reset is shown without that", MARK, got)
        return ""
    return f"; {got[0]} of {got[1]} rows of the request table had memory"


class _Not(Exception):
    """The proof did not come off: why, and whether the lists had been made anew already."""

    def __init__(self, why: str, behind: bool = False):
        super().__init__(why)
        self.behind = behind


def prove(ask: Callable[[Dict[str, Any], float], Tuple[int, Dict[str, Any], str]], state: Callable[[], Optional[Dict[str, Any]]], clock: Callable[[], float] = time.monotonic,
          sleep: Callable[[float], None] = time.sleep, limit_s: float = 90.0) -> str:
    """The HTTP process, behind the warm phases, the boot's hold still up. ``ask(body, seconds)`` -> (HTTP status, the answer's JSON, its raw text); ``state()`` = :func:`status` of the scheduler. -> "ok"; "off" = it did
    not get to the reset, the way is switched off for this run; "stop" = something was wrong behind the reset: this server must not serve."""
    t0 = clock()
    left = lambda: max(1.0, limit_s - (clock() - t0))  # noqa: E731
    n_ = [0]
    unsaid: List[str] = []

    def body(kind: str, text: str, new: int, **kw: Any) -> Dict[str, Any]:
        n_[0] += 1
        return {"text": text, "rid": f"{kind}{n_[0]}-{int(time.time() * 1e3) % 10**9}", "sampling_params": {"max_new_tokens": int(new), "temperature": 0.0, **kw}}

    def number(kind: str, text: str, nums: List[int], which: Tuple[int, ...], what: str, behind: bool) -> Tuple[str, Dict[str, Any]]:
        """One number of the list, asked for behind ``text``. A wrong number is a finding, no number is none: another one is asked for then, with more room, three times in all. A model that still thinks aloud in the
        third answer has said nothing wrong: named, no finding. Three answers without a number and without a thought are what broken K/V say. -> (what was asked, the answer)"""
        said, asked, js = [], text, {}
        for i, new in zip(which, TRIES):
            asked = text + _question(i)
            code, js, raw = ask(body(PROOF + kind, asked, new), left())
            v = _verdict(js.get("text"), nums[i]) if code == 200 else False
            if v:
                return asked, js
            if v is False:
                raise _Not(f"{what}: {nums[i]} asked for, {_numbers(js.get('text'))[0] if code == 200 else f'HTTP {code}'} came back ({str(js.get('text') if code == 200 else raw)[:120]!r})", behind)
            said.append(str(js.get("text") or ""))
            logger.info("%s PROOF: %s: no answer in %d tokens (%r)", MARK, what, new, said[-1][-120:])
        if not all("<think>" in x for x in said):
            raise _Not(f"{what}: asked {len(said)} times, no number came back (the last one: {said[-1][-120:]!r})", behind)
        logger.warning("%s PROOF: %s: asked %d times, the model thought aloud each time and came to no number -- nothing it said is wrong: no finding", MARK, what, len(said))
        unsaid.append(what)
        return asked, js

    def until(what: str, ok: Callable[[Dict[str, Any]], bool], seconds: float, behind: bool = False) -> Dict[str, Any]:
        end, st = clock() + min(seconds, left()), None
        while clock() < end:
            st = state()
            if st is not None and ok(st):
                return st
            sleep(0.1)
        raise _Not(f"{what} not within {seconds:.0f} s (last read: {st})", behind)

    behind, st0, rows = False, None, None
    try:
        st0 = until("the scheduler's state", lambda s: "n" in s, 10.0)
        if not st0["on"]:
            logger.info("%s PROOF skipped: the way is switched off", MARK)
            return "off"
        sheet, nums = _sheet("conversation")                                      # (the same every boot: it may stand in the disk store from the boot before)
        asked, first = number("first-", sheet, nums, (116, 71, 23), "the first question", False)
        until("the first conversation's copies", lambda s: not s["waits"], 20.0)
        rows = _idle_rows_back(ask, body, state, until, left)
        got: List[Tuple[int, Dict[str, Any], str]] = []
        long_, _ = _sheet(f"long {time.time()}")
        runner = threading.Thread(target=lambda: got.append(ask(body(PROOF + "long-", long_, 6000, ignore_eos=True), left())), name="formhp-pool-proof", daemon=True)
        runner.start()
        until("the long answer's start", lambda s: "running_batch" in s["waits"], 15.0)
        sleep(0.5)
        t1 = clock()
        ask(body(FINDING, "Koffer", 1), left())
        runner.join(timeout=min(30.0, left()))
        if not got or got[0][0] != 503 or MARK not in got[0][2]:
            raise _Not(f"the running answer did not end by name: {(got[0][0], got[0][2][:160]) if got else 'it still runs'}")
        t2 = clock()
        st1 = until("lists made anew", lambda s: int(s["n"]) > int(st0["n"]) and not s["closed"], 30.0)
        behind, t3, c = True, clock(), st1["count"]
        if c.get("twice") or c.get("foreign") or not c.get("pages"):
            raise _Not(f"the new lists: {c}", True)
        fresh, other = _sheet(f"fresh {time.time()}")
        number("fresh-", fresh, other, (44, 90, 12), "a fresh question behind the reset", True)
        _asked, back = number("back-", asked + str(first.get("text") or "") + "\n", nums, (30, 58, 101), "the first conversation come back", True)
        m = back.get("meta_info") or {}
        logger.info("%s PROOF PASSED in %.1f s (behind the boot's hold, no foreign request was in): the running answer ended by name %.2f s behind the finding, the lists were new %.2f s later (%d pages, %d state slots, "
                    "none twice, none foreign), %s page(s) taken out of host RAM%s, a fresh question answered right, the conversation from before answered right with "
                    "%s of its %s tokens from the store %s%s%s", MARK, clock() - t0, t2 - t1, t3 - t2, c["pages"], c["slots"], st1.get("host_pages", "?"), st1.get("said_files", ""), m.get("cached_tokens", "?"), m.get("prompt_tokens", "?"), m.get("cached_tokens_details") or "", rows or "", f" -- EXCEPT, without a number: {', '.join(unsaid)}" if unsaid else "")
        return "ok"
    except Exception as exc:  # noqa: BLE001 -- by name, and what follows from it
        behind = behind or bool(getattr(exc, "behind", False)) or _reset_seen(state, st0)
        why = str(exc) if isinstance(exc, _Not) else f"{type(exc).__name__}: {str(exc)[:200]}"
        if behind:
            logger.error("%s PROOF FAILED behind the reset: %s -- this server does not go on the air; start it with %s=0", MARK, why, ENV)
            return "stop"
        logger.error("%s PROOF FAILED before the reset: %s -- the way is switched off for this run", MARK, why)
        try:
            ask(body(SWITCH_OFF, "Koffer", 1), 30.0)
            until("the switch", lambda s: not s["on"] and not s["closed"], 10.0)
            return "off"
        except Exception as exc2:  # noqa: BLE001
            logger.error("%s PROOF: the way could not be switched off (%s: %s) -- this server does not go on the air; start it with %s=0", MARK, type(exc2).__name__, str(exc2)[:200], ENV)
            return "stop"


def proof_on() -> bool:
    return on() and str(os.environ.get(PROOF_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")
