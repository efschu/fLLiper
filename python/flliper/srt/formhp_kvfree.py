# SPDX-License-Identifier: Apache-2.0
"""formhp-kvfree-1110 FORMHP-KVFREE: the KV pool always holds FREE room for the next admission and the next preload.


BEFORE: the pool of a long-running server is full (the radix keeps every conversation), so room is made when it is NEEDED -- by the admission pass
(``evict_from_tree_cache``, ``load_back``'s own eviction: xsn184/xsn285 drains of ~120 ms to seconds between two RUNs) or, for the preload, not at all
(``no_fit``). 7xc4e: pass_ms 70-92 ms, rounds_per_run 1.6, no_fit 110 of 167 heads.

NOW (the Form B host only, ``_formhp_solo``): a small keeper tops the free rows up to ``TARGET = chunked_prefill_size + FLLIPER_FORMHP_KVFREE_MARGIN_TOKENS``
(or the largest ask of an owner -- the preload of a waiting head, a refused head's load-back hold: ``need_set`` / ``need_drop``) BESIDE the running decode, in small bounded steps:

  * where: the held round of a RUN (``Scheduler._formhp_run_full_pass``) and every ``formhp_round_run_sched.loop_step`` iteration of the scheduler thread inside a
    RUN (not only the idle ones -- the 50 ms rate limit is what bounds it) -- the thread that waits for the card anyway; NO side thread (``evict`` mutates the radix tree, the allocator
    and the host backup state, all single-owner: lb_evict_budget.py), no work in the C++ rounds;
  * how: the P0E budgeted walk that already exists for the load-back (``mem_cache.lb_evict_budget``): the unchanged LRU peel, stopped at a deadline
    (``FLLIPER_FORMHP_KVFREE_BUDGET_MS`` = 5 ms; the first leaf of a walk always runs), NEVER the blocking drain of every in-flight write (xsn184) -- not even at
    the first leaf (the load-back's walk may drain there, the keeper's stops: its own counters ``first_leaf_drain_stops``), no
    fallback passes, no xsn285 full drain, a non-blocking ack poll at the end. It needs the budget context ``tree._p0e_lb_pass`` that only the
    PrefillAdder set until now -- this module sets it for its own call. NOT eligible (not the solo host / no local floor) = NO eviction at all (counted
    ``ineligible``): the old path (the pass makes its room) is never replaced by an unbudgeted walk here;
  * a call costs one ``available_size()`` compare when the pool already has the room, and at most every ``FLLIPER_FORMHP_KVFREE_EVERY_MS`` (50 ms);
  * the EVENT: only when the room is short and nothing is evictable (or the walk made no progress) the keeper counts ``short`` and names it once per
    minute -- the existing events (leave, landing bell, the preload's wait) carry it on; nothing ends a RUN on a timer.

``FLLIPER_FORMHP_KVFREE=0``: off. Any error ends in the old path (named, counted).
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-KVFREE"
_COUNTS = ("steps", "ok", "walks", "evicted_tokens", "stopped", "short", "ineligible", "errors")
LOG_EVERY_S = 60.0


def _env(name: str, default: float) -> float:
    try:
        from flliper.srt.environ import envs

        return float(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- env layer not up
        import os

        raw = str(os.environ.get(name, "") or "").strip()
        try:
            return float(raw) if raw else float(default)
        except ValueError:
            return float(default)


def enabled() -> bool:
    return bool(_env("FLLIPER_FORMHP_KVFREE", 1.0))


def books(sched: Any) -> Dict[str, Any]:
    b = sched.__dict__.get("_kvf_books")
    if b is None:
        b = sched.__dict__["_kvf_books"] = {"n": {k: 0 for k in _COUNTS}, "t_last": 0.0, "log_t": 0.0, "walk_ms": 0.0, "last_free": -1, "last_target": 0}
    return b


NEEDS_ATTR = "_fp_kv_needs"


def _reach(sched: Any) -> Optional[int]:
    """What the keeper can ever make free beside the decode: the free rows plus the evictable rows a peel can pay today
    (the census-discounted reading where the cache defines one). None = unreadable."""
    try:
        alloc = getattr(sched, "token_to_kv_pool_allocator", None)
        tree = getattr(sched, "tree_cache", None)
        if alloc is None:
            alloc = getattr(tree, "token_to_kv_pool_allocator", None)
        free = int(alloc.available_size())
        from flliper.srt.mem_cache.common import payable_evictable_or

        return free + int(payable_evictable_or(tree, tree.evictable_size) or 0)
    except Exception:  # noqa: BLE001 -- no reading
        return None


_MISSING = object()


def _queue_state(sched: Any) -> Optional[tuple]:
    """ONE reading of the waiting queue per keeper call: ``(waiting, live_rids)`` -- does anyone stand in ``waiting_queue``, and the
    rids that wait there PLUS the running ``chunked_req``'s rid (a head admitted mid-pass left the queue but still waits for its
    room). ``None`` = nothing to check against -> every owner lives (conservative, as unknown names). Whoever is not read next (``reads_next``:
    his picture waits for room, or he stands behind it) asks for nothing: resting conversations would leave the card for him meanwhile."""
    try:
        from flliper.srt.formhp_scheduler_hooks import reads_next

        q = getattr(sched, "waiting_queue", None)
        cr = getattr(sched, "chunked_req", None)
        if q is None and cr is None:
            return None
        q, rids = reads_next(sched), set()
        for r in q:
            rid = getattr(r, "rid", None)
            rids.add(str(r) if rid is None else str(rid))     # queue members: the Request's rid, a bare str otherwise
        if cr is not None:
            rid = getattr(cr, "rid", None)
            rids.add(str(cr) if rid is None else str(rid))
        return bool(q), frozenset(rids)
    except Exception:  # noqa: BLE001 -- no reading: keep every entry
        return None


def _owner_live(sched: Any, owner: str, state=_MISSING) -> bool:
    """Does this owner of a Keeper-Bedarf still wait? (review 1111: ``formhp_preload.step`` can return BEFORE ``_clear_wait``
    when the queue empties -- the stale entry would keep the keeper draining the prefix cache for nobody.) ``gate:<rid>`` lives while
    its rid stands in ``waiting_queue`` or is the running ``chunked_req``; ``preload`` lives while someone waits AND its watched head
    (the preload's books ``wait`` entry) still waits -- no ``wait`` entry names no head, so the ask lives with the queue. An owner the
    check cannot see (no queue reading, the preload's books not up) LIVES -- underfreeing is the harm, keeping the ask is not. Cost:
    one rid-set per call (``need_max`` builds it once), O(owners + queue), read only on the keeper's own tick."""
    try:
        if state is _MISSING:
            state = _queue_state(sched)
        if state is None:
            return True
        waiting, rids = state
        if owner == "preload":
            b = sched.__dict__.get("_fp_books")
            if b is None:
                return True                                   # the preload's books are not up: unreadable -> conservative
            if not waiting:
                return False                                  # nobody waits any more: the preload's ask is over
            wait = b.get("wait") if isinstance(b, dict) else getattr(b, "wait", None)
            if not wait:
                return True                                   # watching the queue without a named head
            rid = wait.get("rid") if isinstance(wait, dict) else getattr(wait, "rid", None)
            return rid is None or str(rid) in rids
        if owner.startswith("gate:"):
            return owner[len("gate:"):] in rids
        return True                                           # unknown owner name: untouched (conservative)
    except Exception:  # noqa: BLE001 -- a failed check must never cost the keeper its ask
        return True


def need_set(sched: Any, owner: str, tokens: int) -> int:
    """Keeper-Bedarf je Besitzer (formhp-qmadmit-1111, review f9396fcb83): ``owner`` (the preload's wait, a refused head's
    load-back hold) asks the keeper for ``tokens`` free rows. One entry per owner -- the keeper reads the MAXIMUM, a later
    owner never overwrites another's ask, and ``need_drop`` takes only its own back. The lift is CAPPED: capped at the pool's
    size, and an ask the keeper could never meet (free + payable evictable < ask) is NOT lifted -- walking the whole
    prefix cache out for room that still would not exist is the defect this guards. Returns the stored value (0 = none)."""
    d = sched.__dict__.setdefault(NEEDS_ATTR, {})
    t = max(0, int(tokens))
    cap = getattr(getattr(sched, "token_to_kv_pool_allocator", None), "size", None)
    if isinstance(cap, int) and cap > 0:
        t = min(t, cap)
    if t > 0:
        reach = _reach(sched)
        if reach is not None and t > reach:
            t = 0
    if t > 0 and not _owner_live(sched, owner):
        t = 0                                                 # the owner is gone already (review 1111): no entry, no drain for nobody
    if t > 0:
        d[owner] = t
    else:
        d.pop(owner, None)
    return t


def need_drop(sched: Any, owner: str) -> None:
    """The owner's ask ends (admitted / left the queue / the hold lifted / the wait ended): its entry goes, the others stay."""
    d = sched.__dict__.get(NEEDS_ATTR)
    if d:
        d.pop(owner, None)


def need_max(sched: Any) -> int:
    """The largest ask, over the LIVE owners only (review 1111). Dead owners are taken back BEFORE the maximum: a stale entry
    (the preload returned before its ``_clear_wait``, a refused head left the queue) would otherwise keep the keeper draining the
    prefix cache long after nobody waits -- ``target_tokens`` and every keeper ``step`` read through here, so the pruning holds for
    both. Cost: one queue reading per call, O(owners + queue), and only on the keeper's own 50 ms tick -- never in the round path."""
    d = sched.__dict__.get(NEEDS_ATTR)
    if not d:
        return 0
    state = _queue_state(sched)                               # built ONCE, every owner check reuses the same rid-set
    for owner in [o for o in d if not _owner_live(sched, o, state)]:
        d.pop(owner, None)
    return max((int(v) for v in d.values()), default=0)


def target_tokens(sched: Any) -> int:
    """chunked_prefill_size + margin (the next admission and its chunk), or the largest ask of any owner (the preload of a
    waiting head, a refused head's load-back hold) if that is more."""
    margin = int(_env("FLLIPER_FORMHP_KVFREE_MARGIN_TOKENS", 8192))
    sa = getattr(sched, "server_args", None)
    cps = int(getattr(sa, "chunked_prefill_size", 0) or 0)
    if cps <= 0:
        cps = int(getattr(sa, "max_prefill_tokens", 0) or 0)
    from flliper.srt import formhp_piece as _piece

    base = max(0, _piece.widest(cps) if getattr(sched, "chunked_req", None) is not None else cps) + margin  # qwen-1224 (FORMHP-PIECE): a long prompt is being read, its next pass takes that many rows
    return max(base, need_max(sched))


def step(sched: Any, now: Optional[float] = None) -> Optional[str]:
    """One keeper step. ``ok`` = the room is there; ``walk`` = a budgeted walk ran; ``short`` = the room is short and the walk cannot make it
    (nothing evictable / no progress); None = not applicable (off, not the Form B host, rate limit) -- never raises, never waits."""
    if getattr(sched, "_formhp_solo", False) is not True or not enabled():
        return None
    tree = getattr(sched, "tree_cache", None)
    alloc = getattr(tree, "token_to_kv_pool_allocator", None)
    if tree is None or alloc is None:
        return None
    b = books(sched)
    now = time.monotonic() if now is None else now
    if now - b["t_last"] < _env("FLLIPER_FORMHP_KVFREE_EVERY_MS", 50.0) / 1000.0:
        return None
    b["t_last"] = now
    n = b["n"]
    n["steps"] += 1
    try:
        _minute_line(b, now)
        free = int(alloc.available_size())
        target = target_tokens(sched)
        b["last_free"], b["last_target"] = free, target
        if free >= target:
            n["ok"] += 1
            b["last"] = "ok"
            b["last_t"] = now
            return "ok"
        res = _walk(tree, b, now, target - free)
        b["last"] = res                 # A3: the preload reads this -- short/ineligible = it cannot make room
        b["last_t"] = now               # A3 (review 1111): WHEN and for WHICH target the verdict fell -- the preload
        # judges a head's wait only by a verdict made after the wait began and for a target covering its need
        return res
    except Exception as exc:  # noqa: BLE001 -- the old path (the pass makes its room) is always right
        n["errors"] += 1
        if n["errors"] <= 3 or n["errors"] % 64 == 0:
            logger.warning("%s step raised %s: %s -- the admission pass makes its room as before (errors=%d)", MARK, type(exc).__name__, exc, n["errors"])
        return None


def _walk(tree: Any, b: Dict[str, Any], now: float, deficit: int) -> str:
    from flliper.srt.mem_cache import lb_evict_budget as P
    from flliper.srt.mem_cache.base_prefix_cache import EvictParams

    n = b["n"]
    try:
        ev = int(tree.evictable_size())
    except Exception:  # noqa: BLE001
        ev = 0
    if ev <= 0:
        n["short"] += 1                       # nothing the keeper may free: the events carry it (leave / landing / the preload's wait)
        return "short"
    budget = _env("FLLIPER_FORMHP_KVFREE_BUDGET_MS", 5.0)
    rec = P._Pass(budget)
    prev = getattr(tree, "_p0e_lb_pass", None)
    prev_ran = getattr(tree, "_p0e_lb_ran", False)
    tree._p0e_lb_pass = rec                   # the budget context the PrefillAdder sets for a load-back -- here for this one walk
    try:
        w = P.keeper_walk_begin(tree, budget)
        if w is None:
            n["ineligible"] += 1              # not the budgeted form: NO unbudgeted eviction here, the pass does it as before
            return "ineligible"
        t0 = time.perf_counter()
        res = None
        try:
            res = tree.evict(EvictParams(num_tokens=min(int(deficit), ev)))
        finally:
            P.walk_end(tree, w)
        ms = (time.perf_counter() - t0) * 1000.0
    finally:
        tree._p0e_lb_pass = prev
        tree._p0e_lb_ran = prev_ran
    got = int(getattr(res, "num_tokens_evicted", 0) or 0)
    n["walks"] += 1
    n["evicted_tokens"] += got
    b["walk_ms"] += ms
    hist = b.setdefault("walk_hist", [])
    hist.append(ms)
    if len(hist) > 256:
        del hist[0]
    if getattr(w, "stopped", None) is not None:
        n["stopped"] += 1
    if got <= 0:
        # SHORT is a COUNTER, not an event: the walk could free nothing (typically its first leaf stood behind a drain: ``first_leaf_drain_stops``). Nothing is raised or
        # asked for -- the admission pass makes the room on demand as before, and the next keeper step tries again.
        n["short"] += 1
        return "short"
    return "walk"


def _minute_line(b: Dict[str, Any], now: float) -> None:
    t = b["log_t"]
    if not t:
        b["log_t"] = now
        return
    if now - t < LOG_EVERY_S:
        return
    b["log_t"] = now
    from flliper.srt.mem_cache import lb_evict_budget as P

    n, K = b["n"], P.K
    hist = sorted(b.get("walk_hist", ()))
    p99 = hist[min(len(hist) - 1, int(0.99 * len(hist)))] if hist else 0.0
    logger.info("%s %s free=%d target=%d walk_ms_avg=%.1f walk_ms_p99=%.1f walk_ms_max=%.1f first_leaf_drain_stops=%d drain_stops=%d deadline_stops=%d "
                "room_holds=%d room_hold_pages=%d room_checks=%d room_shortcuts=%d room_ms_sum=%.1f room_ms_max=%.1f "
                "(room_* = the arena-room hold of the keeper walk, hf6w: leaves held for the admission pass, the claim_needs_room asks and their cost; steps = keeper calls past the rate limit; ok = the room was there; walks = budgeted walks of THIS keeper (own counters, not the p0e_lb_budget ones; %s ms "
                "each at most, first leaf always UNLESS it stands behind a drain); first_leaf_drain_stops / drain_stops = the keeper stopped where the old walk would have "
                "blocked on every in-flight write (xsn184) -- it never drains; short = a COUNTER (the walk freed nothing, or nothing is evictable), no event is raised; "
                "ineligible = no budget context here, nothing evicted; the pass makes its room as before)",
                MARK, " ".join(f"{k}={v}" for k, v in n.items()), b["last_free"], b["last_target"], b["walk_ms"] / max(1, n["walks"]), p99, K.get("ms_max", 0.0),
                int(K.get("first_leaf_drain_stops", 0)), int(K.get("drain_stops", 0)), int(K.get("stopped_deadline", 0)),
                int(K.get("room_holds", 0)), int(K.get("room_hold_pages", 0)), int(K.get("room_checks", 0)), int(K.get("room_shortcuts", 0)),
                float(K.get("room_ms_sum", 0.0)), float(K.get("room_ms_max", 0.0)),
                _env("FLLIPER_FORMHP_KVFREE_BUDGET_MS", 5.0))
