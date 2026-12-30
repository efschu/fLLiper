# SPDX-License-Identifier: Apache-2.0
"""formhp-admitready-1110 FORMHP-PRELOAD: a waiting request is admitted only when its prefix is RESIDENT in the KV pool.


BEFORE: the admission pass (scheduler thread, between two C++ RUNs: 77-208 ms idle, RUNGAP s_admit_loop) matches the head, ``add_one_req`` ->
``init_load_back`` -> ``load_back`` queues the host->device copy, the request joins the batch and the batch's forward waits PER LAYER on the copy's
event (``LayerDoneCounter.wait_until``). Real copies on 7xc4d: 16-278k tokens, 0.25-5 s, ``harvest_ms`` up to 3.9 s = waiting for a pass to reap it.

NOW (this module, the Form B host only -- ``_formhp_solo``): the HELD round of a running C++ RUN (the scheduler thread is idle in ``wait_u64`` anyway;
no new thread, no new stream) does the arrival work for the head of the waiting queue:

  1. peek: ``req.init_next_round_input(tree, cow_mamba=False)`` -- the same match the pass runs, without a mamba slot, once per rid;
  2. a host hit (KV and/or the node's mamba state): ``tree.load_back(best_match_node, req=None)`` -- node based: the KV rows AND the node's host-backed
     mamba state come back into the TREE (a later match finds them resident; the per-request mamba copy is then device->device in the pass), the
     node stays locked (``ongoing_load_back``) until the ack; ``ready_to_load_host_cache()`` starts the copy on the existing load stream;
  3. the RUN is NOT ended for the arrival while the copy is in flight (``formhp_round_run_sched``: ``_preload_hold``); ``loading_check`` reaps the ack
     (rank-local count, no collective) as soon as the event is ready;
  4. only then the seat ask: the pass finds the prefix resident (``host_hit_length`` 0), admits at once, the bs rises then.

Nothing is waited for here: every call returns at once ("pending" = the load is in flight, "ready" = nothing (more) to load, None = not applicable).
One load in flight (the load stream's producer ring holds a few events), free KV beyond ``FLLIPER_FORMHP_PRELOAD_MARGIN_TOKENS`` only (the next RUN's
decode reservation keeps its room), a preload older than ``FLLIPER_FORMHP_PRELOAD_MAX_S`` hands the head back to the pass. ``FLLIPER_FORMHP_PRELOAD=0``:
off, the pass loads as before. An error in front of a load ends in the old path (named, counted), never in a stopped decode; behind ``load_back`` the tree
holds what was to come as the card's own, so a copy that did not begin or broke off takes its nodes out of the tree again (:func:`_take_back`).
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
from flliper.srt.pdflip.abort_match import rid_hit as _abort_rid_hit

logger = logging.getLogger(__name__)

MARK = "FORMHP-PRELOAD"
PENDING = "pending"
READY = "ready"

#: P1 (review 1111): the load-stream producer id, stored on the tree exactly where WAKE-PRELOAD stores
#: its own (pdflip/wake_preload.ATTR) so wake_preload.consumer_index hands it to the next prefill batch.
_PRELOAD_PRODUCER_ATTR = "_pdflip_preload_producer"
#: P1: set on the tree once the preload runs on the Form B solo host; gates loading_match so the flip forms
#: (no preload) keep their admission byte for byte.
_SOLO_ATTR = "_formhp_preload_solo"
#: P1-D: the node ids the PRELOAD itself is loading (its own load chain); loading_match defers only these,
#: never the pass's own load-back path. Cleared per node when its load lands.
_NODES_ATTR = "_formhp_preload_nodes"

#: per-scheduler books live on the scheduler object (``_fp_books``), counts for the log line
_COUNTS = ("peeks", "started", "landed", "no_hit", "no_fit", "space_wait", "keeper_short", "refused", "timeouts", "errors", "broken", "held_rounds")


def loading_match(tree: Any, req: Any) -> bool:
    """P1/P1-D (review 1111): True if ``req``'s matched prefix ENDS ON or CROSSES a node the PRELOAD
    itself is loading (``tree._formhp_preload_nodes``, still in ``tree.ongoing_load_back``). The admission pass
    defers such a request (it must not read KV the copy has not filled yet). P1-D: ONLY the preload's own load
    -- the pass's own load-back path (its init_load_back also fills ongoing_load_back) stays byte for byte.
    Gated to the Form B solo host; on the flip forms the flag is absent and this is always False. Cheap: one
    dict truthiness on the common empty path; the path walk only runs while a preload load is in flight.
    Read-only, never raises."""
    try:
        olb = getattr(tree, "ongoing_load_back", None)
        own = getattr(tree, _NODES_ATTR, None)
        if not olb or not own or getattr(tree, _SOLO_ATTR, False) is not True:
            return False
        node = getattr(req, "best_match_node", None)
        root = getattr(tree, "root_node", None)
        hops = 0
        while node is not None and node is not root:
            nid = getattr(node, "id", None)
            if nid in own and nid in olb:        # the preload's OWN load, still in flight
                return True
            node = getattr(node, "parent", None)
            hops += 1
            if hops > 4096:
                break
        return False
    except Exception:  # noqa: BLE001 -- unreadable: no defer (the producer handoff still guards the batch)
        return False


def _note_load_node(tree: Any, node_id: Any) -> None:
    """P1-D: record a node the preload is loading (its own load chain), so loading_match defers only these."""
    try:
        s = getattr(tree, _NODES_ATTR, None)
        if s is None:
            s = set()
            setattr(tree, _NODES_ATTR, s)
        s.add(node_id)
    except Exception:  # noqa: BLE001 -- a slotted tree: the producer handoff still guards the batch
        pass


def _forget_load_node(tree: Any, node_id: Any) -> None:
    try:
        s = getattr(tree, _NODES_ATTR, None)
        if s is not None:
            s.discard(node_id)
    except Exception:  # noqa: BLE001
        pass


def enabled() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PRELOAD.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        import os

        raw = str(os.environ.get("FLLIPER_FORMHP_PRELOAD", "") or "").strip().lower()
        return True if not raw else raw not in ("0", "false", "off", "no")


def _num(name: str, default: float) -> float:
    try:
        from flliper.srt.environ import envs

        return float(getattr(envs, name).get())
    except Exception:  # noqa: BLE001
        return float(default)


def books(sched: Any) -> Dict[str, Any]:
    b = sched.__dict__.get("_fp_books")
    if b is None:
        b = sched.__dict__["_fp_books"] = {"state": {}, "flight": None, "n": {k: 0 for k in _COUNTS}, "last_log": 0.0}
    return b


def _count(b: Dict[str, Any], key: str) -> None:
    b["n"][key] += 1


def step(sched: Any, now: Optional[float] = None) -> Optional[str]:
    """One held-round step. ``pending`` = a load for the head is in flight (the RUN goes on, no seat ask); ``ready`` = the head needs nothing
    loaded (or its load landed): the seat ask may go; None = not applicable (off, not the Form B host, nothing waits): the caller does what it did."""
    if not enabled() or getattr(sched, "_formhp_solo", False) is not True:
        return None
    tree = getattr(sched, "tree_cache", None)
    if tree is None or getattr(tree, "cache_controller", None) is None or not hasattr(tree, "ongoing_load_back"):
        return None
    try:
        setattr(tree, _SOLO_ATTR, True)   # P1: arms loading_match for the admission pass (Form B only)
    except Exception:  # noqa: BLE001 -- a slotted tree: the producer handoff still guards the batch
        pass
    wq = getattr(sched, "waiting_queue", None)
    b = books(sched)
    # A2: the held lock unwinds once its head left the queue (admitted as chunked_req / aborted) -- the admission
    # holds the prefix itself from then on. step runs every held round, so the release is prompt; an empty queue
    # means the head is gone too. Done before the empty-queue early return so the lock never leaks.
    # Nor is anything held for a head whose picture waits for room (``reads_next``): that may take minutes, and what is evicted meanwhile its pass loads again.
    from flliper.srt.formhp_scheduler_hooks import reads_next

    _hl, w = b.get("held_lock"), b.get("wait")
    if _hl is not None or w is not None:
        here = {str(getattr(q, "rid", "")) for q in reads_next(sched)}
        if _hl is not None and str(_hl.get("rid")) not in here:
            _release_held_lock(tree, b)
        if w is not None and str(w.get("rid")) not in here:
            _clear_wait(sched, b)                                         # (nor does anybody go on making room for him; he is judged anew when he is read next)
    if not wq:
        return None
    now = time.monotonic() if now is None else now
    _minute_line(b, now)
    try:
        # B3 (review 1111): order_waiting puts the pressure-parked victims FIRST; the preload loads the
        # HEAD's prefix (the older waiting request the victims were displaced for), not a victim's. Skip ONLY the
        # victims whose DISPLACED_FOR points at a head still waiting or still prefilling (the same data as
        # d_seats.admission_gate); a parked request without such a hold (older-live rule, hold ended) is an ordinary
        # waiter. If every waiter is a held victim there is no head to load.
        head = pick_head(sched)
        if head is None:
            return None
        rid = str(getattr(head, "rid", ""))
        fl = b["flight"]
        if fl is not None:
            r = _poll_flight(sched, tree, b, fl, now)
            if fl["rid"] == rid:
                return r            # the head's own load: pending holds the seat ask, landed / timed out frees it
            if r == PENDING:
                # P1-C (review 1111): a load for ANOTHER request is in flight, but if THIS head's match
                # ends on / crosses that loading node (shared prefix), it is held too -- step returns PENDING
                # and the ack is polled (above). Otherwise the head is not held by it; the pass takes it as before.
                _peek_once(tree, b, head, rid)      # the match must be current to be judged against the loading node
                if loading_match(tree, head):
                    return _hold_with_deadline(b, rid, now)
                _drop_hold(b, rid)                  # A1: the head is not held by the foreign flight anymore -- drop its episode timer
                return READY
        # P1-C: the head's match is on a node still loading (the preload's own load) but no flight is tracked
        # for it here -- hold the seat ask and let the ack clear it; never start a second load on a loading node.
        if b["state"].get(rid) != "timeout" and getattr(tree, "ongoing_load_back", None):
            _peek_once(tree, b, head, rid)
        if b["state"].get(rid) != "timeout" and loading_match(tree, head):
            tree.loading_check()                    # reap a ready ack first (rank-local), then judge again
            if loading_match(tree, head):
                _count(b, "held_rounds")
                return _hold_with_deadline(b, rid, now)   # a timed-out load is NOT held again: the head goes back to the pass
        # A1 (review 1111): reached only when the hold does NOT apply for this head anymore (loading_match
        # false, the load reaped mid-step, or the head already timed out) -- drop its episode timer right here,
        # so every later READY-without-hold path starts clean and a new hold counts a fresh episode.
        _drop_hold(b, rid)
        w = b.get("wait")
        if w is not None:
            if w["rid"] != rid:
                _clear_wait(sched, b)               # the head changed: the wait belonged to another request
            else:
                avail = int(tree.token_to_kv_pool_allocator.available_size())
                if avail >= w["need"]:
                    _clear_wait(sched, b)           # the keeper made the room: judge again (one more peek) and start the load
                    return _judge(sched, tree, b, head, rid, now)
                # A3 (review 1111): do NOT hold the seat ask (the whole queue) for up to 30 s when the
                # keeper CANNOT make room -- it reports short / ineligible (the backup wall, nothing evictable)
                # and the free rows have not risen since the wait began. Hand the head back to the pass NOW
                # (only the head is blocked; the pass admits the followers and refuses the head as before).
                _kf = sys.modules.get("flliper.srt.formhp_kvfree")
                # A3 (review 1111): the keeper's verdict counts only if it was made AFTER this wait began (last_t >=
                # t0) and for a target that covers this head's need (last_target >= need) -- an older verdict, or one for
                # a smaller target, says nothing about this head.
                _kb = _kf.books(sched) if _kf is not None else {}
                _klast = _kb.get("last")
                _kfresh = float(_kb.get("last_t", 0.0) or 0.0) >= float(w["t0"]) and int(_kb.get("last_target", 0) or 0) >= int(w["need"])
                if _kfresh and _klast in ("short", "ineligible") and avail <= int(w.get("free0", avail)):
                    _clear_wait(sched, b)
                    _count(b, "keeper_short")
                    b["state"][rid] = "no_space"
                    b.setdefault("nospace", {})[rid] = int(w["need"])
                    return READY
                if now - w["t0"] > _num("FLLIPER_FORMHP_PRELOAD_MAX_S", 30.0):
                    _clear_wait(sched, b)
                    _count(b, "timeouts")
                    b["state"][rid] = "no_space"
                    b.setdefault("nospace", {})[rid] = int(w["need"])
                    return READY
                return PENDING                      # the room comes from FORMHP-KVFREE (budgeted, beside the decode); the seat ask waits
        st = b["state"].get(rid)
        if st == "no_space":
            # A3: a head handed back for want of room is judged AGAIN once the free rows reach the need it waited for
            # (a leave / a landing / the keeper at last made the room) -- never stuck on the old verdict.
            _need = b.get("nospace", {}).get(rid)
            if _need is not None and int(tree.token_to_kv_pool_allocator.available_size()) >= int(_need):
                b["state"].pop(rid, None)
                b["nospace"].pop(rid, None)
                return _judge(sched, tree, b, head, rid, now)
        if st is not None:
            return READY            # judged already (landed / no hit / no fit): the pass takes it from here
        return _judge(sched, tree, b, head, rid, now)
    except LoadBroken:
        raise
    except Exception as exc:  # noqa: BLE001 -- the old path (the pass loads) is always right: nothing was loaded yet, or the load is whole
        _count(b, "errors")
        if b["n"]["errors"] <= 3 or b["n"]["errors"] % 64 == 0:
            logger.warning("%s step raised %s: %s -- the admission pass loads as before (errors=%d)", MARK, type(exc).__name__, exc, b["n"]["errors"])
        b["flight"] = None
        return None


def _peek_once(tree: Any, b: Dict[str, Any], head: Any, rid: str) -> None:
    """P1-C: the head's match (best_match_node) is read from the head, which has no match until it was peeked; peek
    ONCE per rid (the same cow_mamba=False match the judge runs) so loading_match can see a shared loading node."""
    if b.get("peeked") == rid:
        return
    b["peeked"] = rid
    head.init_next_round_input(tree, cow_mamba=False)


#: A1 (review 1111): the round-to-round gap from which a held head starts a NEW hold episode. Held rounds
#: come in ms cadence (step runs every held round); a larger gap means the head was NOT held continuously (its
#: match stopped deferring, or the flight ended), so the next hold is a fresh episode and must not expire on the
#: old t0. A named constant, deliberately no new switch. The MAX_S deadline only runs INSIDE one episode.
EPISODE_GAP_S = 5.0


def _drop_hold(b: Dict[str, Any], rid: str) -> None:
    """A1 (review 1111): the hold does not apply to this head anymore (loading_match false / the head goes
    back to the pass judged): drop its episode timer at once, so a later NEW hold starts a fresh episode."""
    ht = b.get("hold_t0")
    if ht is not None:
        ht.pop(rid, None)


def _hold_with_deadline(b: Dict[str, Any], rid: str, now: float) -> str:
    """Deadline (review zu c6064e26b8), counted per EPISODE (A1 fix 1111): the loading_match hold needs a
    deadline (an expired load leaves its node in ``ongoing_load_back``/``_formhp_preload_nodes``, so
    loading_match would keep holding every head that matches it forever). ``hold_t0[rid] = [t0, last]``:
    ``t0`` = the moment the CURRENT episode started, ``last`` = the last held round. Rounds come in ms cadence;
    when ``now - last`` exceeds ``EPISODE_GAP_S`` the head was not held continuously, so this call starts a NEW
    episode (t0 = now, A1: a head held for a FOREIGN flight keeps no stale t0 into its next hold). The hold
    expires only after ``FLLIPER_FORMHP_PRELOAD_MAX_S`` WITHIN one episode: the head goes back to the pass
    (state ``timeout``, counted); the ``state != "timeout"`` condition then keeps it from being held again.
    Cleaned in forget(), cleared wholesale at every landing, dropped at each no-longer-held spot in step(),
    and bounded in _trim like b["state"]."""
    if b["state"].get(rid) == "timeout":
        return READY                                    # already handed back: never held again
    ht = b.setdefault("hold_t0", {})
    ent = ht.get(rid)
    if ent is None or now - float(ent[1]) > EPISODE_GAP_S:
        ent = ht[rid] = [now, now]                      # new episode: the timer starts here
    else:
        ent[1] = now                                    # same episode: keep the first stamp, move the last
    if now - float(ent[0]) > _num("FLLIPER_FORMHP_PRELOAD_MAX_S", 30.0):
        ht.pop(rid, None)
        b["state"][rid] = "timeout"
        _count(b, "timeouts")
        return READY
    return PENDING


def _poll_flight(sched: Any, tree: Any, b: Dict[str, Any], fl: Dict[str, Any], now: float) -> str:
    _count(b, "held_rounds")
    tree.loading_check()                         # reaps the ready acks (rank-local count); a not-ready event is not waited for
    if fl["node_id"] not in tree.ongoing_load_back:
        b["flight"] = None
        b["state"][fl["rid"]] = "landed"
        ht = b.get("hold_t0")
        if ht is not None:
            ht.clear()                               # A1: the flight landed -- the holds of ALL heads that matched its node are over; each starts a fresh episode at its next hold
        _forget_load_node(tree, fl["node_id"])      # P1-D: the load landed -- no longer defer matches on it
        _count(b, "landed")
        # A2 (review 1111): the ack UNLOCKS the node (ongoing_load_back dropped its lock_ref); the KVFREE
        # keeper could now evict the just-loaded prefix before the head is admitted. Hold a lock on it until the
        # head leaves the queue (admitted/aborted) -- released in step() / forget(). Never raises.
        _node = fl.get("node")
        from flliper.srt.formhp_scheduler_hooks import reads_next

        _still_waiting = str(fl["rid"]) in {str(getattr(q, "rid", "")) for q in reads_next(sched)}
        if _node is not None and _still_waiting:      # A2: a head that was aborted / admitted meanwhile, or whose picture waits for room by now, needs no lock
            try:
                _params = tree.inc_lock_ref(_node).to_dec_params()
                b["held_lock"] = {"rid": fl["rid"], "node": _node, "params": _params}
            except Exception:  # noqa: BLE001 -- no lock possible: the margin / the pass's own lock still guard it
                pass
        _trim(b)
        ms = (now - fl["t0"]) * 1000.0
        b["ms_sum"] = b.get("ms_sum", 0.0) + ms
        b["ms_max"] = max(b.get("ms_max", 0.0), ms)
        # one line per landed load (the boot proof): what came back and how long the decode ran on beside it
        logger.info("%s landed rid=%s tokens=%d mamba_host_hit=%d ms=%.0f (start -> ack; the RUN ran on, no seat ask was held longer)",
                    MARK, fl["rid"], fl["tokens"], fl["mamba"], ms)
        return READY
    if now - fl["t0"] > _num("FLLIPER_FORMHP_PRELOAD_MAX_S", 30.0):
        _count(b, "timeouts")
        logger.warning("%s rid=%s node=%s not landed after %.1f s: the head goes back to the admission pass", MARK, fl["rid"], fl["node_id"], now - fl["t0"])
        b["flight"] = None
        b["state"][fl["rid"]] = "timeout"
        return READY
    return PENDING


class LoadBroken(RuntimeError):
    """The tree holds as the card's own what has not come, and it could not be taken out of the tree again: the server stops by name. (``stops_the_server``: the handlers around a decode's rounds, which go on without a preload
    after any other error, let it through.)"""

    stops_the_server = True


#: of the records this module makes in formhp_nan_purge
BROKEN = "preload-broken"


def _uppermost(tree: Any, node: Any, rows: Any) -> Any:
    """The first node of the path to ``node`` whose rows on the card are among ``rows``, which a load was to fill. None: its rows lay there before, only its state was to come."""
    from flliper.srt.mem_cache.unified_cache_components.tree_component import BASE_COMPONENT_TYPE

    filled, first, at = set(rows.tolist()), None, node
    while at is not tree.root_node:
        have = at.component_data[BASE_COMPONENT_TYPE].value
        if have is None or int(have[0]) not in filled:
            break
        first, at = at, at.parent
    return first


def _take_back(sched: Any, tree: Any, loads: List[Tuple[int, Any]], why: str) -> Tuple[int, int]:
    """``load_back`` has entered rows and states in the tree as the card's own and has locked them; the copies of ``loads`` (node, its rows) did not begin, or broke off. What was begun is waited for (it writes into rows and
    slots that are given back), the locks go. Then the nodes whose rows were to come leave the tree like those of a page that did not come right (formhp_page_again): no match enters them from now on, they are dropped at the next
    tick, and whoever asks for their text computes it or reads it from the disk again. Where the rows lay on the card before and only the state was to come, others may stand on them: the state goes alone, from host RAM too, or the
    next pass would load it once more. -> (nodes, states)"""
    from flliper.srt.layers.moe import formhp_nan_purge as purge
    from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType, EvictLayer
    from flliper.srt.pdflip.prefill_oom_retreat import formhp_solo_host

    cc = tree.cache_controller
    cc.load_queue.clear()
    cc.load_stream.synchronize()
    held = [(h, rows) for h, rows in ((tree.ongoing_load_back.pop(i, None), rows) for i, rows in loads) if h is not None]
    for (node, params, host_params), _rows in held:
        tree.dec_lock_ref(node, params)
        tree.dec_host_lock_ref(node, host_params)
    tops, states = [], 0
    for (node, _params, _host_params), rows in held:
        first = _uppermost(tree, node, rows)
        if first is not None:
            tops.append(first)
            continue
        in_use = node.component_data[ComponentType.MAMBA].host_lock_ref > 0       # (somebody reads the copy in host RAM: it is right, and it stays)
        tree._evict_component_and_detach_lru(node, tree.components[ComponentType.MAMBA], target=EvictLayer.DEVICE if in_use else EvictLayer.ALL)
        tree._update_evictable_leaf_sets(node)
        states += 1
    if tops and not (formhp_solo_host(sched) and purge.on() and int(getattr(tree, "tp_world_size", 1) or 1) <= 1):      # (no pass is taken back here: no more is asked than whether nodes may leave this tree)
        raise LoadBroken(f"{MARK}: {why}; the tree holds rows that have not come, and the way to take them out of it is switched off")
    return (purge.queue_nodes(tree, tops, f"its beginning did not come out of host RAM: {why}", BROKEN) if tops else 0), states


def _start(sched: Any, tree: Any, node: Any, rid: str) -> int:
    """Start the copies ``load_back`` has queued. -> the number of the load, which the next pass waits for; -1 = they have not come and will not, and nothing in the tree says that they have."""
    from flliper.srt import formhp_page_again as again

    cc = tree.cache_controller
    loads = [(i, op.device_indices) for op in getattr(cc, "load_queue", None) or () for i in op.node_ids]     # (a load that a pass has left behind, which took nobody in the end, starts with this one)
    try:
        with again.asked(sched):                      # a page of the disk store that is not what was written: the next pass that asks for pages is taken back, no pass has read the rows
            producer = int(tree.ready_to_load_host_cache())   # start_loading: the copy goes onto the existing load stream, behind the forward in flight
        if producer >= 0:
            return producer
        why = "the start was refused"
    except Exception as exc:  # noqa: BLE001 -- whatever broke: the tree must not go on holding what has not come
        why = f"{type(exc).__name__}: {str(exc)[:300]}"
        if any(node.id in a.node_ids for a in getattr(cc, "ack_load_queue", None) or ()):
            logger.warning("%s rid=%s node=%s: all copies are on their way, only what comes behind them raised (%s)", MARK, rid, node.id, why)
            return int(cc.layer_done_counter.producer_index)
    try:
        nodes, states = _take_back(sched, tree, loads, why)
    except LoadBroken:
        raise
    except Exception as exc:
        raise LoadBroken(f"{MARK}: {why}; and what has not come could not be taken out of the tree ({type(exc).__name__}: {exc})") from exc
    logger.error("%s rid=%s node=%s: the copy out of host RAM broke off (%s). %d node(s) and %d single state(s) leave the tree, the request computes what is missing, the server goes on", MARK, rid, node.id, why, nodes, states)
    return -1


def _judge(sched: Any, tree: Any, b: Dict[str, Any], head: Any, rid: str, now: float) -> Optional[str]:
    _count(b, "peeks")
    ns = b.get("nospace")
    if ns is not None:
        ns.pop(rid, None)       # (c): a fresh judgement replaces the old room verdict -- drop its nospace entry
    # A2: a held lock from a PREVIOUS head must not accumulate when a new head is judged (one load in flight).
    _hl = b.get("held_lock")
    if _hl is not None and str(_hl.get("rid")) != str(rid):
        _release_held_lock(tree, b)
    # the SAME match the pass runs, without taking a mamba slot (cow_mamba=False): its fields are what ``add_one_req`` reads, and the pass re-derives them
    head.init_next_round_input(tree, cow_mamba=False)
    node = getattr(head, "best_match_node", None)
    host_hit = int(getattr(head, "host_hit_length", 0) or 0)
    mamba_hit = int(getattr(head, "mamba_host_hit_length", 0) or 0)
    if node is None or (host_hit <= 0 and mamba_hit <= 0 and not getattr(node, "evicted", False)):
        b["state"][rid] = "no_hit"
        _count(b, "no_hit")
        _trim(b)
        return READY
    avail = int(tree.token_to_kv_pool_allocator.available_size())
    margin = int(_num("FLLIPER_FORMHP_PRELOAD_MARGIN_TOKENS", 8192))
    quota = avail - margin
    if host_hit > 0 and quota < host_hit:
        # the preload NEVER makes room itself (review F1/F2: an eviction in the held round without the budget context = the xsn184/xsn285 drains).
        # Room that exists but is not FREE yet (free + evictable covers it) is made by FORMHP-KVFREE beside the decode: the head waits for it (the seat ask
        # is held, the keeper is told how much); room that cannot exist even with every evictable leaf gone = no_fit, the pass decides as before
        try:
            evictable = int(tree.evictable_size())
        except Exception:  # noqa: BLE001
            evictable = 0
        if avail + evictable >= host_hit + margin:
            b["wait"] = {"rid": rid, "t0": now, "need": host_hit + margin, "free0": avail}
            from flliper.srt import formhp_kvfree as _kfn

            _kfn.need_set(sched, "preload", host_hit + margin)   # Bedarf je Besitzer: the preload's own ask, capped
            _count(b, "space_wait")
            return PENDING
        b["state"][rid] = "no_fit"
        _count(b, "no_fit")
        _trim(b)
        return READY
    # A4 (review 1111): the preload NEVER evicts -- hard-check the KV rows fit the FREE pool before the
    # load (kv_tokens <= avail), so load_back's shortfall eviction never runs in the held round. The room was
    # made by FORMHP-KVFREE (space_wait) or was already free; the quota=None branch is gone (a mamba-only load
    # carries kv_tokens=0 and the same capped quota, never an uncapped eviction).
    if host_hit > avail:
        b["state"][rid] = "no_fit"
        _count(b, "no_fit")
        _trim(b)
        return READY
    # load_back decides its room from the published rank-uniform floor; a held round did not run the pass's publish, so the (solo) host publishes its own
    pub = getattr(sched, "_publish_rank_alone_evict_floor", None)
    if callable(pub):
        pub(avail)
    ok = tree.load_back(node, max(0, quota), req=None)
    if not ok:
        b["state"][rid] = "refused"
        _count(b, "refused")
        _trim(b)
        return READY
    # P1 (review 1111): start_loading returns the PRODUCER id of the load stream. Hand it to the next
    # prefill batch the way WAKE-PRELOAD does (tree._pdflip_preload_producer; wake_preload.consumer_index takes
    # it): without it the batch gets hicache_consumer_index=-1, LayerDoneCounter.wait_until does NOT wait, and a
    # pass that runs before the ack reads UNFILLED KV (silently wrong values). The pass also defers any request
    # whose match crosses this loading node (loading_match below), so no batch reads it unfilled either.
    producer = _start(sched, tree, node, rid)
    b["producer"] = producer                          # P1-D: kept so a PrefillOutOfPages retreat can restore it
    if producer < 0:
        b["state"][rid] = "refused"
        _count(b, "broken")
        _trim(b)
        return READY
    try:
        setattr(tree, _PRELOAD_PRODUCER_ATTR, producer)
    except Exception:  # noqa: BLE001 -- a tree without attributes: the defer (loading_match) still guards the read
        pass
    # the restored pages carry no draft KV (the draft has no HiCache tier): the pass must see this request as draft-cold although its prefix is a
    # device hit by then (phase_flip_draft_bootstrap._prefix_came_through_host reads this mark)
    try:
        head.formhp_preloaded = True
    except Exception:  # noqa: BLE001 -- a slotted double: the mark is an optimisation of acceptance, not of correctness
        pass
    b["flight"] = {"rid": rid, "node_id": node.id, "t0": now, "tokens": host_hit, "mamba": mamba_hit, "node": node}
    _note_load_node(tree, node.id)                  # P1-D: loading_match defers only the preload's own load
    _count(b, "started")
    if b["n"]["started"] <= 8 or b["n"]["started"] % 64 == 0:
        logger.info("%s start rid=%s node=%s host_hit=%d mamba_host_hit=%d free=%d quota=%d (the RUN goes on; the seat ask waits for the ack)",
                    MARK, rid, node.id, host_hit, mamba_hit, avail, quota)
    return PENDING


LOG_EVERY_S = 60.0


def _minute_line(b: Dict[str, Any], now: float) -> None:
    """The boot proof: ONE line per minute while the step is being asked (a waiting queue), with the counts; nothing when nothing waits."""
    t = b.get("last_log")
    if not t:
        b["last_log"] = now
        return
    if now - t < LOG_EVERY_S:
        return
    b["last_log"] = now
    n = b["n"]
    avg = (b.get("ms_sum", 0.0) / n["landed"]) if n["landed"] else 0.0
    logger.info("%s %s load_ms_avg=%.0f load_ms_max=%.0f in_flight=%s (peeks = heads looked at once; started/landed = prefix loads begun / acked beside the decode; "
                "no_hit/no_fit/refused/timeouts/errors = heads handed to the admission pass as before; broken = loads that broke off, their nodes left the tree; held_rounds = rounds the seat ask waited for an ack)",
                MARK, " ".join(f"{k}={v}" for k, v in n.items()), avg, b.get("ms_max", 0.0), "-" if b["flight"] is None else b["flight"]["rid"])


def _clear_wait(sched: Any, b: Dict[str, Any]) -> None:
    b["wait"] = None
    from flliper.srt import formhp_kvfree as _kfn

    _kfn.need_drop(sched, "preload")


def _release_held_lock(tree: Any, b: Dict[str, Any], rid: Any = None) -> None:
    """A2 (review 1111): drop the lock the preload held on a landed node from the ack until admission.
    ``rid`` None = release whatever is held; else only when it belongs to that head. Never raises."""
    hl = b.get("held_lock")
    if hl is None:
        return
    if rid is not None and str(hl.get("rid")) != str(rid):
        return
    try:
        tree.dec_lock_ref(hl["node"], hl["params"])
    except Exception:  # noqa: BLE001 -- a tree that takes no dec: the lock unwinds with the node
        pass
    b["held_lock"] = None


def _trim(b: Dict[str, Any]) -> None:
    # nospace and hold_t0 are per-head like state: bounded the same way (last 256 above 512), else they
    # grow unbounded over a long boot (state alone was bounded before; the other two leaked beside it).
    for key in ("state", "nospace", "hold_t0"):
        st = b.get(key)
        if st is not None and len(st) > 512:
            for k in list(st)[: len(st) - 256]:
                st.pop(k, None)


def forget(sched: Any, rid: str) -> None:
    """The head was admitted (or left), OR victims were displaced for it (B3): its verdict is no longer
    needed. Clears the judged state AND a stale space-wait so the head is re-judged fresh against the room
    the displacement freed (else a old no_fit / no_space marker makes it load the old way and stall decode)."""
    b = sched.__dict__.get("_fp_books")
    if b is not None:
        b["state"].pop(str(rid), None)
        ns = b.get("nospace")
        if ns is not None:
            ns.pop(str(rid), None)          # (c): the head is re-judged fresh -- drop its room verdict too
        ht = b.get("hold_t0")
        if ht is not None:
            ht.pop(str(rid), None)          # (a): drop the hold timer with the head
        w = b.get("wait")
        if w is not None and str(w.get("rid")) == str(rid):
            _clear_wait(sched, b)
        tree = getattr(sched, "tree_cache", None)
        if tree is not None:
            _release_held_lock(tree, b, rid)   # A2: the head was admitted / displaced for -- drop its held lock


def _held_victim(q: Any, waiting_rids: Any, prefilling: Any) -> bool:
    """B3: ``q`` is a pressure-parked victim held for a head that still waits or still prefills (the data
    d_seats.admission_gate reads: DISPLACED_FOR, the waiting set, the chunked head). Such a request is no head."""
    from flliper.srt.pdflip import d_seats as _ds
    if _ds.park_site(q) != _ds.SITE_PRESSURE:
        return False
    hf = getattr(q, _ds.DISPLACED_FOR_ATTR, None)
    if hf is None or str(hf) == str(getattr(q, "rid", "")):
        return False
    return str(hf) in waiting_rids or str(hf) in prefilling


def pick_head(sched: Any) -> Any:
    """B3: the first waiter that is not a held victim (None when every waiter is one / the queue is empty). Nor one whose picture waits for room (``reads_next``): his prefix would be fetched to the card and held there meanwhile."""
    from flliper.srt.formhp_scheduler_hooks import reads_next

    wq = list(getattr(sched, "waiting_queue", None) or ())
    rids = {str(getattr(q, "rid", "")) for q in wq}
    cr = getattr(sched, "chunked_req", None)
    pre = {str(cr.rid)} if cr is not None else set()
    for q in reads_next(sched):
        if not _held_victim(q, rids, pre):
            return q
    return None


def abort(sched: Any, rid: Any, abort_all: bool = False) -> None:
    """A2 (review 1111): an abort EVENT drops the lock held for the aborted head at once (not at the next held
    round): ``abort_all`` or a held rid that starts with ``rid`` (the abort's prefix semantics). Never raises."""
    try:
        b = sched.__dict__.get("_fp_books")
        hl = None if b is None else b.get("held_lock")
        if hl is None:
            return
        if abort_all or (rid is not None and _abort_rid_hit(hl.get("rid"), rid)):
            tree = getattr(sched, "tree_cache", None)
            if tree is not None:
                _release_held_lock(tree, b)
    except Exception:  # noqa: BLE001 -- the next held round's step releases it as before
        pass


def head_loading(sched: Any) -> bool:
    """P1-C (review 1111): True if the preload's in-flight load belongs to the current head (the first
    admissible waiter). The next RUN sets preload_wait from this so it polls the head's load from its FIRST
    round (the seat ask waits for the ack), not only after an event. Never raises."""
    try:
        b = sched.__dict__.get("_fp_books")
        if b is None or b.get("flight") is None:
            return False
        q = pick_head(sched)
        return q is not None and str(getattr(q, "rid", "")) == str(b["flight"].get("rid"))
    except Exception:  # noqa: BLE001
        return False


def producer_under_way(sched: Any) -> int:
    """The producer of the preload's load while that is on its way; -1 = there is none."""
    b = getattr(sched, "__dict__", {}).get("_fp_books")
    return int(b.get("producer", -1)) if b is not None and b.get("flight") is not None else -1


def restore_producer(sched: Any) -> None:
    """P1-D (review 1111): a PrefillOutOfPages retreat took the pass back AFTER consumer_index already
    consumed the preload's producer (wake_preload sets the tree attr to None). The load is still in flight, so
    the NEXT pass's consumer_index (before prepare_for_extend) must see it again -- restore it from the books
    while the head's load stands. Never raises; a no-op when nothing is loading."""
    try:
        producer = producer_under_way(sched)
        if producer < 0:
            return
        tree = getattr(sched, "tree_cache", None)
        if tree is not None:
            setattr(tree, _PRELOAD_PRODUCER_ATTR, producer)
    except Exception:  # noqa: BLE001 -- the defer (loading_match) still guards the read
        pass


def stats_line(sched: Any) -> str:
    b = sched.__dict__.get("_fp_books")
    if b is None:
        return f"{MARK} off=untouched"
    return MARK + " " + " ".join(f"{k}={v}" for k, v in b["n"].items())
