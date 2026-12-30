"""formhp-lockcensus-1111 LOCK-OWNER-CENSUS -- WHO holds the locked KV tokens.

THE FINDING (boot a7f886e52c, desk/formhp-hotfix-1111): the Host-KV-Pool reads #full token
1.9-2.0M of 2.097M with only 6-8 running requests (KVPLATZ raw_used 440-540k), evictable
stays at 33-57k, 18-22 requests wait, NO_TOKEN x489, loadback_no_room x232. The other ~1.4M
tokens sit in nodes with ``lock_ref > 0`` -- and nothing in the boot said WHO holds them.

This module walks the tree once (the same ``tree._collect_all_nodes()`` walk the
EVICT-FRONTIER-CENSUS uses, mem_cache/evict_frontier_census.py -- that census counts only the
``lock_ref == 0`` side and skips locked nodes at its line ~341; this one is the OTHER half:
the locked side, split by owner). One line per at-most-30 s, named ``LOCK-OWNER-CENSUS``,
on the scheduler thread beside KVFREE (``Scheduler._formhp_run_full_pass``), Form B solo host
only. Every locked node (device value present, BASE component ``lock_ref > 0``) gets EXACTLY
ONE owner class, first match of the priority list; a node matching several sets moves the
``multi`` counter. Classes (priority order): chunked / running (the path of ``req.last_node``
up to the root -- the FULL lock walks exactly that chain, full_component.acquire_component_lock),
waiting_held, preload_held (the FORMHP-PRELOAD ``held_lock``), write_through, load_back, parked,
session; locked-but-unmatched lands in ``unattributed`` with up to 5 named samples. A node
locked ONLY on an aux component (Mamba etc.) is NOT a locked token -- it is the EVICT-FRONTIER
shape (aux lock blocks the peel while the base count says evictable) and counts separately as
``aux_locked``.

Bounded by construction: one walk per ``EVERY_S`` (30 s, ``time.monotonic``), skipped when the
waiting queue AND the tree are empty, never per round, never on a side thread. The switch is
``FLLIPER_FORMHP_LOCK_OWNER_CENSUS`` (registered in environ.py, Vorgabe AN, read through
``os.environ`` -- the ``FLLIPER_FORMHP_KV_LEAN_EVICT`` precedent). An error ends in ONE named
line per minute (``LOCK-OWNER-CENSUS error=...``); no exception ever leaves this module.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

MARK = "LOCK-OWNER-CENSUS"
ENV = "FLLIPER_FORMHP_LOCK_OWNER_CENSUS"
#: the walk runs at most once per this many seconds (time.monotonic).
EVERY_S = 30.0
#: a named error line at most once per minute.
ERR_EVERY_S = 60.0
#: how many unattributed example nodes the line names.
SAMPLE_MAX = 5
#: the waiting-queue park-site attribute (pdflip/d_seats.SITE_ATTR -- read here directly so
#: the census never pulls the pdflip machinery onto the scheduler thread for an instrument).
PARK_SITE_ATTR = "_pdflip_d_park_site"
PARK_SITES = ("pressure", "flip")
#: a parent-chain walk stops after this many steps even on a malformed tree.
CHAIN_CAP = 4096

#: owner classes in priority order; the FIRST set that holds a node owns it.
_CLASSES = ("chunked", "running", "waiting_held", "preload_held",
            "write_through", "load_back", "parked", "session")


def enabled(env=None) -> bool:
    """Vorgabe AN; ``0`` / ``false`` / ``no`` / ``off`` turns the line off. Read through
    ``os.environ`` exactly like ``evict_frontier_census.enabled`` / ``FLLIPER_FORMHP_KV_LEAN_EVICT``."""
    import os

    e = os.environ if env is None else env
    raw = (e.get(ENV, "") or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _books(sched: Any) -> Dict[str, Any]:
    b = sched.__dict__.get("_loc_books")
    if b is None:
        b = sched.__dict__["_loc_books"] = {"t_last": 0.0, "t_err": 0.0}
    return b


def _base_ct() -> int:
    try:
        from flliper.srt.mem_cache.unified_cache_components.tree_component import (
            BASE_COMPONENT_TYPE,
        )

        return int(BASE_COMPONENT_TYPE)
    except Exception:  # noqa: BLE001 -- FULL is 0 by the enum's own order
        return 0


def _chain_ids(node: Any, root: Any) -> List[int]:
    """The ids of ``node`` and its ancestors up to (exclusive) ``root`` -- the chain a
    ``inc_lock_ref`` on that node actually locks (full_component.acquire_component_lock).
    Stops at a missing parent, at the root, or after CHAIN_CAP steps."""
    out: List[int] = []
    cur = node
    steps = 0
    while cur is not None and cur is not root and steps < CHAIN_CAP:
        out.append(getattr(cur, "id", len(out)))
        cur = getattr(cur, "parent", None)
        steps += 1
    return out


def _req_path_node(req: Any) -> Any:
    """The node a request's own tree lock stands on: ``last_node`` after the admission's
    ``inc_lock_ref`` (schedule_policy._req_inc_lock_ref), else the matched ``best_match_node``."""
    node = getattr(req, "last_node", None)
    if node is None:
        node = getattr(req, "best_match_node", None)
    return node


def _park_holds(req: Any) -> bool:
    site = getattr(req, PARK_SITE_ATTR, None)
    return site in PARK_SITES


def _entry_ids(entries: Any) -> set:
    """Node ids a per-node ongoing dict tracks: its keys are ``node.id`` and every value
    starts with the locked node (``_OngoingWriteThrough`` / ``_OngoingLoadBack``)."""
    ids: set = set()
    try:
        for key, entry in (entries or {}).items():
            ids.add(key if not isinstance(key, tuple) else key[0])
            first = entry[0] if isinstance(entry, tuple) and entry else None
            nid = getattr(first, "id", None)
            if nid is not None:
                ids.add(nid)
    except Exception:  # noqa: BLE001 -- the sets stay what they got
        pass
    return ids


def census(sched: Any) -> Dict[str, Any]:
    """Walk every tree node once; split the locked device tokens by owner class. Returns the
    census dict; raises nothing that the caller must handle (``log_if_due`` frames it)."""
    t0 = time.perf_counter()
    tree = getattr(sched, "tree_cache", None)
    root = getattr(tree, "root_node", None) if tree is not None else None
    nodes = list(tree._collect_all_nodes()) if tree is not None else []
    base_ct = _base_ct()

    # -- owner sets, keyed by node id, priority order of _CLASSES -------------------------
    sets: Dict[str, set] = {c: set() for c in _CLASSES}
    running = getattr(sched, "running_batch", None)
    running_reqs = list(getattr(running, "reqs", None) or ())
    chunked = getattr(sched, "chunked_req", None)
    if chunked is not None:
        sets["chunked"].update(_chain_ids(_req_path_node(chunked), root))
    for req in running_reqs:
        sets["running"].update(_chain_ids(_req_path_node(req), root))

    waiting = list(getattr(sched, "waiting_queue", None) or ())
    parked_reqs = 0
    for req in waiting:
        node = _req_path_node(req)
        if node is None:
            continue
        if _park_holds(req):
            parked_reqs += 1
            sets["parked"].update(_chain_ids(node, root))
        else:
            sets["waiting_held"].update(_chain_ids(node, root))

    # FORMHP-PRELOAD's own head lock (formhp_preload.books -> held_lock = {rid, node, params})
    books = getattr(sched, "__dict__", {})
    fp = books.get("_fp_books") if hasattr(sched, "__dict__") else None
    held = fp.get("held_lock") if isinstance(fp, dict) else None
    if isinstance(held, dict) and held.get("node") is not None:
        sets["preload_held"].update(_chain_ids(held["node"], root))

    wt_ids = _entry_ids(getattr(tree, "ongoing_write_through", None))
    lb_ids = _entry_ids(getattr(tree, "ongoing_load_back", None))
    sets["write_through"] = wt_ids
    sets["load_back"] = lb_ids

    # streaming-session slots: each holding slot keeps its own lock on slot.last_node
    session = getattr(tree, "session", None) if tree is not None else None
    try:
        for slot in (getattr(session, "slots", {}) or {}).values():
            if getattr(slot, "is_holding_kv", False) and getattr(slot, "last_node", None) is not None:
                sets["session"].update(_chain_ids(slot.last_node, root))
    except Exception:  # noqa: BLE001 -- session bookkeeping is optional
        pass

    # -- the walk --------------------------------------------------------------------------
    sums: Dict[str, int] = {c: 0 for c in _CLASSES}
    sums["unattributed"] = 0
    sums["aux_locked"] = 0
    locked_total = 0
    multi = 0
    samples: List[str] = []
    for n in nodes:
        if n is root:
            continue
        cds = getattr(n, "component_data", None) or ()
        cd = cds[base_ct] if len(cds) > base_ct else None
        if cd is None:
            continue
        value = getattr(cd, "value", None)
        toks = len(value) if value is not None else 0
        lock_ref = int(getattr(cd, "lock_ref", 0) or 0)
        if lock_ref > 0 and toks > 0:
            locked_total += toks
            nid = getattr(n, "id", None)
            hits = [c for c in _CLASSES if nid in sets[c]]
            if hits:
                sums[hits[0]] += toks
                if len(hits) > 1:
                    multi += 1
            else:
                sums["unattributed"] += toks
                if len(samples) < SAMPLE_MAX:
                    # depth in edges from the root (the root itself = 0)
                    depth = 1
                    cur = getattr(n, "parent", None)
                    while cur is not None and cur is not root and depth < CHAIN_CAP:
                        depth += 1
                        cur = getattr(cur, "parent", None)
                    leaf = not (getattr(n, "children", None) or {})
                    samples.append(f"{nid}:{lock_ref}:{depth}:{toks}:{1 if leaf else 0}")
        elif lock_ref == 0 and toks > 0:
            # aux-only lock (Mamba anchor/pin): the EVICT-FRONTIER shape -- evictable by the
            # base count, unreachable while the aux lock stands. Named separately.
            if any(int(getattr(c, "lock_ref", 0) or 0) > 0 for c in cds[1:] if c is not cd):
                sums["aux_locked"] += toks

    walk_ms = (time.perf_counter() - t0) * 1000.0

    # -- the pool side of the line ----------------------------------------------------------
    evictable: Optional[int] = None
    protected: Optional[int] = None
    pool_used: Optional[int] = None
    try:
        evictable = int(tree.evictable_size())
    except Exception:  # noqa: BLE001
        pass
    try:
        protected = int(tree.protected_size())
    except Exception:  # noqa: BLE001
        pass
    alloc = getattr(sched, "token_to_kv_pool_allocator", None) or getattr(tree, "token_to_kv_pool_allocator", None)
    try:
        size = int(getattr(alloc, "size", 0) or 0)
        avail = int(alloc.available_size())
        if size > 0:
            pool_used = size - avail - (evictable or 0)
    except Exception:  # noqa: BLE001
        pass

    return {
        "locked_total": locked_total,
        "running": sums["running"], "running_reqs": len(running_reqs),
        "chunked": sums["chunked"],
        "waiting_held": sums["waiting_held"],
        "preload_held": sums["preload_held"],
        "write_through": sums["write_through"], "wt_nodes": len(wt_ids),
        "load_back": sums["load_back"], "lb_nodes": len(lb_ids),
        "parked": sums["parked"], "parked_reqs": parked_reqs,
        "session": sums["session"],
        "aux_locked": sums["aux_locked"],
        "unattributed": sums["unattributed"],
        "samples": samples,
        "multi": multi,
        "reported_evictable": evictable,
        "protected": protected,
        "pool_used": pool_used,
        "walk_ms": walk_ms,
        "nodes": len(nodes),
    }


def format_line(c: Dict[str, Any]) -> str:
    parts = [
        MARK,
        f"locked_total={c['locked_total']}",
        f"running={c['running']}/{c['running_reqs']}",
        f"chunked={c['chunked']}",
        f"waiting_held={c['waiting_held']}",
        f"preload_held={c['preload_held']}",
        f"write_through={c['write_through']}/{c['wt_nodes']}",
        f"load_back={c['load_back']}/{c['lb_nodes']}",
        f"parked={c['parked']}/{c['parked_reqs']}",
        f"session={c['session']}",
        f"aux_locked={c['aux_locked']}",
        f"unattributed={c['unattributed']}",
        "samples=[" + ",".join(c["samples"]) + "]",
        f"multi={c['multi']}",
    ]
    parts.append(f"reported_evictable={c['reported_evictable']}")
    if c["protected"] is not None:
        parts.append(f"protected={c['protected']}")
    parts.append(f"pool_used={c['pool_used']}")
    parts.append(f"walk_ms={c['walk_ms']:.1f}")
    parts.append(f"nodes={c['nodes']}")
    parts.append("(one walk per >=30 s beside KVFREE, Form B solo host; each locked node counts once,"
                 " first matching owner class; aux_locked = base unlocked behind an aux lock)")
    return " ".join(parts)


def log_if_due(sched: Any, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """The throttled call site: one LOCK-OWNER-CENSUS line per EVERY_S, Form B solo host only,
    never with an empty waiting queue AND an empty tree. Returns the census dict it logged, None
    when nothing was logged. Never raises: an error ends in one named line per minute."""
    if getattr(sched, "_formhp_solo", False) is not True or not enabled():
        return None
    tree = getattr(sched, "tree_cache", None)
    wq = getattr(sched, "waiting_queue", None)
    if not (wq or ()):
        root = getattr(tree, "root_node", None) if tree is not None else None
        children = getattr(root, "children", None) if root is not None else None
        if root is None or not (children or {}):
            return None  # empty queue AND empty tree: nothing to name
    b = _books(sched)
    now = time.monotonic() if now is None else float(now)
    if now - b["t_last"] < EVERY_S:
        return None
    b["t_last"] = now
    try:
        c = census(sched)
        logger.info("%s", format_line(c))
        return c
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks a boot
        if now - b["t_err"] >= ERR_EVERY_S:
            b["t_err"] = now
            logger.info("%s error=%s: %s", MARK, type(exc).__name__, exc)
        return None
