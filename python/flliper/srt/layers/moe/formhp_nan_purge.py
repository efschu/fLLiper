# SPDX-License-Identifier: Apache-2.0
"""formhp-nanpurge-1104 (Fix D): a RESOLVED nan incident also ends the requests that
computed beside the corrupt expert and takes their poisoned tree nodes out of every match.

Why (boot 230bn, 04.11.): incident 1 (pass 20, rid f2e8044d, 320 rows from 299840, NaN from layer 43) was RESOLVED --
six layer-43 experts re-homed from host storage. The request ran on: passes 21-23 (graph replays) carried its non-finite GDN / KV
state, ``K2B CHUNK-PUBLISH rid=f2e8044d pages=5`` put the chunk nodes into the radix tree, the twin 545949f8 matched 300800 tokens
of them, and pass 24 (bs=2) had a non-finite MoE INPUT from layer 44 on -- no expert to find, ``confirmed=0``, HALT. The NaN
response's own docstring (``formhp_nan_response`` step 5) named this gap: "NOT done here: aborting the requests that computed with
the corrupt expert and dropping their device / L2 nodes".

What, per RESOLVED incident (``note_resolved`` from ``formhp_nan_response.tick``; applied by ``scheduler_tick`` from the Form B
host's ``round_tick`` -- the scheduler thread, between two rounds, never inside a forward):

1. POISON DEPTH per request: ``d0(rid)`` = the smallest extend start of every forward of that rid whose nan-guard check hit
   (``forward_batch.extend_prefix_lens_cpu``, taken by reference with the guard's rids). Everything the request computed from d0
   on -- KV pages, GDN states, the chunk nodes it published -- is poisoned; what lies below d0 was computed by earlier, checked
   passes. A hit without an extend start (an eager decode) falls back to the request's prompt end (its outputs are poisoned).
2. MARK: every tree node on the request's token path that holds a position >= d0, and the whole subtree below each such node
   (a descendant extends a poisoned prefix). ``UnifiedTreeNode._nan_poisoned``: ``_match_prefix_helper`` stops in front of a
   marked node like in front of a dead one -- device (L1) and host (L2) matches alike, and so the D twin pass, which re-matches
   from the tree. ``_split_node`` hands the mark to the upper fragment. While marks are in the tree, the two insert funnels
   (``common.maybe_cache_unfinished_req`` / ``release_kv_cache``) SKIP an insert whose token path walks into a mark: a request that
   computes the same span itself would otherwise ADOPT the tree's poisoned rows (insert frees its fresh duplicates); it keeps its
   own rows and inserts normally once the marked nodes are dropped. An insert that meets a mark anyway (a path outside the
   funnels) re-matches through it -- the request's rows stay exactly the tree's -- and the request is aborted (``note_adopted``).
3. ABORT: every poisoned request still alive, and every running request whose locked chain (``req.last_node`` up to the root)
   holds a marked node (it matched the poisoned pages -- the 230bn twin), goes through the scheduler's own ``abort_request``
   (waiting queue: popped; running: ``FINISH_ABORT``; the chunked prefill: the pending chunked abort, upstream's discarding
   release) with ``skip_radix_cache_insert`` set first, so neither the next chunk publish nor the finish inserts another poisoned
   node. The client gets an abort with a 503 and the reason by name (a retry re-prefills from the last clean depth). A waiting
   request that only re-matches is not aborted: its next match stops in front of the marks.
4. DROP: marked nodes are dropped leaf-first with the tree's own eviction primitives (``_ud_drop_unbacked_leaf`` = all components,
   device + host value; ``_evict_host_leaf`` for a host-only leaf) as soon as nothing holds them -- no lock, no host lock, no
   write in flight, no children left. A held node is retried every tick (its holder is being aborted); the marks keep it out of
   every match meanwhile. After ``FLLIPER_FORMHP_NAN_PURGE_MAX_S`` (600 s) a still-held node is given up by name (it stays marked,
   unmatchable; the orderly restart after the resolved incident clears it).
5. L3: from the first nan-guard hit on, the persistent store takes no KV page and no anchor (``formhp_nan_response.note_hit`` closes
   it there, one boundary earlier than the incident's OPEN); a GDN state blob that is not finite is refused by the write-behind's
   state gate anyway (formhp-l3finite-1102), so no poisoned anchor reaches L3, and a KV page beyond the deepest clean anchor is
   never a resume point.
6. NAMES: where the host cache and the disk know a page by its name (the models with an arena), the copy of a dropped node is asked out of the host cache (:func:`_forget`), and until it is
   gone no way leads from the name back into the tree: a read that ends takes nothing of it in (``UnifiedRadixCache.check_prefetch_progress``), nor does whoever computes the same text anew
   take the copy he finds for his own page (``arena_pool._ref_found_complete``). :func:`takes_out` answers both.
   The tree of a model that keeps its conversations' state itself (``state_radix_cache``) knows no components: it is asked by ``cut``, ``drop_leaf`` and ``stood_on``.
7. ABSORB: a later nan-guard hit whose rids contain a request this module aborted (its last launched chunks still run on the
   poisoned state until the abort lands) opens NO new incident -- it is explained (``absorb``, ``FLLIPER_FORMHP_NAN_PURGE_ABSORB_S``
   30 s after the purge). Without it the poisoned request's own next pass would open an ``upstream`` incident and halt the server.

Rank agreement: Form B's radix tree, its L2 and the scheduler live ONLY on the host rank -- the peers (the 3080s) left the
scheduler at the detach (``formhp_detach``: "no scheduler loop, no collective, ever again") and serve expert rows for whatever
batch the host sends. The decision reads this one rank's state; nothing is replicated, so nothing can diverge. A tree with a TP
group (``tp_world_size > 1``, not Form B) refuses the purge by name (a rank-local tree edit would split the replicas).

Price: in the normal path one module-level truth test per round (``pending``), one class-attribute read per node a match / insert
walks. Only after a resolved incident: one walk per poisoned request's path, a subtree walk and the drops, in :data:`ROUNDS` ticks one
after the other, then less and less often (a long conversation's path takes some 7 ms), until done. No device sync.

A step that breaks off would break off again in every tick, and nobody knows then which of the wrong rows are still found and who stands on them: every answer ends and the whole cache is emptied, once (:func:`_failed`).

Switch: ``FLLIPER_FORMHP_NAN_PURGE`` (default ON; 0 = the resolved incident leaves the requests and nodes as before).
"""

from __future__ import annotations

import logging
import os
import time
from http import HTTPStatus
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-NAN-PURGE"

#: purge kinds that do not come from a nan incident (``queue_external``: formhp-xid-door-1111): their abort text names a slot outside the pool, not a corrupt expert
EXTERNAL_KINDS = ("qsa-oob", "sentinel")

_ST: Dict[str, Any] = {"records": [], "purged": {}, "absorbed": 0, "adopted": [], "on_said": False, "refused_said": False,
                       "incidents": 0, "suspect": {}, "names": frozenset(), "past": [], "left": frozenset(), "empty": None, "restart": ""}
#: a node somebody holds is tried in so many ticks one after the other, then less and less often, once in so many seconds at the rarest; so many times the whole cache is tried to be emptied
ROUNDS, AGAIN_S, EMPTIES = 16, 1.0, 3
#: the names of so many records that are through are kept for the reads that began before that
_PAST = 8
#: of these records one page of a node is wrong, and its file lies aside already: the others are right, and whoever asks for the text reads them (formhp_page_again). Or none is: the copy to the card broke off (formhp_preload)
_RIGHT_BUT_ONE = ("page-again", "preload-broken")


def on() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_NAN_PURGE", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _env_f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return float(default)


def absorb_s() -> float:
    return max(0.0, _env_f("FLLIPER_FORMHP_NAN_PURGE_ABSORB_S", 30.0))


def max_s() -> float:
    return max(1.0, _env_f("FLLIPER_FORMHP_NAN_PURGE_MAX_S", 600.0))


def on_line() -> None:
    """ONE line at the NaN response's arm (the live host's cascade driver)."""
    if _ST["on_said"]:
        return
    _ST["on_said"] = True
    if on():
        logger.info("%s ON: a RESOLVED nan incident aborts the requests that computed beside the corrupt expert (and every running "
                    "request that matched their nodes), marks their tree / L2 / GDN nodes from the poison depth on as unmatchable "
                    "and drops them once released; L3 closes at the first hit (absorb %.0f s, give-up %.0f s)", MARK, absorb_s(),
                    max_s())
    else:
        logger.info("%s off (FLLIPER_FORMHP_NAN_PURGE=0): a resolved incident leaves its requests and nodes running", MARK)


def _reset_for_tests() -> None:
    _ST.update(records=[], purged={}, absorbed=0, adopted=[], on_said=False, refused_said=False, incidents=0, gave_up_marks=0,
               suspect={}, names=frozenset(), past=[], left=frozenset(), empty=None, restart="")


def note_suspect(rids: Iterable[str], now: Optional[float] = None) -> None:
    """Review v4 s3: every request of a nan-guard hit is a SUSPECT from the hit on (``formhp_nan_response.note_hit``) -- until its purge
    lands or ``max_s`` passes. A suspect request that finishes (or converts a chunk) before the purge inserts NOTHING into the tree
    (``mem_cache.common._nan_mark_on_path``): its rows are freed, its poisoned KV never becomes matchable."""
    if not on():
        return
    t = time.monotonic() if now is None else float(now)
    for r in rids or ():
        _ST["suspect"][str(r)] = t


def is_suspect(rid: Any, now: Optional[float] = None) -> bool:
    sus = _ST.get("suspect")
    if not sus or rid is None:
        return False
    t = sus.get(str(rid))
    if t is None:
        return False
    if (time.monotonic() if now is None else float(now)) - t > max_s():
        sus.pop(str(rid), None)
        return False
    return True


def pending() -> bool:
    """The ``round_tick`` gate: a resolved incident waits for its purge, or a purge still drops / an adopter waits, or the whole cache is to be emptied."""
    return bool(_ST["records"]) or bool(_ST["adopted"]) or _ST["empty"] is not None


def restart_due() -> str:
    """Why this server has to be started anew: something wrong is in its caches that it could not take out. Nobody finds it, but every text that begins like it is read anew each time. "" = it has not."""
    return str(_ST["restart"])


def wants_restart(why: str) -> None:
    """.. from now on. The first reason stays."""
    _ST["restart"] = _ST["restart"] or str(why)[:300]


# ------------------------------------------------------------------------------------------------ from formhp_nan_response.tick
def collect(inc: Any, hits: Iterable[Tuple]) -> None:
    """Per tick of an open incident: ``inc.rid_start[rid]`` = the smallest extend start of a hit forward of ``rid`` (None = a hit
    of it carried no start). A hit is ``(layer, t, tag, rids, starts)``; ``starts`` aligned with ``rids`` or None."""
    d = getattr(inc, "rid_start", None)
    if d is None:
        d = {}
        try:
            inc.rid_start = d
        except Exception:  # noqa: BLE001
            return
    for h in hits or ():
        rids = h[3] if len(h) > 3 else ()
        starts = h[4] if len(h) > 4 else None
        if starts is not None and len(starts) != len(rids):
            starts = None
        for i, r in enumerate(rids or ()):
            r = str(r)
            s = None
            if starts is not None:
                try:
                    s = int(starts[i])
                except (TypeError, ValueError):
                    s = None
            if r not in d:
                d[r] = s
            elif s is not None and (d[r] is None or s < d[r]):
                d[r] = s


def note_resolved(inc: Any, now: Optional[float] = None) -> None:
    """``formhp_nan_response.tick`` RESOLVED: queue the purge of the incident's requests (applied at the next ``round_tick``)."""
    if not on():
        return
    rids = {str(r) for r in (getattr(inc, "rids", None) or ())}
    _ST["incidents"] += 1
    if not rids:
        logger.warning("%s incident %s resolved with no named request (rids=0): nothing to purge -- the corrupt expert computed "
                       "no checked forward (an audit / sweep find) or the guard is older than formhp-nanlong-1104", MARK,
                       str(getattr(inc, "why", "?"))[:160])
        return
    starts = dict(getattr(inc, "rid_start", None) or {})
    _ST["records"].append({"rids": rids, "start": {r: starts.get(r) for r in rids}, "why": str(getattr(inc, "why", "?")),
                           "kind": str(getattr(inc, "kind", "expert")), "t": time.monotonic() if now is None else float(now),
                           "applied": False, "paths": [], "marked": [], "reqs": [], "n": _ST["incidents"]})


def queue_external(rid_start: Dict[str, Optional[int]], why: str, kind: str, now: Optional[float] = None, reqs: Iterable[Any] = (), done: Optional[Callable[[bool], None]] = None,
                   walk: Optional[Dict[str, Any]] = None) -> int:
    """formhp-xid-door-1111 (N2): a poison that does NOT come from a nan incident -- a request whose req_to_token row holds a slot outside the pool (the allocator's sentinel
    page, a QSA reader's first case). ``rid_start[rid]`` = the first position the request's KV is garbage from (None = its fallback depth). One purge record like a resolved
    incident's: applied at the next ``round_tick`` (this module's ``scheduler_tick``): the request is aborted, its tree path is MARKED from that position (chunked prefill
    inserts its chunks BEFORE the next forward, so the garbage cells may already sit in radix nodes -- every later request with the prefix would be aborted again) and the
    marked nodes are dropped leaf-first as soon as nothing holds them. Returns the number of rids queued. ``reqs`` (v100-1225): the requests themselves -- one that ends with the very pass that condemned it is
    held by nobody at the next ``round_tick``, and its path would not be found. ``done`` (v100-1226): called once, on the scheduler's thread: True = its nodes are out of the tree with every copy, False = some are not and
    will not be. ``walk``: rid -> what its path in the tree is made of, where the request itself may not say it any more (one that is ended may have lost its text)."""
    if not on() or not rid_start:
        return 0
    rids = {str(r) for r in rid_start}
    _ST["incidents"] += 1
    _ST["records"].append({"rids": rids, "start": {str(r): v for r, v in rid_start.items()}, "why": str(why), "kind": str(kind),
                           "t": time.monotonic() if now is None else float(now), "applied": False, "paths": [], "marked": [], "reqs": [],
                           "n": _ST["incidents"], "objs": {str(r.rid): r for r in reqs}, "done": done, "walk": dict(walk or {})})
    return len(rids)


def _tell(rec: Dict[str, Any], gone: bool) -> None:
    fn = rec.pop("done", None)
    if fn is not None:
        fn(gone)


def queue_nodes(tree: Any, nodes: Iterable[Any], why: str, kind: str, now: Optional[float] = None) -> int:
    """(qwen-1226, formhp_page_again) Nodes whose rows were never filled with what they stand for. Marked here and now, subtrees too: the next match stops in front of them. Dropped like every record's from the next ``round_tick`` on, as soon as
    nothing holds them; a running request that stands on one all the same is ended there like a twin. No request is named: the pass that asked for the rows was never launched. -> nodes marked."""
    marked: List[Any] = []
    seen: Set[int] = set()
    n = sum(_mark(node, marked, seen) for node in nodes)
    if not marked:
        return 0
    _ST["incidents"] += 1
    _ST["records"].append({"rids": set(), "start": {}, "why": str(why), "kind": str(kind), "t": time.monotonic() if now is None else float(now), "applied": False, "paths": [], "marked": marked, "reqs": [],
                           "n": _ST["incidents"]})
    _marks_live(tree)
    return n


def _purge_co_batched(hit: Tuple, foreign: List[str], now: float) -> None:
    """Review v5 h1: the requests of an absorbed hit that no purge names yet -> one queued purge record (applied at the next round_tick
    like an incident's) and suspects until it lands."""
    queued = {str(r) for rec in _ST["records"] for r in (rec.get("rids") or ())}
    new = [r for r in foreign if r not in queued]
    note_suspect(foreign, now)
    if not new:
        return
    rids = tuple(str(x) for x in (hit[3] if len(hit) > 3 else ()))
    st = hit[4] if len(hit) > 4 and hit[4] is not None else None
    start = {}
    if st is not None and len(st) == len(rids):
        start = {r: int(v) for r, v in zip(rids, st) if r in new}
    _ST["co_batched"] = int(_ST.get("co_batched", 0)) + len(new)
    _ST["records"].append({"rids": set(new), "start": {r: start.get(r) for r in new},
                           "why": f"co-batched with a purged request in a nan-guard hit (layer {hit[0]})", "kind": "co-batched",
                           "t": float(now), "applied": False, "paths": [], "marked": [], "reqs": [], "n": _ST["incidents"]})
    logger.warning("%s CO-BATCHED %s computed in a pass with purged request(s): queued for abort + marks from their start (suspects "
                   "until it lands; no new incident); co_batched_total=%d", MARK, _short(new), _ST["co_batched"])


def absorb(hits: List[Tuple], now: Optional[float] = None) -> List[Tuple]:
    """Hits explained by a request this module aborted (within ``absorb_s`` of its purge) -- or QUEUED for abort by a resolved incident
    whose purge has not landed yet (formhp-nanlong-1104 v4, 230bu: the L47 hit of the SAME 768-row pass as the resolved
    L46 incident was read one boundary after RESOLVED, before any round_tick applied the purge -> a second incident, confirmed=0, HALT)
    -- open no new incident. -> the others."""
    if not hits or not on() or not (_ST["purged"] or _ST["records"]):
        return hits
    now = time.monotonic() if now is None else now
    win = absorb_s()
    live = {r for r, t in _ST["purged"].items() if now - t <= win}
    live |= {str(r) for rec in _ST["records"] if not rec.get("applied") and now - float(rec.get("t", now)) <= win
             for r in (rec.get("rids") or ())}
    if not live:
        return hits
    keep, gone = [], 0
    for h in hits:
        rids = h[3] if len(h) > 3 else ()
        # review v5 h1 (supersedes the v4 s1 "ALL rids" rule, which brought the 230bu HALT back): a hit carrying at least one purged /
        # queued request is explained by its poisoned state -- swallowed; the hit's OTHER requests (co-batched into the pass that was
        # already launched) get a purge record of their own (abort, marks from their start) and stay suspects: nothing they computed
        # beside the poisoned rows reaches the tree, and no incident without a corrupt expert halts the server
        if rids and any(str(r) in live for r in rids):
            gone += 1
            foreign = [str(r) for r in rids if str(r) not in live]
            if foreign:
                _purge_co_batched(h, foreign, now)
            continue
        keep.append(h)
    if gone:
        _ST["absorbed"] += gone
        n = _ST["absorbed"]
        if n == gone or n % 64 < gone:
            logger.warning("%s ABSORBED %d nan-guard hit(s) of purged request(s) %s (their launched passes still run on the poisoned "
                           "state until the abort lands) -- no new incident; absorbed_total=%d", MARK, gone,
                           ",".join(sorted(r[:8] for r in live))[:120], n)
    return keep


# ------------------------------------------------------------------------------------------------ from the tree (insert)
def note_adopted(tree: Any, req: Any) -> None:
    """``UnifiedRadixCache.cache_unfinished_req``: this request's insert walked into a marked node -- the tree's poisoned rows
    replaced its own fresh ones, the request now computes on them. Aborted at the next tick."""
    try:
        _ST["adopted"].append(req)
        logger.error("%s ADOPTED rid=%s: its chunk insert met a poisoned node (the tree's rows replaced its own) -- aborted at the "
                     "next round", MARK, str(getattr(req, "rid", "?")))
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------------------------------------ helpers
def _live_reqs(sched: Any) -> List[Any]:
    """Every request object the scheduler holds: the chunked prefill, the running and the last batch, a side read's batch, the
    waiting queue (identity-unique, in that order)."""
    out, seen = [], set()

    def add(r):
        if r is not None and id(r) not in seen:
            seen.add(id(r))
            out.append(r)

    add(getattr(sched, "chunked_req", None))
    for b in (getattr(sched, "running_batch", None), getattr(sched, "last_batch", None)):
        for r in (getattr(b, "reqs", None) or ()) if b is not None else ():
            add(r)
    side = getattr(sched, "__dict__", {}).get("_formhp_pdconc_side")
    if side is not None and getattr(side, "batch", None) is not None:
        for r in getattr(side.batch, "reqs", None) or ():
            add(r)
    for r in getattr(sched, "waiting_queue", None) or ():
        add(r)
    return out


def _waiting_ids(sched: Any) -> Set[int]:
    return {id(r) for r in (getattr(sched, "waiting_queue", None) or ())}


def _ids_of(req: Any):
    """The request's token ids as the tree keys hold them (``array('q')``: ``RadixKey.match`` compares like types)."""
    from array import array  # noqa: PLC0415

    ids = getattr(req, "full_untruncated_fill_ids", None)
    if ids is None or len(ids) == 0:
        ids = list(getattr(req, "origin_input_ids", None) or ()) + list(getattr(req, "output_ids", None) or ())
    return ids if isinstance(ids, array) else array("q", [int(x) for x in ids])


def _key_of(tree: Any, req: Any, limit: Optional[int] = None) -> Any:
    from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: PLC0415

    key = RadixKey(token_ids=_ids_of(req), extra_key=getattr(req, "extra_key", None),
                   limit=None if limit is None else max(0, int(limit)))
    key, _ = key.maybe_to_bigram_view(bool(getattr(tree, "is_eagle", False)))
    return key.page_aligned(int(getattr(tree, "page_size", 1) or 1))


def path_nodes(tree: Any, req: Any, limit: Optional[int] = None) -> List[Tuple[Any, int, int]]:
    """The tree nodes on ``req``'s token path (its first ``limit`` tokens), read-only (no split, no touch, no node created):
    ``(node, start, shared_end)`` -- the node's first token depth and how far the request's tokens run inside it."""
    ps = int(getattr(tree, "page_size", 1) or 1)
    key = _key_of(tree, req, limit)
    node, depth, out = tree.root_node, 0, []
    while len(key) > 0:
        child = node.children.get(key.child_key(ps))   # .get: the children dict is a defaultdict (no node may be created)
        if child is None or child.key is None:
            break
        plen = int(child.key.match(key, page_size=ps))
        if plen <= 0:
            break
        out.append((child, depth, depth + plen))
        if plen < len(child.key):
            break
        depth += plen
        key = key[plen:]
        node = child
    return out


def path_meets_mark(tree: Any, req: Any, n_tokens: int) -> bool:
    """``common.py``'s insert funnels (only while ``tree._nan_marks_live``): does the request's insert path -- its first
    ``n_tokens`` -- walk into a marked node? Then that insert is skipped (it would adopt the tree's poisoned rows)."""
    if n_tokens <= 0:
        return False
    return any(getattr(node, "_nan_poisoned", False) for node, _s, _e in path_nodes(tree, req, limit=n_tokens))


def _mark(node: Any, marked: List[Any], seen: Set[int]) -> int:
    """Mark ``node`` and its whole subtree; -> nodes newly marked."""
    n, stack = 0, [node]
    while stack:
        x = stack.pop()
        if id(x) in seen:
            continue
        seen.add(id(x))
        if not getattr(x, "_nan_poisoned", False):
            x._nan_poisoned = True
            n += 1
        marked.append(x)
        stack.extend(list(getattr(x, "children", {}).values()))
    return n


def _attached(tree: Any, n: Any) -> bool:
    p, k = getattr(n, "parent", None), getattr(n, "key", None)
    if p is None or k is None or n is tree.root_node:
        return False
    try:
        return p.children.get(k.child_key(int(getattr(tree, "page_size", 1) or 1))) is n
    except Exception:  # noqa: BLE001
        return False


def _chain_poisoned(tree: Any, node: Any) -> bool:
    k = 0
    while node is not None and node is not tree.root_node and k < 100000:
        if getattr(node, "_nan_poisoned", False):
            return True
        node, k = getattr(node, "parent", None), k + 1
    return False


def _blocked(tree: Any, n: Any) -> str:
    if n is tree.root_node:
        return "root"
    if getattr(n, "children", None):
        return "children"
    cds = getattr(n, "component_data", ()) or ()
    if any(int(getattr(cd, "lock_ref", 0) or 0) > 0 for cd in (*cds, n)):   # (a node without components has its lock itself)
        return "locked"
    if any(int(getattr(cd, "host_lock_ref", 0) or 0) > 0 for cd in cds):
        return "host_locked"
    if getattr(n, "write_through_pending_id", None) is not None or getattr(n, "id", None) in (
            getattr(tree, "ongoing_write_through", None) or {}):
        return "write_pending"
    return ""


def drop(tree: Any, marked: List[Any]) -> Tuple[int, int, Dict[str, int]]:
    """Drop every releasable marked node, leaf-first, with the tree's own eviction primitives (device + host value of every
    component). -> (dropped, still attached, blocked reasons)."""
    tracker, leaf = {ct: 0 for ct in getattr(tree, "tree_components", ())}, getattr(tree, "drop_leaf", None)
    alive = [n for n in marked if _attached(tree, n)]
    dropped, why = 0, {}
    progress = True
    while progress and alive:
        progress, why = False, {}
        for n in list(alive):
            if not _attached(tree, n):          # a cascade above took it (``_iteratively_delete_tombstone_leaf``)
                alive.remove(n)
                continue
            b = _blocked(tree, n)
            if b:
                why[b] = why.get(b, 0) + 1
                continue
            if leaf is not None:
                leaf(n)
            elif bool(getattr(n, "evicted", False)) and bool(getattr(n, "backuped", False)):
                tree._evict_host_leaf(n, tracker)
            else:
                tree._ud_drop_unbacked_leaf(n, tracker)
            alive.remove(n)
            dropped += 1
            progress = True
    alive = [n for n in alive if _attached(tree, n)]
    return dropped, len(alive), why


def _forgets(tree: Any) -> Any:
    """What takes pages out of the host cache by their names; None: this server has none that goes by names, and nothing stays behind a dropped node."""
    ask = getattr(getattr(getattr(tree, "cache_controller", None), "storage_backend", None), "forget_pages", None)
    return ask if callable(ask) else None


def _text_pages(tree: Any, req: Any, d0: int) -> List[str]:
    """The names of its text's pages from the one with position ``d0`` on, also of those whose node the tree has let go of before."""
    from flliper.srt.mem_cache.utils import get_hash_str  # noqa: PLC0415

    ps, key = int(getattr(tree, "page_size", 1) or 1), _key_of(tree, req)
    return list(get_hash_str(key, None, page_size=ps))[max(0, int(d0)) // ps:] if len(key) else []


def _owes(rec: Dict[str, Any], names: Iterable[str]) -> None:
    """These pages are to leave the host cache for this record."""
    names = dict.fromkeys(names if str(rec.get("kind")) not in _RIGHT_BUT_ONE else ())
    rec.setdefault("pages", {}).update(names)
    rec.setdefault("names", set()).update(names)


def _gather(tree: Any, rec: Dict[str, Any]) -> None:
    """The pages of every marked node that is out of the tree by now, dropped here or evicted in between: :func:`_forget` asks for each until its copy in the host cache is gone."""
    out = rec.setdefault("out", {})
    for n in rec["marked"]:
        if id(n) not in out and not _attached(tree, n):
            out[id(n)] = n
            _owes(rec, getattr(n, "hash_value", None) or ())


def _forget(tree: Any, rec: Dict[str, Any]) -> int:
    """A node gives its copy in the host cache one reference back and no more: the page stays there under its name, the next look for this text finds it, the disk's writer takes it along
    (``HiCacheFile.forget_pages``). -> pages somebody still holds there: asked for again at the next tick."""
    pages, ask = rec.get("pages"), _forgets(tree)
    if not pages:
        return 0
    draft = getattr(tree.cache_controller, "_draft_component_name", None) if ask is not None else None
    left = ask(list(pages), draft() if callable(draft) else None) if ask is not None else ()
    rec["forgotten"] = int(rec.get("forgotten", 0)) + len(pages) - len(left)
    rec["pages"] = dict.fromkeys(left)
    return len(left)


def _names(tree: Any, over: Optional[Dict[str, Any]] = None, left: bool = False) -> None:
    """What :func:`takes_out` answers from, made anew: it is asked on other threads, too. ``over``: this record is closed; ``left``: something of it stays."""
    if _forgets(tree) is None:
        return
    for rec in _ST["records"] + ([over] if over is not None else []):
        rec.setdefault("names", set()).update(*(getattr(n, "hash_value", None) or () for n in rec["marked"] if str(rec.get("kind")) not in _RIGHT_BUT_ONE))
    if over is not None:
        _ST["past"] = _ST["past"][-(_PAST - 1):] + [(time.monotonic(), frozenset(over["names"]))]
        if left:
            _ST["left"] |= over["names"]
    _ST["names"] = _ST["left"].union(*(rec["names"] for rec in _ST["records"]))


def takes_out(names: Sequence[str], began: Optional[float] = None) -> bool:
    """Does a record take out one of these pages of the host cache or the disk? Whoever finds such a page by its name leaves it alone: what lies there is wrong. ``began`` (``time.monotonic``): when a read began that ends now;
    a record that was closed since then counts, too, for the read may have its bytes from before."""
    sets = [x for x in (_ST["names"], *(n for t, n in _ST["past"] if began is not None and began < t)) if x]
    return bool(sets) and any(n in x for x in sets for n in names)


def _abort(sched: Any, req: Any, why: str, mark: str = MARK) -> bool:
    """The scheduler's own abort path, insert switched off first. -> True when the request was handed to it."""
    from flliper.srt.managers.io_struct import AbortReq  # noqa: PLC0415
    from flliper.srt.managers.schedule_batch import FINISH_ABORT  # noqa: PLC0415

    if req is None or (callable(getattr(req, "finished", None)) and req.finished()):
        return False
    msg = f"{mark}: {why}"[:300]
    try:
        req.skip_radix_cache_insert = True
        _ST["suspect"].pop(str(req.rid), None)   # review v5 SOLL: its insert is switched off by the abort itself now
    except Exception:  # noqa: BLE001
        pass
    sched.abort_request(AbortReq(rid=str(req.rid), finished_reason={"type": "abort", "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                                                                   "message": msg}))
    tf = getattr(req, "to_finish", None)
    if isinstance(tf, FINISH_ABORT) and (tf.message or "Aborted") == "Aborted":
        req.to_finish = FINISH_ABORT(msg, HTTPStatus.SERVICE_UNAVAILABLE)
    return True


def _short(rids: Iterable[str]) -> str:
    r = sorted({str(x) for x in rids})
    return ",".join(x[:8] for x in r[:6]) + (f",+{len(r) - 6}" if len(r) > 6 else "") if r else "-"


# ------------------------------------------------------------------------------------------------ the scheduler side
def scheduler_tick(sched: Any, now: Optional[float] = None) -> None:
    """``formhp_scheduler_hooks.round_tick`` (Form B host, scheduler thread, between rounds) while ``pending()``."""
    now = time.monotonic() if now is None else now
    tree = getattr(sched, "tree_cache", None)
    if tree is None or getattr(tree, "root_node", None) is None:
        return
    if int(getattr(tree, "tp_world_size", 1) or 1) > 1:
        if not _ST["refused_said"]:
            _ST["refused_said"] = True
            logger.error("%s refused: the tree has a TP group (tp_world_size=%s) -- a rank-local purge would split the replicas; "
                         "only the Form B host's own tree is purged", MARK, getattr(tree, "tp_world_size", "?"))
            wants_restart("nobody takes anything out of the caches of a group of ranks: what was computed wrong is still found")
        for rec in _ST["records"]:
            _tell(rec, False)
        _ST["records"].clear()
        _ST["adopted"].clear()
        return
    if _ST["empty"] is not None:
        if _ST["records"] or _ST["adopted"]:
            _none_is_found(sched, tree)                                     # (something wrong once more: what has come in since goes the same way)
        _empties(sched, tree)
        return
    try:
        if _ST["adopted"]:
            adopted, _ST["adopted"] = list({id(r): r for r in _ST["adopted"]}.values()), []
            for r in adopted:
                if _abort(sched, r, "its chunk insert adopted a poisoned tree node of a resolved nan incident"):
                    _ST["purged"][str(r.rid)] = now
        for rec in list(_ST["records"]):
            if not rec["applied"]:
                _apply(sched, tree, rec, now)
            elif now >= rec.get("again", 0.0):
                _maintain(sched, tree, rec, now)
        _marks_live(tree)
    except Exception as exc:  # noqa: BLE001 -- not tried again
        _failed(sched, tree, exc)


def _failed(sched: Any, tree: Any, exc: BaseException) -> None:
    """A step broke off. Nobody knows which of the wrong rows are still found, nor who stands on them: from here on nothing that is in the tree is found by anybody, every answer ends (whoever asks again is read anew), and the
    whole cache is emptied as soon as the last one has left. The disk stays closed until the next start (``done``). Where a host cache knows its pages by their names (Qwen's) emptying the tree does not empty that, and would
    write into it what is not there yet, marks and all: it is left as it is, and nobody takes one of these pages by its name."""
    named = _forgets(tree) is not None
    logger.error("%s FAILED, and is not tried again: %s: %s -- nobody knows what is left of the wrong rows, so every answer is ended, nothing that is in the cache now is found by anybody, and %s", MARK, type(exc).__name__,
                 str(exc)[:200], "it stays like that: RESTART THE SERVER, every prompt that begins like an older one is read anew until then" if named else "the WHOLE CACHE is emptied as soon as the last one has left", exc_info=exc)
    if named:
        wants_restart(f"{type(exc).__name__}: {str(exc)[:200]}")
        try:
            _ST["left"] = _ST["left"].union(*(rec.get("names") or () for rec in _ST["records"]), *(getattr(n, "hash_value", None) or () for n in _all_nodes(tree)))
        except Exception as more:  # noqa: BLE001 -- the marks and the closed disk stay
            logger.error("%s the names of its pages: %s: %s", MARK, type(more).__name__, str(more)[:200])
    _none_is_found(sched, tree)
    if named:
        _stays(tree)
        _names(tree)
        return
    _ST["empty"] = {"tries": 0}
    _empties(sched, tree)


def _all_nodes(tree: Any) -> List[Any]:
    out, stack = [], list(tree.root_node.children.values())
    while stack:
        out.append(stack.pop())
        stack.extend(out[-1].children.values())
    return out


def _none_is_found(sched: Any, tree: Any) -> None:
    """Nothing that is in the tree now is found any more, whoever runs or waits ends, and the disk stays closed."""
    for node in list(tree.root_node.children.values()):                     # (every way into the tree begins with one of them)
        node._nan_poisoned = True
    tree._nan_marks_live = max(1, len(tree.root_node.children))
    records, _ST["records"], _ST["adopted"] = _ST["records"], [], []
    left: List[Tuple[Callable[..., Any], Tuple[Any, ...]]] = [(_abort, (sched, r, "the server found an answer computed wrong and could not take it out of its cache alone; please ask again")) for r in _live_reqs(sched)]
    for fn, args in left + [(_tell, (rec, False)) for rec in records]:
        try:
            fn(*args)
        except Exception as more:  # noqa: BLE001 -- the others all the same
            logger.error("%s behind that: %s: %s", MARK, type(more).__name__, str(more)[:200])


def _stays(tree: Any) -> None:
    """What is marked stays in the tree until the next start: the count that has everybody ask for marks never falls to nothing again (:func:`_marks_live`)."""
    _ST["gave_up_marks"] = int(_ST.get("gave_up_marks", 0)) + max(1, len(tree.root_node.children))


def _empties(sched: Any, tree: Any) -> None:
    """The first moment nobody computes or waits: the cache is emptied as by /flush_cache."""
    if not sched.is_fully_idle():
        return
    e, why = _ST["empty"], "the scheduler refused"
    e["tries"] += 1
    try:
        done = sched.flush_cache()
    except Exception as exc:  # noqa: BLE001 -- some more times, then it is said
        done, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    if done:
        _ST.update(empty=None, gave_up_marks=0)
        tree._nan_marks_live = 0
        logger.error("%s the whole cache is empty: the server goes on as behind a start", MARK)
    elif e["tries"] >= EMPTIES:
        _ST["empty"] = None
        wants_restart(f"the cache could not be emptied: {why}")
        _stays(tree)
        logger.error("%s THE CACHE COULD NOT BE EMPTIED in %d tries (%s): what is in it stays there and nobody finds it, and a text that begins like it is read anew each time. RESTART THE SERVER", MARK, e["tries"], why)


def _marks_live(tree: Any) -> None:
    """``tree._nan_marks_live`` = the marked nodes still attached (every record's), the gate of common.py's insert check. A record
    given up leaves its count (its marks stay in the tree until the restart)."""
    n = sum(1 for rec in _ST["records"] for x in rec["marked"] if _attached(tree, x))
    n += int(_ST.get("gave_up_marks", 0))
    try:
        tree._nan_marks_live = int(n)
    except Exception:  # noqa: BLE001
        pass
    _names(tree)


def _remark(tree: Any, rec: Dict[str, Any]) -> int:
    """(Re-)walk every poisoned request's path and mark from its d0 on, then mark the subtrees of every marked node (a node a
    late insert hung below one). -> nodes newly marked."""
    seen: Set[int] = set()
    marked: List[Any] = []
    new, cut = 0, getattr(tree, "cut", None)
    tree._nan_marks_live = int(getattr(tree, "_nan_marks_live", 0) or 0) or 1      # (from the first mark on; :func:`_marks_live` counts them)
    for req, d0 in rec["paths"]:
        for node, start, shared_end in path_nodes(tree, req):
            if shared_end > d0:
                if start < d0 and cut is not None and not getattr(node, "_nan_poisoned", False):
                    cut(node, d0 - start)                                   # (what was right in front of it stays)
                new += _mark(node, marked, seen)
    for n in list(rec["marked"]):
        if _attached(tree, n) or id(n) in seen:
            new += _mark(n, marked, seen)
    rec["marked"] = marked
    return new


def _fallback_depth(req: Any) -> Tuple[int, str]:
    """Review nanpurge v3 SOLL: the poison depth of a request whose hit carried no extend start. Before: its prompt end -- a chunk of a
    chunked prefill inserted below the prompt end between the pass and the purge stayed matchable. Now: its COMMITTED length at the
    purge (the first round boundary after the hit was read) minus its last pass's extend (that pass may be the hit one), never above
    the prompt end; the prompt end only when the request names no committed length. -> (depth, why)."""
    pe = len(getattr(req, "origin_input_ids", None) or ())
    committed = getattr(req, "kv_committed_len", None)
    if committed is None:
        pi = getattr(req, "prefix_indices", None)
        committed = len(pi) if pi is not None else None
    try:
        committed = int(committed) if committed is not None else None
    except (TypeError, ValueError):
        committed = None
    if committed is None:
        return pe, "prompt_end"
    ran = req.extend_range                                          # (None: it was in no pass since it was last taken back)
    last = 0 if ran is None else int(ran.length)
    return max(0, min(pe, committed - last)), "committed-last_extend"


def _apply(sched: Any, tree: Any, rec: Dict[str, Any], now: float) -> None:
    rec["applied"] = True
    live = _live_reqs(sched)
    by_rid = {str(getattr(r, "rid", "")): r for r in live}
    waiting = _waiting_ids(sched)
    unresolved, depths, lost_healthy = [], [], 0
    for rid in sorted(rec["rids"]):
        req = by_rid.get(rid) or (rec.get("objs") or {}).get(rid)
        if req is None:
            unresolved.append(rid)
            continue
        d0 = rec["start"].get(rid)
        why_d0 = "hit"
        if d0 is None:   # a hit without an extend start (an eager decode / a batch without prefix lens)
            d0, why_d0 = _fallback_depth(req)
        walk = (rec.get("walk") or {}).get(rid, req)
        rec["paths"].append((walk, int(d0)))
        if _forgets(tree) is not None:
            _owes(rec, _text_pages(tree, walk, int(d0)))
        rec["reqs"].append(req)
        depths.append(f"{rid[:8]}@{int(d0)}({why_d0})")
    _remark(tree, rec)
    marked = rec["marked"]
    marked_ids = {id(n) for n in marked}
    tokens = 0
    for n in marked:
        tokens += len(n.key) if getattr(n, "key", None) is not None else 0
    for req, d0 in rec["paths"]:
        for node, start, _e in path_nodes(tree, req):
            if id(node) in marked_ids and start < d0:
                lost_healthy += d0 - start     # the node holding d0 starts below it: its clean head goes too
    # consumers: a running request whose locked chain holds a marked node matched the poisoned pages (the 230bn twin). So did one that waits in the middle of its answer: the first part of that is out
    consumers, rematch, stood_on = [], 0, getattr(tree, "stood_on", lambda _r: None)
    for r in live:
        rid = str(getattr(r, "rid", ""))
        if rid in rec["rids"] or (callable(getattr(r, "finished", None)) and r.finished()):
            continue
        half = _chain_poisoned(tree, stood_on(r))
        if not half and not _chain_poisoned(tree, getattr(r, "last_node", None)):
            continue
        if id(r) in waiting and not half:
            rematch += 1          # it re-matches at admission and stops in front of the marks
        else:
            consumers.append(r)
    aborted = []
    if str(rec.get("kind")) in EXTERNAL_KINDS:
        # formhp-xid-door-1111 (P1): a poison that is NOT a nan incident -- the request's req_to_token row held a slot outside the pool; its KV from the poison depth on is not
        # valid (it is not "not finite", and no expert is corrupt): the client's reason says what happened
        req_msg = (f"a slot outside the pool sat in its req_to_token row ({rec['why'][:140]}); its KV from the poison depth on is not valid -- "
                   f"retry re-prefills from the last clean depth")
        twin_msg = "matched tree nodes that held a slot outside the pool -- retry re-prefills from the last clean depth"
    elif str(rec.get("kind")) == "wrong-read":     # v100-1225 (formhp_answer_guard): ended there already, with its reason
        req_msg = f"the answer was ended: {rec['why'][:200]}; please ask again"
        twin_msg = f"the answer was ended: it goes on from a text of which {rec['why'][:160]}; please ask again"
    elif str(rec.get("kind")) in _RIGHT_BUT_ONE:     # qwen-1226 (formhp_page_again): no request is named; one that stands on such a page all the same is ended
        req_msg = twin_msg = f"the answer was ended: {rec['why'][:200]}; please ask again"
    else:
        req_msg = (f"computed beside a corrupt expert ({rec['why'][:120]}); its KV / GDN state from the poison depth on "
                   f"is not finite -- retry re-prefills from the last clean depth")
        twin_msg = "matched tree nodes a resolved nan incident poisoned -- retry re-prefills from the last clean depth"
    for req in rec["reqs"]:
        if _abort(sched, req, req_msg):
            aborted.append(str(req.rid))
    for r in consumers:
        if _abort(sched, r, twin_msg):
            aborted.append(str(r.rid))
    for rid in list(rec["rids"]) + aborted:
        _ST["purged"][str(rid)] = now
    rec["reqs"] += consumers
    dropped, left, why = drop(tree, marked)
    rec["dropped"] = dropped
    _gather(tree, rec)
    pages = _forget(tree, rec)
    logger.error("%s incident=%d %s kind=%s: purged rids=%s aborted=%d consumers_aborted(twins)=%d waiting_rematch=%d "
                 "unresolved=%s nodes=%d tokens=%d depth=[%s] healthy_tokens_lost=%d dropped=%d held=%d %s -- the marked nodes "
                 "never match again (L1/L2/twin); held ones drop when released%s",
                 MARK, rec["n"], rec["why"][:120], rec["kind"], _short(rec["rids"]), len(aborted), len(consumers), rematch,
                 _short(unresolved), len(marked), tokens, ",".join(depths)[:400], lost_healthy, dropped, left,
                 ("held_by=" + ",".join(f"{k}:{v}" for k, v in sorted(why.items()))) if why else "",
                 "" if str(rec.get("kind")) in _RIGHT_BUT_ONE else "; L3 closed since the first hit")
    if unresolved:
        logger.error("%s incident=%d: %d poisoned rid(s) %s are no longer held by the scheduler (finished before the purge) -- their "
                     "nodes cannot be located; a later hit on them opens an upstream incident", MARK, rec["n"], len(unresolved),
                     _short(unresolved))
    _done_check(tree, rec, now, left, pages)


def _maintain(sched: Any, tree: Any, rec: Dict[str, Any], now: float) -> None:
    _gather(tree, rec)
    new = _remark(tree, rec)
    dropped, left, why = drop(tree, rec["marked"])
    _gather(tree, rec)
    pages = _forget(tree, rec)
    rec["dropped"] = int(rec.get("dropped", 0)) + dropped
    if new:
        logger.warning("%s incident=%d: %d node(s) newly marked (a late insert below / on the poisoned path)", MARK, rec["n"], new)
    rec["why_held"] = {**why, **({"host_pages": pages} if pages else {})}
    rec["tries"] = n = int(rec.get("tries", 0)) + 1
    rec["again"] = now + min(AGAIN_S, 0.001 * 2 ** min(n - ROUNDS, 16)) if n >= ROUNDS else 0.0
    _done_check(tree, rec, now, left, pages)


def _done_check(tree: Any, rec: Dict[str, Any], now: float, left: int, pages: int = 0) -> None:
    alive = [r for r in rec["reqs"] if not (callable(getattr(r, "finished", None)) and r.finished())
             and getattr(r, "req_pool_idx", None) is not None]
    if left == 0 and pages == 0 and not alive:
        logger.error("%s incident=%d DONE after %.1f s: %d node(s) dropped, %d page(s) asked out of the host cache, every poisoned request released", MARK, rec["n"],
                     now - rec["t"], int(rec.get("dropped", 0)), int(rec.get("forgotten", 0)))
        _ST["records"].remove(rec)
        _names(tree, over=rec)
        for r in rec.get("rids") or ():   # review v5 SOLL: the record is done -- its requests are no suspects any more
            _ST["suspect"].pop(str(r), None)
        _tell(rec, True)
        return
    if now - rec["t"] >= max_s():
        _ST["gave_up_marks"] = int(_ST.get("gave_up_marks", 0)) + int(left)
        if left or pages:
            wants_restart(f"{left} node(s) and {pages} page(s) of what was computed wrong were still held after {now - rec['t']:.0f} s")
        logger.error("%s incident=%d GAVE-UP after %.0f s: %d marked node(s) still held (%s), %d request(s) not released -- they stay "
                     "marked (no match reaches them); the orderly restart after the resolved incident clears them", MARK, rec["n"],
                     now - rec["t"], left, ",".join(f"{k}:{v}" for k, v in sorted((rec.get("why_held") or {}).items())) or "-",
                     len(alive))
        _ST["records"].remove(rec)
        _names(tree, over=rec, left=True)
        _tell(rec, False)
