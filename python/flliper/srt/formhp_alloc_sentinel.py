# SPDX-License-Identifier: Apache-2.0
"""formhp-xid-door-1111 (a) + (b): the scheduler side of the allocator's ENTRY door and of the QSA range checks -- a request that holds a slot outside the pool is named and
PURGED (aborted, its radix nodes marked and dropped), never left running.

Two sources, one purge:
  * the SENTINEL page ``num_pages + 1`` (``paged.PagedTokenToKVPoolAllocator.sanitize_pages``: rows at or above ``size``) was handed to a request before the compaction ran
    (``allocator.sentinel_alloc_pending``, set by ``door_poll``);
  * a QSA reader / the indexer refused a slot outside the pool and recorded its FIRST case (``oob_door``: slot, request pool index, position, reader; the monitor hands it over
    through ``oob_door.note_first_for_hook``).
``scheduler_tick`` (called from ``formhp_scheduler_hooks.round_tick``, between two rounds on the scheduler thread, two attribute reads while nothing is pending) finds the requests
and queues ONE purge record per request in ``formhp_nan_purge`` (``queue_external``): its own machinery then (1) aborts the request through the scheduler's own abort (503, by name,
``skip_radix_cache_insert`` first), (2) MARKS its radix path from the first garbage position on -- chunked prefill inserts its chunks BEFORE the next forward, so the garbage
cells may already sit in tree nodes and every later request with the prefix would be aborted again (N2) -- and (3) drops the marked nodes leaf-first once nothing holds them.

Safety of the match (N1): a QSA first case is judged against a pool ROW, and that row can have been given to another request between the kernel's first case and the monitor's read.
Before anything is aborted the row is READ (one named device read, the defect path): ``req_to_token[idx, pos] == slot`` (or the slot found anywhere in the row when the position is
unknown) -- a row that no longer holds the slot is STALE and aborts nobody; a finished / already aborted request is skipped. A tree with a TP group (``tp_world_size > 1``) refuses
by name like ``formhp_nan_purge`` (a rank-local tree edit would split the replicas). The PAGE_SHIFT 0 readers (a rank without a KV stream) are named in the first case's
reader (``... [no KV stream: pool rows]``): there the slot is judged against the pool's own rows.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "ALLOC-DOOR SENTINEL-ALLOC"
QMARK = "QSA-OOB"

#: tests read the lines here (capped)
LINES: List[str] = []
_SAID = {"tp": False}


def _say(level: int, msg: str) -> None:
    LINES.append(msg)
    if len(LINES) > 200:
        del LINES[:100]
    logger.log(level, "%s", msg)


def _live_reqs(sched: Any) -> List[Any]:
    out, seen = [], set()

    def add(r):
        if r is not None and id(r) not in seen:
            seen.add(id(r))
            out.append(r)

    add(getattr(sched, "chunked_req", None))
    for b in (getattr(sched, "running_batch", None), getattr(sched, "last_batch", None)):
        for r in (getattr(b, "reqs", None) or ()) if b is not None else ():
            add(r)
    return out


def _done(req: Any) -> bool:
    """A finished request, or one that already carries a finish reason (an abort in flight): nothing more to abort."""
    try:
        fin = getattr(req, "finished", None)
        if callable(fin) and fin():
            return True
    except Exception:  # noqa: BLE001
        pass
    return getattr(req, "to_finish", None) is not None


def _tp_refused(sched: Any) -> bool:
    """N3: a tree with a TP group refuses the purge by name (the same rule as ``formhp_nan_purge.scheduler_tick``)."""
    tree = getattr(sched, "tree_cache", None)
    try:
        tp = int(getattr(tree, "tp_world_size", 1) or 1)
    except (TypeError, ValueError):
        tp = 1
    if tp > 1:
        if not _SAID["tp"]:
            _SAID["tp"] = True
            _say(logging.ERROR, f"{MARK} / {QMARK} purge refused: the tree has a TP group (tp_world_size={tp}) -- a rank-local abort + tree edit would split the replicas; "
                                f"only the Form B host's own tree is purged. The case stays named in the counter line / the allocator's ERROR line.")
        return True
    return False


def _oob_module() -> Any:
    import sys

    return sys.modules.get("flliper.srt.layers.attention.qsa.oob_door")


def _oob_state() -> Any:
    """The QSA range checks' hand-over dict, only when the module is loaded (no Triton import from a CPU-only caller)."""
    m = _oob_module()
    return getattr(m, "_STATE", None) if m is not None else None


def pending(sched: Any) -> bool:
    """The ONE test of the round tick: a sentinel alloc waits, or a QSA range check named its first case. Two attribute reads while nothing is pending."""
    if getattr(getattr(sched, "token_to_kv_pool_allocator", None), "sentinel_alloc_pending", False):
        return True
    st = _oob_state()
    return bool(st is not None and st.get("first_pending"))


def _row_len(req: Any, width: int) -> int:
    """How much of the req_to_token row to scan: the largest length the request knows, else the whole row (defect path: a wide read is fine)."""
    best = 0
    for name in ("kv_allocated_len", "kv_committed_len"):
        try:
            best = max(best, int(getattr(req, name, 0) or 0))
        except (TypeError, ValueError):
            pass
    return min(width, best) if best > 0 else width


def _row(sched: Any, req: Any):
    pool = getattr(sched, "req_to_token_pool", None)
    r2t = getattr(pool, "req_to_token", None)
    idx = getattr(req, "req_pool_idx", None)
    if r2t is None or idx is None:
        return None
    return r2t[int(idx), : _row_len(req, int(r2t.shape[1]))]


def scan(sched: Any, allocator: Any) -> List[Tuple[Any, int]]:
    """``[(request, first position holding a cell of the sentinel page)]`` over the LIVE, not finished requests (one device read per request: the defect path, named)."""
    lo = (int(allocator.num_pages) + 1) * int(allocator.page_size)
    hi = lo + int(allocator.page_size)
    hits = []
    for r in _live_reqs(sched):
        if _done(r):
            continue
        row = _row(sched, r)
        if row is None:
            continue
        idx = ((row >= lo) & (row < hi)).nonzero().flatten()
        if idx.numel():
            hits.append((r, int(idx[0].item())))
    return hits


def _strange_row(row: Any, page_size: int, num_pages: int, protected: int, free: Any, tree: Any) -> Optional[int]:
    """The first position of a request's row that cannot be its own: out of the pool or not at its place in the page; another page than the position before it in the same page; a page that is on the free list, or
    -- behind what the tree gave the request (``protected``) -- one the tree holds. None = the row is sound. Device reads (the defect path)."""
    import torch

    n = int(row.numel())
    if not n:
        return None
    row = row.to(torch.int64)
    pos = torch.arange(n, device=row.device)
    page = torch.div(row, page_size, rounding_mode="floor")
    bad = (row % page_size != pos % page_size) | (page < 1) | (page > num_pages)
    bad[1:] |= (pos[1:] % page_size != 0) & (page[1:] != page[:-1])
    bad |= torch.isin(page, free)
    bad |= (pos >= -(-int(protected) // page_size) * page_size) & torch.isin(page, tree)
    hit = bad.nonzero().flatten()
    return int(hit[0].item()) if hit.numel() else None


def _refused_order(sched: Any, alloc: Any) -> int:
    """qwen-1224: ``alloc_extend_kernel`` refused an order (its lengths on the card were not the ones the host had counted): the rows of that request still hold what an older conversation left there. Every live
    request's row is held against the free list and the tree; whose is not sound is ended by name, its radix nodes from there on are dropped. -> how many."""
    import torch

    from flliper.srt.mem_cache.allocator.free_trail import tree_rows

    dev = alloc.free_pages.device
    free = torch.cat((alloc.free_pages, alloc.release_pages.to(dev)))
    held = tree_rows(getattr(sched, "tree_cache", None))
    held = torch.empty((0,), dtype=torch.int64, device=dev) if held is None else torch.unique(torch.div(held.to(dev), int(alloc.page_size), rounding_mode="floor"))
    n = 0
    for r in _live_reqs(sched):
        row = None if _done(r) else _row(sched, r)
        pos = None if row is None else _strange_row(row, int(alloc.page_size), int(alloc.num_pages), int(getattr(r, "cache_protected_len", 0) or 0), free, held)
        if pos is None:
            continue
        why = f"ALLOC-DOOR REFUSED: its req_to_token row is not its own from position {pos} on (an order of rows was refused on the card)"
        _say(logging.ERROR, f"{why} rid={getattr(r, 'rid', '?')} -- purged by name (abort + its radix nodes from there on marked and dropped)")
        n += bool(_purge(sched, r, pos, why, "refused-order"))
    if not n:
        _say(logging.ERROR, "ALLOC-DOOR REFUSED: every live request's row is sound -- the order's request is over already, or its rows were given by a later order")
    return n


def verify_first_case(sched: Any, req: Any, case: Dict[str, Any]) -> Optional[int]:
    """N1: does the request's row STILL hold the case's slot? -> the position (the case's, or the first one found), None = stale (the row was given to someone else)."""
    row = _row(sched, req)
    if row is None:
        return None
    pos, slot = int(case.get("pos", -1)), int(case["slot"])
    if 0 <= pos < int(row.shape[0]) and int(row[pos].item()) == slot:
        return pos
    found = (row == slot).nonzero().flatten()
    return int(found[0].item()) if found.numel() else None


def _purge(sched: Any, req: Any, pos: int, why: str, kind: str) -> bool:
    """N2: queue the request into ``formhp_nan_purge`` (abort + mark the tree path from ``pos`` + drop); where that module is off, the plain scheduler abort."""
    from flliper.srt.layers.moe import formhp_nan_purge as _nanp

    if _nanp.queue_external({str(getattr(req, "rid", "?")): int(pos)}, why, kind):
        return True
    return bool(_nanp._abort(sched, req, why))


def _qsa_first_case(sched: Any) -> int:
    """formhp-xid-door-1111 (b) condition B: the FIRST slot a QSA reader / the indexer refused names its request; the request is purged BY NAME instead of decoding on
    without the KV of that position -- after the row was READ and still holds the slot (N1)."""
    st = _oob_state()
    case = st.get("first_pending") if st is not None else None
    if not case:
        return 0
    st["first_pending"] = None
    try:
        _oob_module().rearm()   # the NEXT first case may name itself (a later request is not hidden behind this one)
    except Exception:  # noqa: BLE001
        pass
    head = (f"{QMARK} first case: slot={case['slot']} (slot/64={case['slot'] // 64}) req_pool_idx={case['req']} pos={case['pos']} reader={case['src_name']}")
    if _tp_refused(sched):
        return 0
    cands = [r for r in _live_reqs(sched) if getattr(r, "req_pool_idx", None) is not None and int(r.req_pool_idx) == int(case["req"])]
    if not cands:
        _say(logging.ERROR, f"{head} -- no live request holds that pool row (it ended already): nothing to abort")
        return 0
    n = 0
    for r in cands:
        rid = str(getattr(r, "rid", "?"))
        if _done(r):
            _say(logging.ERROR, f"{head} rid={rid}: already finished / being aborted -- skipped")
            continue
        pos = verify_first_case(sched, r, case)
        if pos is None:
            _say(logging.ERROR, f"{head} rid={rid}: STALE -- its req_to_token row no longer holds the slot (the pool row went to another request since the kernel saw it) -- "
                                f"nothing aborted")
            continue
        _say(logging.ERROR, f"{head} rid={rid}: its req_to_token row holds the slot at position {pos}; the reader refused the lane / the write; the request is purged by name "
                            f"(abort + its radix nodes from position {pos} marked and dropped) -- it would decode on without the KV of that position")
        if _purge(sched, r, pos, f"{QMARK}: a slot outside the pool in its req_to_token row (slot {case['slot']} at position {pos}, reader {case['src_name']})", "qsa-oob"):
            n += 1
    return n


def scheduler_tick(sched: Any) -> int:
    """Name and purge the requests that hold the sentinel page, and the request of a QSA first case. -> the number of requests queued / aborted. Never raises."""
    n_first = 0
    try:
        n_first = _qsa_first_case(sched)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.error("%s first-case purge failed (%s: %s) -- the case is named in the counter line", QMARK, type(exc).__name__, exc)
    try:
        alloc = getattr(sched, "token_to_kv_pool_allocator", None)
        if alloc is None or not getattr(alloc, "sentinel_alloc_pending", False):
            return n_first
        alloc.sentinel_alloc_pending = False
        if _tp_refused(sched):
            return n_first
        if getattr(alloc, "order_refused_pending", False):
            alloc.order_refused_pending = False
            return n_first + _refused_order(sched, alloc)
        hits = scan(sched, alloc)
        if not hits:
            _say(logging.ERROR, f"{MARK}: page {alloc.sentinel_page()} was handed out, but no live request's req_to_token row holds it any more (the request ended "
                                f"or the row is shorter than the scan) -- nothing to abort")
            return n_first
        n = 0
        for r, pos in hits:
            rid = str(getattr(r, "rid", "?"))
            _say(logging.ERROR, f"{MARK} rid={rid}: its req_to_token row holds the sentinel page {alloc.sentinel_page()} at position {pos} (a page id of the wrong unit entered the "
                                f"free list and was replaced at the entry door) -- the request would write and read its KV into nothing; purged by name (abort + its radix "
                                f"nodes from position {pos} marked and dropped)")
            if _purge(sched, r, pos, f"{MARK}: its KV pages held the allocator's sentinel page at position {pos} (a bad page id entered the free list)", "sentinel"):
                n += 1
        return n + n_first
    except Exception as exc:  # noqa: BLE001 -- an instrument; the pending flag is already cleared, the next sentinel alloc sets it again
        logger.error("%s: the purge step failed (%s: %s) -- the sentinel page is named above, no request was purged by this tick", MARK, type(exc).__name__, exc)
        return n_first
