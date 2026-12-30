"""MAMBA-ID-GUARD (formhp-mamba-id-1112): a node's mamba state id is range-checked WHEN IT IS SET, sync-free and lagged, and a resume from a bad id is refused.

hf6s died twice with a page-aligned KV token index where a small id belongs: Xid 13 (append_kernel row 54 849 536 = 857 024 x 64) and
(``MAMBA-COW-WATCH BAD kind=cow which=src node=1393 value=1353536 pool_rows=170 set_via=_match_post_processor<...``, 1 353 536 = 21 149 x 64, then the assert in
``t[:, src]`` of the prefix-resume COW, gpucore, SIGABRT). The id of a mamba node is a DEVICE tensor, so its value is not a host int at the match; the COW witness reads it
only at the copy, one stats line late -- too late for the first assertion.

This guard asks the question at every WRITER of the node's mamba value (``note_set``: commit_insert_component_data x2, the host load-back commit, and the older
hi_mamba tree's three writers): the value is copied ``non_blocking`` into a pinned host slot behind an event (the scheduler never waits; ``event.query`` only) and
the answer is attached to the NODE: ``_mig_host`` (the ints at set time, host) and ``_mig_bad``. A value outside [0, pool_rows) writes ONE line with the value, a kv-loc
label (value % 64 == 0 and value < the KV pool's size), the setter chain, ``data_ptr`` / storage ptr of the tensor -- the writer is named at the SET (H1: wrong when
set); if the set value was fine and the read is bad, the COW witness's ``set_host`` next to ``value`` says so (H2: use-after-free over streams).
Slots are returned by ``poll()`` (the ``mamba_cow_watch`` pattern: a ``_PENDING`` deque, finished entries judged and their slots reused, each entry holding a WEAKREF to its
node and a token that says it is still the node's current set): ``poll`` runs at every ``note_set``, ``node_refused`` and wherever ``mamba_cow_watch.poll`` runs -- never
at the COW of that very node, so a leaf nobody resumes cannot hold a slot. A set dropped because every slot waits for an unfinished copy is named once.
``node_refused(node, value)`` is read by ``finalize_match_result`` right before ``req.mamba_cow_src_index = value``: a node whose set-time answer is BAD (and whose
current value is still that tensor) is refused -- a named defect and the existing ``zero_match_result`` (re-prefill) instead of an assert and a dead process. A set whose
answer has not arrived yet (event not done) is not refused (never waits). ``FLLIPER_MAMBA_ID_GUARD=0``: off (default on)."""
from __future__ import annotations

import collections
import logging
import os
import sys
import threading
import weakref
from typing import Any, Deque, List, Optional

from flliper.srt.mem_cache import home_stream as _home

logger = logging.getLogger(__name__)

RING = 64
CAP = 8
_LOCK = threading.Lock()
_RING: List[dict] = []
_PENDING: Deque[dict] = collections.deque()
_STAT = {"sets": 0, "dropped": 0, "bad": 0, "refused": 0}
_LAST = [None, 0]   # (pool rows, kv size) of the last set with a cache: a writer without a cache handle (the L15 sleep remap) uses it
_DROP_SAID = [False]
_force_async = False   # tests: take the pinned-slot branch on a CPU tensor


def _new_event():
    import torch

    return torch.cuda.Event()


_UNAVAILABLE_SAID = [False]


def _unavailable(where: str, exc: BaseException) -> None:
    """A failing guard is named ONCE (never silent, never raising): the CUDA branch (pinned slot, event) cannot run on every box."""
    if not _UNAVAILABLE_SAID[0]:
        _UNAVAILABLE_SAID[0] = True
        logger.warning("MAMBA-ID-GUARD unavailable (%s: %s: %s): the mamba ids of tree nodes are not range-checked at set time on this process", where,
                       type(exc).__name__, exc)


def enabled() -> bool:
    return str(os.environ.get("FLLIPER_MAMBA_ID_GUARD", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def caller_chain(n: int = 7, skip: int = 2) -> str:
    out: List[str] = []
    try:
        f = sys._getframe(skip)
        while f is not None and len(out) < n:
            if f.f_code is not _home.FRAME:
                out.append(f.f_code.co_name)
            f = f.f_back
    except Exception:  # noqa: BLE001
        pass
    return "<".join(out) or "-"


def pool_rows(cache) -> Optional[int]:
    """Rows of the mamba state pool (ids 0..size; the reader's ``pool_rows``), host ints only."""
    try:
        rtp = cache.req_to_token_pool
        mp = getattr(rtp, "mamba_pool", None)
        if mp is not None and getattr(mp, "size", None) is not None:
            return int(mp.size) + 1
        ma = getattr(rtp, "mamba_allocator", None)
        if ma is not None:
            return int(ma.slot_used.numel())
    except Exception:  # noqa: BLE001
        pass
    return None


def kv_size(cache) -> int:
    try:
        return int(cache.token_to_kv_pool_allocator.size)
    except Exception:  # noqa: BLE001
        return 0


def _slot(dev: str) -> Optional[dict]:
    """A free ring slot (one whose entry was judged); a new one while the ring has room; None when every slot waits for an unfinished copy."""
    import torch

    for s in _RING:
        if s["dev"] == dev and s["free"]:
            return s
    if len(_RING) < RING:
        from flliper.srt.formhp_capture_gate import gated_pin_if

        s = {"dev": dev, "buf": gated_pin_if(dev != "cpu", torch.empty, CAP, dtype=torch.int64, what="mamba_id_guard"), "ev": None, "free": True}
        _RING.append(s)
        return s
    return None


def _judge(site: str, ptr: str, node_id, vals, rows: int, kvs: int, node=None) -> bool:
    ints = [int(v) for v in vals]
    if node is not None:
        node._mig_host = ints
    bad = [v for v in ints if not (0 <= v < int(rows))]
    if not bad:
        return False
    if node is not None:
        node._mig_bad = True
    _STAT["bad"] += 1
    v = bad[0]
    logger.error(
        "MAMBA-ID-GUARD BAD AT SET node=%s value=%d rows=%d kv_loc_shaped=%s (value %% 64 == 0: %s, below the KV size %d: %s) site=%s ptr=%s "
        "(the id the tree stores for this node's recurrent state is outside [0, %d): set wrongly HERE -- H1; a resume from this node is refused)",
        node_id, v, rows, (v % 64 == 0 and 0 < v < kvs) if kvs else "?", v % 64 == 0, kvs, 0 < v < kvs if kvs else "?", site, ptr, rows)
    return True


def poll() -> int:
    """Judge every finished copy (``event.query``, never a wait), free its slot, attach the verdict to the node if it is still alive AND this was its current set.
    Runs at note_set / node_refused / wherever mamba_cow_watch.poll runs. Returns the bad ids found."""
    bad = 0
    try:
        with _LOCK:
            keep: Deque[dict] = collections.deque()
            while _PENDING:
                e = _PENDING.popleft()
                s = e["slot"]
                if s["ev"] is not None and not s["ev"].query():
                    keep.append(e)
                    continue
                vals = s["buf"][: e["n"]].tolist()
                s["free"] = True
                node = e["node"]()
                if node is None or node.__dict__.get("_mig_tok") is not e["tok"]:
                    continue   # the node is gone, or set again since: this answer is for a value nobody reads
                node._mig_pend = False
                if _judge(e["site"], e["ptr"], e["node_id"], vals, e["rows"], e["kvs"], node):
                    bad += 1
            _PENDING.extend(keep)
    except Exception as exc:  # noqa: BLE001
        _unavailable("poll", exc)
    return bad


def _begin(cache, node, value, site: str):
    """The common head of note_set / note_set_int: the node's token, weak value, rows. Returns (rows, kvs) or None."""
    import torch

    node._mig_bad = False
    node._mig_pend = False
    node._mig_host = None
    node._mig_tok = object()
    node._mig_val = None
    rows = pool_rows(cache) if cache is not None else None
    if rows is None:
        rows, kvs = _LAST[0], int(_LAST[1] or 0)
        if rows is None:
            return None
    else:
        kvs = kv_size(cache)
        _LAST[0], _LAST[1] = rows, kvs
    if value is not None and torch.is_tensor(value):
        node._mig_val = weakref.ref(value)
    node._mig_rows, node._mig_kvs = rows, kvs
    node._mig_site = "%s:%s" % (site, caller_chain(7, 3))
    try:
        node._mig_ptr = "%#x/%#x" % (int(value.data_ptr()), int(value.untyped_storage().data_ptr())) if value is not None and torch.is_tensor(value) else "-"
    except Exception:  # noqa: BLE001
        node._mig_ptr = "-"
    return rows, kvs


def note_set(cache, node, value, site: str) -> None:
    """Called at every writer of ``node``'s mamba device value, right after the assignment. Never raises, never syncs."""
    try:
        if not enabled():
            return
        import torch

        if _PENDING:
            poll()
        if value is None or not torch.is_tensor(value) or value.numel() == 0:
            node._mig_tok = None
            node._mig_bad = False
            return
        got = _begin(cache, node, value, site)
        if got is None:
            return
        rows, kvs = got
        _STAT["sets"] += 1
        n = min(int(value.numel()), CAP)
        flat = value.reshape(-1)[:n]
        if flat.device.type == "cpu" and not _force_async:
            _judge(node._mig_site, node._mig_ptr, getattr(node, "id", "?"), flat.to(torch.int64).tolist(), rows, kvs, node)
            return
        node_ref = weakref.ref(node)   # BEFORE a slot is taken: a node that cannot be weak-referenced must not leak one
        with _LOCK:
            s = _slot(str(flat.device))
            if s is None:
                _STAT["dropped"] += 1
                if not _DROP_SAID[0]:
                    _DROP_SAID[0] = True
                    logger.warning("MAMBA-ID-GUARD dropped a set (node=%s site=%s): all %d ring slots wait for unfinished copies -- the id of this node is not range-checked "
                                   "(counted in dropped; the guard recovers when the copies finish)", getattr(node, "id", "?"), node._mig_site, RING)
                return
            s["free"] = False
            with _home.at_home("the note of a node's slot number"):      # behind the tensor's own making, whoever asks
                s["buf"][:n].copy_(flat.to(torch.int64), non_blocking=True)
                ev = _new_event()
                ev.record()
            s["ev"] = ev
            _PENDING.append({"slot": s, "n": n, "node": node_ref, "tok": node._mig_tok, "site": node._mig_site, "ptr": node._mig_ptr,
                             "node_id": getattr(node, "id", "?"), "rows": rows, "kvs": kvs})
            node._mig_pend = True
    except Exception as exc:  # noqa: BLE001 -- an instrument, but a dead one is named once
        _unavailable("note_set", exc)


def note_set_int(cache, node, value, slot_id: int, site: str) -> None:
    """A writer that KNOWS the id as a host int (d_seat_compact.repoint fills the new tensor with ``slot``): judged at once on the host, no copy. Never raises."""
    try:
        if not enabled():
            return
        got = _begin(cache, node, value, site)
        if got is None:
            return
        rows, kvs = got
        _STAT["sets"] += 1
        _judge(node._mig_site, node._mig_ptr, getattr(node, "id", "?"), [int(slot_id)], rows, kvs, node)
    except Exception as exc:  # noqa: BLE001
        _unavailable("note_set_int", exc)


def resolve(node) -> None:
    """Kept for callers that ask about one node: the verdicts arrive through ``poll`` (a finished copy is judged, never waited for)."""
    poll()


def node_refused(node, value) -> bool:
    """True when ``node``'s set-time answer for ``value`` (still the node's current tensor) was out of range. Never waits."""
    try:
        if not enabled():
            return False
        poll()
        if not node.__dict__.get("_mig_bad"):
            return False
        ref = node.__dict__.get("_mig_val")
        return ref is not None and ref() is value
    except Exception as exc:  # noqa: BLE001
        _unavailable("node_refused", exc)
        return False


def own_ids(node, value) -> Optional[List[int]]:
    """qwen-1226: the numbers ``node`` was given with ``value``, as the host noted them when they were set; None = not known (the copy has not landed yet, another tensor than the one that was noted, out of
    range even then). What a node gives back goes by them, not by what stands in the tensor's memory when it is read. Never waits."""
    try:
        if not enabled() or value is None:
            return None
        if _PENDING:
            poll()
        d = node.__dict__
        host, ref = d.get("_mig_host"), d.get("_mig_val")
        if host is None or d.get("_mig_bad") or d.get("_mig_pend") or ref is None or ref() is not value or len(host) != int(value.numel()):
            return None
        return list(host)
    except Exception as exc:  # noqa: BLE001
        _unavailable("own_ids", exc)
        return None


def host_text(node) -> str:
    """The ints the node's mamba value had at set time (for the COW witness line), ``-`` if unknown yet."""
    try:
        poll()
        h = node.__dict__.get("_mig_host")
        return "-" if h is None else ",".join(str(v) for v in h)
    except Exception:  # noqa: BLE001
        return "?"


def note_refusal(node, req, value) -> None:
    _STAT["refused"] += 1
    k = _STAT["refused"]
    if k <= 8 or (k & (k - 1)) == 0:
        logger.error(
            "MAMBA-ID-DEFECT n=%d rid=%s node=%s set_host=%s site=%s: a prefix resume from this node was REFUSED and its id is released from the node (never returned to the "
            "allocator) -- its recurrent-state id was out of range when it was set (MAMBA-ID-GUARD BAD AT SET); the request re-prefills (zero_match_result), the next match "
            "ends at the predecessor anchor instead of the root",
            k, getattr(req, "rid", "?"), getattr(node, "id", "?"), host_text(node), getattr(node, "_mig_site", "-"))
