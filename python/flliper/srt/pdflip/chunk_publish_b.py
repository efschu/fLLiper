"""K2B-1102: Form B publishes every prefill chunk's KV to L2 while the request still prefills -- time-free for the
scheduler thread, ordered after the chunk's forward, flushed at SIGTERM.

THE METAL (boot 230ac, 312624a6a, ``boot_..._1102_132012`` and the 11:03 boot before it). Form B runs as group D with
``hicache_write_policy=write_back``; the per-chunk publish (xsn346) was gated to group P, so an unfinished request's
chunks stayed device-only until its turn end. The 11:10 SIGTERM hit rid de33d3c0 at ``cache_len=85248`` while L3 held
72000: 13248 computed tokens lost (``S104 L3-FINAL-DRAIN ... written=0``).

REQUIREMENTS (02.11.): saving is a copy that runs physically separate and costs the scheduler
thread (practically) nothing -- < 1 ms per chunk publish, measured with a 40 ms copy in the background; no extra
VRAM (no state slots, pools, caches or reserve rows); every D2H ordered after chunk N's forward; KV only for chunk
nodes (the mamba anchors are strand 1's); turn end and SIGTERM lose no pending copy.

THE FORM (``UnifiedRadixCache._k2b_publish_chunk``, this module, ``HybridCacheController._s108_submit/_s108_issue``):

* Scheduler thread, at the chunk's ``cache_unfinished_req``: a parent walk from ``req.last_node`` to the first
  backed ancestor (the chunk's node, plus any chain node an earlier chunk had to defer), ONE arena claim for all their
  pages (``ArenaMHAHostPool.claim_bulk_noroom``: one C call, no room-making, no W3 spill, no disk), one event per
  forward stream (``cc._load_fence_streams()`` = the scheduler's ``forward_stream`` [+ spill lane], bound by
  ``Scheduler._bind_hicache_load_fence``), then per node the commit every backup does (``cc.write`` under S108's
  ``deferred_issue``, host value, write-through lock). No device value is read, no index moves to the host, no
  stream or event is waited on: ``HybridCacheController.write`` skips its row check under ``deferred_issue`` and
  ``move_hybrid_indices`` runs in the copier.
* The copier thread (S108 ``TurnEndCopier``, 701b32bcf) waits on the write stream for the start event AND these
  order events before the row check and the D2H -- so a copy can never read chunk N's KV rows before N's forward
  wrote them, even though ``cache_unfinished_req(N)`` runs in ``get_next_batch_to_run`` before
  ``process_batch_result(N)`` under the overlap scheduler (strand 1's race; ``start_event`` alone is recorded on the
  scheduler thread's CURRENT stream, not on ``forward_stream``).
* KV only between grid anchors; on the 16k GRID (L3ANCHOR-1102, :func:`chunk_anchor_hook`) the node's donated mamba slot
  rides the same op: ``UnifiedRadixCache._k2b_anchor_claim`` takes the arena slot from FREE room only (no room-making,
  no I/O), the copier's per-layer D2H reads the tree's own donated slot behind the same order events (immutable once
  donated -- the request got a fresh buffer -- so no snapshot slot and no extra VRAM), the write-through pin keeps the
  slot until the ack. No chunk node is tagged ``pdflip_anchor_rid``. The turn end's S108 sweep still backs a chunk
  node's device anchor up by its anchor-only path, exactly as before (unchanged).
* A node the claim cannot place (no free slot) or the mamba pin budget refuses is DEFERRED by name into S108's
  ``_s108_deferred``; it stays un-backed in the request's chain, so the next chunk retries it (claim only) and the
  turn end publishes it with its room rights. Never a spill, never a wait.
  FORMHP-L2-ROOM (``mem_cache/l2_room``): a claim that finds no place makes room once and is made again -- pages whose copy lies on the
  disk give theirs up. Without that a prompt longer than the host RAM saved nothing behind its first 169 000 tokens.
* SIGTERM: ``l3_final_drain`` runs :func:`flush_for_sigterm` BEFORE its L3 passes: join the copier (bounded), then
  complete the arena slots of every chunk op the copier finished but the scheduler's ack drain has not seen
  (``complete_write`` completes only still-pending slots: idempotent with a later ack) -- the L3 drain then finds
  them COMPLETE. An op the copier refused or did not finish is never completed (no unwritten page goes to L3).

``FLLIPER_PDFLIP_PUBLISH_AT_CHUNK=0`` (Notaus) turns the whole chunk publish off, Form B included.
"""
from __future__ import annotations

import logging
import os
import time
import weakref
from collections import deque
from contextlib import contextmanager
from typing import Any, Dict, Mapping, Optional

logger = logging.getLogger(__name__)

LINE = "K2B CHUNK-PUBLISH"
DEFER_LINE = "K2B CHUNK-DEFER"
FLUSH_LINE = "K2B SIGTERM-FLUSH"
#: in-flight chunk ops remembered for the SIGTERM completion (pruned at every chunk once acked)
INFLIGHT_KEEP = 4096
#: share of the S104 bound the copier join may take before the L3 passes run
SIGTERM_JOIN_S = 1.5

_CONTROLLERS: "weakref.WeakSet[Any]" = weakref.WeakSet()
#: trees that publish chunks (the stop anchor walks their requests in prefill)
_TREES: "weakref.WeakSet[Any]" = weakref.WeakSet()
_STATE: Dict[str, Any] = {"registered": False}


def _truthy(v) -> bool:
    return str(v if v is not None else "").strip().lower() in ("1", "true", "yes", "on")


def formb_chunk_form(env: Optional[Mapping[str, str]] = None) -> bool:
    """The K2B form applies: Form B (``FLLIPER_FORMHP``) outside group P, chunk publish not switched off. The 27B flip
    groups keep xsn346 (P) and their flush (D) unchanged."""
    from flliper.srt.pdflip import retain_publish as _rp

    env = os.environ if env is None else env
    if not _rp.publish_at_chunk_on(env):
        return False
    if str(env.get("FLLIPER_PDFLIP_GROUP", "")).strip().upper() == "P":
        return False
    return _truthy(env.get("FLLIPER_FORMHP"))


#: the request's last anchor depth (tokens): its resume anchor / start, then each grid anchor this module issued
ANCHOR_LAST_ATTR = "_k2b_anchor_last"
#: the mark before the hook's tentative grant (what :func:`anchor_revert` gives back)
ANCHOR_PREV_ATTR = "_k2b_anchor_prev"


def chunk_anchor_form(tree: Any, env: Optional[Mapping[str, str]] = None) -> bool:
    """L3ANCHOR-1102 (review 50 e): the chunk anchor and the stop anchor exist only on a Form B host rank -- the K2B
    form (``formb_chunk_form``) with attention TP 1 (``tree.tp_world_size <= 1``: no TP group sharing the mamba blob slot,
    no rank-local claim that splits the ranks' anchors, W65). A TP>1 form never reaches ``chunk_anchor_hook`` /
    ``claim_needs_room``."""
    try:
        if int(getattr(tree, "tp_world_size", 1) or 1) > 1:
            return False
    except (TypeError, ValueError):
        return False
    return formb_chunk_form(env)


def chunk_anchor_hook(tree: Any, node: Any, req: Any) -> bool:
    """L3ANCHOR-1102: does this chunk node carry a mamba ANCHOR -- its GDN state D2H'd per layer into the pinned L2
    arena at exactly this chunk end (the tree's donated slot, read by the copier behind chunk N's forward; no extra
    VRAM slot)? THE 16k GRID (``l3_anchor_policy.grid_due``): the first chunk end >= ``FLLIPER_FORMHP_ANCHOR_SPACING_TOKENS``
    (16384) tokens past the request's last anchor -- its resume anchor / start at first sight, then each anchor issued.
    Between grid anchors a chunk node is KV only (an anchor at every ~3.7k chunk is ~8.5 GB per 275k conversation, review
    29). ``spacing 0`` or ``FLLIPER_FORMHP_CHUNK_ANCHOR=0``: never.

    The answer is TENTATIVE: a True moves the request's last-anchor mark to this depth, so a second due node of the same
    publish is not asked for another anchor; the caller gives it back with :func:`anchor_revert` when no anchor was issued
    (no mamba value / no free arena room / refused) and the next chunk asks again."""
    from flliper.srt.mem_cache import l3_anchor_policy as _ap

    if not _truthy(os.environ.get("FLLIPER_FORMHP_CHUNK_ANCHOR", "1")) or not chunk_anchor_form(tree):
        return False
    spacing = _ap.spacing_tokens()
    if spacing <= 0:
        return False
    depth = int(tree.pdflip_node_depth(node))
    last = getattr(req, ANCHOR_LAST_ATTR, None)
    if last is None:
        last = depth - len(getattr(node, "key", None) or ())
        try:
            setattr(req, ANCHOR_LAST_ATTR, last)
        except Exception:  # noqa: BLE001 - a request that takes no attribute is asked from its start each time
            pass
    if not _ap.grid_due(depth, last, spacing):
        return False
    try:
        setattr(req, ANCHOR_PREV_ATTR, last)
        setattr(req, ANCHOR_LAST_ATTR, depth)
    except Exception:  # noqa: BLE001
        pass
    return True


def anchor_depth(req: Any) -> int:
    return int(getattr(req, ANCHOR_LAST_ATTR, 0) or 0)


def anchor_revert(req: Any, depth: int) -> None:
    """The anchor the hook asked for at ``depth`` was not issued: the request's mark goes back to what it was before
    the grant (only if no later grant moved it on)."""
    try:
        if int(getattr(req, ANCHOR_LAST_ATTR, -1)) == int(depth):
            setattr(req, ANCHOR_LAST_ATTR, getattr(req, ANCHOR_PREV_ATTR, None))
    except Exception:  # noqa: BLE001
        pass


def unsupported(cc: Any, pool: Any) -> str:
    """'' when the K2B form can run on this tree; else why not (named once by the caller)."""
    if cc is None:
        return "no_controller"
    if not hasattr(cc, "_s108_submit"):
        return "no_s108_copier"
    if pool is None or getattr(pool, "arena", None) is None:
        return "arena_unbound"
    # the hybrid controller's host pool is a HostPoolGroup: the claim is forwarded to its KV (anchor) pool, whose
    # pending mask is what the vectorised claim needs (a group answers getattr only for its forward list)
    kv = getattr(getattr(pool, "anchor_entry", None), "host_pool", None) or pool
    if getattr(kv, "_pending_mask", None) is None or not callable(getattr(pool, "claim_bulk_noroom", None)):
        return "no_bulk_claim"
    dpool = getattr(cc, "mem_pool_host_draft", None)
    armed = getattr(cc, "draft_tier_armed", None)
    if dpool is not None and getattr(dpool, "arena_read", False) and callable(armed) and armed("write"):
        return "draft_tier_armed"   # its draft claim rides write_backup's per-node path
    return ""


def _event_factory():
    from flliper.srt.utils import get_device_module

    return get_device_module().Event


def record_order_events(cc: Any) -> tuple:
    """One event per forward stream the scheduler launches on, recorded NOW (asynchronous, no wait): everything
    already queued there -- chunk N's forward -- is ordered before it."""
    streams = ()
    fs = getattr(cc, "_load_fence_streams", None)
    if callable(fs):
        try:
            streams = tuple(fs())
        except Exception:  # noqa: BLE001 - no fence bound: the current stream's start_event is all there is
            streams = ()
    if not streams:
        return ()
    ev_cls = _event_factory()
    out = []
    for s in streams:
        ev = ev_cls()
        ev.record(s)
        out.append(ev)
    return tuple(out)


@contextmanager
def ordered_after(cc: Any, events: tuple):
    """Write ops submitted inside carry ``events``: the copier's write stream waits for them before any D2H."""
    prev = cc.__dict__.get("_k2b_order_events")
    cc._k2b_order_events = tuple(events or ())
    try:
        yield
    finally:
        cc._k2b_order_events = prev


def register_tree(tree: Any) -> None:
    try:
        _TREES.add(tree)
    except TypeError:  # noqa: BLE001 - a scaffold without weakref support
        pass


def note_submitted(cc: Any, done: Any, op: Any) -> None:
    """``_s108_submit`` (scheduler thread): remember a chunk op for the SIGTERM completion."""
    q = cc.__dict__.get("_k2b_inflight")
    if q is None:
        q = cc._k2b_inflight = deque(maxlen=INFLIGHT_KEEP)
    q.append((done, getattr(op, "host_indices", None), tuple(getattr(op, "node_ids", ()) or ())))
    try:
        _CONTROLLERS.add(cc)
    except TypeError:  # noqa: BLE001 - a scaffold without weakref support
        pass
    if not _STATE["registered"]:
        try:
            from flliper.srt.mem_cache import l3_final_drain as _fd

            _fd.register_pre_drain(flush_for_sigterm)
            _STATE["registered"] = True
        except Exception:  # noqa: BLE001 - never the submit
            logger.warning("%s register with S104 raised", FLUSH_LINE, exc_info=True)


def prune(cc: Any, live_ack_ids) -> int:
    """Drop the remembered ops the scheduler's ack drain has seen (copier done, ack id no longer in flight). The
    copier runs its ops in submit order and the ack drain takes them in that order, so this pops from the left only
    (O(dropped), never a scan of the whole list on the scheduler thread)."""
    q = cc.__dict__.get("_k2b_inflight")
    n = 0
    while q:
        done, _rows, ids = q[0]
        if not done.query() or any(i in live_ack_ids for i in ids):
            break
        q.popleft()
        n += 1
    return n


def flush_for_sigterm(deadline: float, *, clock=time.monotonic) -> Dict[str, Any]:
    """S104 pre-drain (its drain thread, the scheduler thread is held in the handler): join every controller's copier
    (bounded), then complete the arena slots of each chunk op the copier FINISHED -- refused or unfinished ops are
    never completed. Returns counters. Never raises."""
    out: Dict[str, Any] = {"ops": 0, "completed_ops": 0, "pages_completed": 0, "unfinished": 0, "refused": 0,
                           "joined": True, "ms": 0.0}
    t0 = clock()
    try:
        for cc in list(_CONTROLLERS):
            q = cc.__dict__.get("_k2b_inflight")
            if not q:
                continue
            cop = cc.__dict__.get("_s108_copier")
            if cop is not None and getattr(cop, "inflight", 0) > 0:
                left = max(0.0, min(deadline - clock(), SIGTERM_JOIN_S))
                out["joined"] = bool(cop.join(left)) and out["joined"]
            pool = getattr(cc, "mem_pool_host", None)
            for done, rows, _ids in list(q):
                out["ops"] += 1
                if not done.query():
                    out["unfinished"] += 1
                    continue
                if getattr(done, "refused", None):
                    out["refused"] += 1
                    continue
                if rows is None or pool is None or not callable(getattr(pool, "complete_write", None)):
                    continue
                try:
                    out["pages_completed"] += int(pool.complete_write(rows) or 0)
                    out["completed_ops"] += 1
                except Exception as exc:  # noqa: BLE001 - the exit must come
                    logger.warning("%s complete_write raised: %r", FLUSH_LINE, exc)
    except BaseException as exc:  # noqa: BLE001
        logger.warning("%s raised: %r", FLUSH_LINE, exc)
    out["stop_anchors"] = {"candidates": 0, "issued": 0, "completed": 0, "no_room": 0, "unfinished": 0, "refused": 0}
    for tree in list(_TREES):   # L3ANCHOR-1102: one anchor at the current chunk end of every request in prefill
        try:
            got = tree._k2b_stop_anchors(deadline, clock=clock)
        except BaseException as exc:  # noqa: BLE001
            logger.warning("%s STOP-ANCHOR raised: %r", FLUSH_LINE, exc)
            continue
        for k, v in got.items():
            out["stop_anchors"][k] = out["stop_anchors"].get(k, 0) + v
    out["ms"] = (clock() - t0) * 1000.0
    try:
        logger.warning("%s stop_anchors=%s", FLUSH_LINE, out["stop_anchors"])
    except BaseException:  # noqa: BLE001
        pass
    try:
        logger.warning("%s ops=%d completed_ops=%d pages_completed=%d unfinished=%d refused=%d joined=%s ms=%.0f "
                       "(SIGTERM: the chunk copies the copier finished are COMPLETE in L2 before the L3 drain)",
                       FLUSH_LINE, out["ops"], out["completed_ops"], out["pages_completed"], out["unfinished"],
                       out["refused"], out["joined"], out["ms"])
    except BaseException:  # noqa: BLE001
        pass
    return out


class Clock:
    """Wall and thread-CPU of the scheduler thread's part of one chunk publish."""

    __slots__ = ("_w0", "_c0")

    def __init__(self) -> None:
        self._w0 = time.perf_counter()
        self._c0 = time.thread_time()

    def read(self):
        return (time.perf_counter() - self._w0) * 1000.0, (time.thread_time() - self._c0) * 1000.0


def format_line(*, rid: str, stats: Mapping[str, Any], n: int) -> str:
    return ("%s rid=%s nodes=%d issued=%d deferred=%d pages=%d anchors=%d anchor_deferred=%d order_events=%d "
            "wall_ms=%.3f cpu_ms=%.3f claim_ms=%.3f "
            "n=%d (scheduler thread: one claim, one event per forward stream, host commits; the KV copy is the S108 "
            "copier's, behind chunk N's forward; anchors = grid chunk nodes whose GDN state rides the same op)" % (
                LINE, rid, int(stats.get("nodes", 0)), int(stats.get("issued", 0)), int(stats.get("deferred", 0)),
                int(stats.get("pages", 0)), int(stats.get("anchors", 0)), int(stats.get("anchor_deferred", 0)),
                int(stats.get("order_events", 0)), float(stats.get("wall_ms", 0.0)),
                float(stats.get("cpu_ms", 0.0)), float(stats.get("claim_ms", 0.0)), n))

