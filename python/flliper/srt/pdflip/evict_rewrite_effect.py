"""FEATURE-EFFECT evict-rewrite (strand 4, L2/L3 check 1102): how much of the synchronous L2 write at a device
eviction re-copies pages that are ALREADY in L3.

THE QUESTION.
Boot ..._1102_175900, pass 193:
- ``_evict_device_leaf`` -> ``write_backup`` -> ``_backup_paged_copy`` wrote ONE leaf of 5137 pages (4.04 GB) into
  NEW arena slots (``#1427 ARENA-DROP need=5137``: a stem still in the arena needs no room -- ``claim_needs_room`` --
  so all 5137 were gone from L2);
- 7-8 s on the scheduler thread, with no line from any thread.
The mechanism, from the code:
- every load-back ends with ``park_l3.release_loaded_host`` (``#248 LOADED-HOST-RELEASE``): the
  loaded span's host rows go, its arena pages stay COMPLETE but UNREFERENCED;
- clock stage (i) of ``ArenaMHAHostPool._evict_for_claim`` frees exactly such pages first (unreferenced, L3-secured
  -- S109d), so the next L3 fill takes them;
- when that device leaf is evicted, ``backuped`` is False and ``write_backup`` claims fresh slots and copies the
  whole leaf again -- although its pages are in L3.
Only an ``l3_present`` leaf leaves without that copy (``_pdflip_l3_drop`` / ``_pdflip_l3_drop_forma``), and on the R12
Form A form a leaf with a device anchor or children is refused there (S39 queues it for TP0's next broadcast).

THIS MODULE measures the effect hypothesis "save at eviction = 0 ms for pages with L3" WITHOUT changing a decision:
- wraps the eviction's two ``write_backup`` calls;
- per write: pages, pages already in L3 (the L3 owner's in-memory index ``LRUFileEvictor._lru``, a lock-free
  membership read, no stat, no disk I/O; -1 where this rank holds no index), ms, and the leaf's
  ``l3_present`` / device anchor / children flags;
- logs one line per large write (>= 200 ms or >= 256 pages) with the running totals since boot;
- books EVERY measured write into the FEATURE-EFFECT window (``feature_effect``), so one aggregate line per window
  names how often the feature saw a write and its L3 share even when no single write is large (formhp-fewirkung-1108).
``reload`` is n/a here: the skip is not built (it needs a group-uniform tree verdict on Form A). The reload cost of
a skip would be the ``PDFLIP-READ-STAGES l3fill_pages`` of the later hit.
Switch ``FLLIPER_PDFLIP_EVICT_REWRITE_EFFECT`` (default on; 0 = the plain ``write_backup`` call, no line)."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

logger = logging.getLogger(__name__)

MARK = "FEATURE-EFFECT name=evict-rewrite"
ENV = "FLLIPER_PDFLIP_EVICT_REWRITE_EFFECT"
BIG_MS = 200.0
BIG_PAGES = 256
#: ``est_skip_ms`` (review fewirkung-1108 A-2): NOT a saved time -- the skip is not built. It is the linear estimate
#: ``write_ms x l3_pages / pages`` of what a skip of the L3-held pages WOULD save (est., never measured).
TOT = {"n": 0, "ms": 0.0, "pages": 0, "l3_pages": 0, "l3_known_pages": 0, "big": 0, "est_skip_ms": 0.0}
#: the FEATURE-EFFECT record name of this feature (formhp-fewirkung-1108: an aggregate line per window EVEN WITHOUT a big
#: write -- boot 230v7m stood silent because every eviction write stayed under the BIG thresholds; the window line carries
#: the window's counts and the totals since boot, so the feature is never ambiguously quiet again)
FE_NAME = "evict-rewrite"


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


def _fe_verdict(f: Any, win_s: float) -> Any:
    """The FINDING of one window: how often the feature saw an eviction write, how much of it was a rewrite of pages that
    already sit in L3, and what that rewrite cost. ``*_est_saved_if_skip_ms`` is a linear ESTIMATE (write ms x L3 share)
    of what a skip -- not built -- would save; nothing was saved (review fewirkung-1108 A-2). ``boot_write_ms`` is the sum of
    the eviction writes' ms since boot (not a time since boot)."""
    try:
        from flliper.srt import feature_effect as _fe

        c = f.counters
        pages = float(c.get("pages", 0.0))
        known = float(c.get("l3_known_pages", 0.0))
        l3 = float(c.get("l3_pages", 0.0))
        share = (100.0 * l3 / known) if known > 0 else -1.0
        extra = (f"window_n={int(f.seen.get('metric', 0))} window_big={int(c.get('big', 0))} window_pages={int(pages)} "
                 f"window_l3_pages={int(l3)} window_l3_share_pct={share:.0f} window_ms={float(c.get('ms', 0.0)):.0f} "
                 f"window_est_saved_if_skip_ms={float(c.get('est_skip_ms', 0.0)):.0f} boot_n={TOT['n']} boot_big={TOT['big']} "
                 f"boot_write_ms={TOT['ms']:.0f} boot_est_saved_if_skip_ms={TOT['est_skip_ms']:.0f}")
        if known <= 0:
            return "NO_L3_INDEX", ("this rank holds no L3 index (l3_pages=-1): the rewrite share stays unknown, the writes are still counted"), extra
        return ("REWRITE_SHARE",
                f"{share:.0f}% of the evicted writes' pages already sit in L3 -- est. {float(c.get('est_skip_ms', 0.0)):.0f} ms of this "
                f"window's writes is what a skip (not built) would save (linear in the L3 share, not measured)",
                extra)
    except Exception:  # noqa: BLE001 -- an instrument never breaks the window close
        return "MEASURED", "counts_only", ""


def _fe_note(ms: float, pages: int, l3: int, est_skip_ms: float, big: bool) -> None:
    """Book ONE eviction write into the FEATURE-EFFECT window (register once, then observe/count; a busy lock books into
    the mailbox -- the existing feature_effect infrastructure, one aggregate line per window, never one per eviction)."""
    try:
        from flliper.srt import feature_effect as fe

        if not fe.on():
            return
        if FE_NAME not in fe._FEATURES:
            fe.register(FE_NAME, "evict_write_ms", BIG_MS, None, cost="instrument_only", lower_is_better=True,
                        physics_src="unknown(no_measured_floor_of_one_arena_write)", verdict_fn=_fe_verdict)
        fe.observe(FE_NAME, float(ms))
        fe.count(FE_NAME, "ms", float(ms))
        fe.count(FE_NAME, "pages", float(pages))
        fe.count(FE_NAME, "est_skip_ms", float(est_skip_ms))
        if big:
            fe.count(FE_NAME, "big")
        if l3 >= 0:
            fe.count(FE_NAME, "l3_pages", float(l3))
            fe.count(FE_NAME, "l3_known_pages", float(pages))
    except Exception:  # noqa: BLE001 -- an instrument never breaks the eviction
        pass


def l3_pages(tree: Any, node: Any) -> int:
    """Pages of ``node`` whose KV key the L3 owner's index holds; -1 where this rank holds no index."""
    hv = getattr(node, "hash_value", None)
    cc = getattr(tree, "cache_controller", None)
    backend = getattr(cc, "storage_backend", None) if cc is not None else None
    ev = getattr(backend, "_evictor", None)
    lru = getattr(ev, "_lru", None)
    if not hv or lru is None or not getattr(ev, "_eviction_enabled", False):
        return -1
    try:
        from flliper.srt.managers.cache_controller import pdflip_suffixed_stems

        stems = pdflip_suffixed_stems(backend, list(hv))
        return sum(1 for s in stems if s in lru)   # lock-free dict membership (an instrument, never a wait)
    except Exception:  # noqa: BLE001 -- an instrument never breaks the eviction
        return -1


def _flags(tree: Any, node: Any) -> str:
    try:
        from flliper.srt.mem_cache.unified_radix_cache import ComponentType

        m = getattr(ComponentType, "MAMBA", None)
        anchor_dev = int(m is not None and len(node.component_data) > int(m)
                         and node.component_data[m].value is not None)
    except Exception:  # noqa: BLE001
        anchor_dev = -1
    return "l3_present=%d anchor_dev=%d children=%d" % (
        int(bool(getattr(node, "l3_present", False))), anchor_dev, len(getattr(node, "children", None) or {}))


def measured_write_backup(tree: Any, node: Any) -> int:
    """``tree.write_backup(node, write_back=True, kv_only_if_mamba_refused=True)`` -- the eviction's write -- timed
    and attributed. Returns what ``write_backup`` returns."""
    if not enabled():
        return tree.write_backup(node, write_back=True, kv_only_if_mamba_refused=True)
    t0 = time.perf_counter()
    written = tree.write_backup(node, write_back=True, kv_only_if_mamba_refused=True)
    ms = (time.perf_counter() - t0) * 1000.0
    if not written:
        return written
    try:  # formhp-chash-1103: copy_on_evict_ms of a store-backed node (its L2 copy released) -- an instrument
        from flliper.srt import formhp_chash as _ch

        _ch.note_evict_write(tree, node, ms, written)
    except Exception:  # noqa: BLE001
        pass
    try:  # formhp-soloe1-1103: the same write is a copy-on-evict demote of the detached host's E1 (its own line)
        from flliper.srt import formhp_solo_e1 as _se1

        _se1.note_evict_write(node, ms, written)
    except Exception:  # noqa: BLE001
        pass
    try:  # review 66: the accounting after a successful write must never surface on the eviction path
        pages = len(getattr(node, "hash_value", None) or ())
        l3 = l3_pages(tree, node)
        # est. (A-2): the share of this write a skip of the L3-held pages WOULD save -- linear in the L3 share, the skip is not built
        est = ms * (l3 / pages) if (l3 >= 0 and pages) else 0.0
        TOT["n"] += 1
        TOT["ms"] += ms
        TOT["pages"] += pages
        TOT["est_skip_ms"] += est
        if l3 >= 0:
            TOT["l3_pages"] += l3
            TOT["l3_known_pages"] += pages
        big = bool(ms >= BIG_MS or pages >= BIG_PAGES)
        _fe_note(ms, pages, l3, est, big)
        if big:
            TOT["big"] += 1
            share = (100.0 * l3 / pages) if (l3 >= 0 and pages) else -1.0
            tot_share = (100.0 * TOT["l3_pages"] / TOT["l3_known_pages"]) if TOT["l3_known_pages"] else -1.0
            logger.info(
                "%s node=%s pages=%d l3_pages=%d l3_share_pct=%.0f write_ms=%.0f est_saved_if_skip_ms=%.0f %s "
                "reload=n/a(skip not built) total_n=%d total_big=%d total_write_ms=%.0f total_est_saved_if_skip_ms=%.0f "
                "total_pages=%d total_l3_share_pct=%.0f (the eviction's synchronous L2 write on the scheduler thread; "
                "l3_pages = pages whose KV key the L3 owner's index already holds; est_saved_if_skip_ms = write_ms x L3 share, "
                "an estimate of what a free-only eviction (not built) would save for them; -1 = no index on this rank)",
                MARK, getattr(node, "id", "?"), pages, l3, share, ms, est, _flags(tree, node), TOT["n"], TOT["big"],
                TOT["ms"], TOT["est_skip_ms"], TOT["pages"], tot_share)
    except Exception:  # noqa: BLE001 -- measurement only
        pass
    return written


def reset_for_tests() -> None:
    for k in TOT:
        TOT[k] = 0.0 if k in ("ms", "est_skip_ms") else 0
