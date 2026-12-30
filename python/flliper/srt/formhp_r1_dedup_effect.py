"""formhp-r1dedup-1102 (strand 5): the MEASUREMENT before variant C -- how much of the
L2 KV arena duplicates the KV-stream host copy. Decision-free: it only counts and writes one FEATURE-EFFECT line per window.

  FEATURE-EFFECT name=r1_dedup metric=dup_gib ... l1_tokens= l2_tokens= dup_tokens= dup_share_of_l2= arena_complete= arena_slots=
                 arena_complete_gib= bytes_per_token= nodes= walk_ms= ticks= approx=

Why: a node is backed up to L2 while it stays on the card (``UnifiedRadixCache.write_backup`` callers ``publish_unbacked_sweep``,
``_s25_backup_store_aware``, ``_s74_worker_publish``) -- under FORMHP-KVSTREAM its device rows ARE the pinned host copy, so its bytes sit
twice in host RAM (host copy rows + arena slot). ``dup_tokens`` = tokens whose FULL component has a device value AND a host value;
``dup_gib`` = dup_tokens x the arena's bytes per token (page bytes / page size). Variant C would save that much without shrinking
L1 u L2. Hypothesis: dup_gib is a large part of the arena's filled bytes (bound min(L1, L2), ~8.5 GiB in boot 214257).

Cost: one tree walk per window (``FLLIPER_FORMHP_R1_DEDUP_S``, default 60 s; 0 = off) on the scheduler thread, RESUMABLE (review
79): at most ``FLLIPER_FORMHP_R1_DEDUP_SLICE_MS`` (default 5) per scheduler pass, the stack kept across passes; the result is fed
when the walk is complete, with ``ticks`` (passes it took) and ``approx=1`` when > 1 (the tree changed meanwhile). ``walk_ms`` = the sum
of the slices. Physics: none (a measurement, no target to reach): target = 0 GiB duplicated,
the verdict IMPL_GAP while anything is duplicated -- it names the saving variant C would bring, it never acts."""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Optional, Tuple

logger = logging.getLogger(__name__)

NAME = "r1_dedup"
LOOKUP_BATCH = 2048  # page hashes per arena lookup (one C call; the slice checks its clock between batches)
#: formhp-chash-1103 review 90 F4: with the release hook a batch also carries the release and the persistence census -- smaller
#: units, so the slice clock is checked between them (<= ~1 ms each) and the scheduler pass stays within its budget
HOOK_BATCH = 256
#: formhp-r1dslice-1105 (A5): while a decode batch runs the walk's pass gets ``slice_decode_ms`` (default 0.3 ms) and smaller units -- the
#: release of 256 pages took ~11 ms per batch in 230cv (FORMHP-CHASH release_ms=95.7 over 2139 pages), one unit overshot the 5-ms slice
#: and sat in the decode gap. 16 pages ~0.7 ms, a 256-stem lookup ~0.4 ms.
HOOK_BATCH_DECODE = 16
LOOKUP_BATCH_DECODE = 256
_STATE = {"t": None, "walk": None, "rel": None, "gate_t": None}


def _env_f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return float(default)


def period_s() -> float:
    return _env_f("FLLIPER_FORMHP_R1_DEDUP_S", 60.0)


def slice_ms() -> float:
    """``FLLIPER_FORMHP_R1_DEDUP_SLICE_MS`` (default 5): the walk's share of one scheduler pass without a running decode."""
    return _env_f("FLLIPER_FORMHP_R1_DEDUP_SLICE_MS", 5.0)


def slice_decode_ms() -> float:
    """``FLLIPER_FORMHP_R1_DEDUP_SLICE_DECODE_MS`` (default 0.3; formhp-r1dslice-1105): the walk's share of a pass while a decode batch runs
    (the decode gap, design rules 3c). <= 0 = the decode passes use ``slice_ms`` as before."""
    return _env_f("FLLIPER_FORMHP_R1_DEDUP_SLICE_DECODE_MS", 0.3)


def _fe():
    try:
        from flliper.srt import feature_effect as fe

        if NAME not in fe._FEATURES:
            fe.register(NAME, "dup_gib", 0.0, None, cost="one_tree_walk_per_window", lower_is_better=True,
                        physics_src="none(a_measurement:_the_bytes_variant_C_would_free)", verdict_fn=_verdict)
        return fe
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def _last(f: Any, key: str) -> float:
    v = f.samples.get(key, [])
    return float(v[-1]) if v else 0.0


def _verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    dup = _last(f, "metric")
    l2 = _last(f, "l2_tokens")
    keys = ("l1_tokens", "l2_tokens", "dup_tokens", "arena_complete", "arena_slots", "bytes_per_token", "nodes")
    extra = " ".join(f"{k}={int(_last(f, k))}" for k in keys)
    extra += (f" dup_share_of_l2={(_last(f, 'dup_tokens') / l2) if l2 else 0.0:.3f} "
              f"arena_complete_gib={_last(f, 'arena_complete_gib'):.2f} walk_ms={_last(f, 'walk_ms'):.1f} ticks={int(_last(f, 'ticks'))} "
              f"approx={int(_last(f, 'approx'))} arena_dup_gib={_last(f, 'arena_dup_gib'):.2f} dup_card_gib={_last(f, 'dup_card_gib'):.3f} "
              f"arena_dup_share={_last(f, 'arena_dup_share'):.3f} tree_slots={int(_last(f, 'tree_slots'))} "
              f"orphan_slots={int(_last(f, 'orphan_slots'))} orphan_gib={_last(f, 'orphan_gib'):.2f} "
              f"unhashed_tokens={int(_last(f, 'unhashed_tokens'))} lookup_ms={_last(f, 'lookup_ms'):.1f} stems={int(_last(f, 'stems'))}")
    adup, orph = _last(f, "arena_dup_gib"), _last(f, "orphan_gib")
    if dup > 0 or adup > 0:
        return ("IMPL_GAP", f"{max(dup, adup):.2f} GiB held twice (tree {dup:.2f}, by page hash {adup:.2f}); {orph:.2f} GiB of COMPLETE "
                f"arena slots no tree node maps to", extra)
    return "OK", "no L2 page duplicates a device-resident (host-copy) row", extra


def _n(x) -> int:
    return 0 if x is None else int(len(x))


def _store_backed_l1(node: Any, full: int) -> bool:
    """formhp-chash-1103: the node holds device rows (L1: its bytes are in the KV-stream host copy), has no Full host value and the
    tree treats it as store-backed (``l3_present``) -- the only nodes whose arena pages the release may drop."""
    try:
        cd = node.component_data[full]
        return cd.value is not None and _n(cd.value) > 0 and cd.host_value is None and bool(getattr(node, "l3_present", False))
    except Exception:  # noqa: BLE001
        return False


class Walk:
    """A RESUMABLE walk (review 79: one 50-ms slice breaks the scheduler's <= 10 ms; a background thread does not help, the GIL
    is held in 5-ms slices): the DFS stack and the counts live across ticks, each :meth:`step` walks at most ``slice_s``. ``done`` when
    the stack is empty; ``ticks`` = steps it took (> 1: the tree changed while it was walked -- the counts are approximate, never biased
    by a stop)."""

    def __init__(self, root: Any, full: int, lookup=None, hook=None) -> None:
        self.full = full
        self.stack = list(getattr(root, "children", {}).values())
        self.l1 = self.l2 = self.dup = self.nodes = 0
        self.ticks = 0
        self.ms = 0.0
        # formhp-arenadup-1103: the arena by PAGE HASH -- ``lookup(keys) -> (slots, states)`` (arena.find_slots_np over the store
        # stems, one C call per slice); the tree's host_value covers only the pages it loaded / backed up (boot 235433: 18k-63k tokens
        # against 6277-7010 COMPLETE arena slots), the arena holds far more pages addressed by hash alone
        self.lookup = lookup
        self.arena_dup_pages = 0      # pages of L1 nodes whose stem is COMPLETE in the arena (bytes held twice)
        self.tree_slots = set()       # COMPLETE arena slots any tree node's page maps to
        self.unhashed = 0             # L1 tokens of nodes without page hashes (not looked up)
        self.lookup_ms = 0.0
        self.stems = 0
        self.pending_keys: list = []   # page hashes waiting for their lookup (resolved in batches of LOOKUP_BATCH within the slice)
        self.pending_l1: list = []
        # formhp-chash-1103: ``hook(keys, slots, states, l1, elig) -> released mask`` (formhp_chash.Releaser.on_batch) -- the
        # release of L1-resident, store-backed, L3-secured pages inside this lookup; ``elig`` per page = its node holds device
        # rows, is ``l3_present`` and has no Full host value. Released pages count neither as held twice nor as tree slots.
        self.hook = hook
        self.pending_elig: list = []
        self.pending_nodes: list = []   # with a hook: the node of each pending page -- eligibility is re-read at the drain
        self.released_pages = 0
        # formhp-r1dslice-1105: the units of the current pass (the decode passes take the small ones)
        self.lookup_batch = LOOKUP_BATCH
        self.hook_batch = HOOK_BATCH

    @property
    def done(self) -> bool:
        return not self.stack and not self.pending_keys

    def _drain(self, t0: float, slice_s: float, clock) -> None:
        """Resolve pending page hashes in batches of LOOKUP_BATCH until the slice is spent (a node can carry thousands of pages: one
        lookup of a whole 8k-stem tree costs ~10-15 ms, over the slice -- so the lookup is sliced too)."""
        import numpy as np

        B = self.lookup_batch if self.hook is None else self.hook_batch
        while self.pending_keys and clock() - t0 <= slice_s:
            keys, l1 = self.pending_keys[:B], self.pending_l1[:B]
            elig = self.pending_elig[:B]
            nodes = self.pending_nodes[:B]
            del self.pending_keys[:B]
            del self.pending_l1[:B]
            del self.pending_elig[:B]
            del self.pending_nodes[:B]
            t1 = clock()
            try:
                slots, states = self.lookup(keys)
                comp = np.asarray(states) == 2
                l1a = np.asarray(l1, dtype=bool)
                if self.hook is not None:
                    # the walk may span scheduler passes: a node evicted / backed up since its push is not eligible any more
                    # (re-read once per node and batch, at the drain, right before the release)
                    seen: dict = {}
                    now_ok = []
                    for e, nd in zip(elig, nodes):
                        if not e:
                            now_ok.append(False)
                            continue
                        k = id(nd)
                        if k not in seen:   # review 90 F4: one read per node and batch, not per page
                            seen[k] = _store_backed_l1(nd, self.full)
                        now_ok.append(seen[k])
                    rel = np.asarray(self.hook(keys, slots, states, l1a, np.asarray(now_ok, dtype=bool), nodes=nodes),
                                     dtype=bool)
                    self.released_pages += int(np.count_nonzero(rel))
                    comp = comp & ~rel
                self.arena_dup_pages += int(np.count_nonzero(comp & l1a))
                self.tree_slots.update(np.asarray(slots)[comp].tolist())
            except Exception:  # noqa: BLE001 -- an instrument: this batch stays uncounted
                pass
            self.stems += len(keys)
            self.lookup_ms += (clock() - t1) * 1000.0

    def step(self, slice_s: float, clock=time.perf_counter) -> bool:
        t0 = clock()
        self.ticks += 1
        n = 0
        stack, full = self.stack, self.full
        if self.pending_keys:
            self._drain(t0, slice_s, clock)
            if self.pending_keys:  # the slice went to the lookup: walk on next time
                self.ms += (clock() - t0) * 1000.0
                return False
        keys, l1flag, eligflag = self.pending_keys, self.pending_l1, self.pending_elig
        while stack:
            if n and ((n & 255) == 0 or len(keys) >= (self.lookup_batch if self.hook is None else self.hook_batch)) \
                    and clock() - t0 > slice_s:  # never before the first node
                break
            node = stack.pop()
            n += 1
            cd = node.component_data[full]
            nv, nh = _n(cd.value), _n(cd.host_value)
            self.l1 += nv
            self.l2 += nh
            if nv and nh:
                self.dup += min(nv, nh)
            if self.lookup is not None:
                hv = getattr(node, "hash_value", None)
                if hv:
                    keys.extend(str(h) for h in hv)
                    l1flag.extend([nv > 0] * len(hv))
                    if self.hook is not None:
                        eligflag.extend([bool(nv > 0 and not nh and getattr(node, "l3_present", False))] * len(hv))
                        self.pending_nodes.extend([node] * len(hv))
                    else:
                        eligflag.extend([False] * len(hv))
                        self.pending_nodes.extend([None] * len(hv))
                elif nv:
                    self.unhashed += nv
            ch = getattr(node, "children", None)
            if ch:
                stack.extend(ch.values())
        self.nodes += n
        if self.pending_keys:
            self._drain(t0, slice_s, clock)
        self.ms += (clock() - t0) * 1000.0
        return self.done


def walk(root: Any, full: int, slice_s: float = 1e9, clock=time.perf_counter) -> Tuple[int, int, int, int, int, float]:
    """A whole walk in one go (tests / tools): (l1_tokens, l2_tokens, dup_tokens, nodes, ticks, ms)."""
    w = Walk(root, full)
    while not w.step(slice_s, clock=clock):
        pass
    return w.l1, w.l2, w.dup, w.nodes, w.ticks, w.ms


PASS_FE = "r1d-pass"
PASS_TARGET_MS = 0.5


def _pass_fe(ms: float, decoding: bool) -> None:
    """formhp-r1dslice-1105: FEATURE-EFFECT ``r1d-pass`` -- the walk's host ms per scheduler pass while a decode batch runs (the decode gap;
    Soll 0.5, physics 0); counters passes_decode / passes_idle / ms_idle."""
    try:
        from flliper.srt import feature_effect as fe

        fe.register(PASS_FE, "pass_ms_decode", PASS_TARGET_MS, 0.0, cost="one clock pair per walk pass",
                    physics_src="a resumable walk: any pass can stop after one small unit")
        if decoding:
            fe.observe(PASS_FE, float(ms))
            fe.count(PASS_FE, "passes_decode")
        else:
            fe.count(PASS_FE, "passes_idle")
            fe.count(PASS_FE, "ms_idle", float(ms))
        if not _STATE.get("said"):
            _STATE["said"] = True
            logger.info("FORMHP-R1D-SLICE ON: while a decode batch runs the r1_dedup / chash walk takes %.2f ms per pass in units of %d pages "
                        "(release) / %d stems (lookup); otherwise %.1f ms and %d / %d (FLLIPER_FORMHP_R1_DEDUP_SLICE_DECODE_MS=0 = the old "
                        "slice in every pass; FEATURE-EFFECT %s)", slice_decode_ms(), HOOK_BATCH_DECODE, LOOKUP_BATCH_DECODE, slice_ms(),
                        HOOK_BATCH, LOOKUP_BATCH, PASS_FE)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _kv_arena(tree: Any):
    hp = getattr(getattr(tree, "cache_controller", None), "mem_pool_host", None)
    hp = getattr(getattr(hp, "anchor_entry", None), "host_pool", hp)
    return getattr(hp, "arena", None)


def _lookup_for(tree: Any):
    """``keys -> (slots, states)`` over the KV arena by store stem (the same stems the load-chain proof uses:
    ``pdflip_suffixed_stems(cache_controller.storage_backend, keys)``), or None without an arena / backend."""
    try:
        arena = _kv_arena(tree)
        backend = getattr(getattr(tree, "cache_controller", None), "storage_backend", None)
        if arena is None or backend is None or not hasattr(arena, "find_slots_np"):
            return None
        from flliper.srt.managers.cache_controller import pdflip_suffixed_stems

        return lambda keys: arena.find_slots_np(pdflip_suffixed_stems(backend, keys))
    except Exception:  # noqa: BLE001
        return None


def _arena_geometry(tree: Any) -> Tuple[int, int, int, int, int]:
    """(bytes_per_token, complete, slots, page_bytes, card_page_bytes) of the KV host pool's arena; zeros when unknown.

    The dup the walk measures is HOST RAM held twice: an L1 node's KV-stream host copy and a COMPLETE arena slot of the same page (the chash goal:
    "weniger Systemram"). It is priced with the HOST arena cell: ``bytes_per_token`` = ``page_bytes // page_tokens`` and ``page_bytes`` (12672 B/token
    under FORMHP-KVSTREAM). formhp-dedup-cell-1111 (b) priced the walk with the CARD cell and handed that price to formhp_chash.walk_done -- every
    arena figure under KVSTREAM was ~16.5x too small (review); it was NO measurement error, the 1.2 GiB were host RAM. The card price (the
    indexer's compressed keys, 12 x 64 = 768 B/token, ``formhp_model_geometry.kv_cell_bytes`` streamed) is the extra ``card_page_bytes`` that only
    feeds the extra field ``dup_card_gib`` (the VRAM the same pages hold as index keys). Without KVSTREAM it equals ``page_bytes``."""
    try:
        hp = getattr(getattr(tree, "cache_controller", None), "mem_pool_host", None)
        hp = getattr(getattr(hp, "anchor_entry", None), "host_pool", hp)
        pb = int(getattr(hp, "_page_bytes", 0) or 0)
        P = int(getattr(hp, "_arena_page_tokens", 0) or getattr(hp, "page_size", 0) or 0)
        bpt = pb // P if pb and P else 0
        card_pb = pb
        try:
            from flliper.srt import formhp_kvstream as _ks
            from flliper.srt import formhp_model_geometry as _fmg

            if _ks.wanted():
                card_cell = int(_fmg.boot_geometry().kv_cell_bytes())   # streamed -> the index-key cell (768), not the host K/V cell
                if card_cell > 0:
                    card_pb = card_cell * P if P else pb
        except Exception:  # noqa: BLE001 -- no geometry / no KVSTREAM: the host arena cell
            pass
        ar = getattr(hp, "arena", None)
        st = ar.stats() if ar is not None and hasattr(ar, "stats") else {}
        return bpt, int(st.get("complete", 0)), int(st.get("slots", 0)), pb, card_pb
    except Exception:  # noqa: BLE001
        return 0, 0, 0, 0, 0


def tick(sched: Any, now: Optional[float] = None) -> Optional[dict]:
    """Every scheduler pass: continue the running walk by one slice; a walk starts once per ``period_s``. Returns the figures when a
    walk completed in this call (None otherwise / off / no tree)."""
    try:
        per = period_s()
        t = time.monotonic() if now is None else float(now)
        tree = getattr(sched, "tree_cache", None)
        root = getattr(tree, "root_node", None)
        if root is None:
            return None
        w = _STATE["walk"]
        rel = None
        if w is None:
            # formhp-chash-1103: the release rides this walk -- while it is active the walk runs every
            # FLLIPER_FORMHP_CHASH_S (default 10 s), also with the measurement switched off (FLLIPER_FORMHP_R1_DEDUP_S=0)
            from flliper.srt import formhp_chash as _ch

            cper = _ch.period_s() if _ch.enabled() else 0.0
            if per <= 0 and cper <= 0:
                return None
            last = _STATE["t"]
            eff = min(p for p in (per, cper) if p > 0)
            if last is not None and t - last < eff:
                return None
            if cper > 0:
                gt = _STATE.get("gate_t")
                if gt is None or t - gt >= cper or _STATE.get("rel") is not None:
                    _STATE["gate_t"] = t
                    _STATE["rel"] = _ch.releaser_for(tree)
                rel = _STATE.get("rel")
            if rel is None and (per <= 0 or (last is not None and t - last < per)):
                return None
            _STATE["t"] = t
            from flliper.srt.mem_cache.unified_cache_components import ComponentType

            lookup = _lookup_for(tree)
            if rel is not None and lookup is not None:
                rel.begin_walk()
            else:
                rel = None
            w = _STATE["walk"] = Walk(root, int(ComponentType.FULL), lookup=lookup,
                                      hook=None if rel is None else rel.on_batch)
            w.releaser = rel
        rb = getattr(sched, "running_batch", None)
        decoding = bool(getattr(rb, "reqs", None)) and slice_decode_ms() > 0
        if decoding:
            w.lookup_batch, w.hook_batch = LOOKUP_BATCH_DECODE, HOOK_BATCH_DECODE
            sl = slice_decode_ms()
        else:
            w.lookup_batch, w.hook_batch = LOOKUP_BATCH, HOOK_BATCH
            sl = slice_ms()
        _tp = time.perf_counter()
        fin = w.step(sl / 1000.0)
        _pass_fe((time.perf_counter() - _tp) * 1e3, decoding)
        if not fin:
            return None
        _STATE["walk"] = None
        bpt, complete, slots, pb, card_pb = _arena_geometry(tree)   # host prices for every figure; card_pb only feeds dup_card_gib
        _rel = getattr(w, "releaser", None)
        if _rel is not None:
            try:
                _rel.walk_done(w.arena_dup_pages, pb, complete, slots)   # the residual dup is HOST RAM (arena slots): the host page price
            except Exception as exc:  # noqa: BLE001 -- its line only
                logger.debug("chash walk_done failed: %s", exc)
            if per <= 0:
                return None   # the measurement is off: the release ran, no r1_dedup line
        res = {"l1_tokens": w.l1, "l2_tokens": w.l2, "dup_tokens": w.dup, "nodes": w.nodes, "ticks": w.ticks,
               "approx": int(w.ticks > 1), "walk_ms": w.ms, "bytes_per_token": bpt, "arena_complete": complete, "arena_slots": slots,
               "dup_gib": w.dup * bpt / 2**30, "arena_complete_gib": complete * pb / 2**30,
               # formhp-arenadup-1103: by page hash -- L1 pages held twice (host copy + arena slot), and COMPLETE arena slots no tree
               # node maps to (orphans)
               "arena_dup_pages": w.arena_dup_pages, "arena_dup_gib": w.arena_dup_pages * pb / 2**30,
               "dup_card_gib": w.arena_dup_pages * card_pb / 2**30,   # the same pages as index keys on the CARD (VRAM), under KVSTREAM
               "arena_dup_share": (w.arena_dup_pages / complete) if complete else 0.0,
               "tree_slots": len(w.tree_slots), "orphan_slots": max(0, complete - len(w.tree_slots)),
               "orphan_gib": max(0, complete - len(w.tree_slots)) * pb / 2**30,
               "unhashed_tokens": w.unhashed, "lookup_ms": w.lookup_ms, "stems": w.stems}
        fe = _fe()
        if fe is not None:
            for k in ("l1_tokens", "l2_tokens", "dup_tokens", "nodes", "ticks", "approx", "walk_ms", "bytes_per_token", "arena_complete",
                      "arena_slots", "arena_complete_gib", "arena_dup_pages", "arena_dup_gib", "dup_card_gib", "arena_dup_share", "tree_slots",
                      "orphan_slots", "orphan_gib", "unhashed_tokens", "lookup_ms", "stems"):
                fe.observe(NAME, float(res[k]), key=k)
            fe.observe(NAME, float(res["dup_gib"]))
        return res
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the scheduler pass
        _STATE["walk"] = None
        logger.debug("%s tick failed: %s", NAME, exc)
        return None
