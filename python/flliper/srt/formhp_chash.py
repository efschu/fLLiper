"""formhp-chash-1103 (strand 5b; "Variante C v3 auf Seiten-Hash-Basis" + "Entscheidungsvorlage
C-hash vs. U"): the L2 KV arena gives up its copy of a page that is L1-resident in the KV-stream host copy, once that page is
L3-secured.

THE MEASUREMENT (formb230ao3, fa861408e, ``FEATURE-EFFECT name=r1_dedup``, 16 windows): 5.6-6.5 GiB of the KV
arena's COMPLETE pages belong, by page hash, to L1 nodes (490k-570k L1 tokens) -- the same bytes sit in the pinned host copy
(``MHATokenToKVPoolStreamed``) and in an arena slot; ``orphan_gib`` 0.00 in every window, ``unhashed`` 0 -> decision C-hash.

THE FORM: RELEASE AFTER SECURE (C-hash/R). The publish paths stay exactly as they are (K2B chunk publish, the S108 turn end,
``publish_unbacked_sweep``, ``_s25_backup_store_aware``, ``_s74_worker_publish``): every page still reaches the arena, the
L3 write-behind (``HiCacheFile.l3_write_behind_pass``, the ONE L2 -> L3 writer) and the S104 SIGTERM drain exactly as before.
What is new is ONE action on the scheduler thread, inside the r1_dedup walk's sliced lookup (formhp_r1_dedup_effect.Walk, the
same ``find_slots_np`` over the store stems -- no second walk, no second lookup):

  an arena slot is dropped (arena.c ``arena_drop_unreferenced_gen``) only when ALL of these hold:
  * its page belongs to a node holding device rows (L1: the bytes are in the host copy) that the tree already treats as
    store-backed -- ``l3_present`` and no Full host value (so no publish path asks it again: every one stops at
    ``l3_present``, no ping-pong);
  * this GENERATION of the slot is L3-secured (``l3_secured.secured``: the write-behind's shared record AND the L3 stem index);
    the generation is read before and after the check and the drop is bound to it (a slot freed and re-claimed for another
    page in between is never dropped);
  * nobody references it (arena refcount 0: no tree host value, no reader, no write-behind pin -- checked atomically in C);
  * it is not kept by a hand-off / park (``handoff_pending.keep_for``, fail closed) and no read fills its stem
    (``fill_protected_stems``).
  An L1 page whose slot is not secured yet is REQUESTED of the write-behind (``l3_secured.request``: visited first) and counted
  ``deferred``; the next walk drops it.

Why not "skip the publish + a second L3 source from the host copy" (the C-hash draft's point 1 + 3): (a) the QSA index rides the
KV write as a sidecar (``_build_sidecar_transfers``, ``indices_from_pool=KV``) from VRAM, and the write-behind's pair gate
writes no KV page whose QSA page is in neither tier -- skipping the KV publish skips the QSA page, a host-copy L3 source would
need its own D2H from VRAM off the scheduler thread; (b) the K2B chunk publish exists for the SIGTERM (02.11.: 13248 tokens lost
at 11:10) -- a second source would need a tree snapshot after the scheduler stopped; (c) host-copy rows read on another thread
race their free/reuse on the scheduler thread. Release-after-secure has none of the three: what reaches L3 is unchanged by
construction, a page leaves L2 only once its L3 copy exists.

THE EVICTION (unchanged code): a released node leaves the device through the existing paths -- with arena room E1
(``_pdflip_l3_drop_under_pressure`` False) demotes it: ``write_backup(write_back=True)`` claims fresh slots and the R1 save kernel
(``_hostcopy_save``) copies host copy -> arena (bit-identical bytes, the same rows); evict-nowait (formhp-evictnowait-1102) holds a
leaf whose own write still runs. Under arena pressure L3-DROP leaves it in L3 -- exactly what the arena clock does today with an
unreferenced secured page. The copy-on-evict is timed here (``note_evict_write`` from evict_rewrite_effect).

THE HOST RAM: the arena is pre-pinned whole at bind (#1436 cudaHostRegister, ``FLLIPER_HICACHE_ARENA_GIB``), so a dropped slot
does not return RSS by itself -- it lowers the arena's DEMAND. The line names ``arena_peak_complete_gib`` (most COMPLETE slots seen
since chash ran) and ``arena_shrinkable_gib`` = configured arena minus that peak: the measured saving a smaller
``FLLIPER_HICACHE_ARENA_GIB`` turns into RSS at the next boot.

ONE LINE per window (``FEATURE-EFFECT name=chash``): metric = arena_dup_gib left after the release (target 0); physics = the
deferred (not yet secured) share -- the write-behind's backlog is the floor of this instant.

THE L3 GUARANTEE (review 90 F2): after the release the L3 file is the page's only store copy. (a) Every released page is touched
in the L3 LRU (``HiCacheFile._l3_refresh_kept(stems, mtime=False)``: page + QSA twin, in memory, no disk I/O) -- it becomes the
youngest file, not the oldest; (b) when the LRU still unlinks it (``_l3sec_on_evict`` -> :func:`note_l3_unlink`) or a
persistence census finds it unlisted, the key is repaired where the next walk SEES it (review 91 N2: after a ``_split_node`` the
prefix pages live in the NEW node, the old object is the suffix child -- no node reference is kept): a node on the device without
a host value loses ``l3_present`` (``l3_cleared``), so a publish path backs it up from the device again (a node longer than the
background sweep's ``bg_max_tokens`` only at its turn end or its eviction write); a node with a host value (copy-on-evict) holds
the page -- nothing lost. HARM (``released_unpersisted`` > 0) only when ``value`` and ``host_value`` are both None, or no node of a
whole walk carries the key any more: that prefix exists in no tier (recomputed, never wrong KV). Between the unlink and the next
walk start (<= ``FLLIPER_FORMHP_CHASH_S``) an L3-DROP of the node can still lose it -- then it is counted.
``l3_live_pages_unpersisted``: L1 pages neither COMPLETE in the arena nor L3-listed in two successive persistence censuses
(>= ``FLLIPER_FORMHP_CHASH_PERSIST_S`` apart) -- the danger direction "live prefix not on L3" measured, whoever caused it.

THE GATE (formhp-chashgate-1103, boot 230au bae665070: ``not active ... form_a_group`` on the Form B solo host -- the R12 host
shadow answers ``role() == "host"`` there, because the Form A role plan stays installed after the peer detach). It excludes
exactly the configurations in which a dropped L2 copy is wrong, derived from the invariants:

* a LIVE Form A group (TP0 host + mirroring workers, ``tp_world_size`` > 1, not detached): R12 / K12b require every rank's
  tree to agree, and ``l3_present`` follows TP0's verdict over the tp<-reqs broadcast (``form_a_host_shadow.record_l3``). The
  release's L3 repair clears ``l3_present`` on TP0 ALONE -- the replicas part (eviction / L3-DROP-FORMA / match verdicts split:
  the rank-divergence class rc9i..rc9o). -> ``not_formb_solo`` / ``tp_group``;
* a Form A WORKER (``role() == "worker"``): it never decides host life (R12 policy (c)). -> ``form_a_worker``;
* the TOKEN CUT (``cut_role()`` not None, or the KV host pool carries ``_owner_tok``): a worker owns token rows of every page,
  so TP0's KV-stream host copy does NOT hold the page's bytes -- the premise "L1 holds the bytes" fails, the L2 copy may be the
  only one. -> ``token_cut``.

The Form B solo host after the detach (``formhp_detach.host_is_detached``) is none of these: its process groups are collapsed to
a world of one (``tp_world_size`` 1), the peers run no scheduler, no tree and no broadcast ("no scheduler loop, no collective,
ever again", formhp_detach), so there is exactly ONE tree -- no replica to diverge from, and a shadow verdict has no consumer;
the KV is whole on TP0 (the arena window is the plain K/V two-extent form, no owner rows). ``role() == "host"`` alone is
therefore not a reason. The other reasons (``no_arena``, ``no_backend``, ``kv_not_streamed``) only state that a precondition
is missing. A closed gate is named once per reason WITH its inputs (``FORMHP-CHASH not active ... inputs=...``).

The eviction of a released node on this host (formhp-chashgate-1103, unified_radix_cache ``_pdflip_l3_drop``): the Form A
branch (``_pdflip_l3_drop_forma``: drop without the E1 room check, for group-uniform verdicts) is a group's -- on the detached
solo host the plain L3-DROP runs for a childless leaf without a device anchor, whose E1 demotes the node into L2 (copy-on-evict
from the host copy) whenever the arena has room; only under arena pressure does it leave the node to L3. A leaf with children or
a device anchor keeps the Form A protection (review 96 G1). Without that, every released page that is later evicted would leave
L2 for good (L2 hits -> L3 reads, the danger direction). Measured and switched on its own: formhp_solo_e1
(``FEATURE-EFFECT name=solo-e1``, ``FLLIPER_FORMHP_SOLO_L3DROP_E1``).

Default ON; ``FLLIPER_FORMHP_CHASH=0`` = Notaus (the walk then only measures, as before)."""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Optional, Tuple

logger = logging.getLogger(__name__)

NAME = "chash"
MARK = "FORMHP-CHASH"
ENV = "FLLIPER_FORMHP_CHASH"
ENV_PERIOD = "FLLIPER_FORMHP_CHASH_S"
ENV_PERSIST = "FLLIPER_FORMHP_CHASH_PERSIST_S"
#: released page keys remembered (refill / persistence checks); bounded (the oldest half goes when full)
RELEASED_KEEP = 1 << 18
#: review 90 F4: at most this many old entries are trimmed per release call (the scheduler thread's budget)
TRIM_STEP = 4096
#: review 92 R1: an unlinked key is given up (counted lost) only after this many CONSECUTIVE complete walks without a hit --
#: one walk may miss a live node (a lookup batch that raised; a split in the middle of the resumable walk hangs the new prefix
#: node above a part the walk already passed)
GIVE_UP_WALKS = 2
#: review 92 R1: pending unlinked keys kept at most (the oldest are given up beyond it, counted)
UNLINKED_CAP = 1 << 16
#: the residual dup the verdict accepts above the deferred backlog (pages in flight between lookup and drop)
SLACK_GIB = 0.25
_SAID: set = set()
_STATE: dict = {"rel": None}


def enabled() -> bool:
    return (os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _env_f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return float(default)


def period_s() -> float:
    """The walk period while the release is active (``FLLIPER_FORMHP_CHASH_S``, default 10 s): the r1_dedup walk runs this often
    instead of every 60 s, so the transient duplicate is at most ~one period of new pages plus the write-behind's lag."""
    return max(0.5, _env_f(ENV_PERIOD, 10.0))


def persist_s() -> float:
    """The L3-persistence census period (``FLLIPER_FORMHP_CHASH_PERSIST_S``, default 60 s; 0 = off)."""
    return _env_f(ENV_PERSIST, 60.0)


def _say_once(key: str, msg: str, *a) -> None:
    if key not in _SAID:
        _SAID.add(key)
        logger.info(msg, *a)


def _kv_host_pool(tree: Any):
    hp = getattr(getattr(tree, "cache_controller", None), "mem_pool_host", None)
    return getattr(getattr(hp, "anchor_entry", None), "host_pool", hp)


def _streamed_pools(tree: Any, hp: Any) -> list:
    """The KV pools the release could be judged by: the host pool's device pool, the controller's device pool, the allocator's KV
    cache (any of them streamed = the KV-stream host copy holds the L1 bytes)."""
    cc = getattr(tree, "cache_controller", None)
    out = [getattr(hp, "device_pool", None), getattr(cc, "mem_pool_device", None)]
    try:
        alloc = getattr(tree, "token_to_kv_pool_allocator", None)
        out.append(alloc.get_kvcache() if alloc is not None else None)
    except Exception:  # noqa: BLE001
        pass
    return [p for p in out if p is not None]


def gate_inputs(tree: Any) -> dict:
    """Every input the gate decides on, read defensively (the closed-gate line prints them)."""
    inp: dict = {"switch": enabled()}
    try:
        from flliper.srt import formhp_detach as _fd

        inp["detached"] = bool(_fd.host_is_detached())
    except Exception as exc:  # noqa: BLE001
        inp["detached"] = f"unreadable:{type(exc).__name__}"
    try:
        from flliper.srt.mem_cache import form_a_host_shadow as _r12

        inp["r12_role"] = _r12.role()
        inp["r12_cut_role"] = _r12.cut_role()
    except Exception as exc:  # noqa: BLE001 -- no R12 module: not a Form A group
        inp["r12_role"] = inp["r12_cut_role"] = None
        inp["r12_unreadable"] = type(exc).__name__
    inp["tp_world_size"] = int(getattr(tree, "tp_world_size", 1) or 1)
    hp = _kv_host_pool(tree)
    arena = getattr(hp, "arena", None)
    backend = getattr(getattr(tree, "cache_controller", None), "storage_backend", None)
    inp["host_pool"] = type(hp).__name__ if hp is not None else None
    inp["arena"] = (f"{type(arena).__name__}(slots={getattr(arena, 'slots', '?')})" if arena is not None else None)
    inp["arena_drop_gen"] = bool(arena is not None and callable(getattr(arena, "drop_unreferenced_gen", None)))
    inp["backend"] = type(backend).__name__ if backend is not None else None
    inp["owner_tok"] = getattr(hp, "_owner_tok", None) is not None
    try:
        from flliper.srt import formhp_kvstream as _kvs

        pools = _streamed_pools(tree, hp)
        inp["kv_pools"] = [type(p).__name__ for p in pools]
        inp["kv_streamed"] = any(_kvs.pool_streamed(p) for p in pools)
    except Exception as exc:  # noqa: BLE001
        inp["kv_streamed"] = False
        inp["kv_unreadable"] = type(exc).__name__
    return inp


def gate(tree: Any) -> Tuple[Optional[str], Any, Any, Any]:
    """(why_not, host_pool, arena, backend): ``why_not`` None = the release may run on this tree. The reasons and why each one
    excludes the release: module docstring, THE GATE. The inputs of the last call stay in ``_STATE["gate_inputs"]``."""
    inp = _STATE["gate_inputs"] = gate_inputs(tree)
    hp = _kv_host_pool(tree)
    arena = getattr(hp, "arena", None)
    backend = getattr(getattr(tree, "cache_controller", None), "storage_backend", None)
    if not inp["switch"]:
        return "switch_off", None, None, None
    if inp["detached"] is not True:
        return "not_formb_solo", None, None, None
    if inp["r12_role"] == "worker":
        return "form_a_worker", None, None, None
    if inp["tp_world_size"] > 1:
        return "tp_group", None, None, None
    if not inp["arena_drop_gen"]:
        return "no_arena", hp, None, backend
    if backend is None:
        return "no_backend", hp, arena, None
    if inp["r12_cut_role"] is not None or inp["owner_tok"]:
        return "token_cut", hp, arena, backend
    if not inp["kv_streamed"]:
        return "kv_not_streamed", hp, arena, backend
    return None, hp, arena, backend


def _fe():
    try:
        from flliper.srt import feature_effect as fe

        if NAME not in fe._FEATURES:
            fe.register(NAME, "arena_dup_gib", 0.0, None, cost="drop_in_the_r1_dedup_walk+copy_on_evict",
                        lower_is_better=True, physics_src="deferred_gib(L1_pages_not_yet_L3_secured)",
                        verdict_fn=_verdict, physics_fn=_physics)
        return fe
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def _last(f: Any, key: str) -> float:
    v = f.samples.get(key, [])
    return float(v[-1]) if v else 0.0


def _sum(f: Any, key: str) -> float:
    return float(sum(f.samples.get(key, []) or [0.0]))


def _pct(f: Any, key: str, q: float) -> float:
    v = sorted(f.samples.get(key, []) or [])
    if not v:
        return 0.0
    return float(v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))])


def _physics(f: Any, win_s: float):
    return _last(f, "deferred_gib"), "deferred_gib(L1_pages_not_yet_L3_secured)"


def _verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    resid, deferred = _last(f, "metric"), _last(f, "deferred_gib")
    keys_last = ("chash_deferred_pages", "l3_live_pages_unpersisted", "l3_unpersisted_now", "l3_cleared_total",
                 "arena_complete", "arena_slots", "released_total_pages", "walks_total")
    keys_sum = ("released_pages", "refused_ref", "refused_gen", "refused_state", "refused_key", "refused_reaped", "kept",
                "ineligible_dup", "refilled", "l3_touched", "l3_cleared")
    extra = " ".join(f"{k}={int(_sum(f, k))}" for k in keys_sum)
    extra += " " + " ".join(f"{k}={int(_last(f, k))}" for k in keys_last)
    extra += (f" released_gib={_sum(f, 'released_gib'):.2f} released_total_gib={_last(f, 'released_total_gib'):.2f}"
              f" deferred_gib={deferred:.2f} release_ms_p90={_pct(f, 'release_ms', 0.9):.2f} release_ms_max={_pct(f, 'release_ms', 1.0):.2f}"
              f" copy_on_evict_n={len(f.samples.get('copy_on_evict_ms', []))} copy_on_evict_ms_p50={_pct(f, 'copy_on_evict_ms', 0.5):.1f}"
              f" copy_on_evict_ms_p90={_pct(f, 'copy_on_evict_ms', 0.9):.1f} copy_on_evict_pages={int(_sum(f, 'copy_on_evict_pages'))}"
              f" arena_gib={_last(f, 'arena_gib'):.2f} arena_complete_gib={_last(f, 'arena_complete_gib'):.2f}"
              f" arena_peak_complete_gib={_last(f, 'arena_peak_complete_gib'):.2f} arena_shrinkable_gib={_last(f, 'arena_shrinkable_gib'):.2f}")
    lost = _sum(f, "released_unpersisted")
    extra += f" released_unpersisted={int(lost)}"
    if lost > 0:
        return ("HARM", f"{int(lost)} released pages lost their L3 file after their node had left the device (no copy in any "
                "tier: the prefix is recomputed)", extra)
    if resid <= deferred + SLACK_GIB:
        return ("OK", f"{resid:.2f} GiB still held twice, {deferred:.2f} of it not yet L3-secured (the write-behind's backlog)", extra)
    return ("IMPL_GAP", f"{resid:.2f} GiB still held twice beyond the {deferred:.2f} GiB backlog (refused/kept/ineligible: "
            f"{int(_sum(f, 'refused_ref'))}/{int(_sum(f, 'kept'))}/{int(_sum(f, 'ineligible_dup'))} pages)", extra)


class Releaser:
    """The release of one walk's lookups (``on_batch`` per lookup batch, ``walk_done`` once per complete walk). Holds the
    totals across walks (refill / persistence / peak)."""

    def __init__(self, tree: Any, hp: Any, arena: Any, backend: Any, clock=time.monotonic) -> None:
        self.tree, self.hp, self.arena, self.backend = tree, hp, arena, backend
        self.clock = clock
        # key_lo -> walk number of the release (insertion ordered, oldest first). Review 91 N2: no node is remembered -- a
        # split moves a page into a NEW node (the old object stays as the suffix child); the repair happens where the walk
        # SEES the key (``on_batch``: ``nodes[i]``), so it always reaches the node that holds the page now
        self.released_lo: dict = {}
        # review 90 F2 / 91 N2: key_lo of released pages whose L3 file the LRU unlinked (its own thread adds), repaired at
        # the node the walk finds them in; ``unlinked_at_start`` = the keys pending when this walk began (a key the whole
        # walk does not see belongs to no node any more)
        self.unlinked: set = set()
        self._ulock = threading.Lock()
        self.unlinked_at_start: set = set()
        self.unlinked_seen: set = set()
        self.unlinked_misses: dict = {}   # review 92 R1: key -> consecutive walks that did not see it
        self.l3_cleared_total = 0
        self.released_total = 0
        self.walks = 0
        self.peak_complete = 0
        self.persist_prev: Optional[set] = None
        self.persist_at = None
        self.persist = False
        self._reset_counts()

    def _reset_counts(self) -> None:
        self.w = {"released_pages": 0, "deferred": 0, "refused_ref": 0, "refused_gen": 0, "refused_state": 0, "kept": 0,
                  "ineligible_dup": 0, "refilled": 0, "release_ms": 0.0, "keep_unreadable": 0, "refused_key": 0,
                  "refused_reaped": 0, "l3_touched": 0, "l3_cleared": 0}
        self.persist_cur: set = set()
        self.released_unpersisted = 0

    def begin_walk(self) -> None:
        """A walk starts: fresh per-walk counts; this walk is a persistence census when ``persist_s`` passed since the last;
        the L3 unlinks of released pages since the last walk clear their nodes' ``l3_present`` (review 90 F2)."""
        self._reset_counts()
        with self._ulock:
            self.unlinked_at_start = set(self.unlinked)
        self.unlinked_seen = set()
        now = self.clock()
        p = persist_s()
        self.persist = p > 0 and (self.persist_at is None or now - self.persist_at >= p)
        if self.persist:
            self.persist_at = now

    # -- the per-batch release ------------------------------------------------------------------------------------------
    def _stems(self, keys):
        from flliper.srt.managers.cache_controller import pdflip_suffixed_stems

        return pdflip_suffixed_stems(self.backend, keys)

    def _keep_lo(self):
        """Sorted uint64 key_lo the release must not touch: hand-off / park keeps and the stems a read is filling. None =
        unreadable (fail closed: nothing is released in this batch)."""
        import numpy as np

        try:
            from flliper.srt.pdflip import handoff_pending as _hp

            keep = np.asarray(_hp.keep_for(self.hp).keys, dtype=np.uint64)
        except Exception:  # noqa: BLE001 -- fail closed, named once
            _say_once("keep", "%s keep list unreadable: nothing is released while it stays so", MARK)
            return None
        try:
            from flliper.srt.mem_cache.hicache_storage import fill_protected_stems
            from flliper.srt.mem_cache.storage.file.hicache_arena import stem_keys_lo

            ps = fill_protected_stems()
            if ps:
                keep = np.union1d(keep, np.asarray(stem_keys_lo(ps), dtype=np.uint64))
        except Exception:  # noqa: BLE001 -- fail closed
            return None
        return np.sort(keep)

    def on_batch(self, keys, slots, states, l1, elig, nodes=None):
        """One lookup batch of the walk: ``keys`` the page hashes, ``slots``/``states`` the arena's answer, ``l1`` the page's
        node holds device rows, ``elig`` that node is store-backed (``l3_present``, no Full host value). Returns a bool mask of
        the pages whose arena slot this call released."""
        import numpy as np

        t0 = time.perf_counter()
        n = len(keys)
        rel = np.zeros((n,), dtype=bool)
        try:
            slots = np.asarray(slots, dtype=np.int64)
            states = np.asarray(states)
            l1 = np.asarray(l1, dtype=bool)
            elig = np.asarray(elig, dtype=bool)
            comp = states == 2
            dup = comp & l1
            self.w["ineligible_dup"] += int(np.count_nonzero(dup & ~elig))
            if self.unlinked and nodes is not None:
                self._repair_unlinked(keys, nodes)
            cand = np.nonzero(dup & elig)[0]
            if cand.shape[0]:
                self._release(keys, slots, cand, rel, nodes)
            if self.persist:
                self._persist_census(keys, l1 & (~comp | rel), nodes)
        except Exception as exc:  # noqa: BLE001 -- the release never breaks the walk; what was dropped is counted
            _say_once("batch", "%s batch failed (%s: %s): this batch keeps its arena copies", MARK, type(exc).__name__, exc)
        self.w["release_ms"] += (time.perf_counter() - t0) * 1000.0
        return rel

    def _release(self, keys, slots, cand, rel, nodes=None) -> None:
        import numpy as np

        from flliper.srt.mem_cache import l3_secured as _l3s
        from flliper.srt.mem_cache.storage.file.hicache_arena import stem_keys_lo

        stems = self._stems([keys[int(i)] for i in cand.tolist()])
        lo = np.asarray(stem_keys_lo(stems), dtype=np.uint64)
        if self.released_lo:
            rl = self.released_lo
            self.w["refilled"] += sum(1 for x in lo.tolist() if x in rl)
        keep = self._keep_lo()
        if keep is None:
            self.w["keep_unreadable"] += int(cand.shape[0])
            return
        ok = ~np.isin(lo, keep) if keep.shape[0] else np.ones(lo.shape, dtype=bool)
        self.w["kept"] += int(np.count_nonzero(~ok))
        c, lo_c = cand[ok], lo[ok]
        stems_ok = [st_ for st_, o in zip(stems, ok.tolist()) if o]
        if not c.shape[0]:
            return
        s_c = slots[c]
        g0 = np.asarray(self.arena.slot_gens_np(s_c), dtype=np.int64)
        sec = np.asarray(_l3s.secured(self.arena, s_c, self.backend), dtype=bool)
        g1 = np.asarray(self.arena.slot_gens_np(s_c), dtype=np.int64)
        sec &= g0 == g1
        if np.any(~sec):
            un = s_c[~sec]
            self.w["deferred"] += int(un.shape[0])
            try:
                _l3s.request(self.arena, un)
            except Exception:  # noqa: BLE001 -- the next write-behind cycle visits them anyway
                pass
        if not np.any(sec):
            return
        # review 90 F3: the drop is bound to the judged generation AND the expected key (the stem's key_lo)
        st = np.asarray(self.arena.drop_unreferenced_gen(s_c[sec], g0[sec], key_lo=lo_c[sec], reason="chash_release"),
                        dtype=np.int8)
        done = st == 1
        self.w["released_pages"] += int(np.count_nonzero(done))
        self.w["refused_gen"] += int(np.count_nonzero(st == 2))
        self.w["refused_ref"] += int(np.count_nonzero(st == 3))
        self.w["refused_state"] += int(np.count_nonzero((st == 4) | (st == 0)))
        self.w["refused_key"] += int(np.count_nonzero(st == 5))
        self.w["refused_reaped"] += int(np.count_nonzero(st == 6))
        idx_done = c[sec][done]
        rel[idx_done] = True
        if not idx_done.shape[0]:
            return
        w = self.walks
        rl = self.released_lo
        for x in lo_c[sec][done].tolist():
            rl.pop(x, None)
            rl[x] = w
        self.released_total += int(idx_done.shape[0])
        # review 90 F2: the L3 file is now the page's ONLY store copy -- it becomes the youngest the L3 LRU holds (the
        # in-memory touch of HiCacheFile._l3_refresh_kept, page + QSA twin, no disk I/O; only the LRU owner keeps one)
        try:
            ref_fn = getattr(self.backend, "_l3_refresh_kept", None)
            if callable(ref_fn):
                sel = set(idx_done.tolist())
                pos = {int(i): k for k, i in enumerate(c.tolist())}
                self.w["l3_touched"] += int(ref_fn([stems_ok[pos[i]] for i in sel], mtime=False) or 0)
        except Exception:  # noqa: BLE001 -- recency is best effort, named once
            _say_once("touch", "%s L3 LRU touch of released pages failed", MARK)
        # review 90 F4: trim in slices -- at most TRIM_STEP old entries per call
        k = len(rl) - RELEASED_KEEP
        if k > 0:
            for _ in range(min(k, TRIM_STEP)):
                rl.pop(next(iter(rl)), None)

    def _persist_census(self, keys, mask, nodes=None) -> None:
        """L1 pages not (or no longer) COMPLETE in the arena: are they L3-listed? (memory reads of the shared stem index)."""
        import numpy as np

        idx = np.nonzero(mask)[0]
        if not idx.shape[0]:
            return
        listed_fn = getattr(self.backend, "l3_listed", None)
        if not callable(listed_fn):
            return
        from flliper.srt.mem_cache.storage.file.hicache_arena import stem_keys_lo

        stems = self._stems([keys[int(i)] for i in idx.tolist()])
        listed = np.asarray(listed_fn(stems), dtype=bool)
        miss = np.nonzero(~listed)[0]
        if not miss.shape[0]:
            return
        lo = np.asarray(stem_keys_lo([stems[int(i)] for i in miss.tolist()]), dtype=np.uint64).tolist()
        self.persist_cur.update(lo)
        if self.released_lo and nodes is not None:
            for x, m in zip(lo, miss.tolist()):
                if x in self.released_lo:
                    self._repair_at(x, nodes[int(idx[m])])

    # -- review 90 F2: a released page lost its L3 file -------------------------------------------------------------------
    def note_unlink_lo(self, lo: int) -> None:
        """The L3 LRU unlinked a stem (its own thread): remembered when it is a page this releaser dropped from L2 (at most
        ``UNLINKED_CAP`` pending; beyond it the walk end gives the oldest up, counted)."""
        if lo in self.released_lo:
            with self._ulock:
                self.unlinked.add(int(lo))

    def _repair_unlinked(self, keys, nodes) -> None:
        """Review 91 N2: the pages of this batch whose L3 file the LRU unlinked after their release -- repaired at the node
        the walk found them in (``nodes[i]``: after a split the prefix node, not the old object)."""
        import numpy as np

        from flliper.srt.mem_cache.storage.file.hicache_arena import stem_keys_lo

        lo = np.asarray(stem_keys_lo(self._stems(list(keys))), dtype=np.uint64).tolist()
        with self._ulock:
            hit = [(x, i) for i, x in enumerate(lo) if x in self.unlinked]
        for x, i in hit:
            # review 92 R1: the page was pushed with its node; a split between the push and this drain moved the page into a
            # new prefix node -- the pushed object no longer carries the key: no repair here (the key stays pending, the next
            # walk finds it at the prefix node)
            hv = getattr(nodes[i], "hash_value", None) or ()
            if keys[i] not in hv:
                continue
            self._repair_at(x, nodes[i])

    def _repair_at(self, x: int, nd: Any) -> None:
        """The page of key ``x`` was released from L2 and has no L3 file any more; ``nd`` is the node that holds it now.
        * on the device without a host value: no longer store-backed -- ``l3_present`` is cleared, so a publish path backs it
          up from the device again (the sweep / the turn end; a node longer than the background sweep's ``bg_max_tokens``
          is backed up only at its turn end or at its eviction write -- the eviction copies it from the host copy either way);
        * with a host value (the copy-on-evict demoted it into L2): the page is held -- nothing lost (review 91 N3);
        * neither (``value`` and ``host_value`` None): no tier holds it -- counted ``released_unpersisted`` (HARM)."""
        with self._ulock:
            self.unlinked.discard(x)
        self.unlinked_seen.add(x)
        self.released_lo.pop(x, None)
        try:
            from flliper.srt.mem_cache.unified_cache_components import ComponentType

            cd = nd.component_data[int(ComponentType.FULL)]
            dev, host = cd.value is not None, cd.host_value is not None
        except Exception:  # noqa: BLE001 -- an unreadable node: not judged
            return
        if dev and not host:
            if getattr(nd, "l3_present", False):
                nd.l3_present = False
                self.w["l3_cleared"] += 1
                self.l3_cleared_total += 1
        elif not dev and not host:
            self.released_unpersisted += 1

    # -- the walk's end ---------------------------------------------------------------------------------------------------
    def walk_done(self, residual_dup_pages: int, page_bytes: int, complete: int, slots: int) -> dict:
        self.walks += 1
        # review 91 N2/N3 + 92 R1: an unlinked key pending since the walk began that no node of GIVE_UP_WALKS consecutive walks
        # carried belongs to no node any more (deleted with its prefix): lost. One walk without a hit is not enough -- a batch
        # that raised, or a split in the middle of the resumable walk, hides a live node for that walk only; the key stays
        # in ``unlinked`` AND ``released_lo`` (the census repairs only keys it still knows as released)
        missed = self.unlinked_at_start - self.unlinked_seen
        for x in self.unlinked_seen:
            self.unlinked_misses.pop(x, None)
        gone: set = set()
        for x in missed:
            m = self.unlinked_misses.get(x, 0) + 1
            if m >= GIVE_UP_WALKS:
                gone.add(x)
                self.unlinked_misses.pop(x, None)
            else:
                self.unlinked_misses[x] = m
        with self._ulock:
            over = len(self.unlinked) - UNLINKED_CAP
            if over > 0:
                # K1 (instr-1103): membership through the SET gone -- the old list made this scan O(n x m) at a big overflow
                # (measured 230as line shape: dozens of thousands pending). K2: order by the miss count -- the keys that already waited
                # the most walks without a node give up first, which is what "the oldest are given up" (note_unlink_lo) promises; a bare
                # set iteration would pick arbitrarily among them.
                extra = sorted((x for x in self.unlinked if x not in gone), key=lambda x: -int(self.unlinked_misses.get(x, 0)))[:over]
                gone.update(extra)
            for x in gone:
                self.unlinked.discard(x)
        for x in gone:
            self.released_lo.pop(x, None)
            self.unlinked_misses.pop(x, None)
        self.released_unpersisted += len(gone)
        self.unlinked_at_start = set()
        pb = int(page_bytes or 0)
        gib = (lambda pages: pages * pb / 2**30)
        self.peak_complete = max(self.peak_complete, int(complete))
        res = dict(self.w)
        res.update({"residual_dup_pages": int(residual_dup_pages), "arena_dup_gib": gib(int(residual_dup_pages)),
                    "chash_deferred_pages": self.w["deferred"], "deferred_gib": gib(self.w["deferred"]),
                    "released_gib": gib(self.w["released_pages"]), "released_total_pages": self.released_total,
                    "released_total_gib": gib(self.released_total), "walks_total": self.walks,
                    "arena_complete": int(complete), "arena_slots": int(slots), "arena_gib": gib(int(slots)),
                    "arena_complete_gib": gib(int(complete)), "arena_peak_complete_gib": gib(self.peak_complete),
                    "arena_shrinkable_gib": gib(max(0, int(slots) - self.peak_complete)), "persist": int(self.persist),
                    "l3_cleared_total": self.l3_cleared_total})
        res["released_unpersisted"] = int(self.released_unpersisted)
        if self.persist:
            cur = self.persist_cur
            res["l3_unpersisted_now"] = len(cur)
            res["l3_live_pages_unpersisted"] = (len(cur & self.persist_prev) if self.persist_prev is not None else 0)
            self.persist_prev = cur
        fe = _fe()
        if fe is not None:
            for k in ("released_pages", "refused_ref", "refused_gen", "refused_state", "refused_key", "refused_reaped", "kept",
                      "ineligible_dup", "refilled", "l3_touched", "l3_cleared", "l3_cleared_total", "released_unpersisted",
                      "release_ms", "chash_deferred_pages", "deferred_gib", "released_gib", "released_total_pages",
                      "released_total_gib", "walks_total", "arena_complete", "arena_slots", "arena_gib", "arena_complete_gib",
                      "arena_peak_complete_gib", "arena_shrinkable_gib"):
                fe.observe(NAME, float(res[k]), key=k)
            if self.persist:
                for k in ("l3_unpersisted_now", "l3_live_pages_unpersisted"):
                    fe.observe(NAME, float(res[k]), key=k)
            fe.observe(NAME, float(res["arena_dup_gib"]))
        n = self.walks
        if res["released_pages"] and (n <= 8 or (n & (n - 1)) == 0):
            logger.info("%s walk=%d released=%d (%.2f GiB) deferred=%d refused ref/gen/state=%d/%d/%d kept=%d residual_dup=%d "
                        "release_ms=%.1f released_total=%d (%.2f GiB): L2 copies of L1-resident, L3-secured pages dropped -- the "
                        "bytes stay in the host copy and in L3", MARK, n, res["released_pages"], res["released_gib"],
                        res["deferred"], res["refused_ref"], res["refused_gen"], res["refused_state"], res["kept"],
                        res["residual_dup_pages"], res["release_ms"], self.released_total, res["released_total_gib"])
        self._reset_counts()
        self.persist = False
        return res


def releaser_for(tree: Any) -> Optional[Releaser]:
    """The tree's Releaser when the gate is open (cached per tree, rebuilt when the arena changes), else None (named once per
    reason)."""
    why, hp, arena, backend = gate(tree)
    inp = _STATE.get("gate_inputs") or {}
    if why is not None:
        if why != "switch_off":
            _say_once("gate:" + why, "%s not active on this process: %s inputs=%s (the r1_dedup walk only measures; the gate is "
                      "asked again every %.0f s)", MARK, why, inp, period_s())
        return None
    r = _STATE.get("rel")
    if r is None or r.tree is not tree or r.arena is not arena:
        r = _STATE["rel"] = Releaser(tree, hp, arena, backend)
        logger.info("%s ON: L2 copies of L1-resident (KV-stream host copy), store-backed pages are dropped once L3-secured; walk "
                    "every %.1f s, persistence census every %.0f s (%s=0: off) inputs=%s", MARK, period_s(), persist_s(), ENV,
                    inp)
    return r


def note_l3_unlink(stem: str) -> None:
    """``HiCacheFile._l3sec_on_evict`` (the L3 LRU's thread): a stem's file is gone. A page the release dropped from L2 is
    handed to the releaser (cleared at its next walk start, review 90 F2). Memory only, never raises."""
    try:
        r = _STATE.get("rel")
        if r is None or not r.released_lo:
            return
        from flliper.srt.mem_cache.storage.file.hicache_arena import key128

        r.note_unlink_lo(int(key128(str(stem))[0]))
    except Exception:  # noqa: BLE001 -- the census catches it at the next persistence pass
        pass


def note_evict_write(tree: Any, node: Any, ms: float, written: int) -> None:
    """evict_rewrite_effect.measured_write_backup: the eviction's write of a store-backed node (``l3_present``) is the
    copy-on-evict of a page whose L2 copy is gone (the release, or the arena clock) -- scheduler-thread ms and pages. Only
    while the release runs on this tree."""
    try:
        r = _STATE.get("rel")
        if r is None or r.tree is not tree or not written or not getattr(node, "l3_present", False):
            return
        fe = _fe()
        if fe is None:
            return
        fe.observe(NAME, float(ms), key="copy_on_evict_ms")
        fe.observe(NAME, float(len(getattr(node, "hash_value", None) or ())), key="copy_on_evict_pages")
    except Exception:  # noqa: BLE001 -- an instrument on the eviction path
        pass


def _reset_for_tests() -> None:
    _SAID.clear()
    _STATE["rel"] = None
