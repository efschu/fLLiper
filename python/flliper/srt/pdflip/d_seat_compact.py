"""D-SEAT-REWAKE COMPACT: the tree's GDN states above a smaller seat count's
slot limit move DOWN, so an empty D can shrink to the fewest seats.



Finding y4x: D empty, n=6, the tree held GDN states in slots
above the limit of n=1 (7) -- the idle SHRINK (50bed49e3a) could only go as
far as the highest held slot allowed (``seats_covering``), or not at all.

The move is ``MambaPool.copy_from`` (the COW copy the tree already uses for
its checkpoints: conv + temporal + the slot siblings, the ReplaySSM cursor of
the destination reset -- a tree state is a flushed checkpoint), then the
node's value is re-pointed, then the source slot goes back to the allocator.
A state is moved only when nothing else reads its slot: no lock (a running
request, a session, a load-back pin), no write-through in flight (the D2H
copy reads the source), no load-back in flight (the H2D copy writes it).
Eviction takes only a state whose host copy has LANDED.

Replicated planning (the allocator's ledger and the tree are replicas on the
D ranks, the same assumption the slot limit rests on); the verdict goes
through the group MIN in ``d_seat_rewake.tick`` -- the ranks agree on the
target n before anything moves, and on the success of the move before the
limit comes down.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

#: formhp-sitze2y-1111: the "LRU list not usable" hint is said ONCE per process (every later fallback stays silent; the walk itself repeats)
_LRU_NOTE: Dict[str, bool] = {"said": False}


class CompactRefused(RuntimeError):
    """The move could not be carried out on this rank (named)."""


@dataclass
class Anchor:
    """One GDN state the tree holds in the active mamba pool."""

    node: Any
    slot: int
    #: something reads or writes the slot (lock, write-through, load-back, odd shape)
    pinned: bool
    #: the host (L2) copy exists and has landed
    backed: bool
    #: formhp-sitze2v-1111: WHICH of those conditions pins it ('lock:<n>' / 'write_through' / 'load_back' / 'multi_slot', several joined by '+', empty = not pinned);
    #: pure diagnosis -- `pinned` stays bool(pin_why), nothing about the move changes
    pin_why: str = ""
    #: formhp-sitze2z-1111: the HARD part of that list only -- write_through / load_back / multi_slot, WITHOUT the lock. A lock is a running request's
    #: read protection for the tree state; the state itself stays valid when its slot is copied down and the node value re-pointed (the compaction's
    #: copy + byte compare + repoint), so a lock-only anchor may move. In-flight copies and odd-shaped values may not (their reader reads the OLD id).
    #: `pinned` keeps its old meaning (eviction and the other consumers are untouched by this).
    hard_pin: str = ""


@dataclass
class Plan:
    limit: int
    moves: List[Tuple[Anchor, int]] = field(default_factory=list)
    evicts: List[Anchor] = field(default_factory=list)


@dataclass
class Result:
    moved: int
    evicted: int
    bytes: int
    ms: float


class TreeView:
    """The two tree lines that carry mamba states: ``UnifiedRadixCache`` (the
    MAMBA component's device value; the hierarchical line) and
    ``MambaRadixCache`` (``node.mamba_value``). ``why`` names a tree whose
    states do not live in the active allocator (none, int8 checkpoints)."""

    def __init__(self, cache: Any):
        self.cache = cache
        self.kind: Optional[str] = None
        self.why: Optional[str] = None
        if cache is None:
            self.why = "no_tree"
            return
        pool = getattr(cache, "req_to_token_pool", None)
        if getattr(pool, "mamba_ckpt_pool", None) is not None:
            self.why = "int8_ckpt (the tree's states live in the checkpoint pool)"
            return
        comps = getattr(cache, "components", None)
        if isinstance(comps, dict):
            from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

            if ComponentType.MAMBA in comps:
                self.kind, self.ct = "unified", ComponentType.MAMBA
                return
            self.why = "no_mamba_component"
            return
        if hasattr(cache, "root_node") and hasattr(cache, "_collect_all_nodes"):
            self.kind = "mamba"
            return
        self.why = "tree_kind_unknown"

    def _in_flight(self, node: Any) -> Tuple[bool, bool]:
        wt = getattr(self.cache, "ongoing_write_through", None) or {}
        lb = getattr(self.cache, "ongoing_load_back", None) or {}
        nid = getattr(node, "id", None)
        return nid in wt, nid in lb

    def _value(self, node: Any):
        if self.kind == "unified":
            data = getattr(node, "component_data", None)
            if data is None or len(data) <= int(self.ct):
                return None
            return data[self.ct].value
        return getattr(node, "mamba_value", None)

    def _nodes_with_value(self) -> Tuple[Optional[List[Any]], str]:
        """formhp-sitze2y-1111: the anchor nodes in O(anchors) -- read from the tree's OWN LRU list instead of walking the whole Radix tree.
        The invariant behind it (mamba_radix_cache.py): every node whose device value exists lives in the list -- ``insert_mru`` stamps it when the
        value is set (and asserts the value is there: :283-295), ``remove_node`` drops it at eviction / tombstoning / deletion (:1219-1220, :1373, :2075-2091, :2211).
        Locked nodes STAY in the list (the lock only skips them at eviction pick time, ``get_prev_no_lock`` :322-337); write-through / load-back in-flight
        nodes are in it as well (the in-flight dicts steer the copy, not the membership). Iteration only reads the link fields -- it never touches the
        list's order. -> (nodes, "") or (None, why): the caller falls back to the full walk."""
        try:
            if self.kind == "unified":
                lst = self.cache.lru_lists[self.ct]
            else:
                lst = getattr(self.cache, "mamba_lru_list", None)
            if lst is None:
                return None, "no lru list on the cache"
            cache_dict = getattr(lst, "cache", None)
            pt = getattr(lst, "_pt", None)                      # UnifiedLRUList: per-node lru_prev/lru_next slot arrays (unified_radix_cache.py:575-619)
            nxt = getattr(lst, "nxt", None)                     # LRUList: attribute name on the node ("mamba_next" / "next")
            if pt is None and nxt is None:
                return None, "the lru list names no next-pointer"
            limit = (len(cache_dict) if isinstance(cache_dict, dict) else 4096) + 8
            seen, x, steps = [], lst.head, 0
            while True:
                x = x.lru_next[pt] if pt is not None else getattr(x, nxt)
                steps += 1
                if x is None or x is lst.head or x is lst.tail:
                    break
                seen.append(x)
                if steps > limit:
                    return None, "the lru walk overran the list's own count (unterminated chain)"
            if isinstance(cache_dict, dict) and len(cache_dict) != len(seen):
                return None, f"walk counted {len(seen)} list nodes, the dict holds {len(cache_dict)}"
            nodes = [n for n in seen if self._value(n) is not None]
            got = sum(int(self._value(n).numel()) for n in nodes)      # numel is shape-free: no reshape, no copy
            if self.kind != "unified":       # the cheap external counter of this tree: held states = evictable + protected (the lock shifts between them)
                ev, pr = getattr(self.cache, "mamba_evictable_size", None), getattr(self.cache, "mamba_protected_size", None)
                if callable(ev) and callable(pr):
                    want = int(ev()) + int(pr())
                    if want != got:
                        return None, f"tree counters say {want} held states, the lru list yields {got}"
            else:                            # the same for the unified line, per component: component_evictable_size_[ct] + component_protected_size_[ct]
                evd = getattr(self.cache, "component_evictable_size_", None)      # (the dicts unified_radix_cache.py:2705-2706; every +/- carries len(cd.value)
                prd = getattr(self.cache, "component_protected_size_", None)      # -- the read pair :18546/:19417-19420 shows how the two split by lock_ref)
                if isinstance(evd, dict) and isinstance(prd, dict):
                    want = int(evd.get(self.ct, 0) or 0) + int(prd.get(self.ct, 0) or 0)
                    if want != got:
                        return None, f"component counters say {want} held states, the lru list yields {got}"
            return nodes, ""
        except Exception as exc:  # noqa: BLE001 -- any unreadable shape: the named walk below decides, once-noted
            return None, f"{type(exc).__name__}: {exc}"

    def anchors(self) -> List[Anchor]:
        """Every device state of the tree, with its slot id (ONE D2H copy). Nodes come from the tree's LRU list when it is usable
        (formhp-sitze2y-1111); the old full-tree walk is the named fallback."""
        if self.kind is None:
            return []
        root = getattr(self.cache, "root_node", None)
        nodes, why = self._nodes_with_value()
        if nodes is None:
            if not _LRU_NOTE["said"]:
                _LRU_NOTE["said"] = True
                logger.info("FORMHP-SEATCOMPACT anchors: LRU list not usable (%s), tree walk", why)
            nodes = self.cache._collect_all_nodes()
        rows = []
        for node in nodes:
            if node is root:
                continue
            v = self._value(node)
            if v is None:
                continue
            rows.append((node, v))
        if not rows:
            return []
        import torch

        flat = [v.reshape(-1) for _n, v in rows]
        counts = [int(f.numel()) for f in flat]
        try:  # ONE D2H copy for the whole tree (the values share the pool's device)
            ids = torch.cat(flat).tolist()
        except RuntimeError:  # mixed devices: one copy each
            ids = torch.cat([f.to("cpu") for f in flat]).tolist()
        out, at = [], 0
        for (node, _v), c in zip(rows, counts):
            slots = [int(x) for x in ids[at:at + c]]
            at += c
            wt, lb = self._in_flight(node)
            # formhp-sitze2aa-1111 (review 6): a host write-through whose id was already taken and is still in flight (unified_radix_cache.py:499 the field,
            # :6636/:1876 set/clear around the dispatch) -- the destination may not be re-pointed before the writer lands: a hard source like the dicts above.
            pend = getattr(node, "write_through_pending_id", None) is not None
            if self.kind == "unified":
                cd = node.component_data[self.ct]
                lock, host = int(cd.lock_ref), cd.host_value
            else:
                lock, host = int(getattr(node, "mamba_lock_ref", 0)), getattr(node, "mamba_host_value", None)
            # formhp-sitze2v-1111: name WHICH condition pins the slot (the REFUSED line of the seat compaction reads it from the anchor); the lock count rides
            # along in the reason ('lock:<n>'), so a hard lock can be read off. `pinned` stays the bool of exactly these conditions -- the behavior is unchanged.
            why = []
            hard = []
            if lock > 0:
                why.append(f"lock:{lock}")        # a lock protects the state from EVICTION; a copy-down + repoint keeps it valid (sitze2z)
            if wt:
                why.append("write_through")
                hard.append("write_through")      # the D2H copy reads the old id while it runs
            if pend:
                why.append("write_through_pending")
                hard.append("write_through_pending")
            if lb:
                why.append("load_back")
                hard.append("load_back")          # the H2D copy writes the old id while it runs
            if c != 1:
                why.append("multi_slot")
                hard.append("multi_slot")         # several states ride on one node value: the per-id rename is not one repoint
            pin_why = "+".join(why)
            hard_pin = "+".join(hard)
            backed = host is not None and not wt
            for s in slots:
                out.append(Anchor(node=node, slot=s, pinned=bool(pin_why), backed=backed, pin_why=pin_why, hard_pin=hard_pin))
        return out

    def repoint(self, node: Any, slot: int) -> None:
        """The node's value names ``slot`` now (same shape, dtype, device)."""
        v = self._value(node)
        nv = v.clone()
        nv.fill_(int(slot))
        if self.kind == "unified":
            node.component_data[self.ct].value = nv
        else:
            node.mamba_value = nv
        try:   # formhp-mamba-id-1112: one line -- the id is a host int here, judged at once
            from flliper.srt.mem_cache import mamba_id_guard as _mig

            _mig.note_set_int(self.cache, node, nv, int(slot), "d_seat_compact.repoint")
        except Exception:  # noqa: BLE001
            pass

    def set_value(self, node: Any, value: Any) -> None:
        """Put ``value`` (the node's original tensor) back -- the rollback of repoint."""
        if self.kind == "unified":
            node.component_data[self.ct].value = value
        else:
            node.mamba_value = value
        try:   # formhp-mamba-id-1112: the rollback puts the original tensor back
            from flliper.srt.mem_cache import mamba_id_guard as _mig

            _mig.note_set(self.cache, node, value, "d_seat_compact.set_value")
        except Exception:  # noqa: BLE001
            pass

    def evict_device(self, node: Any) -> int:
        """Tombstone the node's DEVICE state only (its KV and host copy stay);
        the slot goes back to the allocator. Returns the slots freed."""
        if self.kind != "unified":
            raise CompactRefused("evict on a %s tree (no host tier)" % self.kind)
        from flliper.srt.mem_cache.unified_cache_components.tree_component import EvictLayer

        comp = self.cache.components[self.ct]
        tracker = {c: 0 for c in self.cache.tree_components}
        self.cache._evict_component_and_detach_lru(node, comp, target=EvictLayer.DEVICE, tracker=tracker)
        self.cache._update_evictable_leaf_sets(node)
        return int(tracker.get(self.ct, 0))


def used_ids(slot_used) -> List[int]:
    idx = slot_used.nonzero()
    return [int(x) for x in idx.reshape(-1).tolist()]


def plan_for(used: Sequence[int], anchors: Sequence[Anchor], limit: int) -> Tuple[Optional[Plan], str]:
    """Moves (and, only as the fallback, evictions of states whose host copy
    landed) that leave no slot above ``limit`` in use -- or None and why.

    The un-backed states take the free slots first (they must never be lost),
    then the backed ones; a backed state left over is evicted. The highest
    slots move first, into the lowest free ones."""
    limit = int(limit)
    used_set = set(int(u) for u in used)
    by_slot: Dict[int, Anchor] = {}
    for a in anchors:
        by_slot.setdefault(int(a.slot), a)
    above = sorted((s for s in used_set if s > limit), reverse=True)
    movers = []
    for s in above:
        a = by_slot.get(s)
        if a is None:
            return None, "slot %d held outside the tree" % s
        if a.pinned:
            return None, "slot %d pinned (lock / write-through / load-back)" % s
        movers.append(a)
    free = [i for i in range(1, limit + 1) if i not in used_set]
    order = [a for a in movers if not a.backed] + [a for a in movers if a.backed]
    moves = list(zip(order, free))
    rest = order[len(moves):]
    lost = [a.slot for a in rest if not a.backed]
    if lost:
        return None, "no free slot below %d for un-backed state(s) %s" % (limit, lost)
    return Plan(limit=limit, moves=[(a, int(d)) for a, d in moves], evicts=list(rest)), ""


def slot_bytes(pool: Any) -> int:
    """Bytes one slot's move copies (conv + temporal, every layer)."""
    mc = getattr(pool, "mamba_cache", None)
    if mc is None:
        return 0
    total = 0
    for t in list(getattr(mc, "conv", None) or ()) + [getattr(mc, "temporal", None)]:
        if t is None or t.dim() < 2 or t.shape[1] == 0:
            continue
        total += int(t[:, 0].numel()) * int(t.element_size())
    return total


def _bytes_pool(cache: Any, value: Any):
    from flliper.srt.mem_cache.mamba_state_pool import active_mamba_state_pool, anchor_bytes_pool

    return anchor_bytes_pool(cache, value) or active_mamba_state_pool(cache)


_GATHER_SAID: set = set()


def _warn_gather_copy(pool: Any) -> None:
    """formhp-seatcopy-1110: a bytes pool without ``copy_from_inplace`` still copies through its gather form (a temporary of n_moves slots): named once per class."""
    k = type(pool).__name__
    if k not in _GATHER_SAID:
        _GATHER_SAID.add(k)
        logger.warning("FORMHP-SEATCOMPACT %s has no copy_from_inplace: the copy allocates a gather temporary of n_moves slots (the Hauptverteiler does not book it)", k)


def execute(cache: Any, allocator: Any, view: TreeView, plan: Plan) -> Result:
    """Carry the plan out on this rank: claim the destinations, copy (per
    bytes pool), sync, re-point the nodes, free the sources; then the
    fallback evictions. Raises CompactRefused (named) before anything moved
    when a destination is not free."""
    import torch

    t0 = time.perf_counter()
    nbytes = 0
    if plan.moves:
        claim = getattr(allocator, "claim_free_slots", None)
        if claim is None:
            raise CompactRefused("allocator %s cannot claim given slots" % type(allocator).__name__)
        dev = allocator.free_slots.device
        dst_all = torch.tensor([d for _a, d in plan.moves], dtype=torch.int64, device=dev)
        if not claim(dst_all):
            raise CompactRefused("destinations %s not all free" % [d for _a, d in plan.moves])
        try:
            groups: Dict[int, Tuple[Any, List[int], List[int]]] = {}
            for a, d in plan.moves:
                pool = _bytes_pool(cache, view._value(a.node))
                g = groups.setdefault(id(pool), (pool, [], []))
                g[1].append(int(a.slot))
                g[2].append(int(d))
            for pool, src, dst in groups.values():
                pdev = pool.mamba_cache.temporal.device
                inplace = getattr(pool, "copy_from_inplace", None)
                if callable(inplace):
                    # formhp-seatcopy-1110: no gather temporary (copy_from's t[:, dst] = t[:, src] allocated n_moves x ~110 MiB past the Hauptverteiler: 1.37 GiB OOM with 929 MiB free)
                    inplace(src, dst)
                else:   # a pool class without the in-place copy: named once, the old form
                    _warn_gather_copy(pool)
                    pool.copy_from(torch.tensor(src, dtype=torch.int64, device=pdev),
                                   torch.tensor(dst, dtype=torch.int64, device=pdev))
                nbytes += slot_bytes(pool) * len(src)
                sync = getattr(pool, "_sync_device", None)
                if callable(sync):
                    sync()
                # formhp-sitze2aa-1111 (review 1): the tree copy gets the SAME bit-exact bundled byte compare the request move uses -- AFTER the pool's
                # _sync_device and BEFORE any node is re-pointed. On a deviation the existing except-path gives the claimed destinations back
                # (allocator.free(dst_all)) and nothing is re-pointed; the failing piece is named with its ids.
                mcx = pool.mamba_cache
                tp = [(int(s_i), int(d_i), tt[:, int(s_i)], tt[:, int(d_i)])
                      for s_i, d_i in zip(src, dst) for tt in list(mcx.conv) + [mcx.temporal]]
                if tp:
                    from flliper.srt.formhp_seat_compact import _bundled_equal

                    if not _bundled_equal([(a, b) for _s, _d, a, b in tp]):
                        for s_i, d_i, a, b in tp:
                            if not _bundled_equal([(a, b)]):
                                raise ValueError("byte compare of the tree state id %d -> %d failed" % (s_i, d_i))
        except Exception as exc:  # noqa: BLE001 -- nothing re-pointed yet: the destinations go back
            allocator.free(dst_all)
            raise CompactRefused("copy failed before any node moved: %s: %s" % (type(exc).__name__, exc)) from exc
        # TRANSACTIONAL (review of 48345d52ca, NF-): a
        # repoint that raises mid-loop must not leave some nodes on their new
        # slot and every destination claimed. The nodes already re-pointed go
        # back to their ORIGINAL value (the same tensor object), the
        # ledger entries go back, all destinations are freed -- then refused.
        # The sources are freed only after every node moved.
        ledger = getattr(cache, "_mamba_anchor_pool", None)
        done = []  # (node, original value, ledger move (src, dst) or None)
        try:
            for a, d in plan.moves:
                orig = view._value(a.node)
                view.repoint(a.node, d)
                moved_ledger = None
                if isinstance(ledger, dict) and int(a.slot) in ledger:
                    ledger[int(d)] = ledger.pop(int(a.slot))
                    moved_ledger = (int(a.slot), int(d))
                done.append((a.node, orig, moved_ledger))
        except Exception as exc:  # noqa: BLE001 -- roll back, then refuse by name
            for node, orig, mv in reversed(done):
                view.set_value(node, orig)
                if mv is not None and isinstance(ledger, dict) and mv[1] in ledger:
                    ledger[mv[0]] = ledger.pop(mv[1])
            allocator.free(dst_all)
            raise CompactRefused("repoint failed after %d of %d nodes (rolled back, destinations freed): "
                                 "%s: %s" % (len(done), len(plan.moves), type(exc).__name__, exc)) from exc
        allocator.free(torch.tensor([int(a.slot) for a, _d in plan.moves], dtype=torch.int64, device=dev))
    evicted = 0
    for a in plan.evicts:
        evicted += view.evict_device(a.node)
    return Result(moved=len(plan.moves), evicted=evicted, bytes=nbytes,
                  ms=(time.perf_counter() - t0) * 1000.0)


@dataclass
class Survey:
    """One rank's answer for every seat count ``lo..n-1``: reachable (with or
    without a move) and whether it needs one."""

    lo: int
    n: int
    fit: int
    plans: Dict[int, Optional[Plan]]
    why: Dict[int, str]

    def reach(self, m: int) -> bool:
        return m >= self.fit or self.plans.get(m) is not None

    def no_move(self, m: int) -> bool:
        return m >= self.fit

    def flags(self) -> List[bool]:
        ms = range(self.lo, self.n)
        return [self.reach(m) for m in ms] + [self.no_move(m) for m in ms]


def survey(cache: Any, allocator: Any, size: int, cap: int, lo: int, n: int, fit: int,
           limit_of) -> Tuple[Survey, Optional[TreeView]]:
    """Plans for every m in lo..fit-1 (m >= fit needs no move)."""
    plans: Dict[int, Optional[Plan]] = {}
    why: Dict[int, str] = {}
    view = TreeView(cache)
    if int(fit) > int(lo):
        if view.kind is None:
            for m in range(lo, min(fit, n)):
                plans[m], why[m] = None, view.why or "no_tree"
        else:
            used = used_ids(allocator.slot_used)
            anchors = view.anchors()
            for m in range(lo, min(fit, n)):
                plans[m], why[m] = plan_for(used, anchors, limit_of(size, m, cap))
    return Survey(lo=int(lo), n=int(n), fit=int(fit), plans=plans, why=why), view


def agreed_target(s: Survey, mins: Sequence[int]) -> Tuple[Optional[int], bool]:
    """From the group MIN of ``Survey.flags()``: the fewest seats every rank
    reaches, and whether some rank must move states for it."""
    k = s.n - s.lo
    reach, nomove = list(mins[:k]), list(mins[k:2 * k])
    for i, m in enumerate(range(s.lo, s.n)):
        if reach[i]:
            return m, not bool(nomove[i])
    return None, False
