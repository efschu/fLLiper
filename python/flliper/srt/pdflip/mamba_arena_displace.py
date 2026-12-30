"""fnFL2 H19 (24.09.2026): the mamba host arena keeps the DEEPEST anchors of a
request, not the first ones -- and the END ANCHOR always gets a slot.

Boot fnFL2x130 (chunk 512, 97841 tokens = 191 chunk nodes, 32 arena slots):
P publishes one mamba anchor per chunk node (`_pdflip_publish_at_chunk`). Every
landed write takes a reader reference per P rank (`complete_write`) that is
held for as long as the node keeps its host value, and nothing releases it
during the prefill -- the host LRU never runs, because arena rows are outside
the host pool's size. `arena_claim` then answers 4 (no free slot) from the
31st anchor on, `arena_evict_candidates` skips every slot (refcount != 0),
`_pdflip_direct_claim` refuses the node whole (KV claim aborted too) and the
sweep stops (`stopped: mamba_full`, xsn342). First-come: the arena held pages
0..239 (15360 tokens), the end anchor at 97792 was refused ten times at the
retain, D capped the claim at the deepest anchor it found (`#1028B FETCH CAP
... caps={mamba: 240}`), W50 requeue, second prefill.

The hand-over (FETCH CAP = the deepest anchor in range) needs ONE anchor per
request: the deepest. Here, per request (the rid that created the node):

* SHARE -- a request holds at most `cap` arena anchors on this rank. Before
  its next (deeper) anchor is claimed, its SHALLOWEST settled anchor is
  released (this rank's reference) and dropped once no rank references it
  (`arena_drop_unreferenced`, no disk write). The trigger is a count along
  the request's own chain -- the same on every PP rank -- so all ranks
  release the same anchor at the same logical step; a purely "arena full"
  trigger would not converge, because a slot frees only after the LAST of the
  three P ranks released it, and the ranks reach a full arena at different
  times.
* FULL -- when the arena still refuses (other requests' anchors, a rank that
  lags), the node releases ONE more anchor of its own request, once per node
  and rank. A request with no anchor of its own to give (its first anchor, or
  its end anchor behind a full arena) may take the shallowest INTERMEDIATE
  anchor of another request -- never an end anchor, never a request's deepest
  anchor, never an untagged node.

Anchors outside the request's own chain are never touched by SHARE; the
end-anchor node (`_pdflip_end_anchor`) is never a victim.
FLLIPER_PDFLIP_MAMBA_ARENA_RID_ANCHORS: -1 (default) = max(2, arena_slots // 4)
(32 slots -> 8: chunk 16384 makes 6-7 anchors per 98k request and is
untouched), N >= 2 = N, 0 = off (first-come as before).
"""
from __future__ import annotations

from typing import Callable, Iterable, Optional

import msgspec

AUTO = -1
_STATS_KEEP = 64


def rid_anchor_cap(*, configured: int, arena_slots: int) -> int:
    """Arena anchors one request may hold on this rank; 0 = displacement off."""
    if configured == 0:
        return 0
    if configured < 0:
        return max(2, int(arena_slots) // 4)
    return max(2, int(configured))


class OwnedAnchor(msgspec.Struct, frozen=True):
    """One arena anchor on a request's chain. `slots` is None while the anchor
    may not be released (end anchor, write in flight, host lock)."""

    node: object
    depth: int
    rid: str
    slots: Optional[tuple] = None


class RidAnchorStats(msgspec.Struct):
    written: int = 0
    displaced_share: int = 0
    displaced_full: int = 0
    dropped: int = 0
    refused: int = 0
    held: int = 0
    deepest: int = 0
    end_anchor: str = "none"   # none | slot | refused (claim) | missing (at the retain)

    def line(self, *, rid: str, cap: int, slots: int) -> str:
        return (
            f"PDFLIP MAMBA-ARENA rid={rid} written={self.written} "
            f"displaced={self.displaced_share + self.displaced_full}"
            f"(share={self.displaced_share},full={self.displaced_full}) dropped={self.dropped} "
            f"refused={self.refused} held={self.held} deepest={self.deepest} "
            f"end_anchor={self.end_anchor} cap={cap} slots={slots}"
        )


class RidAnchorLedger:
    """Per-request counters of this rank, bounded to the last 64 requests."""

    def __init__(self):
        self._stats: dict = {}

    def of(self, rid: str) -> RidAnchorStats:
        st = self._stats.get(rid)
        if st is None:
            st = self._stats[rid] = RidAnchorStats()
            while len(self._stats) > _STATS_KEEP:
                self._stats.pop(next(iter(self._stats)))
        return st

    def peek(self, rid: str) -> Optional[RidAnchorStats]:
        return self._stats.get(rid)


def ancestor_path(*, target, root) -> tuple[list, int]:
    """The target's ancestors, ROOT FIRST, root excluded, with token depths:
    [(node, depth_at_node_end), ...] and the target's own end depth."""
    path = []
    node = target.parent
    while node is not None and node is not root:
        path.append(node)
        node = node.parent
    path.reverse()
    out, depth = [], 0
    for n in path:
        depth += len(n.key)
        out.append((n, depth))
    return out, depth + len(target.key)


def owned_anchors(
    *, path, rid: str, anchor_of: Callable[[object], tuple]
) -> list:
    """The request's own arena anchors on `path`, SHALLOWEST first.
    `anchor_of(node) -> (held, slots)`: held = an arena anchor is there,
    slots = its slots when releasable, else None."""
    out = []
    for n, depth in path:
        if n.pdflip_anchor_rid != rid:
            continue
        held, slots = anchor_of(n)
        if held:
            out.append(OwnedAnchor(node=n, depth=depth, rid=rid,
                                   slots=None if slots is None else tuple(slots)))
    return out


def pick_own_victim(owned: Iterable[OwnedAnchor]) -> Optional[OwnedAnchor]:
    """The shallowest releasable anchor of the request itself."""
    for a in owned:
        if a.slots is not None:
            return a
    return None


def pick_foreign_victim(candidates: Iterable[OwnedAnchor], *, rid: str) -> Optional[OwnedAnchor]:
    """The shallowest releasable INTERMEDIATE anchor of another request: each
    request keeps its deepest anchor (its hand-over), end anchors carry
    slots=None already."""
    by_rid: dict = {}
    for a in candidates:
        if a.rid != rid:
            by_rid.setdefault(a.rid, []).append(a)
    pool = []
    for anchors in by_rid.values():
        deepest = max(anchors, key=lambda a: a.depth)
        pool.extend(a for a in anchors if a is not deepest and a.slots is not None)
    if not pool:
        return None
    return min(pool, key=lambda a: (a.depth, a.rid))


#: formhp-outofrun-1108 B-3/B-4: called with the walk's ms after every whole-tree walk (``anchor_census.on_walk``: counted by thread -- the
#: copier's census vs the scheduler thread, and on the scheduler thread the in-RUN Soll-0 figure while a RUN is live). Two clock reads per walk.
WALK_HOOK: Optional[Callable[[float], None]] = None


def tree_anchors(*, root, anchor_of: Callable[[object], tuple],
                 include_untagged: bool = False) -> list:
    """The whole-tree walk (see :func:`_tree_anchors_body`), timed for :data:`WALK_HOOK`."""
    hook = WALK_HOOK
    if hook is None:
        return _tree_anchors_body(root=root, anchor_of=anchor_of, include_untagged=include_untagged)
    import time as _time

    t0 = _time.perf_counter()
    try:
        return _tree_anchors_body(root=root, anchor_of=anchor_of, include_untagged=include_untagged)
    finally:
        try:
            hook((_time.perf_counter() - t0) * 1e3)
        except Exception:  # noqa: BLE001 -- an instrument
            pass


def _tree_anchors_body(*, root, anchor_of: Callable[[object], tuple],
                       include_untagged: bool = False) -> list:
    """Every tagged arena anchor of the tree (BFS, token depths) -- only on
    the FULL path of a request without an anchor of its own to give.
    ``include_untagged`` (PARK-END-ANCHOR-FIRST) also returns the anchors no
    request owns (rid ``""``): the ones a D tree holds.

    GIL inventory 1102 (``FLLIPER_FORMHP_TREE_ANCHORS_FAST``, default on): the
    walk over the whole tree was 3 python operations per node (a tuple and a
    generator step per child just to carry a depth only the few tagged nodes
    need). The fast form walks bare nodes (``list.extend`` of the dict view, the
    same visiting order) and takes a tagged node's depth from its parent chain;
    a chain that does not end at ``root`` runs the old walk."""
    if include_untagged or not _fast_on():
        return _tree_anchors_walk(root=root, anchor_of=anchor_of, include_untagged=include_untagged)
    tagged = []
    stack = list(root.children.values())
    pop, extend = stack.pop, stack.extend
    while stack:
        n = pop()
        extend(n.children.values())
        if n.pdflip_anchor_rid is not None:
            tagged.append(n)
    out = []
    for n in tagged:
        depth, p = len(n.key), n.parent
        while p is not None and p is not root:
            depth += len(p.key)
            p = p.parent
        if p is None:   # a parent chain that does not reach this root: the old walk decides
            return _tree_anchors_walk(root=root, anchor_of=anchor_of, include_untagged=False)
        held, slots = anchor_of(n)
        if held:
            out.append(OwnedAnchor(node=n, depth=depth, rid=n.pdflip_anchor_rid or "",
                                   slots=None if slots is None else tuple(slots)))
    return out


def _fast_on() -> bool:
    import os

    return (os.environ.get("FLLIPER_FORMHP_TREE_ANCHORS_FAST", "1") or "").strip().lower() not in ("0", "false", "no", "off")


def _tree_anchors_walk(*, root, anchor_of: Callable[[object], tuple], include_untagged: bool = False) -> list:
    out = []
    queue = [(c, len(c.key)) for c in root.children.values()]
    while queue:
        n, depth = queue.pop()
        queue.extend((c, depth + len(c.key)) for c in n.children.values())
        if n.pdflip_anchor_rid is None and not include_untagged:
            continue
        held, slots = anchor_of(n)
        if held:
            out.append(OwnedAnchor(node=n, depth=depth, rid=n.pdflip_anchor_rid or "",
                                   slots=None if slots is None else tuple(slots)))
    return out


# ---------------------------------------------------------------------------
# PARK-END-ANCHOR-FIRST (NF y9nf4 1004_031945, item 1303)
# ---------------------------------------------------------------------------
#
# D's sleep at epoch 8 found the mamba anchor arena full (32 slots, 6 staging)
# of anchors nobody could release: ``#1427 ARENA-CLAIM REFUSED statuses=[4]``
# x8, ``#1421 BACKUP-REFUSED why=mamba_claim`` on the chain nodes of the parked
# pdflip-8-79 / pdflip-8-82 (rid=None: a D tree's nodes carry no writer), the
# children ``parent_unbacked``, ``FLUSH-SPILL ... victim=none`` and
# ``PDFLIP-ANCHOR-LOST at=flush n=20`` incl. the park END anchors 49408 / 76032.
# The H19 rules never offer an untagged anchor (a D tree's anchors are all
# untagged), so the flush spill found no victim.
#
# The park's chain (every ancestor-or-self of the node a parked request's
# retraction ended at) outranks the anchors without park reference: its claim
# may spill one of those -- secured to L3 first, as every flush spill is --
# and the END node of the chain may also take a park-chain intermediate
# (shallowest first). Nothing outside a park is touched: no node carries the
# park mark, no chain exists, no rule below applies.

#: set by ``park_running`` on every request it retracts: the finish insert of
#: such a request marks the node it ended at (``pdflip_park_end``).
PARK_REQ_ATTR = "_pdflip_park_end_req"
#: formhp-parkmark-1101: set by ``Scheduler._pdflip_halt_retain`` (a client ABORT retaining its span) BEFORE the retaining insert: the mark that insert makes
#: is an abort mark and expires (``FLLIPER_PDFLIP_PARK_MARK_ABORT_S``); a retraction / flip park never sets it.
PARK_HALT_ATTR = "_pdflip_halt_abort"


def park_chain_ids(end_nodes: Iterable[object]) -> set:
    """``id()`` of every node on the root path (self included) of the marked
    park END nodes. A node that left the tree (no parent) is skipped."""
    out: set = set()
    for end in end_nodes:
        n = end
        while n is not None and getattr(n, "parent", None) is not None:
            if id(n) in out:
                break
            out.add(id(n))
            n = n.parent
    return out


def lane_of_node(node) -> int:
    """LANE-ANCHOR-RANK: the highest lane that finished through ``node``
    (``pdflip_lane``, stamped at the finish insert); 0 when untagged."""
    try:
        return max(0, int(getattr(node, "pdflip_lane", 0) or 0))
    except (TypeError, ValueError):
        return 0


def lane_filter(candidates: Iterable[OwnedAnchor], claimer_lane: Optional[int]) -> list:
    """LANE-ANCHOR-RANK: the candidates a claimer of ``claimer_lane`` may
    displace -- never an anchor of a higher lane. ``None`` = no lane rule."""
    cands = list(candidates)
    if claimer_lane is None:
        return cands
    return [a for a in cands if lane_of_node(a.node) <= int(claimer_lane)]


def pick_park_victim(candidates: Iterable[OwnedAnchor], *, chain_ids: set, claimer_is_end: bool,
                     claimer_lane: Optional[int] = None):
    """The anchor a park-chain claim may spill: a releasable one OFF the park
    chain, shallowest first (node id breaks the tie: the ranks' trees are
    replicas); for the END node of the chain, with none off the chain, the
    shallowest releasable park-chain INTERMEDIATE (never another END node).
    None = nothing may be spilled."""
    pool = [a for a in lane_filter(candidates, claimer_lane) if a.slots is not None]
    off = [a for a in pool if id(a.node) not in chain_ids]
    if not off and claimer_is_end:
        off = [a for a in pool if not getattr(a.node, "pdflip_park_end", False)]
    if not off:
        return None
    if claimer_lane is None:
        return min(off, key=lambda a: (a.depth, getattr(a.node, "id", 0)))
    return min(off, key=lambda a: (lane_of_node(a.node), a.depth, getattr(a.node, "id", 0)))


def pick_last_resort_victim(candidates: Iterable[OwnedAnchor], *, chain_ids: set,
                            claimer_lane: Optional[int] = None, protected: Optional[set] = None, lane_soft: bool = False,
                            census: Optional[dict] = None):
    """MAMBA-LAST-RESORT (``FLLIPER_PDFLIP_MAMBA_SPILL_LAST_RESORT``): the anchor a
    claim may spill when ``pick_foreign_victim`` / ``pick_park_victim`` found
    none -- every other slot of the arena holds a request's END or deepest
    anchor (NF int22, D TP0). The shallowest settled anchor OFF the
    claimer's park chain, node id breaking the tie (the ranks' trees are
    replicas); the caller secures its L3 copy first and releases it only when
    that worked. ``candidates`` come from ``tree_anchors`` with the END anchors
    offered (``slots`` None = still pinned: pending write, host lock, direct
    rows). None = nothing may be spilled.

    formhp-spillprotect-1101 (NF 230t: 3351 ``FLUSH-SPILL victim=none``, up to 64 of 64 anchors L3-secured and unshared, the turn end's anchor deferred
    and lost -> ~98k-token partial re-prefill of rid 6db7b32f, 374k of 81c6a95d): ``protected`` (the resume nodes of recent matches) go last. With
    ``lane_soft`` (the TURN-END claim) the lane rule is a preference, not an exclusion; the park chain stays a hard exclusion (TURNEND-1022 review R1-R4).
    Open suspicion, not proven: park marks never expire while their nodes live (14 on 230t, chains of 27..1158 nodes from the root), so most anchors
    of the 6 sessions may sit on a marked chain; ``census`` (optional dict) receives the counts of each filter (``pool_slots`` / ``pinned`` /
    ``park_out`` / ``lane_out`` / ``protected``) so the next boot's ``victim=none`` line names the filter that emptied the pool. Without ``lane_soft``
    (the sleep flush, park claims) the lane rule is hard and ``protected`` is the first tier."""
    cands = list(candidates)
    pool0 = [a for a in cands if a.slots is not None]
    pool = [a for a in pool0 if id(a.node) not in chain_ids]
    lane_ok = lane_filter(pool, claimer_lane)
    if census is not None:
        census.update(pool_slots=len(pool0), pinned=len(cands) - len(pool0), park_out=len(pool0) - len(pool),
                      lane_out=len(pool) - len(lane_ok), protected=len(protected or ()))
    # formhp-anchorl3-1101 (END_LAST): a turn-end (END) anchor is what the next turn of its session resumes from -- it leaves the host pool
    # after every intermediate anchor (those only shorten a resume), whatever their depths; inside each class the old order (shallowest first)
    end = (lambda a: 1 if getattr(a.node, "_pdflip_end_anchor", False) else 0) if _end_last_on() else (lambda a: 0)
    prot = protected or set()
    if lane_soft:
        # formhp-spillprotect-1101 (turn-end claims): the lane rule is a PREFERENCE (Form B runs with no lanes, but a lane >= 1 anchor must not leave the
        # turn end's own anchor deferred): off the park chain only (it stays a HARD exclusion -- TURNEND-1022 review R1-R4 pins it), then
        # unprotected, within the lane rule, END_LAST / lane / depth as before
        if not pool:
            return None
        lane_ids = {id(a.node) for a in lane_ok}
        key = (lambda a: (id(a.node) in prot, id(a.node) not in lane_ids, end(a), lane_of_node(a.node), a.depth, getattr(a.node, "id", 0)))
        return min(pool, key=key)
    if not pool:
        return None
    tiers = [[a for a in lane_ok if id(a.node) not in prot], [a for a in lane_ok if id(a.node) in prot]]
    for tier in tiers:
        if not tier:
            continue
        if claimer_lane is None:
            return min(tier, key=lambda a: (end(a), a.depth, getattr(a.node, "id", 0)))
        return min(tier, key=lambda a: (end(a), lane_of_node(a.node), a.depth, getattr(a.node, "id", 0)))
    return None


def _end_last_on() -> bool:
    """``FLLIPER_PDFLIP_ANCHOR_END_LAST`` (default on): intermediate anchors are displaced before any turn-end anchor."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_PDFLIP_ANCHOR_END_LAST.get())
    except Exception:  # noqa: BLE001 -- bare unit context
        import os

        return os.environ.get("FLLIPER_PDFLIP_ANCHOR_END_LAST", "1").strip().lower() not in ("0", "false", "off", "no")
