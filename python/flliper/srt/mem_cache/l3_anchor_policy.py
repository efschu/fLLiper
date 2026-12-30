"""L3ANCHOR-1102: spacing and eviction policy of the GDN mamba ANCHORS in L2/L3 (Form B, fLLiper).

THE METAL (02.11., strand 2 / 2b). ``/var/lib/flliper/l3/nf/l3-nextflash-...-42c1951087`` held 128 of its 150 GB cap as mamba
anchors: 1110 x ~115 MB (36 GDN layers x (SSM fp32 3145728 B + conv 61440 B)), 83 more quarantined as non-finite. The
L3 evictor is a plain LRU over stems: one 115 MB anchor costs as much cap as ~1800 KV pages of 64 KB, and it sorts
among them by recency only. Review 29: an anchor at every ~3.7k-token chunk depth is ~8.5 GB per 275k
conversation. Since 26a8d4108 (savepath) Form B publishes every chunk's KV to L2/L3 and tags NO chunk node as an anchor
(``chunk_anchor_hook`` answered False).

THE POLICY (the latest anchor per conversation plus one per ~16k tokens, intermediate anchors evicted
first, never the deepest valid anchor of a live prefix):

* ``grid_due`` -- WHICH chunk node becomes an anchor: the first chunk end that lies >= ``spacing`` tokens past the
  request's last anchor (its resume anchor, or its start). A refused claim is retried at the next chunk end.
* ``AnchorBook`` -- the LINEAGE of the anchors this process knows: ``hash -> (depth, nearest shallower anchor on the
  same path, children)``. A page hash is a chained hash of the whole prefix, so the L3 file names alone say nothing
  about which anchor lies under which; the scheduler thread that claims an anchor slot knows its tree path and notes
  it here (dict operations only, no I/O).
* eviction order (``LRUFileEvictor``), and it NEVER refuses a write because of anchors (review 50): (1) SURPLUS
  anchors first, oldest first -- an intermediate anchor with exactly one child whose removal leaves the gap between its
  neighbours <= ``spacing`` (so no restore point is ever more than one spacing apart because of an eviction); (2) the
  rest by plain LRU as before, with the LEAVES (anchors without a registered child = the deepest anchor of a path) skipped
  while anything else is evictable; (3) when nothing else is left, the leaves by LRU, oldest last access first (a named
  ``L3ANCHOR LEAF-EVICT`` line). Protection of a leaf only ORDERS the eviction. The one HARD protection: the deepest anchor
  of a request that is running or queued in the scheduler (``pin_live`` / ``release_live``, keyed by request id,
  released at ``cache_finished_req`` and the tree reset) is never a victim -- surplus pick, LRU and leaf pass all skip it.
  A queued request's resume anchor is pinned from the moment its L3 prefetch CLAIMS it (``note_prefetch_claim``,
  ``pin_prefetch``) until the prefetch ends, aborts, or the request finishes (``release_prefetch``).
* anchors the book does not know (written before this policy, or by another process) are plain LRU, as before.
* A fork anchor (>= 2 children) is never surplus: both branches resume from it.

RESTORE STAYS STATE-ALIGNED. This module changes only which L3 FILES exist. The restore extent is clamped to the
deepest anchor the match finds (``pp_admission_congruence.state_aligned_extent``, ``#1040 EXTENT STATE-ALIGN``): a
missing anchor lowers the extent (more tokens recomputed from the previous anchor), it never loads KV past a state
that is not there and never pairs a state with another position's key.

Switches (default ON): ``FLLIPER_FORMHP_L3_ANCHOR_POLICY=0`` (evictor side),
``FLLIPER_FORMHP_ANCHOR_SPACING_TOKENS`` (grid, default 16384; 0 = no chunk anchors). The grid and the stop anchor run
only on a Form B host rank (attention TP 1: ``tree.tp_world_size <= 1``); a TP>1 form never calls them.
"""
from __future__ import annotations

import logging
import os
import threading
import time
import weakref
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

POLICY_ENV = "FLLIPER_FORMHP_L3_ANCHOR_POLICY"
SPACING_ENV = "FLLIPER_FORMHP_ANCHOR_SPACING_TOKENS"
DEFAULT_SPACING = 16384
#: how many intermediates (oldest first) one surplus pick may examine -- bounded work under the evictor's lock
SURPLUS_SCAN = 64
#: a record without a file after this long is a ghost (see ``prune_unbound``)
UNBOUND_MAX_AGE_S = 3600.0
#: records kept at most (oldest touch leaves first)
BOOK_MAX = 65536
#: the book's journal inside the store directory (owner only)
JOURNAL_NAME = "L3_ANCHORS.jnl"
#: size of one GDN anchor blob of the production model (36 x (SSM fp32 + conv)); capacity arithmetic only
ANCHOR_BLOB_BYTES = 36 * (3145728 + 61440)

LINE = "L3ANCHOR"

#: P0D Fix 2 (points 1-2, never done for Form B; 230az: leaf_bytes=142.5 GB of a 135 GB target, leaf_evicted=0,
#: leaf_protected_skips=16446149).
#: Form B has no hand-over to D, so the soft protection of the deepest anchor of a path
#: never ended: 1234 leaves of dead conversations held the cap and every NEW file was evicted at the age of 0-2 s (S109-A5 wrote it again: 60-78 GB/min).
#:
#: THE RULE (L3 evictor): a leaf is soft-protected only while it was touched within LEAF_GRACE_S (its request lives, plus a grace for the
#: return / continuation of the conversation); older ones are ordinary LRU candidates (file position = last access). A fork (>= 2 children) stays
#: soft-protected until its children are gone. A running / queued request's deepest anchor and a prefetch pin stay HARD protected -- unchanged.
#: At most MAX_PER_PATH anchors per root-to-leaf path of the book's lineage: the shallowest single-child (inner, non-fork) ones beyond it go
#: first, ahead of the LRU (upstream ``--mamba-max-states-per-path``, 1417345f5f / ``_pdflip_cap_path_states`` on the L2 tree, group P only and
#: default off there). THE INVARIANT: anchors hold at most MAX_SHARE of the cap -- see ``max_share`` / ``AnchorBook.share_plan``.
#:
#: WHY ``surplus_picked`` WAS 0 (230az, 1234 leaves): ``is_surplus`` takes an inner anchor only when its removal leaves a gap to its neighbours
#: <= SPACING (16384). The anchors sit ON that 16k grid (``grid_due``), so removing one always opens 32768 > SPACING: on a grid-placed path no anchor
#: is ever "surplus" (the predicate only fires for anchors placed closer than the spacing). The surplus rule is kept for those; rule
#: (inner anchors beyond MAX_PER_PATH) is what takes grid anchors.
LEAF_GRACE_ENV = "FLLIPER_FORMHP_L3_ANCHOR_LEAF_GRACE_S"
#: 10 min: an agent loop's turn gap is seconds, a human's return to a conversation minutes; a conversation not touched for longer comes back as a
#: cold start whose next shallower anchor (or none) is what the read path falls back to anyway (``#1040 EXTENT STATE-ALIGN``). Negative = unbounded
#: (the behaviour before 0d), 0 = no soft protection.
DEFAULT_LEAF_GRACE_S = 600.0
MAX_PER_PATH_ENV = "FLLIPER_FORMHP_L3_ANCHOR_MAX_PER_PATH"
DEFAULT_MAX_PER_PATH = 4
#: THE INVARIANT: whenever the evictor must make room, the anchors' bytes
#: above ``MAX_SHARE x cap`` go first (oldest book time first, never a running / queued request's anchor, never one still inside its grace), ahead
#: of any KV / QSA page. 0.5 because an anchor restores nothing without the KV pages of its prefix (the KV pages ARE the prefix hit): at 230az the
#: anchors held 142.5 of 150 GB (0.95) and every new KV / QSA file was unlinked at the age of 0-2 s. Half the cap = 75 GB leaves >= 5.8 x the 12.9 GB
#: KV arena for pages and still holds ~650 conversations' end anchors (115 MB each) for return and continuation. <= 0 or >= 1 = off.
#: P0E "dead anchors first": an anchor whose KV prefix is not in L3 / L2 can never continue a conversation (the KV pages ARE the prefix hit) -- the
#: first thing the evictor takes, grace or not. Judged only for anchors untouched for DEAD_MIN_AGE_S (a prefix still on its way to L3 is not dead),
#: probed from the evictor's own index plus the L2 arenas (the tiers ``front_store.StorePresence`` asks), at most DEAD_SCAN_N anchors / DEAD_SCAN_MS per
#: plan refresh. 0 = off.
DEAD_ENV = "FLLIPER_FORMHP_L3_ANCHOR_DEAD_FIRST"
DEAD_MIN_AGE_ENV = "FLLIPER_FORMHP_L3_ANCHOR_DEAD_MIN_AGE_S"
DEFAULT_DEAD_MIN_AGE_S = 120.0
DEAD_SCAN_N = 256
DEAD_SCAN_S = 0.004
PROBE_SAMPLES = 8


def dead_first_on(env: Optional[Mapping[str, str]] = None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(DEAD_ENV, "1")).strip().lower() not in ("0", "false", "no", "off", "")


def dead_min_age_s(env: Optional[Mapping[str, str]] = None) -> float:
    env = os.environ if env is None else env
    try:
        return max(0.0, float(env.get(DEAD_MIN_AGE_ENV, "") or DEFAULT_DEAD_MIN_AGE_S))
    except (TypeError, ValueError):
        return DEFAULT_DEAD_MIN_AGE_S


#: p0g-churn (root fix, review anchorshare-review-1104): a finished turn writes its WHOLE chain to L2 at once (S108 TURN-END-L2, chain up to 179 nodes, up to 7 anchors on one
#: path) and the write-behind copies every anchor to L3 -- the path cap (MAX_PER_PATH) then takes the shallowest ones within a minute (230bh: 251 of 500 sampled mamba evictions
#: younger than 60 s, ~0.7 GB/min of 115 MB copies). The chain is known at the turn end, so the anchors the cap would take are not CLAIMED into the L2 arena at all (they stay
#: on the card as resume points; nothing is written, no arena slot is held for a copy that dies). Only the turn end's own chain: grid / stop anchors are leaves when they are
#: written and become excess only when the chain grows (not touched here). 0 = off.
THIN_TURNEND_ENV = "FLLIPER_FORMHP_L3_ANCHOR_THIN_TURNEND"
YOUNG_EVICT_S = 60.0

#: branchanchor-1104 (230bl e927864c9, ..._1104_120613.D.log, rid 2d0ff90c: ``S109R ANCHOR-DEVICE-READ depth=20800
#: how=branch_point_never_anchored`` -> ``PDFLIP-CLAIM-SHORT ... kv=1728 claimed=0 lost=1728 by=mamba`` -> ``[#928 anchor] REFUSING resume ...
#: next_state_point=NONE-ON-THIS-PATH`` -> ``FORMHP-REPREFILL ... matched=0 computed=120652``; 230bj the same chain rid bb79b839 at 11840):
#: L3 held 1728 KV pages of the path and not ONE anchor on it. The book knows a fork only from its own lineage (>= 2 later records noted it as
#: ``prev``); a branch point of the radix tree -- the shared head of several conversations, the node every new conversation with that head resumes
#: from -- is booked as an inner single-child record whenever the second chain's anchors were noted while it was absent (or adopted without a
#: line), and the path cap / share plan take exactly those first (230bl: ``POLICY-EVICT kind=path`` 20, ``kind=share`` 7 of the sampled lines).
#: The tree knows the fork (a node with >= 2 children): its anchor -- and the nearest anchor ABOVE a fork, the shared head's resume point -- is
#: booked as a fork (sticky ``fork_mark``, journaled): the path cap never takes it, the share plan only as its last resort, dead-first as before.
#: The branching point itself gets its state from the branching track that already exists (``mamba_branching_seqlen``, schedule_batch
#: ``_force_track_h``): 230bl ``MATCH-CENSUS-DEEP rid=4f1fdfd3 reached=20800 accepted=20800`` one minute after 2d0ff90c computed over it
#: (``#1423 INSERT-PLACED ... reg_depth=20800 reg_keylen=2368`` = 18432 + 2368). 0 = off.
FORK_BOOK_ENV = "FLLIPER_FORMHP_L3_ANCHOR_FORK_BOOK"
FORK_FE = "branch-anchor"
#: branchanchor v2 (review): the tree's fork mark is a BOUNDED preference, not a rank above age: a marked anchor is ordered as if touched ``FORK_BONUS_S`` later (6 h) in the share
#: plan and is soft-protected only that long after its last touch -- a head every new conversation reads is touched at each read hit and stays in front, a mark nobody has read for
#: 10 h goes before a returning conversation's resume anchor from 15 minutes ago.
FORK_BONUS_ENV = "FLLIPER_FORMHP_L3_ANCHOR_FORK_BONUS_S"
DEFAULT_FORK_BONUS_S = 21600.0
#: head / turn split of the fork instrument: a fork shallower than this many tokens is a shared head (system prompt), a deeper one a turn boundary of one conversation
FORK_HEAD_DEPTH = 32768


def fork_bonus_s(env: Optional[Mapping[str, str]] = None) -> float:
    env = os.environ if env is None else env
    try:
        return max(0.0, float(env.get(FORK_BONUS_ENV, "") or DEFAULT_FORK_BONUS_S))
    except (TypeError, ValueError):
        return DEFAULT_FORK_BONUS_S


def fork_book_on(env: Optional[Mapping[str, str]] = None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(FORK_BOOK_ENV, "1")).strip().lower() not in ("0", "false", "no", "off", "")


def branch_fe(kind: str, tokens: int = 0) -> None:
    """FEATURE-EFFECT ``branch-anchor`` (Grundregel 02.11.): ``never_anchored`` = a resume refused at a branch point no tier held a state for
    (S109R ``how=branch_point_never_anchored``; its depth is an UPPER bound of the tokens computed again -- a shallower state may have served part),
    ``fork_hits`` = an L3 read hit on a fork-booked
    anchor (its depth = tokens a new branch did NOT compute), ``booked`` / ``head_marked`` = device forks / shared-head anchors booked as forks,
    ``kept`` = a fork-booked anchor the path cap would have taken. Soll: never_anchored -> 0 per window; saved tokens per hour from fork_hits."""
    try:
        from flliper.srt import feature_effect as fe

        if FORK_FE not in fe._FEATURES:
            def _v(f, win_s):
                c = f.counters
                miss, lost = int(c.get("never_anchored", 0)), int(c.get("depth_upper", 0))
                hits, saved = int(c.get("fork_hits", 0)), int(c.get("saved_tokens", 0))
                per_h = 3600.0 / max(1.0, float(win_s))
                extra = ("never_anchored=%d lost_tokens_max=%d fork_hits=%d saved_tokens_per_h=%.0f booked=%d (head=%d turn=%d) head_marked=%d (head=%d turn=%d) kept=%d"
                         % (miss, lost, hits, saved * per_h, int(c.get("booked", 0)), int(c.get("booked_head", 0)), int(c.get("booked_turn", 0)),
                            int(c.get("head_marked", 0)), int(c.get("head_marked_head", 0)), int(c.get("head_marked_turn", 0)), int(c.get("kept", 0))))
                if miss:
                    return "IMPL_GAP", "%d resume(s) refused at a never-anchored branch point (at most %d tokens computed again)" % (miss, lost), extra
                return "OK", "no never-anchored branch point refused a resume; %d fork-booked anchor hit(s)" % hits, extra

            fe.register(FORK_FE, "never_anchored_refusals_per_window", 0.0, 0.0, cost="fork_anchors_kept_out_of_the_path_cap_115MB_each",
                        lower_is_better=True, physics_src="0(every_shared_head_keeps_one_resume_point)", verdict_fn=_v)
        fe.count(FORK_FE, kind)
        if kind in ("booked", "head_marked") and tokens:                 # branchanchor v2: shared heads and turn boundaries apart (the marks pile up along long conversations)
            fe.count(FORK_FE, kind + ("_head" if int(tokens) < FORK_HEAD_DEPTH else "_turn"))
            tokens = 0
        if tokens:
            fe.count(FORK_FE, {"never_anchored": "depth_upper", "fork_hits": "saved_tokens"}.get(kind, kind + "_tokens"), float(tokens))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def thin_turnend_on(env: Optional[Mapping[str, str]] = None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(THIN_TURNEND_ENV, "1")).strip().lower() not in ("0", "false", "no", "off", "")


def thin_turnend_doomed(items: List[Tuple[bool, bool]], cap: int) -> List[int]:
    """Indices (into ``items``, ascending) of the claim candidates of one turn-end chain the L3 path cap would take at once. ``items`` = EVERY anchor of the chain in path
    order, shallowest first, in ANY copy state (on the card, L2 copy, booked L3 record, not dead): ``(is_candidate, protected)`` -- a candidate is an anchor that would be
    claimed into L2 now (device state, no copy); protected = a fork / end anchor / running request's anchor, which the cap never takes. A candidate is doomed when it is not
    protected and at least ``cap`` UNPROTECTED anchors lie deeper (the deepest never; protected deeper anchors do not count: conservative -- the evictor counts every anchor
    of the path, so the doomed set is a subset of ``AnchorBook.excess_plan``'s). The same count decides the release of a node marked earlier: fewer than ``cap`` unprotected
    anchors deeper = free again; the copies of the kept deeper anchors count, so a short follow-up turn does not free what the cap would take at once. ``cap`` <= 0: nothing."""
    cap = int(cap)
    out: List[int] = []
    if cap <= 0:
        return out
    deeper = 0                          # unprotected anchors deeper than the one looked at (walk from the deepest)
    for i in range(len(items) - 1, -1, -1):
        cand, prot = items[i]
        if cand and not prot and deeper >= cap:
            out.append(i)
        if not prot:
            deeper += 1
    out.reverse()
    return out


def churn_fe() -> None:
    """Register FEATURE-EFFECT ``p0g-churn`` (idempotent; called by the turn end and by the evictor, whichever comes first): ``anchors_written`` (copies the write-behind made),
    ``thinned`` (anchors NOT claimed into L2 because the path cap would take them), ``immediately_evicted`` (a mamba copy the evictor took within ``YOUNG_EVICT_S``),
    ``wasted_gb_per_min``. Soll: immediately_evicted ~ 0 (230bh: 251 of 500 sampled mamba evictions younger than 60 s)."""
    try:
        from flliper.srt import feature_effect as fe

        if "p0g-churn" in fe._FEATURES:
            return

        def _v(f, win_s):
            c = f.counters
            w, th, ey = int(c.get("written", 0)), int(c.get("thinned", 0)), int(c.get("evicted_young", 0))
            rl, ac = int(c.get("released", 0)), int(c.get("at_claim", 0))
            gbm = float(c.get("young_bytes", 0.0)) / 1e9 / max(1e-9, win_s / 60.0)
            extra = "anchors_written=%d thinned=%d released=%d immediately_evicted=%d wasted_gb_per_min=%.2f at_claim=%d" % (w, th, rl, ey, gbm, ac)
            if ey > max(1, 0.1 * w):
                return "IMPL_GAP", "%d of %d copied anchors were taken again within %.0f s" % (ey, w, YOUNG_EVICT_S), extra
            return "OK", "%d copied anchor(s) taken again within %.0f s, %d thinned before the copy, %d released" % (ey, YOUNG_EVICT_S, th, rl), extra

        fe.register("p0g-churn", "anchors_evicted_within_60s_per_window", 0.0, 0.0, cost="one_chain_walk_per_turn_end", lower_is_better=True,
                    physics_src="0(an_anchor_the_cap_takes_at_once_is_not_claimed)", verdict_fn=_v)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


MAX_SHARE_ENV = "FLLIPER_FORMHP_L3_ANCHOR_MAX_SHARE"
DEFAULT_MAX_SHARE = 0.5


def max_share(env: Optional[Mapping[str, str]] = None) -> float:
    env = os.environ if env is None else env
    raw = env.get(MAX_SHARE_ENV, "")
    if raw is None or str(raw).strip() == "":
        return DEFAULT_MAX_SHARE
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_MAX_SHARE
    return v if 0.0 < v < 1.0 else 0.0


def leaf_grace_s(env: Optional[Mapping[str, str]] = None) -> float:
    env = os.environ if env is None else env
    raw = env.get(LEAF_GRACE_ENV, "")
    if raw is None or str(raw).strip() == "":
        return DEFAULT_LEAF_GRACE_S
    try:
        return float(raw)
    except (TypeError, ValueError):
        return DEFAULT_LEAF_GRACE_S


def max_per_path(env: Optional[Mapping[str, str]] = None) -> int:
    env = os.environ if env is None else env
    raw = env.get(MAX_PER_PATH_ENV, "")
    if raw is None or str(raw).strip() == "":
        return DEFAULT_MAX_PER_PATH
    try:
        return max(0, int(float(raw)))
    except (TypeError, ValueError):
        return DEFAULT_MAX_PER_PATH


def _truthy(v, default=True) -> bool:
    if v is None or str(v).strip() == "":
        return default
    return str(v).strip().lower() not in ("0", "false", "no", "off")


def policy_on(env: Optional[Mapping[str, str]] = None) -> bool:
    env = os.environ if env is None else env
    return _truthy(env.get(POLICY_ENV), True)


def spacing_tokens(env: Optional[Mapping[str, str]] = None) -> int:
    env = os.environ if env is None else env
    try:
        return max(0, int(float(env.get(SPACING_ENV, "") or DEFAULT_SPACING)))
    except (TypeError, ValueError):
        return DEFAULT_SPACING


def grid_due(depth_end: int, last_anchor_depth: int, spacing: int) -> bool:
    """Is the chunk ending at ``depth_end`` the next anchor of a request whose last anchor is at
    ``last_anchor_depth``? True when it lies >= ``spacing`` tokens past it. ``spacing <= 0``: never."""
    return spacing > 0 and int(depth_end) - int(last_anchor_depth) >= int(spacing)


# ---- RULE HOLD (formhp-linec-1112, hf7d3 -> hf7d6) ----
# The tree decides which anchors a path KEEPS (mamba_ckpt_utils.pdflip_pick_kept); the L3 policy below knew only the other direction (mark_capped: "taken"). hf7d3: 3136 policy takes against 3198 anchors written, the
# arena held 128 anchors the L3 had already dropped (L3-LRU-TOOK-L2-PAGE n=1024). Now the tree tells the book what it KEEPS, per session and role, and the evictor treats those anchors as protected:
#   * the mark lasts until the tree TAKES the anchor (mark_capped) or the session is untouched for ``rule_ttl_s`` -- NOT when the anchor leaves the tree (after a DISPLACE / L2 evict the L3 file is the only copy);
#   * it is journaled like the fork mark (R / U lines): a boot with old stock keeps its holders; restored sessions are ordered by the file mtimes (the last touch), not "old stock first";
#   * a hard ceiling S_prot_max = min(RULE_MAX_SHARE, 0.6) x cap: above it the sessions are protected newest-touch first, inside a session N-1, end node, backup, chunk (the p0d invariant "the L3 never fills with anchors" stays);
#   * a mark is a ref-counted set per session (a shared piece held by two paths is held by two sessions);
#   * dead anchors go BEFORE rule holders; the plain LRU, surplus, path and share plans skip rule holders; the last resort releases the OLDEST session's lowest role first (chunk, backup, end node, N-1) and
#     retries -- a new write is never refused for an older protected anchor.
RULE_ENV = "FLLIPER_FORMHP_L3_RULE_HOLD"
RULE_MAX_SHARE_ENV = "FLLIPER_FORMHP_L3_RULE_MAX_SHARE"
RULE_TTL_ENV = "FLLIPER_FORMHP_L3_RULE_TTL_S"
RULE_MAX_SHARE_CEILING = 0.6
DEFAULT_RULE_TTL_S = 43200.0
#: protection priority inside a session (first = protected longest, released last)
RULE_ROLES = ("n1", "final", "backup", "chunk")
#: the size counted for a held anchor whose file size is not known yet (an anchor claim in flight)
RULE_DEFAULT_BYTES = 115458048


def rule_on(env: Optional[Mapping[str, str]] = None) -> bool:
    env = os.environ if env is None else env
    return _truthy(env.get(RULE_ENV), True) and policy_on(env)


def rule_max_share(env: Optional[Mapping[str, str]] = None) -> float:
    env = os.environ if env is None else env
    try:
        v = float(env.get(RULE_MAX_SHARE_ENV, "") or RULE_MAX_SHARE_CEILING)
    except (TypeError, ValueError):
        v = RULE_MAX_SHARE_CEILING
    return min(RULE_MAX_SHARE_CEILING, max(0.01, v))


def rule_ttl_s(env: Optional[Mapping[str, str]] = None) -> float:
    env = os.environ if env is None else env
    try:
        return float(env.get(RULE_TTL_ENV, "") or DEFAULT_RULE_TTL_S)
    except (TypeError, ValueError):
        return DEFAULT_RULE_TTL_S


class _Rec:
    __slots__ = ("depth", "prev", "children", "t", "stem", "probe", "dead", "adopted", "fork_mark")

    def __init__(self, depth: int, prev: Optional[str], t: float):
        self.depth = int(depth)
        self.prev = prev
        self.children: set = set()
        self.t = float(t)
        self.stem: Optional[str] = None
        self.probe: Optional[tuple] = None   # P0E: page hashes sampled along the anchor's path (memory only; None = only the end page is known)
        self.dead: bool = False              # P0E: the KV prefix of this anchor is not (fully) in L3 / L2 -- it can never resume
        self.adopted: bool = False           # anchorshare: a file the book had no record of (depth / lineage unknown), taken in so the policy counts and orders it
        self.fork_mark: bool = False         # branchanchor-1104: the TREE called it a fork (a branch point / the shared head above one), whatever the book's lineage says

    def forkish(self) -> bool:
        """branchanchor-1104: a fork of the book's lineage (>= 2 children) or one the tree booked as such."""
        return len(self.children) >= 2 or self.fork_mark

    def soft_fork(self, now: float) -> bool:
        """branchanchor v2: a lineage fork (>= 2 children), or a tree-booked one only within ``FORK_BONUS_S`` of its last touch (the mark is a bounded preference)."""
        return len(self.children) >= 2 or (self.fork_mark and (now - self.t) < fork_bonus_s())


def key_of_stem(stem: str) -> str:
    """The page hash of a state stem (``{hash}.mamba{sfx}``): everything before the first dot."""
    return stem.partition(".")[0]


class AnchorBook:
    """The anchors' lineage (see the module docstring). Thread-safe (one lock, never held across a call out)."""

    def __init__(self, clock=time.time):
        self._lock = threading.RLock()
        self._recs: "OrderedDict[str, _Rec]" = OrderedDict()   # oldest touch first
        self._live: Dict[str, str] = {}                        # request id -> key of its deepest anchor (hard protection)
        self._pf_t: Dict[str, Tuple[float, Optional[float]]] = {}   # "pf:<rid>" -> (claim time, prefetch timeout)
        self.stale_released = 0
        self._clock = clock
        self._jfd: Optional[int] = None
        self._jpath: Optional[str] = None
        self._jlines = 0
        self.noted = 0
        self.forgotten = 0
        self.surplus_picked = 0
        self.leaf_protected_skips = 0
        self.leaf_evicted = 0
        self._by_page: Dict[str, set] = {}   # P0E: page hash (the end page = the key, and the sampled path pages) -> keys of the anchors that stand on it
        self.cascaded = 0
        self.adopted_n = 0
        self.adopted_commit_n = 0
        self.fork_marked = 0
        self.fork_kept = 0
        self._fork_kept_keys: set = set()    # branchanchor v2: the marked anchors already counted as ``kept`` (a plan renewal counts each once)
        self._cap_kept_keys: "OrderedDict[str, None]" = OrderedDict()     # formhp-hf6z-1112 ((a), review B1): chunk anchors the tree's cap released on device + L2 only -- their FILE stays; the path rule (``excess_plan``) neither counts nor takes them
        self._capped: Dict[str, float] = {}  # ankerlimit-1110 (key -> time marked): keys the TREE's per-path cap took (group D): their FILE goes as soon as no pin / claim holds it (``capped_keys``)
        # RULE HOLD (see the block above the record class)
        self._rule: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()   # session -> {"t": last touch, "keys": {key: role}}, oldest touch first
        self._rule_by_key: Dict[str, Dict[str, str]] = {}                # key -> {session: role} (a shared piece: several sessions)
        self._rule_eff: frozenset = frozenset()                           # the keys PROTECTED now (the ceiling applied)
        self._rule_eff_t = 0.0
        self._rule_dirty = True
        self._rule_cfg: Optional[Tuple[Any, Any]] = None                  # (size_of(stem) -> bytes | None, cap_bytes() -> int), set by the store owner's evictor
        self.rule_stats: Dict[str, Any] = {"sets": 0, "held_set": 0, "unheld": 0, "capped_clear": 0, "expired_sessions": 0, "ceiling_takes": 0, "released_steps": 0, "released_keys": 0,
                                           "restored": 0, "skips": 0, "page_skips": 0, "dead_under_rule": 0, "prot_bytes": 0, "n_sess": 0, "n_prot": 0, "n_held": 0, "unprotected_sessions": 0}

    # ----------------------------------------------------------------------------------- scheduler-thread side
    def note(self, key: str, depth: int, prev: Optional[str] = None, now: Optional[float] = None, probe: Optional[tuple] = None,
             fork: bool = False) -> None:
        """An anchor of ``key`` (the node's last page hash) at token ``depth``; ``prev`` = the nearest registered
        anchor above it on the same path (None = none known). ``fork`` (branchanchor-1104): the tree's node is a branch point -- booked as a fork
        (sticky). Idempotent."""
        if not key:
            return
        t = self._clock() if now is None else now
        with self._lock:
            r = self._recs.get(key)
            if r is not None:
                if fork and not r.fork_mark and fork_book_on():
                    r.fork_mark = True
                    self.fork_marked += 1
                    self._journal("N", key, int(r.depth), r.prev or "-", r.t, "fork")
                r.t = t
                if probe and not r.probe:
                    r.probe = probe
                    self._index_pages(key, probe)
                if r.adopted and depth > 0:       # anchorshare: the real claim arrived after the file was adopted -- depth and lineage are known now
                    r.depth, r.adopted = int(depth), False
                    if prev is not None and prev in self._recs and prev != key and r.prev is None:
                        r.prev = prev
                        self._recs[prev].children.add(key)
                    self._journal("N", key, int(depth), r.prev or "-", t, *(("fork",) if r.fork_mark else ()))
                self._recs.move_to_end(key)
                return
            if prev is not None and prev not in self._recs:
                prev = None
            r = _Rec(depth, prev, t)
            r.probe = probe or None
            if fork and fork_book_on():
                r.fork_mark = True
                self.fork_marked += 1
            self._index_pages(key, r.probe)
            self._recs[key] = r
            if prev is not None:
                self._recs[prev].children.add(key)
            self.noted += 1
            self._journal("N", key, int(depth), prev or "-", t, *(("fork",) if r.fork_mark else ()))
            while len(self._recs) > BOOK_MAX:
                self.forget(next(iter(self._recs)))

    def mark_fork(self, key: str) -> bool:
        """branchanchor-1104: book an existing record as a fork (the nearest anchor above a branch point of the tree: the resume point the shared
        head offers every branch). True when it was newly marked."""
        if not key or not fork_book_on():
            return False
        with self._lock:
            r = self._recs.get(key)
            if r is None or r.fork_mark:
                return False
            r.fork_mark = True
            self.fork_marked += 1
            self._journal("N", key, int(r.depth), r.prev or "-", r.t, "fork")
            return True

    def _index_pages(self, key: str, probe) -> None:
        bp = self._by_page
        bp.setdefault(key, set()).add(key)
        for h in (probe or ()):
            bp.setdefault(h, set()).add(key)

    def page_gone(self, page_hash: str) -> int:
        """P0E cascade (invariant I2): the L3 evictor took the KV (or index) page of ``page_hash`` -- every anchor standing on it (its end page, or a
        sampled page of its path) can no longer continue: marked dead (the evictor takes it first; the verdict is judged again at the unlink, a page the
        write-behind brings back revives it). Returns how many anchors turned dead. O(1) for a page no anchor stands on."""
        keys = self._by_page.get(page_hash)
        if not keys:
            return 0
        n = 0
        with self._lock:
            for k in list(keys):
                r = self._recs.get(k)
                if r is not None and not r.dead:
                    r.dead = True
                    n += 1
            self.cascaded += n
        return n

    def adopt(self, key: str, stem: str, mtime: Optional[float] = None, source: str = "commit") -> bool:
        """anchorshare: take in an anchor FILE the book has no record of (written before the book, by a path that never noted it, a journal lost at a boot): a leaf of
        unknown depth, last touch = the file's mtime, stem bound. The quota (share of the cap), the dead-anchor judgement and the oldest-first order then count and order it like
        any other anchor -- without it ``L3-HEALTH anchor_share`` read 0.73 while the book (and so the quota, 0.50 of the cap) saw 0.34. False when it is known already."""
        if not key or not stem:
            return False
        with self._lock:
            if key in self._recs or len(self._recs) >= BOOK_MAX:
                return False
            r = _Rec(0, None, self._clock() if mtime is None else float(mtime))
            r.stem, r.adopted = stem, True
            self._recs[key] = r
            self._index_pages(key, None)
            self.adopted_n += 1
            if source == "commit":
                self.adopted_commit_n += 1   # the live source: an anchor reached L3 without a note() (turn-end L2 chain, K15 save, H19, spill victim ...)
            self._journal("N", key, 0, "-", r.t)
        return True

    def nearest_registered(self, keys_up: Iterable[str]) -> Optional[str]:
        """The first of ``keys_up`` (the path's page hashes, deepest ancestor first) the book knows."""
        recs = self._recs
        for k in keys_up:
            if k in recs:
                return k
        return None

    def booked_live_many(self, keys) -> List[bool]:
        """``booked_live`` for a list of keys under ONE lock hold (the turn end asks for a whole chain)."""
        recs = self._recs
        with self._lock:
            out = []
            for k in keys:
                r = recs.get(k)
                out.append(r is not None and not r.dead)
            return out

    def booked_state(self, key) -> Tuple[bool, bool]:
        """p0g-churn v5, ONE counting rule for the evictor and for thin: ``(live, protected)`` -- the book holds a record of ``key`` that is not dead, and the evictor gives it NO
        cap slot (``excess_plan``): a fork of the lineage (>= 2 children) or one the tree booked (``fork_mark``), or an anchor pinned hard (a running / queued request, a prefetch
        in flight: ``_live``). Thin counts such an anchor as PROTECTED, never as a deeper unprotected one -- the same set, so thin drops a subset of what the evictor takes."""
        with self._lock:
            r = self._recs.get(key)
            if r is None or r.dead:
                return (False, False)
            return (True, r.forkish() or any(v == key for v in self._live.values()))

    def booked_state_many(self, keys) -> List[Tuple[bool, bool]]:
        """``booked_state`` for a list of keys under ONE lock hold (the turn end asks for a whole chain)."""
        recs = self._recs
        with self._lock:
            hard = set(self._live.values())
            out = []
            for k in keys:
                r = recs.get(k)
                out.append((False, False) if r is None or r.dead else (True, r.forkish() or k in hard))
            return out

    def booked_live(self, key) -> bool:
        """p0g-churn: the book holds a record of ``key`` that is not dead (an anchor of the path that has, or is about to have, an L3 copy)."""
        with self._lock:
            r = self._recs.get(key)
            return r is not None and not r.dead

    def __contains__(self, key) -> bool:
        return key in self._recs

    def __len__(self) -> int:
        return len(self._recs)

    # ------------------------------------------------------------------------------------------ evictor side
    def bind_stem(self, key: str, stem: str) -> None:
        r = self._recs.get(key)
        if r is not None and r.stem != stem:
            r.stem = stem

    # ---- ankerlimit-1110: the tree's per-path cap (group D / Form B) took this anchor: its file is NOT kept
    def mark_capped(self, key: str) -> None:
        """The tree's per-path cap (``UnifiedRadixCache._pdflip_cap_path_states``, group D) released this anchor's copies: the L3 file goes too, as soon as
        no pin / claim holds it (``LRUFileEvictor.drop_capped``, driven by the tree's cap drain). A key only; the stem is looked up when it is dropped."""
        if key:
            with self._lock:
                self._capped[str(key)] = self._clock()
            self.clear_rule_key(str(key))     # the tree took it: it is no longer a rule holder (the tree's own take is the one thing that ends the mark)

    def unmark_capped(self, key: str) -> None:
        """The anchor is an anchor again (an insert re-anchored the node): its file stays."""
        with self._lock:
            self._capped.pop(str(key), None)
            self._cap_kept_keys.pop(str(key), None)   # an anchor again: the path rule counts it like any other

    def mark_cap_kept(self, key: str) -> None:
        """(a), review B1 of 7503adc068: the tree's per-path cap released this CHUNK anchor on the device and in L2 only and left its L3 file. The book's path rule
        (``excess_plan``, FLLIPER_FORMHP_L3_ANCHOR_MAX_PER_PATH) takes the SHALLOWEST inner anchors of a chain first -- kept chunk anchors would lengthen the chain, the previous round's N-1 / backup
        files would fall first and the chunk anchors themselves be deleted again right after their write (the 230bh write-delete loop). A cap-kept anchor therefore occupies NO slot and is never taken
        by the path rule, like a fork; it goes only through the normal LRU / share plan. A key only. Bounded by BOOK_MAX with the OLDEST mark leaving first (review of linec: a wholesale
        clear at the bound would bring the 230bh write-delete loop back for every kept anchor at once)."""
        if key:
            with self._lock:
                k = str(key)
                self._cap_kept_keys.pop(k, None)
                self._cap_kept_keys[k] = None
                while len(self._cap_kept_keys) > BOOK_MAX:
                    self._cap_kept_keys.popitem(last=False)

    def cap_kept(self, key: str) -> bool:
        return str(key) in self._cap_kept_keys

    def cap_kept_census(self, size_of) -> Tuple[int, int]:
        """(files present, bytes) of the cap-kept anchors the store holds -- the REAL growth the keep costs on L3 (``size_of(stem)`` = the evictor's size lookup; None = no file)."""
        n = b = 0
        with self._lock:
            for k in list(self._cap_kept_keys):
                r = self._recs.get(k)
                if r is None or r.stem is None:
                    continue
                sz = size_of(r.stem)
                if sz is not None:
                    n += 1
                    b += int(sz)
        return n, b

    def capped_keys(self) -> List[Tuple[str, Optional[str]]]:
        """``[(key, stem or None)]`` of the capped anchors still waiting (copy; the stem is the book's, None = the file was not seen yet). A mark whose file
        never showed up (the anchor was never written) expires after ``UNBOUND_MAX_AGE_S``."""
        with self._lock:
            now = self._clock()
            for k in [k for k, t in self._capped.items() if now - t > UNBOUND_MAX_AGE_S]:
                self._capped.pop(k, None)
            return [(k, (self._recs[k].stem if k in self._recs else None)) for k in self._capped]

    def touch(self, key: str, now: Optional[float] = None) -> None:
        """A read hit / rewrite of the anchor's file: it is live again. Lock-free miss for every non-anchor."""
        if key not in self._recs:
            return
        t = self._clock() if now is None else now
        hit = 0
        with self._lock:
            r = self._recs.get(key)
            if r is not None:
                r.t = t
                self._recs.move_to_end(key)
                if r.fork_mark:
                    hit = max(1, int(r.depth))
        if hit:
            branch_fe("fork_hits", hit)   # branchanchor-1104: a read hit on a fork-booked anchor (outside the book lock)

    # ----------------------------------------------------------------------------------------- RULE HOLD API
    def configure_rule(self, size_of, cap_bytes) -> None:
        """The store owner's evictor: ``size_of(stem)`` (the LRU's size of a file, None = unknown) and ``cap_bytes()`` (the store's cap) -- what the ceiling is measured against."""
        self._rule_cfg = (size_of, cap_bytes)
        self._rule_dirty = True

    def set_rule(self, session: str, held: Mapping[str, str], now: Optional[float] = None) -> int:
        """The tree's cap run decided what the path of ``session`` KEEPS: ``held`` = {anchor key (the node's last page hash): role in RULE_ROLES}. The session's set is REPLACED (what the tree no longer keeps -- the running
        round's chunk anchors after the round -- leaves the set); the session's touch is now. Journaled (R / U). Returns the number of keys held by the session after the call."""
        if not session or not rule_on():
            return 0
        t = self._clock() if now is None else float(now)
        with self._lock:
            sess = self._rule.get(session)
            old = dict(sess["keys"]) if sess is not None else {}
            new = {str(k): (r if r in RULE_ROLES else "backup") for k, r in held.items() if k}
            for k, r in new.items():
                if old.get(k) != r:
                    self._rule_by_key.setdefault(k, {})[session] = r
                    self._journal("R", k, session, r, t)
                    self.rule_stats["held_set"] += 1
            for k in old:
                if k not in new:
                    d = self._rule_by_key.get(k)       # A1 (review 12.11.): never through ``_rule_unhold_locked`` here -- it drops the session at its last key and the
                    if d is not None:                  # ``move_to_end`` below then raised for a replacement set that shares no key with the old one
                        d.pop(session, None)
                        if not d:
                            self._rule_by_key.pop(k, None)
                    self._journal("U", k, session)
                    self.rule_stats["unheld"] += 1
            if new:
                if sess is None:
                    sess = self._rule[session] = {"t": t, "keys": {}}
                sess["keys"] = new
                sess["t"] = t
                self._rule.move_to_end(session)
            elif sess is not None:
                self._rule.pop(session, None)
            self.rule_stats["sets"] += 1
            self._rule_dirty = True
            return len(new)

    def _rule_unhold_locked(self, session: str, key: str) -> None:
        d = self._rule_by_key.get(key)
        if d is not None:
            d.pop(session, None)
            if not d:
                self._rule_by_key.pop(key, None)
        sess = self._rule.get(session)
        if sess is not None:
            sess["keys"].pop(key, None)
            if not sess["keys"]:
                self._rule.pop(session, None)

    def _rule_clear_key_locked(self, key: str, journal: bool = True) -> int:
        d = self._rule_by_key.get(key)
        if not d:
            return 0
        n = len(d)
        for session in list(d):
            self._rule_unhold_locked(session, key)
        if journal:
            self._journal("U", key, "*")
        self._rule_dirty = True
        return n

    def clear_rule_key(self, key: str) -> int:
        """The tree TOOK this anchor (``mark_capped``): every session's hold on it ends (the one event that ends a mark besides the session's TTL)."""
        if not key or not self._rule_by_key:
            return 0
        with self._lock:
            n = self._rule_clear_key_locked(str(key))
            self.rule_stats["capped_clear"] += n
            return n

    def rule_refresh(self, now: Optional[float] = None, force: bool = False) -> frozenset:
        """The keys PROTECTED now: the sessions untouched for ``rule_ttl_s`` expire; the rest are protected newest-touch first, inside a session in RULE_ROLES order (N-1, end node, backup, chunk), until the ceiling
        ``min(RULE_MAX_SHARE, 0.6) x cap`` is reached -- a key above it is NOT protected (counted: ``ceiling_takes``). A shared key is counted once. O(held keys), cached for 2 s unless the sets changed."""
        now = self._clock() if now is None else float(now)
        if not force and not self._rule_dirty and now - self._rule_eff_t < 2.0:
            return self._rule_eff
        with self._lock:
            ttl = rule_ttl_s()
            for sess_id in [sid for sid, sv in self._rule.items() if ttl > 0 and now - sv["t"] > ttl]:
                for k in list(self._rule[sess_id]["keys"]):
                    self._rule_unhold_locked(sess_id, k)
                    self._journal("U", k, sess_id)
                self.rule_stats["expired_sessions"] += 1
            size_of, cap_fn = self._rule_cfg if self._rule_cfg is not None else (None, None)
            try:
                cap = int(cap_fn()) if cap_fn is not None else 0
            except Exception:  # noqa: BLE001
                cap = 0
            budget = int(rule_max_share() * cap) if cap > 0 else None
            prot: set = set()
            used = 0
            ceil_takes = 0
            unprot_sess = 0
            for sess_id in reversed(list(self._rule.keys())):          # newest touch first
                keys = self._rule[sess_id]["keys"]
                over = False
                for role in RULE_ROLES:
                    for k, r in keys.items():
                        if r != role or k in prot:
                            continue
                        rec = self._recs.get(k)
                        sz = 0                               # A5 (review 12.11.): only a hold WITH a file costs ceiling; a hold whose file is not (yet) there protects the name for free
                        if rec is not None and rec.stem is not None:
                            sz = RULE_DEFAULT_BYTES
                            if size_of is not None:
                                try:
                                    got = size_of(rec.stem)
                                    sz = int(got) if got else 0
                                except Exception:  # noqa: BLE001
                                    sz = RULE_DEFAULT_BYTES
                        if budget is not None and used + sz > budget:
                            ceil_takes += 1
                            over = True
                            continue
                        prot.add(k)
                        used += sz
                if over:
                    unprot_sess += 1
            self._rule_eff = frozenset(prot)
            self._rule_eff_t = now
            self._rule_dirty = False
            st = self.rule_stats
            st["prot_bytes"], st["n_sess"], st["n_prot"], st["n_held"] = used, len(self._rule), len(prot), len(self._rule_by_key)
            st["unprotected_sessions"] = unprot_sess
            st["ceiling_takes"] += ceil_takes
            st["dead_under_rule"] = sum(1 for k in prot if (self._recs.get(k) is not None and self._recs[k].dead))
            return self._rule_eff

    def rule_held(self, key: str) -> bool:
        """Is this anchor protected by the tree's rule NOW (the ceiling applied)? One set lookup after the cached refresh."""
        if not self._rule_by_key and not self._rule:
            return False
        return key in self.rule_refresh()

    def rule_page_held(self, page_hash: str) -> bool:
        """Does a protected anchor stand on this page (its end page or a sampled page of its path, ``_by_page``)? -- the KV pages of protected paths go after unprotected KV in the LRU (best effort: the sample)."""
        if not self._rule:
            return False
        ks = self._by_page.get(page_hash)
        if not ks:
            return False
        eff = self.rule_refresh()
        return any(k in eff for k in ks)

    def release_oldest_rule_step(self) -> Optional[Tuple[str, str, int, int]]:
        """The LAST RESORT (the store needs room and nothing unprotected is left): the OLDEST session that protects something gives up its lowest role first (chunk, then backup, end node, N-1 last).
        Only keys that are PROTECTED now (``rule_refresh``: under the ceiling) and have a FILE count -- a step that frees no bytes is never taken (A2, review 12.11.: no protection given up for nothing). Returns
        ``(session, role, keys released, bytes those files hold)`` or None when no session protects a file. A new write is never refused for an older protected anchor: the caller retries after each step."""
        eff = self.rule_refresh()
        size_of = self._rule_cfg[0] if self._rule_cfg is not None else None
        with self._lock:
            for sess_id, sv in self._rule.items():                  # oldest touch first
                keys = sv["keys"]
                for role in reversed(RULE_ROLES):
                    ks, nbytes = [], 0
                    for k, r in keys.items():
                        if r != role or k not in eff:
                            continue
                        rec = self._recs.get(k)
                        if rec is None or rec.stem is None:
                            continue
                        sz = RULE_DEFAULT_BYTES
                        if size_of is not None:
                            try:
                                got = size_of(rec.stem)
                                sz = int(got) if got else 0
                            except Exception:  # noqa: BLE001
                                sz = 0
                        if sz > 0:
                            ks.append(k)
                            nbytes += sz
                    if ks:
                        for k in ks:
                            self._rule_unhold_locked(sess_id, k)
                            self._journal("U", k, sess_id)
                        self.rule_stats["released_steps"] += 1
                        self.rule_stats["released_keys"] += len(ks)
                        self._rule_dirty = True
                        return sess_id, role, len(ks), nbytes
            return None

    def rule_summary(self) -> Dict[str, Any]:
        self.rule_refresh()
        with self._lock:
            out = dict(self.rule_stats)
            out["by_role"] = {r: 0 for r in RULE_ROLES}
            for sv in self._rule.values():
                for r in sv["keys"].values():
                    out["by_role"][r] = out["by_role"].get(r, 0) + 1
            return out

    def forget(self, key: str) -> None:
        """The anchor's file left the store. Its children are re-linked to its own parent (the path stays connected,
        and the gap test of the neighbours sees the real distance)."""
        if key not in self._recs:
            return
        with self._lock:
            r = self._recs.pop(key, None)
            if r is None:
                return
            self.forgotten += 1
            self._capped.pop(key, None)
            self._cap_kept_keys.pop(key, None)
            self._rule_clear_key_locked(key, journal=False)   # the file is gone; a journaled R line of a forgotten key is skipped at the next load
            for h in (key,) + tuple(r.probe or ()):
                ks = self._by_page.get(h)
                if ks is not None:
                    ks.discard(key)
                    if not ks:
                        self._by_page.pop(h, None)
            if r.prev is not None and r.prev in self._recs:
                self._recs[r.prev].children.discard(key)
            for c in r.children:
                cr = self._recs.get(c)
                if cr is None:
                    continue
                cr.prev = r.prev if (r.prev in self._recs) else None
                if cr.prev is not None:
                    self._recs[cr.prev].children.add(c)
            self._journal("F", key)

    def forget_if_unbound(self, key: str) -> bool:
        """The claim this record was made for was given back (an aborted write): no file will ever exist for it. A
        record whose stem is bound (its file was seen) is left to the evictor."""
        r = self._recs.get(key)
        if r is None or r.stem is not None:
            return False
        self.forget(key)
        return True

    def prune_unbound(self, max_age_s: float = UNBOUND_MAX_AGE_S, now: Optional[float] = None) -> int:
        """Drop the records that never got a file within ``max_age_s`` (a slot freed without an L3 copy, a claim that
        never landed): a ghost child would make its parent look superseded. Returns the count."""
        now = self._clock() if now is None else now
        with self._lock:
            ghosts = [k for k, r in self._recs.items() if r.stem is None and now - r.t > max_age_s]
        for k in ghosts:
            self.forget(k)
        return len(ghosts)

    def clear(self) -> None:
        """The store was wiped: no anchor of this book has a file (its journal was removed with the rest)."""
        with self._lock:
            self._recs.clear()
            self._by_page.clear()
            self._live.clear()
            self._pf_t.clear()
            if self._jfd is not None:
                try:
                    os.close(self._jfd)
                except OSError:
                    pass
                self._jfd = None
            self._jlines = 0

    def _depth_of(self, key: Optional[str]) -> int:
        r = self._recs.get(key) if key is not None else None
        return r.depth if r is not None else 0

    def is_leaf(self, key: str) -> bool:
        r = self._recs.get(key)
        return r is not None and not r.children

    # ---- hard protection: the deepest anchor of a request running or queued in the scheduler.
    # EVERY access of ``_live`` holds the book's lock (review 54): the scheduler thread pins/releases, the prefetch thread pins
    # and releases, the evictor's threads read -- under free-threaded Python an unlocked ``values()`` walk against a writer
    # raises "dictionary changed size during iteration" or sees a torn state.
    def pin_live(self, rid: str, key: str) -> None:
        """``key`` is request ``rid``'s deepest anchor now (replaces its earlier one)."""
        if rid and key:
            with self._lock:
                self._live[str(rid)] = key

    def release_live(self, rid: str) -> None:
        with self._lock:
            self._live.pop(str(rid), None)

    def clear_live(self) -> None:
        with self._lock:
            self._live.clear()
            self._pf_t.clear()

    #: a queued request's L3 prefetch pins the anchor it CLAIMED under ``pf:<rid>`` (separate from the rid's own pin)
    PREFETCH_PREFIX = "pf:"

    def pin_prefetch(self, rid: str, key: str, timeout_s: Optional[float] = None, now: Optional[float] = None) -> None:
        """The L3 prefetch of request ``rid`` claimed the anchor ``key``: hard-protected from the claim until the
        prefetch ends / aborts / the request is admitted or finishes / ``timeout_s`` (the prefetch's own timeout) passed.
        Works for anchors the book does not know (legacy) as well."""
        if rid and key:
            with self._lock:
                k = self.PREFETCH_PREFIX + str(rid)
                self._live[k] = key
                self._pf_t[k] = ((self._clock() if now is None else now), timeout_s)

    def release_prefetch(self, rid: str, stale: bool = False) -> bool:
        """The prefetch ended / aborted (``stale=False``) -- or the request was ADMITTED / finished while the pin still
        stood (``stale=True``: the prefetch never reached its end hook: a thread error, a revoke outside it). Returns
        whether a pin existed; a stale one is counted and named."""
        k = self.PREFETCH_PREFIX + str(rid)
        with self._lock:
            existed = self._live.pop(k, None) is not None
            self._pf_t.pop(k, None)
            if existed and stale:
                self.stale_released += 1
                n = self.stale_released
        if existed and stale and (n <= 16 or n % 64 == 0):
            logger.info("%s stale_release n=%d rid=%s why=admission (the prefetch never reached its end hook; its claimed "
                        "anchor is released when the request is admitted)", LINE, n, rid)
        return existed

    def release_stale_prefetch(self, now: Optional[float] = None) -> int:
        """Release the prefetch pins older than their own prefetch timeout (the read is reaped by then). Counted
        (``stale_released``) and named once per sweep that found any. Returns the count."""
        now = self._clock() if now is None else now
        with self._lock:
            old = [k for k, (t, to) in self._pf_t.items() if to is not None and now - t > to]
            for k in old:
                self._live.pop(k, None)
                self._pf_t.pop(k, None)
            self.stale_released += len(old)
            total = self.stale_released
        if old:
            logger.info("%s stale_release n=%d (+%d) why=timeout rids=%s (a prefetch pin outlived its prefetch timeout)",
                        LINE, total, len(old), [k[len(self.PREFETCH_PREFIX):] for k in old[:4]])
        return len(old)

    def live_keys(self) -> List[str]:
        """All that :meth:`hard_protected` protects now."""
        with self._lock:
            return list(set(self._live.values()))

    def hard_protected(self, key: str) -> bool:
        with self._lock:
            return any(v == key for v in self._live.values())

    def protected(self, key: str, now: Optional[float] = None) -> bool:
        """SOFT protection (orders eviction, never blocks it). P0D Fix 2: a LEAF (the deepest registered anchor of its path) only while it was touched
        within ``LEAF_GRACE_S`` (a negative grace = always, the behaviour before 0d); a FORK (>= 2 children: a branch point several live chains
        restore from -- the rule's) always, until its children are gone and it is a leaf itself; an inner single-child anchor never."""
        grace = leaf_grace_s()
        with self._lock:
            r = self._recs.get(key)
            if r is None or (len(r.children) == 1 and not r.fork_mark):
                return False
            now = self._clock() if now is None else now
            if r.soft_fork(now) or grace < 0:
                return True
            return (now - r.t) < grace

    def census(self, size_of, now: Optional[float] = None, depth: bool = True) -> Dict[str, Any]:
        """P0D Fix 2 live census (no I/O, O(B)): the anchors by class and the bytes of each -- leaves / forks still protected (touched within the grace),
        leaves / forks past it (evictable like any LRU entry), inner anchors, the hard-protected ones, and the deepest path of the lineage."""
        grace = leaf_grace_s()
        now = self._clock() if now is None else now
        with self._lock:
            hard = set(self._live.values())
            out = {"anchors": 0, "prot_n": 0, "prot_b": 0, "evict_leaf_n": 0, "evict_leaf_b": 0, "inner_n": 0, "inner_b": 0, "hard_n": 0,
                   "hard_b": 0, "unknown_size": 0, "max_path": 0, "fork_n": 0, "dead_n": 0, "dead_b": 0, "fork_marked_n": 0, "fork_marked_b": 0, "depth": bool(depth)}
            recs = list(self._recs.items())
            for k, r in recs:
                if r.stem is None:
                    continue
                sz = size_of(r.stem)
                if sz is None:
                    out["unknown_size"] += 1
                    continue
                out["anchors"] += 1
                if r.forkish():
                    out["fork_n"] += 1
                if r.fork_mark:                    # branchanchor v2: what the tree's marks cost (115 MB each)
                    out["fork_marked_n"] += 1
                    out["fork_marked_b"] += int(sz)
                if r.dead:
                    out["dead_n"] += 1
                    out["dead_b"] += int(sz)
                if k in hard:
                    out["hard_n"] += 1
                    out["hard_b"] += int(sz)
                elif len(r.children) == 1 and not r.fork_mark:
                    out["inner_n"] += 1
                    out["inner_b"] += int(sz)
                elif r.soft_fork(now) or grace < 0 or (now - r.t) < grace:
                    out["prot_n"] += 1
                    out["prot_b"] += int(sz)
                else:
                    out["evict_leaf_n"] += 1
                    out["evict_leaf_b"] += int(sz)
            deepest = 0
            for k, r in (recs if depth else ()):
                if not r.children:
                    n, c, seen = 0, k, 0
                    while c is not None and seen < 4096:
                        n += 1
                        seen += 1
                        c = self._recs[c].prev if c in self._recs else None
                    deepest = max(deepest, n)
            out["max_path"] = deepest
        return out

    def excess_plan(self, present, cap: int, limit: int = 256) -> List[str]:
        """P0D Fix 2: the stems of the anchors BEYOND ``cap`` per path of the book's lineage -- for each leaf, the root-ward chain of its anchors; the
        shallowest single-child (inner, non-fork) ones over the cap, never a leaf, a fork, a hard-protected anchor (running / queued request)
        or one ``present(stem)`` refuses. Oldest book time first, at most ``limit`` stems. One pass O(B x depth) under the book lock.

        branchanchor v2 (review, the rule thin / p0g counts the same way): a FORK (a lineage fork or one the tree booked) and a hard-protected anchor
        occupy NO cap slot -- ``excess`` is the number of the OTHER anchors of the chain beyond ``cap``. Counting them (as v1 did, skipping them
        without lowering ``excess``) moved the cap onto the deeper, freshly copied anchors and made them the immediate evictions of p0g."""
        if cap <= 0:
            return []
        out: Dict[str, float] = {}
        new_kept: List[str] = []
        rule = self.rule_refresh() if self._rule else frozenset()
        with self._lock:
            hard = set(self._live.values()) | set(rule)     # RULE HOLD: a rule holder occupies no path slot and is never a path victim (like a running request's anchor)
            ck = self._cap_kept_keys
            for k0, r0 in self._recs.items():
                if r0.children:
                    continue
                chain, c, seen = [], k0, 0
                while c is not None and c in self._recs and seen < 4096:
                    if not self._recs[c].dead:        # P0E: a dead anchor goes first anyway and must not count: the deepest LIVE ones stay
                        chain.append(c)
                    c = self._recs[c].prev
                    seen += 1
                slots = sum(1 for k in chain if not self._recs[k].forkish() and k not in hard and k not in ck)
                excess = slots - int(cap)
                # instrument: the marked anchors the cap WOULD have taken without the mark (the shallowest ``len(chain) - cap`` single-child ones)
                wide = len(chain) - int(cap)
                for k in reversed(chain):
                    if wide <= 0:
                        break
                    r = self._recs[k]
                    if k != k0 and len(r.children) == 1 and k not in hard and r.stem is not None:
                        wide -= 1
                        if r.fork_mark and k not in self._fork_kept_keys:
                            new_kept.append(k)
                if excess <= 0:
                    continue
                for k in reversed(chain):          # shallowest first
                    if excess <= 0:
                        break
                    r = self._recs[k]
                    if k == k0 or r.forkish() or k in hard or k in ck or r.stem is None:
                        continue                   # the leaf, a fork (lineage or tree-booked), a running request's anchor, a cap-kept chunk anchor stay and took no slot
                    excess -= 1
                    out[r.stem] = r.t
            for k in new_kept:
                self._fork_kept_keys.add(k)
            if len(self._fork_kept_keys) > BOOK_MAX:
                self._fork_kept_keys.clear()
        if new_kept:
            self.fork_kept += len(new_kept)                       # only anchors not counted before: a plan renewal does not count the same anchor again
            try:
                from flliper.srt import feature_effect as _fe_k

                if FORK_FE in _fe_k._FEATURES:
                    _fe_k.count(FORK_FE, "kept", float(len(new_kept)))
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        victims = [st for st, _t in sorted(out.items(), key=lambda x: x[1])]
        return [st for st in victims if present(st)][:limit]

    def share_plan(self, present, size_of, over_bytes: int, limit: int = 512, now: Optional[float] = None) -> List[Tuple[str, bool]]:
        """P0D Fix 2 invariant: ``(stem, in_grace)`` of the anchors to evict so that ``over_bytes`` of anchors leave -- first the ones past their
        grace (leaf) and the inner ones, oldest book time first; only when those do not cover the surplus, the forks and the leaves still INSIDE their
        grace (oldest first: the invariant outranks the grace, a store is never filled with anchors, but a grace-protected one is the last
        resort). NEVER a hard-protected anchor (running / queued request, prefetch pin). At most ``limit`` stems; ``size_of(stem)`` None =
        unknown size, skipped."""
        if over_bytes <= 0:
            return []
        now = self._clock() if now is None else now
        aged, fresh, ruled = [], [], []
        g = leaf_grace_s()
        rule = self.rule_refresh() if self._rule else frozenset()
        with self._lock:
            hard = set(self._live.values())
            bonus = fork_bonus_s()
            for k, r in self._recs.items():
                if r.stem is None or k in hard:
                    continue
                if k in rule:
                    ruled.append((r.t, r.stem, "rule"))     # RULE HOLD: the very last tier, oldest book time first (the session order), and only with the cap-needs-room driver
                    continue
                if len(r.children) >= 2:
                    in_grace, key_t = True, r.t                         # a lineage fork: the last resort too, as before
                elif r.fork_mark:
                    # branchanchor v2: a tree-booked fork is ordered as if touched FORK_BONUS_S later and is no longer a last-resort tier by itself -- a returning
                    # conversation's resume anchor (touched within the bonus) is ordered behind a mark nobody read for longer than the bonus
                    in_grace, key_t = False, r.t + bonus
                else:
                    in_grace, key_t = (len(r.children) == 0 and (g < 0 or (now - r.t) < g)), r.t
                (fresh if in_grace else aged).append((key_t, r.stem, in_grace))
        out, got = [], 0
        for tier in (sorted(aged), sorted(fresh), sorted(ruled)):
            for _t, st, ig in tier:
                if got >= over_bytes or len(out) >= limit:
                    return out
                if not present(st):
                    continue
                sz = size_of(st)
                if sz is None:
                    continue
                out.append((st, ig))
                got += int(sz)
        return out

    # ---------------------------------------------------------------------------- P0E: dead anchors (no KV prefix)
    def dead_scan_batch(self, n: int, min_age_s: float, now: Optional[float] = None):
        """The next ``n`` anchors (a cursor over the book, wrapping) that are old enough (``min_age_s`` since the last touch: a prefix still on its
        way to L3 is never judged), bound to a stem and not hard-protected: ``[(key, stem, probe)]``. Under the book lock, O(n)."""
        now = self._clock() if now is None else now
        out = []
        with self._lock:
            lst = getattr(self, "_scan_list", None)
            pos = getattr(self, "_scan_pos", 0)
            if not lst or pos >= len(lst):
                lst, pos = list(self._recs.keys()), 0
                self._scan_list = lst
            hard = set(self._live.values())
            end = min(len(lst), pos + max(1, int(n)))
            for k in lst[pos:end]:
                r = self._recs.get(k)
                if r is None or r.stem is None or k in hard or (now - r.t) < min_age_s:
                    continue
                out.append((k, r.stem, r.probe))
            self._scan_pos = end
        return out

    def mark_dead(self, key: str, dead: bool) -> None:
        r = self._recs.get(key)
        if r is not None:
            r.dead = bool(dead)

    def dead_plan(self, present, size_of=None, limit: int = 256, min_age_s: float = 0.0) -> List[str]:
        """Stems of the anchors marked dead, oldest touch first, never a hard-protected one, only ones ``present(stem)`` accepts. One touched less than ``min_age_s`` ago
        (its pages may still be on their way) is not among them, it stays the share rule's: a page that goes marks it, whatever its age (:meth:`page_gone`)."""
        out = []
        with self._lock:
            hard = set(self._live.values())
            now = self._clock()
            for k, r in self._recs.items():
                if r.dead and r.stem is not None and k not in hard and now - r.t >= min_age_s:
                    out.append(r.stem)
                    if len(out) >= limit * 2:
                        break
        return [st for st in out if present(st)][:limit]

    def is_surplus(self, key: str, spacing: Optional[int] = None) -> bool:
        """Intermediate (exactly one child), and its removal leaves the gap prev -> child <= spacing."""
        spacing = spacing_tokens() if spacing is None else spacing
        with self._lock:
            r = self._recs.get(key)
            if r is None or len(r.children) != 1 or r.fork_mark or spacing <= 0:
                return False
            (c,) = tuple(r.children)
            cr = self._recs.get(c)
            if cr is None:
                return False
            return cr.depth - self._depth_of(r.prev) <= spacing

    def pick_surplus(self, present, limit: int = SURPLUS_SCAN, spacing: Optional[int] = None) -> Optional[str]:
        """The oldest surplus anchor whose stem is bound and for which ``present(stem)`` is true, scanning at most
        ``limit`` records from the oldest. Returns its STEM (the evictor's key) or None."""
        spacing = spacing_tokens() if spacing is None else spacing
        n = 0
        rule = self.rule_refresh() if self._rule else frozenset()
        with self._lock:
            hard = set(self._live.values())
            for k, r in self._recs.items():
                n += 1
                if n > limit:
                    break
                if r.stem is None or len(r.children) != 1 or r.fork_mark or k in hard or k in rule:
                    continue
                (c,) = tuple(r.children)
                cr = self._recs.get(c)
                if cr is None or cr.depth - self._depth_of(r.prev) > spacing:
                    continue
                if present(r.stem):
                    self.surplus_picked += 1
                    return r.stem
        return None

    def stats(self) -> Dict[str, Any]:
        spacing = spacing_tokens()
        with self._lock:
            leaves = sum(1 for r in self._recs.values() if not r.children)
            forks = sum(1 for r in self._recs.values() if r.forkish())
            inter = len(self._recs) - leaves - forks
            surplus = 0
            for r in self._recs.values():
                if len(r.children) == 1 and not r.fork_mark:
                    (c,) = tuple(r.children)
                    cr = self._recs.get(c)
                    if cr is not None and cr.depth - self._depth_of(r.prev) <= spacing:
                        surplus += 1
            return {"anchors": len(self._recs), "leaves": leaves, "live_requests": len(self._live), "forks": forks,
                    "intermediate": inter, "surplus": surplus, "noted": self.noted, "forgotten": self.forgotten,
                    "surplus_picked": self.surplus_picked, "leaf_protected_skips": self.leaf_protected_skips,
                    "leaf_evicted": self.leaf_evicted, "stale_released": self.stale_released}

    # ------------------------------------------------------------------------------------------ persistence
    def attach_store(self, directory: str, stems: Mapping[str, str], mtimes: Optional[Mapping[str, float]] = None) -> Dict[str, int]:
        """Owner only: load the journal of ``directory``, keep the records whose file is in the store (``stems``:
        hash -> stem of the state files the evictor indexed; ``mtimes``: hash -> file mtime = the last touch), bind
        the stems, compact the journal, and append from now on. Records of files that are gone are dropped."""
        path = os.path.join(directory, JOURNAL_NAME)
        loaded = kept = 0
        recs: Dict[str, Tuple[int, str, float]] = {}
        forks: set = set()                  # branchanchor-1104: records journaled with the fork mark
        rules: Dict[Tuple[str, str], Tuple[str, float]] = {}   # RULE HOLD: (key, session) -> (role, time) -- the standing holds of the journal
        parent_of: Dict[str, str] = {}      # every prev link ever journaled (a forgotten anchor still names its parent)
        order: List[str] = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    p = line.split()
                    if not p:
                        continue
                    if p[0] == "N" and len(p) >= 5:
                        recs[p[1]] = (int(p[2]), p[3], float(p[4]))
                        if len(p) >= 6 and p[5] == "fork":
                            forks.add(p[1])
                        parent_of[p[1]] = p[3]
                        order.append(p[1])
                        loaded += 1
                    elif p[0] == "R" and len(p) >= 5:
                        try:
                            rules[(p[1], p[2])] = (p[3], float(p[4]))
                        except ValueError:
                            pass
                    elif p[0] == "U" and len(p) >= 3:
                        if p[2] == "*":
                            for kk in [kk for kk in rules if kk[0] == p[1]]:
                                rules.pop(kk, None)
                        else:
                            rules.pop((p[1], p[2]), None)
                    elif p[0] == "F" and len(p) >= 2:
                        recs.pop(p[1], None)
                        forks.discard(p[1])
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:   # a torn line: the rest of the file is used, the bad line named
            logger.warning("%s journal %s unreadable at %r (%s): records read so far are kept", LINE, path, line, exc)
        with self._lock:
            seen = set()
            for k in order:
                if k in seen or k not in recs or k not in stems:
                    continue
                seen.add(k)
                depth, prev, t = recs[k]
                if k in self._recs:
                    continue
                r = _Rec(depth, None, mtimes.get(k, t) if mtimes else t)   # the file's mtime = its last touch
                r.adopted = (int(depth) == 0)      # anchorshare (review): a record noted through note() never has depth 0 -- an adopted one keeps its mark across the restart
                r.fork_mark = k in forks           # branchanchor-1104: the tree's fork survives the restart
                r.stem = stems[k]
                self._recs[k] = r
                kept += 1
            for k in seen:   # second pass: links among the kept records (a gone parent is skipped over)
                depth, prev, _t = recs[k]
                r = self._recs.get(k)
                while prev != "-" and prev not in self._recs and prev in parent_of:
                    prev = parent_of[prev]
                if r is not None and prev != "-" and prev in self._recs:
                    r.prev = prev
                    self._recs[prev].children.add(k)
            for k, r in self._recs.items():
                if k in stems:
                    r.stem = stems[k]
            adopted = 0
            for k, st in stems.items():   # anchorshare: every state file the index holds is an anchor of the book (the journal knew only part of them)
                if k not in self._recs and len(self._recs) < BOOK_MAX:
                    r = _Rec(0, None, float(mtimes.get(k, 0.0)) if mtimes else 0.0)
                    r.stem, r.adopted = st, True
                    self._recs[k] = r
                    self._index_pages(k, None)
                    adopted += 1
            self.adopted_n += adopted
            restored = 0
            if rule_on():
                # RULE HOLD: a boot with old stock keeps the journal's holders whose file is in the store; a session's touch = the newest of its journaled time and its files' mtimes (the last touch), so the
                # sessions are ordered by what the files say, not "old stock first"
                sess_t: Dict[str, float] = {}
                for (k, sess_id), (role, t) in rules.items():
                    if k not in stems:
                        continue
                    self._rule_by_key.setdefault(k, {})[sess_id] = role if role in RULE_ROLES else "backup"
                    sv = self._rule.setdefault(sess_id, {"t": 0.0, "keys": {}})
                    sv["keys"][k] = role if role in RULE_ROLES else "backup"
                    sess_t[sess_id] = max(sess_t.get(sess_id, 0.0), float(t), float(mtimes.get(k, 0.0)) if mtimes else 0.0)
                    restored += 1
                for sess_id, t in sess_t.items():
                    self._rule[sess_id]["t"] = t
                self._rule = OrderedDict(sorted(self._rule.items(), key=lambda kv: kv[1]["t"]))
                self._rule_dirty = True
                self.rule_stats["restored"] += restored
            self._jpath = path
            self._compact_locked()
        return {"journal_records": loaded, "kept": kept, "anchors": len(self._recs), "adopted": adopted}

    def _compact_locked(self) -> None:
        path = self._jpath
        if not path:
            return
        bound = [(k, r) for k, r in self._recs.items() if r.stem is not None]   # a claim still in flight has no file yet
        if not bound and not os.path.exists(path):
            return   # nothing to keep, nothing on disk: the file appears with the first anchor
        tmp = "%s.tmp.%d" % (path, os.getpid())
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                n = 0
                for k, r in bound:
                    f.write("N %s %d %s %.3f%s\n" % (k, r.depth, r.prev or "-", r.t, " fork" if r.fork_mark else ""))
                    n += 1
                bound_keys = {k for k, _r in bound}
                for sess_id, sv in self._rule.items():       # RULE HOLD: the standing holds of the bound anchors survive the compaction (and the restart)
                    for k, role in sv["keys"].items():
                        if k in bound_keys:
                            f.write("R %s %s %s %.3f\n" % (k, sess_id, role, sv["t"]))
                            n += 1
            os.replace(tmp, path)
            self._jlines = n
            if self._jfd is not None:
                os.close(self._jfd)
                self._jfd = None
        except OSError as exc:
            logger.warning("%s journal compaction failed (%s): the book runs without persistence", LINE, exc)
            self._jpath = None
            self._jfd = None
            try:
                os.unlink(tmp)
            except OSError:
                pass

    def _journal(self, kind: str, key: str, *rest) -> None:
        fd = self._jfd
        try:
            if fd is None:
                if not self._jpath:
                    return
                fd = self._jfd = os.open(self._jpath, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            if kind == "N":
                line = "N %s %d %s %.3f%s\n" % (key, rest[0], rest[1], rest[2], " fork" if len(rest) > 3 and rest[3] == "fork" else "")
            elif kind == "R":      # RULE HOLD: key, session, role, time
                line = "R %s %s %s %.3f\n" % (key, rest[0], rest[1], rest[2])
            elif kind == "U":      # RULE HOLD released: key, session ("*" = every session)
                line = "U %s %s\n" % (key, rest[0])
            else:
                line = "F %s\n" % key
            os.write(fd, line.encode("ascii"))
            self._jlines += 1
            if self._jlines > 4 * max(1024, len(self._recs)):
                self._compact_locked()
        except OSError:
            self._jfd = None
            self._jpath = None


#: the process-wide book: the tree notes into it, the store owner's evictor reads it
BOOK = AnchorBook()


#: ankerlimit-1110: the live L3 evictors (store owners) -- the tree's cap drain reaches them from here (no reference chain from the tree to the store thread)
_EVICTORS: "weakref.WeakSet" = weakref.WeakSet()


def register_evictor(ev) -> None:
    _EVICTORS.add(ev)


def cap_kept_census() -> Tuple[int, int]:
    """(files, bytes) of the cap-kept chunk anchors over every registered store -- the book's real census, not an upper bound. Never raises; (0, 0) without a store."""
    n = b = 0
    for ev in list(_EVICTORS):
        try:
            lru = getattr(ev, "_lru", None)
            if lru is None:
                continue
            cn, cb = BOOK.cap_kept_census(lru.get)
            n, b = max(n, cn), max(b, cb)
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.debug("L3ANCHOR cap_kept_census raised %r", exc)
    return n, b


def drop_capped_now() -> Tuple[int, int]:
    """ankerlimit-1110: ask every registered evictor to drop the files of the anchors the tree's cap took. ``(dropped, waiting)``; a pin / claim /
    in-flight write keeps a file waiting (the tree's drain asks again at every ack and every cap run). Never raises."""
    dropped = waiting = 0
    absent = None
    n_ev = 0
    for ev in list(_EVICTORS):
        try:
            d, w = ev.drop_capped(unmark_absent=False)
            dropped += d
            waiting += w
            a = set(getattr(ev, "_capped_absent", ()) or ())
            absent = a if absent is None else (absent & a)
            n_ev += 1
        except Exception as exc:  # noqa: BLE001 -- an accelerator of the cap, never a gate
            logger.debug("L3ANCHOR drop_capped raised %r", exc)
    if absent:
        # the book is shared by every store of the process: a key is done only when NO store holds its file any more
        for k in absent:
            BOOK.unmark_capped(k)
    return dropped, waiting


def prefetch_timeout_s(tokens: int) -> float:
    """The prefetch's own timeout for a span of ``tokens`` (``PrefetchTimeoutConfig``: base + per KiToken, capped) -- the
    bound after which a pin of its claimed anchor is stale."""
    from flliper.srt.mem_cache.hicache_storage import PrefetchTimeoutConfig

    c = PrefetchTimeoutConfig()
    return min(float(c.max), float(c.base) + float(c.per_ki_token) * (max(0, int(tokens)) / 1024.0))


def note_prefetch_claim(rid, hash_value, kv_hit_pages: int, mamba_hit_pages: int, page_size: int = 1) -> Optional[str]:
    """The prefetch thread's claim (``HybridCacheController._storage_hit_query``): when the claim carries a mamba anchor
    (TRAILING_PAGES: it sits on the LAST claimed page) the request's resume anchor is that page's hash -- pinned in the
    book (``pin_prefetch``) so the L3 evictor cannot take it mid-read (review 50b). Returns the pinned key. Dict operations
    only, never raises."""
    try:
        if not policy_on() or kv_hit_pages <= 0 or mamba_hit_pages <= 0 or not rid:
            return None
        key = hash_value[int(kv_hit_pages) - 1]
        BOOK.pin_prefetch(str(rid), key, prefetch_timeout_s(int(kv_hit_pages) * max(1, int(page_size))))
        return key
    except Exception:  # noqa: BLE001 - protection is an accelerator of the read, never a gate
        return None


def thin_plan(depths: List[int], spacing: int) -> List[int]:
    """Which anchors of ONE path (ascending ``depths``) survive the surplus rule when it is applied to exhaustion:
    the leaf and every anchor whose removal would leave a gap > spacing. Pure arithmetic for the capacity numbers
    (the evictor applies the same rule one victim at a time against the live neighbours)."""
    keep = list(depths)
    changed = True
    while changed:
        changed = False
        for i in range(len(keep) - 1):   # the leaf (last) is never removed
            prev = keep[i - 1] if i > 0 else 0
            if keep[i + 1] - prev <= spacing:
                del keep[i]
                changed = True
                break
    return keep


def capacity_effect(conversation_tokens: int, chunk_tokens: int, spacing: int, cap_bytes: int,
                    blob_bytes: int = ANCHOR_BLOB_BYTES) -> Dict[str, Any]:
    """Anchors per conversation and conversations per store: an anchor at every chunk end (the old per-chunk law,
    never thinned: ~chunk-grid anchors) against the grid (``spacing``) + the latest anchor."""
    every = conversation_tokens // chunk_tokens
    grid = conversation_tokens // spacing + 1
    return {"anchors_every_chunk": every, "anchors_grid": grid,
            "bytes_every_chunk": every * blob_bytes, "bytes_grid": grid * blob_bytes,
            "conversations_every_chunk": cap_bytes // max(1, every * blob_bytes),
            "conversations_grid": cap_bytes // max(1, grid * blob_bytes)}
