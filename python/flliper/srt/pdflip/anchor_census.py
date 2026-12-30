"""formhp-outofrun-1108 B-3 / B-1 (review): the turn end's anchor census OFF the scheduler thread.

Before: every anchor spill of a turn end (``_s108_anchor_spill`` -> ``_pdflip_flush_spill_room`` -> ``_pdflip_last_resort_victim``) walked the
WHOLE tree twice (``mamba_arena_displace.tree_anchors``: the tagged walk and the last resort's untagged walk), and the anchor prime
(``_s108_prime_anchor_victims``) a third time. 33e4f531b moved these walks out of the RUN -- into the RUN-end flush, which runs on the scheduler
thread while the card stands (up to 64 deferred anchors x 2 walks each: 10 x p50 14.5 ms ... 10 x 386 ms, unmeasured).

Here:

* ONE census per turn end (not per spill), computed on the existing copier thread (``d_turn_end_l2.TurnEndCopier`` -- the turn end's copies run
  there already) and posted as an EVENT (``post``: at most one job in flight; never a timer, never a poll). The census job also does the prime
  (``l3_secured.request`` is lock-guarded) -- the write-behind is asked for the next victims from the side thread.
* The scheduler thread picks victims from the census: each candidate is re-validated by the O(1) ``_pdflip_anchor_of`` read -- O(anchors in the
  census), never a walk over the tree's nodes. No census yet = the anchor stays deferred by name and the census is posted.
* Tree mutations (the victim's release) stay on the scheduler thread (the tree is the scheduler's; GL-5 order unchanged: insert / free before
  re-use), capped per WINDOW (one RUN-end flush, one turn end outside a RUN, one idle tick: ``FLLIPER_FORMHP_ANCHOR_SPILL_CAP``); what the cap
  leaves is served at the next window -- oldest first, no anchor dropped (B-1).

Switch ``FLLIPER_FORMHP_ANCHOR_CENSUS_SIDE`` (default ON); 0 = the walks on the scheduler thread exactly as before.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

ENV = "FLLIPER_FORMHP_ANCHOR_CENSUS_SIDE"
CAP_ENV = "FLLIPER_FORMHP_ANCHOR_SPILL_CAP"
CAP_DEFAULT = 4
MARK = "FORMHP-ANCHOR-CENSUS"

#: the counters of the instrument (FORMHP-CXXRUN sched line ``anchor_census=``, the FORMHP-RUNEND-FLUSH line)
C: Dict[str, Any] = {}
#: per-thread: True while the census job walks on the side thread
_TL = threading.local()
#: the scheduler thread's window: ``left`` victim releases this window may still make (None = no window open)
_WIN: Dict[str, Any] = {"depth": 0, "left": None, "where": "", "spills": 0, "capped": 0}


def reset_for_tests() -> None:
    C.clear()
    C.update(posts=0, done=0, failed=0, side_ms=0.0, side_ms_max=0.0, walks_side=0, walks_sched=0, walks_sched_ms=0.0,
             hits=0, miss=0, capped=0, refund=0, spills=0, served=0, lost=0, purged=0, primed=0, said=0, open=0, age_max_s=0.0,
             due_set=0, idle_serves=0, idle_skips=0, old_tree=0)
    _WIN.update(depth=0, left=None, where="", spills=0, capped=0)


reset_for_tests()


def on() -> bool:
    """Default ON. 0/false/off/no: the turn end walks the tree on the scheduler thread as before."""
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def cap() -> int:
    try:
        return max(1, int(os.environ.get(CAP_ENV, str(CAP_DEFAULT)) or CAP_DEFAULT))
    except ValueError:
        return CAP_DEFAULT


def active_for(tree: Any) -> bool:
    """The census runs where the turn end's copier exists (the controller's ``_s108_submit``: the turn end itself needs it). A tree without it
    (CPU test doubles, a pool without the S108 path) keeps the old walk -- there is no side thread to give it to."""
    if not on():
        return False
    cc = getattr(tree, "cache_controller", None)
    return cc is not None and hasattr(cc, "_s108_submit")


# ---- the walk hook: every whole-tree walk is counted by thread ------------------------------------------------------------------------

def on_walk(ms: float) -> None:
    """Called by ``mamba_arena_displace.tree_anchors`` after each whole-tree walk. Side thread: ``walks_side``. Scheduler thread: ``walks_sched``
    and -- review B-4 -- the in-RUN Soll-0 figure whenever a RUN is live or its end flush runs (not only inside ``ReleaseList.due``)."""
    if getattr(_TL, "side", False):
        C["walks_side"] += 1
        return
    C["walks_sched"] += 1
    C["walks_sched_ms"] += float(ms)
    if getattr(_TL, "noted", False):
        return   # the explicit turn-end walk section (switch off) counts itself
    try:
        import sys

        do = sys.modules.get("flliper.srt.speculative.formhp_decodeown")
        if do is not None and do.run_live():
            do.note_in_run_walk(ms)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


@contextmanager
def noted_walk():
    """The switch-off turn-end walk inside the RUN is counted by its caller (``note_in_run_walk``): the hook does not count it again."""
    prev = getattr(_TL, "noted", False)
    _TL.noted = True
    try:
        yield
    finally:
        _TL.noted = prev


# ---- the window: the scheduler thread's cap of tree mutations ------------------------------------------------------------------------

@contextmanager
def window(where: str):
    """One scheduler-thread window (RUN-end flush, turn end outside a RUN, idle tick). Nested windows share the outer one's budget."""
    outer = _WIN["depth"] > 0
    if not outer:
        _WIN.update(left=cap(), where=where, spills=0, capped=0)
    _WIN["depth"] += 1
    try:
        yield _WIN
    finally:
        _WIN["depth"] -= 1
        if _WIN["depth"] <= 0:
            _WIN.update(depth=0, left=None, where="")


def take() -> bool:
    """One victim release of this window. Outside any window: allowed (counted as a spill, never refused -- a caller without a window is not
    a scheduler-thread window this module caps)."""
    if _WIN["left"] is None:
        C["spills"] += 1
        return True
    if int(_WIN["left"]) <= 0:
        _WIN["capped"] += 1
        C["capped"] += 1
        return False
    _WIN["left"] = int(_WIN["left"]) - 1
    _WIN["spills"] += 1
    C["spills"] += 1
    return True


def refund() -> None:
    """The release did not happen (no valid victim, its L3 copy gone): the window keeps its token."""
    if _WIN["left"] is not None:
        _WIN["left"] = int(_WIN["left"]) + 1
        _WIN["spills"] = max(0, int(_WIN["spills"]) - 1)
    C["spills"] = max(0, int(C["spills"]) - 1)
    C["refund"] += 1


def left() -> Optional[int]:
    return None if _WIN["left"] is None else int(_WIN["left"])


# ---- the idle serve's EVENT flag (review B-3a: no serve per idle-loop pass) -----------------------------------------------------------

def mark_due(tree: Any, why: str = "") -> None:
    """An event that can let a deferred anchor make progress: the edge into idle, a finished census (copier thread), an anchor-only ack. The idle
    tick serves only while this is set (and clears it first) -- never once per IdleSleeper pass. One attribute store; any thread."""
    tree.__dict__["_asc_serve_due"] = True
    C["due_set"] += 1


def take_due(tree: Any) -> bool:
    """The idle tick's gate: True once per event (the flag is cleared here)."""
    if tree.__dict__.get("_asc_serve_due"):
        tree.__dict__["_asc_serve_due"] = False
        return True
    C["idle_skips"] += 1
    return False


def idle_pass(owner: Any, tree: Any) -> int:
    """One FULLY idle pass of the scheduler (``Scheduler.on_idle``; the passes that are not fully idle set ``owner._anchor_idle_edge``). The edge into
    idle marks the serve due (an event); the serve runs only while due -- an idle loop without an event does nothing but two dict reads."""
    d = owner.__dict__
    edge = d.get("_anchor_idle_edge", True)
    d["_anchor_idle_edge"] = False
    ad = tree.__dict__.get("_s108_anchor_deferred")
    if not ad:
        return 0
    if edge:
        mark_due(tree, "idle_edge")
    if not take_due(tree):
        return 0
    C["idle_serves"] += 1
    fn = getattr(tree, "s108_anchor_serve", None)
    return int(fn("idle") or 0) if callable(fn) else 0


# ---- the census: posted per event, computed on the copier ----------------------------------------------------------------------------

def result(tree: Any) -> Optional[dict]:
    """The latest finished census of the tree that stands NOW, or None. A census names nodes. When the tree is made anew (``_reset_full``: the boot's
    FORMHP-POOL-REBUILD, a flush) they hang in a tree that is gone, but their host rows still read like an anchor's -- and a victim taken from them gives
    pages and a state slot back that are free by then or somebody else's. So a census counts for the root it was walked from, also where the copier
    finished it behind the reset."""
    res = tree.__dict__.get("_asc_result")
    if res is not None and res.get("root") is not tree.root_node:
        tree.__dict__.pop("_asc_result", None)
        C["old_tree"] += 1
        return None
    return res


def post(tree: Any, mp: Any, why: str) -> bool:
    """Post ONE census job to the copier (an event: a turn end with deferred anchors, a spill without a census). At most one job in flight;
    O(1) on the scheduler thread. True = posted."""
    st = tree.__dict__.get("_asc_state")
    if st is None:
        st = tree.__dict__["_asc_state"] = {"inflight": False, "gen": 0}
    if st["inflight"] or mp is None:
        return False
    cc = getattr(tree, "cache_controller", None)
    try:
        from flliper.srt.pdflip import d_turn_end_l2 as _te

        cop = _te.copier_of(cc)
    except Exception as exc:  # noqa: BLE001 -- no copier: nothing posted, the anchor stays deferred by name
        if not C["said"]:
            C["said"] = 1
            logger.warning("%s no copier (%s: %s): the census is not posted, the anchors stay deferred by name", MARK, type(exc).__name__, exc)
        return False
    st["inflight"] = True
    st["gen"] += 1
    C["posts"] += 1
    cop.submit(_job, tree, mp, int(st["gen"]), str(why))
    return True


def _job(tree: Any, mp: Any, gen: int, why: str) -> None:
    """Copier thread: the tagged census, the last resort's census (allow_end, untagged) and the prime. A tree changing under the walk (a dict
    resized by the scheduler thread) fails the job (counted); the next event posts a new one. The scheduler thread re-validates every candidate
    before it releases anything -- a stale census costs a skipped candidate, never a wrong release."""
    from flliper.srt.pdflip import mamba_arena_displace as _mad

    st = tree.__dict__.get("_asc_state") or {}
    t0 = time.perf_counter()
    _TL.side = True
    try:
        root = tree.root_node
        tagged = _mad.tree_anchors(root=root, anchor_of=lambda n: tree._pdflip_anchor_of(n, mp))
        lr = _mad.tree_anchors(root=root, anchor_of=lambda n: tree._pdflip_anchor_of(n, mp, allow_end=True), include_untagged=True)
        ms = (time.perf_counter() - t0) * 1e3
        if tree.root_node is not root:   # made anew under the walk: nothing it found is an anchor of today's tree (nor worth a copy to the disk)
            C["old_tree"] += 1
            return
        tree.__dict__["_asc_result"] = {"gen": gen, "tagged": tagged, "lr": lr, "t": time.monotonic(), "ms": ms, "why": why, "root": root}
        C["done"] += 1
        C["side_ms"] += ms
        C["side_ms_max"] = max(float(C["side_ms_max"]), ms)
        try:
            prime = getattr(tree, "_s108_prime_anchor_victims", None)
            if callable(prime):
                C["primed"] += int(prime(cands=lr) or 0)
        except Exception:  # noqa: BLE001 -- an accelerator
            pass
        n = int(C["done"])
        if n <= 16 or (n & (n - 1)) == 0:
            logger.info("%s n=%d why=%s gen=%d tagged=%d anchors=%d side_ms=%.1f primed=%d (one census per turn end on the copier thread; the "
                        "scheduler thread picks from it without a tree walk, %s=0 = the old walks)", MARK, n, why, gen, len(tagged), len(lr), ms,
                        int(C["primed"]), ENV)
    except Exception as exc:  # noqa: BLE001 -- the next event posts a new census
        C["failed"] += 1
        k = int(C["failed"])
        if k <= 16 or (k & (k - 1)) == 0:
            logger.warning("%s job raised %s: %s (n=%d; the next turn end posts a new census)", MARK, type(exc).__name__, exc, k)
    finally:
        _TL.side = False
        st["inflight"] = False
        if why != "spill_none":
            # B-3a: a finished census is an event for the idle serve -- except the one a spill without a valid victim asked for: that census
            # brings nothing new by itself, and marking it due would chain serve -> spill_none -> census -> serve at copier speed
            mark_due(tree, "census")


def candidates(tree: Any, mp: Any, res: dict, last_resort: bool) -> list:
    """The census's anchors re-validated NOW on the scheduler thread: ``_pdflip_anchor_of`` (O(1) per candidate: host value, write in flight,
    host lock, claimed rows) -- the same read the walk makes per node, only over the census's anchors instead of the tree's nodes."""
    from flliper.srt.pdflip import mamba_arena_displace as _mad

    out = []
    for a in (res.get("lr") if last_resort else res.get("tagged")) or ():
        n = a.node
        if not last_resort and getattr(n, "pdflip_anchor_rid", None) is None:
            continue
        try:
            held, slots = tree._pdflip_anchor_of(n, mp, allow_end=True) if last_resort else tree._pdflip_anchor_of(n, mp)
        except Exception:  # noqa: BLE001 -- a node that left the tree: no candidate
            continue
        if held:
            out.append(_mad.OwnedAnchor(node=n, depth=a.depth, rid=getattr(n, "pdflip_anchor_rid", None) or "",
                                        slots=None if slots is None else tuple(slots)))
    return out


def census_str() -> str:
    return (f"jobs={int(C['posts'])}/{int(C['done'])} failed={int(C['failed'])} side_ms_max={float(C['side_ms_max']):.0f} "
            f"walks_side={int(C['walks_side'])} walks_sched={int(C['walks_sched'])}/{float(C['walks_sched_ms']):.0f}ms "
            f"hits={int(C['hits'])} miss={int(C['miss'])} capped={int(C['capped'])} spills={int(C['spills'])} served={int(C['served'])} "
            f"lost={int(C['lost'])} primed={int(C['primed'])} open={int(C['open'])} age_max_s={float(C['age_max_s']):.1f} "
            f"idle_serves={int(C['idle_serves'])} idle_skips={int(C['idle_skips'])} due_set={int(C['due_set'])} old_tree={int(C['old_tree'])}")


def _install_hook() -> None:
    try:
        from flliper.srt.pdflip import mamba_arena_displace as _mad

        _mad.WALK_HOOK = on_walk
    except Exception:  # noqa: BLE001 -- an instrument
        pass


_install_hook()
