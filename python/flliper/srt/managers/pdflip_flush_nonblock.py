"""B1 (30.09., NF y4i): the HiCache publish leaves the D->P flip's quiesce.

THE MEASUREMENT (boot y4i 09301011, 12 D->P flips, front clock ms-exact).
Between ``PDFLIP-FLIP begin`` and the sleep legs (``PDFLIP-FLIP-ORDER``) the
median is 233 ms. In 11 of 12 flips the front's first quiesce
``/flush_cache`` was REFUSED ("not-idle because: hicache_backup(n)"): the
flush first ran ``#1470 FLUSH-PUBLISH`` over the nodes D's finished requests
left un-backed (write_back policy, n = 1 -> 6 over the boot, ~28 ms per
node, waited_ms 32-166), then the sidecar store writes of those nodes were
still in flight, the idle verdict said no, the front slept its poll interval
and asked again (7-22 ms). ``begin -> quiesce done`` 53-410 ms, median 98.
Before every one of those flips D was IDLE: last D decode -> flip begin
137-333 ms (the client's gap plus the front's tokenizer count), longer than
the publish in each flip.

TWO PARTS, each behind its own switch (default off until metal), groups
``FLLIPER_PDFLIP_FLUSH_NONBLOCK_GROUPS`` (default ``D``):

1. D-IDLE-PUBLISH (``FLLIPER_PDFLIP_ENABLE_D_IDLE_PUBLISH``). The user's
   bubble publisher (pdflip_bubble_publish, decision 2026-09-16)
   runs only in the
   PP event loop; group D (TP only) never had a bubble, so every node its
   requests left un-backed waited for the flip. ``idle_publish`` issues the
   same ``publish_unbacked_sweep`` from ``Scheduler.on_idle`` -- no batch,
   nothing running, nothing waiting, not dormant (the KV pool is mapped).
   The gate reads REPLICATED state only (TP ranks reach ``on_idle`` in the
   same loop iteration: the request broadcast is their lockstep), no wall
   clock, a node cap per pass (default 1: an arriving request waits at
   most one node's issue). The write-through acks drain through the
   loop's own ``check_hicache_events``; nothing waits here.

2. FLUSH-QUIESCE-NONBLOCK (``FLLIPER_PDFLIP_ENABLE_FLUSH_QUIESCE_NONBLOCK``).
   The front's quiesce ``/flush_cache`` (the tp-group verdict path) no longer
   refuses because of the group's OWN HiCache publish still in flight
   (``hicache_write_through`` / ``hicache_backup``) when nothing else blocks
   on any rank (a second group reduction). It answers "quiesced" and leaves
   the tree, the pools and the in-flight writes exactly as they are; the
   RESET moves to the sleep leg, which already runs, before any page goes:
   (a) ``_pdflip_drain_hicache_before_sleep`` -- the group loop over
   ``check_hicache_events`` until every write-through and store write is
   acked (W120 by name at its bound), (b) the idle assert, (c)
   ``flush_cache(zero_kv=False)`` -- publish of anything still
   un-backed, joined, store-queue join, ANCHOR-LOST, the H81 arena
   reference release inside ``tree_cache.reset()``, the reset -- and only
   then (d) the kv_cache pause. No node is dropped un-backed and no page is
   unmapped before its copy landed: the order is the sleep leg's own.
   In this mode the quiesce's FLUSH-PUBLISH issues its sweep without the
   blocking write-back drain; a sweep that leaves nodes un-issued (pin
   budget, arena) keeps the blocking loop for that flush.
"""

from __future__ import annotations

import os
import logging
import time
from typing import Iterable, List, Optional

logger = logging.getLogger(__name__)

LINE_IDLE = "PDFLIP-D-IDLE-PUBLISH"
LINE_QUIESCE = "PDFLIP-FLUSH-NONBLOCK"

#: the idle-blocker clauses (Scheduler.idle_blockers) that are the group's
#: own HiCache publish -- write-throughs and the store writes their acks
#: issue. Every other clause (running, waiting, grammar, load-back,
#: prefetch, ...) still refuses the quiesce.
SOFT_PREFIXES = ("hicache_write_through(", "hicache_backup(")


def _group() -> str:
    import os

    group = str(os.environ.get("FLLIPER_PDFLIP_GROUP", "")).strip().upper()
    if group:
        return group
    # nemochonk-1219 (k21): a Form B server without the pdflip groups plays group D in the cache hierarchy
    # (pdflip.d_turn_end_l2.plays_group_d) -- its idle publish / background publish sweep run as group D's do
    from flliper.srt.pdflip.d_turn_end_l2 import plays_group_d

    return "D" if plays_group_d() else ""


def _group_on() -> bool:
    from flliper.srt.environ import envs

    groups = {g.strip().upper() for g in str(envs.FLLIPER_PDFLIP_FLUSH_NONBLOCK_GROUPS.get() or "").split(",")}
    return _group() in groups


def idle_publish_on() -> bool:
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_PDFLIP_ENABLE_D_IDLE_PUBLISH.get()) and _group_on()


def quiesce_nonblock_on() -> bool:
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_PDFLIP_ENABLE_FLUSH_QUIESCE_NONBLOCK.get()) and _group_on()


def hard_blockers(blockers: Iterable[str]) -> List[str]:
    """The clauses that are NOT the group's own HiCache publish."""
    return [b for b in blockers if not str(b).startswith(SOFT_PREFIXES)]


# ---- part 1: the idle publisher --------------------------------------------------


def idle_gate(scheduler) -> Optional[str]:
    """None = publish now; else why not (replicated state only)."""
    if not getattr(scheduler, "enable_hierarchical_cache", False):
        return "no_hicache"
    tc = getattr(scheduler, "tree_cache", None)
    if tc is None or not hasattr(tc, "publish_unbacked_sweep"):
        return "no_sweep"
    if getattr(scheduler, "pdflip_dormant", False):
        return "dormant"  # the KV pool is paused: nothing may read its pages
    if getattr(scheduler, "_engine_paused", False):
        return "paused"
    rb = getattr(scheduler, "running_batch", None)
    if rb is not None and not rb.is_empty():
        return "running"
    if len(getattr(scheduler, "waiting_queue", ()) or ()) > 0:
        return "waiting"
    if getattr(scheduler, "chunked_req", None) is not None or getattr(scheduler, "anchor_tails", None):
        return "chunked"
    return None


def idle_publish(scheduler) -> Optional[dict]:
    """One bounded sweep from ``on_idle`` (part 1). Returns the sweep's stats,
    or None when the gate is shut / the switch is off. Never raises."""
    if not idle_publish_on():
        return None
    if idle_gate(scheduler) is not None:
        return None
    # A pass that left nothing to issue sleeps until the next forward: the
    # sweep is a walk over the tree, and an idle loop at its zero-poll rung
    # would repeat it every iteration. ``forward_ct`` is replicated (TP
    # lockstep), so every rank skips the same passes -- no wall clock.
    fct = int(getattr(scheduler, "forward_ct", 0) or 0)
    rearmed = pumped = False
    if getattr(scheduler, "_pdflip_idle_publish_clean_at", None) == fct:
        # (456) the pump: a pass the arena refused is asked again when an event of its room moved (pump_snapshot) -- two tuple compares per
        # idle iteration while it waits, no walk
        wait = getattr(scheduler, "_pdflip_idle_pump_wait", None)
        if not isinstance(wait, tuple) or pump_snapshot(scheduler) == wait:
            return None
        rearmed = True
        scheduler._pdflip_idle_pump_room_tried = False   # (457) an event moved the room: the passage may be asked again
    else:
        _pump_forward(scheduler, fct)   # a forward ran since the last pass: a pump episode that was open ends, named
    before = pump_snapshot(scheduler) if idle_pump_on() else None   # BEFORE the sweep: an event that lands while it walks is not lost
    from flliper.srt.environ import envs

    try:
        cap = max(1, int(envs.FLLIPER_PDFLIP_D_IDLE_PUBLISH_MAX_ISSUE.get()))
    except Exception:  # noqa: BLE001
        cap = 1
    try:
        stats = scheduler.tree_cache.publish_unbacked_sweep(max_issue=cap) or {}
    except Exception as e:  # noqa: BLE001 -- a publisher never takes the loop down
        logger.warning("%s raised %s: %s", LINE_IDLE, type(e).__name__, e)
        return None
    issued = int(stats.get("issued", 0) or 0)
    if int(stats.get("unbacked", 0) or 0) <= issued or issued == 0:
        # everything this pass saw is issued, nothing was un-backed, or
        # nothing COULD be issued (pin budget / arena refusals): no repeat
        # walk before the next forward -- the flip's flush keeps its
        # loop for whatever is left
        scheduler._pdflip_idle_publish_clean_at = fct
        # (456) ... except a pass refused for ROOM: it waits for the room's events, not for the next forward
        scheduler._pdflip_idle_pump_wait = _pump_wait(scheduler, stats, issued, before)
        # (457) ... and makes the room it can make itself first: the copied pages of the session's own chain go back (the L2 passage); when
        # that freed slots the very next idle iteration sweeps again, without waiting for an event
        pumped = isinstance(scheduler._pdflip_idle_pump_wait, tuple)
        if _pump_make_room(scheduler, stats):
            scheduler._pdflip_idle_publish_clean_at = None
            scheduler._pdflip_idle_pump_wait = None
    else:
        # nodes are left and this pass issued: the next idle iteration continues. A re-armed pass ran under a forward count an earlier
        # refused pass had marked clean -- the mark goes, or the pump would stand after its first node
        scheduler._pdflip_idle_publish_clean_at = None
        scheduler._pdflip_idle_pump_wait = None
    if issued:
        scheduler._pdflip_idle_pump_room_tried = False   # (457) a node went out: the next refusal may ask the passage again
    _pump_note(scheduler, stats, issued, fct, rearmed, pumped)
    n = int(getattr(scheduler, "_pdflip_idle_publish_n", 0) or 0) + 1
    scheduler._pdflip_idle_publish_n = n
    if issued:
        total = int(getattr(scheduler, "_pdflip_idle_publish_issued", 0) or 0) + issued
        scheduler._pdflip_idle_publish_issued = total
        logger.info(
            "%s sweep=%d issued=%d unbacked=%s pending=%s refused=%s cumulative_issued=%d "
            "(D idle: nothing running or waiting; the nodes the flip's flush would "
            "have published, published now)",
            LINE_IDLE, n, issued, stats.get("unbacked"), stats.get("pending"),
            stats.get("refused"), total)
    return stats


# ---- part 1c: the idle pump (formhp-idlepump-1201, (456)) ------------------------
#
# METAL (Z1E84 e54a906894, 01.12., one fresh 523 695-token request, PF2b over five cards, 81.7 s). At its end:
# "S108 TURN-END-ROOM n=13 kind=kv want=8239 freed=502", "S108 TURN-END-DEFER ... why=arena_room:1,parent_unbacked:58", then five idle passes
# "PDFLIP-D-IDLE-PUBLISH sweep=199..203 issued=1 unbacked=196..192" and "PDFLIP PUBLISH-SWEEP n=377 unbacked=191 issued=0 refused=191 ...
# arena_full_skipped=190 refused_by=arena_claim:3,parent_unbacked:188" -- the KV arena (2647 slots = 41 nodes of 4096 tokens) was full of pages
# the write-behind had not copied yet, so no spill could hand one back. ``idle_publish`` then marked the forward count clean ("nothing COULD
# be issued ... no repeat walk before the next forward"). Four seconds later the write-behind had every page on disk ("L3-REUSE WRITE-BEHIND
# pass=1000 ... written_total=23450", "ARENA-REF-CENSUS ... complete=2592 pinned=2592 own_held=2592": every slot an L3-secured copy of a node
# still on the card) and stood idle -- ten of ten ``py-spy dump`` of the process during such a prefill show its thread in ``wait_or_stop
# (l3_secured.py:950)``. Nobody asked again: 191 nodes = 97 % of the session stayed device-only. The next long request took the card
# ("EVICT-UNBACKED-DROP"), and the session, sent again, computed everything: "FORMHP-REPREFILL ... prompt=523695 session_prefix_known=523264
# matched=0 ... lost=523264 cause=anchor_miss:store_miss_unsecured" (Z1E84, 86.0 s against 0.7 s from the card).
#
# THE RULE (L2 is a passage; the L2 -> L3
# write never holds still): a pass that was refused for ROOM (1) hands the copied pages of the session's own chain back itself (the L2
# passage, ``tree.pdflip_idle_passage``, (457): the sweep's claim-time spill passes over the claimer's ancestors, which on one long session
# are every L2 copy there is) and sweeps again at once when that freed slots; (2) otherwise waits for the next EVENT of that room -- the
# write-behind finished a cycle (it copied and is caught up: ``l3_secured.cycles``), the hand-over writer freed a page -- not for the next
# forward. The write-behind is woken by the claim's own ``l3_secured.request``. No clock, no thread, no new state on the tree: two counters
# compared on the idle iteration that runs anyway (<= 50 ms apart at the idle ladder's cap), one node per pass as before (an arriving request
# waits at most one node's issue), nothing while a batch runs or a request waits (``idle_gate``).
# Single user only (``anchor_arena_grow.single_user``: the detached Form B host): on a TP / PP group the passes are lockstep events
# (replicated gate) and stay exactly as they were.

LINE_PUMP = "PDFLIP-D-IDLE-PUMP"
#: instrument, since boot: episodes begun, of them ended with nothing left / ended by a forward, sweeps an event re-armed, nodes those issued
PUMP_STATS = {"episodes": 0, "drained": 0, "by_forward": 0, "rearmed": 0, "issued": 0}
#: seconds between two progress lines of one episode
PUMP_LOG_S = 10.0


def idle_pump_on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_PDFLIP_D_IDLE_PUBLISH_PUMP.get())
    except Exception:  # noqa: BLE001 -- the env layer is not up: the default
        return str(os.environ.get("FLLIPER_PDFLIP_D_IDLE_PUBLISH_PUMP", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _pump_single_user(scheduler) -> bool:
    try:
        from flliper.srt.mem_cache import anchor_arena_grow as _aag

        return bool(_aag.single_user(scheduler.tree_cache))
    except Exception:  # noqa: BLE001 -- cannot tell: not single-user (the passes of before)
        return False


def pump_snapshot(scheduler) -> Optional[tuple]:
    """The events after which a refused idle pass may find room, as one tuple (memory reads, no lock, no device): the write-behind's
    finished cycles (``l3_secured.cycles``: it copied and is caught up -- the passage can hand those pages back) and the hand-over writer's
    frees. NOT the L3 record's generation and not the write-through count ((457)): the first moves per published chunk, ~25 times a second
    while the writer runs, and each move cost a tree walk that issued nothing (Z1E85: 187 in 6.7 s); an ack only completes slots the writer
    then copies -- its cycle is the event. None = unreadable (the pump then never arms: the passes of before)."""
    try:
        from flliper.srt.mem_cache import l3_secured as _l3s

        return (int(_l3s.cycles()), int(_l3s.HAND_STATS.get("freed", 0) or 0))
    except Exception:  # noqa: BLE001
        return None


def _pump_wait(scheduler, stats: dict, issued: int, before: Optional[tuple]) -> Optional[tuple]:
    """The snapshot this pass waits on, or None (no wait: the next forward re-arms the pass, as before). Armed only for a pass that issued
    nothing although nodes were un-backed AND named room as a reason (the KV arena refused a claim, the anchor arena stopped the sweep, the
    pin budget skipped a node): every other refusal is not healed by one of the snapshot's events."""
    try:
        if before is None or issued or int(stats.get("unbacked", 0) or 0) <= 0:
            return None
        room = (int(stats.get("arena_refused", 0) or 0) > 0 or stats.get("stopped") == "mamba_full"
                or int(stats.get("skipped_pending", 0) or 0) > 0)
        if not room or not _pump_single_user(scheduler):
            return None
        return before
    except Exception:  # noqa: BLE001 -- unknown: no wait
        return None


#: (457) instrument, since boot: passages asked by the pump, of them with slots freed, slots freed
PUMP_ROOM_STATS = {"asked": 0, "freed_calls": 0, "slots": 0}


def _pump_make_room(scheduler, stats: dict) -> bool:
    """(457) the pump's own room: one L2 passage (``tree.pdflip_idle_passage``: write-free, memory reads of the write-behind's record) for a
    pass that waits for room. True = slots were freed (sweep again now). ONCE between two issued nodes (``_pdflip_idle_pump_room_tried``,
    cleared by the pass that issues): a passage that freed slots the sweep still could not use (another pool refuses) is not repeated per
    idle iteration -- the event wait takes over. Never raises."""
    try:
        if not isinstance(getattr(scheduler, "_pdflip_idle_pump_wait", None), tuple):
            return False   # the pump is not armed for this pass (switch off, a TP group, no room reason, nothing un-backed)
        if getattr(scheduler, "_pdflip_idle_pump_room_tried", False):
            return False
        fn = getattr(scheduler.tree_cache, "pdflip_idle_passage", None)
        if not callable(fn):
            return False
        scheduler._pdflip_idle_pump_room_tried = True
        PUMP_ROOM_STATS["asked"] += 1
        freed = int(fn(0) or 0)
        if freed > 0:
            PUMP_ROOM_STATS["freed_calls"] += 1
            PUMP_ROOM_STATS["slots"] += freed
        return freed > 0
    except Exception as exc:  # noqa: BLE001 -- no room made: the event wait stands
        logger.debug("%s make-room raised %r", LINE_PUMP, exc)
        return False


def _pump_forward(scheduler, fct: int) -> None:
    """A forward ran since the last idle pass: an open pump episode ends here (a request took the loop), with what it left."""
    ep = getattr(scheduler, "_pdflip_idle_pump_ep", None)
    if not isinstance(ep, dict) or ep.get("fct") == int(fct):
        return   # no episode, or the same forward count: the episode's own next pass (nodes were left, the last pass issued)
    scheduler._pdflip_idle_pump_ep = None
    scheduler._pdflip_idle_pump_room_tried = False
    PUMP_STATS["by_forward"] += 1
    logger.info("%s end=forward issued=%d sweeps=%d rearmed=%d s=%.1f unbacked_left=%d of %d (a forward ran: the pump stands while a batch "
                "runs or a request waits; what is left is asked again at the next idle pass)", LINE_PUMP, ep["issued"], ep["sweeps"],
                ep["rearmed"], time.monotonic() - ep["t0"], ep["left"], ep["unbacked0"])


def _pump_note(scheduler, stats: dict, issued: int, fct: int, rearmed: bool, pumped: bool = False) -> None:
    """The episode's instrument: begin (the first pass that waits on an event), progress every ``PUMP_LOG_S``, end (nothing left). Never
    raises; nothing here decides anything."""
    try:
        waits = bool(pumped) or isinstance(getattr(scheduler, "_pdflip_idle_pump_wait", None), tuple)   # (457) armed: waits, or made its room
        ep = getattr(scheduler, "_pdflip_idle_pump_ep", None)
        unbacked = int(stats.get("unbacked", 0) or 0)
        left = max(0, unbacked - issued)
        if not isinstance(ep, dict):
            if not waits:
                return
            ep = scheduler._pdflip_idle_pump_ep = {"t0": time.monotonic(), "log": time.monotonic(), "unbacked0": unbacked, "issued": 0,
                                                    "sweeps": 0, "rearmed": 0, "left": left, "fct": int(fct)}
            PUMP_STATS["episodes"] += 1
            logger.info("%s begin unbacked=%d refused=%s arena_refused=%s stopped=%s pending=%s (an idle pass was refused for arena room: it "
                        "is asked again at the next event of that room -- an L3 copy published, a hand-over free, a write-through ack -- "
                        "instead of at the next forward; FLLIPER_PDFLIP_D_IDLE_PUBLISH_PUMP=0 = as before)", LINE_PUMP, unbacked,
                        stats.get("refused"), stats.get("arena_refused"), stats.get("stopped"), stats.get("pending"))
            return
        ep["sweeps"] += 1
        ep["issued"] += issued
        ep["left"] = left
        if rearmed:
            ep["rearmed"] += 1
            PUMP_STATS["rearmed"] += 1
            PUMP_STATS["issued"] += issued
        now = time.monotonic()
        if left <= 0:
            scheduler._pdflip_idle_pump_ep = None
            PUMP_STATS["drained"] += 1
            logger.info("%s end=drained issued=%d of %d sweeps=%d rearmed=%d s=%.1f passages=%d/%d slots=%d (every node the refused pass "
                        "left is published: the session comes back from L3 after it leaves the card; passages = with slots freed / asked, "
                        "since boot)", LINE_PUMP, ep["issued"], ep["unbacked0"], ep["sweeps"], ep["rearmed"], now - ep["t0"],
                        PUMP_ROOM_STATS["freed_calls"], PUMP_ROOM_STATS["asked"], PUMP_ROOM_STATS["slots"])
        elif now - ep["log"] >= PUMP_LOG_S:
            ep["log"] = now
            logger.info("%s progress issued=%d of %d unbacked_left=%d sweeps=%d rearmed=%d s=%.1f waiting=%d passages=%d/%d slots=%d",
                        LINE_PUMP, ep["issued"], ep["unbacked0"], left, ep["sweeps"], ep["rearmed"], now - ep["t0"], int(waits),
                        PUMP_ROOM_STATS["freed_calls"], PUMP_ROOM_STATS["asked"], PUMP_ROOM_STATS["slots"])
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.debug("%s note raised %r", LINE_PUMP, exc)


# ---- part 1b: the publisher between D decode rounds (PUBLISH-SWEEP-BG) ----------

LINE_BG = "PDFLIP-PUBLISH-SWEEP-BG"


def bg_publish_on() -> bool:
    from flliper.srt.environ import envs

    if str(os.environ.get("FLLIPER_PDFLIP_DUAL_LAYOUT", "")).strip() == "1":
        # y9e port (flip/INT8 line): the dual layout never flips, its D publishes through the
        # told/anchor path; the default-ON sweep must not change the dual default (Dual-Boots
        # b9j-b9l ran without it). Dual stays as it was.
        return False
    return bool(envs.FLLIPER_PDFLIP_PUBLISH_SWEEP_BG.get()) and _group_on()


def _waiting_held(scheduler) -> bool:
    """L3KEEP-1028: the waiting queue is HELD -- the last iteration ran a pure decode batch although requests waited,
    so the admission found nothing it could take (Form B: ``D-ADMIT-REFUSED res=NO_TOKEN`` while the KV stage is
    full). A one-node background publish then delays no admission. Metal: formb137/formb138 printed every one of
    their 146/79 ``Decode batch`` lines with ``#queue-req`` > 0, so the "waiting" gate shut every background pass
    (0 ``PDFLIP-PUBLISH-SWEEP-BG`` lines) and the turn-end chains the full arena had refused (``S108 TURN-END-DEFER
    why=arena_claim``, ``deferred_open=63/35`` at the last turn end) stayed device-only until the stop: Form B never
    flips, so the flip's flush this pass was built to lighten never comes. ``last_batch`` is replicated (TP
    lockstep); unknown = not held (the old gate).

    FORM B ONLY (review f1e921b0a, ``FLLIPER_FORMHP``): on the 27B flip forms a waiting D queue beside a decode batch
    is the T_halb set collecting (RULES R3/R4) and the flip's flush is the backstop this pass lightens -- their gate
    stays exactly as it was."""
    try:
        from flliper.srt.environ import envs

        if not envs.FLLIPER_FORMHP.get():
            return False
    except Exception:  # noqa: BLE001 - a gate never raises; unknown form = the old gate
        return False
    lb = getattr(scheduler, "last_batch", None)
    fm = getattr(lb, "forward_mode", None)
    is_decode = getattr(fm, "is_decode", None)
    try:
        return bool(callable(is_decode) and is_decode())
    except Exception:  # noqa: BLE001 - a gate never raises
        return False


def bg_gate(scheduler) -> Optional[str]:
    """None = a background pass may run now; else why not. Replicated state
    only (every TP rank reaches the hook once per loop iteration)."""
    if not getattr(scheduler, "enable_hierarchical_cache", False):
        return "no_hicache"
    tc = getattr(scheduler, "tree_cache", None)
    if tc is None or not hasattr(tc, "publish_unbacked_sweep"):
        return "no_sweep"
    if getattr(scheduler, "pdflip_dormant", False):
        return "dormant"  # the KV pool is paused: nothing may read its pages
    if getattr(scheduler, "_engine_paused", False):
        return "paused"
    rb = getattr(scheduler, "running_batch", None)
    if rb is None or rb.is_empty():
        return "idle"  # D-IDLE-PUBLISH's case (on_idle)
    if len(getattr(scheduler, "waiting_queue", ()) or ()) > 0 and not _waiting_held(scheduler):
        return "waiting"  # an admission is pending: no publish work before it
    if getattr(scheduler, "chunked_req", None) is not None or getattr(scheduler, "anchor_tails", None):
        return "chunked"
    return None


def bg_publish_tick(scheduler) -> Optional[dict]:
    """One bounded background pass from the scheduler's group-uniform point
    (after ``check_hicache_events``). The nodes the flip's flush would publish
    (finished requests' tails, left un-backed by the write_back policy) are
    published a few at a time WHILE D decodes, so the flush finds a small
    backlog instead of 110-121 nodes (1.9-2.8 s of issue, INT8 boot
    4cf740ad50). Cadence = ``forward_ct`` (replicated under TP lockstep, no
    wall clock); at most ``..._MAX_ISSUE`` node(s) per pass; only nodes no
    running request references whose parent is backed
    (``publish_unbacked_sweep(background=True)``). The flush is untouched: what
    is still un-backed at the flip is published there exactly as before, and
    the write-throughs this issues are drained by the loop's own
    ``check_hicache_events`` / the flush's join. Never raises."""
    if not bg_publish_on():
        return None
    try:
        from flliper.srt.environ import envs

        every = max(1, int(envs.FLLIPER_PDFLIP_PUBLISH_SWEEP_BG_EVERY.get()))
        cap = max(1, int(envs.FLLIPER_PDFLIP_PUBLISH_SWEEP_BG_MAX_ISSUE.get()))
        max_tokens = max(0, int(envs.FLLIPER_PDFLIP_PUBLISH_SWEEP_BG_MAX_TOKENS.get()))
    except Exception:  # noqa: BLE001
        every, cap, max_tokens = 64, 1, 8192
    fct = int(getattr(scheduler, "forward_ct", 0) or 0)
    if fct <= 0 or fct % every != 0:
        return None
    if getattr(scheduler, "_pdflip_bg_publish_last_fct", None) == fct:
        return None  # an iteration that ran no forward: once per forward count
    if bg_gate(scheduler) is not None:
        return None
    scheduler._pdflip_bg_publish_last_fct = fct
    try:
        stats = scheduler.tree_cache.publish_unbacked_sweep(
            max_issue=cap, background=True, bg_max_tokens=max_tokens) or {}
    except Exception as e:  # noqa: BLE001 -- a publisher never takes the loop down
        logger.warning("%s raised %s: %s", LINE_BG, type(e).__name__, e)
        return None
    issued = int(stats.get("issued", 0) or 0)
    n = int(getattr(scheduler, "_pdflip_bg_publish_n", 0) or 0) + 1
    scheduler._pdflip_bg_publish_n = n
    if issued:
        total = int(getattr(scheduler, "_pdflip_bg_publish_issued", 0) or 0) + issued
        scheduler._pdflip_bg_publish_issued = total
        # one marker line per 30 s (review 1270 #8; monotonic, log only)
        _now = time.monotonic()
        if _now - float(getattr(scheduler, "_pdflip_bg_publish_log_t", -1e9)) >= 30.0:
            scheduler._pdflip_bg_publish_log_t = _now
            logger.info(
                "%s pass=%d issued=%d unbacked=%s skipped_bg=%s pending=%s refused=%s "
                "issue_ms=%s cumulative_issued=%d (D decoding: finished requests' un-backed "
                "nodes published between rounds, not in the flip's flush)",
                LINE_BG, n, issued, stats.get("unbacked"), stats.get("skipped_bg"),
                stats.get("pending"), stats.get("refused"), stats.get("issue_ms"), total)
    return stats


# ---- part 2: the quiesce that does not wait for its own publish ------------------


def quiesce_verdict(scheduler, group_idle: bool, tp_group_verdict: bool) -> Optional[str]:
    """Part 2: the detail of a QUIESCED answer, or None (the flush proceeds
    as before: reset if idle, refuse otherwise).

    Called on EVERY rank of the group in the same pass (the tp-group verdict
    path) whenever ``group_idle`` is False -- that bit is already reduced over
    the group, so the second reduction below is posted uniformly."""
    if group_idle or not tp_group_verdict or not quiesce_nonblock_on():
        return None
    if not getattr(scheduler, "enable_hierarchical_cache", False):
        return None
    pp_size = int(getattr(getattr(scheduler, "ps", None), "pp_size", 1) or 1)
    if pp_size > 1:
        return None  # the PP vote lap is its own protocol; D is TP only
    own = list(scheduler.idle_blockers())
    hard = hard_blockers(own)
    (any_hard,) = scheduler.tree_cache.hicache_group_max(
        [int(bool(hard))], label="flush_cache/nonblock_hard"
    )
    if int(any_hard) != 0:
        return None
    return (
        "%s quiesced: group has no blocker but its own HiCache publish in flight "
        "(this rank %s); tree, pools and in-flight writes kept -- the sleep leg drains "
        "them (group loop), publishes the rest (#1470), joins the store queue (#1470b) "
        "and resets BEFORE the kv_cache pause" % (LINE_QUIESCE, ", ".join(own) or "none")
    )


LINE_S104_DEFER = "S104 FLUSH-DEFER-RESET"
_S104_N = [0]


def s104_defer_reset_verdict(scheduler, group_idle: bool, tp_group_verdict: bool,
                             unbacked_left: int = 0, flip_quiesce: bool = False) -> Optional[str]:
    """S104: the detail of a DEFERRED reset, or None (the flush resets as before).

    THE METAL (rc22 boot ..._9c40fe40a2_1020_094747, D TP=3 Form A). The front's quiesce
    ``/flush_cache`` ran its #1470 loop against a KV arena held in full by the trees (``S83 VICTIM-CENSUS
    site=flush_end slots=6485 free=0 pinned=6485 tree_slots=6485 unpinned_complete=0``): every claim refused
    (``#1421 BACKUP-REFUSED why=arena_claim`` / ``parent_unbacked``), ``#1470 FLUSH-PUBLISH issued=0
    unbacked_left=14 in_flight_after=0``. Nothing was in flight, so the group verdict was IDLE, B1 had nothing to
    hand over, and THIS flush reset the tree: ``#1470 FLUSH-UNBACKED site=flush nodes=14 tokens=10432``, five park
    ends ``S85 PARK-END-UNBACKED lost_tokens=1536/1792/2496/1920/1920``. The sleep leg's S86 SLEEP-L3-RELEASE --
    the step built for exactly this arena (it gives back the slots L3 holds, agreed over the group, BEFORE the
    loop claims) -- ran one second later on the empty tree (``PDFLIP-RELEASE-FLUSH-DEDUP ... the quiesce
    flush's reset is current``; rc22: 3 of 17 sleeps, rc24: 1 of 9, rc25: 1 of 2 took this quiesce reset).

    THE RULE. On group D, in the tp-group verdict path (every rank runs this flush in the same pass, ``group_idle``
    already reduced over the group), an idle quiesce asks the group once (one MAX, posted uniformly) whether any
    rank's tree still holds device KV the reset would drop (``unbacked_census``: neither ``backuped`` nor
    ``l3_present`` -- the FLUSH-UNBACKED predicate, so a byteless anchor or a host-backed node never defers). If so
    the reset moves to the sleep leg, exactly as B1 moves it for a publish in flight: the tree, pools and arena
    references stay, the answer is "quiesced" (200), and the release leg runs S86 (release the L3-proven slots),
    its own loop (now with room), the store join and the reset. Nothing is kept back and no reserve is made:
    the reset that would have dropped the nodes simply runs after the step that frees their room. Other groups,
    a rank-local verdict and an idle tree with nothing to drop answer None (the flush as before).

    Review A1 (nf-review-s104-1020): ONLY the front's flip quiesce (``flip_quiesce``, the replicated
    ``FlushCacheReqInput.pdflip_flip_quiesce`` the front sets in ``Front.quiesce``) may defer -- a sleep leg follows
    it. Every other /flush_cache (operator, test, removing wrong data) resets as before; it
    posts no collective here."""
    if not flip_quiesce or not group_idle or not tp_group_verdict:
        return None
    if _group() != "D" or not getattr(scheduler, "enable_hierarchical_cache", False):
        return None
    pp_size = int(getattr(getattr(scheduler, "ps", None), "pp_size", 1) or 1)
    if pp_size > 1:
        return None
    tc = getattr(scheduler, "tree_cache", None)
    gm = getattr(tc, "hicache_group_max", None)
    if not callable(gm):
        return None
    try:
        cen = unbacked_census(tc)
    except Exception:  # noqa: BLE001 - a census that cannot answer counts as "drops something": defer (fail safe)
        logger.warning("%s census raised: this rank votes defer", LINE_S104_DEFER, exc_info=True)
        cen = {"nodes": 1, "tokens": 0, "ids": []}
    mine = int(cen.get("nodes", 0) or 0)
    (any_drop,) = gm([int(mine > 0)], label="flush_cache/s104_defer_reset")
    if int(any_drop) == 0:
        return None
    _S104_N[0] += 1
    return (
        "%s n=%d quiesced: the group is idle but a reset now would drop device KV with no copy (this rank "
        "nodes=%d tokens=%d ids=%s unbacked_left=%d) -- tree, pools and arena references kept; the sleep leg "
        "runs S86 SLEEP-L3-RELEASE, publishes the rest (#1470), joins the store queue (#1470b) and resets "
        "BEFORE the kv_cache pause" % (LINE_S104_DEFER, _S104_N[0], mine, int(cen.get("tokens", 0) or 0),
                                       list(cen.get("ids", []) or [])[:16], int(unbacked_left or 0))
    )


def quiesce_sweep_blocking(scheduler, stats: dict, tp_group_verdict: bool) -> bool:
    """Part 2: must the quiesce's FLUSH-PUBLISH keep its blocking loop
    (drain, re-sweep)? False = one issuing pass was enough: nothing is left
    un-issued, the in-flight writes are the sleep leg's to drain."""
    if not tp_group_verdict or not quiesce_nonblock_on():
        return True
    if not getattr(scheduler, "running_batch", None) or not scheduler.running_batch.is_empty():
        return True
    left = int((stats or {}).get("unbacked", 0) or 0) - int((stats or {}).get("issued", 0) or 0)
    return left > 0


# ---- 1403 (NF nf9 1004_105315): the flush sweep's no-progress memo ------------


def sweep_memo_on() -> bool:
    """FLLIPER_PDFLIP_FLUSH_SWEEP_MEMO: skip the quiesce poll's re-sweep while a
    measured no-progress round is still in force. Default off until metal."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_PDFLIP_FLUSH_SWEEP_MEMO.get())


def inflight_count(tree_cache) -> int:
    """Replicated in-flight count: write-throughs plus store writes."""
    if tree_cache is None:
        return 0
    return (len(getattr(tree_cache, "ongoing_write_through", {}) or {})
            + len(getattr(tree_cache, "ongoing_backup", {}) or {}))


def sweep_no_progress(stats: dict) -> bool:
    """A round that left nodes un-backed, issued nothing and held nothing in
    flight: by kvs2 W3 (no pin frees, no write lands) a repeat round cannot do
    better -- across polls this is the 1.2 s sweep per quiesce poll measured on
    nf9 (P.log 144297: unbacked=18 issued=0 sweep_ms=1221.1, every poll)."""
    return (int((stats or {}).get("issued", 0) or 0) == 0
            and int((stats or {}).get("pending", 0) or 0) == 0
            and int((stats or {}).get("unbacked", 0) or 0) > 0)


def arena_free(tree_cache):
    """Room state of the host KV arena as a stamp part (None if the pool does not say). Cheap, no tree walk.
    S13 A2: NOT ``available_size()`` -- on the arena pool that is ``slots - claimed`` (COMPLETE slots count as
    free, arena_pool.py), so a COMPLETE slot turning free moves nothing there. Arena pool: the tuple
    ``(complete, claimed)`` of ``arena.stats()`` (free = slots - complete - claimed, every claim, completion and
    free moves it). Pools without an arena: ``available_size()``."""
    try:
        pool = getattr(getattr(tree_cache, "cache_controller", None), "mem_pool_host", None)
        arena = getattr(pool, "arena", None)
        if arena is not None:
            st = arena.stats()
            return (int(st["complete"]), int(st["claimed"]))
        fn = getattr(pool, "available_size", None)
        return int(fn()) if callable(fn) else None
    except Exception:  # noqa: BLE001 - a stamp part never takes the poll down
        return None


def sweep_state_stamp(tree_cache, scheduler=None) -> tuple:
    """h16v S12 (Nachreview 2, V2) + S13 A1/A2: in-flight count, arena room (complete, claimed) AND the
    scheduler's ``forward_ct`` -- any state change moves the stamp. ``forward_ct`` moves at every executed
    batch in EVERY event loop (Scheduler._run_batch_forward), so a batch between two polls voids the memo also on D
    (pp=1 overlap loop, which never calls quiesce_end('batch'))."""
    return (inflight_count(tree_cache), arena_free(tree_cache), int(getattr(scheduler, "forward_ct", -1)))


def sweep_memo_set(scheduler, tree_cache) -> None:
    scheduler._pdflip_flush_sweep_memo = sweep_state_stamp(tree_cache, scheduler)


def sweep_memo_clear(scheduler) -> None:
    """h16v S12 V2: the stamp belongs to ONE quiesce on ONE tree; reset, batch and quiesce end drop it."""
    scheduler._pdflip_flush_sweep_memo = None


def sweep_memo_hit(scheduler, tree_cache) -> bool:
    """True while in-flight count and free arena room stand where the no-progress round left them -- under the
    sweep's own gate (nothing running/waiting/chunked) every un-backing and pin release moves the count, every
    arena claim/free moves the room, so an unchanged stamp means the tree and the arena are exactly as futile as
    they were. Cleared at quiesce end (reset or batch) and at the tree reset."""
    stamp = getattr(scheduler, "_pdflip_flush_sweep_memo", None)
    return stamp is not None and stamp == sweep_state_stamp(tree_cache, scheduler)


# ---- F5c (NF-PGAP 1016): what goes into the reset un-backed, named -----------------

LINE_UNBACKED = "#1470 FLUSH-UNBACKED"


def unbacked_census(tree_cache) -> dict:
    """Device nodes whose KV is neither on the host (``backuped``) nor in the store (``l3_present``) -- the reset
    drops their KV and a later request recomputes it. The sweep's own predicate (``publish_unbacked_sweep``);
    ``pending`` = of those, a write-through still in flight. Read-only."""
    out = {"nodes": 0, "tokens": 0, "pending": 0, "ids": []}
    walk = getattr(tree_cache, "_collect_all_nodes", None)
    if not callable(walk):
        return out
    try:
        from flliper.srt.mem_cache.unified_radix_cache import BASE_COMPONENT_TYPE
    except Exception:  # noqa: BLE001
        return out
    root = getattr(tree_cache, "root_node", None)
    for node in walk():
        if node is root or getattr(node, "evicted", False) or getattr(node, "backuped", False) \
                or getattr(node, "l3_present", False):
            continue
        try:
            if node.component_data[BASE_COMPONENT_TYPE].value is None:
                continue
        except Exception:  # noqa: BLE001
            continue
        out["nodes"] += 1
        out["tokens"] += len(getattr(node, "key", ()) or ())
        if getattr(node, "write_through_pending_id", None) is not None:
            out["pending"] += 1
        if len(out["ids"]) < 16:
            out["ids"].append(getattr(node, "id", "?"))
    return out


def _dropped_by_reset(node, root) -> bool:
    """``unbacked_census``'s predicate for one node: device KV neither on the host nor in the store."""
    if node is None or node is root or getattr(node, "evicted", False) or getattr(node, "backuped", False) \
            or getattr(node, "l3_present", False):
        return False
    try:
        from flliper.srt.mem_cache.unified_radix_cache import BASE_COMPONENT_TYPE

        return node.component_data[BASE_COMPONENT_TYPE].value is not None
    except Exception:  # noqa: BLE001
        return False


#: S85 (rc19 boot ..._10e9b2b492_1019_230333, pdflip-106-2655): the park-end chain of a parked request went into
#: the sleep reset un-backed -- the KV arena was pinned in full (complete=6485 pinned=6485), every write-through of
#: the chain refused (``#1421 BACKUP-REFUSED why=arena_claim node=6298 depth=199232``), and the reset dropped it
#: (``#1470 FLUSH-UNBACKED nodes=27 ... ids=[6298, 6305, ..., 6333]``, 6333 = the PARK-END-ANCHOR-FIRST node,
#: depth 206080). The resume read the store to 198592 and 7488 tokens were recomputed; no line said so: S80 asks
#: only at P's wake probe of a read that ran during the flip, S81 watches only CLAIMED share-0 slots (these pages
#: were never claimed). Named here, at the moment of the loss, per park-end node.
LINE_PARK_END = "S85 PARK-END-UNBACKED"


def park_end_unbacked(tree_cache) -> list:
    """S85: every park-end node (``_pdflip_park_end_nodes``, PARK-END-ANCHOR-FIRST) whose chain loses KV with this
    reset: the store then ends at the START of the shallowest dropped node of the chain -- everything from there to
    the park-end depth is unreadable for the resume (exact, from the tree; read-only)."""
    out = []
    ends = list(getattr(tree_cache, "_pdflip_park_end_nodes", None) or ())
    root = getattr(tree_cache, "root_node", None)
    depth_of = getattr(tree_cache, "pdflip_node_depth", None)
    if not ends or not callable(depth_of):
        return out
    for end in ends:
        if getattr(end, "evicted", False):
            continue
        chain = []
        n = end
        while n is not None and n is not root:
            chain.append(n)
            n = getattr(n, "parent", None)
        dropped = [n for n in chain if _dropped_by_reset(n, root)]
        if not dropped:
            continue
        top = dropped[-1]                                      # the shallowest dropped node of the chain
        depth = int(depth_of(end))
        store_end = int(depth_of(top)) - len(getattr(top, "key", ()) or ())
        out.append({"rid": getattr(end, "pdflip_park_rid", "?"), "node": getattr(end, "id", "?"),
                    "depth": depth, "store_end": store_end, "lost_tokens": depth - store_end,
                    "unbacked_nodes": len(dropped)})
    return out


_UNBACKED_N = [0, 0]   # resets seen, resets with un-backed KV


def note_unbacked_at_reset(tree_cache, site: str = "flush", paused: int = -1, open_ms: float = -1.0) -> dict:
    """F5c: one line per reset that drops un-backed KV (and the denominator every 64th clean reset), so the store
    loss of a sleep reset is measured, never silent."""
    c = unbacked_census(tree_cache)
    _UNBACKED_N[0] += 1
    if c["nodes"]:
        _UNBACKED_N[1] += 1
    if c["nodes"] or _UNBACKED_N[0] % 64 == 1:
        (logger.warning if c["nodes"] else logger.info)(
            "%s site=%s nodes=%d tokens=%d pending=%d ids=%s resets=%d with_unbacked=%d paused_sweeps=%d "
            "quiesce_open_ms=%.0f (device KV neither on the host nor in the store goes with this reset -- a later "
            "request recomputes it; paused_sweeps = bubble sweeps the open quiesce left to the #1470 loop)",
            LINE_UNBACKED, site, c["nodes"], c["tokens"], c["pending"], c["ids"], _UNBACKED_N[0], _UNBACKED_N[1],
            int(paused), float(open_ms))
    try:
        c["park_end"] = park_end_unbacked(tree_cache) if c["nodes"] else []
    except Exception:  # noqa: BLE001 - an instrument never blocks the reset
        c["park_end"] = []
    for pe in c["park_end"]:
        logger.warning(
            "%s rid=%s node=%s depth=%d store_end=%d lost_tokens=%d unbacked_nodes=%d site=%s (the park-end chain of "
            "a parked request goes into this reset un-backed: its resume reads the store only to store_end -- P or D "
            "recomputes lost_tokens; target 0)", LINE_PARK_END, pe["rid"], pe["node"], pe["depth"], pe["store_end"],
            pe["lost_tokens"], pe["unbacked_nodes"], site)
    return c
