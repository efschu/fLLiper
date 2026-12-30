"""formhp-roomgate-1028 FORMHP-ROOM-GATE: the chunk room is lent only for a request the admission will take.

formb135 (boot_..._9b9a0a1849_1028_075310, 6 agents with 130-196k context, KV 524288 at the top stage, ~3 fit): the prefill
pass lent the chunk room (``FORMHP-KVELASTIC grow ... slots_per_layer=81->58 arena_mib=-2612``, ``CHUNK-ROOM give 3940 MiB
... remaining 19050``) for a queued request BEFORE the adder priced it; the adder refused it (``PDFLIP D-ADMIT-REFUSED ...
gate=lifetime price=146438 budget=18152`` -- its 142k-row host load-back plus max_new against ~20k free KV tokens), no chunk
ran, and the next round tick handed the room back (``shrink ... 58->81 +2612``, ``FORMHP-ROOM-HANDBACK ... INTERRUPTED by a
new chunk-room lend``). 121 grow, 124 shrink, 126 refusals, 140 hand-backs; py-spy on TP0 showed the
scheduler thread in ``set_transient`` (grow -> d_seat_vram.set_spans; shrink -> fill_free) between the decode rounds,
scheduler CPU 116 ms per round (formb129: 48), bs6 170.7 ms per round (LANG best 55.6).

Three parts, each its own switch (default ON):

1. ``FLLIPER_FORMHP_ROOM_ADMIT_GATE`` -- the admission's KV price first: a queued request whose lifetime price (the adder's
   ``add_one_req``: extend incl. host load-back + min(max_new - out, CLIP) + page) does not fit the KV budget (allocator free +
   tree evictable - the running requests' decode reservation) lends no room. The estimate errs toward ADMIT (no mamba gap,
   no fundable floor / commitment ledger, the whole evictable count): a request it lets through that the adder then refuses
   is caught by (2). No verdict (the room counts the request as before) when the budget cannot be read, under per-chunk
   admission or with the prefill-spill relaxation.
2. ``FLLIPER_FORMHP_ROOM_REFUSAL_MEMO`` -- event driven, no time spin: a request the admission refused (D-ADMIT-REFUSED) or
   a room lent for it that went back without a prefill forward lends no room again until the state changes -- a running
   request ends / a seat frees (the running set, the chunked request, the admission limiter), the KV stage changes
   (``HostKvElastic.tokens``), or its own match changes (device prefix / host hit).
3. Always (an instrument): a grow followed by a shrink of the chunk room with no extend forward in between is a DEFECT,
   counted (``ChunkFit.room_pairs``) and named in a throttled ``FORMHP-ROOM-PAIR`` line (formhp_chunk_fit.ChunkFit.room).

formhp-dstall-1107 (boot 230v7d, 36c5913ee, D.log, two 761k-token requests queued behind three 340k sessions, KV 1048576):
the pre-check of (1) read the budget BEFORE the adder's lock. ``add_one_req`` locks the request's own matched prefix
(``_lock_node(req.last_node)`` -> ``inc_lock_ref``: every node of the path with ``lock_ref == 0`` leaves the evictable count) and
judges the lifetime gate AGAIN inside the lock (``gate=lifetime_locked``): ``D-ADMIT-REFUSED ... price=393097
budget=334279.67 prefix=372544`` where the pre-lock count was 706823.67 -- the whole 372544-row prefix was evictable until the lock
took it. The pre-check (price 393097 < 706823) let the request through, the room was lent (9 GiB, ``FORMHP-CHUNK-ROOM LONGREST BEGIN
rest 13421 rows``), the adder refused, the room went back: 160 empty lends in 30 min (v6b: 4), 42.9 s of decode waiting at the
hand-back gate, and every other lend ran the decode on a 9 GiB smaller arena (cold 2000 / round, rounds of 100-240 ms). The pre-check
now judges against the budget AFTER the request's own lock (:func:`own_lock_drop`, read-only, the FULL component's rule of
``acquire_component_lock``), and ``FORMHP-DSTALL`` names the decode time a lend that never ran cost (``note_empty_lend`` /
``note_gate_wait``).
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("flliper.srt.managers.scheduler")

MARK = "FORMHP-ROOM-GATE"
#: one gate line at most every LINE_EVERY_S (the counters ride in it)
LINE_EVERY_S = 10.0


def _switch(name: str) -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself, default ON
        import os

        raw = str(os.environ.get(name, "") or "").strip().lower()
        return not raw or raw not in ("0", "false", "off", "no")


def admit_gate_on() -> bool:
    return _switch("FLLIPER_FORMHP_ROOM_ADMIT_GATE")


def refusal_memo_on() -> bool:
    return _switch("FLLIPER_FORMHP_ROOM_REFUSAL_MEMO")


def starve_gate_on() -> bool:
    """formhp-longctx-1109 ``FLLIPER_FORMHP_ROOM_STARVE_GATE`` (default ON): a request the starvation guard holds behind its head lends no room."""
    return _switch("FLLIPER_FORMHP_ROOM_STARVE_GATE")


def all_rows_on() -> bool:
    """formhp-longctx-1109 ``FLLIPER_FORMHP_ROOM_GATE_ALL_ROWS`` (default ON): every seatable request of the room's rest passes the gate, not only the
    ones >= ROOM_MIN_ROWS (230v7w2: the 930-row turns the guard held lent 259 empty rooms in 8 min)."""
    return _switch("FLLIPER_FORMHP_ROOM_GATE_ALL_ROWS")


def _rid(req: Any) -> str:
    return str(getattr(req, "rid", id(req)))


class RoomGate:
    """Per host scheduler (``sched._formhp_room_gate``)."""

    def __init__(self) -> None:
        #: rid -> (the request key at its refusal (``req_key``), the KV funds then, the refusal margin) -- the room is not
        #: lent for it while the key is unchanged AND the funds did not rise by the margin (formhp-admitlife-1028, review
        #: K4); funds/margin None = a refusal without a price (seat, twin pass, pair memo): the key alone lifts it
        self.refused: Dict[str, tuple] = {}
        #: rids of the seated long candidates the last room grow was lent for (a pair memoizes the ones still queued)
        self.grow_for: List[str] = []
        self.n_precheck = 0  # passes a long candidate was kept out of the room by the KV price
        self.n_memo = 0  # passes a long candidate was kept out of the room by an unchanged refusal
        self.n_refusals = 0  # admission refusals noted
        self.n_pair_memo = 0  # rids memoized because their room went back without a forward
        self.n_memo_funds = 0  # memos lifted because the KV funds rose by the refusal margin (same key)
        #: rid -> rows of the host load-back the admission could not pay (``gate=loadback_no_room``): no room for it until the
        #: allocator's FREE rows reach them (formhp-roomgate-lb-1107; the running-set key cannot lift it)
        self.loadback: Dict[str, Dict[str, Any]] = {}
        self.n_pass = 0  # passes begun (pass_begin): the load-back hold reads the free rows once per pass
        self.n_loadback = 0  # passes a long candidate was kept out of the room by an unpaid load-back
        self.n_locked = 0  # passes a long candidate was kept out of the room by the budget AFTER its own prefix lock (formhp-dstall-1107)
        self.n_starve = 0  # formhp-longctx-1109: decisions a candidate was kept out of the room because the starvation guard holds it behind its head
        self.n_short = 0   # formhp-longctx-1109: decisions a candidate BELOW ROOM_MIN_ROWS was kept out (before 1109 the gate never asked those)
        self._line_t = 0.0
        #: (state key, budget, gap, pre-check on, memo on) of the current pass (``pass_begin``), None = not begun
        self._pass: Optional[Tuple[tuple, Optional[int], int, bool, bool]] = None

    def stats(self) -> Dict[str, int]:
        return {"precheck": self.n_precheck, "memo": self.n_memo, "refusals": self.n_refusals,
                "pair_memo": self.n_pair_memo, "memo_funds": self.n_memo_funds, "memoized": len(self.refused),
                "loadback": self.n_loadback, "loadback_held": len(self.loadback), "locked": self.n_locked,
                "starve": self.n_starve, "short": self.n_short}


#: the gate of the admission's last refusal (the stamp of the adder, any request) -- an EMPTY room episode (a lend, 0 passes) is booked to it
#: (formhp_chunk_fit LONGREST END): "lifetime" / "lifetime_locked" / "loadback_no_room" / "starve_hold" / "other"
LAST_REFUSAL: Dict[str, Any] = {"gate": None}
GATE_KINDS = ("lifetime", "lifetime_locked", "loadback_no_room", "starve_hold")  # starve_hold = the aging guard of managers/admission_starvation.py


def take_last_refusal_gate() -> str:
    """The gate to book an empty episode to; read once (the next empty episode needs a refusal of its own, else ``other``)."""
    g, LAST_REFUSAL["gate"] = LAST_REFUSAL.get("gate"), None
    return g if g in GATE_KINDS else "other"


def get(sched: Any) -> RoomGate:
    g = getattr(sched, "_formhp_room_gate", None)
    if g is None:
        g = RoomGate()
        try:
            sched._formhp_room_gate = g
        except Exception:  # noqa: BLE001 -- a slotted double: a fresh gate per call (no memo, the pre-check still runs)
            pass
    return g


# ---------------------------------------------------------------------------------------------------------------------
# the state the memo waits on
# ---------------------------------------------------------------------------------------------------------------------
def state_key(sched: Any, rb: Any = None) -> tuple:
    """What a refusal waits for: the running set (a request ends / a seat frees), the chunked request, the admission
    limiter's seat count, the KV stage the elastic mapped, the disk tier's hold epoch (FORMHP-L3D). ``rb`` (formhp-seatbundle-1108): the running set to read -- inside a C++ RUN the caller
    passes the RUN's composition (``sched.running_batch`` is the RUN-start batch until the RUN ends: 230v7m the §72 safety end compared
    a key that could not change and skipped twice); None = ``sched.running_batch`` as before."""
    if rb is None:
        rb = getattr(sched, "running_batch", None)
    run = [_rid(r) for r in (getattr(rb, "reqs", None) or ())]
    cr = getattr(sched, "chunked_req", None)
    if cr is not None:
        run.append("chunked:" + _rid(cr))
    lim = getattr(getattr(sched, "admission_limiter", None), "current", None)
    tokens = None
    try:
        from flliper.srt import formhp_kv_elastic as KE

        ex = KE.installed()
        tokens = None if ex is None else int(getattr(ex, "tokens", 0) or 0)
    except Exception:  # noqa: BLE001 -- no executor: the KV stage is fixed
        tokens = None
    # FORMHP-L3D (line l3 21.12.): a request the disk tier held is free again when the epoch moves -- a RUN's refusal memo re-evaluates then
    try:
        from flliper.srt import formhp_l3d as _l3d

        l3d = _l3d.hold_epoch()
    except Exception:  # noqa: BLE001 -- no disk tier: nothing to wait for
        l3d = 0
    kr = sys.modules.get("flliper.srt.formhp_keys_rest")            # FORMHP-KEYS-REST: a request that waited for the index keys of its prefix is free again, the same
    if kr is not None:
        l3d += kr.hold_epoch()
    return (frozenset(run), lim, tokens, l3d)


def req_key(req: Any, skey: tuple) -> tuple:
    """The state plus the request's own match (a load-back that landed shortens its extend)."""
    try:
        dev = len(req.prefix_indices) if getattr(req, "prefix_indices", None) is not None else 0
    except TypeError:
        dev = 0
    return (skey, int(dev), int(getattr(req, "host_hit_length", 0) or 0))


# ---------------------------------------------------------------------------------------------------------------------
# (1) the admission's KV price, before the room
# ---------------------------------------------------------------------------------------------------------------------
def _spill_or_chunk_admit(sched: Any) -> bool:
    """True = the adder may take a request above the lifetime budget (prefill-spill) or prices only its next chunk
    (per-chunk admission): no pre-check verdict then."""
    try:
        from flliper.srt.managers import schedule_policy as SP

        if SP._pdflip_chunk_admit():
            return True
    except Exception:  # noqa: BLE001 -- unreadable: no verdict
        return True
    kso = getattr(sched, "kv_session_offload", None)
    if kso is not None:
        try:
            if int(kso.prefill_spill_free_regions() or 0) > 0:
                return True
        except Exception:  # noqa: BLE001 -- unreadable: no verdict
            return True
    return False


def kv_budget(sched: Any) -> Tuple[Optional[float], int]:
    """``(budget, cap-blind gap)``: the adder's ``rem_total_tokens`` before any admission of this pass, estimated toward
    ADMIT (allocator free + the whole tree evictable count - the running requests' decode reservation). None = unreadable."""
    alloc = getattr(sched, "token_to_kv_pool_allocator", None)
    tree = getattr(sched, "tree_cache", None)
    if alloc is None or tree is None:
        return None, 0
    try:
        avail = int(alloc.available_size())
        ev = getattr(tree, "full_evictable_size", None)
        evict = int(ev()) if callable(ev) else int(tree.evictable_size())
        try:  # the adder's own source (schedule_policy.rem_total_tokens, hybrid cache): the peel's DELIVERABLE count, cap-aware -- not the
            # reported one (mamba-locked nodes and their ancestors are counted but unpeelable); equal to it where the class defines nothing
            from flliper.srt.mem_cache.common import deliverable_evictable_cap_aware_or

            evict = min(evict, int(deliverable_evictable_cap_aware_or(tree, lambda: evict)))
        except Exception:  # noqa: BLE001 -- the reported count
            pass
    except Exception:  # noqa: BLE001
        return None, 0
    reserve = 0.0
    try:
        from flliper.srt.pdflip.d_seat_vram import _clip_max_new, _new_token_ratio, _req_max_new

        clip, ratio = _clip_max_new(), _new_token_ratio(sched)
        rb = getattr(sched, "running_batch", None)
        # the adder's own float sum (``_get_running_request_total_token_offset``, no per-request rounding)
        reserve = sum(_req_max_new(r, clip) * ratio for r in (getattr(rb, "reqs", None) or ()))
    except Exception:  # noqa: BLE001 -- no reservation: the budget only grows (toward admit)
        reserve = 0.0
    gap = 0
    try:
        from flliper.srt.mem_cache.common import cap_blind_gap_published

        gap = max(0, int(cap_blind_gap_published(tree) or 0))
    except Exception:  # noqa: BLE001
        gap = 0
    return avail + evict - reserve, gap


# ---------------------------------------------------------------------------------------------------------------------
# the KV funds and a refusal's margin -- ONE reading for the room memo and FORMHP-DQH-FUNDS (formhp_dqh_funds)
# ---------------------------------------------------------------------------------------------------------------------
def funds_now(sched: Any) -> Optional[float]:
    """The KV funds now: ``kv_budget``'s value (allocator free + the whole tree evictable count - the running requests'
    decode reserve), an upper bound of the adder's budget. None = unreadable."""
    try:
        v, _gap = kv_budget(sched)
        return None if v is None else float(v)
    except Exception:  # noqa: BLE001 -- no verdict
        return None


def refusal_margin(adder: Any, req: Any) -> Optional[float]:
    """``price - budget`` of the adder's refusal stamp for ``req`` (pdflip/d_admit_refusal.STAMP_ATTR), clamped at 0;
    None when the stamp is not ``req``'s or names no price/budget pair (a seat, twin-pass, ... refusal funds cannot lift)."""
    try:
        from flliper.srt.pdflip import d_admit_refusal as DAR

        st = getattr(adder, DAR.STAMP_ATTR, None)
        if not st or str(st[0]) != str(getattr(req, "rid", "")):
            return None
        nums = st[3] or {}
        if "price" not in nums or "budget" not in nums:
            return None
        return max(0.0, float(nums["price"]) - float(nums["budget"]))
    except Exception:  # noqa: BLE001 -- unreadable stamp: no margin
        return None


def funds_base(armed: Optional[tuple], now: Optional[float]) -> Optional[tuple]:
    """``armed`` = (funds base, margin) with the base filled in from ``now`` when it is missing (the funds were unreadable at
    the refusal) -- the first readable value is the base, never a rise (no flapping). An existing base is never moved;
    no arm or no reading = unchanged (review K4c)."""
    if armed is None or now is None or armed[0] is not None:
        return armed
    return (float(now), armed[1])


def funds_for(sched: Any, req: Any) -> Optional[float]:
    """The funds of ONE request: the budget the adder's lifetime gate holds ITS price against (``admission_budget.budget_for_req``: the
    scheduler estimate ``kv_budget`` minus the rows the request's own lock takes). The refusal margin (price - the adder's budget) and
    the rise are read in this one unit, per request (review: one reading for the margin and the rise). None = unreadable."""
    try:
        from flliper.srt.managers import admission_budget as AB

        v = AB.budget_for_req(sched, req)
        return None if v is None else float(v)
    except Exception:  # noqa: BLE001
        return None


def funds_rose(armed: Optional[tuple], now: Optional[float]) -> bool:
    """``armed`` = (funds at the refusal, margin): True when ``now`` is MORE than the margin above them. Strict: the adder
    refuses at ``total_tokens >= rem_total`` (schedule_policy.py lifetime gate), so a rise equal to the margin leaves
    budget == price, still refused -- and with margin 0, ``>=`` lifted the memo every pass without any change (the
    formb135 grow/shrink pattern; review K4b). No arm, no reading or no margin = False."""
    if armed is None or now is None:
        return False
    f0, margin = armed
    if f0 is None or margin is None:
        return False
    return float(now) - float(f0) > float(margin)


def lifetime_price(sched: Any, req: Any) -> Tuple[int, int]:
    """``(price, born)`` of ``add_one_req``'s lifetime gate: extend (fill less the device prefix -- a host hit is loaded
    back, so it is in) + min(max_new - out, CLIP) + page; born = the price less max_new."""
    from flliper.srt.pdflip.d_seat_vram import _clip_max_new, _req_max_new

    fill = getattr(req, "full_untruncated_fill_ids", None)
    n = len(fill) if fill is not None else (len(getattr(req, "origin_input_ids", None) or ())
                                            + len(getattr(req, "output_ids", None) or ()))
    try:
        dev = len(req.prefix_indices) if getattr(req, "prefix_indices", None) is not None else 0
    except TypeError:
        dev = 0
    page = max(1, int(getattr(sched, "page_size", 1) or 1))
    born = max(0, n - dev) + page
    return born + _req_max_new(req, _clip_max_new()), born


def own_lock_drop(sched: Any, req: Any) -> int:
    """formhp-dstall-1107: the evictable tokens the adder's ``_lock_node(req.last_node)`` takes out of the budget -- the nodes of the request's own
    matched path that nothing else locks (``lock_ref == 0``), counted the way ``FullComponent.acquire_component_lock`` / ``inc_lock_ref`` do (the
    bottom segment whose device value is gone is skipped). Read-only. 0 = no tree walk possible (no verdict change, the pre-check as before)."""
    node = getattr(req, "last_node", None)
    tree = getattr(sched, "tree_cache", None)
    root = getattr(tree, "root_node", None)
    if node is None or root is None:
        return 0
    try:
        cur, hops, drop = node, 0, 0
        data = getattr(cur, "component_data", None)
        if data is not None:  # the unified radix tree: the FULL component is index 0 (ComponentType.FULL)
            while cur is not root and cur is not None and cur.component_data[0].value is None:
                cur = cur.parent
            while cur is not root and cur is not None:
                cd = cur.component_data[0]
                if cd.value is not None and int(cd.lock_ref) == 0:
                    drop += len(cd.value)
                cur = cur.parent
                hops += 1
                if hops > (1 << 22):
                    return 0
            return int(drop)
        while cur is not root and cur is not None:  # the (hi-)mamba radix tree: full_lock_ref / value on the node
            if not getattr(cur, "evicted", False) and int(getattr(cur, "full_lock_ref", 1)) == 0:
                drop += len(cur.value)
            cur = cur.parent
            hops += 1
            if hops > (1 << 22):
                return 0
        return int(drop)
    except Exception:  # noqa: BLE001 -- unreadable tree: no verdict change
        return 0


def precheck_refuses(sched: Any, req: Any, budget: float, gap: int) -> Optional[Tuple[int, float]]:
    """``(price, budget)`` when the lifetime gate would refuse ``req`` at ``budget``, else None (fits / waived)."""
    price, born = lifetime_price(sched, req)
    if price < budget:
        return None
    if gap > 0 and born < budget and price < budget + gap:
        return None  # the adder's _cap_lifetime_waiver
    return price, budget


# ---------------------------------------------------------------------------------------------------------------------
# the pass: which seated long candidates may the room be lent for
# ---------------------------------------------------------------------------------------------------------------------
def pass_begin(sched: Any) -> Optional[RoomGate]:
    """Start of a chunk-width decision: the gate with this pass's state and budget, or None when both parts are off."""
    pre, memo = admit_gate_on(), refusal_memo_on()
    if not (pre or memo or starve_gate_on()):
        return None
    g = get(sched)
    skey = state_key(sched)
    budget, gap = (None, 0)
    if pre and not _spill_or_chunk_admit(sched):
        budget, gap = kv_budget(sched)
    g._pass = (skey, budget, gap, pre, memo)
    g.n_pass += 1
    live = {_rid(r) for r in (getattr(sched, "waiting_queue", None) or ())}
    for rid in [r for r in g.refused if r not in live]:
        del g.refused[rid]  # admitted / aborted: the memo ends with the request
    for rid in [r for r in g.loadback if r not in live]:
        del g.loadback[rid]
        _keeper_need_drop(sched, rid)  # left the queue (admitted / aborted): its ask of the keeper ends with it
    return g


def blocks(g: RoomGate, sched: Any, req: Any, count: bool = True) -> Optional[str]:
    """Why the room is not lent for ``req`` this pass (None = it is). ``count`` = a decision (counters, the line)."""
    if g._pass is None:
        return None
    skey, budget, gap, pre, memo = g._pass
    rid = _rid(req)
    if memo and rid in g.loadback:
        why = _loadback_blocks(g, sched, rid)
        if why is not None:
            if count:
                g.n_loadback += 1
                _line(g, rid, why)
            return "loadback"
    ent = g.refused.get(rid) if memo else None
    if ent is not None and ent[2] is not None:
        # a PRICE refusal (lifetime / lifetime_locked: margin = price - the adder's budget): the running set, the seat limit and the KV stage
        # are not what it waits for -- the funds are (they move with all three); only the request's own match (a load-back landed) lifts it
        # besides the funds (review follow-up 1: 224 of 310 episodes empty, the last refusal lifetime_locked 122 / lifetime 28)
        same = ent[0][1:] == req_key(req, skey)[1:]
    else:
        same = ent is not None and ent[0] == req_key(req, skey)
    if ent is not None and same:
        # review K4: the key carries no KV funds -- a refusal with a margin is lifted once the funds rose by it (decode
        # reserve shrinking, write-through acks making tree pages evictable, the chunk room handing rows back)
        now = funds_for(sched, req)
        if ent[2] is not None and ent[1] is None and now is not None:
            # K4c: the funds were unreadable at the refusal -- this first reading is the base (kept memoized now)
            ent = (ent[0],) + funds_base((ent[1], ent[2]), now)
            g.refused[rid] = ent
        if funds_rose((ent[1], ent[2]), now):
            del g.refused[rid]
            if count:
                g.n_memo_funds += 1
        else:
            if count:
                g.n_memo += 1
                _line(g, rid, "refused before, state unchanged (no seat freed, no request ended, KV stage and match the "
                              "same, funds not risen by the refusal margin)")
            return "memo"
    if starve_gate_on():
        # formhp-longctx-1109: the admission's starvation guard holds a request behind its head (gate=starve_hold) -- asked READ-ONLY here, before the
        # adder, with the guard's own rule (managers/admission_starvation.would_hold); no memo needed: the hold ends with the head, the guard decides
        try:
            from flliper.srt.managers import admission_starvation as AS

            held = AS.would_hold(sched, req)
        except Exception:  # noqa: BLE001 -- no guard: no verdict
            held = None
        if held is not None:
            if count:
                g.n_starve += 1
                _line(g, rid, f"held by the starvation guard behind head {held['head']} (head_need {held['head_need']} + running {held['running']} + "
                              f"its footprint {held['price']} > pool {held['pool']}; gate=starve_hold, before the room)")
            return "starve_hold"
    if pre and budget is not None:
        # ONE lock deduction, taken by the adder's own reading (admission_budget.budget_for_req = kv_budget - the rows the request's own lock
        # takes, formhp-dstall-1107 own_lock_drop / the unified tree's peek): never subtract it again here
        try:
            from flliper.srt.managers import admission_budget as AB

            b = AB.budget_for_req(sched, req)
            got = precheck_refuses(sched, req, b, gap) if b is not None else None
        except Exception:  # noqa: BLE001 -- unreadable request / tree: no verdict
            got = None
        if got is not None:
            locked = False
            try:  # a comparison, not a second deduction: the bare estimate would have let it through, the lock is what refuses it
                locked = got[0] < float(budget)
            except Exception:  # noqa: BLE001
                pass
            if count:
                g.n_precheck += 1
                if locked:
                    g.n_locked += 1
                    _line(g, rid, f"KV price {got[0]} >= budget {got[1]:.2f} after the request's own prefix lock (the bare estimate "
                                  f"{float(budget):.2f} would admit; lifetime_locked gate, before the room)")
                else:
                    _line(g, rid, f"KV price {got[0]} >= budget {got[1]:.2f} (lifetime gate, before the room)")
            return "kv-price-locked" if locked else "kv-price"
    return None


def free_rows(sched: Any) -> Optional[int]:
    """The allocator's free KV rows (NOT counting the tree's evictable ones): what a host load-back can land in without an
    eviction walk. None = unreadable."""
    alloc = getattr(sched, "token_to_kv_pool_allocator", None)
    if alloc is None:
        return None
    try:
        return int(alloc.available_size())
    except Exception:  # noqa: BLE001
        return None


def _loadback_blocks(g: RoomGate, sched: Any, rid: str) -> Optional[str]:
    """formhp-roomgate-lb-1107 (230v7d: two sessions of 564k tokens waited 145 s+ with ``D-ADMIT-REFUSED gate=loadback_no_room``
    while ``evictable=1037888`` made the room gate's funds read ~1.0M, the running-set key lifted the memo at every small request
    that came and went, and 202 of 283 LONGREST episodes lent a 9-11k-row room, ran 0 passes and handed it back with the decode
    waiting for the return): a load-back the adder could not pay lends no room until the allocator's free rows reach its
    extent -- the adder's own eviction walks (P0E budget, emergency walk) are what raise them, and they run whether or not a
    room is lent. Event driven: read at the pass, no timer.

    L1 (review follow-up): the room is decided BEFORE the adder, and the load-back itself evicts in that same pass -- the first chunk
    after the admission of a giant would run without a room. So the hold lifts when ``free + budget >= need``, where ``budget`` is what
    the eviction walks freed in the LAST pass (the request's measured P0E room budget: free rows read once per scheduler pass, the
    rise since the previous pass; an interface ``lb_evict_budget.rows_budget(rid)`` raises it when it exists), and ``need`` is capped at
    the pool's size (a load-back larger than the pool would never lift).
    Returns the line text while held, None once lifted (entry dropped)."""
    e = g.loadback.get(rid)
    if not e:
        return None
    free = free_rows(sched)
    if free is None:
        g.loadback.pop(rid, None)
        _keeper_need_drop(sched, rid)
        return None
    tag = g.n_pass
    if e.get("tag") != tag:  # once per pass: the rows the walks freed since the pass before
        last = e.get("last")
        e["rise"] = max(0, free - last) if last is not None else 0
        e["last"], e["tag"] = free, tag
    budget = int(e.get("rise", 0))
    try:
        from flliper.srt.mem_cache import lb_evict_budget as _lb

        fn = getattr(_lb, "rows_budget", None)
        if callable(fn):
            budget = max(budget, int(fn(rid) or 0))
        # formhp-h2-1111: the EXPECTED budget of the next pass counts too -- a head whose walks have not run yet (memo/guard skipped the
        # adder, so the measured rise stayed 0) must not be held out in front of the adder by the missing measurement
        fn2 = getattr(_lb, "rows_budget_expected", None)
        if callable(fn2):
            idle = bool(getattr(getattr(sched, "tree_cache", None), "_p0e_decode_idle", False))
            budget = max(budget, int(fn2(rid, idle) or 0))
    except Exception:  # noqa: BLE001 -- no interface: the measured rise
        pass
    # Wand (formhp-qmadmit-1111, review f9396fcb83): what the peel can PAY now is a means ONLY with a MEASURED wall --
    # ``payable_evictable_or`` is the reported evictable minus the backup wall the last short peel measured (Host-Arena
    # voll); without that measurement it just returns the reported count (the 230v7d error: evictable=1037888 read as room
    # while no row was payable). So the reading counts only while the wall stands (payable < reported) and then it is the
    # honest number; with no measured wall the funds stay the measured rise / the interfaces above.
    try:
        from flliper.srt.mem_cache.common import payable_evictable_or

        _tc = getattr(sched, "tree_cache", None)
        if _tc is not None:
            _rep = int(_tc.evictable_size() or 0)
            _pay = int(payable_evictable_or(_tc, _tc.evictable_size) or 0)
            if _pay < _rep:
                budget = max(budget, _pay)
    except Exception:  # noqa: BLE001 -- no payable reading: the measured budget alone
        pass
    need = int(e.get("need", 0))
    cap = getattr(getattr(sched, "token_to_kv_pool_allocator", None), "size", None)
    if isinstance(cap, int) and cap > 0:
        need = min(need, cap)
    if free + budget >= need:
        g.loadback.pop(rid, None)
        _keeper_need_drop(sched, rid)
        return None
    return (f"host load-back of {need} rows not paid by the adder yet (free {free} + eviction budget {budget} rows; "
            f"gate=loadback_no_room)")


def _keeper_need_owner(rid: str) -> str:
    return f"gate:{rid}"


def _keeper_need_drop(sched: Any, rid: str) -> None:
    """Keeper auf Kopf-Bedarf, the way back: the keeper's ask belongs to THIS head (owner ``gate:<rid>``); when its hold lifts
    or it leaves the queue the entry goes -- the keeper's target falls back to the base (or the other owners' maximum). The
    preload's own ask is another owner and is not touched."""
    try:
        from flliper.srt import formhp_kvfree as _kf

        _kf.need_drop(sched, _keeper_need_owner(rid))
    except Exception:  # noqa: BLE001 -- the keeper keeps the last target
        pass


def _line(g: RoomGate, rid: str, why: str) -> None:
    now = time.monotonic()
    if now - g._line_t < LINE_EVERY_S:
        return
    g._line_t = now
    s = g.stats()
    logger.info("%s no chunk room for rid=%s: %s -- counts precheck=%d (of it locked=%d) memo=%d refusals=%d pair_memo=%d memoized=%d "
                "starve=%d short=%d loadback=%d (the room is lent only for a request the admission takes; line every %.0f s)", MARK, rid, why,
                s["precheck"], s["locked"], s["memo"], s["refusals"], s["pair_memo"], s["memoized"], s["starve"], s["short"], s["loadback"],
                LINE_EVERY_S)


def note_grow(g: Optional[RoomGate], rids: List[str]) -> None:
    """The room was lent this pass for these seated long candidates (the pair memo's subjects)."""
    if g is not None:
        g.grow_for = list(rids)


# ---------------------------------------------------------------------------------------------------------------------
# (2) events: a refusal, a pair
# ---------------------------------------------------------------------------------------------------------------------
def note_refused(sched: Any, req: Any, res: Any = None, adder: Any = None) -> None:
    """The scheduler's admission loop did not take ``req`` (``D-ADMIT-REFUSED``): no room for it until the state changes or
    the KV funds rose by the refusal's margin (``adder``'s stamp; without one the key alone lifts it)."""
    if not refusal_memo_on():
        return
    g = get(sched)
    g.n_refusals += 1
    margin = refusal_margin(adder, req) if adder is not None else None
    f0 = funds_for(sched, req) if margin is not None else None
    # K4c: the margin is kept even when the funds are unreadable now; the first readable funds become the base (blocks())
    g.refused[_rid(req)] = (req_key(req, state_key(sched)), f0, margin)
    try:  # formhp-roomgate-lb-1107: the gate name of the adder's stamp
        _st0 = getattr(adder, "_pdflip_d_refusal_stamp", None) if adder is not None else None
        if isinstance(_st0, tuple) and len(_st0) == 4:
            LAST_REFUSAL["gate"] = _st0[1]
    except Exception:  # noqa: BLE001
        pass
    try:
        from flliper.srt.pdflip import d_admit_refusal as DAR

        st = getattr(adder, DAR.STAMP_ATTR, None) if adder is not None else None
        if isinstance(st, tuple) and len(st) == 4 and str(st[0]) == _rid(req) and st[1] == "loadback_no_room":
            need = int(getattr(req, "host_hit_length", 0) or 0)
            if need > 0:
                free = free_rows(sched)
                g.loadback[_rid(req)] = {"need": need, "last": free, "rise": 0, "tag": None}
                # Keeper auf Kopf-Bedarf: the FORMHP-KVFREE keeper tops the free rows beside the decode toward its target -- a
                # head refused at the ADDER was invisible to it (only the preload's wait set a need). Raise it to this head's
                # Bedarf as ITS entry (owner ``gate:<rid>``; the keeper reads the maximum over owners, the lift is capped at the
                # pool and at what the keeper can reach); the way back is ``_keeper_need_drop`` (hold lifted / left the queue).
                try:
                    from flliper.srt import formhp_kvfree as _kf

                    _kf.need_set(sched, _keeper_need_owner(_rid(req)), need)
                except Exception:  # noqa: BLE001 -- the keeper keeps its last target
                    pass
    except Exception:  # noqa: BLE001 -- no gate name: the key memo alone
        pass


def after_room(sched: Any, fit: Any) -> None:
    """After a ``ChunkFit.room`` call: a shrink with no forward since the grow (``fit.last_room_pair``) memoizes the queued
    requests that grow was lent for."""
    if not getattr(fit, "last_room_pair", False):
        return
    fit.last_room_pair = False
    g = get(sched)
    rids, g.grow_for = g.grow_for, []
    if not refusal_memo_on() or not rids:
        return
    skey = state_key(sched)
    by_rid = {_rid(r): r for r in (getattr(sched, "waiting_queue", None) or ())}
    for rid in rids:
        r = by_rid.get(rid)
        if r is not None:
            g.refused[rid] = (req_key(r, skey), None, None)
            g.n_pair_memo += 1


# ---------------------------------------------------------------------------------------------------------------------
# formhp-dstall-1107 FORMHP-DSTALL: the decode time a chunk room that never ran cost (design rules §3b: the feature names its effect)
# ---------------------------------------------------------------------------------------------------------------------
STALL_NAME = "room-lend-waste"
STALL_LINE_EVERY_S = 10.0
#: window sums (reset at every printed line) and boot totals; ``pending_empty`` = the room that just went back without a forward (its
#: hand-back gate wait, the next ``note_gate_wait``, is the empty lend's)
STALL: Dict[str, Any] = {"win": {"empty_lends": 0, "empty_mib": 0, "empty_wait_ms": 0.0, "gate_waits": 0, "gate_wait_ms": 0.0, "max_empty_wait_ms": 0.0},
                         "tot": {"empty_lends": 0, "empty_mib": 0, "empty_wait_ms": 0.0, "gate_waits": 0, "gate_wait_ms": 0.0},
                         "pending_empty": 0, "t": 0.0, "t0": 0.0, "on_said": False, "clock": time.monotonic}


def stall_reset_for_tests() -> None:
    STALL["win"] = {k: (0.0 if isinstance(v, float) else 0) for k, v in STALL["win"].items()}
    STALL["tot"] = {k: (0.0 if isinstance(v, float) else 0) for k, v in STALL["tot"].items()}
    STALL.update(pending_empty=0, t=0.0, t0=0.0, on_said=False, clock=time.monotonic)


def on_line() -> str:
    return (f"{MARK} ON: admit_gate={'on' if admit_gate_on() else 'OFF'} refusal_memo={'on' if refusal_memo_on() else 'OFF'} "
            f"starve_gate={'on' if starve_gate_on() else 'OFF'} all_rows={'on' if all_rows_on() else 'OFF'} (formhp-longctx-1109: every seatable request, "
            "short turns too, and the starvation guard's hold before the room; the gate line counts starve= / short=); the KV pre-check judges the "
            "lifetime gate twice like the adder (before its lock, and after the lock on the request's own matched prefix: lifetime_locked); "
            f"FORMHP-DSTALL every {STALL_LINE_EVERY_S:.0f} s names the decode time a chunk room that never ran cost (empty lends, MiB moved, ms the decode "
            f"waited at the hand-back gate); FEATURE-EFFECT {STALL_NAME} metric = decode_wait_ms per empty lend, target 0 (a room is lent only for a "
            "request the admission takes) (FLLIPER_FORMHP_ROOM_ADMIT_GATE=0 = off)")


def note_on(logger_: Any = None) -> None:
    """The ON line, once per process (first chunk-width decision)."""
    if STALL["on_said"]:
        return
    STALL["on_said"] = True
    (logger_ or logger).info(on_line())


def _fe_register() -> Any:
    from flliper.srt import feature_effect as fe

    fe.register(STALL_NAME, "decode_wait_ms_per_empty_lend", 0.0, 0.0, cost="two counters per room lend", lower_is_better=True,
                physics_src="a room is lent only for a request the admission takes: no lend without a forward, no wait for it")
    return fe


def note_empty_lend(held_mib: int, want_mib: int) -> None:
    """A chunk room went back with no prefill forward since its grow (``ChunkFit._note_room_shrink``): the lend was a pure cost; the decode
    batch's hand-back gate wait that follows is attributed to it (:func:`note_gate_wait`)."""
    try:
        w, t = STALL["win"], STALL["tot"]
        mib = max(0, int(held_mib) - int(want_mib))
        for d in (w, t):
            d["empty_lends"] += 1
            d["empty_mib"] += mib
        STALL["pending_empty"] += 1
        _stall_line(stale_only=True)  # the cost (the gate wait) is not known yet: print only when the window is long overdue
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_gate_wait(ms: float) -> None:
    """The decode batch waited ``ms`` at the room hand-back gate (``HostKvElastic.handback_gate``). While an empty lend is pending the wait is its."""
    try:
        ms = max(0.0, float(ms))
        w, t = STALL["win"], STALL["tot"]
        for d in (w, t):
            d["gate_waits"] += 1
            d["gate_wait_ms"] += ms
        if STALL["pending_empty"] > 0:
            STALL["pending_empty"] -= 1
            for d in (w, t):
                d["empty_wait_ms"] += ms
            w["max_empty_wait_ms"] = max(float(w["max_empty_wait_ms"]), ms)
            try:
                fe = _fe_register()
                fe.observe(STALL_NAME, ms)
                fe.count(STALL_NAME, "empty_lends")
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        _stall_line()
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _stall_line(force: bool = False, stale_only: bool = False) -> Optional[str]:
    """One ``FORMHP-DSTALL`` line per window with an empty lend or a hand-back wait in it (at most every STALL_LINE_EVERY_S after the last line). It
    is printed with the hand-back gate wait (the cost); ``stale_only`` = from an empty lend, only when the window is two intervals old (no decode
    waited behind it)."""
    w, t = STALL["win"], STALL["tot"]
    if not (w["empty_lends"] or w["gate_waits"]):
        return None
    now = STALL["clock"]()
    if not STALL["t0"]:
        STALL["t0"] = now  # the window opens with its first event
    if not force:
        if stale_only:
            if now - STALL["t0"] < STALL_LINE_EVERY_S * 2.0:
                return None
        elif STALL["t"] and now - STALL["t"] < STALL_LINE_EVERY_S:
            return None
    win_s = now - STALL["t0"]
    STALL["t"], STALL["t0"] = now, 0.0
    cause = "empty-room-lend" if w["empty_lends"] else "room-handback"
    line = (f"FORMHP-DSTALL cause={cause} window_s={win_s:.1f} empty_lends={w['empty_lends']} empty_lent_mib={w['empty_mib']} "
            f"decode_wait_ms_after_empty_lends={w['empty_wait_ms']:.0f} (max {w['max_empty_wait_ms']:.0f}) hand_back_waits={w['gate_waits']} "
            f"decode_wait_ms_all_hand_backs={w['gate_wait_ms']:.0f} boot_empty_lends={t['empty_lends']} boot_empty_wait_ms={t['empty_wait_ms']:.0f} "
            f"(a chunk room grown and given back with no prefill forward: the admission refused the request it was lent for, the decode ran on the "
            f"smaller arena and then waited at the hand-back gate; the KV pre-check keeps such a request out of the room: FORMHP-ROOM-GATE)")
    for k in w:
        w[k] = 0.0 if isinstance(w[k], float) else 0
    logger.warning(line) if cause == "empty-room-lend" else logger.info(line)
    return line

