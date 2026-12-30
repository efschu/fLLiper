"""PW-R: a D queue head the backup wall makes unservable goes back to the front.

NF int18, 08.10. (D log boot_weg2_dkrnfint4h6ablxcbar1dauer10081149_e69f28a7f6_
1008_115011.D.log): pdflip-28-97 (182428 tokens, 924 uncached, its prefix host-
backed: ``HEAD-VOTE ANCHOR matched=178112 (device 0 + host 178112)``) was routed
SHORT to D -- X-conform, D prefills 924 (front ``ROUTE-VERDICT verdict=short
uncached=1052 presence_src=d_leg2_cached``). Admitting it needs 180928 device rows
(load-back + first chunk) against ``available=144832..150080``; the rest of the
room was "evictable" only on paper: write_back leaves whose backup the full host
arena refused (``EVICT-FRONTIER-CENSUS request=31552 delivered=0
reported_evictable=182528``, ``ARENA-DROP freed=0``). Under that wall nothing on
D frees a device row -- a displaced seat's retained span, a finished request's
cache go back to the tree as unpayable as the rest (D drops no un-backed leaf on a
TP group: ``pp_slot_fidelity.unbacked_drop_allowed``). The head waited to the
flip and its follow-up pdflip-38-135 with pdflip-38-153 stood
D still at running=0 (``available=1408
reported_evictable=507136``).

THE RULE: when the pass's first NO_TOKEN refusal on group D (the HOL head, the
same rid on every rank: the Form A gather) cannot be held by this rank's device
even with every evictable token the peel can PAY while the wall stands, and every
rank says so (group MIN), the head is answered with the named W50 refusal, its
extent being the device rows it needs: the front re-routes it through P and the
flip clears D's tree (``W50-REROUTE`` -> ``ARRIVAL-SEAT
verdict=flip_now`` -> ``D-ADMIT``, served). Without a measured wall
nothing changes: the head waits for the room the running seats give back
(SEAT-AGE decides displacement as before)."""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional, Sequence

logger = logging.getLogger(__name__)

#: formhp-qmadmit-zulassung-1111: the three W50 exits are a Form A path -- the front re-routes the answered head
#: through P and the flip clears D's tree. The Form B SOLO host has no front and no P (boot hf6w: rid d83aed5a
#: answered W50 by PW-F after 64 passes, rid 046c6d2b by PW-R under the backup wall -- both
#: ended in abort -> HTTP 503). A runtime bottleneck must never refuse a waiting request there: the head waits by
#: event; only what never fits physically is refused (price > top -> 400, admit_watch). So every picker answers None
#: on the solo host and says ONE named line per (head rid, picker). The remember-set lives on the scheduler
#: (``sched._w50_skip_said``) and is pruned to the rids that still wait -- no clock, no tick. Form A (no sched, sched
#: None, or ``sched._formhp_solo`` not exactly True) keeps the old behaviour byte-for-byte.
W50_SKIP_MARK = "PDFLIP W50-SKIP"
_SKIP_ATTR = "_w50_skip_said"


def solo_form_b(sched: Any) -> bool:
    """True on the Form B solo host (the flag the form sets); False everywhere else, sched None included."""
    return sched is not None and getattr(sched, "_formhp_solo", False) is True


def _skip_said(sched: Any, picker: str, head_rid: Any, waiting: Sequence[Any], need_rows: Any) -> None:
    """One ``W50-SKIP`` line per (head rid, picker); stale rids leave the set with the queue. Never raises."""
    try:
        said = getattr(sched, _SKIP_ATTR, None)
        if said is None:
            said = set()
            try:
                setattr(sched, _SKIP_ATTR, said)
            except Exception:  # noqa: BLE001 -- a slotted double: the line repeats, still bounded by the queue
                pass
        rids = {str(getattr(q, "rid", "")) for q in waiting}
        for k in [k for k in said if k[0] not in rids]:
            said.discard(k)
        key = (str(head_rid), picker)
        if key not in said:
            said.add(key)
            logger.info("%s rid=%s picker=%s need_rows=%d: Form B has no front/P to re-route through -- the head "
                        "waits by event, never answered W50", W50_SKIP_MARK, head_rid, picker, int(need_rows))
    except Exception:  # noqa: BLE001 -- the skip never stops the admission
        pass


def _head_of(waiting: Sequence[Any], head_rid: Any) -> Any:
    return next((q for q in waiting if str(getattr(q, "rid", "")) == str(head_rid)), None)


def _n(x) -> int:
    """len() of a list OR a tensor; never ``x or ()`` (a tensor has no truth value)."""
    return 0 if x is None else len(x)


def device_need_rows(req: Any) -> int:
    """The device rows admitting ``req`` allocates: everything not already
    resident on the device -- the host load-back plus the uncached extend."""
    return max(0, _n(req.full_untruncated_fill_ids) - _n(req.prefix_indices))


def _payable(tree: Any) -> int:
    from flliper.srt.mem_cache.common import payable_evictable_or

    return int(payable_evictable_or(tree, tree.evictable_size))


def wall_unservable(*, tree: Any, available: int, need: int) -> bool:
    """This rank's half of the verdict: the backup wall stands and ``need``
    exceeds the free rows plus every evictable token the peel can pay."""
    from flliper.srt.pdflip.d_park_runtime import backup_wall_up

    if tree is None or not backup_wall_up(tree):
        return False
    if int(need) <= int(available) + _payable(tree):
        return False
    # S41 (review S39): PW-R runs after the pass's admission -- between the peel that QUEUED store-backed leaves for
    # TP0's next broadcast (pdflip.forma_l3_subtree) and their drop. A head that drop makes room for is not unservable:
    # TP0's half says False, the group MIN keeps the head on D on every rank. The queue empties at the next broadcast
    # (dropped, or KEPT by name after MAX_PASSES); PW-F (replicated pass count) stays the named end either way.
    try:
        from flliper.srt.pdflip import forma_l3_subtree as _s39

        pending = _s39.room_pending(tree)
    except Exception:  # noqa: BLE001 -- no S39 reading: PW-R decides as before
        pending = 0
    if pending > 0:
        _held_note(need, available, pending)
        return False
    return True


_HELD = {"n": 0}


def _held_note(need: int, available: int, pending: int) -> None:
    _HELD["n"] += 1
    n = _HELD["n"]
    if n <= 8 or (n & (n - 1)) == 0:
        logger.info("PDFLIP D-WALL-HEAD HELD need_rows=%d available=%d s39_pending=%d (n=%d): TP0 drops store-backed "
                    "leaves at its next broadcast -- the head waits for that room, PW-R does not answer W50 this "
                    "pass", int(need), int(available), int(pending), n)


def pick_unservable_head(
    *,
    head_rid: Optional[str],
    waiting: Sequence[Any],
    tree: Any,
    available: int,
    group_min: Callable[[list], list],
    sched: Any = None,
) -> Optional[Any]:
    """The HOL head to hand back, or None. ``group_min`` is entered exactly when
    the head is in the queue -- replicated inputs, so on every rank alike.
    ``sched`` (optional, default None = the old behaviour): the Form B solo check of the W50 skip."""
    if head_rid is None:
        return None
    head = next((q for q in waiting if str(q.rid) == str(head_rid)), None)
    if head is None:
        return None
    need = device_need_rows(head)
    if solo_form_b(sched):
        _skip_said(sched, "unservable", head_rid, waiting, need)
        return None
    local = wall_unservable(tree=tree, available=available, need=need)
    if not bool(group_min([local])[0]):
        return None
    logger.warning(
        "PDFLIP D-WALL-HEAD rid=%s need_rows=%d available=%d reported_evictable=%d "
        "payable_evictable=%d: the backup wall stands (the host arena takes no "
        "backup, nothing D holds can leave the device) and the head cannot be held "
        "even with every payable row -- answered W50, the front re-routes it through "
        "P and the flip clears D's tree",
        head.rid, need, int(available), int(tree.evictable_size()), _payable(tree),
    )
    return head


# ---------------------------------------------------------------------------
# PW-W (NF h14 ba1d5becd7, D, pdflip-2-21): the STRUCTURAL
# wedge -- a second way into the same W50 exit.
#
# pdflip-2-21 (lane 1, 163616 tokens, prefix host-backed after D evicted the
# device copy one pass earlier) was refused by the attention host's H105 gate
# 1151 times in 317 s: ``host=NO_TOKEN host_price=167776 host_budget=33536``,
# nothing running, the same two numbers on every refusal. PW-R above never
# fired: it needs the BACKUP WALL (the host arena refusing backups) and asks
# each rank's own device view, while the Form A workers price the same head
# at 4704 (their bookkeeping tree holds the prefix as device rows) -- so the
# group MIN of the local verdict was False every time. H106's watch never
# fired either: it is built only for the host-broadcast form, and this group
# runs the token cut (gather form). The lane floor 1 held every lane-0
# request behind the head: the whole server stood.
#
# THE RULE: the group-DECIDED gate tuple ``(rid, code, price, budget)`` of the
# pass (``Scheduler._form_a_admission_follow_fn`` ``last_verdict``: the
# broadcast / gather result, identical on every rank) refuses the pass's HOL
# head with ``price > budget`` while nothing runs, and the SAME
# (rid, price, budget) has done so for ``FLLIPER_PDFLIP_D_WEDGE_REROUTE_N``
# consecutive evaluations: the head is answered with the named W50 refusal
# (extent = the decided price), the front re-routes it through P and the
# floor's lane runs on. Every input is replicated (the decided tuple, the
# queue, the running set), the counter is advanced on every rank in the same
# evaluation, so the verdict needs no collective. An admit, another head, a
# running request or a moved number resets it. 0 = off.
# ---------------------------------------------------------------------------

STRUCT_MARK = "PDFLIP D-WEDGE-HEAD"
_STATE_ATTR = "_pdflip_wedge_head_state"


def wedge_reroute_n() -> int:
    import os

    raw = os.environ.get("FLLIPER_PDFLIP_D_WEDGE_REROUTE_N", "64") or "64"
    try:
        return max(0, int(raw))
    except ValueError:
        return 64


def pick_structural_wedge_head(
    *,
    sched: Any,
    head_rid: Optional[str],
    waiting: Sequence[Any],
    verdict: Optional[tuple],
    running_empty: bool,
    limit: Optional[int] = None,
) -> Optional[Any]:
    """The HOL head a structurally refused gate has held for ``limit``
    consecutive evaluations, or None. ``verdict``: the group-decided
    ``(rid, code, price, budget)`` of this pass's last gate call."""
    n_lim = wedge_reroute_n() if limit is None else int(limit)
    if n_lim <= 0 or head_rid is None:
        return None
    if solo_form_b(sched):
        # Form B solo host: no front / P to re-route through -- the head waits by event (module note above)
        setattr(sched, _STATE_ATTR, None)
        _w = _head_of(waiting, head_rid)
        if _w is not None:
            _skip_said(sched, "wedge", head_rid, waiting, device_need_rows(_w))
        return None
    st = getattr(sched, _STATE_ATTR, None)
    ok = (
        verdict is not None
        and len(verdict) >= 4
        and str(verdict[0]) == str(head_rid)
        and str(verdict[1]) != "ADMIT"
        and running_empty
    )
    try:
        price, budget = int(verdict[2]), int(verdict[3])
    except (TypeError, ValueError, IndexError):
        ok = False
        price = budget = 0
    if not ok or price <= budget:
        setattr(sched, _STATE_ATTR, None)
        return None
    key = (str(head_rid), price, budget)
    if st is None or st[0] != key:
        st = [key, 0]
    st[1] += 1
    setattr(sched, _STATE_ATTR, st)
    if st[1] < n_lim:
        return None
    head = next((q for q in waiting if str(q.rid) == str(head_rid)), None)
    setattr(sched, _STATE_ATTR, None)
    if head is None:
        return None
    logger.warning(
        "%s rid=%s code=%s price=%d budget=%d refusals=%d running=0: the group's "
        "admission gate refused the queue head with a price above its budget and "
        "nothing running for %d consecutive evaluations -- answered W50, the front "
        "re-routes it through P so the lanes behind it run on",
        STRUCT_MARK, head.rid, verdict[1], price, budget, n_lim, n_lim,
    )
    return head


# ---------------------------------------------------------------------------
# PW-F (NF h16p K10 15.10., D TP0-2): the NO-FUND wedge --
# a third way into the same W50 exit.
#
# 7 queued, 0 running, every pass the HOL head refused NO_TOKEN by the H105d
# cut (``FORM-A-CUT LOAD-BACK ROOM ... evicted=0``), the peel delivering 0
# (``EVICT-FRONTIER-CENSUS delivered=0 reported_evictable=516288``,
# ``ARENA-DROP freed=0`` x3366) -- for six minutes. PW-R did not fire after:
# its local verdict reads ``payable_evictable``, a rank-local memo
# with a 2 s TTL and a rank-local key (evict_frontier_census.UNPAYABLE_TTL_S),
# so the group MIN was never True on all ranks at once (H105d TP0
# payable=516288 TP1 payable=0). PW-W did not fire: the H105 gate's
# budget (rem_total_tokens 521280) holds the unpayable evictable, price <=
# budget. H106 did not fire: the host said ADMIT, the NO_TOKEN came from the cut.
#
# THE RULE: a pass whose group-D HOL head was refused (``_hol.head``, the same
# rid on every rank), with nothing running and nothing admitted (the built set
# is the host's after the H105 riegel), advances one counter; any other pass
# resets it. After ``FLLIPER_PDFLIP_D_NOFUND_REROUTE_N`` consecutive such passes
# the CURRENT head is answered with the named W50 (extent = its device rows)
# and the count starts again. Every input is replicated -- no tree reading, no
# clock -- so every rank answers the same head in the same pass without a
# collective. 0 = off.
# ---------------------------------------------------------------------------

NOFUND_MARK = "PDFLIP D-NOFUND-HEAD"
_NOFUND_ATTR = "_pdflip_nofund_head_state"


def nofund_reroute_n() -> int:
    import os

    raw = os.environ.get("FLLIPER_PDFLIP_D_NOFUND_REROUTE_N", "64") or "64"
    try:
        return max(0, int(raw))
    except ValueError:
        return 64


def reset_nofund(sched: Any) -> None:
    """The head was admitted or left the queue (the scheduler calls this on every pass that did not reach
    the no-fund path): the head's refused-pass count starts over."""
    if getattr(sched, _NOFUND_ATTR, None) is not None:
        setattr(sched, _NOFUND_ATTR, None)


def pick_nofund_head(
    *,
    sched: Any,
    head_rid: Optional[str],
    waiting: Sequence[Any],
    running_empty: bool,
    admitted_n: int,
    limit: Optional[int] = None,
) -> Optional[Any]:
    """The HOL head to answer W50 after ``limit`` consecutive refused passes, or None. Inputs replicated
    only (see the rule above).

    H3 (review 1111): the counter counts the HEAD's consecutive refused passes. Small / co-fitting
    followers admitted past the head (``admitted_n > 0``) and their running (``not running_empty``) do NOT
    reset it -- the head is still refused, still unfundable (the backup wall); resetting on every tiny
    follower meant W50 never fired (the int9/int10 wedge). Only the head's admit / leave resets (the
    scheduler's reset_nofund on a pass that did not reach this path, or head_rid None here). The counter
    stays head-agnostic (K10: the wedge is the pass, the current head goes). ``running_empty`` /
    ``admitted_n`` are kept replicated for the log; they no longer gate the count."""
    n_lim = nofund_reroute_n() if limit is None else int(limit)
    if n_lim <= 0 or head_rid is None:
        reset_nofund(sched)
        return None
    if solo_form_b(sched):
        # Form B solo host: no front / P -- the head waits by event; the pass counter never runs (module note above)
        reset_nofund(sched)
        _w = _head_of(waiting, head_rid)
        if _w is not None:
            _skip_said(sched, "nofund", head_rid, waiting, device_need_rows(_w))
        return None
    n = int(getattr(sched, _NOFUND_ATTR, None) or 0) + 1
    setattr(sched, _NOFUND_ATTR, n)
    if n < n_lim:
        return None
    setattr(sched, _NOFUND_ATTR, None)
    head = next((q for q in waiting if str(q.rid) == str(head_rid)), None)
    if head is None:
        return None
    logger.warning(
        "%s rid=%s need_rows=%d passes=%d running_empty=%d admitted=%d queued=%d: the group-D head was "
        "refused for %d consecutive passes (followers may run; the head still cannot be funded -- the peel "
        "pays nothing, backup wall) -- answered W50, the front re-routes it through P and the flip clears D's tree",
        NOFUND_MARK, head.rid, device_need_rows(head), n, int(bool(running_empty)), int(admitted_n or 0),
        len(waiting), n_lim,
    )
    return head
