# SPDX-License-Identifier: Apache-2.0
"""One scan of the exchange of experts, decided in ONE C call (``FLLIPER_FORMHP_XCHG_ONE_CALL``, default ON, read at every scan).

WHY. Who changes places is decided in every round beside the card, on the thread that launches the next one. Its steps grew one by one (the RAM and the cards, the 5090's lent rows, the V100s and the 3080s straight, the
3080s and the 5090), each with its own passes over all experts and its own questions about free rows: on DeepSeek-V4.1 3.6 ms a round with one conversation and 5.3 with four, beside 0.8 and 1.9 ms for the orders
themselves. With one rank for all of them (formhp_ram_rule's share of the last rounds) every step asks the same few things: the hottest and the coldest of a card in a layer, and its free row.

WHAT. formhp_csrc/formhp_xchg_plan.cpp goes over the tables once, takes the steps in their order, each with what the ones before have left, and writes down the orders; :func:`_carry_out` gives them out one by one
as the steps do: it ends with the round, a lane that is full or an expert whose record is not there yet costs his order alone. An order that could not be given is decided anew in the next scan.

WHERE IT DOES NOT DECIDE (:func:`scan` = None: the steps, as before): another rank than the share, more than one buffer row, a card of the chain below the 3080s, a gate that takes the 5090 out, a prompt that takes the lent
rows back. Every such scan is counted and its reason said (:func:`not_used`): ``FORMHP-XCHG-ONE-CALL not used: <reason>``. Layers in which the 5090 has another number of free rows than its one, or a 3080 a free place
besides its own, are named, and looked at one by one.

THE PARTNER CARDS' LENT ROWS (formhp_partner_lend) are nobody's here, whether a prompt stages in them or experts live there: an empty one stands in the scan's book of reserved rows (``BufSwapHost.reserved``) as a row that is
not free, so does the RAM row of whoever lives in another, and he himself is not ``movable``.

Third-party projects: Basalt decides an exchange's promotions in one pass in C++ (expert_tier_lookup.cpp, two tiers, a copy of every expert in RAM); the order of the steps and the five cards are this code's own."""
from __future__ import annotations

import collections
import ctypes
import logging
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from flliper.srt.layers.moe import formhp_buffer_swap as BS
from flliper.srt.layers.moe import formhp_heat_order as HO
from flliper.srt.layers.moe import formhp_lent_heat as LH
from flliper.srt.layers.moe import formhp_promo as PM
from flliper.srt.layers.moe import formhp_ram_refill as RF
from flliper.srt.layers.moe import formhp_ram_rule as RR
from flliper.srt.layers.moe import formhp_xchg_batch as XB

logger = logging.getLogger(__name__)

ENV = "FLLIPER_FORMHP_XCHG_ONE_CALL"
TIER_HOST, TIER_CPU = 0, 3
FILL, OUT, LOAD, DEMOTE, AWAY, STRAIGHT, BEST, PAIR, NO_ROW = range(9)
WIDTH = 12
MARK = "FORMHP-XCHG-ONE-CALL"
#: between two lines of why the steps decide
SAY_S = 60.0


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


class In(ctypes.Structure):
    """FormhpXchgIn."""

    _fields_ = [(n, ctypes.c_void_p) for n in ("tier", "slot", "cpu_row", "score", "movable", "lent", "code", "lent_code", "rank", "cap", "first_lent", "cell", "row", "busy", "ready", "over", "past", "straight", "need")] + \
               [(n, ctypes.c_double) for n in ("margin", "pick_margin", "lead")] + \
               [(n, ctypes.c_int32) for n in ("wide", "L", "E", "U", "chain", "cpu", "n_out", "begin", "most", "late", "parity", "halves", "straight_most", "best_most")]


def decide(*, T: np.ndarray, SL: np.ndarray, cr: np.ndarray, score: np.ndarray, movable: np.ndarray, lent: Optional[np.ndarray], codes: Sequence[int], lent_code: int, rank: Sequence[int], cap: np.ndarray,
           first_lent: Optional[np.ndarray], cell: Sequence[int], row: Sequence[int], busy: np.ndarray, ready: np.ndarray, over: np.ndarray, past: np.ndarray, straight: np.ndarray, need: np.ndarray, margin: float,
           pick_margin: float, lead: float, chain: int, begin: int, most: int, late: bool, parity: int, halves: bool, straight_most: int, best_most: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[int]]]:
    """(the orders [n, 12], [L] the layers it leaves to the steps, [L, U] the cards that had their free row for the RAM's step, [L, U] and gave it to somebody there, what it counted); None = no library, or tables of
    another form."""
    lib = PM._native_lib() if PM.native_on() else None
    if lib is None or int(lib.formhp_xchg_plan_size()) != ctypes.sizeof(In) or T.dtype != np.uint8 or SL.dtype not in (np.int16, np.int32) or not all(a.flags.c_contiguous for a in (T, SL, movable)) or movable.dtype != np.bool_:
        return None
    (L, E), U = T.shape, len(codes)
    a = {"tier": T, "slot": SL, "cpu_row": np.ascontiguousarray(cr, np.int32), "score": np.ascontiguousarray(score, np.float64), "movable": movable, "lent": lent if lent is None else np.ascontiguousarray(lent, np.bool_),
         "code": np.asarray(codes, np.int32), "lent_code": np.asarray([lent_code] + [PM.NO_LENT] * (U - 1), np.int32), "rank": np.asarray(rank, np.int32), "cap": np.ascontiguousarray(cap, np.int32),
         "first_lent": first_lent if first_lent is None else np.ascontiguousarray(first_lent, np.int32), "cell": np.asarray(cell or (0,), np.int32), "row": np.asarray(row or (0,), np.int32),
         "busy": np.ascontiguousarray(busy, np.bool_), "ready": np.ascontiguousarray(ready, np.int32), "over": np.ascontiguousarray(over, np.bool_), "past": np.ascontiguousarray(past, np.bool_),
         "straight": np.ascontiguousarray(straight, np.bool_), "need": np.ascontiguousarray(need, np.float64)}
    x = In(**{k: (None if v is None else PM._addr(v)) for k, v in a.items()}, margin=float(margin), pick_margin=float(pick_margin), lead=float(lead), wide=int(SL.dtype == np.int32), L=L, E=E, U=U, chain=int(chain),
           cpu=TIER_CPU, n_out=len(cell), begin=int(begin), most=int(most), late=int(late), parity=int(parity), halves=int(halves), straight_most=int(straight_most), best_most=int(best_most))
    room = 6 * L * U
    out, left, open_, wanted = np.empty((room, WIDTH), np.int32), np.empty(L, np.bool_), np.empty((L, U), np.bool_), np.empty((L, U), np.bool_)
    info, n = (ctypes.c_int32 * 6)(), ctypes.c_int32(0)
    if int(lib.formhp_xchg_plan(ctypes.byref(x), PM._addr(out), room, ctypes.byref(n), PM._addr(left), PM._addr(open_), PM._addr(wanted), info)) != 0:
        return None
    return out[: n.value], left, open_, wanted, list(info)


def broke(bx: Any, STATS: Dict[str, Any], exc: Exception) -> None:
    """The call, or the giving out of its orders, broke off. The scan ends with it: its books were in the middle of an order. While the call rests (``formhp_ram_refill.Breaks``) the steps decide."""
    STATS["xchg_one_call_errors"] = STATS.get("xchg_one_call_errors", 0) + 1
    logger.error("%s broke off, this scan ends here; %s: %s: %s", MARK, bx.__dict__.setdefault("_one_call_breaks", RF.Breaks()).broke(), type(exc).__name__, exc, exc_info=True)


def not_used(bx: Any, STATS: Dict[str, Any], why: str) -> None:
    """The steps decide this scan, because of ``why``: a line when a reason holds for the first time, and once in :data:`SAY_S` how often each of them did beside the scans decided in one call. The counter is
    ``xchg_one_call_not`` in the exchange's own line."""
    b, now = bx.__dict__.setdefault("_one_call_no", {"n": collections.Counter(), "said": set(), "t": 0.0, "yes": 0}), time.monotonic()
    STATS["xchg_one_call_not"] = STATS.get("xchg_one_call_not", 0) + 1
    b["n"][why] += 1
    if why in b["said"] and now - b["t"] < SAY_S:
        return
    yes = STATS.get("xchg_one_call", 0)
    logger.info("%s not used: %s | %d scans decided in one call since the last such line, %d in all", MARK, "; ".join(f"{w} ({k} scans)" for w, k in b["n"].most_common()), yes - b["yes"], yes)
    b["said"].add(why)
    b.update(n=collections.Counter(), t=now, yes=yes)


def _unfit(bx: Any, tiers: Sequence[int], rank: Sequence[int], gated: bool) -> str:
    """What of this start, or of this moment, the call was not made for; "" = nothing."""
    return (f"{ENV}=0" if not on() else
            f"it broke off {RF.Breaks.MOST} times running and rests" if "_one_call_breaks" in bx.__dict__ and bx._one_call_breaks.rests() else
            # (nobody comes into a lent row out of a RAM row that goes again, and the call has one ``movable`` for all steps)
            "a card is out of the running server" if getattr(bx.drv, "cpu_rows_passing", None) else
            f"{BS.BUFFER_ROWS} buffer rows a layer and card" if BS.BUFFER_ROWS != 1 else
            f"{PM.ENV_ON}=0" if not bx.promo else
            f"{XB.ENV_ON}=0" if not XB.on() else
            f"the exchange with the RAM goes by another rank ({RR.RULE_ENV})" if not RR.recent_on() or RR.name() != "mix" else
            "the 5090 takes no part in this scan" if not tiers or tiers[0] != TIER_HOST else
            "the gain gate prices the pairs of cards" if gated else
            "a seat waits for rows of the 5090" if bx.__dict__.get("_host_full") else
            "a card of the chain is slower than the 3080s" if any(int(rank[u]) != 1 for u in range(1, len(tiers))) else "")


def _unanswered() -> str:
    """Why :func:`decide` had no orders."""
    if not PM.native_on():
        return "FLLIPER_FORMHP_PROMO_NATIVE=0"
    if PM._NATIVE["lib"] is None:
        return f"there is no library ({PM._NATIVE['why'][:200]})" if PM._NATIVE["why"] else "the library is being built"
    return "the library did not take the tables (their form, or more orders than there is room for)"


def scan(bx: Any, STATS: Dict[str, Any], flight: Any, load: Any, *, T: np.ndarray, SL: np.ndarray, cr: np.ndarray, movable: np.ndarray, tiers: List[int], order: Sequence[int], rank: Sequence[int],
         res: Dict[Tuple[int, int], Set[int]], xl: Set[int], gated: bool, launch: Callable[..., Any]) -> Optional[Tuple[int, int, bool, Optional[np.ndarray]]]:
    """-> (groups launched, exchanges in the batch of 5090 and 3080s, more to do at the next boundary, [L] the layers left to the steps; None = none), or None: the steps decide, and why has been said (:func:`not_used`).
    ``movable`` with the V100s' experts in it, ``res`` with the partner cards' lent rows."""
    drv, L = bx.drv, int(T.shape[0])
    ex, bx._no_room = drv.executor, False

    def no(why: str) -> None:
        """Every way out of here to the steps says its reason."""
        return not_used(bx, STATS, why)

    if why := _unfit(bx, tiers, rank, gated):
        return no(why)
    rf, ctx = bx._ram_refill(), bx._p2p_ctx()
    if not rf.on:
        return no("this start's exchange has no step with the RAM")
    if ctx is None or not all(ctx[0].has_seat(int(drv.seat_of_tier.get(t, -1))) for t in tiers[1:]):
        return no("no direct way between the 5090 and a 3080")
    lr = sys.modules.get("flliper.srt.formhp_lend_rows")
    there = lr.installed() if lr is not None else None
    lend = LH.lend_now() if LH.on() else None
    here = bx.__dict__.get("_lent_here")
    if there is not None and there.lent_levels() > 0 and (lend is None or here is None):
        return no(f"{LH.ENV}=0" if not LH.on() else "the 5090's lent rows are on their way back" if lend is None else "nobody lives in the 5090's lent rows yet")
    c = PM.counters_of(ex)
    if c is None:
        return no("no round has been counted yet")
    if (most := bx._promo_budget.per_scan(L)) < L:
        return no(f"the 5090 may begin {most} exchanges a scan, it has {L} layers")
    PM._take_prompt(ex, c)                                                   # (the first scan behind a prompt already ranks by its routing)
    rule = PM.rule_of(ex, c)
    all_tiers, us = bx._ram_cards(order, tiers)
    codes, v100 = [int(all_tiers[u]) for u in us], [int(t) for t in all_tiers[len(tiers):]]
    if not isinstance(rule, PM.ByShare):
        return no("no round has been ranked yet" if PM._rule_name() == "share" else f"the 5090 goes by another rank ({PM.RULE_ENV}={PM._rule_name()})")
    if us[: len(tiers)] != list(range(len(tiers))):
        return no("a card of the chain does not exchange with the RAM")
    if rule.looks.shape != T.shape:
        return no("the rank has another form than the tables")
    rf.adopt(T)
    RR.of(ex).asked = True
    score, margin = np.ascontiguousarray(rule.looks), RR.margin()
    cap = bx._caps_now(drv, L, codes)
    if cap is None:
        return no("the driver does not say how many rows a card has")
    at = {t: i for i, t in enumerate(codes)}
    U = len(codes)
    left_out = bx._rows_left_out(at, U, L, res)                              # (the partner cards' lent rows nobody lives in are among them)
    busy, ready = np.zeros((L, U), np.bool_), np.full((L, U), -1, np.int32)
    in_ram: Dict[int, Set[int]] = {}                                         # (the RAM rows both ends of every flight have: a row a switch left may still be read by the round before it)
    for f in BS.booked(bx):
        for l, _e, a, ra, b, rb in f.moves:
            for t, r in ((a, ra), (b, rb)):
                if t == TIER_CPU:
                    in_ram.setdefault(int(l), set()).add(int(r))
                elif t in at:
                    busy[l, at[t]] = True
    for l, t in rf.run:
        if t in at:
            busy[l, at[t]] = True
    for (l, t), e in rf.done.items():
        if t in at:
            ready[l, at[t]] = e
    over, past = np.zeros(L, np.bool_), np.zeros(L, np.bool_)
    over[[l for l in xl if 0 <= l < L]] = True
    straight, need, ranks, best_most, need_of = np.zeros((U, U), np.bool_), np.zeros((U, U)), list(range(U)), 0, None
    seat_of, turn = getattr(drv, "seat_of_tier", {}) or {}, int(bx.__dict__.get("_order_n", 0)) + 1
    if v100 and HO.on():
        by_link = HO.v100_ranks(ex, v100)
        ranks = [0] + [1] * (len(tiers) - 1) + [2 + by_link[t] for t in codes[len(tiers):]]
        need_of = HO.leads(bx, margin)
        for i in range(len(tiers), U):
            for j in range(U):
                if ranks[j] < ranks[i]:
                    need[i, j] = need_of(codes[i], codes[j])
                if ranks[j] == 1 and HO.direct_on():
                    straight[i, j] = bx.straight(codes[i], codes[j], seat_of, ctx[0]) and bx.straight(codes[j], codes[i], seat_of, ctx[0])
        best_most = 4 * HO.COPIES
        past = bx.__dict__.setdefault("_order_past", np.zeros(L, np.int64)) > turn
    from flliper.srt import formhp_graph_window as gw

    got = decide(T=T, SL=SL, cr=cr, score=score, movable=movable, lent=None if lend is None else here, codes=codes, lent_code=int(drv._lent_tier_code()), rank=ranks, cap=cap,
                 first_lent=None if lend is None else LH.rows_of(lend, L)[0], cell=left_out[0], row=left_out[1], busy=busy, ready=ready, over=over, past=past, straight=straight, need=need, margin=margin,
                 pick_margin=float(rule.s.margin), lead=HO.STRAIGHT_LEAD * margin, chain=len(tiers), begin=int(bx.__dict__.get("_ram_l0", 0)) % L, most=bx.RAM_A_ROUND, late=gw.tick_beside(),
                 parity=-1 if gw.every_layer() else turn % 2, halves=bool(straight.any()) and not gw.every_layer(), straight_most=gw.times(HO.STRAIGHT) if best_most else 0, best_most=best_most)
    if got is None:
        return no(_unanswered())
    if "_one_call_yes" not in bx.__dict__:
        bx._one_call_yes = True
        logger.info("%s ON: a scan of the exchange is decided in one call (%d layers, %d cards, %d rows of theirs reserved)", MARK, L, U, len(left_out[0]))
    if best_most:
        bx._order_n = turn
        if there is not None:
            there.no_standby_tiers = frozenset(v100)
    HO.say(bx, score, margin, T, codes, sorted(v100), STATS)
    bx._heat_prologue(ex)                                                    # (the long heat decays in every scan, whoever decides)
    orders, left, open_, wanted, info = got
    # nobody in RAM has a free home on a 3080: the next boundary need not look for one (BufSwapHost.after_launch). A card that has come back empty is no 3080 of this scan: it is looked for as long as one is named
    bx._no_room = not info[5] and not getattr(drv, "cpu_first_from", None)
    bx._ram_movable, STATS["ram_rule"] = movable, "mix"
    for k, v in (("xchg_one_call", 1), ("promo_held", info[1]), ("promo_unadmitted", info[2]), ("order_due", info[3]), ("xchg_layers_visited", info[4]), ("xchg_heat_skips", 1),
                 ("ram_round_stops", int(info[0] >= 0))):
        STATS[k] = STATS.get(k, 0) + v
    if info[0] >= 0:
        bx._ram_l0 = info[0]
    launched, n_many, more = _carry_out(bx, STATS, flight, load, orders, T=T, SL=SL, cr=cr, score=score, movable=movable, codes=codes, us=us, tiers=all_tiers, chain=len(tiers), res=res, xl=xl, launch=launch, lend=lend,
                                        straight=lambda a, b: bx.straight(a, b, seat_of, ctx[0]), ctx=ctx, in_ram=in_ram, rf=rf, open_=open_, wanted=wanted, need=need_of if info[0] < 0 else None)
    if "_one_call_breaks" in bx.__dict__:
        bx._one_call_breaks.well()
    return launched, n_many, more, left if left.any() else None


def _carry_out(bx: Any, STATS: Dict[str, Any], flight: Any, load: Any, orders: np.ndarray, *, T: np.ndarray, SL: np.ndarray, cr: np.ndarray, score: np.ndarray, movable: np.ndarray, codes: Sequence[int], us: Sequence[int],
               tiers: List[int], chain: int, res: Dict[Tuple[int, int], Set[int]], xl: Set[int], launch: Callable[..., Any], lend: Any, straight: Callable[[int, int], bool], ctx: Any, in_ram: Dict[int, Set[int]], rf: Any,
               open_: np.ndarray, wanted: np.ndarray, need: Any) -> Tuple[int, int, bool]:
    """Gives the orders out in their order; ``need`` (formhp_heat_order.leads) None = nothing for the pairs that wait for their copies. -> (groups launched, exchanges in the batch, more at the next boundary)."""
    drv, n, n0, more, cut = bx.drv, 0, 0, False, False
    fills = waits = 0
    rows, outs, pairs, stuck = RF.FreeRows(drv), [], [], set()
    pend, plans = bool(bx.__dict__.get("_ring_pending")), bx.__dict__.setdefault("_order_plans", {})
    waiting: Optional[int] = None
    begun, at_layer, stop, gone = 0, -1, 0, False                            # (``stop`` 1 = the RAM's step is over, 2 = and the pairs with a V100; ``gone``: its copies are on their way)

    def held(l: int) -> Set[int]:
        """The RAM rows of layer ``l`` nobody may write into: what the tables call free and is not."""
        return in_ram.setdefault(l, set()) | res.get((TIER_CPU, l), set())

    def count(k: str, v: int = 1) -> None:
        STATS[k] = STATS.get(k, 0) + v

    def memory(l: int, u: int, r: int) -> bool:
        """The row is there now (how many a card has was counted up to a quarter of a second ago)."""
        if r < int(drv._cap(l, codes[u])):
            return True
        bx._cap_memo.clear()
        return False

    def due() -> int:
        """The pairs whose copies in RAM have been ordered in the scans before, behind the straight ones."""
        if need is None or stop == 2 or not plans:
            return 0
        return HO.due(bx, rf, score, T, SL, movable, at={t: i for i, t in enumerate(codes)}, us=us, tiers=tiers, need=need, straight=straight, open_=open_, wanted=wanted, held=in_ram, res=res, launch=launch, cr=cr, xl=xl,
                      STATS=STATS)

    def sent(f: Any, *who: int) -> None:
        bx.flights.append(f)
        for t, l, r in f.rows:
            res.setdefault((int(t), int(l)), set()).add(int(r))
        for e in who:
            movable[f.moves[0][0], e] = False

    for kind, l, e, a, sa, u, r, c, ca, sc, v, rc in orders.tolist():
        if kind == FILL:
            if l in stuck or sa < 0 or not memory(l, u, r) or bx._round_over(n, bx.LEAST_RAM) or bx._pending([(l, e)]):
                continue
            f = launch(BS.Group(layer=l, moves=[BS.Move(l, e, -1, BS.NO_ROW, us[u], r)], heat=float(score[l, e])), tiers, cr)
            if f is None:
                count("lent_launch_waits")
                stuck.add(l)
                continue
            f.xchg = f.own = True
            sent(f, e)
            n, fills = n + 1, fills + 1
            continue
        if kind == OUT:
            to = lend.standby.get(l, {}).get(c)
            if to is None or int(to[0]) != TIER_CPU or not LH.backed(bx, l, c, int(to[1])):
                count("lent_no_standby")
            else:
                outs.append((l, c, TIER_HOST, sc, TIER_CPU, int(to[1])))
            continue
        if outs:
            bx.flights.append(bx._leave(outs))
            count("lent_outs", len(outs))
            n, outs = n + 1, []
        if kind <= AWAY:
            if stop:
                continue
            if l != at_layer:
                at_layer = l
                if bx._round_over(n, bx.LEAST_RAM):
                    bx._ram_l0, more = l, True
                    bx._ram_cuts = int(bx.__dict__.get("_ram_cuts", 0)) + 1
                    count("ram_round_stops")
                    stop = 1 if bx._ram_cuts % bx.CUT_TURN == 0 else 2
                    continue
            if kind == LOAD:
                if not memory(l, u, r) or bx._pending([(l, e)]):
                    continue
                f = launch(BS.Group(layer=l, moves=[BS.Move(l, e, -1, BS.NO_ROW, us[u], r)], heat=float(score[l, e])), tiers, cr)
                if f is None:
                    waits += 1
                    if bx._launch_miss not in ("ring", "vacated") or waits >= max(4, int(getattr(bx.rings.get(XB.LN.RING_MARLIN), "n_slots", 128) or 128) // 3):
                        bx._ram_l0, stop = l, 2                              # (a lane is full: the next scan begins here)
                    continue
                f.xchg, f.own = True, u >= chain
                sent(f, e)
                count("ram_promotes")
                count("ram_promotes_v100", int(f.own))
                bx._ram_moved_t = time.monotonic()
                in_ram.setdefault(l, set()).add(sa)
                if c >= 0 and rf.request(l, c, codes[u], T, taken=held(l), rows=rows):
                    count("ram_outs_beside")
            elif kind == DEMOTE:
                wait = bx._pending([(l, c)])
                to_ = None if wait else bx._demote_target(l, c, codes[ca], rows)
                if to_ is None:
                    if not wait and rows.demote:
                        rf.forget(l, codes[ca])
                    continue
                bx.flights.append(bx._launch_demote(l, c, codes[ca], sc, to_))
                rf.used(l, codes[ca])
                count("ram_demotes")
                in_ram.setdefault(l, set()).add(int(to_))
                movable[l, c] = False
            else:
                rf.request(l, c, codes[ca], T, taken=held(l), rows=rows)
                continue
            if (u if kind == LOAD else ca) < chain:
                xl.add(l)
            n += 1
            continue
        if not gone:
            gone = True
            RF.send_all()                                                    # (they go beside the rest of the scan)
        if kind == STRAIGHT:
            if stop == 2 or cut:
                continue
            if bx._round_over(n0):
                cut = more = True
                continue
            if bx._pending([(l, e), (l, c)]) or not memory(l, u, r) or not memory(l, v, rc):
                count("order_no_row")
                continue
            f = launch(BS.Group(layer=l, moves=[BS.Move(l, e, us[a], sa, us[u], r), BS.Move(l, c, us[ca], sc, us[v], rc)], heat=float(score[l, e])), tiers, cr)
            if f is None:
                count("order_launch_waits")
                continue
            f.xchg = f.own = f.straight = True
            sent(f, e, c)
            n0 += 1
            continue
        if waiting is None:
            waiting = due()
        if kind == BEST:
            if stop != 2 and begun < HO.COPIES and l not in plans and l not in xl:
                begun += HO.begin(rf, plans, HO.Pair(l, e, codes[a], c, codes[u], float(score[l, e] - score[l, c])), straight, T, held(l), STATS)
        elif kind == NO_ROW:
            count("xchg_no_buffer")
            bx._no_buffer_at(l, codes[a])
        elif l not in xl and movable[l, e] and movable[l, c]:
            if pend and bx._pending([(l, e), (l, c)]):
                count("xchg_ring_pending_skips")
            elif memory(l, u, r) and memory(l, v, rc):
                pairs.append((l, e, codes[a], sa, TIER_HOST, r, c, sc, rc))
    if outs:
        bx.flights.append(bx._leave(outs))
        count("lent_outs", len(outs))
        n += 1
    if not gone:
        RF.send_all()
    if waiting is None:
        waiting = due()
    for k, x in (("lent_fills", fills), ("order_pairs", n0), ("order_straight", n0)):
        count(k, x)
    if pairs:
        XB.pairs(bx, STATS, flight, load, np.array(pairs, np.int64), ctx, XB._seats(bx, max(codes) + 1), res)
    return n + n0 + waiting, len(pairs), more
