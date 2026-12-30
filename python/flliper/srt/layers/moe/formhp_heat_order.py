# SPDX-License-Identifier: Apache-2.0
"""deepseek-v41-1227: the hotter expert lies on the faster card -- 5090 > 3080 > V100 x16 > V100 x4 -- also where one of the two cards is a V100 that exchanges with the host's RAM
(``FLLIPER_FORMHP_HEAT_ORDER``, default ON).

WHY. The V100s answered more lookups than the 3080s although they hold fewer experts: the hottest lay on the slower cards. Without a room job the chain names no
V100; ``xchg_v100_tiers`` lets them exchange with the RAM, and with it alone. Start 29: 3 564 experts came out of RAM onto the V100s, not one went on from there to a faster card; the last
window's V100 a answered 14 882 lookups with 1 297 experts, 3080 a 10 223 with 1 661.

HOW. Place against place: an expert of the V100 and a colder one of a faster card change places as ONE group, so no card gives up an expert and nobody goes to the CPU for it.
  * Between the V100s and the 3080s both halves go straight, at once and in the same scan (:func:`direct`): the V100 reads the 3080's row and writes its own expert into the 3080's buffer row (formhp_card_push). No free
    CPU row is asked for and nothing crosses the memory the processor computes from; that crossing was what made every pair cost more than it saved and kept them at two a scan. The 5090's own exchange goes first: a 3080
    it takes its next expert from starts no pair in that layer, and a layer with a pair stays open for it.
  * Out of RAM the fastest card that has a free row chooses first (formhp_ram_rule.verdict). An expert is not kept waiting there until a 3080 has one: the processor would compute it for so long. He goes to the V100
    and from there up by a pair.
  * What has no such way goes over the RAM: from a V100 to the 5090, and everything where a check at the start failed. The driver lets nobody read out of a V100 (its arena cannot be exported, NV_ESC_EXPORT_TO_DMABUF_FD status 0x56); into it both 3080s are read straight. What has no straight way is copied
    into a free CPU row first (``RamRefill.request`` under a key of its own, ``UP``). The expert stays at home on its card meanwhile and no buffer row is taken. Without a free CPU row its
    record comes through the ring.
  * When the copies are there both halves go out together and switch together.
  * An expert that waits in RAM for one of the two cards goes first: the pair is not launched while the RAM's own step has a candidate for either place.
  * Lent rows take no part (``movable``: formhp_lend_rows' standbys, formhp_partner_lend.fix), nor does a lent row of the 5090 take somebody from a V100: who lives there goes home by a flip
    onto the row he came from, and a V100 keeps no copy of who has left it (start 30: 142 pairs, then the first long prompt's give-back sent layer 1's expert 345 home into V100 a's row 16,
    "no DOWN slot carries its bytes", the server stopped).

Ranked by the rule of the exchange with the RAM (formhp_ram_rule.rank). Its margin is made for an expert the processor computes (some 400 us); a pair of cards saves the difference of the two cards
(some 55 us), so it has to lead by that much more (:func:`leads`). Start 31, with the RAM's margin for the pairs: 40 to 80 of them a second for as long as the answer went, some 6 a round, no rest, the
processor's answers 3 ms a round later, 41.7 / 47.4 / 50.8 tok/s against 48.6 / 42.7 / 56.2 without them.

Fremdprojekte: none has cards of four speeds (Basalt: one card and RAM; EPLB: equal ranks). The rule, the copies, the lanes and the switch are the ones this tree has."""

from __future__ import annotations

import logging
import os
import sys
import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from flliper.srt.layers.moe import formhp_buffer_swap as BS

logger = logging.getLogger(__name__)

ENV, DIRECT_ENV = "FLLIPER_FORMHP_HEAT_ORDER", "FLLIPER_FORMHP_HEAT_DIRECT"
TIER_HOST, TIER_CPU = 0, 3
#: added to a card's tier in ``RamRefill``'s keys: the copy of an expert that goes to another card (the plain key is the one that goes to RAM)
UP = 64
#: pairs launched / copies begun in one scan at the most; 11 MB an expert, 3.2 GB/s out of the V100 on four lanes
PAIRS, COPIES = 2, 2
#: an expert's time on the processor and what a pair saves (us) while nobody has measured them; the least and the most a pair's lead is of the RAM's margin
CPU_US, SAVES_US, LEAST, MOST = 400.0, 55.0, 2.0, 10.0
#: a pair that waits is given up when its lead has shrunk to this part of what it needed
KEEP = 0.7
#: scans a layer's hot experts look past the 5090 after its free row was found to be a lent one
PAST = 8
#: straight pairs begun in one scan at the most, and how much hotter the one on the slower card has to be: this many of the RAM's margins (what is left to keep out is the ranks' own noise)
STRAIGHT, STRAIGHT_LEAD = 16, 1.0


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def direct_on() -> bool:
    """``FLLIPER_FORMHP_HEAT_DIRECT`` (default ON; read at every scan): place against place straight between the V100s and the 3080s (:func:`direct`). 0 = over the RAM, two
    pairs a scan at the most."""
    return str(os.environ.get(DIRECT_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


class Pair(NamedTuple):
    layer: int
    hot: int             # goes from ``slow`` to ``fast``
    slow: int            # tier
    cold: int            # goes from ``fast`` to ``slow``
    fast: int            # tier
    gain: float


#: s of decoding between two lines of :func:`say`
SAY_S = 10.0


def wrong_way(score: np.ndarray, T: np.ndarray, groups: Sequence[Sequence[int]], margin: float) -> List[Tuple[int, int]]:
    """For every two neighbours of ``groups`` (tiers, fastest first): how many pairs have to change places until nobody on the slower side is hotter than somebody on the faster one; of them the ones that are by more
    than ``margin``."""
    out = []
    for fast, slow in zip(groups, groups[1:]):
        cold = np.sort(np.where(np.isin(T, list(fast)), score, np.inf), axis=1)                 # the faster side's, coldest first
        hot = -np.sort(np.where(np.isin(T, list(slow)), -score, np.inf), axis=1)                # the slower side's, hottest first
        d = hot - cold
        out.append((int((d > 0.0).sum()), int((d > margin).sum())))
    return out


def say(bx: Any, score: np.ndarray, margin: float, T: np.ndarray, codes: Sequence[int], v100: Sequence[int], STATS: Dict[str, Any]) -> Optional[str]:
    """One line every :data:`SAY_S` s of decoding: the lookups a place of every card has served, and how many pairs still lie the wrong way round. An instrument: it never raises into the scan."""
    now, was = time.monotonic(), bx.__dict__.get("_order_said")
    if was is not None and now - was[0] < SAY_S:
        return None
    try:
        from flliper.srt.formhp_placement import tier_name

        ex = getattr(bx.drv, "executor", None)
        seen = {int(t): int(n) for t, n in (getattr(ex, "tier_lookups", None) or {}).items()}
        pairs = (int(STATS.get("order_straight", 0)), int(STATS.get("order_pairs", 0)))
        bx._order_said = (now, seen, pairs)
        if was is None:
            return None
        new = {t: n - was[1].get(t, 0) for t, n in seen.items()}
        if sum(new.values()) <= 0:                              # (nobody has decoded)
            return None
        by = v100_ranks(ex, v100)
        rank = {int(c): 0 if int(c) == TIER_HOST else 2 + by[int(c)] if int(c) in by else 1 for c in codes}
        groups = [[c for c in rank if rank[c] == r] for r in sorted(set(rank.values()))] + [[TIER_CPU]]
        name = lambda ts: "+".join(str(tier_name(t)) for t in ts)  # noqa: E731
        a_place = " ".join(f"{name([t])}={new.get(t, 0) / max(1, int(np.count_nonzero(T == t))):.1f}" for g in groups for t in g)
        wrong = " ".join(f"{name(f)}|{name(s)}={n}({m})" for f, s, (n, m) in zip(groups, groups[1:], wrong_way(score, T, groups, margin)))
        straight, all_ = pairs[0] - was[2][0], pairs[1] - was[2][1]
        line = (f"FORMHP-HEAT-ORDER {now - was[0]:.0f} s: decode lookups a place {a_place} (fastest card first: they should fall); pairs that lie the wrong way round {wrong} (in brackets: by more than the exchange's "
                f"margin {margin:.3f}); pairs exchanged with the V100s {straight} straight, {all_ - straight} over the RAM")
        logger.info(line)
        return line
    except Exception as exc:  # noqa: BLE001
        logger.debug("FORMHP-HEAT-ORDER line failed: %s", exc)
        return None


def v100_ranks(ex: Any, v100: Sequence[int]) -> Dict[int, int]:
    """{tier: speed rank among the V100s, 0 = fastest}, from their measured links (``executor.peer_link_gbs``; within ``formhp_topology.SAME_LINK`` equally fast: neither is the other's place
    to go to); a card without a rate: the order they are named in, as before.
    Since 27.12.2026 both of this rig's V100s have sixteen lanes: ranked by name an expert went from one to the other for nothing."""
    from flliper.srt.formhp_topology import SAME_LINK
    from flliper.srt.layers.moe.expert_heat_migration import dense_ranks

    link = getattr(ex, "peer_link_gbs", None) or {}
    ts = [int(t) for t in v100]
    if not ts or not all(float(link.get(t, 0.0) or 0.0) > 0.0 for t in ts):
        return {t: i for i, t in enumerate(ts)}
    return dict(zip(ts, dense_ranks([1.0 / float(link[t]) for t in ts], SAME_LINK)))


def lent_rows() -> Any:
    """The 5090's lent rows (formhp_lend_rows), None = this server lends none."""
    lr = sys.modules.get("flliper.srt.formhp_lend_rows")
    return lr.installed() if lr is not None else None


def leads(bx: Any, margin: float) -> Callable[[int, int], float]:
    """``need(slow tier, fast tier)``: by how much of the rounds the hotter expert has to lead the colder one: the RAM's margin times what an expert costs on the processor over what this pair saves.
    From the prices the server measures (FORMHP-RAM-SHARE's fit of the processor, FORMHP-TIER-COST's slopes of the cards; a 3080 without a slope costs next to nothing an expert)."""
    memo = bx.__dict__.setdefault("_order_leads", {})

    def need(slow: int, fast: int) -> float:
        k, now = (int(slow), int(fast)), time.monotonic()
        got = memo.get(k)
        if got is None or now - got[0] > 5.0:
            got = memo[k] = (now, _ratio(bx, *k))
        return float(margin) * got[1]

    return need


def _ratio(bx: Any, slow: int, fast: int) -> float:
    cpu, saves = CPU_US, SAVES_US
    try:
        rs = sys.modules.get("flliper.srt.layers.moe.formhp_ram_share")
        x = rs._HOST["share"] if rs is not None else None
        line = x.costs.cpu.line() if x is not None else None
        cpu = float(line[1]) if line is not None else cpu
        from flliper.srt import formhp_tier_cost as tc

        rec = tc.active()
        if rec is not None:
            a, b = (rec.measured_slope(bx._cost_key(rec, t))[0] for t in (slow, fast))
            if a is not None:
                saves = float(a) - float(b or 0.0)
    except Exception:  # noqa: BLE001 -- no price: the figures of the DeepSeek's starts
        pass
    return min(MOST, max(LEAST, cpu / saves)) if saves > 0.0 else MOST


def best(score: np.ndarray, T: np.ndarray, movable: np.ndarray, codes: Sequence[int], rank: Sequence[int], v100: Set[int], need: Callable[[int, int], float], past: Any = None,
         but: Any = ()) -> List[Pair]:
    """(``past`` [L]: layers where the 5090 is no place to go to; ``but``: (slow, fast) that have a way of their own, :func:`direct`.) The pair every layer wants most, the greatest gain first: the fastest card that has an expert colder than one on a V100 below it, and there the two that are farthest apart."""
    L = int(T.shape[0])
    ar = np.arange(L)
    ends: Dict[Tuple[int, bool], Tuple[np.ndarray, np.ndarray]] = {}

    def end(t: int, top: bool) -> Tuple[np.ndarray, np.ndarray]:
        """([L] the most, or the least, used one of card ``t`` who may move, his score), looked for when a way asks: most cards are the one end of a way alone."""
        got = ends.get((t, top))
        if got is None:
            a = np.where(movable & (T == t), score, -np.inf if top else np.inf)
            e = a.argmax(axis=1) if top else a.argmin(axis=1)
            got = ends[(t, top)] = (e, a[ar, e])
        return got

    out: List[Pair] = []
    left = np.ones(L, bool)
    for r in sorted(set(rank)):
        ways = [(int(v), int(u)) for u, ru in zip(codes, rank) if ru == r for v, rv in zip(codes, rank) if rv > r and int(v) in v100 and (int(v), int(u)) not in but]
        if not ways:
            continue
        g = np.stack([end(v, True)[1] - end(u, False)[1] for v, u in ways])            # (-inf where a card has nobody that may move)
        ask = np.array([need(v, u) for v, u in ways])
        if r == 0 and past is not None:
            g = np.where(past, -np.inf, g)
        k = g.argmax(axis=0)
        top = g[k, ar]
        for l in np.flatnonzero(left & (top >= ask[k])).tolist():
            v, u = ways[int(k[l])]
            out.append(Pair(l, int(end(v, True)[0][l]), v, int(end(u, False)[0][l]), u, float(top[l])))
            left[l] = False
    out.sort(key=lambda p: -p.gain)
    return out


def straight_pairs(score: np.ndarray, T: np.ndarray, movable: np.ndarray, targets: Sequence[int], sources: Sequence[int], open_t: np.ndarray, open_s: np.ndarray, ways: np.ndarray, lead: float) -> List[Pair]:
    """Place against place, up to one pair a target card and layer, the greatest gain first: the hottest expert of a source card against the coldest one of a target card. ``open_t`` [L, targets], ``open_s``
    [L, sources] = the card may take part in that layer; ``ways`` [sources, targets] = there is a straight way both ways."""
    L, ar = int(T.shape[0]), np.arange(int(T.shape[0]))
    hi_e, hi_s = np.zeros((L, len(sources)), np.int64), np.full((L, len(sources)), -np.inf)
    lo_e, lo_s = np.zeros((L, len(targets)), np.int64), np.full((L, len(targets)), np.inf)
    for j, t in enumerate(sources):
        a = np.where(movable & (T == int(t)), score, -np.inf)
        hi_e[:, j] = a.argmax(axis=1)
        hi_s[:, j] = a[ar, hi_e[:, j]]
    for i, t in enumerate(targets):
        a = np.where(movable & (T == int(t)), score, np.inf)
        lo_e[:, i] = a.argmin(axis=1)
        lo_s[:, i] = a[ar, lo_e[:, i]]
    g = hi_s[:, :, None] - lo_s[:, None, :]
    g = np.where(open_s[:, :, None] & open_t[:, None, :] & ways[None] & np.isfinite(g) & (g >= float(lead)), g, -np.inf)
    out: List[Pair] = []
    for _ in range(min(len(sources), len(targets))):
        k = g.reshape(L, -1).argmax(axis=1)
        j, i = k // len(targets), k % len(targets)
        for l in np.flatnonzero(np.isfinite(g[ar, j, i])).tolist():
            jj, ii = int(j[l]), int(i[l])
            out.append(Pair(l, int(hi_e[l, jj]), int(sources[jj]), int(lo_e[l, ii]), int(targets[ii]), float(g[l, jj, ii])))
            g[l, jj, :], g[l, :, ii] = -np.inf, -np.inf
    out.sort(key=lambda p: -p.gain)
    return out


def paired(bx: Any, L: int, tiers: Sequence[int]) -> Optional[np.ndarray]:
    """[L, tiers] = a straight pair is on its way there; None = nowhere."""
    at, out = {int(t): i for i, t in enumerate(tiers)}, None
    for f in BS.booked(bx):
        if getattr(f, "straight", False):
            out = np.zeros((int(L), len(at)), bool) if out is None else out
            for m in f.moves:
                for t in (int(m[2]), int(m[4])):
                    if t in at:
                        out[int(m[0]), at[t]] = True
    return out


def direct(bx: Any, score: np.ndarray, margin: float, T: np.ndarray, SL: np.ndarray, movable: np.ndarray, *, codes: Sequence[int], us: Sequence[int], tiers: List[int], v100: Set[int], ways: Set[Tuple[int, int]],
           open_: np.ndarray, wanted: np.ndarray, res: Dict[Tuple[int, int], Set[int]], launch: Any, cr: np.ndarray, STATS: Dict[str, Any]) -> int:
    """The straight pairs of one scan. Both halves go from card to card at once (the 3080's row is read by the V100, the V100 writes the 3080's: formhp_card_push), nobody goes to the CPU for it and nothing
    crosses the RAM. What is more urgent has the 3080's free row first: the 5090's own exchange (``bx._host_wants`` [L] = the card its next expert lies on, -1 = none) and an expert in RAM (``wanted``).
    The layer stays open for the 5090's exchange with the other 3080. -> groups launched."""
    from flliper.srt import formhp_graph_window as _gw

    at = {int(c): i for i, c in enumerate(codes)}
    targets, sources = [int(c) for c in codes if int(c) != TIER_HOST and int(c) not in v100], [int(c) for c in codes if int(c) in v100]
    if not targets or not sources:
        return 0
    hw = bx.__dict__.get("_host_wants")
    free = open_ & ~wanted
    open_t = np.stack([free[:, at[t]] if hw is None else free[:, at[t]] & (hw != t) for t in targets], axis=1)
    open_s = np.stack([free[:, at[t]] for t in sources], axis=1)
    way = np.array([[(v, u) in ways for u in targets] for v in sources], bool)
    # every other layer in turn: a pair is on its way for two rounds, so nothing waits for it, and the scheduler's thread looks through half of them
    look = np.flatnonzero(open_t.any(axis=1) & open_s.any(axis=1) & (_gw.every_layer() | (np.arange(len(T)) % 2 != int(bx.__dict__.get("_order_n", 0)) % 2)))
    if not look.size:
        return 0
    pairs = [p._replace(layer=int(look[p.layer])) for p in straight_pairs(score[look], T[look], movable[look], targets, sources, open_t[look], open_s[look], way, STRAIGHT_LEAD * float(margin))]
    if not pairs:
        return 0
    STATS["order_due"] = STATS.get("order_due", 0) + len(pairs)
    pairs = pairs[:_gw.times(STRAIGHT)]
    sp = bx._spare_first_map([(p.layer, t) for p in pairs for t in (p.fast, p.slow)], T, SL)
    n = 0
    for p in pairs:
        if bx._round_over(n):
            break
        l, i, j = p.layer, at[p.slow], at[p.fast]
        a, b = (bx._spare_rows_from(sp, l, t, T, SL, res) for t in (p.fast, p.slow))
        if len(a) != BS.BUFFER_ROWS or len(b) != BS.BUFFER_ROWS or bx._pending([(l, p.hot), (l, p.cold)]):
            STATS["order_no_row"] = STATS.get("order_no_row", 0) + 1
            continue
        us_, uf = int(us[i]), int(us[j])
        f = launch(BS.Group(layer=l, moves=[BS.Move(l, p.hot, us_, int(SL[l, p.hot]), uf, int(a[0])), BS.Move(l, p.cold, uf, int(SL[l, p.cold]), us_, int(b[0]))], heat=float(score[l, p.hot])), tiers, cr)
        if f is None:
            STATS["order_launch_waits"] = STATS.get("order_launch_waits", 0) + 1
            continue
        f.xchg = f.own = f.straight = True                      # (own: the 5090's exchange in this layer does not wait for it)
        bx.flights.append(f)
        for t_, l_, r_ in f.rows:
            res.setdefault((int(t_), int(l_)), set()).add(int(r_))
        movable[l, [p.hot, p.cold]] = False
        n += 1
    STATS["order_pairs"] = STATS.get("order_pairs", 0) + n
    STATS["order_straight"] = STATS.get("order_straight", 0) + n
    return n


def halves(p: Pair, straight: Callable[[int, int], bool]) -> List[Tuple[int, int]]:
    """(expert, tier it leaves) of the halves that need a copy in RAM."""
    return [(e, a) for e, a, b in ((p.hot, p.slow, p.fast), (p.cold, p.fast, p.slow)) if not straight(a, b)]


def begin(rf: Any, plans: Dict[int, Pair], p: Pair, straight: Callable[[int, int], bool], T: np.ndarray, taken: Any, STATS: Dict[str, Any]) -> int:
    """The pair ``p`` is on its way: its copies into RAM are ordered, and it changes places when they are there (:func:`due`). -> 1, 0 = a dropped pair's copy is still on its way."""
    l, ram = p.layer, halves(p, straight)
    if any((l, t + UP) in rf.run for _e, t in ram):
        return 0
    got = sum(bool(rf.request(l, e, t + UP, T, taken=taken)) for e, t in ram)
    plans[l] = p
    STATS["order_copies"] = STATS.get("order_copies", 0) + got
    STATS["order_no_ram_row"] = STATS.get("order_no_ram_row", 0) + len(ram) - got
    return 1


def due(bx: Any, rf: Any, score: np.ndarray, T: np.ndarray, SL: np.ndarray, movable: np.ndarray, *, at: Dict[int, int], us: Sequence[int], tiers: List[int], need: Callable[[int, int], float],
        straight: Callable[[int, int], bool], open_: np.ndarray, wanted: np.ndarray, held: Any, res: Dict[Tuple[int, int], Set[int]], launch: Any, cr: np.ndarray, xl: Any, STATS: Dict[str, Any]) -> int:
    """The pairs that wait for their copies in RAM: who is no longer worth it is dropped, who has them changes places. ``at`` {tier: column of ``open_`` / ``wanted``}, ``us`` the columns' places in ``tiers``.
    -> groups launched."""
    plans, lend, now = bx.__dict__.setdefault("_order_plans", {}), lent_rows(), int(bx.__dict__.get("_order_n", 0))
    until = bx.__dict__.setdefault("_order_past", np.zeros(int(T.shape[0]), np.int64))

    def drop(p: Pair) -> None:
        plans.pop(p.layer, None)
        for t in (p.slow, p.fast):
            rf.used(p.layer, t + UP)

    for p in list(plans.values()):
        l = p.layer
        if int(T[l, p.hot]) != p.slow or int(T[l, p.cold]) != p.fast or p.slow not in at or p.fast not in at or not score[l, p.hot] >= score[l, p.cold] + KEEP * need(p.slow, p.fast):
            drop(p)
            STATS["order_dropped"] = STATS.get("order_dropped", 0) + 1
    n = 0
    for p in sorted(plans.values(), key=lambda q: -q.gain):
        l = p.layer
        if n >= PAIRS:
            break
        i, j = at[p.slow], at[p.fast]
        if not (movable[l, p.hot] and movable[l, p.cold]) or l in xl or not (open_[l, i] and open_[l, j]):
            continue
        if wanted[l, i] or wanted[l, j]:                     # who comes off the CPU goes first
            STATS["order_waits_for_ram"] = STATS.get("order_waits_for_ram", 0) + 1
            continue
        rows: Dict[Tuple[int, int], int] = {}
        for e, t in halves(p, straight):
            if (l, t + UP) in rf.run:
                break
            r = bx._demote_target(l, e, t) if rf.ready(l, t + UP) == e else None
            if r is None:                                    # no CPU row was free: its record comes through the ring, as any other load
                continue
            if int(r) in res.get((TIER_CPU, l), ()):
                break
            rows[(l, e)] = int(r)
        else:
            a, b = (bx._spare_rows(l, t, T, SL, res, keep_buffer=False) for t in (p.fast, p.slow))
            if p.fast == TIER_HOST and lend is not None and any(lend.is_lent_row(l, r) for r in a):
                until[l] = now + PAST                        # (another card takes him, or the 5090 when its free row is one of its own again)
                drop(p)
                STATS["order_lent_row"] = STATS.get("order_lent_row", 0) + 1
                continue
            if len(a) != BS.BUFFER_ROWS or len(b) != BS.BUFFER_ROWS or bx._pending([(l, p.hot), (l, p.cold)]):
                continue
            us_, uf = int(us[i]), int(us[j])
            bx._copy_rows = rows
            try:
                f = launch(BS.Group(layer=l, moves=[BS.Move(l, p.hot, us_, int(SL[l, p.hot]), uf, int(a[0])), BS.Move(l, p.cold, uf, int(SL[l, p.cold]), us_, int(b[0]))],
                                    heat=float(score[l, p.hot])), tiers, cr)
            finally:
                bx._copy_rows = {}
            if f is None:
                STATS["order_launch_waits"] = STATS.get("order_launch_waits", 0) + 1
                continue
            f.xchg = True
            bx.flights.append(f)
            for t_, l_, r_ in f.rows:
                res.setdefault((int(t_), int(l_)), set()).add(int(r_))
                if int(t_) == TIER_CPU:
                    held.setdefault(int(l_), set()).add(int(r_))
            movable[l, [p.hot, p.cold]] = False
            xl.add(l)
            drop(p)
            n += 1
            STATS["order_pairs"] = STATS.get("order_pairs", 0) + 1
    return n


def step(bx: Any, rf: Any, score: np.ndarray, margin: float, T: np.ndarray, SL: np.ndarray, movable: np.ndarray, *, codes: Sequence[int], us: Sequence[int], n_own: int, tiers: List[int],
         open_: np.ndarray, wanted: np.ndarray, held: Dict[int, Set[int]], res: Dict[Tuple[int, int], Set[int]], launch: Any, cr: np.ndarray, xl: Any, STATS: Dict[str, Any], quiet: bool) -> int:
    """One scan's part. ``codes`` / ``us`` = the cards that exchange with the RAM, fastest first (tier, index into ``tiers``), the ones from ``n_own`` on are the V100s the chain does not name;
    ``open_`` [L, cards] = the card has its buffer row and nothing under way there; ``wanted`` [L, cards] = an expert in RAM waits for it; ``quiet`` False = the RAM's own step has much to do:
    no new copies. -> groups launched."""
    v100 = {int(c) for c, u in zip(codes, us) if u >= n_own}
    say(bx, score, margin, T, codes, sorted(v100), STATS)
    if not v100 or not on():
        return 0
    by_link = v100_ranks(getattr(bx.drv, "executor", None), [int(c) for c in codes if int(c) in v100])
    rank = [0 if int(c) == TIER_HOST else 1 if int(c) not in v100 else 2 + by_link[int(c)] for c in codes]
    at = {int(c): i for i, c in enumerate(codes)}
    plans: Dict[int, Pair] = bx.__dict__.setdefault("_order_plans", {})
    seat_of = getattr(bx.drv, "seat_of_tier", {}) or {}
    need = leads(bx, margin)
    ctx = bx._p2p_ctx()
    lend = lent_rows()
    now = bx._order_n = int(bx.__dict__.get("_order_n", 0)) + 1
    until = bx.__dict__.setdefault("_order_past", np.zeros(int(T.shape[0]), np.int64))
    if lend is not None:
        lend.no_standby_tiers = frozenset(v100)

    def straight(a: int, b: int) -> bool:
        return ctx is not None and bx.straight(a, b, seat_of, ctx[0])

    straight_ways = {(v, u) for v in v100 for u, r in zip(codes, rank) if r == 1 and v in at and straight(v, int(u)) and straight(int(u), v)} if direct_on() else set()
    n0 = 0
    if straight_ways:
        n0 = direct(bx, score, margin, T, SL, movable, codes=codes, us=us, tiers=tiers, v100=v100, ways=straight_ways, open_=open_, wanted=wanted, res=res, launch=launch, cr=cr, STATS=STATS)

    n = due(bx, rf, score, T, SL, movable, at=at, us=us, tiers=tiers, need=need, straight=straight, open_=open_, wanted=wanted, held=held, res=res, launch=launch, cr=cr, xl=xl, STATS=STATS)
    begun = 0
    if quiet:
        from flliper.srt import formhp_graph_window as _gw

        half = bool(straight_ways) and not _gw.every_layer()
        look = np.arange(now % 2 if half else 0, len(T), 2 if half else 1)              # (as there: the layers the straight pairs have not looked at in this scan)
        for p in (q._replace(layer=int(look[q.layer])) for q in best(score[look], T[look], movable[look], codes, rank, v100, need, (until > now)[look], straight_ways)):
            if begun >= COPIES:
                break
            l = p.layer
            if l in plans or l in xl:
                continue
            begun += begin(rf, plans, p, straight, T, held.get(l, ()), STATS)
    return n0 + n
