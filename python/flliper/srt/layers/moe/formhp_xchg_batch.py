# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: the exchange between the 5090 and the 3080s for ALL layers in one step, on arrays, behind the round's launch.

WHY (logs of 16783d42a4, one session, 64-round windows). With the window fork a decode round is 7.3 ms on the cards and the round
thread became the limit whenever the exchange was busy, i.e. right behind a new topic: 2.2-3.1 ms a round for the switch (before the launch), 2.5-3.1 ms for the
scan, 1.1 ms for the counters -- rounds of 10.5-14 ms, the 5090 without work at 55-64 % of the switches. What the better placement gives is tenths of a
millisecond. Nearly all of it was one Python pass an expert: the rows, the checks, the order, the books, 28 layers of them.

WHERE IT HOLDS (:func:`plain`): every expert on the 5090 or a 3080, the direct card-to-card way, Basalt's rule or the estimate deciding (formhp_promo), one free row
a layer and card, nobody holding the channel or a row -- Mistral Large 5 on the 5090 and two 3080s. Everything else (experts in host RAM, a V100, a K/V ladder,
a quarantined row, a free place on the 5090) goes the way it went: formhp_bufswap_exec.exchange_now -- with every layer's PLAIN exchanges in one step in front of its loop
(:func:`many`: Qwen on five cards, inside the C++ decode RUN too; the switch stays the cascade's own job there: a held post at a round head and a stamped record).

ONE BATCH = one exchange in every layer the rule names: an expert up into the 5090's free row, the rule's victim down into the free row of the 3080 the other one
leaves. One moves job a seat and direction, one booking a seat, one switch record. A layer is in one batch at a time.

ORDER, round R just launched (the host launches a round ahead of the cards):
  * :func:`switch` runs BEHIND the launch of R (BufSwapHost.after_launch). The 5090's table edit is queued on the compute stream behind R and before whatever is
    launched next; the record carries the stamp R+1 and lies in the 3080s' inboxes while they compute R; they switch at the boundary before R+1 and ack with it
    (formhp_swap_cascade, "the switch record on its own stream"). R reads the old tables and the old rows to its end.
  * the rows a switch vacates are handed out a round later at the earliest, and the copy into one of them is ordered on the card behind everything the compute
    stream held when it was submitted (formhp_swap_engine.submit_moves_async) -- so behind R, with two rounds under way too.
Before, all of it lay before the launch of R+1 and held it back whenever the host was not ahead.

BUDGET (main): ``FLLIPER_FORMHP_BUFSWAP_ROUND_MS``. The work is two steps that
cannot be cut, a switch and a launch, each over all layers at once: a round that switched does not launch as well when the launch, by its measured time, does not fit
any more -- it goes next round, and then for certain. In FORMHP-BUFSWAP: ``round_ms_sum`` / ``round_ms_max`` = the exchange's whole time on the round thread behind a
launch, ``round_n`` rounds of it, ``round_over`` = above the budget, ``round_defers`` = launches put off.

Fremdprojekte: none does this (Basalt copies one expert at a time from its serving loop and keeps the original; EPLB / DeepSpeed-MoE exchange between equal
ranks in a pause). The rule is Basalt's or formhp_promo's estimate, the copies are the engine's, the record is formhp_control's: this file only arranges them."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from flliper.srt.layers.moe import formhp_buffer_swap as BS
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_promo as PM

logger = logging.getLogger(__name__)

ENV_ON = "FLLIPER_FORMHP_BUFSWAP_BATCH"
ENV_MS = "FLLIPER_FORMHP_BUFSWAP_ROUND_MS"
ENV_RUN = "FLLIPER_FORMHP_BUFSWAP_RUN_MS"
HOST, CPU = 0, 3
PLAIN_S = 0.25
REBUILD = 64


def on() -> bool:
    """``FLLIPER_FORMHP_BUFSWAP_BATCH`` (default ON); 0 = one group a layer, as before."""
    return str(os.environ.get(ENV_ON, "1")).strip().lower() not in ("0", "false", "off", "no", "")


def round_ms() -> float:
    try:
        return max(0.0, float(os.environ.get(ENV_MS, "") or 0.5))
    except ValueError:
        return 0.5


class Batch:
    """The exchanges of one scan. ``moves`` [2n, 6]: (layer, expert, from tier, from row, to tier, to row), first the n that go up, then the n that go down."""

    __slots__ = ("layers", "moves", "ev", "stage", "seqs", "seat", "todo")

    def __init__(self, layers: np.ndarray, moves: np.ndarray, ev: Any, seat: np.ndarray):
        self.layers, self.moves, self.ev, self.seat = layers, moves, ev, seat      # ``seat``: a tier's lane
        self.stage = 0                                      # 0 = the bytes are on their way, 1 = there, 2 = the 3080s were asked to book their rows
        self.seqs: List[Tuple[int, int, int]] = []          # (seat, first seq, how many) of the bookings asked for
        self.todo = moves[layers.size:]                     # the rows still to be booked: a lane with less room than a batch has rows takes them in parts


class Plain:
    __slots__ = ("lanes", "blocks", "peers", "seat", "caps", "movable", "rows")

    def __init__(self, lanes: Any, blocks: Any, peers: Tuple[int, ...], seat: np.ndarray, caps: np.ndarray, movable: np.ndarray):
        self.lanes, self.blocks, self.peers, self.seat, self.caps, self.movable = lanes, blocks, peers, seat, caps, movable
        self.rows: Any = None                               # (table generation, first free row [tier, layer], free rows [tier, layer])


def plain(bx: Any, keep_s: float = PLAIN_S) -> Optional[Plain]:
    """What a batch needs, or None: the way of before serves this moment. The shape of the boot is asked again after ``keep_s``, what can change between two rounds at once."""
    drv = bx.drv
    if getattr(drv, "hold", None) or getattr(drv, "_run_hold_commit", False) or drv.__dict__.get("_peer_bound") or drv.__dict__.get("_nackq") or any((drv.__dict__.get("_slotq") or {}).values()):
        return None
    ctx = bx._p2p_ctx()
    if ctx is None:
        return None
    T = drv.executor.tables.tier_of
    now = time.monotonic()
    memo = bx.__dict__.get("_plain_memo")
    if memo is None or now - memo[0] >= keep_s or (memo[1] is not None and (memo[1].lanes is not ctx[0] or memo[1].blocks is not ctx[1])):
        try:
            got = _shape(bx, ctx, T)
        except Exception as exc:  # noqa: BLE001 -- unreadable: the way of before
            got = f"{type(exc).__name__}: {exc}"
        why = got if isinstance(got, str) else ""
        if why != bx.__dict__.get("_batch_why"):
            bx._batch_why = why
            logger.info("FORMHP-BUFSWAP BATCH %s", f"off: {why} -- one group a layer, the switch at the round's boundary" if why and not on() else
                        f"at the boundary: {why} -- every layer's plain exchanges in one step, the switch by the cascade's own job; {run_ms():g} ms a round of a decode RUN ({ENV_ON}=0 = one group "
                        f"a layer, {ENV_RUN}; {BS.BUFFER_ROWS} buffer row(s) a layer and card, {BS.BUFFER_ROWS_ENV})" if why else
                        f"on: the exchange goes for every layer in one step, behind the round's launch; {round_ms():g} ms a round, what does not fit goes the next one ({ENV_ON}=0 = off, {ENV_MS})")
        memo = bx._plain_memo = (now, None if why else got)
    p = memo[1]
    if p is None or int(T.max()) >= CPU:                     # an expert in host RAM, on a V100, lent
        return None
    room = getattr(drv, "room_now", None)
    return None if room is not None and room() else p


def _shape(bx: Any, ctx: Tuple[Any, Any], T: Any) -> Any:
    """What of :func:`plain` is this boot's -- a :class:`Plain`, or in words what stands against it."""
    from flliper.srt.layers.moe import formhp_bufswap_exec as BX
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    drv = bx.drv
    if not on():
        return ENV_ON + "=0"
    if not (bx.promo and bx.xchg and BX.direct_only_on()) or not isinstance(T, np.ndarray) or T.ndim != 2:
        return "the exchange does not run by a promotion rule, card to card alone"
    if getattr(drv, "slot_bound", None) is not None:
        return "the 5090's rows follow the K/V"
    if getattr(drv, "external_seats", None) or getattr(drv, "seats_off", None) or SC.static_partner_tiers(drv):
        return "a seat outside the swap lanes"
    ch = BX._chain_of(drv)
    seat_of = {int(t): int(s) for t, s in (getattr(drv, "seat_of_tier", None) or {}).items()}
    peers = tuple(int(t) for t in ch.t3080)
    if ch.v100 or not peers or set(peers) != set(seat_of) or max(peers) >= CPU or not all(ctx[0].has_seat(seat_of[t]) for t in peers):
        return "a V100, or a card without its direct lane"
    L, E = T.shape
    tiers = [HOST] + sorted(peers)
    caps = bx._caps_now(drv, L, tiers)
    if caps is None or tiers != list(range(len(tiers))):
        return "the cards' rows cannot be read"
    old = (bx.__dict__.get("_plain_memo") or (0.0, None))[1]
    p = Plain(ctx[0], ctx[1], peers, np.array([-1] + [seat_of[t] for t in tiers[1:]], np.int64), caps.T, np.ones((L, E), np.bool_))
    if old is not None and np.array_equal(old.caps, p.caps):
        p.rows = old.rows
    return p


def _free(p: Plain, tables: Any) -> Tuple[np.ndarray, np.ndarray]:
    """(first free row, free rows) by [tier, layer], from the placement (kept for its generation). Rows a batch under way lands in are free here: its layers are left out."""
    if p.rows is not None and p.rows[0] == tables.gen and p.rows[3] is tables.tier_of and p.rows[4] < REBUILD:
        return p.rows[1], p.rows[2]
    occ, n = tables.occupied(), p.caps.shape[0]
    R = int(p.caps.max())
    m = np.arange(R)[None, None, :] < p.caps[:, :, None]
    t, r = min(n, occ.shape[0]), min(R, occ.shape[2])
    m[:t, :, :r] &= occ[:t, :, :r] < 0
    count = m.sum(axis=2)
    first = np.where(count > 0, m.argmax(axis=2), -1)
    p.rows = (tables.gen, first, count, tables.tier_of, 0)
    return first, count


def moved(bx: Any, m: np.ndarray, gen: int) -> None:
    """A batch was switched (``gen`` = the placement's generation before it): every row it left is its layer's free row on that card now, every row it filled is not. Kept
    up instead of read from 14 336 cells again; a new reading all the same every ``REBUILD`` switches, and :func:`empty` asks the tables themselves before a byte moves."""
    p, tables = (bx.__dict__.get("_plain_memo") or (0.0, None))[1], bx.drv.executor.tables
    if p is None or p.rows is None or p.rows[0] != gen or p.rows[3] is not tables.tier_of:
        return
    first = p.rows[1].copy()
    first[m[:, 2], m[:, 0]] = m[:, 3]
    p.rows = (tables.gen, first, p.rows[2], tables.tier_of, p.rows[4] + 1)


def empty(tables: Any, m: np.ndarray) -> bool:
    """No expert's home is a row one of ``m`` goes to -- asked of the placement itself, whatever :func:`_free` keeps."""
    return not bool(((tables.tier_of[m[:, 0]] == m[:, 4:5]) & (tables.slot_of[m[:, 0]] == m[:, 5:6])).any())


def _busy(bx: Any, L: int) -> np.ndarray:
    b = np.zeros(L, np.bool_)
    for f in BS.booked(bx):
        if f.batch is not None:
            b[f.batch.layers] = True
        else:
            for m in f.moves:
                b[int(m[0])] = True
            for _t, l, _r in f.rows:
                b[int(l)] = True
    return b


def launch(bx: Any, STATS: Dict[str, Any], flight: Any, load: Any, left_s: Optional[float] = None) -> Optional[int]:
    """One batch over every idle layer in which the rule wants an exchange. -> how many (0 = none now), None = not this path's moment. ``left_s``: what a round that
    switched already has left of its budget (None: it did not); a launch that takes longer by its own measured time waits for the next round."""
    p = plain(bx)
    if p is None:
        return None
    ex = bx.drv.executor
    tb = ex.tables
    T, SL = tb.tier_of, tb.slot_of
    c = PM.counters_of(ex)
    if c is None:
        return None
    L, E = T.shape
    busy = _busy(bx, L)
    first, count = _free(p, tb)
    idle = ~busy
    if (count[HOST][idle] > BS.BUFFER_ROWS).any() or (count[:, idle] < 1).any():
        return None                                          # a free place on the 5090, a missing buffer row: the body that fills and restores
    if busy.all():
        return 0
    if left_s is not None and left_s < float(bx.__dict__.get("_batch_s", 0.0)):
        STATS["round_defers"] = int(STATS.get("round_defers", 0)) + 1
        bx._batch_deferred = True
        return 0
    t0 = time.perf_counter()
    bx._batch_deferred = False
    PM._take_prompt(ex, c)
    rule = PM.rule_of(ex, c)
    if rule.looks.shape != (L, E):
        return None
    pk = PM.pick(rule, T, p.movable, HOST, p.peers)
    n_adm = rule.consume_admitted() if rule.s.faithful else 0
    if n_adm:
        STATS["promo_admissions"] = STATS.get("promo_admissions", 0) + n_adm
    l = np.flatnonzero(np.asarray(pk.ok, bool)[:L] & idle)
    STATS["xchg_scans"] = STATS.get("xchg_scans", 0) + 1
    n = int(l.size)
    if n:
        hot, cold = np.asarray(pk.hot)[l].astype(np.int64), np.asarray(pk.cold)[l].astype(np.int64)
        s = T[l, hot].astype(np.int64)
        m = np.empty((2 * n, 6), np.int64)
        m[:n] = np.stack([l, hot, s, SL[l, hot], np.zeros(n, np.int64), first[HOST][l]], 1)
        m[n:] = np.stack([l, cold, np.zeros(n, np.int64), SL[l, cold], s, first[s, l]], 1)
        if (m[:, 5] >= p.caps[m[:, 4], m[:, 0]]).any() or not empty(tb, m):
            STATS["batch_not_empty"] = STATS.get("batch_not_empty", 0) + 1
            logger.error("FORMHP-BUFSWAP batch: a free row is not free by the placement (%d so far) -- nothing copied, the free rows are read anew", STATS["batch_not_empty"])
            p.rows = None
            return 0
        _fly(bx, STATS, flight, load, (p.lanes, p.blocks), p.seat, m, l)
    STATS["promo_held"] = STATS.get("promo_held", 0) + int((idle & ~np.asarray(pk.ok, bool)[:L]).sum())
    bx._p2p_flush()                                          # the copies out now: the time below is the whole launch
    dt = time.perf_counter() - t0
    if n:
        bx._batch_s = dt if not bx.__dict__.get("_batch_s") else 0.8 * bx._batch_s + 0.2 * dt
        bx._fg_s += dt
    STATS["xchg_scan_ms_sum"] = round(float(STATS.get("xchg_scan_ms_sum", 0.0)) + dt * 1e3, 1)
    STATS["xchg_scan_ms_max"] = max(float(STATS.get("xchg_scan_ms_max", 0.0) or 0.0), dt * 1e3)
    return n


def _fly(bx: Any, STATS: Dict[str, Any], flight: Any, load: Any, ctx: Tuple[Any, Any], seat: np.ndarray, m: np.ndarray, l: np.ndarray) -> Any:
    """The batch ``m`` (see :class:`Batch`) of the layers ``l`` on its way: its copies into this scan's jobs, one flight for all of it. In the books first, as a group nobody is switched to: that is what stays of it where
    it breaks off, and its rows are nobody's before the jobs are through."""
    n = int(l.size)
    b = bx._p2p_batch_now(ctx)
    cp = m[:, [0, 1, 3, 0, 5]]                               # the engine's item: (layer, expert, from row, layer, to row)
    f = flight(gid=bx.next_gid, moves=[], t0=time.monotonic(), rows=list(map(tuple, m[:, [4, 0, 5]].tolist())), loads=[load("host", event=b)], p2p_up=n, p2p_down=n, xchg=True)
    bx.next_gid += 1
    bx.flights.append(f)
    try:
        for t in np.unique(m[:n, 2]).tolist():
            k = np.flatnonzero(m[:n, 2] == t)
            b.put(int(seat[t]), False, cp[k])
            b.put(int(seat[t]), True, cp[k + n])
        f.batch = Batch(l, m, b, seat)
        f.moves = list(map(tuple, m.tolist()))
    except BaseException as exc:
        bx._broke_off(f, m.tolist(), {}, exc)
        raise
    for k_, v_ in (("promo_launched", n), ("xchg_p2p_moves", 2 * n), ("xchg_launched", n), ("groups", n), ("batches", 1)):
        STATS[k_] = STATS.get(k_, 0) + v_
    return f


def state(bx: Any, f: Any, STATS: Dict[str, Any]) -> str:
    """``wait`` / ``ready`` / ``fail`` of a batch under way: the copies, then the 3080s' booking of the rows they were given (their loader checks each row's scales)."""
    b = f.batch
    if b.stage == 0:
        if not b.ev.query():
            if b.ev.failed:
                STATS["xchg_p2p_failed_groups"] = STATS.get("xchg_p2p_failed_groups", 0) + 1
                return "fail"
            return "wait"
        b.stage, f.t_copy = 1, time.monotonic()
    if b.stage == 1:
        seat, rest = b.seat[b.todo[:, 4]], []
        for s in np.unique(seat).tolist():
            d = b.todo[seat == s]
            k = min(d.shape[0], int(bx.board.free_slots(s)))
            if k:
                c = np.zeros((k, 7), np.int64)
                c[:, 0], c[:, 1], c[:, 2], c[:, 3], c[:, 6] = d[:k, 0], d[:k, 1], d[:k, 5], LN.RING_P2P_BOOK, f.gid
                b.seqs.append((s, bx.board.post_rows(s, c), k))
                STATS["xchg_p2p_books"] = STATS.get("xchg_p2p_books", 0) + k
            if k < d.shape[0]:
                rest.append(d[k:])
        if rest:
            b.todo = np.concatenate(rest)
            STATS["xchg_p2p_book_waits"] = STATS.get("xchg_p2p_book_waits", 0) + 1
        else:
            b.stage = 2
        return "wait"
    still = bad = 0
    for s, seq, k in b.seqs:
        o, x = bx.board.answers(s, seq, k)
        still, bad = still + o, bad + x
    if still:                                                # (failed or not: the rows are nobody else's before every card has answered)
        return "wait"
    if bad:
        STATS["batch_book_fails"] = STATS.get("batch_book_fails", 0) + bad
        return "fail"
    return "ready"


def as_loads(f: Any, load: Any) -> None:
    """A batch that is given up, its copies through: what its cards have not answered yet are loads like a group's. A booking writes no byte, but the 5090 may write that row next, and it does not stand in the card's lane:
    the booking of the expert who was there would be made while somebody else's bytes come in. So the rows stay booked until every card has answered, as they do for a group (``BufSwapHost._state``)."""
    b, f.batch = f.batch, None
    f.loads += [load("peer", seat=int(s), seq=int(first) + i, ring_id=LN.RING_P2P_BOOK) for s, first, n in b.seqs for i in range(int(n))]


def valid(bx: Any, flights: Sequence[Any]) -> bool:
    """Every source still the expert's home, every destination still nobody's and below its card's rows -- all ready batches at once."""
    m = np.concatenate([f.batch.moves for f in flights]) if len(flights) > 1 else flights[0].batch.moves
    T, SL = bx.drv.executor.tables.tier_of, bx.drv.executor.tables.slot_of
    if not (np.array_equal(T[m[:, 0], m[:, 1]], m[:, 2]) and np.array_equal(SL[m[:, 0], m[:, 1]], m[:, 3])):
        return False
    p = (bx.__dict__.get("_plain_memo") or (0.0, None))[1]
    return p is not None and not bool((m[:, 5] >= p.caps[m[:, 4], m[:, 0]]).any()) and empty(bx.drv.executor.tables, m)


def books(ex: Any, m: np.ndarray, seconds: float) -> int:
    """``CascadeExecutor.settle_exchange_moves`` for a batch: what the tuner and the gain gate learn from it (the pair cost, how many promotions went back early), and
    the experts' last move. -> early reversals."""
    from flliper.srt.layers.moe import formhp_swap_cascade as SC
    from flliper.srt.layers.moe.formhp_swap_tune import ROUTES

    n = m.shape[0] // 2
    l, e = m[:, 0], m[:, 1]
    back = np.flatnonzero((ex.last_dir[l[n:], e[n:]] == 1) & (ex.last_route[l[n:], e[n:]] >= 0)) + n     # going down, came up before
    early = 0
    if back.size:
        gaps, tg = ex.gaps(), getattr(ex, "_tier_gap", None) or {}
        since = ex.since_move[l[back], e[back]]
        half: Dict[Tuple[int, int], float] = {}
        for i, (r, f) in enumerate(zip(ex.last_route[l[back], e[back]].tolist(), ex.last_from[l[back], e[back]].tolist())):
            h = half.get((r, f))
            if h is None:
                h = half[(r, f)] = 0.5 * SC._route_gap(int(r), int(f), gaps, tg)
            x = float(since[i]) < h
            if h == h and h != float("inf"):
                ex.tuner.on_move_settled(float(since[i]), h, x)
            early += int(x)
    tc = ex.cfg.tier_class
    for t in np.unique(m[:n, 2]).tolist():
        for a, b, k in ((int(t), HOST, np.flatnonzero(m[:n, 2] == t)), (HOST, int(t), np.flatnonzero(m[n:, 4] == t) + n)):
            ca, cb = int(tc[a]), int(tc[b])
            ex.last_route[l[k], e[k]] = ROUTES.index(SC.route_of_classes(tc, ca, cb))
    ex.last_dir[l[:n], e[:n]], ex.last_dir[l[n:], e[n:]] = 1, -1
    ex.last_from[l[:n], e[:n]], ex.last_from[l[n:], e[n:]] = m[:n, 2], -1
    ex.last_move[l, e] = ex.win[l]
    ex.since_move[l, e] = 0.0
    ex.movebacks += early
    ex.applied_moves += 2 * n
    if seconds > 0.0 and getattr(ex, "tuner", None) is not None:
        ex.tuner.on_commit(n, seconds)
    return early


# ---------------------------------------------------------------------------------------------------------------------------- five cards, and inside a decode RUN
def run_ms() -> float:
    """``FLLIPER_FORMHP_BUFSWAP_RUN_MS`` (default 5): the exchange's share of one consumed round of the C++ decode RUN on the server's thread. The engine's rounds run beside it --
    what is bounded here is how far the thread may fall behind them."""
    try:
        return max(0.0, float(os.environ.get(ENV_RUN, "") or 5.0))
    except ValueError:
        return 5.0


def full_layers(bx: Any, rows: Optional[int] = None) -> Set[int]:
    """The layers with as many exchanges on their way as they may have: one a buffer row (formhp_buffer_swap.BUFFER_ROWS). ``rows`` 1 = every layer with one: a scan without the row
    estimate cannot tell a card without its buffer row from one whose row an exchange on its way fills (:func:`rows_ahead`)."""
    n: Dict[int, int] = {}
    for f in BS.booked(bx):
        if f.xchg and not getattr(f, "own", False):      # (a V100's exchange with the RAM takes no buffer row of theirs)
            for l in (f.batch.layers.tolist() if f.batch is not None else {int(m[0]) for m in f.moves}):
                n[l] = n.get(l, 0) + 1
    return {l for l, k in n.items() if k >= (BS.BUFFER_ROWS if rows is None else rows)}


def rows_ahead(bx: Any, est: np.ndarray, tiers: Sequence[int], rank: Sequence[int], order: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """With more than one buffer row a layer is visited while an exchange of its own is on its way, and a card whose last free row that exchange fills is not a card without one: the row its
    expert leaves is free with the switch. -> ([layer, card] no free row now, one with the next switch: nothing to do here before that, [layer, card] fewer than BUFFER_ROWS even then,
    and a slower card has more than its own -- the fastest such card of the layer gives its coldest expert down, one a scan). One buffer row: neither (a layer with an exchange on its way is
    not visited at all)."""
    no = np.zeros(est.shape, np.bool_)
    if BS.BUFFER_ROWS < 2:
        return no, no
    at = {int(t): i for i, t in enumerate(tiers)}
    then = est.copy()
    for f in bx.flights + bx.switched:
        for m in f.moves:
            i = at.get(int(m[2]))
            if i is not None:
                then[int(m[0]), i] += 1
    short, open_ = no.copy(), np.ones(est.shape[0], np.bool_)
    for u in order:
        low = [v for v in order if rank[v] > rank[u]]
        if low:
            short[:, u] = open_ & (then[:, u] < BS.BUFFER_ROWS) & (est[:, low] > BS.BUFFER_ROWS).any(axis=1)
            open_ &= ~short[:, u]
    return (est <= 0) & (then > 0) & ~short, short


def lean(bx: Any) -> bool:
    """The batches under way are :func:`launch`'s: this boot's exchange switches in one call (:func:`plain`); else a batch goes with every other group into the cascade's own job -- the
    one that knows a RUN's round heads, the V100s' late acks and their NACKs."""
    return plain(bx, 4 * PLAIN_S) is not None


def put_off(bx: Any, STATS: Dict[str, Any]) -> bool:
    """True = no scan in this round of the decode RUN: with what its tick has done so far -- the switch, the commit of one -- the scan, by its measured time, goes beyond the round's
    share (:func:`run_ms`). Never twice in a row."""
    t0 = bx.drv.__dict__.get("_run_t0")
    if t0 is None or bx.__dict__.get("_run_put", False):
        bx._run_put = False
        return False
    if (time.perf_counter() - float(t0)) + float(bx.__dict__.get("_run_scan_s", 0.0)) <= run_ms() / 1e3:
        return False
    bx._run_put = bx._xchg_more = True
    STATS["round_defers"] = STATS.get("round_defers", 0) + 1
    return True


def note_run(bx: Any, STATS: Dict[str, Any], t0: float) -> None:
    """What one round of the RUN took on the server's thread (the cascade's whole tick)."""
    ms = (time.perf_counter() - t0) * 1e3
    STATS["run_n"] = int(STATS.get("run_n", 0)) + 1
    STATS["run_ms_sum"] = float(STATS.get("run_ms_sum", 0.0)) + ms
    STATS["run_ms_max"] = max(float(STATS.get("run_ms_max", 0.0)), ms)
    STATS["run_over"] = int(STATS.get("run_over", 0)) + int(ms > run_ms())


def many(bx: Any, STATS: Dict[str, Any], flight: Any, load: Any, *, T: np.ndarray, SL: np.ndarray, tiers: Sequence[int], order: Sequence[int], pks: Dict[int, Any],
         sp: Dict[Tuple[int, int], Tuple[int, int]], est: np.ndarray, used: np.ndarray, wait: np.ndarray, short: np.ndarray, act: np.ndarray, movable: np.ndarray, card_of: Dict[int, int], skip_cat: Any,
         res: Dict[Tuple[int, int], Any], t_end: Optional[float]) -> Tuple[np.ndarray, int, bool]:
    """nemochonk-1223 (Qwen: five cards, the rounds in the C++ RUN): the scan's plain exchanges, every layer at once, in front of the loop of ``exchange_now`` -- the same verdicts
    (``pks``), the same order of the cards (the fastest first, one exchange a layer and scan), the same free rows (``sp``, the driver's own rule). On its way down the cards a layer passes
    the ones that have nothing to exchange, whose record is still being read or whose slower card has no row for the victim, as in the loop; at the first card with anything else to do --
    without its buffer row, with free places, without the rule -- it is the loop's, untouched.
    5090 <-> 3080 = one batch, card to card; an end on a V100 = one flight a layer, card to card as well where both experts have a way (:func:`_straight`), else its records leased, posted and held a ring and a
    lane at a time (:func:`_from_rings`).
    -> (layers that are done with, exchanges launched, more to do at the next boundary)."""
    L = int(T.shape[0])
    open_, left = act.copy(), np.zeros(L, np.bool_)
    full = (est > 0) & (est <= BS.BUFFER_ROWS)
    pend = bool(bx.__dict__.get("_ring_pending"))
    rows: List[Tuple[int, ...]] = []

    def cell(l: int, t: int) -> Tuple[int, int]:
        """(first free row, free rows) of card ``t`` in layer ``l`` by the driver's rule -- asked itself where the native call has no answer (its library is still being built)."""
        got = sp.get((l, t))
        if got is None:
            free = bx._spare_rows(l, t, T, SL, res, keep_buffer=False)
            got = (int(free[0]) if free else -1, len(free))
        return got

    for u in order:
        if not open_.any():
            break
        pk, tu = pks.get(u), int(tiers[u])
        if pk is None:                                       # (the slowest card, or one without the rule)
            theirs = open_ & (True if skip_cat is None else np.asarray(skip_cat[:, u]) == 0)
            left |= theirs
            open_ &= ~theirs
            continue
        ok = np.asarray(pk.ok, bool)[:L]
        other = open_ & (short[:, u] | (~full[:, u] & ~wait[:, u] & ((est[:, u] > 0) | (used[:, u] > 0) | (tu == HOST))))
        left |= other
        open_ &= ~other
        held = open_ & full[:, u] & ~ok
        if held.any():                                       # counted as the loop counts what it passes
            hc = np.asarray(pk.has_c, bool)[:L]
            for k, v in ((("promo_held", held & hc), ("promo_unadmitted", held & ~hc)) if tu == HOST else (("promo_held_partner", held),)):
                STATS[k] = STATS.get(k, 0) + int(v.sum())
        for l in np.flatnonzero(open_ & full[:, u] & ok).tolist():
            hot, cold = int(pk.hot[l]), int(pk.cold[l])
            s = card_of.get(int(T[l, hot]), -1)
            a, b = cell(l, tu), cell(l, int(tiers[s])) if s >= 0 else (-1, 0)
            if s < 0 or not 0 < a[1] <= BS.BUFFER_ROWS or not (movable[l, hot] and movable[l, cold]):
                left[l], open_[l] = True, False              # the rule and the estimate do not agree on this cell: the loop asks in full
            elif b[1] < 1:
                STATS["xchg_no_buffer"] = STATS.get("xchg_no_buffer", 0) + 1
                bx._no_buffer_at(l, int(tiers[s]))
            elif pend and bx._pending([(l, hot), (l, cold)]):
                STATS["xchg_ring_pending_skips"] = STATS.get("xchg_ring_pending_skips", 0) + 1
            else:
                rows.append((l, hot, int(tiers[s]), int(SL[l, hot]), tu, int(a[0]), cold, int(SL[l, cold]), int(b[0])))
                open_[l] = False
    done = act & ~left
    if not rows:
        return done, 0, False
    g = np.array(rows, np.int64)                             # (layer, up: expert, from card, from row, to card, to row; down: expert, from row, to row)
    ctx = bx._p2p_ctx()
    if bx.v100 is None:
        bx.v100 = {int(t) for t in type(bx.drv).lend_chain(bx.drv).v100}
    v100 = [int(t) for t in bx.v100]
    seat = _seats(bx, int(max(tiers)) + 1)
    direct = np.zeros(g.shape[0], np.bool_)
    if ctx is not None:
        near = [int(t) for t in tiers if int(t) != HOST and int(t) not in v100 and seat[int(t)] >= 0 and ctx[0].has_seat(int(seat[int(t)]))]
        direct = (g[:, 4] == HOST) & np.isin(g[:, 2], near)
    launched, more = 0, False
    d = g[direct]
    if d.shape[0]:
        launched += pairs(bx, STATS, flight, load, d, ctx, seat, res)
    r = g[~direct]
    if r.shape[0] and ctx is not None:
        r, k, more = _straight(bx, STATS, r, ctx, tiers, card_of, res, t_end)
        launched += k
    if r.shape[0]:
        mine = (np.isin(r[:, 2], v100) | np.isin(r[:, 4], v100)) & np.isin(r[:, 2], [t for t in np.unique(r[:, [2, 4]]).tolist() if bx.dst_refused(int(t)) is None])
        done[r[~mine, 0]] = False                            # (5090 <-> 3080 without its direct lane, a card without a ring: the loop names it)
        r = r[mine]
    if r.shape[0]:
        k, more_ = _from_rings(bx, STATS, flight, load, r, seat, res, t_end)
        launched, more = launched + k, more or more_
    return done, launched, more


def pairs(bx: Any, STATS: Dict[str, Any], flight: Any, load: Any, d: np.ndarray, ctx: Any, seat: np.ndarray, res: Dict[Tuple[int, int], Any]) -> int:
    """The exchanges ``d`` (:func:`many`'s rows) between the 5090 and the 3080s, card to card, as one batch. -> how many."""
    n = int(d.shape[0])
    m = np.empty((2 * n, 6), np.int64)
    m[:n] = d[:, :6]
    m[n:, 0], m[n:, 1], m[n:, 2], m[n:, 3], m[n:, 4], m[n:, 5] = d[:, 0], d[:, 6], d[:, 4], d[:, 7], d[:, 2], d[:, 8]
    _reserve(res, _fly(bx, STATS, flight, load, ctx, seat, m, d[:, 0]))
    return n


def _straight(bx: Any, STATS: Dict[str, Any], r: np.ndarray, ctx: Any, tiers: Sequence[int], card_of: Dict[int, int], res: Dict[Tuple[int, int], Any], t_end: Optional[float]) -> Tuple[np.ndarray, int, bool]:
    """Of the exchanges ``r`` (:func:`many`'s rows) those whose two experts both go from card to card without the host's RAM (``BufSwapHost.straight``): launched one by one, no record is read or waited for. What has no
    place, no room on a lane or no time now goes at the next boundary -- never over the RAM instead. -> (the others, how many went out, more at the next boundary)."""
    seat_of, cr = getattr(bx.drv, "seat_of_tier", None) or {}, np.asarray(bx.drv.executor.tables.cpu_row)
    ways = {(a, b): bx.straight(a, b, seat_of, ctx[0]) and bx.straight(b, a, seat_of, ctx[0]) for a, b in {(int(x), int(y)) for x, y in r[:, [2, 4]].tolist()}}
    rest, n, more = [], 0, False
    full: Set[int] = set()                                   # V100s without a place left: whoever goes there goes at the next boundary, nobody else is asked for them in this scan
    for i, (l, hot, a, sr, b, dr, cold, cr_, sd) in enumerate(r.tolist()):
        if not ways[(a, b)]:
            rest.append(i)
            continue
        if n and t_end is not None and time.perf_counter() > t_end or bx._round_over(n):
            more = True
            continue
        if a in full or b in full:
            more = True
            continue
        f = bx._launch(BS.Group(layer=l, moves=[BS.Move(l, hot, card_of[a], sr, card_of[b], dr), BS.Move(l, cold, card_of[b], cr_, card_of[a], sd)]), list(tiers), cr)
        if f is None:
            more = True
            if bx._launch_miss == "place":
                full.update(t for t in (a, b) if seat_of.get(t) == bx._place_full)
            continue
        f.xchg = True
        bx.flights.append(f)
        _reserve(res, f)
        n += 1
    for k_, v_ in (("promo_launched", n), ("xchg_launched", n), ("groups", n), ("card_groups", n)):
        STATS[k_] = STATS.get(k_, 0) + v_
    return r[rest], n, more


def _seats(bx: Any, n: int) -> np.ndarray:
    out = np.full(max(n, 4), -1, np.int64)
    for t, s in (getattr(bx.drv, "seat_of_tier", None) or {}).items():
        if 0 <= int(t) < out.size:
            out[int(t)] = int(s)
    return out


def _reserve(res: Dict[Tuple[int, int], Any], f: Any) -> None:
    for t, l, r in f.rows:
        res.setdefault((int(t), int(l)), set()).add(int(r))


def _ready(store: Any, keys: List[Tuple[int, int]]) -> List[bool]:
    """Which records lie in the ring now; the others' reads are started (all of them in one call)."""
    fn = getattr(store, "ready_or_prefetch", None)
    if fn is None or fn(keys):
        return [True] * len(keys)
    look = getattr(store, "in_ring", None)
    return [bool(look([k])) if look is not None else bool(fn([k])) for k in keys]


def _from_rings(bx: Any, STATS: Dict[str, Any], flight: Any, load: Any, g: np.ndarray, seat: np.ndarray, res: Dict[Tuple[int, int], Any],
                t_end: Optional[float]) -> Tuple[int, bool]:
    """The exchanges ``g`` (:func:`many`'s rows) with an end on a V100: both experts from the rings, as ``BufSwapHost._launch`` does it a group at a time -- every record of a group in its
    ring or the group waits for the reads' ends, no row a switch vacated before its card acked, room on every lane; then lease, post, hold, a ring and a lane at a time. The 5090's own
    landings (a V100's expert onto it) are copies issued on this thread: as many as fit before ``t_end`` by their measured time, one in any case. -> (how many went out, more at the next
    boundary)."""
    n = int(g.shape[0])
    G = np.concatenate([g[:, [0, 1, 4, 5]], np.stack([g[:, 0], g[:, 6], g[:, 2], g[:, 8]], 1)])                # [2n, 4] (layer, expert, to card, to row): the n that go up, then the n that go down
    at = np.tile(np.arange(n), 2)
    out, more = np.ones(n, np.bool_), False
    up_host = G[:, 2] == HOST
    gone = getattr(bx.drv, "vacated_unsettled", None)
    if gone is not None and bx.drv.__dict__.get("_vacated") is not None:
        k = [i for i, (l, _e, t, r) in zip(at.tolist(), G.tolist()) if t != HOST and out[i] and gone(t, l, r)]
        if k:
            out[k], more = False, True
            STATS["launch_vacated_waits"] = STATS.get("launch_vacated_waits", 0) + len(set(k))
    still = getattr(getattr(bx.drv, "control", None), "late_experts_open", None)
    if still is not None:                                    # nemochonk-422b-1223: .. and no expert whose last record a V100 has not applied yet: his load would overtake it (HostControl.late_experts_open)
        for t in np.unique(G[~up_host, 2]).tolist():
            k = np.flatnonzero(~up_host & (G[:, 2] == t))
            k = k[still(int(seat[t]), G[k, 0], G[k, 1])]
            if k.size:
                out[at[k]], more = False, True
                STATS["launch_late_card_waits"] = STATS.get("launch_late_card_waits", 0) + int(k.size)
    ring = {int(t): int(bx.ring_for(int(t))) for t in np.unique(G[:, 2])}
    rid = np.array([ring[t] for t in G[:, 2].tolist()], np.int64)
    if bx.ring_wait:
        t0 = time.perf_counter()
        late: Dict[int, List[Tuple[int, int]]] = {}
        for q in sorted(set(ring.values()) - {LN.RING_CKPT}):
            k = np.flatnonzero(out[at] & (rid == q))
            if k.size:
                ks = list(map(tuple, G[k, :2].tolist()))
                no = [j for j, here in enumerate(_ready(bx.rings.get(q), ks)) if not here]
                if no:
                    late[q] = [ks[j] for j in no]
                    out[at[k[no]]] = False                   # (every ring is asked: the reads of both halves start in the same pass)
        STATS["xchg_ready_ms_sum"] = round(float(STATS.get("xchg_ready_ms_sum", 0.0)) + (time.perf_counter() - t0) * 1e3, 3)
        if late:
            STATS["ring_waits"] = STATS.get("ring_waits", 0) + sum(map(len, late.values()))
            bx._ring_wait_on(late)
            more = True
    mine = np.flatnonzero(out & up_host[:n])
    if t_end is not None and mine.size > 1:
        fit = max(1, int((t_end - time.perf_counter()) / max(1e-5, float(bx.__dict__.get("_land_s", 3e-4)))))
        if mine.size > fit:                                  # (the next scan goes on behind the last layer that had its turn: none waits for good)
            mine = mine[np.argsort((g[mine, 0] - int(bx.__dict__.get("_land_l0", 0))) % 4096)]
            bx._land_l0 = int(g[mine[fit - 1], 0]) + 1
            out[mine[fit:]], more = False, True
            STATS["land_defers"] = STATS.get("land_defers", 0) + int(mine.size) - fit
    lane = np.where(up_host, -1, seat[G[:, 2]])
    room = {int(s): int(bx.board.free_slots(int(s))) for s in np.unique(lane[out[at]]).tolist() if s >= 0}
    for i in np.flatnonzero(out).tolist():                   # a lane too full for one more pair: the group goes at the next boundary
        need = [int(s) for s in (lane[i], lane[i + n]) if s >= 0]
        if any(room[s] < need.count(s) for s in need):
            out[i], more = False, True
            STATS["board_full"] = STATS.get("board_full", 0) + 1
        else:
            for s in need:
                room[s] -= 1
    # the leases, a ring in one call; a record nobody can read keeps its group here, and what the other half leased goes back
    where = np.zeros((2 * n, 2), np.int64)
    leased, held = np.zeros(2 * n, np.bool_), np.zeros(2 * n, np.bool_)
    fl: Dict[int, Any] = {}
    try:
        ship = ~up_host & (rid != LN.RING_CKPT)
        t0 = time.perf_counter()
        for q in np.unique(rid[ship & out[at]]).tolist():
            k = np.flatnonzero(ship & out[at] & (rid == q))
            store = bx.rings.get(int(q))
            got = store.lease(list(map(tuple, G[k, :2].tolist()))) if store is not None else [None] * k.size
            for j, x in zip(k.tolist(), got):
                if x is not None:
                    where[j], leased[j] = (int(x[0]), int(x[1])), True
        STATS["peer_lease_ms_sum"] = round(float(STATS.get("peer_lease_ms_sum", 0.0)) + (time.perf_counter() - t0) * 1e3, 3)
        miss = ship & out[at] & ~leased
        if miss.any():
            STATS["lease_miss"] = STATS.get("lease_miss", 0) + int(miss.sum())
            out[at[miss]] = False
            for j in np.flatnonzero(leased & ~out[at]).tolist():
                bx.rings[int(rid[j])].release_now(int(G[j, 0]), int(G[j, 1]))
        now = time.monotonic()
        for i in np.flatnonzero(out).tolist():
            l, hot, st, sr, dt, dr, cold, cr, sd = (int(x) for x in g[i])
            f = fl[i] = flight(gid=bx.next_gid, moves=[(l, hot, st, sr, dt, dr), (l, cold, dt, cr, st, sd)], t0=now)
            bx.next_gid += 1
            f.xchg = True
            f.rows = [(dt, l, dr), (st, l, sd)]
        t0 = time.perf_counter()
        for s in np.unique(lane[out[at] & (lane >= 0)]).tolist():
            k = np.flatnonzero(out[at] & (lane == s))
            c = np.zeros((k.size, 7), np.int64)
            c[:, 0], c[:, 1], c[:, 2], c[:, 3], c[:, 4:6] = G[k, 0], G[k, 1], G[k, 3], rid[k], where[k]
            c[:, 6] = [fl[i].gid for i in at[k].tolist()]
            first = bx.board.post_rows(int(s), c)
            for j, (i, l, e, q) in enumerate(zip(at[k].tolist(), G[k, 0].tolist(), G[k, 1].tolist(), rid[k].tolist())):
                fl[i].loads.append(load("peer", seat=int(s), seq=first + j, ring_id=int(q), key=(l, e)))
                if q != LN.RING_CKPT:
                    bx.rings[int(q)].hold(l, e, LN.RemoteHold(bx.board, int(s), first + j))
                    held[k[j]] = True
                else:
                    STATS["loads_ckpt"] = int(STATS.get("loads_ckpt", 0)) + 1
            STATS["loads_peer"] = STATS.get("loads_peer", 0) + int(k.size)
        STATS["xchg_post_ms_sum"] = round(float(STATS.get("xchg_post_ms_sum", 0.0)) + (time.perf_counter() - t0) * 1e3, 3)
        for i, f in fl.items():
            if up_host[i]:                                       # a V100's expert onto the 5090: this card's own landing from the ring
                t0 = time.perf_counter()
                f.loads.append(load("host", event=bx.host_land(int(G[i, 0]), int(G[i, 1]), int(G[i, 3])), key=(int(G[i, 0]), int(G[i, 1]))))
                ms = (time.perf_counter() - t0) * 1e3
                bx._land_s = 0.9 * float(bx.__dict__.get("_land_s", ms / 1e3)) + 0.1 * ms / 1e3
                STATS["host_land_ms_sum"] = round(float(STATS.get("host_land_ms_sum", 0.0)) + ms, 3)
                STATS["host_land_ms_max"] = round(max(float(STATS.get("host_land_ms_max", 0.0)), ms), 3)
                STATS["loads_host"] = STATS.get("loads_host", 0) + 1
            bx.flights.append(f)
            _reserve(res, f)
    except BaseException as exc:
        # half way: no slot of a ring stays leased for nobody, and a row a card may already be writing into stays reserved until it answered -- its group never switches
        if isinstance(exc, LN.NotThrough):                       # (the 5090's own copies, and nobody can say when they end: neither does the group)
            f.loads.append(load("host", event=LN.Never(exc), key=(int(G[i, 0]), int(G[i, 1]))))
        for j in np.flatnonzero(leased & ~held).tolist():
            bx.rings[int(rid[j])].release_now(int(G[j, 0]), int(G[j, 1]))
        for f in fl.values():
            if f.loads and all(f is not x for x in bx.flights):
                f.moves = []
                bx.flights.append(f)
        raise
    for k_, v_ in (("promo_launched", len(fl)), ("xchg_launched", len(fl)), ("groups", len(fl)), ("ring_groups", len(fl))):
        STATS[k_] = STATS.get(k_, 0) + v_
    for i in fl:
        for a, b in ((g[i, 2], g[i, 4]), (g[i, 4], g[i, 2])):
            bx._over_ram(int(a), int(b), getattr(bx.drv, "seat_of_tier", None) or {})
    return len(fl), more
