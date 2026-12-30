# SPDX-License-Identifier: Apache-2.0
"""qwen-1223 FORMHP-AHEAD-COPY (pd-v100).

WHY (no experts on the CPU in the decode). When the 5090 gives rows away at once -- eight sessions begin together, a prompt lends a room whose return cannot be paid in one piece -- its coldest
experts stand on the CPU tier until ``cpu_first_now`` has fetched them onto a partner card. Nearly every free place is on the V100 behind two PCIe lanes: start 13, 23.12., 1 008 experts in
0.6 s, four seconds until the last had a home; 25 of 295 decode windows counted lookups on the CPU. Waiting for them costs 1.2 - 4 s a burst, computing on 0.2 - 0.5 s, a copy that is there nothing.

WHAT. Per layer the 5090's coldest experts -- the order its next grow takes them in -- are loaded into free rows of a partner card, a few at a time, WITHOUT a switch: the exchange's own load
(``BufSwapHost._launch``) up to its DONE, the row booked on the card as a ready copy of the expert (``formhp_bufswap_peer.shadow_book``), the tables untouched. When such an expert loses its row on the
5090, its switch goes out with the next boundary, no byte moves (:func:`use`); a seat that waits for rows (FORMHP-MOVE-FIRST) takes the copies as well (:func:`take`).

A COPY IS NO HOME. The row stays free for everybody: the exchange, ``cpu_first_now`` and move-first see it as free and are handed the free rows from the other end first. Whoever takes the row, or
loads the expert elsewhere on that card, ends the copy at that moment -- the card gives it back itself (``V100BufferLoader._drop_orphans``), this book forgets it before the next switch can name it
(:func:`settle`, and :func:`use` looks at the tables once more). Only while a copy is still being written does its row count as taken and its expert as busy (:func:`under_way`, read by ``reserved`` and ``busy``).
An expert without a copy goes the way it went before, and is counted (``missed``).

WHEN. In an idle server up to LANE_QUIET loads at once, beside a prompt LANE_PROMPT, beside a decode one: 2.6 MiB are 1.5 ms of the two lanes. Nothing is copied while a CPU expert waits for a home or
a seat for rows: they go first.

THE CARD'S SIDE. The give itself is a record for every card (5090 -> CPU), and the V100's commit hook gave back whatever it held of an expert a record named for another card: the copy would have been gone
at the very moment it is for, its book still saying it was there. ``OneCatCommitHooks.pre_commit`` leaves a booked copy alone now, and refuses a book entry whose bytes it does not hold.

``FLLIPER_FORMHP_AHEAD_COPY`` = 1 (default) | 0 (nothing is copied ahead or used; also in the runtime switch file), ``.._ROWS`` = at most so many copies a layer and card (0 = every free row but
SPARE). Line FORMHP-AHEAD-COPY every SAY_S while something happens.

Fremdprojekte: Basalt keeps no second copy of an expert on a slower card (src/moe/expert_tier.cpp evicts through a staging slot); llama.cpp, KTransformers and vLLM move whole layers or experts to the
host and back. The nearest is this tree's own old cascade, whose "shadow" fills (formhp_shadow.py) booked a copy on a card before the tables named it -- the card's side of it is what is used here."""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST
from flliper.srt.layers.moe import formhp_buffer_swap as BS

logger = logging.getLogger(__name__)

MARK, ENV, ROWS_ENV = "FORMHP-AHEAD-COPY", "FLLIPER_FORMHP_AHEAD_COPY", "FLLIPER_FORMHP_AHEAD_COPY_ROWS"
#: loads on their way at once: beside a decode / beside a prompt (the far card sits out, the host's memory is busy) / in an idle server
LANE_DECODE, LANE_PROMPT, LANE_QUIET = 1, 4, 8
#: records a boundary asks its ring for ahead of their load (they are read in the background, the load goes out when its record is there)
READS_DECODE = 3
#: free rows a layer and card that no copy is put into, on top of the card's buffer row: what the exchange and ``cpu_first_now`` take first
SPARE = 2
SAY_S = 30.0


#: the 5090's coldest are looked up again after this long (the heat itself moves with every round)
HEAT_S = 0.5


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


class Book:
    """The copies that are there (``held``: (layer, expert) -> (tier, row); ``at``: (tier, layer, row) -> (layer, expert)) and those being written (``loading``: the exchange's own flights, one expert
    each)."""

    def __init__(self) -> None:
        self.held: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self.at: Dict[Tuple[int, int, int], Tuple[int, int]] = {}
        self.rows: Dict[int, np.ndarray] = {}     # a card -> [layer, row] is there a copy: the tables are held against it at every boundary
        self.gen: Any = None                      # the tables' generation at the last such look
        self.loading: List[Any] = []
        self.layer = 0                            # the layer whose copies are looked after next
        self.idle = 0                             # layers in a row that had nothing to do: a whole turn = nothing to do anywhere
        self.look = -1e18                         # when the turn before began
        self.heat: Optional[np.ndarray] = None
        self.heat_t = -1e18
        self.seen: Optional[np.ndarray] = None    # [layer, expert]: on the CPU tier without a copy and counted already
        self.n = {"made": 0, "used": 0, "missed": 0, "gone": 0, "failed": 0}
        self.ms = 0.0
        self.t_say, self.said = time.monotonic(), dict(self.n)

    def put(self, l: int, e: int, tier: int, row: int) -> None:
        self.drop(l, e)
        self.forget(tier, l, row)
        self.held[(l, e)] = (tier, row)
        self.at[(tier, l, row)] = (l, e)
        m = self.rows.get(tier)
        if m is None or l >= m.shape[0] or row >= m.shape[1]:
            n = np.zeros((max(l + 1, 64, 0 if m is None else m.shape[0]), max(row + 1, 256, 0 if m is None else m.shape[1])), bool)
            if m is not None:
                n[:m.shape[0], :m.shape[1]] = m
            m = self.rows[tier] = n
        m[l, row] = True
        self.gen = None

    def drop(self, l: int, e: int) -> Optional[Tuple[int, int]]:
        w = self.held.pop((l, e), None)
        if w is not None:
            self.at.pop((w[0], l, w[1]), None)
            self.rows[w[0]][l, w[1]] = False
        return w

    def forget(self, tier: int, l: int, row: int) -> bool:
        """That row is somebody's now."""
        k = self.at.pop((tier, l, row), None)
        if k is None:
            return False
        self.held.pop(k, None)
        self.rows[tier][l, row] = False
        return True

    def clear(self) -> None:
        self.held.clear()
        self.at.clear()
        self.rows.clear()
        self.seen = None
        self.idle = 0


def book(bx: Any) -> Optional[Book]:
    """The executor's book, made at the first question. None = the switch is off."""
    if not on():
        return None
    b = bx.__dict__.get("_ahead")
    if b is None:
        b = bx._ahead = Book()
    return b


def card(bx: Any) -> Optional[int]:
    """The one card the copies go to: the V100 at the end of the partner chain (the one behind two lanes, where nearly every free place is). By what the card is, never by where a row happens to be free:
    in the warm-up of start 15 (24.12.) the 3080s had free rows, took copies, and refused the switch to them. A 3080 may come in once a run has shown its own way (the 5090 writes its row
    itself, the card books it: :func:`settle`)."""
    v = bx.v100 if bx.v100 is not None else set(int(t) for t in type(bx.drv).lend_chain(bx.drv).v100)
    p = bx._partner_tiers()
    return p[-1] if p and p[-1] in v else None


def cards(bx: Any) -> Tuple[int, ...]:
    c = card(bx)
    return () if c is None else (c,)


def under_way(bx: Any) -> Sequence[Any]:
    """The loads whose bytes are still being written (``BufSwapHost.reserved`` / ``busy``): their rows are nobody else's until the card has answered."""
    b = bx.__dict__.get("_ahead")
    return b.loading if b is not None else ()


def _at_5090(ld: Any) -> bool:
    ev = ld.event if ld.kind == "host" else None
    return ev is not None and (ev.at_5090() if hasattr(ev, "at_5090") else not ev.query())


def reading(bx: Any) -> List[Any]:
    """v100-direkt-qwen-1228: the copies that are read out of a row of the 5090 at this moment (card to card, formhp_card_station; before, a copy ahead came out of the host's RAM). The K/V plans around their experts
    (``CascadeSwapDriver.kv_protect``), as around those of every group."""
    return [f for f in under_way(bx) if f.p2p_down and any(_at_5090(ld) for ld in f.loads)]


def leave_rows(bx: Any) -> None:
    """The K/V takes rows without asking: such a copy has been read when this returns, and goes on -- it is what these copies are for."""
    for f in reading(bx):
        for ld in f.loads:
            if ld.kind == "host" and ld.event is not None:
                getattr(ld.event, "leave_5090", ld.event.synchronize)()


def _tables(bx: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = bx.drv.executor.tables
    return np.asarray(t.tier_of), np.asarray(t.slot_of), np.asarray(t.cpu_row)


def _free(bx: Any, T: np.ndarray, SL: np.ndarray, res: Dict[Tuple[int, int], Set[int]], memo: Dict[Tuple[int, int], Set[int]], tier: int, l: int, row: int) -> bool:
    """Is that row still nobody's -- by the driver's own rule: no home, no load on its way into it, inside the card's rows of today, not lent and not in quarantine."""
    k = (int(tier), int(l))
    if k not in memo:
        memo[k] = set(bx._spare_rows(int(l), int(tier), T, SL, res, keep_buffer=False)) - set(int(r) for r in res.get(k, ()))
    return int(row) in memo[k]


def settle(bx: Any, hold: bool = False) -> None:
    """The loads the cards have answered become copies; a copy whose row a load of the exchange was given, or whose expert is on its way to that card by another load, is one no more. Asked in front of
    everything a boundary does AND behind everything that launches (the end of the tick, of ``after_launch``) and in front of what throws groups away between two boundaries (``yield_host``:
    the K/V drops an exchange with its row on a 3080 the 5090 has written already; neither the flight nor the 3080's own book would ever say so, and the copy's expert would compute with
    somebody else's weights): no load is ever launched and gone without having been seen here. Each group is looked at once. ``hold`` = somebody else owns the cards' free rows (a PF2b place swap, a
    partner's room, the switch-over probe): every copy is forgotten. So is it with the switch off."""
    b = bx.__dict__.get("_ahead")
    if b is None:
        return
    if b.loading:
        left = []
        for f in b.loading:
            st = bx._state(f)
            if st == "ready" and f.p2p_book:                                                 # the 5090 wrote a 3080's row itself: the card books it first, no copy before its answer
                bx.post_books([f])
                left.append(f)
            elif st == "wait":
                left.append(f)
            elif st == "ready" and f.moves:
                m = f.moves[0]
                b.put(int(m[0]), int(m[1]), int(m[4]), int(m[5]))
                b.n["made"] += 1
                if hasattr(bx, "_way_good"):                                                 # (it has arrived like any other: nothing on the account of its way any more)
                    bx._way_good(f)
            else:
                b.n["failed"] += 1
        b.loading = left
    if hold or not on():
        b.clear()
        return
    for f in BS.booked(bx):
        if f.__dict__.get("_ahead_seen") is not b:
            f._ahead_seen = b
            _taken(b, f.rows, f.moves)
    if b.held:
        _homes(bx, b)


def _homes(bx: Any, b: Book) -> None:
    """A row that is an expert's home now is no copy's, whoever put him there and wherever he goes next: his bytes are in it. A home stands in the tables for boundaries, so it is seen here; at the
    switch the row may long be free again and hold somebody else (found by the long random life of the rig: a writer no flight speaks for)."""
    tb = bx.drv.executor.tables
    gen = (getattr(tb, "gen", None), id(tb.tier_of))
    if gen[0] is not None and gen == b.gen:
        return
    b.gen = gen
    T, SL = np.asarray(tb.tier_of), np.asarray(tb.slot_of)
    for t, m in b.rows.items():
        ls, es = np.nonzero(T == t)
        rs = SL[ls, es]
        ok = (rs >= 0) & (rs < m.shape[1]) & (ls < m.shape[0])
        hit = np.flatnonzero(ok)[m[ls[ok], rs[ok]]]
        for i in hit.tolist():
            b.n["gone"] += int(b.forget(int(t), int(ls[i]), int(rs[i])))


def _taken(b: Book, rows: Sequence[Any], moves: Sequence[Any]) -> None:
    for t, l, r in rows:
        b.n["gone"] += int(b.forget(int(t), int(l), int(r)))
    for m in moves:
        w = b.held.get((int(m[0]), int(m[1])))
        if w is not None and w[0] == int(m[4]):
            b.drop(int(m[0]), int(m[1]))
            b.n["gone"] += 1


def foreign(bx: Any, moves: Sequence[Any]) -> None:
    """A job of the old cascade begins (``CascadeSwapDriver._launch``; a partner's room, its own fills): it takes its rows from the same free ones and is no group of this executor."""
    b = bx.__dict__.get("_ahead") if bx is not None else None
    if b is not None and b.held:
        _taken(b, [(m[4], m[0], m[5]) for m in moves if int(m[4]) != TIER_CPU], moves)


def _flight(bx: Any, moves: List[Tuple[int, int, int, int, int, int]]) -> Any:
    """A group whose bytes are in place already: ready at the next look, its rows booked until the switch is through."""
    from flliper.srt.layers.moe.formhp_bufswap_exec import _Flight

    f = _Flight(gid=bx.next_gid, moves=moves, t0=time.monotonic(), rows=[(int(m[4]), int(m[0]), int(m[5])) for m in moves])
    bx.next_gid += 1
    return f


def use(bx: Any) -> int:
    """At a boundary, behind :func:`settle` and in front of the switch: every expert on the CPU tier that has a copy goes to it. In a prompt's chain the victims its hand-back copies back in one piece
    stay for it, as ``cpu_first_now`` leaves them; beside a decode nobody waits on the CPU. -> experts whose switch needs no copy"""
    b = book(bx)
    if b is None:
        return 0
    T, SL, cr = _tables(bx)
    on_cpu = T == TIER_CPU
    if not on_cpu.any():
        b.seen = None
        return 0
    # only who has a copy or is new here is looked at: a model keeps thousands of experts on the CPU tier for good, and this runs at every boundary
    if b.seen is None or b.seen.shape != on_cpu.shape:
        b.seen = np.zeros(on_cpu.shape, bool)
    if not b.held:                                                                           # (nobody has a copy, as with a model whose cards exchange with the RAM: whoever is new here goes without)
        b.n["missed"] += int(np.count_nonzero(on_cpu & ~b.seen))
        b.seen = on_cpu
        return 0
    keep = bx._victims_that_return(T, _heat(bx, b, T.shape)) if bx._in_prefill() else {}
    busy, res, memo = bx.busy(), bx.reserved(), {}
    moves: Dict[int, List[Tuple[int, int, int, int, int, int]]] = {}
    b.seen &= on_cpu
    ask = on_cpu & ~b.seen
    for l, e in b.held:
        if on_cpu[l, e]:
            ask[l, e] = True
    for l, e in zip(*(x.tolist() for x in np.nonzero(ask))):
        if e in keep.get(l, ()) or e in busy.get(l, ()):
            continue
        w = b.drop(l, e)
        if w is not None and not _free(bx, T, SL, res, memo, w[0], l, w[1]):
            b.n["gone"] += 1
            w = None
        if w is None:
            if not b.seen[l, e]:
                b.n["missed"] += 1
                b.seen[l, e] = True
            continue
        moves.setdefault(l, []).append((l, e, TIER_CPU, int(cr[l, e]), w[0], w[1]))
    for ms in moves.values():                                                                # a group a layer: one row that turns out taken at the switch costs its layer, not all
        bx.flights.append(_flight(bx, ms))
    n = sum(len(ms) for ms in moves.values())
    b.n["used"] += n
    b.idle = 0 if n else b.idle
    return n


def take(bx: Any, l: int, e: int, src_row: int, T: np.ndarray, SL: np.ndarray, res: Dict[Tuple[int, int], Set[int]]) -> Optional[Any]:
    """An expert of the 5090 that is to leave its row now (FORMHP-MOVE-FIRST): its group with the copy that is there, None = there is none. The caller puts it under way."""
    b = book(bx)
    w = b.drop(int(l), int(e)) if b is not None else None
    if w is None:
        return None
    if not _free(bx, T, SL, res, {}, w[0], int(l), w[1]):
        b.n["gone"] += 1
        return None
    b.n["used"] += 1
    b.idle = 0
    return _flight(bx, [(int(l), int(e), TIER_HOST, int(src_row), w[0], w[1])])


def _heat(bx: Any, b: Book, shape: Tuple[int, int]) -> np.ndarray:
    """What the 5090's next grow calls cold (``CascadeExecutor.victim_heat``, the order of ``HostKvElastic._victims_for``), else what the exchange sees."""
    now = time.monotonic()
    if b.heat is not None and now - b.heat_t < HEAT_S and b.heat.shape == tuple(shape):
        return b.heat
    h = None
    try:
        fn = getattr(bx.drv.executor, "victim_heat", None)
        h = np.asarray(fn(), np.float64) if callable(fn) else None
    except Exception:  # noqa: BLE001 -- unreadable: the exchange's
        h = None
    if h is None or h.shape != tuple(shape):
        from flliper.srt.layers.moe import formhp_move_first as MF

        h = MF._heat(bx, shape)
    b.heat, b.heat_t = h, now
    return h


def step(bx: Any) -> int:
    """At a boundary, behind everything that moves experts for somebody: the next copies go out. Beside a decode one layer a round, else as many as the lane takes. -> loads launched"""
    b = book(bx)
    if b is None:
        return 0
    from flliper.srt.layers.moe import formhp_move_first as MF

    _say(b)
    if bx.__dict__.get("pf2b_hold") is not None or MF.standing(bx) is not None or bx.__dict__.get("_cpu_waiting") or getattr(bx, "_prompt_first", bool)():
        return 0
    decode = bool(getattr(bx.drv, "_run_tick", False)) or MF.decodes(bx)
    limit = LANE_DECODE if decode else LANE_PROMPT if bx._in_prefill() else LANE_QUIET
    if len(b.loading) >= limit:
        return 0
    t0, n = time.perf_counter(), 0
    T, SL, cr = _tables(bx)
    L = int(T.shape[0])
    if b.idle >= L:                                                                          # a whole turn had nothing to do: the next one when the heat has moved
        if not decode or time.monotonic() - b.look < 4 * HEAT_S:
            return 0
        b.idle = 0
    for _ in range(1 if decode else L):
        if len(b.loading) >= limit or b.idle >= L:
            break
        l = b.layer = (b.layer + 1) % L
        if l == 0:
            b.look = time.monotonic()
        k, more = _layer(bx, b, l, T, SL, cr, _heat(bx, b, T.shape), limit, max(limit, READS_DECODE))
        n += k
        b.idle = 0 if more else b.idle + 1
    b.ms += (time.perf_counter() - t0) * 1e3
    return n


def _layer(bx: Any, b: Book, l: int, T: np.ndarray, SL: np.ndarray, cr: np.ndarray, heat: np.ndarray, limit: int, ahead: int) -> Tuple[int, bool]:
    """One layer: its coldest experts of the 5090 without a copy into the free rows from the far end; the copy of one that is no longer among them gives its row to a colder one.
    -> (launched, is there more to do here)"""
    partners, seat_of = bx._partner_tiers(), getattr(bx.drv, "seat_of_tier", {}) or {}
    host = np.flatnonzero(T[l] == TIER_HOST)
    if not host.size:
        return 0, False
    try:
        most = int(os.environ.get(ROWS_ENV, "0") or 0)
    except ValueError:
        most = 0
    n, reads, res, busy = 0, 0, bx.reserved(), bx.busy().get(l, ())
    order = [int(host[i]) for i in np.lexsort((host, heat[l][host]))]
    to = cards(bx)
    for ci, tier in enumerate(partners, start=1):
        if tier not in to or seat_of.get(tier) is None or not order:
            continue
        rows = bx._spare_rows(l, tier, T, SL, res)[SPARE:]                                    # (less the card's buffer row at the far end; the first SPARE are the exchange's)
        if most > 0:
            rows = rows[-most:]
        if not rows:
            continue
        want, order = order[:len(rows)], order[len(rows):]
        need = [e for e in want if (l, e) not in b.held and e not in busy]
        if not need:
            continue
        warm = set(want)
        old = [(r, b.at.get((tier, l, r))) for r in reversed(rows)]
        free = [r for r, k in old if k is None] + [r for r, k in old if k is not None and k[1] not in warm]
        for e, r in zip(need, free):
            if len(b.loading) >= limit or reads >= ahead:
                return n, True
            f = bx._launch(BS.Group(layer=l, moves=[BS.Move(l, e, 0, int(SL[l, e]), ci, int(r))], heat=float(heat[l, e])), [TIER_HOST] + partners, cr)
            if f is None:
                if bx._launch_miss not in ("ring", "vacated"):                                # the lane is full, no seat, no record: the next boundary
                    return n, True
                reads += 1                                                                    # its record is being read: this layer comes round again
                continue
            b.forget(tier, l, int(r))                                                         # (an old copy: the card gives it back before it writes the new one)
            b.loading.append(f)
            n += 1
        if reads:
            return n, True
    return n, False


def wants(bx: Any) -> bool:
    """An idle server is asked for its next boundary while there is something to copy."""
    b = bx.__dict__.get("_ahead")
    return b is not None and on() and (bool(b.loading) or b.idle < int(np.shape(bx.drv.executor.tables.tier_of)[0]))


def _say(b: Book) -> None:
    now = time.monotonic()
    if now - b.t_say < SAY_S or b.n == b.said:
        return
    d = {k: b.n[k] - b.said[k] for k in b.n}
    logger.info("%s %d copies of the 5090's coldest experts stand ready on partner cards, %d on their way | since the last line: %d made, %d used (switched without a copy), %d experts reached the CPU without "
                "one, %d copies ended because their row or expert was taken, %d loads failed; %.2f ms on this thread", MARK, len(b.held), len(b.loading), d["made"], d["used"], d["missed"], d["gone"],
                d["failed"], b.ms)
    b.t_say, b.said, b.ms = now, dict(b.n), 0.0
