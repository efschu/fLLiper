# SPDX-License-Identifier: Apache-2.0
"""An exception in the middle of an order of the exchange, at every line of it, and no row ever holds another expert than the one the table says.

WHAT HAPPENED (a played start, 29.12.2026). An order for two experts sent the first one off and broke off at the second. The first one's row stood in the books of those under way, but not in the book of the scan that was
running: the same scan gave the row to somebody else, and a round later the first one's copy came in over him. The table said 40, there lay 38. Nothing in the server would have noticed but the live audit, once in two hours.

Here every line of the exchange that a round goes through raises once, one a round, while the cards' lanes are slow and copies lie on them for several rounds; what the server catches is caught where the server does. Behind
every round each row of every card and of the RAM is read, and every copy that is still to come goes into a row that is booked and in which nobody lives."""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from types import SimpleNamespace as NS

import numpy as np
import pytest
import test_formhp_xchg_plan_1229 as TX
from test_formhp_xchg_plan_1229 import C, H, P1, P2, V1, V2, _clean, _library  # noqa: F401

from flliper.srt import formhp_graph_window as GW
from flliper.srt import formhp_lend_rows as LR
from flliper.srt.layers.moe import formhp_buffer_swap as BS
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_card_station as ST
from flliper.srt.layers.moe import formhp_heat_order as HO
from flliper.srt.layers.moe import formhp_lent_heat as LH
from flliper.srt.layers.moe import formhp_live_audit as LA
from flliper.srt.layers.moe import formhp_promo as PM
from flliper.srt.layers.moe import formhp_ram_refill as RF
from flliper.srt.layers.moe import formhp_xchg_batch as XB
from flliper.srt.layers.moe import formhp_xchg_plan as XP
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=240, suite="base-a-test-cpu")

TR, SEAT = TX.TR, TX.TR.SEAT
TIER = {s: t for t, s in SEAT.items()}
#: (the lanes' board not: a command stands there or it does not, and the lines in front of it and behind it are the caller's)
ORDERS = (BX, XP, XB, HO, LH, RF)
#: what is there for the case that something breaks (an exception in there is a second one), and the minute's line, which nobody catches
SECOND = {"_broke_off", "_nobody_lost", "_look_at", "_cut_off", "broke", "line", "no_buffer_text", "rates_text"}
#: the partner cards' lent rows have a word of their own for a book that could not follow a switch (formhp_partner_lend.note_moves)
SECOND |= {"note_moves", "_changed"}


class Broken(RuntimeError):
    pass


class Lines:
    """Raises :class:`Broken` once at every line of the exchange (``files``) that a round goes through, one a round, the lines in no order."""

    NOW = None                                                               # (who is at it: the world's own look at the books is no part of the round)

    def __init__(self, files, seed):
        self.files, self.rng = {m.__file__ for m in files}, np.random.default_rng(seed)
        self.seen, self.hit, self.at, self.armed, self.breaks, self.p = set(), {}, None, False, False, 1.0

    def mine(self, code):
        return code.co_filename in self.files and not SECOND & set(code.co_qualname.split("."))

    def __call__(self, frame, event, arg):
        return self.line if self.mine(frame.f_code) else None

    def line(self, frame, event, arg):
        if event == "line" and self.armed:
            at = (frame.f_code.co_qualname, frame.f_lineno)
            self.seen.add(at)
            if self.breaks and at not in self.hit and self.rng.random() < self.p:
                self.hit[at], self.at, self.armed = True, at, False
                raise Broken(f"at {at[0]}:{at[1]}")
        return self.line

    def round(self, step, breaks, quiet=0):
        """``step()`` with one line of it broken, or (``breaks`` False) with every line looked at. ``quiet`` = the rounds since the last one broke: the first one that has not had its turn is broken then, however seldom it is seen."""
        self.at, self.armed, self.breaks, self.p = None, True, breaks, min(1.0, 0.02 * 1.25 ** quiet)
        old, Lines.NOW = sys.gettrace(), self
        sys.settrace(self)
        try:
            step()
        finally:
            sys.settrace(old)
            self.armed, Lines.NOW = False, None


class _Slow:
    """Over a played world: the cards look at their lanes now and then, one after the other, so a copy lies there for some rounds; the server's catches where it has them."""

    def slow(self, mp, loaders, seed):
        rng, self.lanes_of = np.random.default_rng(seed), list(loaders)

        def poll():
            for p in loaders:
                if rng.random() < 0.45:
                    p.poll()
        self.peers, self.caught = [NS(poll=poll)], []
        for name in ("after_launch", "late_switch"):                          # (CascadeSwapDriver.after_launch, .late_switch; its tick is the driver's own)
            def guarded(*a, _f=getattr(self.bx, name), _n=name, **k):
                try:
                    return _f(*a, **k)
                except Broken as exc:
                    self.caught.append((_n, str(exc)))
                    return 0
            mp.setattr(self.bx, name, guarded)

    def through(self, rounds=8):
        for _ in range(rounds):
            for p in self.lanes_of:
                p.poll()

    def check(self):
        lines = Lines.NOW
        was = lines is not None and lines.armed
        if lines is not None:
            lines.armed = False
        self._check()
        if lines is not None:
            lines.armed = was

    def _check(self):
        self.failed, BX.STATS["failed_groups"] = self.__dict__.get("failed", 0) + BX.STATS["failed_groups"], 0      # (a batch that was cut in the middle fails, and so do its groups)
        super().check()
        if self.__dict__.get("lanes_of") is None:
            return
        book, b, T, S = self.bx.reserved(), self.board, np.asarray(self.tables.tier_of), np.asarray(self.tables.slot_of)
        ram = {(l, r) for (l, _t), (_e, r, *_x) in self.bx._ram_rf.run.items()}
        for s, t in TIER.items():
            for q in range(max(1, b.head(s) - b.cap + 1), b.next_seq(s)):
                c = b.read(s, q)
                if c is None or b.answered(s, q) or c.ring_id == LN.RING_P2P_OUT:
                    continue
                if c.ring_id == LN.RING_RAM_OUT:
                    row = next(r for r, x in enumerate(self.d.store.cpu[c.layer]) if int(x.gu.data_ptr()) == int(self.flat.data_ptr()) + c.src_off)
                    assert (c.layer, row) in ram, f"seat {s} is to write expert {c.expert} into the RAM row {row} of layer {c.layer}, and nobody has booked it"
                    continue
                assert c.dst_row in book.get((t, c.layer), ()), f"seat {s} is to load expert {c.expert} of layer {c.layer} into its row {c.dst_row}, and nobody has booked it"
                assert not ((T[c.layer] == t) & (S[c.layer] == c.dst_row)).any(), f"seat {s} is to load expert {c.expert} of layer {c.layer} into its row {c.dst_row}, and somebody lives there"


class Crossing(_Slow, TX.Crossing):
    def __init__(self, mp, seed=0):
        super().__init__(mp)
        self.slow(mp, next(x.cell_contents for x in self.peers[0].poll.__closure__ if isinstance(x.cell_contents, list)), seed)


class OverRings(_Slow, TR.World):
    """No way from card to card: every expert comes out of a ring of records."""

    def __init__(self, mp, seed=0):
        super().__init__(mp, TR.KS, TR.E_, np.tile(np.arange(TR.E_, 0, -1, dtype=np.float64), (TR.L_, 1)))
        self.slow(mp, self.peers, seed)


class Lending(_Slow, TX.Lending):
    def __init__(self, mp, seed=0):
        super().__init__(mp)
        self.slow(mp, self.peers, seed)


def _ready(mp, make, how, seed, beside=True):
    mp.setitem(LR._INSTALLED, "lend", None)
    mp.setattr(LR.LendRows, "_book", lambda self: None)
    mp.setenv(XP.ENV, how)
    mp.setenv("FLLIPER_FORMHP_RAM_COPY_THREAD", "0")
    mp.setenv(PM.RULE_ENV, "share")
    mp.setattr(GW, "tick_beside", lambda: beside)
    mp.setattr(LA, "on", lambda: True)
    w, clock = make(mp, seed), TX._Clock()
    mp.setattr(time, "monotonic", clock)
    w.bx.cpu_first_budget_s = w.bx.take_budget_s = 0.0
    w.bx._ram_rf.pool = TX._AtOnce()
    return w, clock


def _lookups(rng, topic):
    R = np.zeros((TR.L_, TR.E_))
    for l in range(TR.L_):
        R[l, rng.choice(topic, 8, replace=False)] = 1.0
        R[l, rng.integers(0, TR.E_, 2)] += 1.0
    return R


TOPICS = (np.arange(24, 44), np.arange(4, 24), np.arange(14, 40))


def any_line(mp, make, how, *, files=ORDERS, must=(), beside=None, seed=3, but=()):
    """A life in which every line of ``files`` that a round goes through has raised once; ``beside(world, round)`` in front of every round. Then the exchange goes on by itself: nothing it was given is lost, the next topic comes
    onto the cards. ``but`` = lines left out. -> (the world, the lines)."""
    mp.setattr(RF.Breaks, "MOST", 10 ** 9)                                   # (no part of the scan rests: every one of its lines has its turn)
    w, clock = _ready(mp, make, how, seed=seed)
    rng, lines, n, quiet = np.random.default_rng(5), Lines(files, 7), 0, 0
    lines.hit.update(dict.fromkeys(but, False))
    while quiet < 90 and n < 12000:
        clock.next()
        if beside is not None:
            beside(w, n)
        R, before = _lookups(rng, TOPICS[n // 40 % 3]), len(lines.hit)
        try:
            lines.round(lambda: w.round(R), breaks=n >= 30 and n % 3 != 0, quiet=quiet)
        except AssertionError as exc:
            raise AssertionError(f"round {n}, the last line that broke {lines.at}, the ones before {list(lines.hit)[-6:]}: {exc}") from exc
        quiet, n = 0 if len(lines.hit) > before else quiet + 1, n + 1
    names = {q.split(".<locals>")[0] for q, _l in lines.hit}
    must = set(must) | {"BufSwapHost._launch_up", "BufSwapHost._scan_now", "BufSwapHost.collect", "BufSwapHost.switch", "BufSwapHost._p2p_flush", "RamRefill.request", "RamRefill.adopt"}
    must |= {"scan", "_carry_out", "decide"} if how == "1" else {"BufSwapHost._ram_exchange"}
    assert must <= names, sorted(must - names)
    assert len(lines.hit) > 1000 and quiet >= 90, (len(lines.hit), len(lines.seen), n, "(at the end no round has a line left that has not had its turn)")
    assert BX.STATS["orders_broken"] > 8, "(so many of them had sent somebody off)"
    if hasattr(w, "read"):
        w.read()
    done, then = BX.STATS["switched_moves"], clock()
    for _ in range(90):
        clock.next()
        w.round(_lookups(rng, TOPICS[0]))
        w.through(2)
    assert not [(f.gid, f.moves) for f in w.bx.flights if f.t0 < then], "an order stands: its cards change places with nobody in this layer any more"
    T, S = np.asarray(w.tables.tier_of), np.asarray(w.tables.slot_of)
    assert np.count_nonzero(T[:, 24:44] != C) > 0.9 * 20 * TR.L_, w.bx.line()
    assert BX.STATS["switched_moves"] > done + 20, w.bx.line()
    assert not [f for f in w.bx.flights if not f.moves], "the rows of every order that broke off are free again"
    away = getattr(getattr(w, "partner", None), "rows", {})
    for l in range(TR.L_):
        for t in (H, P1, P2, V1, V2):
            own = set(range(TX.TL.BOOT if t == H and "lend" in w.__dict__ else w.caps[(l, t)])) - set(away.get((t, l), ()))
            left = own - set(S[l][T[l] == t].tolist()) - set(w.bx.reserved().get((t, l), ()))
            assert len(left) <= 1, (l, t, left, "a card has more free rows than its one: somebody's place is lost")
    return w, lines


@pytest.mark.parametrize("how", ["1", "0"], ids=["one call", "the steps"])
@pytest.mark.parametrize("make", [Crossing, Lending], ids=["card to card", "rows lent"])
def test_an_exception_at_any_line_of_the_exchange_leaves_every_row_its_expert(monkeypatch, make, how):
    any_line(monkeypatch, make, how, must={"_fly", "_P2PBatch.flush"} if make is Lending else {"BufSwapHost._launch_cards"} | ({"direct"} if how == "0" else set()))


# ------------------------------------------------------------------------------------------------------------------------------------------ the case it began with, and the books
def _half(monkeypatch, make=Crossing):
    """An exchange between the two 3080s in a layer where both have their free row, nobody on his way."""
    w, clock = _ready(monkeypatch, make, "1", seed=1)
    w.bx.v100 = set()
    T, S = np.asarray(w.tables.tier_of), np.asarray(w.tables.slot_of)
    a, b = (int(np.flatnonzero(T[1] == t)[0]) for t in (P1, P2))
    return w, BS.Group(layer=1, moves=[BS.Move(1, a, 1, int(S[1, a]), 2, w.caps[(1, P2)] - 1), BS.Move(1, b, 2, int(S[1, b]), 1, w.caps[(1, P1)] - 1)])


@pytest.mark.parametrize("exc", [RuntimeError("the second one breaks"), LookupError("no record")], ids=["an exception", "a missing record"])
def test_the_scan_that_runs_hears_of_the_rows_of_an_order_that_broke_off(monkeypatch, caplog, exc):
    """MUTANT (the rows are booked with those under way alone, as before): the scan's own book says the first one's row is free. A missing record is no exception for the scan, it goes on: with that book."""
    w, g = _half(monkeypatch, OverRings)
    bx, l, n = w.bx, g.layer, [0]
    row, ring = (P2, l, g.moves[0].dst_row), bx.rings[LN.RING_MARLIN]

    def lease(keys):
        n[0] += 1
        if n[0] == 2:
            raise exc
        return ring.lease(keys)
    monkeypatch.setitem(bx.rings, LN.RING_MARLIN, NS(lease=lease, hold=ring.hold))
    res = bx._res_memo = BX.OwnRows(bx.reserved())
    assert row[2] not in res.get(row[:2], ())
    with caplog.at_level("WARNING"):
        if isinstance(exc, LookupError):
            assert bx._launch(g, [H, P1, P2], np.asarray(w.tables.cpu_row)) is None and bx._launch_miss == "lease"
        else:
            with pytest.raises(RuntimeError, match="breaks"):
                bx._launch(g, [H, P1, P2], np.asarray(w.tables.cpu_row))
    f = bx.flights[-1]
    assert row[2] in res[row[:2]] and not f.moves and row in f.rows and f.broke and len(f.loads) == 1
    said = [r.getMessage() for r in caplog.records if "BROKEN-ORDER" in r.getMessage()]
    assert len(said) == 1 and f"layer {l} expert {g.moves[0].expert} tier {P1} row {g.moves[0].src_row} -> tier {P2} row {row[2]}" in said[0] and str(exc) in said[0], said
    bx._res_memo = None
    assert row[2] in bx.reserved()[row[:2]]
    asked = w.d._audit_asked
    assert {(t, x) for t, x, _why in asked} == {(P1, l), (P2, l)}, "everybody who lives in that layer on these cards is looked at"
    asked.clear()
    assert bx._state(f) == "wait" and not asked
    w.through()
    assert bx._state(f) != "wait" and {(t, x) for t, x, _why in asked} == {(P1, l), (P2, l)}, "and once more when the last copy is through"
    asked.clear()
    assert bx._state(f) != "wait" and not asked


def test_a_card_that_can_never_say_that_it_is_through_keeps_the_row(monkeypatch):
    w, g = _half(monkeypatch)
    bx, l = w.bx, g.layer
    one = BS.Group(layer=l, moves=[BS.Move(l, int(np.flatnonzero(np.asarray(w.tables.tier_of)[l] == C)[0]), -1, BS.NO_ROW, 0, w.caps[(l, H)] - 1)])
    monkeypatch.setattr(RF.CardIn, "land", lambda *a, **k: (_ for _ in ()).throw(LN.NotThrough("nobody can say")))
    with pytest.raises(LN.NotThrough):
        bx._launch(one, [H, P1, P2], np.asarray(w.tables.cpu_row))
    f = bx.flights[-1]
    w.through(20)
    assert not f.moves and bx._state(f) == "wait" and w.caps[(l, H)] - 1 in bx.reserved()[(H, l)]


def test_a_place_of_a_landing_area_is_nobody_s_before_the_cards_have_answered(monkeypatch):
    """The first card is told to lay somebody down at a place, the order breaks off before the second one hears of it. RED before: the place was free at once, the next one's bytes lay there under those of the first."""
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(4, 32) // 8, np.int64), 4, 32, create=True)
    bx = BX.BufSwapHost.__new__(BX.BufSwapHost)
    bx.board, pool = board, ST.Pool(1)
    st = NS(pool=pool, geo=NS(n=1, at=lambda l, k: k))
    ctx, real, n = (NS(paths=NS(v100={2, 3}, station=st)), None), board.post, [0]

    def post(seat, cmds):
        n[0] += 1
        if n[0] == 2:
            raise RuntimeError("breaks")
        return real(seat, cmds)
    monkeypatch.setattr(board, "post", post)
    f = BX._Flight(gid=1, moves=[])
    with pytest.raises(RuntimeError, match="breaks"):
        bx._trip(f, ctx, (2, 0), 0, 7, 1, 3)                                  # (from the first 3080 onto a V100)
    assert pool.free(2) == 0 and board.next_seq(0) == 2
    board.answer(0, 1, LN.DONE)
    assert pool.free(2) == 1


def test_a_batch_whose_jobs_did_not_all_go_out_is_never_through(monkeypatch):
    """RED before: an exception behind the first of its jobs, and it counted as through when that one was: whoever was in the others was switched to a row nobody had written. And it has not failed either before the first one is
    through, or the rows would be somebody else's while his bytes still come in."""
    from flliper.srt.layers.moe import formhp_swap_engine as SE

    says, waited = [None], []
    for name, f in (("async_done", lambda h: says[0]), ("async_wait", waited.append), ("async_release", lambda h: None), ("async_info", lambda h: {})):
        monkeypatch.setattr(SE, name, f)
    b = BX._P2PBatch(NS(cross_async=lambda seat, its, blocks, down: 1, cross_note=lambda *a: 0), {})
    b.add(0, True, (0, 1, 2, 0, 3))
    b.add(1, True, (0, 4, 5, 0, 6))
    monkeypatch.setattr(BX.TRAIN, "copies", lambda *a: (_ for _ in ()).throw(RuntimeError("breaks")))
    with pytest.raises(RuntimeError, match="breaks"):
        b.flush()
    assert not b.query() and not b.failed and not waited, "(nobody waits for it)"
    says[0] = True
    assert not b.query() and b.failed and not b.flush() and not b.handles


@pytest.mark.parametrize("how", ["1", "0"], ids=["one call", "the steps"])
def test_a_batch_that_breaks_off_on_its_way_out_goes_with_the_next_scan_s(monkeypatch, how):
    """RED before: the scan's book had let go of it first. What broke off between that and its first job was nobody's any more: its group waited for good, and with it the free row of the 5090 and of a 3080 in that layer (all lines
    of the exchange had raised once, and two or three layers of the played cards stood like that)."""
    w, clock = _ready(monkeypatch, Crossing, how, seed=2)
    rng, real, cut = np.random.default_rng(4), BX._P2PBatch.flush, []

    def flush(self):
        if not cut:
            cut.append((self, [f for f in w.bx.flights if any(d.event is self for d in f.loads)]))
            raise Broken("on its way out")
        return real(self)
    monkeypatch.setattr(BX._P2PBatch, "flush", flush)
    for i in range(200):
        clock.next()
        w.round(_lookups(rng, TOPICS[i // 20 % 3]))
        if cut:
            break
    (b, flights), = cut
    assert flights and w.caught and not b.flushed
    for _ in range(12):
        clock.next()
        w.round(_lookups(rng, TOPICS[0]))
        w.through(2)
    assert b.done and not b.failed and not {id(f) for f in flights} & {id(f) for f in w.bx.flights}, w.bx.layer_says(flights[0].rows[0][1])


def test_a_job_that_failed_is_asked_once_while_the_others_go_on(monkeypatch):
    """MUTANT (all are asked every time): the engine counts a failure whenever a failed job is asked, and is off until the next start after some of them -- before the other card is through."""
    from flliper.srt.layers.moe import formhp_swap_engine as SE

    says, asked = {1: False, 2: None}, []
    for name, f in (("async_done", lambda h: (asked.append(h), says[h])[1]), ("async_wait", lambda h: None), ("async_release", lambda h: None), ("async_info", lambda h: {})):
        monkeypatch.setattr(SE, name, f)
    b = BX._P2PBatch(NS(cross_async=lambda seat, its, blocks, down: seat + 1, cross_note=lambda *a: 0), {})
    b.add(0, True, (0, 1, 2, 0, 3))
    b.add(1, True, (0, 4, 5, 0, 6))
    assert b.flush()
    assert not any(b.query() for _ in range(20)) and not b.failed and asked.count(1) == 1 and asked.count(2) == 20
    says[2] = True
    assert not b.query() and b.failed and not b.handles and asked.count(1) == 1


def test_a_copy_into_the_ram_whose_order_broke_off_waits_for_what_went_out_and_for_nothing_else(monkeypatch):
    """The card has been told to write an expert into a CPU row, then the order breaks: the row is nobody's before the card has answered, and what it holds then is not taken for his bytes. What others order meanwhile is not
    waited for (the lanes are never all empty while answers are written)."""
    w, _g = _half(monkeypatch)
    rf, T, out = w.bx._ram_rf, np.asarray(w.tables.tier_of), w.bx._ram_rf.out
    w.d.store.cpu[1].append(w.d.store.cpu[1][0])                              # (a free row)
    e, row = int(np.flatnonzero(T[1] == P1)[0]), len(w.d.store.cpu[1]) - 1
    q = w.board.next_seq(SEAT[P1])

    class Out:
        job = None

        def __call__(self, *a):
            w.board.post(SEAT[P1], [(1, e, 0, LN.RING_RAM_OUT, 0, 1, 0)])
            raise KeyboardInterrupt("breaks")
    rf.out = Out()
    with pytest.raises(KeyboardInterrupt):
        rf.request(1, e, P1, T, rows={1: [row]})
    rf.out = out
    assert rf.run[(1, P1)][:2] == (e, row)
    rf.adopt(T)
    w.board.post(SEAT[P1], [(0, 1, 0, LN.RING_RAM_IN, 0, 1, 0)])              # (somebody else's, behind it)
    assert (1, P1) in rf.run
    w.board.answer(SEAT[P1], q, LN.DONE)
    rf.adopt(T)
    assert (1, P1) not in rf.run and rf.ready(1, P1) is None and row not in w.d.holder.get(1, {})


# ------------------------------------------------------------------------------------------------------------------------------------------ the scan ends, the exchange does not
@pytest.mark.parametrize("how", ["1", "0"], ids=["one call", "the steps"])
def test_a_part_that_breaks_three_times_running_rests_and_comes_back(monkeypatch, caplog, how):
    """MUTANT (as before: one exception, and it is off until the next start)."""
    w, clock = _ready(monkeypatch, Crossing, how, seed=2)
    rng, real, bad = np.random.default_rng(2), BX.BufSwapHost._launch, [False]
    part = (XP, "scan") if how == "1" else (BX.BufSwapHost, "_ram_exchange")
    inside, whole = [False], getattr(*part)

    def launch(self, g, tiers, cr):
        if bad[0] and inside[0]:
            raise RuntimeError("the lanes are gone")
        return real(self, g, tiers, cr)

    def told(*a, **k):
        inside[0] = True
        try:
            return whole(*a, **k)
        finally:
            inside[0] = False
    monkeypatch.setattr(BX.BufSwapHost, "_launch", launch)
    monkeypatch.setattr(*part, told)
    key = "xchg_one_call_errors" if how == "1" else "ram_exchange_errors"

    def go(rounds, topic, step=None):
        for _ in range(rounds):
            clock.next()
            if step is not None:
                clock.t += step
            w.round(_lookups(rng, topic))
            w.through(2)

    go(30, TOPICS[0])
    sent = BX.STATS["ram_promotes"]
    assert sent > 10 and not BX.STATS.get(key)
    bad[0] = True
    with caplog.at_level("ERROR"):
        go(12, TOPICS[1])
    said = [r.getMessage() for r in caplog.records if "broke off, this scan ends here" in r.getMessage() and ("ONE-CALL" in r.getMessage()) == (how == "1")]
    assert BX.STATS[key] == 3 == len(said) and "the next scan tries it again" in said[0] and "3 times running: it rests for 10 s, then it is tried again" in said[2], said
    bad[0] = False
    one, there = BX.STATS.get("xchg_one_call", 0), BX.STATS["ram_promotes"]
    go(6, TOPICS[1])
    assert BX.STATS.get("xchg_one_call", 0) == one and (BX.STATS["ram_promotes"] > there) == (how == "1"), "while it rests the steps decide, or the cards change places alone"
    clock.n += 400                                                             # (the played clock: 50 ms a round)
    go(60, TOPICS[1])
    assert BX.STATS["ram_promotes"] > there + 10 and (BX.STATS.get("xchg_one_call", 0) > one + 40) == (how == "1")
    T = np.asarray(w.tables.tier_of)
    assert np.count_nonzero(T[:, 4:24] != C) > 0.8 * 20 * TR.L_


def test_a_scan_that_breaks_off_gives_nobody_a_row_any_more(monkeypatch):
    """In the middle of its orders: who has set out stays in the books, nobody else sets out in that scan, whichever way it goes, and the next one begins at once."""
    for how in ("1", "0"):
        with pytest.MonkeyPatch.context() as mp:
            w, clock = _ready(mp, Crossing, how, seed=4)
            rng, real, n = np.random.default_rng(4), BX.BufSwapHost._launch, [0, 0, 0]

            def launch(self, g, tiers, cr):
                n[0] += 1
                if n[0] == n[1]:
                    raise RuntimeError("breaks")
                n[2] += n[1] > 0 and n[0] > n[1]
                return real(self, g, tiers, cr)
            for _ in range(12):
                clock.next()
                w.round(_lookups(rng, TOPICS[0]))
                w.through(2)
            mp.setattr(BX.BufSwapHost, "_launch", launch)
            clock.next()
            w.through()
            w.bx.collect()
            w.bx.flights, w.bx._xchg_sig, w.bx._xchg_more, n[1] = [], None, True, 2
            for _ in range(40):
                PM.feed(w.ex, _lookups(rng, TOPICS[1]), w.L, w.E, None)
            had = len(w.bx.flights)
            assert w.bx.exchange_now() == 1 == len(w.bx.flights) - had and n == [2, 2, 0], (how, n)
            assert w.bx._xchg_more and w.bx._xchg_sig is None and w.bx._res_memo is None
            assert w.bx.exchange_now() > 0 and n[2] > 0


def test_whoever_was_sent_out_and_not_booked_is_an_order_that_broke_off(monkeypatch, caplog):
    w, g = _half(monkeypatch)
    bx = w.bx
    f = bx._launch(g, [H, P1, P2], np.asarray(w.tables.cpu_row))
    assert f is not None and f not in bx.flights
    with caplog.at_level("ERROR"):
        bx._nobody_lost()
    assert bx.flights[-1] is f and not f.moves and len(f.rows) == 2 and "sent out and not booked" in caplog.text
    n = len(bx.flights)
    bx._nobody_lost()
    assert len(bx.flights) == n


# ------------------------------------------------------------------------------------------------------------------------------------------ the bytes' control
def test_who_is_asked_for_is_looked_at_before_the_round_goes_on(monkeypatch, caplog):
    monkeypatch.setattr(LA, "on", lambda: True)
    T = np.full((2, 12), 3)
    T[0, :4], T[1, 4:9] = 0, 0
    tb = NS(tier_of=T, slot_of=np.tile(np.arange(12), (2, 1)), cpu_row=np.tile(np.arange(12), (2, 1)))
    drv = NS(executor=NS(tables=tb), disabled=None, state="idle", IDLE="idle")
    a = LA.LiveAudit(drv, NS(store=None))
    a._store = lambda like, l, e: "bytes"
    a._like = lambda t, l, home: None
    a.t_last = 100.0
    assert not a.due(100.5)
    LA.ask(drv, [(0, 1)], "an order broke off")
    assert a.due(100.5), "(not when the next audit has its turn)"
    a.open = {"left": [["cpu", 3, 2]], "got": None, "slices": 0, "longest": 0.0, "lost": 0, "next": 0.0, "ready": None, "first": [], "asked": set()}
    order = []
    with caplog.at_level("WARNING"):
        for _ in range(6):
            a._fetch()
            order.append(a.open["ready"][:4])
    assert order[:5] == [("host", 0, 1, e) for e in range(4, 9)] and order[5][0] == "cpu" and not drv._audit_asked
    assert "5 expert(s) of layer(s) [1] are looked at now, before the round goes on: an order broke off" in caplog.text
    LA.ask(drv, [(3, 0)], "again")
    assert [x[:3] for x in a.picks(1)][:8] == [("cpu", 3, 0)] * 8
    monkeypatch.setattr(LA, "on", lambda: False)
    LA.ask(drv, [(0, 1)], "nobody looks")
    assert not drv._audit_asked
