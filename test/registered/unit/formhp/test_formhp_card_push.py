# SPDX-License-Identifier: Apache-2.0
"""An expert straight out of a card nobody can read into another partner card's row (formhp_card_push, formhp_card_paths' writes) and what the exchange makes of it (formhp_heat_order.direct, say).

The world is that of test_formhp_ram_rule_1225 / test_formhp_heat_order_1227: the real exchange, lane board, refill and switch over five stand-in cards; every row's bytes are looked at after every round."""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from types import SimpleNamespace as NS

import numpy as np
import pytest
import test_formhp_card_paths_1223 as TP
import test_formhp_heat_order_1227 as TO
import torch

from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_bufswap_peer as BP
from flliper.srt.layers.moe import formhp_card_paths as CP
from flliper.srt.layers.moe import formhp_card_push as PUSH
from flliper.srt.layers.moe import formhp_heat_order as HO
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

TR = TO.TR
H, P1, P2, C, V1, V2, SEAT, L_, E_ = TR.H, TR.P1, TR.P2, TR.C, TR.V1, TR.V2, TR.SEAT, TR.L_, TR.E_
_clean, _exl3 = TR._clean, TP._exl3                                    # (the fixtures)
TIER = {s: t for t, s in SEAT.items()}


# ---------------------------------------------------------------------------------------------------------------------------- the two commands
def _board(n=2, cap=8):
    return LN.LaneBoard(np.zeros(LN.bytes_needed(n, cap) // 8, np.int64), n, cap, create=True)


class Two:
    """Seat 0 gets the expert, seat 1 has it; ``clear`` = no round of seat 0 reads the row, ``fails`` = the writer's copy raises."""

    def __init__(self, clear=True, fails=False):
        b, self.clear, self.fails, self.wrote, self.booked = _board(), clear, fails, [], []
        self.b, takes, outs = b, PUSH.Kept(), PUSH.Kept()
        self.to = LN.SeatLoader(b, 0, {LN.RING_P2P_TAKE: PUSH.Others()}, None, booked=lambda c: (takes.settle(c.seq), self.booked.append((c.layer, c.expert, c.dst_row))))
        self.to.land = lambda l, e, r, src, rid: takes.add(self.to.cmd.seq, PUSH.Take(b, 0, self.to.cmd.seq, src, lambda: self.clear))
        self.of = LN.SeatLoader(b, 1, {LN.RING_P2P_OUT: PUSH.Others()}, None, booked=lambda c: outs.settle(c.seq))
        self.of.land = lambda l, e, r, src, rid: outs.add(self.of.cmd.seq, PUSH.Out(b, src, self._copy))
        self.take, self.out = b.next_seq(0), b.next_seq(1)
        b.post(0, [(3, 7, 5, LN.RING_P2P_TAKE, PUSH.pack(1, 2, self.out), 0, 1)]), b.post(1, [(3, 7, 2, LN.RING_P2P_OUT, PUSH.pack(0, 5, self.take), 0, 1)])

    def _copy(self, seat, row):
        if self.fails:
            raise RuntimeError("no way")
        self.wrote.append((seat, row))

    def polls(self, n=4):
        for _ in range(n):
            self.of.poll(), self.to.poll()
        return self.b.status(0, self.take)[0], self.b.status(1, self.out)[0]


def test_nothing_is_written_before_the_row_is_clear_and_the_row_is_booked_when_the_bytes_are_there():
    x = Two(clear=False)
    assert x.polls() == (LN.PENDING, LN.PENDING) and not x.wrote and not x.booked
    x.clear = True
    assert x.polls() == (LN.DONE, LN.DONE) and x.wrote == [(0, 5)] and x.booked == [(3, 7, 5)]


def test_if_one_of_the_two_fails_the_other_does(monkeypatch):
    x = Two(fails=True)
    assert x.polls() == (LN.FAIL, LN.FAIL) and not x.booked
    monkeypatch.setattr(PUSH, "WAIT_S", 0.0)
    x = Two(clear=False)
    assert x.polls() == (LN.FAIL, LN.FAIL) and not x.wrote and not x.booked, "the row does not get clear: nobody writes into it"


def test_behind_its_word_the_card_does_not_give_the_row_away(monkeypatch):
    """The other one is slow: bytes may still arrive. MUTANT (the wait counts on behind CLEAR)."""
    x = Two()
    x.to.poll(), x.to.poll()                                             # (it has said CLEAR, nobody has written yet)
    monkeypatch.setattr(PUSH, "WAIT_S", -1.0)
    for _ in range(5):
        x.to.poll()
    assert x.b.status(0, x.take)[0] == LN.PENDING
    monkeypatch.undo()
    assert x.polls() == (LN.DONE, LN.DONE)


def test_an_answer_that_is_being_written_is_not_the_word_that_the_row_is_clear():
    """A card answers field by field, the command's number last. A TAKE that fails as it begins has claimed nothing: its reason must not read as "clear". MUTANT (CLEAR = 1, the reason AUX_COPY)."""
    assert PUSH.CLEAR not in (0, LN.AUX_COPY, LN.AUX_GATE, LN.AUX_RING, LN.AUX_ROW)
    for aux in (LN.AUX_COPY, LN.AUX_GATE, LN.AUX_RING, LN.AUX_ROW):
        x = Two()
        d = x.b._done(0, x.take % x.b.cap)
        d[LN.D_STATUS], d[LN.D_AUX] = LN.FAIL, aux                       # (seat 0 has got so far)
        x.of.poll(), x.of.poll(), x.of.poll()
        assert not x.wrote
        x.b.answer(0, x.take, LN.FAIL, aux)
        x.of.poll(), x.of.poll()
        assert not x.wrote and x.b.status(1, x.out)[0] == LN.FAIL


def test_what_does_not_fit_one_word_is_refused():
    assert PUSH.Others()[PUSH.pack(3, 41, 9): 5] == (3, 41, 9) and len(PUSH.Others()) > PUSH.pack(3, 1 << 20, 1 << 31)
    for bad in ((64, 0, 1), (0, 1 << 24, 1), (0, 0, 0), (0, 0, 1 << 32)):
        with pytest.raises(LN.LaneError):
            PUSH.pack(*bad)


def test_the_two_real_loaders(monkeypatch):
    """The V100 writes the slot its library names, the 3080 books the row the switch then flips; an expert that is not where the host thinks is not written anywhere."""
    lib, there, b = TP._lib(7), {}, _board(3)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False), monkeypatch.setattr(SC, "tensor_rows_scale_gate", lambda rows, what: 1)
    paths = NS(push=lambda seat, layer, slot, rows: there.update({(seat, layer, slot): {f: t.clone() for f, t in rows.items()}}))
    v_data = NS(_shadow={}, _shadow_at={}, mailbox=NS(bar=NS(paths=paths)))
    ing = NS(dev=None, local_of=lambda l, e: {9: 3, 8: 1}.get(e), x=NS(read_slot=lambda l, r: {f: lib[l].views[f][r] for f in TP.FIELDS}))
    v = BP.V100PayloadLoader(ing, b, 2, torch.zeros(8, dtype=torch.uint8), data=v_data)
    p_data = NS(arenas=NS(blocks=[NS(gs13=torch.zeros(9), gs2=torch.zeros(9))] * 2), mailbox=NS(codec=NS(), bar=NS(paths=paths)), _flip_ev=None, _shadow={}, _shadow_at={}, seat=0)
    p = BP.PeerBufferLoader(p_data, b, 0, torch.zeros(8, dtype=torch.uint8), stream=None)

    def move(e, row):
        t, o = b.next_seq(0), b.next_seq(2)
        b.post(0, [(1, e, 4, LN.RING_P2P_TAKE, PUSH.pack(2, row, o), 0, 1)]), b.post(2, [(1, e, row, LN.RING_P2P_OUT, PUSH.pack(0, 4, t), 0, 1)])
        for _ in range(4):
            v.at_round(), p.at_round()
        return b.status(0, t)[0], b.status(2, o)[0]

    assert move(8, 3) == (LN.FAIL, LN.FAIL) and not there and not p_data._shadow
    assert move(9, 3) == (LN.DONE, LN.DONE) and p_data._shadow == {(1, 9): 4}
    assert set(there) == {(0, 1, 4)} and all(torch.equal(there[(0, 1, 4)][f], lib[1].views[f][3]) for f in TP.FIELDS)


# ----------------------------------------------------------------------------------------------------------- a group of which one load has failed
class Copy:
    """The host card's own copy: under way, over, or failed (then it has waited for the rest of its batch)."""

    def __init__(self):
        self.done = self.failed = False
        self.waited = 0

    def query(self):
        return self.done and not self.failed

    def synchronize(self):
        self.waited, self.done = self.waited + 1, True


def _bx(n=4):
    """The exchange with nothing but its lane board and the ways between the cards."""
    bx = BX.BufSwapHost.__new__(BX.BufSwapHost)
    paths = NS(off=set(), writes_off=set())
    paths.ok, paths.takes = (lambda a, b: (a, b) not in paths.off), (lambda a, b: (a, b) not in paths.writes_off)
    bx.board, bx.flights, bx.switched, bx.v100 = _board(n, 32), [], [], {V1, V2}
    bx.drv, bx._p2p_ctx, bx._ram_in = NS(holder={}, seat_of_tier=SEAT), lambda: (NS(paths=paths), None), lambda: NS(bad=set())
    return bx, paths


def _group(bx, *kinds):
    """A 3080's expert 7 in row 3 against a V100's expert 9 in row 4, buffer rows 5 and 6; ``kinds`` = its loads. -> the group, {kind: what answers it}."""
    p, v, f, by = SEAT[P1], SEAT[V1], BX._Flight(gid=1, moves=[(1, 9, V1, 4, P1, 5), (1, 7, P1, 3, V1, 6)], xchg=True, own=True, straight=True), {}
    f.rows = [(P1, 1, 5), (V1, 1, 6)]
    seats = {"take": (p, LN.RING_P2P_TAKE, v, 9), "out": (v, LN.RING_P2P_OUT, p, 9), "pull": (v, LN.RING_P2P_IN, p, 7), "ram": (p, LN.RING_RAM_IN, -1, 9), "ring": (v, LN.RING_MARLIN, -1, 7)}
    for k in kinds:
        if k == "copy":
            by[k] = Copy()
            f.loads.append(BX._Load("host", event=by[k]))
            continue
        seat, ring, src, e = seats[k]
        q = bx.board.post(seat, [(1, e, 5, ring, 0, 0, 1)])[0]
        by[k] = (seat, q)
        f.loads.append(BX._Load("peer", seat=seat, seq=q, ring_id=ring, key=(1, e), src=src))
    bx.flights.append(f)
    return f, by


def _over(bx, x, well=True):
    if isinstance(x, Copy):
        x.done, x.failed = True, not well
    else:
        bx.board.answer(*x, LN.DONE if well else LN.FAIL, 0 if well else LN.AUX_COPY)


@pytest.mark.parametrize("kinds", [("pull", "take", "out"), ("take", "out", "pull"), ("copy", "take", "out"), ("take", "out", "copy"), ("copy", "pull"), ("ram", "ring"), ("copy", "ring")])
def test_the_rows_of_a_group_that_failed_are_nobodys_before_every_card_has_answered(kinds):
    """Whichever load fails first and whichever is late: the late one still writes into its row. RED before: the group went with the first failure, and the next expert came into the same row."""
    for first in kinds:
        bx, _paths = _bx()
        f, by = _group(bx, *kinds)
        before = dict(BX.STATS)
        _over(bx, by[first], well=False)
        for late in [k for k in kinds if k != first]:
            assert bx.collect() == [] and bx.flights == [f], (first, late)
            assert bx.reserved() == {(P1, 1): {5}, (V1, 1): {6}} and bx.busy() == {1: {7, 9}}, (first, late)
            _over(bx, by[late], well=late not in ("take", "out") or first not in ("take", "out"))
        assert BX.STATS.get("failed_groups", 0) == before.get("failed_groups", 0)
        assert bx.collect() == [] and bx.flights == [] and bx.reserved() == {} and bx.busy() == {}
        new = {k: v - before.get(k, 0) for k, v in BX.STATS.items() if isinstance(v, int) and v != before.get(k, 0)}
        assert new.pop("failed_groups") == 1 and sum(v for k, v in new.items() if k.startswith("fail_seat")) == int(first != "copy")
        assert new.get("xchg_push_failed", 0) == int(first in ("take", "out")) and new.get("xchg_pull_failed", 0) == int(first == "pull") and new.get("xchg_p2p_failed_groups", 0) == int(first == "copy")


def _goes_on(board, seat):
    """The seat works on until the board has thrown away what it has said so far."""
    for _ in range(board.cap + board.ARCHIVE_MAX + 1):
        board.answer(seat, board.post(seat, [(0, 0, 0, LN.RING_P2P_BOOK, 0, 0, 0)])[0], LN.DONE)


@pytest.mark.parametrize("first, late", [("pull", "take"), ("take", "pull"), ("pull", "copy"), ("out", "copy"), ("ram", "ring")])
def test_a_card_whose_answer_nobody_has_kept_is_through_and_one_that_has_not_answered_is_not(monkeypatch, first, late):
    """What the first card has answered is thrown away; the second copy has not ended and still writes into its row. As long as that is so the rows are nobody else's, however often the group is asked for. Behind it they
    are free: nobody has been switched to them, and no way between two cards has anything on its account. And a card that has not answered keeps its line on the board, so what is lost is never what is still under way.
    MUTANTS: what is not known counts as done (the group is ready); the group goes with the lost answer (its other row is somebody else's while it is written)."""
    monkeypatch.setattr(LN.LaneBoard, "ARCHIVE_MAX", 1)
    bx, paths = _bx()
    f, by = _group(bx, first, late)
    before = dict(BX.STATS)
    with pytest.raises(LN.LaneError):
        _goes_on(bx.board, by[first][0])
    assert bx.board.status(*by[first])[0] == LN.PENDING and bx.collect() == [] and bx.flights == [f]
    _over(bx, by[first])
    _goes_on(bx.board, by[first][0])
    assert bx.board.status(*by[first])[0] == LN.UNKNOWN
    for _ in range(3):
        assert bx.collect() == [] and bx.flights == [f] and bx.reserved() == {(P1, 1): {5}, (V1, 1): {6}} and bx.busy() == {1: {7, 9}}
    _over(bx, by[late])
    assert bx.collect() == [] and bx.flights == [] and bx.reserved() == {} and bx.busy() == {}
    new = {k: v - before.get(k, 0) for k, v in BX.STATS.items() if isinstance(v, int) and v != before.get(k, 0)}
    assert new == {"failed_groups": 1, "answers_lost": 1} and not paths.off and not paths.writes_off and not bx.__dict__.get("_way_bads")


def test_a_group_all_of_whose_loads_arrive_is_ready_as_before():
    bx, _p = _bx()
    f, by = _group(bx, "take", "out", "pull", "copy")
    for x in by.values():
        assert bx.collect() == []
        _over(bx, x)
    assert bx.collect() == [f] and bx.flights == [f] and f.t_ready and bx.reserved()


def test_a_group_never_launched_whole_waits_for_every_card_too():
    """Its moves are gone (``_launch`` found one record missing), it leaves the list by another line than the others."""
    bx, _p = _bx()
    f, by = _group(bx, "ring", "ram")
    f.moves = []
    leave = lambda: [x for x in bx.flights if x.moves or bx._state(x) == "wait"]  # noqa: E731
    _over(bx, by["ring"], well=False)
    assert leave() == [f]
    _over(bx, by["ram"])
    assert leave() == []


def test_a_card_that_gives_its_rows_to_the_kv_leaves_the_other_cards_theirs(monkeypatch):
    """The 5090's row is free when its own copy is through. A V100 of the same group is still writing: its row is not. RED before: the group went, both rows with it."""
    bx, _p = _bx()
    f, by = _group(bx, "copy", "take", "out")
    f.rows.append((H, 1, 2))
    f.p2p_book = [(SEAT[P2], 1, 7, 5)]
    whole, _by = _group(bx, "copy")
    whole.rows.append((H, 2, 2))
    assert set(bx.reserved()) == {(H, 1), (H, 2), (P1, 1), (V1, 1)}, "(asked before: what it keeps is not what it says behind the KV's turn)"
    assert bx.yield_host("kv") == 2 and by["copy"].waited == 1
    assert bx.flights == [f] and bx.reserved() == {(P1, 1): {5}, (V1, 1): {6}} and not f.moves and bx.busy() == {}
    _over(bx, by["out"]), _over(bx, by["take"])
    posted = [bx.board.head(s) for s in range(4)]
    ready = bx.collect()
    assert not [x for x in ready if x.moves] and [bx.board.head(s) for s in range(4)] == posted, "nothing of it is switched, nobody books its rows"
    assert [x for x in bx.flights if x.moves or bx._state(x) == "wait"] == []


def test_the_rows_of_a_batch_the_kv_takes_stay_booked_until_every_card_has_answered():
    """Its bookings lie in the batch, not among its loads. RED before: nothing seemed open, and the 5090 could write the next expert into a row whose card had yet to book the one before."""
    from flliper.srt.layers.moe import formhp_xchg_batch as XB

    bx, _p = _bx()
    seat = np.full(6, -1)
    for t, s in SEAT.items():
        seat[t] = s
    m = np.array([[1, 9, P1, 3, H, 2], [2, 8, P2, 4, H, 2], [1, 7, H, 0, P1, 5], [2, 6, H, 1, P2, 6]])
    for answered in (0, 1, 2):
        copy, f = Copy(), BX._Flight(gid=1, moves=list(map(tuple, m.tolist())), xchg=True, p2p_up=2, p2p_down=2)
        f.batch, f.loads = XB.Batch(np.array([1, 2]), m, copy, seat), [BX._Load("host", event=copy)]
        f.rows = [(int(a), int(l), int(r)) for l, _e, _st, _sr, a, r in m.tolist()]
        f.batch.stage = 2
        q = {s: bx.board.post(s, [(l, e, r, LN.RING_P2P_BOOK, 0, 0, 1)])[0] for s, l, e, r in ((SEAT[P1], 1, 7, 5), (SEAT[P2], 2, 6, 6))}
        f.batch.seqs = [(s, first, 1) for s, first in q.items()]
        bx.flights = [f]
        for s in list(q)[:answered]:
            bx.board.answer(s, q[s], LN.DONE)
        assert bx.reserved()[(H, 1)] == {2}
        assert bx.yield_host("kv") == 1 and copy.waited == 1
        if answered == 2:
            assert bx.flights == [] and bx.reserved() == {}, "(all have answered: gone, as before)"
            continue
        assert bx.flights == [f] and not f.moves and bx.reserved() == {(P1, 1): {5}, (P2, 2): {6}}, answered
        for s in list(q)[answered:]:
            assert bx.collect() == [] and bx.reserved()
            bx.board.answer(s, q[s], LN.DONE)
        assert not [x for x in bx.collect() if x.moves] and [x for x in bx.flights if x.moves or bx._state(x) == "wait"] == []


def test_a_group_that_waits_for_very_long_says_for_whom_once(caplog):
    from flliper.srt.layers.moe import formhp_xchg_batch as XB

    bx, _p = _bx()
    (f, by), m = _group(bx, "take", "out", "copy"), np.array([[2, 6, P2, 1, H, 6], [2, 7, H, 1, P2, 6]])
    b = BX._Flight(gid=8, moves=list(map(tuple, m.tolist())), rows=[(P2, 2, 6)], loads=[BX._Load("host", event=Copy())])
    b.batch, b.loads[0].event.done = XB.Batch(np.array([2]), m, b.loads[0].event, np.zeros(6)), True
    b.batch.stage, b.batch.seqs = 2, [(SEAT[P2], bx.board.post(SEAT[P2], [(2, 6, 6, LN.RING_P2P_BOOK, 0, 0, 1)] * 2)[0], 2)]
    bx.flights = [f, b]
    _over(bx, by["take"])
    with caplog.at_level("ERROR"):
        for ago in (0.0, 0.1, 29.0, 31.0, 32.0):                 # (an exchange takes some 30 ms: RED before, every one that took longer than 20 was named)
            f.t0 = b.t0 = time.monotonic() - ago
            assert bx.collect() == [] and len(bx.flights) == 2
    one, two = [r.getMessage() for r in caplog.records]
    assert f"waited 31 s for seat {SEAT[V1]} (command {by['out'][1]} of kind {LN.RING_P2P_OUT}), a copy of the 5090's: its rows {[(P1, 1, 5), (V1, 1, 6)]} stay" in one, "(who has answered is not named)"
    assert f"seat {SEAT[P2]} (2 of its commands {b.batch.seqs[0][1]} to {b.batch.seqs[0][1] + 1})" in two and str([(P2, 2, 6)]) in two


def test_a_batch_waits_for_every_cards_book():
    bx, _p = _bx()
    q = [bx.board.post(s, [(1, 7 + s, 5, LN.RING_P2P_BOOK, 0, 0, 1)])[0] for s in (0, 1)]
    f = BX._Flight(gid=1, moves=[(1, 7, H, 3, P1, 5)], batch=NS(stage=2, seqs=[(0, q[0], 1), (1, q[1], 1)]))
    assert bx._state(f) == "wait"
    bx.board.answer(0, q[0], LN.FAIL, LN.AUX_GATE)
    assert bx._state(f) == "wait"
    bx.board.answer(1, q[1], LN.DONE)
    assert bx._state(f) == "fail"
    f.batch.seqs = f.batch.seqs[1:]
    assert bx._state(f) == "ready"


def test_a_group_whose_answer_nobody_has_kept_is_dropped_and_teaches_nothing(monkeypatch, caplog):
    """It counts as not done: nothing is switched to rows nobody can vouch for, nobody waits for ever, and no way between two cards is given up for it. RED before: the group waited for good, and its rows with it."""
    monkeypatch.setattr(LN.LaneBoard, "ARCHIVE_MAX", 1)
    monkeypatch.setattr(BX, "STATS", {})
    bx, _p = _bx()
    monkeypatch.setattr(bx, "_learn_failed", lambda *_a: pytest.fail("nothing is known of the way"))
    q = [bx.board.post(s, [(1, 7 + s, 5, LN.RING_P2P_IN, 0, 0, 1)])[0] for s in (0, 1)]
    loads = [BX._Load("peer", seat=s, seq=q[s], ring_id=LN.RING_P2P_IN, key=(1, 7 + s), src=1 - s) for s in (0, 1)]
    f, batch = BX._Flight(gid=1, moves=[(1, 7, H, 3, P1, 5)], loads=loads), BX._Flight(gid=2, moves=[(1, 7, H, 3, P1, 5)], batch=NS(stage=2, seqs=[(0, q[0], 1), (1, q[1], 1)]))
    assert bx._state(f) == bx._state(batch) == "wait"
    bx.board.answer(1, q[1], LN.DONE)
    assert bx._state(f) == "wait"
    n = bx.board.answer(0, q[0], LN.DONE)
    for _ in range(2 * bx.board.cap + 2):                    # (seat 0 goes on, seat 1 does not)
        n = bx.board.post(0, [(2, 1, 5, LN.RING_P2P_BOOK, 0, 0, 1)])[0]
        bx.board.answer(0, n, LN.DONE)
    assert bx.board.status(0, q[0])[0] == LN.UNKNOWN and bx.board.status(1, q[1])[0] == LN.DONE
    assert bx._state(f) == "fail" and BX.STATS["answers_lost"] == 1 and "is not kept" in caplog.text
    assert bx._state(batch) == "fail"


# ------------------------------------------------------------------------------------------------------------------ a way that is off for a while
def _asks(bx, paths):
    ways = {(V1, P1): bx._push_route, (P1, V1): bx._pull_route}
    return {k: ways[k](k[0], k[1], SEAT, NS(paths=paths)) for k in ways}


def _one(bx, kind, well):
    f, by = _group(bx, *(("take", "out") if kind == "push" else ("pull",)))
    for x in by.values():
        _over(bx, x, well=well)
    got = bx.collect()
    bx.flights = []
    return got == [f]


def test_a_way_that_has_failed_rests_and_is_tried_again(monkeypatch, caplog):
    """RED before: three failures in all, or one of a card that reads, and the two cards went over the host's RAM until the next start."""
    clock = [1000.0]
    monkeypatch.setattr(BX.time, "monotonic", lambda: clock[0])
    push, pull = (SEAT[V1], SEAT[P1]), (SEAT[V1], SEAT[P1])
    bx, paths = _bx()
    for _ in range(3):                                       # (failures between which something arrives are no reason)
        assert not _one(bx, "push", False) and not _one(bx, "push", False) and _one(bx, "push", True)
    assert not paths.writes_off and all(v is not None for v in _asks(bx, paths).values())
    with caplog.at_level("WARNING"):
        for _ in range(3):
            _one(bx, "push", False)
        _one(bx, "pull", False)
    assert paths.writes_off == {push} and paths.off == {pull} and set(_asks(bx, paths).values()) == {None} and caplog.text.count("WAY OFF") == 2 and "for 60 s" in caplog.text
    clock[0] += 59.0
    assert set(_asks(bx, paths).values()) == {None}
    clock[0] += 1.0
    with caplog.at_level("WARNING"):
        assert None not in _asks(bx, paths).values() and not paths.writes_off and not paths.off and caplog.text.count("TRIED AGAIN") == 2
    caplog.clear()
    with caplog.at_level("WARNING"):
        _one(bx, "push", False), _one(bx, "pull", False)     # (one is enough now)
    assert paths.writes_off == {push} and paths.off == {pull} and caplog.text.count("for 120 s") == 2
    clock[0] += 119.0
    assert set(_asks(bx, paths).values()) == {None}
    clock[0] += 1.0
    assert None not in _asks(bx, paths).values()
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert _one(bx, "push", True) and _one(bx, "pull", True) and caplog.text.count("WAY GOOD") == 2
        _one(bx, "push", False), _one(bx, "push", False)
        assert not paths.writes_off, "three in a row again"
        _one(bx, "push", False), _one(bx, "pull", False)
    assert caplog.text.count("for 60 s") == 2
    for i in range(12):                                      # (never longer than an hour)
        clock[0] += 3600.0
        assert None not in _asks(bx, paths).values()
        _one(bx, "push", False)
        _one(bx, "pull", False)
    assert max(bx._way_rests.values()) == BX.BufSwapHost.WAY_REST_MOST_S == 3600.0


# ------------------------------------------------------------------------------------------------------------------------- the check at the start
def test_every_v100_writes_every_3080_and_the_5090_every_v100_and_the_bytes_arrive(monkeypatch):
    out, libs, w = TP._open(monkeypatch)
    assert all(set(p.writes) == {(2, 0), (2, 1), (3, 0), (3, 1), (-1, 2), (-1, 3)} for p in out) and out[0].takes(2, 1) and not out[0].takes(0, 1) and not out[0].takes(2, 3)
    for r in range(1, 5):                                                                    # (the check has left every slot as it was)
        was = TP._lib(r)
        assert all(torch.equal(libs[r][l].views[f], was[l].views[f]) for l in was for f in TP.FIELDS)
    w.tls.r = 3
    out[3].push(1, 1, 4, {f: libs[3][1].views[f][2] for f in TP.FIELDS})
    assert all(torch.equal(libs[2][1].views[f][4], libs[3][1].views[f][2]) for f in TP.FIELDS)
    with pytest.raises(TP.sd.SeatLaneError):
        out[3].push(1, 1, TP.N, {f: libs[3][1].views[f][2] for f in TP.FIELDS})


def test_a_v100_that_writes_wrong_bytes_is_refused_and_the_3080_has_its_own_back(monkeypatch):
    """MUTANT (the slot stays as the writer left it): the expert that lies there computes wrong from then on."""
    out, libs, _w = TP._open(monkeypatch, garble=3)                                           # rank 3 = seat 2
    assert all(set(p.writes) == {(3, 0), (3, 1), (-1, 2), (-1, 3)} for p in out)
    for r in (1, 2):
        was = TP._lib(r)
        assert all(torch.equal(libs[r][l].views[f], was[l].views[f]) for l in was for f in TP.FIELDS)


ALL = {(2, 0), (2, 1), (3, 0), (3, 1), (CP.HOST, 2), (CP.HOST, 3)}                   # (writer, target): who writes whose rows at the start


def _of_rank(monkeypatch):
    """-> which rank the calling thread is, while ``TP._open`` runs."""
    made = []
    monkeypatch.setattr(TP, "_World", lambda n, was=TP._World: made.append(was(n)) or made[-1])
    return lambda: made[0].tls.r


def test_a_3080_that_cannot_put_its_rows_by_says_so_and_nobody_waits_for_it(monkeypatch):
    """The copy stood outside every try: that rank left, all the others stood at the gather behind it, for ever, at the start."""
    me, rows = _of_rank(monkeypatch), CP._rows_of

    def fails(mod, slot):
        if me() == 1 and sys._getframe(1).f_code.co_name == "_check_writes":
            raise RuntimeError("CUDA out of memory")
        return rows(mod, slot)

    monkeypatch.setattr(CP, "_rows_of", fails)
    out, libs, _w = TP._open(monkeypatch)
    assert all(p is not None and set(p.writes) == ALL - {(2, 0), (3, 0)} for p in out), "nobody has written into that card, every other pair stands"
    assert all(torch.equal(libs[1][l].views[f], t.views[f]) for l, t in TP._lib(1).items() for f in TP.FIELDS)


def test_a_writer_whose_stream_is_broken_as_well_says_so_and_nobody_waits_for_it(monkeypatch):
    """Behind a failed write the card is waited for, and that wait fails like the write did."""
    me, write, wait, broken = _of_rank(monkeypatch), CP._write_back, TP.sd._cur_sync, []

    def fails(p, target, l, j, device):
        if me() == 3:
            broken.append(target)
            raise RuntimeError("CUDA error: unspecified launch failure")
        return write(p, target, l, j, device)

    def waits(device):
        if me() == 3 and broken:
            broken.pop()
            raise RuntimeError("CUDA error: unspecified launch failure")
        return wait(device)

    monkeypatch.setattr(CP, "_write_back", fails), monkeypatch.setattr(TP.sd, "_cur_sync", waits)
    out, _l, _w = TP._open(monkeypatch)
    assert all(p is not None and set(p.writes) == ALL - {(2, 0), (2, 1)} for p in out) and not broken


def test_the_switch_leaves_the_way_over_ram(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CARD_PUSH", "0")
    out, _l, _w = TP._open(monkeypatch)
    assert not any(p.writes for p in out) and not out[0].takes(2, 0)


# -------------------------------------------------------------------------------------------------------------------------------- the exchange
class Straight(TO.Spare):
    """The V100s are read by nobody and write the 3080s' rows; ``late`` = the 3080s' rounds are through with a row only at every second look."""

    def __init__(self, mp, spare=4, breaks=()):
        super().__init__(mp, spare)
        self.kept, self.breaks, self.pushed = {s: PUSH.Kept() for s in SEAT.values()}, set(breaks), []
        others = {LN.RING_P2P_OUT: PUSH.Others(), LN.RING_P2P_TAKE: PUSH.Others()}
        for ld in self.peers:
            ld.rings.update(others)
            ld.booked = lambda c, _s=ld.seat: self.kept[_s].settle(c.seq) if c.ring_id in others else None
            ld.land = lambda l, e, r, b, rid, _ld=ld, _t=TIER[ld.seat]: self._two(_ld, _t, l, e, r, b, rid)
        three = (SEAT[P1], SEAT[P2])
        self.paths = NS(ok=lambda reader, source: source in three and reader >= 0, gbps={}, layouts={}, off=set(), writes_off=set())
        self.paths.takes = lambda w, t: w not in three and t in three and (w, t) not in self.paths.writes_off
        mp.setattr(self.bx, "_p2p_ctx", lambda: (NS(paths=self.paths, has_seat=lambda s: False), None))
        loaders, self.peers = self.peers, [NS(poll=lambda: [p.poll() for _ in range(4) for p in loaders])]      # (the lanes look several times a round)

    def _two(self, ld, t, l, e, r, b, rid):
        if rid == LN.RING_P2P_TAKE:
            return self.kept[ld.seat].add(ld.cmd.seq, PUSH.Take(self.board, ld.seat, ld.cmd.seq, b, lambda: True))
        if rid != LN.RING_P2P_OUT:
            return self._card(t, l, r, b, rid)
        assert self.cards[(l, t)][r] == TR.name_of(l, e)

        def copy(seat, row):
            if (ld.seat, seat) in self.breaks:
                raise RuntimeError("the bus is gone")
            self.pushed.append((l, e, t, TIER[seat]))
            self.cards[(l, TIER[seat])][row] = self.cards[(l, t)][r]

        return self.kept[ld.seat].add(ld.cmd.seq, PUSH.Out(self.board, b, copy))


class Late(Straight):
    """Every write of a V100 takes a few looks and comes late, and now and then a V100 cannot read the 3080's row it was to have for it: the one half of a group has failed while the other is still written."""

    LOOKS = (3, 40)

    def __init__(self, mp, seed):
        super().__init__(mp)
        self.rng, self.refused, self.under_way, self.most = np.random.default_rng(seed), 0, 0, 0
        mp.setattr(BX.BufSwapHost, "WAY_REST_S", 0.0)                     # (or each pair of cards would do it once)

    def _card(self, tier, l, r, b, rid):
        if int(rid) == LN.RING_P2P_IN and tier in (V1, V2) and self.rng.random() < 0.4:
            self.refused += 1
            raise RuntimeError("the slot is not free")
        return super()._card(tier, l, r, b, rid)

    def _two(self, ld, t, l, e, r, b, rid):
        if rid != LN.RING_P2P_OUT:
            return super()._two(ld, t, l, e, r, b, rid)
        assert self.cards[(l, t)][r] == TR.name_of(l, e)
        self.under_way += 1
        self.most = max(self.most, self.under_way)

        def copy(seat, row):
            looks = [int(self.rng.integers(*self.LOOKS))]

            def query():
                looks[0] -= 1
                if looks[0] == 0:                                        # (what lies in the source row NOW is what arrives)
                    self.pushed.append((l, e, t, TIER[seat]))
                    self.cards[(l, TIER[seat])][row] = self.cards[(l, t)][r]
                    self.under_way -= 1
                return looks[0] <= 0

            return NS(query=query)

        return self.kept[ld.seat].add(ld.cmd.seq, PUSH.Out(self.board, b, copy))


@pytest.mark.parametrize("seed", range(8))
def test_a_late_write_of_a_group_that_failed_hits_nobody(monkeypatch, seed):
    """Every row's bytes are looked at after every round. RED before, whatever the seed: the late expert came into a row that somebody else lived in by then."""
    w, rng = Late(monkeypatch, seed), np.random.default_rng(seed)
    monkeypatch.setattr(TR.World, "check", _check_but_failures)
    TO._rounds(w, rng, TO.HOT, 20, TO.REST)                              # (everybody has a rank)
    for _ in range(5):
        hot = rng.permutation(E_)[:16]                                   # (one topic behind the other: there is always somebody to change places)
        for _ in range(60):
            R = np.zeros((L_, E_))
            for l in range(L_):
                R[l, rng.choice(hot, 9, replace=False)] = 1.0
            w.round(R)
    assert w.refused >= 10 and w.most >= 2 and len(w.pushed) >= 20 and BX.STATS["xchg_pull_failed"] >= 10, (w.refused, w.most, len(w.pushed), w.bx.line())
    assert BX.STATS["xchg_ways_off"] >= 10 and not BX.STATS.get("xchg_push_failed"), w.bx.line()


def test_the_switch_stops_the_writes_of_a_running_server(monkeypatch):
    """``FLLIPER_FORMHP_HEAT_DIRECT`` = 0 is the brake: from the next scan on no V100 writes a 3080's row, the order comes over the RAM. RED before: ``_push_route`` did not ask it, the pair "over the RAM" went
    straight all the same."""
    w, rng = Straight(monkeypatch), np.random.default_rng(5)
    TO._rounds(w, rng, TO.HOT, 30, TO.REST)
    assert w.pushed
    monkeypatch.setenv(HO.DIRECT_ENV, "0")
    TO._rounds(w, rng, TO.HOT, 6, TO.REST)                               # (what was under way arrives)
    n = len(w.pushed)
    hot = [e for e in range(E_) if e not in TO.HOT][:12]
    TO._rounds(w, rng, hot, 200)
    assert len(w.pushed) == n and BX.STATS["order_pairs"] > BX.STATS["order_straight"], w.bx.line()
    monkeypatch.setenv(HO.DIRECT_ENV, "1")
    TO._rounds(w, rng, TO.HOT, 200, TO.REST)
    assert len(w.pushed) > n, w.bx.line()


def _wrong(w):
    """Pairs between the 3080s and the V100s that lie the wrong way round by more than the margin, by the rank the exchange goes by."""
    r = TO.RR.of(w.ex)
    return HO.wrong_way(r.score()[:L_, :E_], np.asarray(w.tables.tier_of), [[P1, P2], [V1, V2]], TO.RR.MARGIN if hasattr(TO.RR, "MARGIN") else 0.034)[0][1]


def test_a_wrong_order_is_put_right_without_the_ram(monkeypatch):
    """What is hot lies on the V100s, what is cold on the 3080s: in place after a few rounds, everybody is still there, nobody on the CPU for it, and then there is rest. RED before: every pair over the RAM."""
    w, rng = Straight(monkeypatch), np.random.default_rng(5)
    T0 = np.asarray(w.tables.tier_of).copy()
    assert np.isin(T0[:, TO.HOT], (V1, V2)).all()
    TO._rounds(w, rng, TO.HOT, 30, TO.REST)
    T, on_cpu = TO._rounds(w, rng, TO.HOT, 60, TO.REST)
    assert np.isin(T[:, TO.HOT], (H, P1, P2)).all() and _wrong(w) == 0, w.bx.line()
    assert not {(l, e) for l, e in on_cpu if e < TO.ON_CARDS} and all(((T == t).sum(axis=1) == w.K[:, u]).all() for u, t in enumerate(TR.CARDS))
    assert len(w.pushed) >= BX.STATS["order_straight"] >= 2 * L_ and {(a, b) for _l, _e, a, b in w.pushed} <= {(v, u) for v in (V1, V2) for u in (P1, P2)}, w.bx.line()
    n = BX.STATS["order_pairs"]
    TO._rounds(w, rng, TO.HOT, 80, TO.REST)
    assert BX.STATS["order_pairs"] <= n + 3 * L_, w.bx.line()


@pytest.mark.parametrize("seed", range(8))
def test_nobody_is_sent_to_the_cpu_for_a_row_a_pair_fills(monkeypatch, seed):
    """A 3080 with a pair on its way has no free row until the switch. RED with the pair unseen by the exchange between the cards: it made room there, by the 3080's coldest or by who had just come."""
    w = Straight(monkeypatch)
    _T, on_cpu = TO._rounds(w, np.random.default_rng(seed), TO.HOT, 70, TO.REST)                # (counts who is on the CPU after every round)
    assert not {(l, e) for l, e in on_cpu if e < TO.ON_CARDS} and BX.STATS["order_straight"] >= L_


def test_a_way_that_breaks_is_left_and_the_order_comes_over_the_ram(monkeypatch):
    """Nobody is lost when a write fails (World.check reads every row), after three failures in a row the pair of cards goes over the RAM."""
    w, rng = Straight(monkeypatch, breaks=[(SEAT[V1], SEAT[P1]), (SEAT[V1], SEAT[P2]), (SEAT[V2], SEAT[P1]), (SEAT[V2], SEAT[P2])]), np.random.default_rng(5)
    monkeypatch.setattr(TR.World, "check", _check_but_failures)
    T, _ = TO._rounds(w, rng, TO.HOT, 260, TO.REST)
    assert not w.pushed and len(w.paths.writes_off) >= 2 and BX.STATS["xchg_push_failed"] >= 3, w.bx.line()
    assert np.isin(T[:, TO.HOT], (H, P1, P2)).all(), w.bx.line()


def _check_but_failures(self, was=TR.World.check):
    n, BX.STATS["failed_groups"] = BX.STATS.get("failed_groups", 0), 0
    try:
        was(self)
    finally:
        BX.STATS["failed_groups"] = n


def _topics(direct, seed):
    """One topic behind the other out of RAM, some of it asked for more than the rest. -> the lookups every place served, once in the first rounds of a topic and once behind them."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(HO.DIRECT_ENV, direct)
        w, rng, got = Straight(mp), np.random.default_rng(seed), np.zeros((2, 6))
        for _ in range(4):
            ids = rng.permutation(E_)
            much, some = ids[:6], ids[6:16]
            for i in range(120):
                R = np.zeros((L_, E_))
                for l in range(L_):
                    R[l, rng.choice(much, 4, replace=False)] = 1.0
                    R[l, rng.choice(some, 3, replace=False)] = 1.0
                T = np.asarray(w.tables.tier_of)
                got[int(i >= 40)] += [float(R[T == t].sum()) for t in (H, P1, P2, V1, V2, C)]
                w.round(R)
        return got


def test_what_the_v100s_served_the_3080s_do_and_the_5090_no_less():
    on, off = (np.sum([_topics(x, seed) for seed in range(4)], axis=0) for x in ("1", "0"))
    assert on[1, 3:5].sum() < 0.8 * off[1, 3:5].sum() and on[1, 1:3].sum() > off[1, 1:3].sum(), (on, off)
    assert on[:, 0].sum() >= 0.9 * off[:, 0].sum() and on[:, 5].sum() <= 1.15 * off[:, 5].sum(), (on, off)          # (the copies' threads make two runs differ, by up to 7 percent in 12 pairs of runs)


def test_the_farthest_apart_change_places_and_every_card_once():
    T = np.array([[P1, P1, P2, V1, V1, V2, H, C]])
    s = np.array([[.10, .50, .20, .90, .30, .60, .99, .95]])
    kw = dict(open_t=np.ones((1, 2), bool), open_s=np.ones((1, 2), bool), ways=np.ones((2, 2), bool))
    pairs = lambda lead=0.03, mv=np.ones((1, 8), bool), **k: [p[1:5] for p in HO.straight_pairs(s, T, mv, [P1, P2], [V1, V2], **{**kw, **k}, lead=lead)]  # noqa: E731
    assert pairs() == [(3, V1, 0, P1), (5, V2, 2, P2)] and pairs(lead=0.5) == [(3, V1, 0, P1)]
    assert pairs(open_t=np.array([[False, True]])) == [(3, V1, 2, P2)] and pairs(ways=np.array([[False, False], [True, True]])) == [(5, V2, 0, P1)]
    assert pairs(mv=np.array([[True, True, True, False, True, True, True, True]])) == [(5, V2, 0, P1), (4, V1, 2, P2)]


def test_a_3080_the_5090_takes_from_next_starts_no_pair(monkeypatch):
    got, no = [], np.zeros((3, 4))
    monkeypatch.setattr(HO, "straight_pairs", lambda score, T, mv, targets, sources, open_t, open_s, ways, lead: got.append((targets, sources, open_t.tolist(), open_s.tolist())) or [])
    for n in (0, 1):
        HO.direct(NS(_host_wants=np.array([P1, -1, P2]), _order_n=n), no, 0.034, no, no, no, codes=[H, P1, P2, V1], us=[0, 1, 2, 3], tiers=[H, P1, P2, V1], v100={V1}, ways={(V1, P1), (V1, P2)},
                  open_=np.ones((3, 4), bool), wanted=np.array([[False] * 4, [False, False, True, False], [False, False, False, True]]), res={}, launch=None, cr=None, STATS={})
    assert got == [([P1, P2], [V1], [[True, False]], [[True]]), ([P1, P2], [V1], [[False, True]], [[True]])], "nor one an expert in RAM waits for; half of the layers a scan"


# ------------------------------------------------------------------------------------------------------------------------------------- the line
def test_the_line_says_what_a_place_serves_and_how_much_lies_wrong(monkeypatch, caplog):
    T = np.array([[H, P1, P1, P2, V1, V1, V2, C, C]])
    s = np.array([[.5, .9, .2, .3, .25, .1, .4, .11, .0]])
    ex = NS(tier_lookups={H: 0, P1: 0, P2: 0, C: 0, V1: 0, V2: 0}, peer_link_gbs={V1: 13.3, V2: 13.1})
    bx, st, clock = NS(drv=NS(executor=ex)), {}, [100.0]
    monkeypatch.setattr(HO.time, "monotonic", lambda: clock[0])
    say = lambda: HO.say(bx, s, 0.034, T, [H, P1, P2, V1, V2], [V1, V2], st)  # noqa: E731
    assert say() is None
    ex.tier_lookups.update({H: 50, P1: 40, P2: 30, V1: 20, V2: 4, C: 4})
    st.update(order_pairs=7, order_straight=5)
    clock[0] += 5.0
    assert say() is None
    clock[0] += 5.0
    line = say()
    assert "host=50.0 peer1=20.0 peer2=30.0 peer3=10.0 peer4=4.0 cpu=2.0" in line and "5 straight, 2 over the RAM" in line
    assert "host|peer1+peer2=1(1)" in line and "peer1+peer2|peer3+peer4=1(1)" in line and "peer3+peer4|cpu=1(0)" in line, line
    clock[0] += 20.0
    assert say() is None, "nobody has decoded since"


def test_pairs_the_wrong_way_round():
    """As many as have to change places, not every hot one against every cold one."""
    T, s = np.array([[H, H, H, C, C, C]] * 2), np.array([[.1, .2, .9, .8, .7, .15], [.9, .8, .7, .1, .2, .3]])
    assert HO.wrong_way(s, T, [[H], [C]], 0.034) == [(2, 2)] and HO.wrong_way(s, T, [[H], [C]], 0.6) == [(2, 1)]
