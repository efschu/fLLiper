# SPDX-License-Identifier: Apache-2.0
"""An expert is written into his row by several copies. When one of them fails, the row is nobody else's before those that had begun are through: a late byte would make the next expert there another one, and nobody would
say so. CPU only: the cards are arrays, their copies are made when the test says so, the exchange, the lanes and the cards' books are the real ones."""
from __future__ import annotations

import contextlib
import logging
import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_bufswap_exec_1119 as EX  # noqa: E402
from flliper.srt.layers.moe import formhp_buffer_swap as BS  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_peer as BP  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat as A1  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW  # noqa: E402
from flliper.srt.layers.moe import formhp_ram_refill as RF  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

HOST, P1 = EX.HOST, EX.P1
ROWS, BYTES = 4, 64


class Late:
    """A copy that was launched: it is made when somebody says so."""

    def __init__(self, copy):
        self.copy = copy

    def query(self):
        return self.copy is None

    def make(self):
        copy, self.copy = self.copy, None
        if copy is not None:
            copy()


class Cards:
    """The 5090 and a 3080, three experts and a free row each. The 3080 loads out of the ring, the 5090's own landing can be told to fail."""

    def __init__(self):
        self.of = np.random.default_rng(7).integers(0, 255, (6, BYTES), np.uint8)
        self.drv = EX._Drv([[HOST] * 3 + [P1] * 3], [[0, 1, 2, 0, 1, 2]], {HOST: 3, P1: 3}, np.ones((1, 6)))
        flip = self.drv.bufswap_flip
        self.drv.bufswap_flip = lambda moves: bool(moves) and flip(moves)      # (as the real one: a switch of nobody is none)
        self.arena = {t: np.zeros((ROWS, BYTES), np.uint8) for t in (HOST, P1)}
        for e in range(6):
            self.arena[int(self.drv.T[0, e])][int(self.drv.SL[0, e])] = self.of[e]
        ring = np.zeros(6 * 4096, np.uint8)
        for e in range(6):
            ring[e * 4096: e * 4096 + BYTES] = self.of[e]
        self.board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 64) // 8, np.int64), 2, 64, create=True)
        self.data, self.late, self.fails = SimpleNamespace(_shadow={}, _shadow_at={}), [], None
        self.data._shadow_invalidate = lambda incoming: SC.PeerSwapData._shadow_invalidate(self.data, incoming)
        self.peer = LN.SeatLoader(self.board, 0, {LN.RING_MARLIN: ring}, self._on_the_3080, booked=lambda cmd: BP.shadow_book(self.data, cmd))
        self.ex = BX.BufSwapHost(self.drv, self.board, {LN.RING_MARLIN: EX._Ring(), LN.RING_ONECAT: EX._Ring()}, v100_tiers=[EX.V1], host_land=self._on_the_5090)

    def _on_the_3080(self, l, e, r, src, _ring):
        BP.shadow_claim(self.data, l, e, r)
        self.late.append(Late(lambda: self.arena[P1].__setitem__(r, src[:BYTES])))
        return self.late[-1]

    def _on_the_5090(self, _l, e, r):
        half = BYTES // 2 if self.fails else BYTES
        self.arena[HOST][r, :half] = self.of[e, :half]
        if self.fails:
            raise self.fails                                   # (what had begun is through)
        return None

    def order(self, down, up):
        """``down`` from the 5090 to the 3080 and ``up`` the other way, each into the free row."""
        T, SL = self.drv.T, self.drv.SL
        assert T[0, down] == HOST and T[0, up] == P1
        moves = [BS.Move(0, down, 0, int(SL[0, down]), 1, self.free(P1)[0]), BS.Move(0, up, 1, int(SL[0, up]), 0, self.free(HOST)[0])]
        return self.ex._launch(BS.Group(layer=0, moves=moves, heat=1.0), [HOST, P1], self.drv.executor.tables.cpu_row)

    def free(self, tier):
        """The rows the exchange would give away."""
        lived = set(self.drv.SL[0][self.drv.T[0] == tier].tolist())
        return [r for r in range(ROWS) if r not in lived and r not in self.ex.reserved().get((tier, 0), set())]

    def arrive(self):
        """The 3080 takes its commands, makes its copies and answers."""
        self.peer.poll()
        while self.late:
            self.late.pop(0).make()
        self.peer.poll()

    def right(self):
        """Every byte of every expert against the table, on both cards."""
        return all((self.arena[int(self.drv.T[0, e])][int(self.drv.SL[0, e])] == self.of[e]).all() for e in range(6))


@pytest.mark.parametrize("fails", [RuntimeError("CUDA out of memory"), OSError("no such record"), LookupError("not in the ring")], ids=lambda x: type(x).__name__)
def test_a_group_that_fails_half_way_keeps_its_rows_until_the_other_card_has_answered(fails):
    """RED before for everything but a missing record: the 3080 was still writing, and its row was anybody's."""
    c = Cards()
    c.fails = fails
    if isinstance(fails, LookupError):
        assert c.order(0, 3) is None and c.ex._launch_miss == "lease"
    else:
        with pytest.raises(type(fails), match=str(fails)):
            c.order(0, 3)
    c.peer.poll()                                             # (the 3080 has launched its copy)
    for r in c.free(P1)[:1]:                                  # whoever gets the row meanwhile: the 5090 writes expert 1 there itself, and he lives there
        c.arena[P1][r] = c.of[1]
        c.drv.T[0, 1], c.drv.SL[0, 1] = P1, r
    assert len(c.late) == 1
    c.arrive()
    assert c.right(), "a late byte has made somebody another expert"
    # nobody has moved, and both rows are free again
    assert c.ex.switch(c.ex.collect()) == 0 and not c.ex.flights and c.drv.T.tolist() == [[HOST] * 3 + [P1] * 3]
    assert c.free(HOST) == c.free(P1) == [3]
    # an ordinary exchange, of two others through the same rows
    c.fails = None
    f = c.order(1, 4)
    c.ex.flights.append(f)
    assert c.free(HOST) == c.free(P1) == []
    c.arrive()
    assert c.ex.switch(c.ex.collect()) == 2 and [(int(c.drv.T[0, e]), int(c.drv.SL[0, e])) for e in (1, 4)] == [(P1, 3), (HOST, 3)]
    assert c.right() and c.data._shadow == {(0, 1): 3} and c.data._shadow_at == {(0, 3): 1}, "and the card's book names him who lies there"


# ---- the landings themselves: the first and only order of a group fails in the middle of its expert -----------------------------------------------------------------------------------------------------
class Stream:
    """A card's queue: what was launched is made when somebody waits for it, or when the test says that its time has come. ``gone``: nobody can wait for it any more."""
    cuda_stream, device = 0, "cuda:0"

    def __init__(self, gone=False):
        self.todo, self.gone = [], gone

    def launch(self, to, what):
        self.todo.append((to, what))

    def make(self):
        while self.todo:
            to, what = self.todo.pop(0)
            to[:] = what

    def synchronize(self):
        if self.gone:
            raise RuntimeError("the card does not answer")
        self.make()

    def wait_stream(self, _other):
        pass

    wait_event = wait_stream


@pytest.fixture
def card(monkeypatch):
    """CUDA as far as a landing asks for it. ``card.now`` = the current stream."""
    now = SimpleNamespace(now=Stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a: now.now)
    monkeypatch.setattr(torch.cuda, "Event", lambda **_k: SimpleNamespace(record=lambda _s=None: None, query=lambda: True, synchronize=lambda: None))
    return now


def half(stream, row, of):
    """The first half of an expert is on its way, the second one cannot be launched."""
    stream.launch(row[: BYTES // 2], of[: BYTES // 2])
    raise RuntimeError("CUDA out of memory")


@pytest.mark.parametrize("gone", [False, True], ids=["they can be waited for", "nobody can say when they are through"])
def test_the_5090s_only_landing_out_of_the_ring_fails_half_way(monkeypatch, caplog, card, gone):
    """RED before: the group had no other load, so nobody kept its row, and another card wrote its expert there in front of the late half of this one."""
    c = Cards()
    card.now.gone = gone
    monkeypatch.setattr(SC, "record_land_plan", lambda block, codec: ([], SimpleNamespace(type="cuda")))
    monkeypatch.setattr(SC, "land_records", lambda block, plan, recs, addrs, codec: half(card.now, c.arena[HOST][addrs[0]], recs[0]))
    given = []
    store = SimpleNamespace(get_many=lambda keys: [c.of[e] for _l, e in keys], release_after=lambda l, e, ev: given.append(e))
    c.ex.host_land = lambda l, e, r: SC.form_land_rows(store, None, [r], [(l, e)], None)
    with caplog.at_level(logging.ERROR), pytest.raises(LN.NotThrough if gone else RuntimeError, match="cannot be waited for" if gone else "CUDA out of memory"):
        c.ex._launch(BS.Group(layer=0, moves=[BS.Move(0, 3, 1, 0, 0, c.free(HOST)[0])], heat=1.0), [HOST, P1], c.drv.executor.tables.cpu_row)
    assert given == [3], "the ring's slot is given back behind the copies, as ever"
    for r in c.free(HOST)[:1]:                                # the 3080 writes expert 4 into the row, and he lives there from now on
        c.arena[HOST][r] = c.of[4]
        c.drv.T[0, 4], c.drv.SL[0, 4] = HOST, r
    card.now.make()                                           # (whatever comes late comes now)
    assert c.right(), "a late byte has made somebody another expert"
    c.arrive()
    assert c.ex.switch(c.ex.collect()) == 0 and c.free(HOST) == [] and (int(c.drv.T[0, 4]) == HOST) != gone and len(c.ex.flights) == gone, "nobody ever gets a row nobody can speak for"
    assert ("that row is nobody's from here on" in caplog.text) == gone


@pytest.mark.parametrize("gone", [False, True], ids=["they can be waited for", "nobody can say when they are through"])
@pytest.mark.parametrize("thread", ["1", "0"], ids=["on the copies' thread", "on the scheduler's"])
def test_the_5090s_only_landing_out_of_the_ram_fails_half_way(monkeypatch, card, thread, gone):
    monkeypatch.setenv(RF.COPY_THREAD_ENV, thread), monkeypatch.setenv(RF.ONE_JOB_ENV, "0")      # (one by one: test_formhp_ram_one_job_1229 has the job that breaks)
    c, late = Cards(), Stream(gone)
    ways = RF.CardIn(SimpleNamespace(store=SimpleNamespace(host=SimpleNamespace(blocks=[SimpleNamespace(w13=SimpleNamespace(is_cuda=True, device="cuda:0"))]),
                                                           cpu=[[SimpleNamespace(gu=torch.zeros(8), down=torch.zeros(8))]])))
    ways.stream = late
    monkeypatch.setattr(RF, "ram_to_row", lambda _blk, slot, _l, _gu, _down: half(late, c.arena[HOST][slot], c.of[3]))
    if thread == "0":
        with pytest.raises(LN.NotThrough if gone else RuntimeError):
            ways.land(0, 3, 0, 0, 3)
    else:
        how, ev = ways.land(0, 3, 0, 0, 3)
        assert how == "host" and isinstance(ev.fut.exception(timeout=30), LN.NotThrough if gone else RuntimeError)
        assert (ev.done(), ev.failed, ev.query()) == (not gone, not gone, False), "what has failed is over, what nobody can speak for never is"
        if gone:
            with pytest.raises(LN.NotThrough):
                ev.synchronize()
    if not gone:
        c.arena[HOST][3] = c.of[4]                            # (over: the row is somebody else's)
        late.make()
        assert (c.arena[HOST][3] == c.of[4]).all()


class Field:
    """A field of a V100's arena, whose copies wait in the card's queue."""

    def __init__(self, t, stream):
        self.t, self.stream = t, stream

    def __getitem__(self, rows):
        return SimpleNamespace(copy_=lambda what, non_blocking=False: self.stream.launch(self.t[rows], what))


def ingest(kind, stream):
    """A V100's landing with two slots in layer 0, as far as it comes until a copy fails. -> (it, its bytes, the order)"""
    ing, there = kind.__new__(kind), {k: np.zeros((4, 8), np.uint8) for k in A1.V100Ingest.FORM_FIELD_ORDER}
    ing.cap, ing.E, ing.dev, ing._fence, ing.stats, ing.log = {0: 2}, 8, torch.device("cuda:0"), {}, {"check_fail": 0}, lambda _s: None
    ing.owner, ing.state = {0: np.full(2, -1, np.int32)}, {0: np.zeros(2, np.int8)}
    ing.x = SimpleNamespace(view=lambda _l: {k: Field(t, stream) for k, t in there.items()}, read_slot=lambda _l, slot: {k: t[2 * slot: 2 * slot + 2] for k, t in there.items()})
    ing.X, ing.grouped = SimpleNamespace(NSH=2, V100ExpertsError=ValueError), True

    def some(fields):
        for k in ("w13", "w2"):
            stream.launch(fields[k], 7)
        raise RuntimeError("CUDA out of memory")

    ing.x.write_slot = lambda _l, slot, _raw, where="": some(ing.x.read_slot(0, slot))
    part = {k: 7 for k in ("w13", "w2")}                      # (the third field is not there: two copies are on their way by then)
    order = {"form": lambda: ing.ingest_form(0, 5, part, slot=1, stream=stream), "forms": lambda: ing.ingest_form_many(0, [(5, 1, part)], stream=stream),
             "native": lambda: ing.ingest_native(0, 5, {}, slot=1, stream=stream), "raw": lambda: ing.land_from(0, 5, some, slot=1, stream=stream)}
    return ing, there, order


@pytest.mark.parametrize("gone", [False, True], ids=["they can be waited for", "nobody can say when they are through"])
@pytest.mark.parametrize("which", ["raw", "form", "forms", "native"])
def test_a_v100s_landing_fails_half_way(card, which, gone):
    """RED before: where the arena keeps its memory the slot was free at once, and what came late lay in the next expert there."""
    late = Stream(gone)
    ing, there, order = ingest(RAW.V100RawIngest if which == "raw" else A1.V100Ingest, late)
    with pytest.raises(LN.NotThrough if gone else (RuntimeError, KeyError, RAW.V100IngestError, A1.V100IngestError)):
        order[which]()
    assert ing.free_slots(0) == ([0] if gone else [0, 1]) and int(ing.state[0][1]) == (RAW.LOST if gone else RAW.FREE) and ing.local_of(0, 5) is None
    if not gone:
        for t in there.values():                              # (free: the 5090 writes somebody else there)
            t[2:] = 9
        late.make()
        assert all((t[2:] == 9).all() for t in there.values())


def test_a_command_nobody_can_speak_for_is_never_answered(caplog):
    """.. and the ones behind it are."""
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(1, 8) // 8, np.int64), 1, 8, create=True)

    def land(_l, e, _r, _src, _ring):
        if e == 1:
            LN.wait_through(Stream(gone=True), "expert 1")
        if e == 2:
            raise RuntimeError("no")

    lane = LN.SeatLoader(board, 0, {LN.RING_MARLIN: np.zeros(64, np.uint8)}, land)
    seqs = board.post(0, [(0, e, 3, LN.RING_MARLIN, 0, 8, 1) for e in (1, 2, 3)])
    with caplog.at_level(logging.ERROR):
        [lane.poll() for _ in range(5)]
    assert [board.status(0, q)[0] for q in seqs] == [LN.PENDING, LN.FAIL, LN.DONE] and caplog.text.count("that row is nobody's from here on") == 1


def test_what_waits_for_the_other_card_is_never_answered_either():
    from flliper.srt.layers.moe import formhp_card_push as PUSH
    from flliper.srt.layers.moe import formhp_card_station as ST

    def gone(*_a):
        LN.wait_through(Stream(gone=True), "expert 1")

    done = SimpleNamespace(said=lambda *_a: LN.DONE, noted=lambda *_a: PUSH.CLEAR)
    for one in (ST.After(done, 0, 1, gone), PUSH.Out(done, (0, 3, 1), gone)):
        assert not one.query() and not one.query() and not one.why
