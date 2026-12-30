# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, every card's store (CPU only): five cards compute blocks of their own at the same time, and each of them has every expert of its blocks in its hands once a piece, byte for byte the one the tables name --
its own ones where they stand, the others out of RAM, out of a 3080, or sent by the card nobody can read -- straight into the ring where that lies in an arena the sender has a way into."""
from __future__ import annotations

import ctypes
import logging
import multiprocessing
import os
import random
import sys
import tempfile
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_pd_home as H  # noqa: E402
from flliper.srt import formhp_pd_store as S  # noqa: E402
from flliper.srt.formhp_pd_supply import CARD, OWN, PUSH, RAM, Supply  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, peer_tier  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_pd_supply_1228 import Share, routing  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

CARDS, BLOCKS, EXPERTS, NG, ND = 5, 7, 40, 24, 8
PER = NG + ND
CUT = {0: [0, 1, 6], 1: [2], 2: [3], 3: [4], 4: [5]}
#: upper blocks: a stage's room is taken from their rows; the first byte of a ring there (it runs over the border of two of them)
UPPER, RING_AT = 3, 37 * PER + 5


def tier_of(card):
    return TIER_HOST if card == 0 else peer_tier(card - 1)


def view(gu, down):
    return types.SimpleNamespace(w13=gu, w2=down, su13=gu, sv13=gu, su2=down, sv2=down)


class Later:
    """A copy that is through after a while."""

    def __init__(self, do, ms):
        self.do, self.at = do, time.monotonic() + ms / 1e3

    def query(self):
        if self.do is not None and time.monotonic() >= self.at:
            self.do()
            self.do = None
        return self.do is None

    def synchronize(self):
        while not self.query():
            time.sleep(1e-4)


class World:
    """Every card's arena, the tables, the cold file; a store, a giver and a landing memory a card."""

    def __init__(self, seed=0, lands=16):
        rng = random.Random(seed)
        self.share = Share(BLOCKS, EXPERTS, NG, ND, seed)
        self.arena = {c: np.random.default_rng(100 + c).integers(0, 255, (BLOCKS + UPPER, EXPERTS, PER), np.uint8) for c in range(CARDS)}
        self.tables = [torch.full((BLOCKS, EXPERTS), -1, dtype=torch.int64) for _ in range(3)]
        self.bytes = {}
        for b in range(BLOCKS):
            for e in range(EXPERTS):
                way = rng.choice([0, 1, 2, 3, 4, "ram", "ram", "ram", "ram"])
                if way == "ram":
                    self.tables[0][b, e], r = TIER_CPU, (e + 7) % EXPERTS
                    self.tables[2][b, e] = r
                    at = int(self.share.offs[b, r, 0])
                    self.bytes[b, e] = self.share.flat[at: at + PER].numpy()
                else:
                    self.tables[0][b, e], self.tables[1][b, e] = tier_of(way), EXPERTS - 1 - e
                    self.bytes[b, e] = self.arena[way][b, EXPERTS - 1 - e]
        self.depot = S.Depot.create(None, CARDS, BLOCKS, EXPERTS)
        S.who_writes(self.depot, types.SimpleNamespace(writes={(w, t): 12.0 for w in (2, 3) for t in (0, 1)}, takes=lambda w, t: True), [0, 1])
        self.depot.open(1, self.tables)
        self.word = np.zeros(1, np.int64)
        self.land = {c: H.Landing("", PER, lands, types.SimpleNamespace(t=torch.zeros(lands * PER, dtype=torch.uint8))) for c in range(CARDS)}
        self.pulled, self.ms = [], 0.0
        self.givers = {c: self.giver(c) for c in range(CARDS)}

    def giver(self, c):
        return S.Giver(self.depot, c, lambda *q: self.send(c, *q), sum=lambda b, r: S.digest([torch.from_numpy(self.arena[c][b, r].copy())[a] for a in (slice(NG), slice(NG, None))]))

    def layer(self, card, l):
        return self.arena[card].ctypes.data + l * EXPERTS * PER

    def post(self, card):
        rows = lambda b: types.SimpleNamespace(gu=torch.from_numpy(self.arena[card][b, :, :NG]), down=torch.from_numpy(self.arena[card][b, :, NG:]))   # noqa: E731
        return S.Post(self.depot, self.layer, rows, lambda b: {"gu": ("gu", 0, NG), "down": ("down", 0, ND)}, (NG, ND), lambda d, s, n: ctypes.memmove(d, s, n), self.word.ctypes.data)

    def send(self, card, b, r, asker, place, way):
        if way == S.RINGED:
            assert asker in (1, 2), "nobody has a way into that card's arena"
            do = lambda: self.post(card).write(b, r, asker, place)   # noqa: E731
        else:
            to = self.land[asker].block.t[place * PER: (place + 1) * PER]
            do = lambda: to.copy_(torch.from_numpy(self.arena[card][b, r].copy()))   # noqa: E731
        if self.ms:
            return Later(do, self.ms)
        do()

    def ring(self, me, slots):
        """The memory of a partner card's ring: a part of its arena, where the experts of the upper blocks lived. The host's is its own."""
        if me == 0:
            return torch.zeros(slots * PER, dtype=torch.uint8)
        return torch.from_numpy(self.arena[me].reshape(-1))[BLOCKS * EXPERTS * PER + RING_AT:][: slots * PER]

    def runs(self, me, open_=(0, 1)):
        def runs(seat, b, there, places):
            assert seat in open_ and seat != me - 1, "a card is read that cannot be, or by itself"
            self.pulled.append((me, seat, b, there))
            at = self.arena[seat + 1].ctypes.data + (b * EXPERTS + there) * PER
            return [(*places["w13"][:1], at, NG), (*places["w2"][:1], at + NG, ND)]
        return runs

    #: the seats whose arenas the others have mapped
    open = (0, 1)

    def store(self, me, link=None):
        paths = types.SimpleNamespace(ok=lambda a, b: b in self.open and a != b, runs=self.runs(me, self.open), v100={2, 3})
        arenas = {l: (self.layer(me, l), EXPERTS * PER) for l in range(BLOCKS + UPPER)} if me else {}
        store = S.StageStore(me, self.depot, here=self.share.rows_here, link=link, arenas=arenas, device="cpu", share=self.share, own=lambda b: ("own", b), bytes=(NG, ND), as_block=view, paths=paths, landing=self.land[me],
                             copy=lambda d, s, n: ctypes.memmove(d, s, n))
        store.fields = lambda _b: {"gu": ("gu", 0, NG), "down": ("down", 0, ND)}
        return store

    def stage(self, me, blocks, pieces=2, slots=12, wave=4, link=None, once=False):
        """Card ``me`` computes ``blocks`` -> its supply; every expert's bytes are looked at where the kernel would read them. ``once``: all pieces are one order, as a prompt that goes through all cards begins it."""
        store, met, now = self.store(me, link), [], [0]
        store.open_ring(slots, self.ring(me, slots))

        def kernel(_out, _x, block, where, _lanes):
            for e, s in where:
                met.append(e)
                if isinstance(block, tuple):
                    assert block == ("own", now[0]) and int(self.tables[0][now[0], e]) == tier_of(me) and int(self.tables[1][now[0], e]) == s
                else:
                    assert (torch.cat([block.w13[s], block.w2[s]]).numpy() == self.bytes[now[0], e]).all(), (me, now, e)
                    block.w13[s] = 0                         # (whoever reads the place again before the next one has come sees nothing)

        sup = self.last = Supply(store, kernel, lambda _b: EXPERTS, slots, wave)
        try:
            for piece in range(pieces):
                if not once or not piece:
                    sup.begin(list(blocks) * (pieces if once else 1))
                for now[0] in blocks:
                    met.clear()
                    sup.add(now[0], None, None, *routing(50, EXPERTS, 4, 10 * piece + now[0]))
                    assert sorted(met) == list(range(EXPERTS))
                if not once:
                    sup.end()
        finally:
            sup.end()
        return sup


@pytest.fixture
def world():
    made = []

    def make(*a, **k):
        w = World(*a, **k)
        made.append(w)
        [g.start() for g in w.givers.values()]
        return w

    yield make
    for w in made:
        [g.stop() for g in w.givers.values()]


@pytest.mark.parametrize("seed, ms", [(0, 0.0), (1, 0.0), (2, 0.4), (3, 1.0)])
def test_five_cards_at_once_have_every_expert_of_their_blocks(world, seed, ms):
    w = world(seed)
    w.ms, got, bad = ms, {}, []

    def run(c):
        try:
            got[c] = w.stage(c, CUT[c], pieces=3)
        except BaseException as exc:  # noqa: BLE001
            bad.append((c, exc))

    threads = [threading.Thread(target=run, args=(c,)) for c in CUT]
    [t.start() for t in threads], [t.join(60) for t in threads]
    assert not bad, bad
    for c, blocks in CUT.items():
        here = [int(t) for t in w.tables[0][blocks].flatten()]
        count = {OWN: here.count(tier_of(c)), RAM: here.count(TIER_CPU), CARD: sum(here.count(tier_of(o)) for o in (1, 2) if o != c), PUSH: sum(here.count(tier_of(o)) for o in (0, 3, 4) if o != c)}
        assert {k: got[c].total[k] for k in count} == {k: 3 * n for k, n in count.items()}, (c, "every way as often as the tables say")
        assert got[c].store.clock["written by others"] == (3 * count[PUSH] if c in (1, 2) else 0) and S.lies_in(got[c].store.arenas, w.layer(c, BLOCKS) + RING_AT, 12 * PER)[1:] == ([(BLOCKS + 1, 0, 9 * PER + 5)] if c else [])
    assert sum(g.gave for g in w.givers.values()) == sum(s.total[PUSH] for s in got.values()) and not any(g.failed for g in w.givers.values())


@pytest.mark.parametrize("me", [0, 1, 3])
@pytest.mark.parametrize("slots", [8, 12, 16])
def test_a_prompts_whole_order_names_every_block_once_a_piece(world, me, slots):
    """What comes for a piece comes again for the next ones, and as many pieces later as the ring has waves into the very same slot. RED before: experts that are alike in all of that were counted once for the landing memory,
    and the prompt ended with "experts are taken in another order than they were sent for" where a card had more pieces than waves."""
    w = world(1)
    sup = w.stage(me, CUT[me], pieces=7, slots=slots, once=True)
    here = [int(t) for t in w.tables[0][CUT[me]].flatten()]
    landed = sum(here.count(tier_of(o)) for o in (0, 3, 4) if o != me) if me not in (1, 2) else 0
    assert sup.total[PUSH] == 7 * sum(here.count(tier_of(o)) for o in (0, 3, 4) if o != me) and (landed or me == 1)


def test_the_stores_go_by_the_hosts_tables_of_this_prompt(world):
    w = world(5)
    w.stage(1, [2], pieces=1)
    b, e = 2, int((w.tables[0][2] == TIER_CPU).nonzero()[0])
    r = int(w.tables[2][b, e])
    w.tables[0][b, e], w.tables[1][b, e] = tier_of(3), 3                       # (an exchange between two prompts)
    w.arena[3][b, 3] = 7
    was, w.bytes[b, e] = w.bytes[b, e], w.arena[3][b, 3]
    with pytest.raises(AssertionError):
        w.stage(1, [2], pieces=1)                                              # MUTANT: nobody has written the tables anew
    assert w.depot.open(2, w.tables) == 2 and r >= 0 and was is not None
    w.stage(1, [2], pieces=1)


def test_a_card_that_cannot_send_is_said_at_once(world, caplog):
    w = world(0)

    def no(*_a):
        raise RuntimeError("no such row")

    w.givers[4].send = no
    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError, match="card 4 did not send block 2 expert .*refused"):
        w.stage(1, [2], pieces=1)
    assert "no such row" in caplog.text
    w.givers[4].send = lambda *q: w.send(4, *q)
    w.stage(1, [2], pieces=1)                                                  # (and the next piece finds everything as if nothing had been)


def test_the_hosts_wide_pieces_and_its_line_have_one_landing_memory(tmp_path, monkeypatch):
    """Whoever needs it first makes it, and it stands where the host's process looks for it (``formhp_landing.HERE``). RED before: the line made a second one under the same name, the partner cards wrote into the one they
    had mapped, and the host may have read the other."""
    from flliper.srt.layers.moe import formhp_landing as FL

    made = []

    class Memory:
        def __init__(self, path, per, slots):
            self.path, self.per, self.slots, self.block = path, per, slots, None
            open(path, "w").close()
            made.append(self)

    monkeypatch.setattr(S, "Landing", Memory), monkeypatch.setattr(S, "_MADE", {}), monkeypatch.setitem(FL.HERE, "landing", None)
    lanes = str(tmp_path / "lanes")
    line = S._landing(lanes, 0, PER, 8)                      # (the line comes first)
    assert FL.HERE["landing"] is line and line.path == S.landing_of(lanes, 0) == FL.landing_path(lanes) and S._landing(lanes, 0, PER, 8) is line
    wide = Memory(line.path, PER, 32)                        # (the wide pieces did)
    monkeypatch.setitem(FL.HERE, "landing", wide)
    assert S._landing(lanes, 0, PER, 8) is wide and os.path.exists(wide.path) and len(made) == 2
    other = S._landing(lanes, 2, PER, 8)                     # (a partner card's own is no affair of the host's)
    assert other.path != wide.path and S._landing(lanes, 2, PER, 8) is other and FL.HERE["landing"] is wide and len(made) == 3


def test_a_card_that_never_answers_ends_the_piece_and_keeps_its_place(world, monkeypatch, caplog):
    w = world(0)
    monkeypatch.setattr(S, "ANSWER_S", 0.3), monkeypatch.setattr("flliper.srt.layers.moe.formhp_landing.QUIET_S", 0.1)
    w.givers[3].stop()
    t0 = time.monotonic()
    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError, match="card 3 did not send .* within"):
        w.stage(0, [0], pieces=1)
    assert time.monotonic() - t0 < 5
    store = w.store(0)
    store.ahead([])
    assert w.land[0].kept, "he may write there yet: the place is nobody else's"
    w.givers[3].start()                                                        # (a card that comes back answers what it was asked meanwhile)
    t0 = time.monotonic()
    while w.land[0].kept and time.monotonic() - t0 < 5:
        store.ahead([])
    assert not w.land[0].kept
    w.stage(0, [0], pieces=1)


def test_a_card_that_writes_somebody_else_is_found_out(world):
    """Once a prompt a card that writes into this one's ring says the sum of a row it has written: the slot has to have the same. Not in every piece."""
    w = world(0)
    asked, sums, send = [], w.givers[0].sum, w.givers[0].send
    w.givers[0].sum = lambda b, r: asked.append((b, r)) or sums(b, r)
    w.stage(1, [2], pieces=3)
    assert len(asked) == 1
    w.givers[0].send = lambda b, r, *q: send(b, r ^ 1, *q)
    w.depot.open(2, w.tables)
    with pytest.raises(RuntimeError, match="card 0 has written other bytes into slot .* of this card's ring than its row"):
        w.stage(1, [2], pieces=1)
    w.givers[0].send = send
    w.depot.open(3, w.tables)
    w.stage(1, [2], pieces=1)
    assert len(asked) == 4                                   # (a wrong one is looked at twice)


def test_one_wrong_look_does_not_end_the_pipeline(world, caplog):
    """The sum that came was not the row's, the bytes are: a second question says so. The prompt goes on, and the log says it as an error. MUTANT (one look): the server has no pipeline until its next start."""
    w = world(0)
    asked, sums = [], w.givers[0].sum
    w.givers[0].sum = lambda b, r: asked.append((b, r)) or sums(b, r) + (len(asked) == 1)
    with caplog.at_level(logging.ERROR):
        w.stage(1, [2], pieces=2)
    assert len(asked) == 2 and w.last.store.compared >= {0} and len([m for m in caplog.messages if "a second look finds the same bytes on both sides" in m]) == 1


@pytest.mark.parametrize("late", [True, False])
def test_bytes_that_come_late_end_a_prompt_and_wrong_ones_the_pipeline(world, monkeypatch, late):
    """Late ones: whoever says that they are there is not to be trusted with the rest of this prompt, but the next one may be tried."""
    from flliper.srt.formhp_pd_stage import passes

    w, looks = world(0), []
    real = S.StageStore._digest
    monkeypatch.setattr(S.StageStore, "_digest", lambda self, c, behind: real(self, c, behind) + (looks.append(1) or len(looks) == 1 or not late))
    with pytest.raises(RuntimeError, match="other bytes into slot.*" + ("they came behind the word" if late else "")) as said:
        w.stage(1, [2], pieces=1)
    assert len(looks) == 2 and passes(said.value) == late


def test_the_first_expert_out_of_a_v100s_arena_is_compared_in_every_prompt(world):
    """The 5090 has it mapped (``formhp_card_direct``): nobody lays anything down or says anything, so the row's owner is asked for its sum, once a prompt."""
    w = world(4)
    w.open = (0, 1, 2, 3)
    sup = w.stage(0, [0, 3, 6], slots=16, wave=8)
    assert w.last.store.compared == {3, 4} and sup.total[PUSH] == 0 and {s for _me, s, _b, _there in w.pulled} == {0, 1, 2, 3}
    asked = [w.givers[c].gave for c in range(CARDS)]
    assert asked == [0] * CARDS, "a sum is no expert"
    was = w.runs
    w.runs = lambda me, open_: lambda seat, b, there, places, runs=was(me, open_): [(to, at + (EXPERTS * PER if seat == 3 else 0), n) for to, at, n in runs(seat, b, there, places)]
    w.depot.open(2, w.tables)
    with pytest.raises(RuntimeError, match="this card has read other bytes out of card 4's arena into slot"):
        w.stage(0, [0, 3, 6], slots=16, wave=8)


def test_a_ring_somebody_may_still_write_into_is_nobody_elses(world, monkeypatch):
    """The ring's memory goes back to the experts of the upper blocks when the stage is through: one late expert there, and a card would compute with him ever after."""
    w = world(0)
    monkeypatch.setattr(S, "ANSWER_S", 0.3)
    w.givers[3].stop()
    with pytest.raises(RuntimeError, match="still being written into this card's ring .*nobody else's"):
        w.stage(1, [2], pieces=1)
    monkeypatch.setattr(S, "ANSWER_S", 30.0)                                   # (from here on nobody is meant to be late)
    w.givers[3].start()
    w.last.store.over()                                                        # (he has answered: now it is)
    w.stage(1, [2], pieces=1)


def test_a_piece_given_up_leaves_nobody_writing(world):
    """MUTANT (the end does not wait for the others' last words): the marks are written over."""
    w = world(4)
    w.ms = 30.0
    store = w.store(1)
    store.open_ring(12, w.ring(1, 12))
    sup = Supply(store, lambda *_a: None, lambda _b: EXPERTS, 12, 4)
    sup.begin([2, 2, 2])
    t0 = time.monotonic()
    while not store._writing and time.monotonic() - t0 < 5:
        time.sleep(1e-3)
    assert store._writing
    sup.end()
    w.ring(1, 12)[:] = 7
    time.sleep(0.08)
    assert (w.ring(1, 12) == 7).all() and not store._writing


def half_way(w, late):
    """The host's card writes an expert's fields one by one and fails behind the second: those two copies are launched and not made yet. -> what makes them"""
    def copy(d, s, n):
        if len(late) == 2:
            raise RuntimeError("the card says no")
        late.append((d, s, n))

    of = {"a": ("gu", 0, 8), "b": ("gu", 8, 8), "c": ("gu", 16, 8), "d": ("down", 0, ND)}
    rows = lambda b: types.SimpleNamespace(**{f: torch.from_numpy(w.arena[0][b, :, at + (NG if part == "down" else 0):][:, :n]) for f, (part, at, n) in of.items()})   # noqa: E731
    post = S.Post(w.depot, w.layer, rows, lambda _b: of, (NG, ND), copy, w.word.ctypes.data)
    w.givers[0].send = lambda b, r, asker, place, _way: post.write(b, r, asker, place)
    return lambda: [ctypes.memmove(*late.pop(0)) for _ in range(len(late))]


@pytest.mark.parametrize("waits", [True, False], ids=["it waits for them", "MUTANT: it answers at once"])
def test_a_card_that_fails_half_way_answers_when_its_copies_are_through(world, waits):
    """The asker gives the piece up as soon as it hears, and the ring's memory goes back to the experts of the upper blocks. A byte that lands there later makes one of them somebody else, and nobody would say so."""
    w, late = world(0), []
    land, home = half_way(w, late), w.arena[1][BLOCKS:].copy()
    if waits:
        w.givers[0].settle = land
    with pytest.raises(RuntimeError, match=r"card 0 did not send block 2 expert \d+ \(refused\)"):
        w.stage(1, [2], pieces=1)
    w.last.store.close_ring()
    w.arena[1][BLOCKS:] = home                                # (they live there again)
    assert bool(late) != waits
    land()
    assert (w.arena[1][BLOCKS:] == home).all() == waits


def test_a_card_that_cannot_tell_whether_its_copies_are_through_does_not_answer(world, monkeypatch, caplog):
    """Then the ring's memory is nobody's: that is said, and the other questions are answered as ever."""
    monkeypatch.setattr(S, "ANSWER_S", 0.3)
    w = world(0)
    half_way(w, [])
    w.givers[0].settle = lambda: 1 / 0
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError, match="still being written into this card's ring .*nobody else's"):
        w.stage(1, [2], pieces=1)
    assert "card 0 cannot tell whether bytes are still on their way to card 1: ZeroDivisionError" in caplog.text and w.givers[0].thread.is_alive()


def test_nobody_is_asked_to_write_into_a_slot_the_card_still_reads(world):
    """The compute's host is ahead of its card: that a wave is launched does not mean that its slots are free. MUTANT (the question goes out at once): the wave before is read with other bytes."""
    w, late = world(6), []
    w.tables[0][2], w.tables[1][2] = TIER_HOST, torch.arange(EXPERTS)
    for e in range(EXPERTS):
        w.bytes[2, e] = w.arena[0][2, e]
    w.depot.open(2, w.tables)
    store, held = w.store(1), {}
    store.open_ring(12, w.ring(1, 12))

    class Reading:
        """The card is through with a wave a while after its launch, and reads its slots until then."""

        def __init__(self, was):
            self.was, self.at = was, time.monotonic() + 0.004

        def query(self):
            if self.was and time.monotonic() >= self.at:
                late.extend(e for e, s in self.was if (torch.cat([store.ring.w13[s], store.ring.w2[s]]).numpy() != w.bytes[2, e]).any())
                self.was = []
            return not self.was

        def synchronize(self):
            while not self.query():
                time.sleep(1e-4)

    sup = Supply(store, lambda _o, _x, _block, where, _l: held.update(now=list(where)), lambda _b: EXPERTS, 12, 4)
    sup._event = lambda: Reading(held["now"])
    sup.begin([2, 2])
    for piece in range(2):
        sup.add(2, None, None, *routing(50, EXPERTS, 4, piece))
    sup.end()
    [ev.synchronize() for ev in sup.read]
    assert store.clock["written by others"] == 2 * EXPERTS and not late


def test_a_card_says_what_came_over_which_way(world, caplog):
    w = world(1)
    w.ms = 0.5
    sup = w.stage(1, [2, 3], pieces=2)
    n, said = sup.total, sup.store.told()
    owners = {o: 2 * int((w.tables[0][[2, 3]] == tier_of(o)).sum()) for o in (0, 3, 4)}
    assert f"{n[RAM] + n[CARD] + n[PUSH]:.0f} experts came, 0 were left out, {n[OWN]:.0f} stood here" in said and all(f"written by card {o} " in said for o in owners)
    assert {o: by[0] for o, by in sup.store.by.items()} == owners and all(0.4 <= by[1] < 5000 for by in sup.store.by.values())
    assert said.endswith("; the first expert of cards 0, 3, 4 compared")
    here = S.Here(sup.store, w.givers[1])
    with caplog.at_level(logging.INFO):
        here.done(), here.done()
    assert caplog.text.count("STORE card 1:") == 1 and "it has given the others 0 experts" in caplog.text
    assert all(f"; {n} of them into another card's ring, each " in w.givers[o].told() for o, n in owners.items())
    sup.store.open_ring(12, w.ring(1, 12))
    assert sup.store.told() == "" and sup.store.by == {} and not sup.store.compared
    again = Supply(sup.store, lambda *_a: None, lambda _b: EXPERTS, 12, 4)                    # (the next prompt's stage makes one of its own, behind the opening. RED before: "-325 experts came")
    again.begin([3])
    again.add(3, None, None, *routing(50, EXPERTS, 4, 0))
    again.end()
    came = sum(again.total[k] for k in (RAM, CARD, PUSH))
    assert came and f"{came:.0f} experts came, 0 were left out, {again.total[OWN]:.0f} stood here" in sup.store.told()


def test_a_card_says_what_an_expert_takes_it_is_asked_for(monkeypatch):
    """The question waits until the card's thread runs, its launch takes a while, the copy stands behind the card's other work: three times, each of its own, by where the expert is laid."""
    now, through, depot = [5_000_000], [], S.Depot.create(None, CARDS, BLOCKS, EXPERTS)
    monkeypatch.setattr(S, "time", types.SimpleNamespace(monotonic_ns=lambda: now[0], monotonic=time.monotonic, sleep=time.sleep))

    def send(*_q):
        now[0] += 200_000
        return types.SimpleNamespace(query=lambda: bool(through))

    g = S.Giver(depot, 3, send, sum=lambda b, r: 7)
    depot.ask(3, 0, 1, 2, 5, 9, 0, S.PLACED)
    now[0] += 300_000
    assert g.look() and depot.said(3, 0, 1) == S.PENDING
    now[0] += 4_000_000
    through.append(True)
    depot.ask(3, 0, 2, 2, 5, 9, 0, S.SUMMED)
    depot.ask(3, 1, 1, 2, 5, 9, 0, S.RINGED)
    assert not g.look() and [depot.said(3, *q) for q in ((0, 1), (0, 2), (1, 1))] == 3 * [S.DONE] and depot.asks[3, 0, 2, 6] == 7 and g.gave == 2
    assert g.told() == ("; 1 of them into another card's ring, each 0.00 ms until the question was seen, 0.20 until the copy was with the card, 0.00 until it was through"
                        "; 1 of them into a V100's landing area, each 0.30 ms until the question was seen, 0.20 until the copy was with the card, 4.20 until it was through")
    assert g.told() == "" and g.gave == 2                    # (the next prompt begins anew)


def test_a_line_opened_anew_goes_on_behind_the_questions_of_the_last_one(world):
    w = world(1)
    w.stage(2, [3], pieces=1)
    [g.stop() for g in w.givers.values()]
    w.givers.update({c: w.giver(c) for c in range(CARDS)})
    [g.start() for g in w.givers.values()]
    w.stage(2, [3], pieces=2)


def test_a_giver_hardly_looks_while_no_line_is_open(world, monkeypatch):
    w, looks = world(1), [0]
    look = w.givers[4].look

    def counted():
        looks[0] += 1
        return look()

    w.givers[4].look = counted
    w.depot.shut()
    time.sleep(0.1)
    looks[0], t0 = 0, time.monotonic()
    time.sleep(0.3)
    idle, took = looks[0], time.monotonic() - t0             # (a busy machine sleeps longer than it was asked to)
    w.depot.open(2, w.tables)
    looks[0], t0 = 0, time.monotonic()
    time.sleep(0.3)
    assert idle <= took / S.IDLE_S + 2 and looks[0] / (time.monotonic() - t0) > 5 * max(1, idle) / took
    w.stage(1, [2], pieces=1)


# ---- who has the link ------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_fast_cards_load_one_after_the_other_and_a_v100_beside_them():
    depot, both, alone, log = S.Depot.create(None, CARDS, 1, 1), [0], [0], []
    lock, now = threading.Lock(), set()

    def card(i, fast):
        link = S.Link(depot, i, fast)
        for _ in range(25):
            link.take()
            with lock:
                now.add(i)
                busy = [c for c in now if c < 3]
                both[0] += len(busy) > 1
                alone[0] += 1
            over = time.monotonic() + 0.002

            def through(i=i, over=over):
                if time.monotonic() < over:
                    return False
                with lock:
                    now.discard(i)
                return True

            if fast:
                link.give(through)
            else:
                while not through():
                    time.sleep(1e-4)
        log.append((i, link.waves, link.wait_ms))

    threads = [threading.Thread(target=card, args=(i, i < 3)) for i in range(CARDS)]
    t0 = time.monotonic()
    [t.start() for t in threads], [t.join(30) for t in threads]
    assert len(log) == CARDS and both[0] <= 0.05 * alone[0], (both, alone)
    assert time.monotonic() - t0 > 3 * 25 * 0.002 * 0.8 and {i: n for i, n, _ms in log if n} == {0: 25, 1: 25, 2: 25}, "the V100s take no turn"


def test_who_stands_still_goes_first_and_nobody_waits_for_one_who_is_gone(monkeypatch):
    depot, clock = S.Depot.create(None, 3, 1, 1), [1_000_000_000]
    a, b = (S.Link(depot, i, True, clock=lambda: clock[0]) for i in (0, 1))
    a.how[:] = S.NOW
    a.want[0], a.word[0] = clock[0] - 5000, clock[0]
    a.want[1], a.word[1] = clock[0] - 9000, clock[0]
    assert not a._first(clock[0]) and b._first(clock[0]), "who asked first"
    a.how[0] = S.DRY
    assert a._first(clock[0]) and not b._first(clock[0]), "but before him who computes nothing meanwhile"
    a.how[0], a.how[1] = S.NOW, S.LATER
    assert a._first(clock[0]) and not b._first(clock[0]), "and last what is not needed yet"
    a.has[0], a.want[0], a.how[:] = 1, 0, S.NOW
    assert not b._first(clock[0])
    assert not b._first(clock[0] + int(2 * S.ALIVE_S * 1e9)), "card 0 loads: its thread may be held up for a moment"
    assert b._first(clock[0] + int(2 * S.HELD_S * 1e9)), "card 0 has said nothing since: it is gone"
    a.has[0], a.want[0] = 0, clock[0] - 10000
    assert not b._first(clock[0]) and b._first(clock[0] + int(2 * S.ALIVE_S * 1e9)), "who only waits is gone sooner"


def test_a_card_whose_compute_waits_loads_wave_behind_wave_and_what_can_wait_fills_the_gaps():
    """Card 0 stands still from wave to wave, card 1 (a 3080) and card 3 (a V100) have experts move in that nobody needs yet: they come behind it. MUTANT (card 0 says that it goes on only when its wave is through):
    somebody else slips in after every one of its waves. No time is compared: a wave of card 0 is through when the card has asked for the next one, and by their clock nobody is ever silent for long. So a thread that a
    busy machine wakes late leaves no gap that is nobody's fault."""
    depot, log, lock, begun, in_vain = S.Depot.create(None, CARDS, 1, 1), [], threading.Lock(), threading.Event(), []

    def card(i, n, later):
        link = S.Link(depot, i, i < 3, urgent=lambda: not later, clock=lambda: 10**9)
        if later:
            begun.wait(30)
        for k in range(n):
            link.take(later=later)
            with lock:
                log.append(i)
            begun.set()
            until = time.monotonic() + 5

            def through(last=k == n - 1, until=until):
                if last or later or link.want[i]:
                    return True
                if time.monotonic() < until:
                    return False
                in_vain.append(k)
                return True

            link.give(through)
            if in_vain:
                return

    threads = [threading.Thread(target=card, args=a, daemon=True) for a in ((0, 20, False), (1, 6, True), (3, 6, True))]
    [t.start() for t in threads], [t.join(30) for t in threads]
    assert not in_vain, "card 0 does not say while its wave is on the link that it goes on"
    assert log[:20] == [0] * 20 and sorted(log[20:]) == [1] * 6 + [3] * 6, log


# ---- the rows of a stage's blocks --------------------------------------------------------------------------------------------------------------------------------------
class File(Share):
    def __init__(self, paged=0):
        super().__init__(BLOCKS, 1024, NG, ND, 1)
        self.spans, self.size, pitch = None, int(self.flat.numel()), PER
        self.held_back = {(b, r) for b in range(BLOCKS) for r in range(1024 - paged, 1024)}
        self.layout = {"regions": {b: (b * 1024 * pitch, 1024, (NG,), (ND,), pitch) for b in range(BLOCKS)}, "paged": paged}


@pytest.fixture
def pins(monkeypatch):
    from flliper.srt.layers.moe import formhp_peer_cold as pc

    monkeypatch.setattr(S, "_PINNED", {})
    monkeypatch.setattr(pc, "paged_from", lambda _regions: {b: 512 for b in range(BLOCKS)} if pins_paged[0] else {})
    pins_paged[0] = False
    return []


pins_paged = [False]


def test_a_card_has_the_rows_of_its_own_blocks_page_locked_once(pins):
    f = File()
    assert not S.rows_here(f).any(), "nothing is registered: no card may read a row by itself"
    for _ in range(2):
        got = S.pin_blocks(f, [2, 5], lambda p, n: pins.append((p - f.base_ptr(), n)) or True)
    assert pins == [(2 * 1024 * PER, 1024 * PER), (5 * 1024 * PER, 1024 * PER)] and got.gib == 0 and not got.refused
    here = S.rows_here(f)
    assert here[2].all() and here[5].all() and not here[[0, 1, 3, 4, 6]].any()
    f.spans = [(0, f.size)]
    assert S.rows_here(f).all() and S.pin_blocks(f, [1], None).gib == 0, "a process that has the whole file has nothing to do"


def test_a_process_that_registered_the_file_when_it_opened_it_reads_every_row_by_itself(pins, caplog):
    """A card of GGUF experts: nobody has asked for its ranges since (``spans``). MUTANT: its driver is asked for a part of what it has, refuses, and every row comes through the landing memory. Rows that may be paged out do all
    the same."""
    f = File(paged=512)
    f.pinned = True
    with caplog.at_level(logging.WARNING):
        got = S.pin_blocks(f, [1, 2], lambda p, n: pins.append(n))
    assert pins == [] and got.refused == () and "NOT blocks" not in caplog.text
    here = S.rows_here(f)
    assert here[:, :512].all() and not here[:, 512:].any()
    f.pinned = False                                         # (one range was refused: what it has is not known, and each block is asked for)
    assert not S.rows_here(f).any() and S.pin_blocks(f, [1], lambda p, n: pins.append(n)).refused == (1,)


def test_what_is_refused_or_may_be_paged_out_comes_through_the_landing_memory(pins, caplog):
    pins_paged[0] = True
    f = File(paged=512)
    with caplog.at_level(logging.WARNING):
        got = S.pin_blocks(f, [1, 2], lambda p, n: pins.append(n) or len(pins) == 1)
    assert pins[0] == 512 * PER and got.refused == (2,) and "NOT blocks [2]" in caplog.text
    here = S.rows_here(f)
    assert here[1, :512].all() and not here[1, 512:].any() and not here[2].any()


# ---- between processes -------------------------------------------------------------------------------------------------------------------------------------------------
def _other(lanes, card, arena, ready, over):
    from flliper.srt import formhp_pd_store as S2

    depot, mail = S2.Depot.attach(S2.depot_path(lanes)), S2.Landings(lanes, PER)
    g = S2.Giver(depot, card, lambda b, r, asker, place, way: mail.place(asker, place).copy_(torch.from_numpy(arena[b, r].copy())) is None or None,
                 sum=lambda b, r: S2.digest([torch.from_numpy(arena[b, r].copy())[a] for a in (slice(NG), slice(NG, None))]))
    g.start()
    ready.set()
    over.wait(60)
    g.stop()


def test_a_card_of_another_process_sends_its_rows():
    lanes = os.path.join(tempfile.mkdtemp(dir="/dev/shm" if os.path.isdir("/dev/shm") else None), "lanes")
    ctx = multiprocessing.get_context("spawn")
    ready, over = ctx.Event(), ctx.Event()
    w = World(3)
    w.depot = S.Depot.create(S.depot_path(lanes), CARDS, BLOCKS, EXPERTS)
    w.depot.open(1, w.tables)
    w.land[1] = H.Landing(S.landing_of(lanes, 1), PER, 8)
    p = ctx.Process(target=_other, args=(lanes, 4, w.arena[4], ready, over), daemon=True)
    p.start()
    givers = [w.giver(c) for c in (0, 3)]
    try:
        assert ready.wait(60)
        [g.start() for g in givers]
        sup = w.stage(1, [2, 4], pieces=2)
        assert sup.total[PUSH] == 2 * sum(int((w.tables[0][[2, 4]] == tier_of(c)).sum()) for c in (0, 3, 4)) and S.landing_of(lanes, 0) == H.landing_path(lanes)
    finally:
        over.set(), [g.stop() for g in givers], p.join(20)


# ---- out of what a card's process has ----------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("v100", [False, True], ids=["a 3080", "a V100"])
def test_a_stage_with_the_real_rows_of_small_experts(tmp_path, monkeypatch, pins, v100):
    """The checkpoint's own row form (EXL3) through the real wiring: what a partner's process notes of itself at the boot, the cold file, the host's arena behind the host's giver. The host has a way into the 3080's
    arena and none into the V100's. Before all that the rehearsal, where nobody else is there."""
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.expfmt.formats import exl3 as FX
    from flliper.srt.expfmt.kernel_impl import exl3_arena as XA
    from flliper.srt.expfmt.kernel_impl import exl3_cpu as xc
    from flliper.srt.expfmt.kernel_impl import exl3_rows as R
    from flliper.srt.layers.moe import formhp_bufswap_peer as BP
    from flliper.srt.layers.moe import formhp_lent_stage as LS
    from flliper.srt.layers.moe import formhp_peer_cold as pc
    from flliper.srt.layers.moe import formhp_swap_direct as sd
    from flliper.srt.layers.moe import formhp_transport as tr
    from test_formhp_exl3_format_1121 import _ckpt

    layers, experts, me = 2, 10, 3 if v100 else 1
    _ckpt(str(tmp_path / "ck"), {b: (3, 3) for b in range(layers)})
    ef.activate_from_checkpoint(str(tmp_path / "ck"))
    try:
        h, i = FX.cpu_geometry()
        g, book = torch.Generator().manual_seed(17), FX.boot_codebook()
        rows = [[xc.synthetic_rows(h, i, 3, 3, g, book) for _ in range(experts)] for _ in range(layers)]
        ng, nd = int(rows[0][0].gu.numel()), int(rows[0][0].down.numel())
        share = Share(layers, experts, ng, nd, 0)
        share.held_back, share.spans, share.size = {(0, 3)}, None, int(share.flat.numel())
        share.layout = {"regions": {b: (b * experts * (ng + nd), experts, (ng,), (nd,), ng + nd) for b in range(layers)}}
        for b in range(layers):
            for e in range(experts):
                at = int(share.offs[b, e, 0])
                share.flat[at: at + ng], share.flat[at + ng: at + ng + nd] = rows[b][e].gu.view(torch.uint8).flatten(), rows[b][e].down.view(torch.uint8).flatten()
        arena = {b: R.block_from_rows(torch.stack([r.gu for r in rows[b]]), torch.stack([r.down for r in rows[b]]), h, i, 3, 3, book) for b in range(layers)}
        tier, slot, row = (torch.full((layers, experts), -1, dtype=torch.int64) for _ in range(3))
        for b in range(layers):                              # (row e = expert e everywhere: a third in RAM, some here, some on the host's card)
            for e in range(experts):
                if e % 3 == 0:
                    tier[b, e], row[b, e] = TIER_CPU, e
                else:
                    tier[b, e], slot[b, e] = tier_of(me if e % 3 == 1 else 0), e
        # what the boot has noted in the partner's process: its layers, one of them (the last) where the room will be
        room, names = torch.zeros(4 * (ng + nd) + 4096, dtype=torch.uint8), [(f, n) for f, n in sd._field_params() if f in XA.FIELDS]
        assert sorted(f for f, _n in names) == sorted(XA.FIELDS)
        mods = {b: types.SimpleNamespace(**{n: getattr(arena[b], f) for f, n in names}) for b in range(layers)}
        mods[layers] = types.SimpleNamespace(_formhp_direct_arena=types.SimpleNamespace(handle=(int(room.data_ptr()), 0, int(room.numel()))))
        far = types.SimpleNamespace(ok=lambda a, b: False, writes={}, takes=lambda w, t: False, _far=lambda seat, l, f, s: int(room.data_ptr()) if (seat, l, f, s) == (me - 1, layers, "w13", 0) else 1 / 0)
        data = types.SimpleNamespace(mailbox=types.SimpleNamespace(path=str(tmp_path / "mailbox"), bar=types.SimpleNamespace(paths=far)))
        monkeypatch.setattr(LS, "HERE", {"mods": mods, "map": types.SimpleNamespace(host_tables=lambda: (tier, slot, row)), "tier": tier_of(me), "data": None})
        monkeypatch.setitem(pc.SHARE, "share", share), monkeypatch.setattr(S, "_MADE", {}), monkeypatch.setattr(S, "_KEPT", {})
        monkeypatch.setattr(tr, "register_host_range", lambda p, n: pins.append(n) or True)
        seen, now, wrong = [], [0], []

        def kernel(_out, _x, block, where, _lanes):
            for e, s in where:
                seen.append(e)
                wrong.extend((now[0], e, f) for f in XA.FIELDS if not torch.equal(getattr(block, f)[s], getattr(arena[now[0]], f)[e]))

        def stage(here, blocks):
            here.store.open_ring(4, memory=room[64: 64 + 4 * (ng + nd)])
            sup = Supply(here.store, kernel, lambda _b: experts, 4, 2)
            sup.begin(blocks)
            for now[0] in blocks:
                seen.clear()
                sup.add(now[0], None, None, *routing(30, experts, 3, now[0]))
                assert sorted(seen) == list(range(experts))
            sup.end()
            here.done()
            return sup

        alone = S.stage_here([0], alone=True)
        sup = stage(alone, [0])
        assert alone.giver is None and sup.total[PUSH] == 0 and {e for _b, e, _f in wrong} == {2, 5, 8} and not S._KEPT, "some row stands in for an expert of a card that is not there"
        wrong.clear()
        LS.HERE["data"] = data
        lanes = BP.paths_for(str(tmp_path / "mailbox"))["lanes"]
        depot = S.Depot.create(S.depot_path(lanes), CARDS, layers, experts)
        S.who_writes(depot, far, [0, 1])
        here, host = S.stage_here([0]), S.partner_store(0, device="cpu", lanes_path=lanes, share=share, blocks_of=arena.__getitem__, blocks=[0], paths=far, depot=depot, slots=4)
        for prompt in (1, 2):
            depot.open(prompt, (tier, slot, row))
            assert S.stage_here([0, 1]) is here, "made once"
            sup = stage(here, [0, 1])
            depot.shut()
            assert not wrong and sup.total[PUSH] == 6 and sup.total[RAM] == 8 and here.store.clock["paged rows"] == prompt and host.giver.gave == 6 * prompt and not host.giver.failed
            assert here.store.clock["written by others"] == (0 if v100 else 6 * prompt)
        assert len(pins) == 2 and here.store.me == me, "each block's rows once in this process, whoever asks"
        here.close(), host.close()
    finally:
        ef.set_current(None)
        FX.set_boot_checkpoint(None)


def test_what_a_piece_brings_to_every_card():
    tier = np.full((3, 10), TIER_CPU)
    tier[0, :4] = [TIER_HOST, peer_tier(0), peer_tier(1), peer_tier(2)]
    tier[1, :2] = peer_tier(0)
    got = S.balance([tier], {0: [0], 1: [1, 2]}, lambda reader, source: source in (1, 2), 10**9)
    assert got[0] == {OWN: 1, RAM: 6, CARD: 2, PUSH: 1} and got[1] == {OWN: 2, RAM: 18, CARD: 0, PUSH: 0}
