# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, experts that stay on the card that computes their blocks for the length of a prompt: the supply brings each of them once (``formhp_pd_supply.Supply.keep``), the room gets their slots empty bit by bit and has everybody
who made room home again whenever a prompt ends (``formhp_pd_room.Leaving``, ``Stock``), the store's questions outlive their places in the lane, and the plan looks at every cut and every width (``formhp_pd_plan.staying``)."""
import os
import threading
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch
from test_formhp_pd_room_1228 import KIB, L, PLAN, Rig, ckpt, rig, scribble  # noqa: F401
from test_formhp_pd_supply_1228 import HID, Toy, routing, want
from test_formhp_vramledger_1029 import _store  # noqa: F401

from flliper.srt import formhp_pd_plan as P
from flliper.srt import formhp_pd_room as R
from flliper.srt import formhp_pd_store as ST
from flliper.srt import formhp_pd_supply as S
from flliper.srt import formhp_pd_tools as T
from flliper.srt.formhp_pd_plan import Segment
from flliper.srt.formhp_pd_supply import CARD, KEPT, OWN, PUSH, RAM, Supply
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


# ---- the supply ----------------------------------------------------------------------------------------------------------------------------------------
def supply(toy, slots, wave, stay):
    toy.open_ring(slots + stay)
    toy.stays_from = slots
    sup = Supply(toy, toy.kernel, lambda _b: toy.experts, slots, wave)
    sup.keep(slots, stay)
    return sup


def compute(sup, toy, b, seed, rows=40, k=3, of=None):
    ids, w = routing(rows, toy.experts, k, seed, of)
    x, out = torch.randn((rows, HID), generator=torch.Generator().manual_seed(b)), torch.zeros((rows, HID))
    toy.log = []
    sup.add(b, out, x, ids, w)
    assert torch.allclose(out, want(toy, b, x, ids, w), atol=1e-4)


@pytest.mark.parametrize("stay", [0, 5, 21, 200])
def test_who_stays_comes_once_a_prompt_and_the_sums_are_the_same(stay):
    """Four pieces through blocks 0, 1 and, in turn, 2 and 3, as a card with two runs of blocks computes them."""
    toy = Toy(4, 13, 3, slow=0.0002)
    sup, order = supply(toy, 8, 4, stay), [0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 2, 3]
    brought, bring = [], toy.bring
    toy.bring = lambda wave, after: (brought.extend(wave), bring(wave, after))[1]
    sup.begin(order)
    for i, b in enumerate(order):
        compute(sup, toy, b, i)
        assert sorted(toy.log) == list(range(13))
    sup.end()
    far = [k for k, w in toy.way.items() if w != OWN]
    n = {k: sum((c.block, c.expert) == k for c in brought) for k in far}
    once = [k for k in far if n[k] == 1]
    assert len(once) == min(stay, len(far)) and all(n[k] == 4 for k in far if k not in once)
    assert sup.total[KEPT] == 3 * len(once) and sup.total["pieces"] == 1 and sum(sup.total[k] for k in (OWN, KEPT, RAM, CARD, PUSH)) == 16 * 13
    if 0 < stay < len(far):                                  # (what comes again and again comes from card to card, as far as it goes)
        assert {toy.way[k] for k in once} <= {PUSH, RAM} or all(k in once for k in far if toy.way[k] != CARD)
    slots = [c.slot for c in brought if c.slot >= 8]
    assert slots == sorted(slots) and len(set(slots)) == len(slots)                             # (whoever clears them for the prompt goes the same way)


def test_the_next_prompt_s_copies_wait_for_whoever_reads_who_had_stayed():
    """The last pieces had no wave of their own: the newest compute is theirs all the same. MUTANT (the last wave's): the next prompt writes into slots that are still read."""
    toy = Toy(2, 13, 6, ways=(RAM,))
    sup = supply(toy, 4, 2, 26)
    n = [0]
    sup._event = lambda: n.__setitem__(0, n[0] + 1) or n[0]
    seen = []
    bring = toy.bring
    toy.bring = lambda wave, after: (seen.append(after), bring(wave, after))[1]
    sup.begin([0, 1] * 3)
    for i, b in enumerate([0, 1] * 3):
        compute(sup, toy, b, i)
    last = n[0]
    sup.end()
    assert sup.newest == last + 1 and seen == [None] * len(seen)
    toy.open_ring(30)
    seen.clear()
    sup.begin([0, 1] * 2)
    for i, b in enumerate([0, 1] * 2):
        compute(sup, toy, b, i)
    sup.end()
    assert seen and set(seen) == {last + 1}


def test_of_every_block_as_many_stay():
    toy = Toy(4, 13, 3, ways=(RAM,))
    sup = supply(toy, 8, 4, 22)
    sup.begin([0, 1, 2, 3] * 2)
    each = [len(sup.kept[4 + b]) for b in range(4)]
    for i, b in enumerate([0, 1, 2, 3] * 2):
        compute(sup, toy, b, i)
    sup.end()
    assert sorted(each) == [5, 5, 6, 6]


def test_the_loader_waits_for_nobody_where_everybody_stays():
    """The whole prompt's list is through before the first block is computed: what is there does not turn."""
    toy = Toy(5, 13, 1, ways=(RAM, CARD))
    sup = supply(toy, 4, 2, 65)
    sup.begin(list(range(5)) * 3)
    t0 = time.monotonic()
    while len(sup.came) < len(sup.waves):
        assert time.monotonic() - t0 < 20
        time.sleep(1e-3)
    assert len(toy.owner) == 65
    for i, b in enumerate(list(range(5)) * 3):
        compute(sup, toy, b, i)
    sup.end()


def test_one_nobody_asks_for_comes_if_he_stays(monkeypatch):
    """A later piece asks for him; and where he does not, it is no lane too few. (The first piece's routing is known long before the last wave comes.)"""
    monkeypatch.setattr(S, "MANY", 2)
    toy = Toy(1, 13, 2, ways=(RAM,), slow=0.02)
    sup = supply(toy, 4, 2, 13)
    sup.begin([0, 0, 0])
    compute(sup, toy, 0, 0, of=range(4))
    compute(sup, toy, 0, 1)
    compute(sup, toy, 0, 2, of=range(9, 13))
    sup.end()
    assert sup.total["left out"] == 0 and sup.total[RAM] == 13


def test_a_prompt_that_breaks_off_and_the_next_one():
    """In the middle of the loading: nothing comes late, and the next order finds slots that are its own."""
    toy = Toy(3, 13, 4, slow=0.002)
    sup = supply(toy, 4, 2, 20)
    sup.begin([0, 1, 2] * 3)
    compute(sup, toy, 0, 0)
    sup.end()
    n = len(toy.owner)
    time.sleep(0.05)
    assert len(toy.owner) == n and sup.thread is None
    toy.open_ring(24)
    sup.begin([0, 1, 2] * 2)
    for i, b in enumerate([0, 1, 2] * 2):
        compute(sup, toy, b, i)
    sup.end()


def test_the_loader_comes_into_a_slot_when_it_is_clear():
    toy, asked, may = Toy(2, 13, 5, ways=(RAM,)), [], threading.Event()
    sup = supply(toy, 4, 2, 26)

    def clear(end, over):
        asked.append(end)
        while end > 4 + 13 and not may.is_set() and not over():
            time.sleep(1e-3)

    toy.clear = clear
    sup.begin([0, 1, 0, 1])
    compute(sup, toy, 0, 0)
    assert all(s < 17 for s in toy.owner)
    may.set()
    for i, b in enumerate([1, 0, 1]):
        compute(sup, toy, b, i)
    sup.end()
    assert asked == sorted(asked) and asked[-1] == 30
    may.clear()
    toy.open_ring(30)
    sup.begin([0, 1, 0, 1])                                  # (.. and one that never is clear does not hold whoever gives up)
    sup.end()


# ---- the room ------------------------------------------------------------------------------------------------------------------------------------------
class Block:
    """``PinnedBlock`` without a driver."""

    def __init__(self, n, pinned=True):
        self.t, self.nbytes, self.pinned, self.gone = torch.zeros(n, dtype=torch.uint8), n, pinned, False
        self.ptr = int(self.t.data_ptr())

    def release(self):
        self.gone = True


GU, DOWN = 7 * KIB, 5 * KIB                                  # (slots of the ring need not be as large as a row)


def with_stock(w, monkeypatch, nbytes=1 << 30, piece=256 * KIB):
    monkeypatch.setattr(R, "STOCK_PIECE", piece)
    monkeypatch.setattr(R, "STOCK_LEAVES", 0.0), monkeypatch.setattr(R, "STOCK_AIR", 0.0), monkeypatch.setattr(R, "STOCK_ENDS", 0.0)
    want = sum(R.row_bytes(w.layers[l]) * len(w.live(l)) for l in range(4, L)) * 5 // 4
    w.card.stock = R.Stock(Block, lambda: nbytes, lambda: nbytes)
    w.card.stock.fill(min(want, nbytes))
    return w.card.stock


def staying_room(w, slots, turns=4):
    sizes = lambda n: {"work": 60 * KIB, "weights": 90 * KIB, "ring": (turns + n) * (GU + DOWN)}  # noqa: E731
    n = R.places(w.card, R.giving(PLAN, sorted(w.layers)), sizes, slots)
    return n, R.rooms(PLAN, sizes(n), 1, here=w.card, late=R.Late("ring", lambda a, b: T.slot_of(a, b, turns, turns + n, GU, DOWN)))


def fill(room, slot, slots, byte):
    ring = room["ring"]
    ring[slot * GU: (slot + 1) * GU] = byte
    ring[slots * GU + slot * DOWN: slots * GU + (slot + 1) * DOWN] = byte


@pytest.mark.parametrize("v100", [False, True])
@pytest.mark.parametrize("upto", [0, 1, 3, 9])
def test_everybody_who_made_room_is_home_wherever_a_prompt_ends(rig, monkeypatch, v100, upto):
    """``upto``: so many tenths of the slots have been filled when it ends (9 = all of them)."""
    w = rig(v100=v100)
    stock = with_stock(w, monkeypatch)
    slow = w.card.home.copy
    w.card.home.copy = lambda *a: (time.sleep(2e-4), slow(*a))[1]
    n, room = staying_room(w, 10_000)
    assert n > 20 and stock.lent and any(isinstance(s, R.Leaving) for s in room.shelves) and room.owes == 0
    room["work"].fill_(3), room["weights"].fill_(4)
    leaving = next(s for s in room.shelves if isinstance(s, R.Leaving))
    when = [leaving._when(i) for i in range(len(leaving.who))]
    for slot in range(4 + (n if upto == 9 else n * upto // 10)):
        if slot >= 4:
            room.clear(slot + 1)
            assert leaving.left >= sum(w <= slot for w in when)
        fill(room, slot, 4 + n, slot % 251)
    R.give_back(room)
    assert w.as_ever() and not stock.lent and room.home["gib"] == 0.0
    R.give_back(room)


def test_a_slot_is_not_clear_before_who_lives_there_has_left(rig, monkeypatch):
    w = rig()
    with_stock(w, monkeypatch)
    n, gate, copy = 0, threading.Event(), w.card.home.copy
    main = threading.get_ident()
    w.card.home.copy = lambda *a: (threading.get_ident() == main or gate.wait(20), copy(*a))[1]
    n, room = staying_room(w, 10_000)
    got = []
    t = threading.Thread(target=lambda: (room.clear(4 + n), got.append(True)))
    t.start()
    time.sleep(0.05)
    assert not got
    room.clear(4 + n, lambda: True)                          # (nobody asks any more: whoever gives a prompt up does not wait)
    gate.set(), t.join(20)
    assert got
    scribble(room)
    leaving = next(s for s in room.shelves if isinstance(s, R.Leaving))
    R.give_back(room)
    assert w.as_ever()
    leaving.left = 0                                         # (whoever asks behind the way home hears that, not nothing)
    with pytest.raises(RuntimeError, match="on its way back"):
        leaving.clear(4 + n, lambda: False)


def test_a_copy_that_fails_is_said_to_who_waits_and_nobody_is_lost(rig, monkeypatch):
    w = rig()
    with_stock(w, monkeypatch)
    main, copy, seen = threading.get_ident(), w.card.home.copy, []

    def fails(*a):
        if threading.get_ident() != main:
            seen.append(1)
            if len(seen) == 20:
                raise RuntimeError("the driver says no")
        return copy(*a)

    w.card.home.copy = fails
    n, room = staying_room(w, 10_000)
    with pytest.raises(RuntimeError, match="the driver says no"):
        for slot in range(4, 4 + n):
            room.clear(slot + 1)
            fill(room, slot, 4 + n, 7)
    w.card.home.copy = copy
    R.give_back(room)
    assert w.as_ever()


def test_no_more_stay_than_find_a_place_in_ram(rig, monkeypatch):
    """Who would have to be read back from the disk for it stays where he is: none more than for a stage without them."""
    w = rig()
    n0, room = staying_room(w, 10_000)                       # (no stock at all)
    reads = room.owes
    R.give_back(room)
    with_stock(w, monkeypatch, nbytes=600 * KIB)
    n1, room = staying_room(w, 10_000)
    assert room.owes <= reads + max(R.row_bytes(w.layers[l]) * len(w.live(l)) for l in range(4, L))
    R.give_back(room)
    with_stock(w, monkeypatch)
    n2, room = staying_room(w, 10_000)
    assert 0 <= n0 < n1 < n2 and room.owes == 0
    R.give_back(room)
    assert staying_room(w, 7)[0] == 7
    R.give_back(w.card.out)
    assert w.as_ever()


def test_a_card_that_kept_too_little_reads_the_others_back(rig, monkeypatch):
    """The RAM went back between the plan and the prompt."""
    w = rig()
    with_stock(w, monkeypatch, nbytes=256 * KIB)
    slots = w.card.most(range(4, L)) // (GU + DOWN) - 20
    room = R.rooms(PLAN, {"work": 60 * KIB, "ring": slots * (GU + DOWN)}, 1, here=w.card, late=R.Late("ring", lambda a, b: T.slot_of(a, b, 4, slots, GU, DOWN)))
    assert room.owes > 0
    room.clear(slots)
    scribble(room)
    R.give_back(room)
    assert w.as_ever() and room.home["gib"] > 0


def test_the_lent_rows_of_a_v100_begin_with_zeros_again(rig):
    w = rig(v100=True)
    w.card.tails = {9: R.Run(w.layers[9].ptr, 8)}
    room = R.rooms(PLAN, {"work": 60 * KIB}, 1, here=w.card)
    assert room.laid.lent or room.laid.layers
    lent = [r for l in room.laid.lent if l in w.card.tails for r in w.card.lent()[l]]
    scribble(room)
    w.card._unmark_was = None
    R.give_back(room)
    assert all(not bool(R.view(r.ptr, min(R.READS_ON, r.nbytes), "cpu").any()) for r in lent)


def test_the_stock_goes_when_a_card_is_to_leave_and_stays_away_until_it_is_back(rig, monkeypatch):
    """A piece a step: the driver forgets one only when the card is empty, and the round loop has a round in between."""
    s = with_stock(rig(v100=False), monkeypatch)
    n, told = s.nbytes, []
    s.told, s.lent = lambda: told.append(s.nbytes), True
    steps = s.stands(False)
    next(steps), next(steps)
    assert s.off and s.nbytes == n and not told, "a room stands on it: it is waited for, whoever needs the RAM would be told that there is too little"
    s.lent = False
    k = len(s.blocks)
    assert k > 1
    for i in range(k):
        next(steps)
        assert len(s.blocks) == k - 1 - i
    with pytest.raises(StopIteration) as end:
        next(steps)
    assert end.value.value == n and told[-1] == 0 and s.look() == "" and s.nbytes == 0, "there is RAM, and it is somebody else's now"
    with pytest.raises(StopIteration):
        next(s.stands(True))
    assert not s.off, "from the next look on it comes again, as after a shortage"


def test_no_piece_comes_behind_the_word_that_it_goes(rig, monkeypatch):
    """The thread that keeps it is in the middle of a piece when a card is to leave: that one goes too, and no other is begun."""
    s = with_stock(rig(v100=False), monkeypatch)
    s.drop()
    s.free = s.driver = lambda: 1 << 40
    s.want, begun, go = 4 * R.STOCK_PIECE, threading.Event(), threading.Event()
    s.make = lambda n: (begun.set(), go.wait(10), Block(n))[-1]
    t = threading.Thread(target=s.fill, args=(s.want,))
    t.start()
    begun.wait(10)
    steps, out = s.stands(False), []
    u = threading.Thread(target=lambda: out.append(list(steps)))
    u.start()
    time.sleep(0.05)
    go.set()
    t.join(10), u.join(10)
    assert out and s.nbytes == 0 and not s.blocks


def test_it_is_there_only_while_prompts_go_through_all_cards(monkeypatch, tmp_path):
    """30 GiB for a way that is switched off are 30 GiB nobody else has. It comes and goes while nobody computes: a round waits for each piece."""
    monkeypatch.setattr(R, "STOCK_PIECE", 1 << 20)
    on, idle, made, sizes = [False], [True], [], []
    s = R.Stock(lambda n: made.append(Block(n)) or made[-1], lambda: 40 << 30, lambda: 40 << 30, str(tmp_path / "lock"), wanted=lambda: on[0], rests=lambda: idle[0])
    s.want = 6 << 20
    assert s.look() == "" and not made, "switched off at the start: none is made"
    on[0], idle[0] = True, False
    assert s.look() == "" and not made, "somebody computes"
    idle[0] = True
    assert [s.look() for _ in range(3)] == ["grown"] * 3
    idle[0] = False
    assert s.look() == "" and s.nbytes == 3 << 20, "a request has come: the rest waits"
    idle[0] = True
    while s.look() == "grown":
        sizes.append(s.nbytes)
    assert sizes[-1] == s.want == 6 << 20
    on[0], idle[0] = False, False
    assert s.look() == "" and s.nbytes == 6 << 20
    idle[0], s.lent = True, True
    assert s.look() == "" and s.nbytes == 6 << 20, "a room stands on it"
    s.lent = False
    assert [s.look() for _ in range(7)] == ["less"] * 6 + [""] and s.nbytes == 0 and all(b.gone for b in made) and s.want == 6 << 20
    on[0] = True
    assert s.look() == "grown", "switched on again it comes again"


def test_ram_that_runs_short_is_no_question_of_the_switch(monkeypatch, tmp_path):
    """Somebody computes all the time and the pipeline is off: below the least the host can do with it goes at once all the same."""
    monkeypatch.setattr(R, "STOCK_PIECE", 1 << 20)
    on, idle, free = [True], [True], [40 << 30]
    s = R.Stock(Block, lambda: free[0], lambda: 40 << 30, str(tmp_path / "lock"), wanted=lambda: on[0], rests=lambda: idle[0])
    s.fill(4 << 20)
    on[0], idle[0] = False, False
    assert s.look() == "" and s.nbytes == 4 << 20
    free[0] = 1 << 30
    assert s.look() == "dropped" and not s.blocks


def test_a_request_that_comes_while_another_card_makes_its_piece_goes_first(monkeypatch, tmp_path):
    """Four cards stand at the file's lock when it comes: one piece is under way, and not three more behind it."""
    import fcntl

    monkeypatch.setattr(R, "STOCK_PIECE", 1 << 20)
    idle, made = [True], []
    s = R.Stock(lambda n: made.append(Block(n)) or made[-1], lambda: 40 << 30, lambda: 40 << 30, str(tmp_path / "lock"), rests=lambda: idle[0])
    s.want = 4 << 20
    with open(tmp_path / "lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        t = threading.Thread(target=s.look)
        t.start()
        time.sleep(0.1)
        idle[0] = False
    t.join(10)
    assert not made and not t.is_alive()


@pytest.mark.parametrize("how", ("less", "dropped"))
def test_a_kernel_that_waits_for_a_request_does_not_hold_the_driver_for_good(monkeypatch, tmp_path, how):
    """It was launched between the question and the driver's call, which comes back when the card is empty; and the request may wait for a thread that stands behind that call."""
    monkeypatch.setattr(R, "STOCK_PIECE", 1 << 20)
    monkeypatch.setattr(R, "STOCK_FORGET_S", 0.02)
    gone, n = threading.Event(), []

    class Stuck(Block):
        def release(self):
            assert gone.wait(10), "nobody lets the kernel go"
            super().release()

    def loosen():
        n.append(1)
        if len(n) == 1:
            raise RuntimeError("not now")
        if len(n) == 3:                                      # (it is launched again at once as long as the host has said nothing: asked until the driver is through)
            gone.set()

    on, free = [True], [40 << 30]
    s = R.Stock(Stuck, lambda: free[0], lambda: 40 << 30, str(tmp_path / "lock"), wanted=lambda: on[0], loosen=loosen)
    s.fill(1 << 20)
    on[0], free[0] = how != "less", (1 if how == "dropped" else 40) << 30
    assert s.look() == how and s.nbytes == 0 and len(n) >= 3
    k = len(n)
    time.sleep(0.06)
    assert len(n) == k, "nobody is let go behind it"


def test_the_card_keeps_it_by_the_switch_and_by_the_hosts_word(monkeypatch):
    from flliper.srt import formhp_peerwake as PW
    from flliper.srt.layers.moe import formhp_formstore as FS

    monkeypatch.setattr(FS, "PinnedBlock", Block)
    monkeypatch.setattr(R.Stock, "watch", lambda self, enter: None)
    monkeypatch.setattr(R, "row_bytes", lambda a: 1 << 20)
    monkeypatch.setenv(R.ENV_STOCK, "4")
    c = NS(stock=None, rank=1, device=torch.device("cpu"), layers={l: None for l in range(40)}, live=lambda _l: list(range(50)))
    s = R.keep_stock(c, range(40))
    level = [0]
    monkeypatch.setattr(T, "level", lambda: level[0])
    assert s.want and not s.wanted()
    level[0] = 1
    assert s.wanted()
    said = []
    w = NS(armed=True, idle_signalled=lambda: idle[0], on_idle=lambda: said.append(1))
    idle = [False]
    monkeypatch.setattr(PW, "peer_wake", lambda: w)
    assert not s.rests()
    idle[0] = True
    assert s.rests()
    idle[0], w.armed = False, False
    assert s.rests(), "nobody rings here"
    s.loosen()
    w.on_idle = None
    s.loosen()
    assert said == [1]


def test_the_stock_asks_the_host_and_the_driver_and_goes_when_ram_runs_short(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "STOCK_PIECE", 1 << 20)
    free, driver, made = [20 << 30], [9 << 30], []
    make = lambda n: made.append(Block(n, len(made) < 40)) or made[-1]  # noqa: E731
    s = R.Stock(make, lambda: free[0], lambda: driver[0], str(tmp_path / "lock"))
    s.want = 16 << 20
    for _ in range(16):
        assert s.look() == "grown"
    assert s.look() == "" and s.nbytes == 16 << 20
    at = s.places([700 << 10] * 40)
    assert len(at) == 16 and len(set(at)) == 16             # (one of 700 KiB a piece: none lies across two)
    s.lent, free[0] = True, 1 << 30
    assert s.look() == "" and s.nbytes == 16 << 20           # (a room stands on it)
    s.lent = False
    assert s.look() == "dropped" and s.nbytes == 0 and all(b.gone for b in made)
    free[0] = 10 << 30
    assert s.look() == ""                                    # (enough for it, not for whoever has asked for it)
    free[0], driver[0] = 20 << 30, 0
    assert s.look() == "" and not s.blocks                   # (the driver takes no more)
    driver[0] = 9 << 30
    while s.look() == "grown":
        pass
    assert s.nbytes == 16 << 20
    s.drop()
    while s.look() == "grown":
        pass
    assert s.nbytes == (40 - 32) << 20 and made[-1].gone     # (it has refused one: that one goes back at once)


def test_a_driver_that_refuses_is_asked_once_and_the_prompt_goes_through(rig, monkeypatch, caplog):
    """MUTANT (asked again at every look): an error a second, and a round that waits each time."""
    w, asked = rig(), []
    with_stock(w, monkeypatch, nbytes=256 * KIB)
    have = w.card.stock.nbytes
    s = w.card.stock
    s.free = s.driver = lambda: 1 << 40
    s.want = have * 4
    s.make = lambda n: asked.append(n) or Block(n, False)
    assert [s.look() for _ in range(5)] == [""] * 5 and len(asked) == 1 and s.nbytes == have
    s.want = have * 4
    s.make = lambda n: (_ for _ in ()).throw(MemoryError("no memory"))
    assert [s.look() for _ in range(3)] == [""] * 3 and s.nbytes == have and "MemoryError" in caplog.text
    _n, room = staying_room(w, 10_000)                       # (what there is, is used; the others stay where they are or are read back)
    scribble_as_asked(room, 4 + _n)
    R.give_back(room)
    assert w.as_ever()
    s.drop()
    _n, room = staying_room(w, 10_000)
    scribble_as_asked(room, 4 + _n)
    R.give_back(room)
    assert w.as_ever() and not s.blocks


def scribble_as_asked(room, slots):
    room["work"].fill_(3), room["weights"].fill_(4)
    for slot in range(slots):
        room.clear(slot + 1)
        fill(room, slot, slots, slot % 251)


@pytest.mark.parametrize("when", ["before", "while they leave", "in the middle", "at the end"])
def test_the_ram_is_wanted_back_during_a_prompt_and_nobody_is_lost(rig, monkeypatch, when):
    """The host's RAM runs short: it goes back once the room has. In front of the taking it goes at once, and whoever would have waited there is read from the checkpoint."""
    w = rig()
    s = with_stock(w, monkeypatch)
    monkeypatch.setattr(R, "STOCK_ENDS", 1.0)
    blocks, copy, short = list(s.blocks), w.card.home.copy, []

    def wanted():
        s.free = lambda: 0
        short.append(s.look())

    if when == "before":
        wanted()
        assert short == ["dropped"] and all(b.gone for b in blocks)
    if when == "while they leave":
        w.card.home.copy = lambda *a: (short or not s.lent or wanted(), copy(*a))[1]
    n, room = staying_room(w, 10_000)
    for slot in range(4 + n):
        room.clear(slot + 1)
        fill(room, slot, 4 + n, slot % 251)
        if when == "in the middle" and slot == n // 2:
            wanted()
    if when == "at the end":
        wanted()
    if when != "before":
        assert short == [""] and not any(b.gone for b in blocks) and s.nbytes
    R.give_back(room)
    assert w.as_ever()
    assert when == "before" or s.look() == "dropped" and all(b.gone for b in blocks)
    _n, room = staying_room(w, 10_000)                       # (the next prompt has none)
    R.give_back(room)
    assert w.as_ever()


def test_only_a_partner_card_keeps_any_and_only_beside_experts_that_stay(monkeypatch):
    """The host's card registers nothing for it: its driver has the least to spare."""
    import inspect

    from flliper.srt.models import deepseek_v41_pd as PD

    assert "keep_stock" not in inspect.getsource(PD) and "keep_stock" not in inspect.getsource(T.host_line) and inspect.getsource(T).count("keep_stock(") == 1
    c = NS(stock=None, rank=1, device=torch.device("cpu"), layers={}, live=lambda _l: [])
    monkeypatch.setenv(R.ENV_STOCK, "0")
    assert R.keep_stock(c, []) is None and c.stock is None


# ---- the questions --------------------------------------------------------------------------------------------------------------------------------------
def test_an_answer_is_known_when_its_place_in_the_lane_is_another_questions():
    """150 experts are asked for before anybody looks at the first answer; one of them was refused, of one the sum was asked."""
    depot = ST.Depot.create(None, 2, 1, 256)
    sent, fail = [], 70
    giver = ST.Giver(depot, 1, lambda b, row, asker, place, way: (_ for _ in ()).throw(RuntimeError("no such row")) if row == fail else sent.append(row), sum=lambda b, row: 1000 + row)
    store = object.__new__(ST.StageStore)
    store.depot, store.me, store.asked, store.past, store.refused, store.answered = depot, 0, [0, 0], [0, 0], set(), {}
    store.asking = threading.RLock()
    stop = threading.Event()
    t = threading.Thread(target=lambda: [(giver.look(), time.sleep(1e-4)) for _ in iter(lambda: stop.is_set(), True)])
    t.start()
    try:
        coming = lambda row: S.Coming(0, row, S.Source(PUSH, (0, 1, row)), row)  # noqa: E731
        ask = lambda row: store._ask(coming(row), row, ST.RINGED)  # noqa: E731
        some = [ask(row) for row in range(5)]
        summed, n = store._ask_sum(coming(200))
        some += [ask(row) for row in range(5, 150)]
        while depot.said(1, 0, store.asked[1]) == ST.PENDING:                                 # (.. and every place has a later answer)
            time.sleep(1e-4)
        for row, one in enumerate(some):
            if row == fail:
                with pytest.raises(RuntimeError, match="refused"):
                    one()
            else:
                one()
            assert not one.writes()
        summed()
        assert n <= store.past[1] and store._sum(1, n) == 1200 and not store.answered and sent == [r for r in range(150) if r != fail]
    finally:
        stop.set(), t.join()


# ---- the plan ------------------------------------------------------------------------------------------------------------------------------------------
def machine():
    """Five cards as they stood when the times were taken: DeepSeek-V4.1 with UD-IQ1_S."""
    held = {(r, b): n for r, n in {0: 48, 1: 61, 2: 61, 3: 45, 4: 45}.items() for b in range(20)}
    label, link = {0: "5090", 1: "3080", 2: "3080", 3: "v100", 4: "v100"}, {"5090": 26.0, "3080": 16.0, "v100": 13.0}
    return P.Machine(tuple(P.Card(r, label[r], 0, link[label[r]]) for r in range(5)), 28.0, held, {(a, b): 13.0 for a in range(5) for b in range(5) if a != b})


def model():
    kinds = {0: "first", 1: "window, Engram", 2: "source", 8: "source", 14: "source, Engram"}
    return P.Model(tuple(P.Block(384, 6, kinds.get(b, "reads"), only=(0,) if b in kinds else ()) for b in range(20)), 6_912_000, 40_000, 0, unit=8)


@pytest.fixture
def rates(monkeypatch):
    from flliper.srt.models import deepseek_v41_pd as PD

    monkeypatch.setattr(PD.form, "gguf", lambda: True)
    return PD.first_rates(PD.STAYING)


ROOM = {0: 600, 1: 1100, 2: 1100, 3: 690, 4: 690}


def plan(rates, tokens, room=ROOM, **kw):
    from flliper.srt.formhp_pd_line import split

    cut_into = lambda asked: split(0, tokens, int(asked) // 2, 8, 1100, bool(int(asked) & 1))  # noqa: E731
    widths = [2 * w + ramp for w in (8192, 10240, 12288, 14336, 16384, 20480, 25088, 33024) for ramp in (0, 1)]
    hold = lambda r, segs, n: P.Hold(room[r] - (n - 12800) // 100 if r else room[r], 200.0 if r else 0.0, (lambda k: 900.0) if r else (lambda _k: 0.0))  # noqa: E731
    return P.staying(model(), machine(), rates, 0, cut_into, widths, hold, places=2, **kw)


@pytest.mark.parametrize("cut, n, took", [("0:3 2:3 4:2 0:1 3:3 0:3 1:4 0:1", 10250, (853, 729, 573, 542, 360)), ("0:3 1:2 2:2 0:2 3:2 4:3 0:6", 20500, (1662, 724, 763, 718, 1076)),
                                          ("0:3 1:2 2:2 0:2 3:2 4:3 0:6", 32318, (2504, 1121, 1200, 1115, 1690))])
def test_the_book_of_times_is_what_the_cards_took(rates, cut, n, took):
    """ms a piece of five cards side by side, without what they stood for experts. (The V100s took the two longer ones with the kernel before: a tenth more.)"""
    m, label = model(), {0: "5090", 1: "3080", 2: "3080", 3: "v100", 4: "v100"}
    for r, ms in enumerate(took):
        own = sum(rates.ms(label[r], m.blocks[b], n, 51_000 if n < 30_000 else 113_000) for s in T.cut_of(cut) if s.rank == r for b in range(s.first, s.end))
        assert abs(own / ms - 1) < (0.11 if r > 2 and n > 10250 else 0.07), (r, own, ms)


@pytest.mark.parametrize("tokens,most", [(102_499, 13.0), (226_227, 25.5)])
def test_every_cut_is_looked_at_and_the_line_beats_the_ones_made_by_hand(rates, tokens, most, monkeypatch):
    from flliper.srt.models.deepseek_v41_pd import CUT, CUTS

    t0 = time.perf_counter()
    best = plan(rates, tokens)
    took = time.perf_counter() - t0
    assert best.seconds < most and best.parts["stay"] == 1.0
    assert best.cut[0].rank == 0 and best.cut[-1].rank == 0 and [b for s in best.cut for b in range(s.first, s.end)] == list(range(20))
    hand = [p.seconds for c in (CUT, *CUTS) if (p := plan(rates, tokens, only=T.cut_of(c))) is not None]
    assert best.seconds <= 1.01 * min(hand)
    walked, walk = [], P._walk                               # (one much like it: what was found for the first one is looked at, no more)
    monkeypatch.setattr(P, "_walk", lambda *a: walked.append(a[2]) or walk(*a))
    assert plan(rates, tokens - 800).seconds < 1.02 * best.seconds and len(set(walked)) <= P.WALKS
    print(tokens, f"{best.seconds:.1f} s, reckoned in {1e3 * took:.0f} ms:", T.cut_text(best.cut), "pieces", best.parts["pieces"], "of", best.width, "; by hand", [f"{s:.1f}" for s in hand], {k: round(v, 3) for k, v in best.parts.items()})
    assert all(best.parts[f"card{r}_s"] > 0 for r in range(5))                                    # (every card has a part in it)


def test_more_room_makes_a_prompt_shorter_and_a_card_without_any_computes_less(rates):
    much, some, none = (plan(rates, 226_227, {r: int(n * f) for r, n in ROOM.items()}).seconds for f in (4.0, 1.0, 0.0))
    assert much < some < none
    assert plan(rates, 226_227, {**ROOM, 1: -1000}) is None                                      # (a card that has no room for a stage: the prompt is planned as before)


def test_the_first_piece_waits_for_its_experts():
    cut = (Segment(0, 0, 1), Segment(1, 1, 2), Segment(0, 2, 3))
    busy, over = [[1.0, 2.0, 1.0]] * 3, [0.0, 0.1, 0.1]
    free, _w = P.flow(cut, busy, over)
    late, work = P.flow(cut, busy, over, ready=[0.0, 10.0, 0.0])
    assert late > free + 5 and work == _w


# ---- what a card says ------------------------------------------------------------------------------------------------------------------------------------
def test_the_hosts_arithmetic_is_the_cards_own(rig, monkeypatch):
    w = rig(lent={})
    stock = with_stock(w, monkeypatch, nbytes=700 * KIB)
    above = list(range(L - 1, 3, -1))
    said = R.Gives.read(R.Gives([(w.layers[l].nbytes, R.row_bytes(w.layers[l]) * len(w.live(l))) for l in above], stock.nbytes, {"1:3": (100 * KIB, 2.0, 0.5, 0.25)}).said())
    assert said.needs([Segment(1, 1, 3)], 1000, 2000, 400) == 100 * KIB + 2000 + 1000 + 100 and said.needs([Segment(1, 1, 4)], 1, 1, 1) is None
    for need in (60 * KIB, 200 * KIB, 900 * KIB):
        sizes = lambda n: {"stage": need, "ring": n * (GU + DOWN)}  # noqa: B023, E731
        n = R.places(w.card, above, sizes, 10_000)
        assert abs(said.places(need, GU + DOWN) - n) <= 2, (need, n)
    assert said.places(1 << 30, 1) == -1 and said.leaves(0) == 0 and said.leaves(1) == said.above[0][1]


def test_the_lowest_slot_of_a_stretch():
    gu, down = 100, 40
    of = lambda a, b: T.slot_of(a, b, 2, 10, gu, down)  # noqa: E731
    assert of(0, 1) == 0 and of(199, 201) == 0 and of(200, 900) == 2 and of(950, 1000) == 9
    assert of(1000, 1001) == 0 and of(1080, 1100) == 2 and of(950, 1100) == 0 and of(1360, 1400) == 9


def test_the_host_s_ledger_knows_the_ram_that_is_kept(monkeypatch):
    """A post of its own beside GGUF experts, and not there for any other model."""
    from flliper.srt import formhp_plan as FP

    plan = NS(geometry=NS(num_layers=40), expert_gib=(10.8, 17.0, 17.0, 12.8, 12.8))
    monkeypatch.setattr(T, "kind_of", lambda _d: T.Kind(None, 1, 1, 384, 20)), monkeypatch.setattr(T, "level", lambda: 1)
    for name in (T.ENV_STAY, R.ENV_STOCK):
        monkeypatch.delenv(name, raising=False)
    assert T.stock_ledger_gib(plan, "a model") == 0.0
    monkeypatch.setenv(T.ENV_STAY, "1")
    assert T.stock_ledger_gib(plan, "a model") == pytest.approx(29.8)
    monkeypatch.setenv(R.ENV_STOCK, "7")
    assert T.stock_ledger_gib(plan, "a model") == pytest.approx(7 + 7 + 6.4 + 6.4)
    monkeypatch.setenv(R.ENV_STOCK, "0")
    assert T.stock_ledger_gib(plan, "a model") == 0.0
    monkeypatch.setattr(T, "kind_of", lambda _d: None), monkeypatch.delenv(R.ENV_STOCK)
    assert T.stock_ledger_gib(plan, "a model") == 0.0 and FP.ledger_class("pd_stock_gib") == "anon"


def test_no_other_model_has_that_post(monkeypatch):
    """The real ledger over a real plan: the post is not there; where experts stay it is, and it refuses nothing."""
    from test_formhp_plan_1025 import C2, QWEN38_FLASH_NEXT_GEOMETRY, RIG_CARDS_FORM_B, _posts

    from flliper.srt import formhp_plan as FP

    for name in (T.ENV_STAY, R.ENV_STOCK):
        monkeypatch.delenv(name, raising=False)
    plan = FP.solve_form_hp(RIG_CARDS_FORM_B(), _posts(), QWEN38_FLASH_NEXT_GEOMETRY, **C2)
    before = FP.host_ram_ledger(plan, None)
    assert "pd_stock_gib" not in before["items_gib"]
    monkeypatch.setattr(T, "stock_ledger_gib", lambda _plan: 500.0)
    after = FP.host_ram_ledger(plan, None)
    assert after["items_gib"]["pd_stock_gib"] == 500.0 and after["total_gib"] == pytest.approx(before["total_gib"] + 500.0) and after["over_host_ram"]


# ---- what the log says ----------------------------------------------------------------------------------------------------------------------------------
def test_the_first_tokens_behind_a_long_prompt_have_a_number_of_their_own(caplog):
    from flliper.srt.models.deepseek_v41_server import Behind

    now = [10.0]
    caplog.clear()                                           # (what an import had to say)
    with caplog.at_level("INFO"):
        b = Behind(102_499, True, lambda: now[0])
        for _ in range(66):
            now[0] += 0.02
            b = b.goes_on(3)
        assert b is not None and not caplog.messages
        now[0] += 0.02
        assert b.goes_on(3) is None
        assert Behind(20_000, False).goes_on(300, parts=2) is None
    (line,) = caplog.messages
    assert "102499 tokens" in line and "all cards" in line and "first 201 tokens in 1.34 s, 150.0 a second, in 67 rounds" in line


def test_a_prompts_line_says_when_everybody_was_home():
    from flliper.srt.models.deepseek_v41_pd import homes

    r = NS(back={1: -0.4, 3: 0.31}, home={1: {"kept": 900.0, "gib": 0.0}, 3: {"kept": 500.0, "gib": 0.25}})
    assert homes(None) == "" and homes(NS(back={})) == ""
    assert "home 0.31 s behind the last piece (card 1 -0.40, card 3 +0.31): 1400 had waited in memory, 0.25 GiB" in homes(r)
