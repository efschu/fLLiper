# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CARDS: the whole change, out and in, with everything that can say no on the way. The cards' processes, the rounds and the drivers are stand-ins that keep a book of who has what; the order in which things may happen
is theirs to enforce: a card that gives its memory back while somebody still has it mapped, or while a round still counts on it, fails the test."""
from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt import formhp_cards as FC
from flliper.srt import formhp_cards_front as FF
from flliper.srt.layers.moe import formhp_later_rows as LR
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

G = 2**30
CPU = 3
TIER = {1: 1, 2: 2, 3: 4, 4: 5}                              # rank -> tier
AHEAD = {1: 6, 2: 6, 3: 4, 4: 4}                             # experts a layer
L, E = 4, 40
ROW = 64 << 20


class Wrong(AssertionError):
    pass


class World:
    """Four partner cards. ``no`` = {what: a number of times, or a reason, it says no}."""

    def __init__(self, tmp, monkeypatch, free=60 * G):
        self.no, self.log, self.ram = {}, [], free
        #: the cards on which somebody else's program has taken our process along: whoever asks one of them waits in vain
        self.dead = set()
        #: .. and those whose order without an answer is the last they hear: it stays open, and nothing new goes to them
        self.hangs = set()
        #: {rank: s it takes to let go of something}: whoever does not wait that long has no answer, and it takes no other order
        self.slow = {}
        T = np.full((L, E), CPU, np.int8)
        for l in range(L):
            at = 4
            T[l, :4] = 0
            for r, n in AHEAD.items():
                T[l, at: at + n] = TIER[r]
                at += n
        self.T, self.R = T, np.where(T == CPU, 0, -1)
        self.mapped = {r: {s for s in (0, 1, 2, 3, 4) if s != r} for r in TIER}        # who sees whose memory
        self.memory = {r: True for r in TIER}
        self.known = set()                                                              # (rank, tier) whose driver knows the RAM area
        self.group, self.parked_, self.asked = set(TIER), set(), {}
        self.bound = set()
        self.foreign = {r: 0 for r in TIER}
        self.stock = {r: G for r in TIER}
        self.lent = {TIER[1]: 2}
        self.cold = NS(gone=frozenset())
        self.stop = False
        self.max_out_at_once = 0
        #: s the clock is ahead of the real one; > 0 boundaries: a prompt's passes, 20 s each, in which nothing moves and no card does an order
        self.skew, self.passes = 0.0, 0
        drv = NS(executor=NS(tables=NS(tier_of=self.T, cpu_row=self.R)), holder={}, _bufswap=NS(_old_rounds_over=lambda: True))
        layout = {"size": 0, "map_size": 1, "later": {t: {l: (0, 8) for l in range(L)} for t in TIER.values()}, "regions": {l: (0, 0, None, None, ROW) for l in range(L)}}
        self.later = Later(self, layout)
        self.seats = Seats(self)
        rows = NS(nbytes=lambda lay, t, need: sum(need.values()) * ROW, too_little=LR.too_little, take=self.take, give=self.give)
        leave = NS(why_not=lambda p, s: "a 3080 cannot leave yet" if s in (0, 1) and self.no.get("3080") else "", readers=lambda p, s: {r - 1 for r in (0, 1, 2, 3, 4) if r != s + 1}, unbind=lambda p, s: self.unbind(0, s),
                   rebind=lambda p, s, o: self.rebind(0, s, o), joined=lambda p, s: None)
        #: bytes the first card's driver registers in all (None: nobody asks), and what it has: the others' memory it sees, a GiB a card, and the RAM experts have borrowed
        self.limit = None
        work = FC.Work(drv=drv, seats=self.seats, later=self.later, orders=Orders(self), paths=None, leave=leave, rows=rows, empty=lambda d, t, la: Empty(self, t), lend=lambda: Lend(self), cold=lambda: self.cold,
                       known=lambda: (self.takes(), self.takes()), registers=lambda s: G)
        monkeypatch.setattr(FC, "STUCK_S", 1.0)
        self.path = str(tmp / "state")
        self.cards = FC.Cards(work, [FC.Card(0, "RTX 5090")] + [FC.Card(r, n, tier=TIER[r]) for r, n in ((1, "RTX 3080 a"), (2, "RTX 3080 b"), (3, "V100 a"), (4, "V100 b"))], self.path, clock=lambda: time.monotonic() + self.skew)
        self.rounds = threading.Thread(target=self.round, daemon=True)
        self.rounds.start()

    def takes(self):
        have = sum(G for r in TIER if 0 in self.mapped[r]) + sum(n for some in list(self.later.there.values()) for _at, n in some)
        return (1 << 62 if self.limit is None else self.limit) - have

    def says_no(self, what):
        n = self.no.get(what)
        if isinstance(n, int) and n > 0:
            self.no[what] = n - 1
            return f"{what}: not yet"
        return n if isinstance(n, str) else ""

    def round(self):
        """The scheduler: a boundary every 2 ms, the exchange moves an expert a layer in each."""
        while not self.stop:
            if self.passes:
                self.passes, self.skew = self.passes - 1, self.skew + 20.0
                self.cards.tick()
                time.sleep(0.002)
                continue
            for t in list(self.bound):
                for l in range(L):
                    e = np.flatnonzero(self.T[l] == t)
                    if e.size and not self.no.get("moves") and self.later.open.get(t, 0) and not self.stuck(t, e.size):
                        self.T[l, e[0]] = CPU
                        self.later.inside.add((t, l, int(e[0])))
            for t, l, e in list(self.later.inside):
                r = next(r for r, x in TIER.items() if x == t)
                if t not in self.bound and r in self.group and self.memory[r] and not self.no.get("home"):
                    self.T[l, e] = t
                    self.later.inside.discard((t, l, e))
            for r in self.group:
                if not self.memory[r]:
                    raise Wrong(f"a round counts on card {r}, whose memory is gone")
            self.max_out_at_once = max(self.max_out_at_once, sum(c.state == FC.LEAVING and c.progress > 0 for c in self.cards.cards.values()) if hasattr(self, "cards") else 0)
            if hasattr(self, "cards"):
                self.cards.tick()
            time.sleep(0.002)

    def stuck(self, t, n):
        return n <= self.no.get("stays", 0)

    # RAM
    def take(self, later, t, need, orders, ranks, told=lambda p: None, **k):
        why = self.says_no("take")
        if why:
            raise LR.Short(why)
        later.there[t] = [(0, sum(need.values()) * ROW)]
        self.ram -= sum(need.values()) * ROW
        self.known |= {(r, t) for r in (0, *ranks)}
        self.log.append(("take", t))
        if self.no.get("goes out meanwhile"):
            self.no["recall"] = self.no.pop("goes out meanwhile")
        told(1.0)

    def give(self, later, t, orders, ranks, **k):
        if any(x[0] == t for x in later.inside):
            raise Wrong("RAM goes while experts live there")
        why = self.says_no("give")
        if why:
            raise RuntimeError(why)
        self.known -= {(r, t) for r in (0, *ranks)}
        if any(x == t for _r, x in self.known):
            raise Wrong("RAM goes that a card's driver still has")
        self.ram += sum(n for _a, n in later.there.pop(t, ()))
        self.log.append(("give", t))

    # mappings
    def unbind(self, rank, seat):
        why = self.says_no(f"unbind{rank}")
        if why:
            return [why]
        if (seat + 1) in self.group and (not rank or rank in self.group):
            raise Wrong("mappings go while the rounds count on the card")
        self.mapped[seat + 1].discard(rank)
        return []

    def rebind(self, rank, seat, offer):
        assert offer == {"at": seat + 1}
        why = self.says_no(f"rebind{rank}")
        if why:
            return why
        if not self.memory[seat + 1]:
            raise Wrong("a card without memory is mapped")
        if rank == 0 and self.takes() < G:
            return "Bar1Unavailable: cudaHostRegister -> cudaError 2"
        if rank != seat + 1:                                 # (the card itself is asked as well, and has nothing to map)
            self.mapped[seat + 1].add(rank)
            self.log.append(("opens", rank, seat + 1))
        return ""


class Later:
    def __init__(self, w, layout):
        self.w, self.share, self.there, self.open, self.inside = w, NS(layout=layout), {}, {}, set()
        self.cards = tuple(sorted(layout["later"]))

    def free(self):
        return self.w.ram

    def fits(self, t, need):
        return "" if all(n <= 8 for n in need.values()) else "too many"

    def rows(self, t, need):
        assert self.there.get(t), "rows without memory"
        self.open[t] = dict(need)
        return sum(need.values())

    def forget(self, t, tables, cpu, holder):
        if any(x[0] == t for x in self.inside):
            raise Wrong("rows are forgotten that somebody lives in")
        self.open.pop(t, None)

    def reopen(self, t):
        pass


class Empty:
    def __init__(self, w, t):
        self.w, self.t, self.n0 = w, t, int((w.T == t).sum())

    def recall(self):
        why = self.w.says_no("recall")
        self.w.log.append(("recall", self.t, not why))
        return not why

    def recall_over(self):
        self.w.log.append(("recall over", self.t))

    def out(self):
        self.w.log.append(("out", self.t))
        self.w.bound.add(self.t)

    def left(self):
        return int((self.w.T == self.t).sum())

    def names(self):
        n = self.left()
        why = self.w.says_no("names") if not n else ""
        return [f"{n} experts live there"] if n else [why] if why else []

    def forget_copies(self):
        self.w.log.append(("forget", self.t))

    def back(self):
        self.w.bound.discard(self.t)

    def rest(self):
        return sum(1 for t, _l, _e in self.w.later.inside if t == self.t)

    def holes(self):
        """One layer fewer at every look, as a card is filled."""
        n = int(self.w.no.get("holes") or 0)
        if n:
            self.w.no["holes"] = n - 1
        return n

    def ram_named(self):
        why = f"{self.rest()} experts live in the RAM they borrowed" if self.rest() else self.w.says_no("ram_named")
        return [why] if why else []

    def through(self):
        self.w.log.append(("through", self.t))


class Lend:
    def __init__(self, w):
        self.w = w

    def leaves(self, t):
        if self.w.says_no("lent"):
            return False
        self.w.lent[t] = max(0, self.w.lent.get(t, 0) - 1)
        return not self.w.lent[t]

    def returns(self, t):
        self.w.log.append(("lends", t))

    def ways_home(self, t):                                  # (test_formhp_cards_lent_1229 has the server's own)
        return {}


class Seats:
    gone = True

    def __init__(self, w):
        self.w, self.state = w, {}

    def ask_to_leave(self, s):
        if self.w.says_no("open"):
            return "open", "a record is out"
        why = self.w.says_no("ready")
        if why:
            return "refused", why
        self.state[s] = "ready"
        return "ready", ""

    def stay(self, s):
        self.state.pop(s, None)
        self.w.log.append(("stay", s))
        return True

    def leave_now(self, s):
        why = self.w.says_no("leave")
        if why:
            return False, why
        if (self.w.T == TIER[s + 1]).any() or self.w.cards.busy(s) or (s + 1) not in self.w.cold.gone:
            raise Wrong("a card leaves the rounds that is not empty, or that prompts still give experts to")
        self.w.group.discard(s + 1)
        self.state[s] = "leaving"
        return True, ""

    def stands(self, s):
        return not self.w.says_no("stands")

    def parked(self, s):
        why = self.w.says_no("parked")
        if why:
            return False, why
        if self.state.get(s) not in ("leaving", "out"):
            return False, f"seat {s} is in the group"
        self.state[s] = "out"
        self.w.parked_.add(s + 1)
        return True, ""

    def leave_it(self, s):
        self.w.log.append(("leave it", s))

    def ask_to_join(self, s):
        if self.w.passes or self.w.says_no("reading"):
            return "open", "the card reads the table"
        why = self.w.says_no("table")
        if why:
            return "refused", why
        if not self.w.group | {0} <= self.w.mapped[s + 1] or any(s + 1 not in self.w.mapped[r] for r in self.w.group) or not self.w.memory[s + 1]:
            raise Wrong("a card comes into the rounds whose memory not everybody sees")
        return "ready", ""

    def join_now(self, s):
        self.w.group.add(s + 1)
        self.w.parked_.discard(s + 1)
        self.state.pop(s)
        return True, ""


class Orders:
    def __init__(self, w):
        self.w = w

    def all(self, ranks, what, wait_s, **more):
        self.w.dead |= {r for r in ranks if what == "unbind" and wait_s < self.w.slow.get(r, 0)}
        return {r: self.one(r, what, more) for r in ranks}

    def one(self, r, what, more):
        w = self.w
        ok = lambda got=None: {"ok": True, "why": "", "got": got}                     # noqa: E731
        no = lambda why: {"ok": False, "why": why, "got": None}                       # noqa: E731
        if r in w.dead:
            w.log.append(("asked in vain", r, what))
            return dict(no("no answer"), answered=False)
        why = w.says_no(f"{what}!") or w.says_no(f"{what}{r}!")                       # (whoever is asked, or that card)
        if why:
            return no(why)
        if what in (LR.HOLD, LR.LET_GO):
            (w.known.add if what == LR.HOLD else w.known.discard)((r, more["card"]))
            return ok({})
        dumb = next((k for k in (f"{what}?", f"{what}{r}?") if w.no.get(k)), None)
        if dumb:                                             # (nobody hears of it; "done": it is done all the same)
            if w.no.pop(dumb) == "done":
                self.one(r, what, more)
            w.dead |= {r} & w.hangs
            return dict(no("no answer"), answered=False)
        if what == "stock_bytes":
            return ok(w.stock[r])
        if what == "stock":
            w.ram += w.stock[r] - (G if more["on"] else 0)
            w.stock[r] = G if more["on"] else 0
            return ok()
        if what == "card_memory":
            return ok({"free": (15 * G if not w.memory[r] else G) - w.foreign[r], "total": 16 * G, "has": w.memory[r]})
        if what == "unbind":
            return ok(w.unbind(r, more["seat"]))
        if what == "rebind":
            return ok(w.rebind(r, more["seat"], more["offer"]))
        if what == "give_back":
            if r in w.group or r not in w.parked_:
                raise Wrong("memory goes while the card computes")
            if any(x == r for x, _t in w.known):
                raise Wrong("a card goes whose driver still has RAM that goes without it")
            if w.mapped[r] or any(more["said"][str(s - 1)] for s in (0, 1, 2, 3, 4) if s != r):
                raise Wrong(f"memory goes while {w.mapped[r]} still have it mapped")
            w.memory[r] = False
            w.log.append(("gave", r))
            return ok({"bytes": 14 * G, "free": 15 * G, "total": 16 * G})
        if what == "take_again":
            if w.foreign[r] and not w.memory[r]:
                return no("no room")
            w.memory[r] = True
            return ok({"at": r})
        return ok()


@pytest.fixture
def world(tmp_path, monkeypatch):
    live = []

    def make(**k):
        live.append(World(tmp_path, monkeypatch, **k))
        return live[-1]

    yield make
    for w in live:
        w.stop = True
        w.rounds.join(5)


def _change(w, seats, code=202):
    got = w.cards.want(seats)
    assert got["code"] == code, got
    if code == 202:
        w.cards.thread.join(30)
        assert not w.cards.changing and w.rounds.is_alive(), "the rounds go on"
    return got


def _as_before(w):
    return {r: int((w.T == t).sum()) for r, t in TIER.items()} == {r: n * L for r, n in AHEAD.items()}



@pytest.mark.parametrize("out", ([4], [3, 4], [1], [1, 3, 4]))
def test_out_and_in_again(world, out):
    w = world()
    w.no.update(open=3, parked=4, unbind0=2, unbind2=3, names=2)
    stay = [r for r in (0, 1, 2, 3, 4) if r not in out]
    _change(w, stay)
    s = {c["seat"]: c for c in w.cards.state()["cards"]}
    assert all(s[r]["state"] == FC.OUT and s[r]["experts"] == 0 and not w.memory[r] and s[r]["vram_left_when_out_mib"] == 1024 for r in out), s
    assert w.group == set(stay) - {0} and w.cold.gone == frozenset(out) and sum(w.stock.values()) == 0 and w.cards.pipeline_rests()
    assert w.max_out_at_once <= 1, "one after the other"
    assert w.cards.want(stay)["code"] == 200
    _change(w, [0, 1, 2, 3, 4])
    s = w.cards.state()
    assert all(c["state"] == FC.IN for c in s["cards"]) and s["last_error"] == "" and _as_before(w)
    assert all(w.memory.values()) and w.group == set(TIER) and w.cold.gone == frozenset() and not w.known and not w.later.there and w.ram == 60 * G and sum(w.stock.values()) == 4 * G
    assert not w.cards.pipeline_rests()


def test_one_comes_back_before_the_other_goes(world):
    """Its RAM is needed for the one that goes, and two at once are more than the first card's driver registers."""
    w = world()
    _change(w, [0, 1, 2, 3])
    w.log.clear()
    _change(w, [0, 1, 2, 4])
    assert {r: c.state for r, c in w.cards.cards.items()} == {0: FC.IN, 1: FC.IN, 2: FC.IN, 3: FC.OUT, 4: FC.IN} and w.cards.error == ""
    assert [x for x in w.log if x[0] in ("take", "give")] == [("give", TIER[4]), ("take", TIER[3])]


def test_too_little_ram_is_said_with_numbers_and_nothing_is_touched(world):
    w = world(free=6 * G)
    got = _change(w, [0, 1, 2], 409)
    # 32 experts of 64 MiB, two rows more in each of the 2 x 4 layers, 6 free and 4 the cards keep for a long prompt
    assert got["why"] == "V100 a and V100 b: it takes 3.0 GiB of RAM, 10.0 are free and 8.0 are to stay free" and got["ram_needed_mib"] == 3072 and got["available_mib"] == 10240
    assert not w.log and sum(w.stock.values()) == 4 * G and not w.cards.changing
    _change(w, [0, 1, 2, 3])


@pytest.mark.parametrize("bad,code", ((None, 400), ("3", 400), ([0, 1, "2"], 400), ([0, True], 400), ([0, 1, 2, 3, 4, 7], 400), ([1, 2, 3, 4], 409), ([0], 409)))
def test_what_cannot_be_asked(world, bad, code):
    w = world()
    got = _change(w, bad, code)
    assert got["why"] and not w.log
    if bad == [0]:
        assert "one partner card" in got["why"]


@pytest.mark.parametrize("what", ("lend", "stock", "empty", "seats"))
def test_whatever_goes_wrong_before_the_last_round_with_it_it_computes_on(world, what):
    """Not a word somebody foresaw, an error: "failed" is for a card the rounds go on without. Nobody could get this one back from there: it never says that it rests."""
    w = world()
    boom = lambda *a, **k: (_ for _ in ()).throw(ValueError("a fault of somebody's"))                       # noqa: E731
    was = w.cards.w, w.cards._stock
    if what == "lend":
        w.cards.w = was[0]._replace(lend=lambda: NS(leaves=boom, returns=boom, ways_home=lambda t: {}))
    if what == "stock":
        w.cards._stock = boom
    if what == "empty":
        w.cards.w = was[0]._replace(empty=lambda d, t, la: NS(n0=16, recall=lambda: True, recall_over=lambda: None, out=boom, back=boom, through=lambda: None))
    if what == "seats":
        w.seats.leave_now = boom
    _change(w, [0, 1, 2, 3])
    c = w.cards.cards[4]
    assert c.state == FC.IN and "a fault of somebody's" in c.why and 4 in w.group and w.memory[4], (c.state, c.why)
    w.cards.w, w.cards._stock = was
    w.seats.__dict__.pop("leave_now", None)
    w.later.open.clear()
    _change(w, [0, 1, 2, 3])
    assert c.state == FC.OUT
    _change(w, [0, 1, 2, 3, 4])
    assert c.state == FC.IN and _as_before(w)


def test_who_goes_out_to_the_first_card_while_the_ram_comes_is_called_back_too(world):
    """Its rows close in the same breath in which nobody's way back is one of them: behind that no switch leads there any more, and the card would never be empty."""
    w = world()
    w.no["goes out meanwhile"] = 3
    _change(w, [0, 1, 2, 3])
    t = TIER[4]
    i = w.log.index(("take", t))
    assert ("recall", t, True) in w.log[:i] and w.log[i + 1: i + 6] == [("recall", t, False)] * 3 + [("recall", t, True), ("out", t)] and w.cards.cards[4].state == FC.OUT


def test_it_is_in_when_it_is_full(world, monkeypatch):
    w = world()
    monkeypatch.setattr(FC, "STUCK_S", 20.0)                 # (nobody is stuck here, however slow the machine is)
    _change(w, [0, 1, 2, 3])
    w.no["holes"] = 40
    assert w.cards.want([0, 1, 2, 3, 4])["code"] == 202
    seen = set()
    while w.cards.thread.is_alive():
        seen.add((w.cards.cards[4].state, bool(w.no["holes"]), ("through", TIER[4]) in w.log))
        time.sleep(0.001)
    assert (FC.JOINING, True, False) in seen and (FC.IN, True, True) not in seen and w.no["holes"] == 0 and w.cards.cards[4].state == FC.IN and w.log[-1] == ("through", TIER[4]) and w.log[-2] == ("give", TIER[4])


def test_a_second_question_while_a_change_is_under_way(world):
    w = world()
    w.no["moves"] = True
    assert w.cards.want([0, 1, 2, 3])["code"] == 202
    got = w.cards.want([0, 1, 2, 3, 4])
    assert got["code"] == 409 and "V100 b leaving" in got["why"]
    w.no.clear()
    w.cards.thread.join(30)


@pytest.mark.parametrize("what,again", (("lent", 0), ("recall", 0), ("take", 0), ("stays", 0), ("ready", 0), ("leave", 0), ("give_back!", 0), ("give_back!", 1)))
def test_where_it_goes_wrong_on_the_way_out(world, what, again):
    """Up to the first round without it the card is told to stay and is what it was; behind that it keeps its memory, comes back into the rounds with it, and says why."""
    w = world()
    w.no[what] = 2 if what == "stays" else "it does not want to"
    _change(w, [0, 1, 2, 3])
    c = w.cards.cards[4]
    if what == "give_back!":
        assert c.state == FC.IN and w.memory[4] and w.group == set(TIER) and _as_before(w) and "keeps its memory" in w.cards.error and "it stays: " in c.why
        assert not w.known and not w.later.there and w.ram == 60 * G and sum(w.stock.values()) == 4 * G and w.cold.gone == frozenset() and not w.cards.pipeline_rests()
        w.no.clear()
        assert w.cards.want([0, 1, 2, 3, 4])["code"] == 200, "it is in"
        if again:
            _change(w, [0, 1, 2, 3])                         # .. it is asked for its memory once more
            assert c.state == FC.OUT and not w.memory[4] and w.cards.error == ""
            _change(w, [0, 1, 2, 3, 4])
            assert c.state == FC.IN and _as_before(w) and c.why == ""
        return
    w.no.clear()
    asked = [i for i, x in enumerate(w.log) if x[0] == "recall"]
    assert not asked and what == "lent" or ("recall over", TIER[4]) in w.log[asked[-1]:], "nobody stands in the driver's line for somebody who has given up"
    assert ("lends", TIER[4]) in w.log, "its lent rows are filled again: while somebody is to go home from there nobody fills any card's"
    assert c.state == FC.IN and c.why and w.cards.error and _as_before(w) and w.group == set(TIER) and all(w.memory.values()) and w.cold.gone == frozenset(), (c.state, w.cards.error)
    assert not w.known and not w.later.there and w.ram == 60 * G and sum(w.stock.values()) == 4 * G, "its RAM is the host's again"
    _change(w, [0, 1, 2, 3])                                 # the next try goes through
    assert c.state == FC.OUT


def test_a_card_that_does_not_come_to_rest_computes_again(world):
    """A change that breaks off in the very moment in which the card has left the rounds and does not say that it rests."""
    w = world()
    w.no["parked"] = "a kernel still runs there"
    _change(w, [0, 1, 2, 3])
    c = w.cards.cards[4]
    assert c.state == FC.IN and w.group == set(TIER) and all(w.memory.values()) and _as_before(w) and "a kernel still runs there" in c.why and "a kernel still runs there" in w.cards.error
    assert w.mapped[4] == {0, 1, 2, 3} and not w.known and not w.later.there and w.ram == 60 * G and w.cold.gone == frozenset() and sum(w.stock.values()) == 4 * G
    s = w.cards.state()["cards"][4]
    assert s["can_leave"] and s["why_not"].startswith("it stays: ")
    w.no.clear()
    _change(w, [0, 1, 2, 3])
    assert c.state == FC.OUT and not w.memory[4]


def test_a_card_that_does_not_come_back_either_is_done_without(world):
    w = world()
    w.no.update(parked="a kernel still runs there", table="it does not read")
    _change(w, [0, 1, 2, 3])
    c = w.cards.cards[4]
    assert c.state == FC.FAILED and w.memory[4] and 4 not in w.group and "a kernel still runs there" in c.why and "it does not read" in c.why
    w.no.clear()
    _change(w, [0, 1, 2, 3])
    assert c.state == FC.OUT and not w.memory[4]


def test_a_card_in_the_middle_of_its_last_round_keeps_its_memory(world):
    w = world()
    w.no.update(parked="a kernel still runs there", stands="it waits for a layer")
    _change(w, [0, 1, 2, 3])
    c = w.cards.cards[4]
    assert c.state == FC.FAILED and w.memory[4] and w.mapped[4] == {0, 1, 2, 3} and "a kernel still runs there" in c.why and 4 not in w.group
    _change(w, [0, 1, 2, 3, 4])
    assert c.state == FC.FAILED, "still not"
    w.no.clear()
    _change(w, [0, 1, 2, 3, 4])
    assert c.state == FC.IN and _as_before(w)


def test_who_does_not_let_go_is_waited_for_and_nothing_goes(world):
    w = world()
    w.no["unbind2"] = "it still reads there"
    assert w.cards.want([0, 1, 2, 3])["code"] == 202
    time.sleep(1.6)
    s = w.cards.state()
    c = next(c for c in s["cards"] if c["seat"] == 4)
    assert w.memory[4] and s["changing"] and c["state"] == FC.LEAVING and c["waiting_for"] == "RTX 3080 b: it still reads there" and "keeps its memory until" in s["last_error"]
    w.no.clear()
    w.cards.thread.join(30)
    assert w.cards.cards[4].state == FC.OUT and not w.memory[4]


EVERY = {r: {s for s in (0, 1, 2, 3, 4) if s != r} for r in TIER}


def _opened(w, n):
    """Which ways were opened since: (who, whose)."""
    return [x[1:] for x in w.log[n:] if x[0] == "opens"]


@pytest.mark.parametrize("dead", (False, True))
@pytest.mark.parametrize("out,other", ((4, 1), (4, 3), (1, 2), (1, 4)))
def test_the_others_go_and_come_while_somebody_else_computes_on_a_card_that_is_out(world, out, other, dead):
    """It has let go of everything when it went: nobody asks it anything. ``dead``: the other program has made an error that took our process there along. All of the card's memory may be somebody else's, too."""
    w = world()
    every = [0, 1, 2, 3, 4]
    _change(w, [r for r in every if r != out])
    assert not any(out in seen for seen in w.mapped.values()) and not any(r == out for r, _t in w.known)
    w.foreign[out] = 15 * G
    if dead:
        w.dead.add(out)
    n = len(w.log)
    for _ in range(2):
        _change(w, [r for r in every if r not in (out, other)])
        assert w.cards.cards[other].state == FC.OUT and not w.memory[other] and w.cards.error == ""
        _change(w, [r for r in every if r != out])
        assert w.cards.cards[other].state == FC.IN and w.cards.error == "" and w.mapped[other] == EVERY[other] - {out}
    assert not [x for x in w.log[n:] if x[0] == "asked in vain"] and not [x for x in _opened(w, n) if out in x]
    s = {c["seat"]: c for c in w.cards.state()["cards"]}
    assert all(s[r]["can_leave"] and not s[r]["why_not"] for r in TIER if r != out)
    if dead:                                                 # (it does not come back before the next start; that is said, and nobody else pays for it)
        assert "does not say what is free there" in _change(w, every, 409)["why"]
        return
    assert "is in use" in _change(w, every, 409)["why"]
    w.foreign[out], n = 0, len(w.log)
    _change(w, every)
    assert _as_before(w) and w.mapped == EVERY and not w.known and all(c.state == FC.IN for c in w.cards.cards.values()) and w.cards.error == ""
    assert [x for x in _opened(w, n) if x[0] == out] == [(out, r) for r in TIER if r != out]


def test_a_card_that_is_slow_to_let_go_of_the_others_goes_all_the_same(world):
    """Nobody waits at the door for that; when it is out somebody does."""
    w = world()
    w.slow[4] = 2 * FC.LET_GO_S
    _change(w, [0, 1, 2, 3])
    assert w.cards.cards[4].state == FC.OUT and not w.memory[4] and not w.cards.sees[4] and w.cards.error == "", w.cards.cards[4].why
    w.cards.sees[4][0] = True
    assert "V100 b is out and still has the memory of RTX 3080 a open: no answer" in _change(w, [0, 2, 3], 409)["why"] and 1 in w.group


@pytest.mark.parametrize("out,other", ((4, 1), (1, 4)))
def test_what_it_has_kept_open_is_asked_for_before_anything_is_touched(world, monkeypatch, out, other):
    """It went all the same. When one of the others is to go it is in the way: it lets go then, or that one stays."""
    w = world()
    monkeypatch.setattr(FC, "LET_GO_S", 0.2)
    every, names = [0, 1, 2, 3, 4], {r: c.name for r, c in w.cards.cards.items()}
    w.no[f"unbind{out}"] = "a loader still reads there"
    _change(w, [r for r in every if r != out])
    assert w.cards.cards[out].state == FC.OUT and not w.memory[out] and all(out in w.mapped[r] for r in TIER if r != out)
    begun = lambda: len([x for x in w.log if x[0] in ("take", "out", "gave")])                                    # noqa: E731
    n = begun()
    got = _change(w, [r for r in every if r not in (out, other)], 409)
    assert got["why"] == f"{names[out]} is out and still has the memory of {names[other]} open: a loader still reads there" and begun() == n and w.memory[other] and other in w.group
    w.no.clear()
    _change(w, [r for r in every if r not in (out, other)])
    assert w.cards.cards[other].state == FC.OUT and w.cards.error == ""
    _change(w, every)
    assert w.mapped == EVERY and _as_before(w) and w.cards.error == ""


def test_one_that_comes_back_sees_who_is_there_and_is_seen_by_who_comes_later(world):
    w = world()
    _change(w, [0, 1, 2, 3])
    _change(w, [0, 2, 3])
    _change(w, [0, 2, 3, 4])                                 # (card 4 is back, card 1 is out)
    assert w.mapped[4] == EVERY[4] - {1} and not w.mapped[1] and w.known == {(r, TIER[1]) for r in (0, 2, 3, 4)}, "its driver knows the RAM the experts of card 1 are in"
    _change(w, [0, 1, 2, 3, 4])
    assert w.mapped == EVERY and not w.known and _as_before(w)
    _change(w, [0, 1, 2])
    _change(w, [0, 1, 2, 3, 4])                              # (two at once)
    assert w.mapped == EVERY and not w.known and _as_before(w) and w.cards.error == ""
    _change(w, [0, 1, 2, 3])
    _change(w, [0, 1, 2, 4])                                 # (one for the other)
    assert w.mapped[4] == EVERY[4] - {3} and not w.mapped[3] and w.cards.error == ""


@pytest.mark.parametrize("done", ("done", "not done"))
def test_one_that_has_let_go_too_late_sees_the_other_again(world, monkeypatch, done):
    """The change was refused by then, and nobody has heard that it did. Back in the rounds without that way it would refuse every expert who is to come over it."""
    w = world()
    monkeypatch.setattr(FC, "LET_GO_S", 0.2)
    w.no["unbind4"] = "a loader still reads there"
    _change(w, [0, 1, 2, 3])
    w.no.clear()
    w.no["unbind4?"] = done
    assert "V100 b is out and still has the memory of RTX 3080 a open: no answer" in _change(w, [0, 2, 3], 409)["why"]
    assert (4 in w.mapped[1]) == (done != "done") and w.memory[1] and 1 in w.group
    n = len(w.log)
    _change(w, [0, 1, 2, 3, 4])
    assert w.mapped == EVERY and (4, 1) in _opened(w, n) and w.cards.error == ""


def test_the_same_where_the_other_was_on_its_way_out_already(world, monkeypatch):
    w = world()
    monkeypatch.setattr(FC, "LET_GO_S", 0.2)
    w.no["unbind3"] = "a loader still reads there"           # (card 3 goes first, keeps card 4's memory open, and is asked for it once more)
    _change(w, [0, 1, 2])
    assert w.cards.cards[3].state == FC.OUT and w.cards.cards[4].state == FC.IN and "V100 a may have its memory open: a loader still reads there" in w.cards.cards[4].why and w.memory[4] and w.mapped[4] == EVERY[4]
    w.no.clear()
    _change(w, [0, 1, 2, 3, 4])
    assert w.mapped == EVERY and _as_before(w) and w.cards.error == ""


def test_of_two_that_have_failed_the_one_that_answers_comes_back(world):
    w = world()
    w.no.update(parked="a kernel still runs there", stands="it waits for a layer")
    _change(w, [0, 1, 2])
    assert w.cards.cards[3].state == w.cards.cards[4].state == FC.FAILED
    w.no.clear()
    w.dead.add(3)
    _change(w, [0, 1, 2, 3, 4])
    assert w.cards.cards[4].state == FC.IN and w.cards.cards[3].state == FC.FAILED and w.group == {1, 2, 4} and w.cards.error == "", "it has kept its memory: nobody needs the other one for that"


def test_a_card_whose_driver_keeps_the_ram_stays(world):
    w = world()
    w.no[f"{LR.LET_GO}4!"] = "the driver still holds 512 MiB"
    _change(w, [0, 1, 2, 3])
    c = w.cards.cards[4]
    assert c.state == FC.IN and w.memory[4] and "its driver has the RAM of card tier 5: the driver still holds 512 MiB" in c.why and w.mapped == EVERY and _as_before(w)
    w.no.clear()
    _change(w, [0, 1, 2, 3])
    assert c.state == FC.OUT


@pytest.mark.parametrize("what", ("rebind4", "take_again!"))
def test_a_card_that_does_not_see_the_others_again_stays_out(world, what):
    w = world()
    _change(w, [0, 1, 2, 3])
    _change(w, [0, 1, 3])
    _change(w, [0, 1, 2, 3])                                 # (card 2 has gone and come meanwhile)
    real = w.cards._must
    if what == "take_again!":                                # (it does not say where its memory is)
        w.cards._must = lambda r, x, **k: (_ for _ in ()).throw(FC.Refused("not today")) if (r, x) == (2, "take_again") else real(r, x, **k)
    else:
        w.no[what] = "not today"
    _change(w, [0, 1, 2, 3, 4])
    c = w.cards.cards[4]
    assert c.state == FC.OUT and "V100 b does not see RTX 3080 " in c.why and ": not today" in c.why and not w.memory[4] and not w.mapped[4] and not any(r == 4 for r, _t in w.known), c.why
    assert not any(4 in seen for seen in w.mapped.values()) and not w.cards.sees[4], "it is another program's as before"
    w.cards._must = real
    w.no.clear()
    n = len(w.log)
    _change(w, [0, 1, 2, 3, 4])
    assert c.state == FC.IN and w.mapped == EVERY and _as_before(w) and (4, 2) in _opened(w, n)


def test_one_that_has_failed_and_says_nothing_keeps_the_others_in_but_nobody_out(world):
    """It stands in the middle of a round and has the others' memory open."""
    w = world()
    _change(w, [0, 1, 2, 3])
    w.no.update(parked="a kernel still runs there", stands="it waits for a layer")
    _change(w, [0, 1, 2])
    assert w.cards.cards[3].state == FC.FAILED
    w.no.clear()
    w.dead.add(3)
    got = _change(w, [0, 2, 3], 409)
    assert got["why"].startswith("V100 a has failed and still has the memory of RTX 3080 a open: ") and w.memory[1]
    _change(w, [0, 1, 2, 3, 4])
    assert w.cards.cards[4].state == FC.IN and w.cards.cards[3].state == FC.FAILED and w.mapped[4] == EVERY[4] - {3} and 4 in w.group


def _one_has_failed(w):
    """Card 4 is out, and card 3 has failed, in the group's eyes for good: it does what it is asked, but never comes to rest."""
    _change(w, [0, 1, 2, 3])
    w.no.update(parked="a kernel still runs there", stands="it waits for a layer")
    _change(w, [0, 1, 2])
    w.no.pop("stands")
    assert w.cards.cards[3].state == FC.FAILED and w.cards.cards[4].state == FC.OUT


@pytest.mark.parametrize("done", ("done", "not done"))
def test_memory_does_not_go_that_somebody_was_told_of_who_has_not_answered(world, done):
    """He may have it open by now, or open it in a moment, and write his pattern into what is another program's by then."""
    w = world()
    _one_has_failed(w)
    w.no["rebind3?"] = done
    w.hangs.add(3)
    _change(w, [0, 1, 2, 3, 4])
    c = w.cards.cards[4]
    assert c.state == FC.FAILED and w.memory[4] and "V100 a may have its memory open: no answer" in c.why and (3 in w.mapped[4]) == (done == "done"), (c.state, c.why)
    assert "V100 a has failed and still has the memory of V100 b open" in _change(w, [0, 1, 2, 3], 409)["why"] and w.memory[4]
    w.dead.clear(), w.no.clear()                             # (he answers after all)
    _change(w, [0, 1, 2, 3, 4])
    assert w.mapped == EVERY and _as_before(w) and w.cards.error == ""


def test_who_was_never_told_of_it_keeps_no_memory_from_going(world):
    w = world()
    _one_has_failed(w)
    w.dead.add(3)
    w.no["rebind2"] = "not today"
    _change(w, [0, 1, 2, 3, 4])
    c = w.cards.cards[4]
    assert c.state == FC.OUT and not w.memory[4] and not w.mapped[4] and "not today" in c.why, (c.state, c.why)


def test_the_outside_sees_that_a_card_that_is_out_is_in_use(world):
    w = world()
    _change(w, [0, 1, 2, 3])
    w.cards.keep_saying(0.02)
    read = lambda r: json.load(open(w.path))["cards"][r]                                                          # noqa: E731
    w.foreign[4] = 9 * G
    end = time.monotonic() + 5
    while "V100 b is in use: 9.0 GiB" not in read(4)["why_not"]:
        assert time.monotonic() < end
        time.sleep(0.01)
    assert read(1)["can_leave"] and read(1)["why_not"] == ""
    w.foreign[4] = 0
    while read(4)["why_not"]:
        assert time.monotonic() < end
        time.sleep(0.01)
    _change(w, [0, 1, 2, 3, 4])
    assert w.cards.cards[4].state == FC.IN and w.cards.error == "", "a look and a change do not get in each other's way"


def test_a_card_somebody_else_uses_does_not_come_back(world):
    w = world()
    _change(w, [0, 1, 2, 3])
    w.foreign[4] = 9 * G
    got = _change(w, [0, 1, 2, 3, 4], 409)
    assert got["why"] == "V100 b is in use: 9.0 GiB of its memory are somebody else's, 6.0 of the 15.0 GiB it needs are free" and w.cards.cards[4].state == FC.OUT
    w.foreign[4] = 0
    _change(w, [0, 1, 2, 3, 4])
    assert w.cards.cards[4].state == FC.IN


@pytest.mark.parametrize("what,state", (("take_again!", FC.OUT), ("rebind0", FC.OUT), ("rebind3", FC.OUT), ("table", FC.FAILED), ("settled4!", FC.FAILED)))
def test_where_it_goes_wrong_on_the_way_in(world, what, state):
    w = world()
    _change(w, [0, 1, 2, 3])
    w.no[what] = "not today"
    _change(w, [0, 1, 2, 3, 4])
    c = w.cards.cards[4]
    assert c.state == state and "not today" in c.why and 4 not in w.group, (c.state, c.why)
    if state == FC.OUT:
        assert not w.memory[4] and not w.mapped[4], "it is another program's as before"
    w.no.clear()
    _change(w, [0, 1, 2, 3, 4])
    assert c.state == FC.IN and _as_before(w) and w.group == set(TIER)


@pytest.mark.parametrize("first,then", (("rebind0", "give_back!"), ("rebind3", "give_back!"), ("take_again?", ""), ("settled4?", ""), ("reading", "")))
@pytest.mark.parametrize("done", ("done", "not done"))
def test_a_card_that_has_its_memory_again_is_not_out(world, first, then, done):
    """Said to be out it would be anybody's, and its own memory would keep it out for good: "in use by somebody else". And who does not answer has not said no: it may have done it."""
    w = world()
    _change(w, [0, 1, 2, 3])
    w.no.update({k: done if k.endswith("?") else "not today" for k in (first, then) if k})
    _change(w, [0, 1, 2, 3, 4])
    c = w.cards.cards[4]
    assert c.state == FC.FAILED and 4 not in w.group and w.memory[4] == (first != "take_again?" or done == "done"), (c.state, c.why)
    assert first != "reading" or ("leave it", 3) in w.log, "nobody waits for the table any more"
    w.no.clear()
    if then:                                                 # (asked for once more it gives its memory back after all)
        _change(w, [0, 1, 2, 3])
        assert c.state == FC.OUT and not w.memory[4]
    _change(w, [0, 1, 2, 3, 4])
    assert c.state == FC.IN and _as_before(w) and w.group == set(TIER) and w.cards.error == "" and not w.known


def test_who_was_refused_is_what_he_was(world):
    """A card that keeps its memory and is refused early on the way in is not out."""
    w = world()
    w.no.update({"give_back!": "somebody sees it", "stands": "not yet"})
    _change(w, [0, 1, 2, 3])
    c, ask = w.cards.cards[4], w.cards._not_free
    w.cards._not_free = lambda c: "" if threading.current_thread() is not w.cards.thread else "its process does not say"
    _change(w, [0, 1, 2, 3, 4])
    assert c.state == FC.FAILED and w.memory[4] and "does not say" in w.cards.error
    w.cards._not_free = ask
    w.no.clear()
    _change(w, [0, 1, 2, 3, 4])
    assert c.state == FC.IN and _as_before(w)


def test_who_still_lives_in_the_ram_he_borrowed_is_waited_for_before_the_card_goes_again(world):
    """The way home stuck, the card is in, and its experts compute out of the rows in RAM: their pages stay, whatever is asked for next."""
    w = world()
    _change(w, [0, 1, 2, 3])
    w.no["home"] = "the exchange is busy with others"
    _change(w, [0, 1, 2, 3, 4])
    c, inside = w.cards.cards[4], set(w.later.inside)
    assert c.state == FC.IN and inside and "stays in use" in w.cards.error and w.later.there and ("give", TIER[4]) not in w.log
    _change(w, [0, 1, 2, 3])
    assert c.state == FC.IN and "still in use" in w.cards.error and w.later.inside == inside and w.later.there and ("give", TIER[4]) not in w.log and 4 in w.group
    w.no.clear()
    _change(w, [0, 1, 2, 3])
    assert c.state == FC.OUT and [x[0] for x in w.log if x[0] in ("take", "give")] == ["take", "give", "take"] and w.ram == 60 * G + 4 * G - 24 * ROW
    _change(w, [0, 1, 2, 3, 4])
    assert c.state == FC.IN and _as_before(w) and not w.later.there


def _by_itself(w, s=60.0):
    """The server looks what is still to do, ``s`` later. -> had it something?"""
    w.skew += s
    did = w.cards.see_to_it()
    if did:
        w.cards.thread.join(30)
    assert not w.cards.changing
    return did


@pytest.mark.parametrize("clears", (True, False))
def test_the_next_card_comes_when_the_first_ones_ram_is_back(world, clears):
    """Two cards are out, the first is back, two of its experts stay in the RAM it had borrowed, and the driver of the first card has no room for the second one's memory beside that. RED before: it was tried halfway, refused
    (cudaHostRegister, error 2), and stayed out, and nobody asked for that RAM again before the first one was to go once more. MUTANTS (no look at what fits; no try by itself)."""
    w = world()
    w.limit = 4 * G + 2 * G                                  # (all four, and what the experts of one card borrow, 1.5 GiB; not two)
    _change(w, [0, 1, 2])
    assert w.cards.error == "" and w.cards.cards[3].state == w.cards.cards[4].state == FC.OUT
    w.no["home"] = "they live well there"
    _change(w, [0, 1, 2, 3, 4])
    a, b = w.cards.cards[3], w.cards.cards[4]
    said = lambda: next(c for c in w.cards.state()["cards"] if c["seat"] == 4)                                  # noqa: E731
    assert a.state == FC.IN and b.state == FC.OUT and w.later.there and ("opens", 0, 4) not in w.log and not w.memory[4], "nothing is tried that would be refused halfway"
    assert "register" in b.why and "V100 a" in b.why and said()["needs_restart"] is False and not w.cards.see_to_it(), "not at once"
    if clears:
        w.no.clear()
        assert _by_itself(w) and a.state == b.state == FC.IN and _as_before(w) and not w.later.there and w.ram == 60 * G and w.cards.error == "" and not said()["needs_restart"]
        assert not _by_itself(w), "nothing is left to do"
        return
    for _ in range(FC.TRIES):
        assert said()["needs_restart"] is False and _by_itself(w)
    assert b.state == FC.OUT and said()["needs_restart"] is True and "comes back with the next start" in said()["why_not"] and w.group == {1, 2, 3} and not w.memory[4]
    w.no.clear()
    assert TIER[3] in w.later.there and _by_itself(w, FC.RAM_AGAIN_S[-1]) and list(w.later.there) == [TIER[4]] and b.state == FC.OUT, "the RAM is asked for all the same, the card is not"
    _change(w, [0, 1, 2, 3, 4])                              # (whoever asks for it has it tried)
    assert b.state == FC.IN and said()["needs_restart"] is False and _as_before(w)


def test_a_fault_with_that_ram_costs_the_next_card_nothing(world):
    """RED before: the change ended there, and the card that was to come stood at "joining" for good."""
    w = world()
    w.limit = 4 * G + 2 * G
    _change(w, [0, 1, 2])
    w.no["home"] = "they live well there"
    _change(w, [0, 1, 2, 3, 4])
    a, b = w.cards.cards[3], w.cards.cards[4]
    assert a.state == FC.IN and b.state == FC.OUT and TIER[3] in w.later.there
    w.no.clear()
    asked, real = [], w.cards.w.empty

    def empty(d, t, later):
        asked.append(t)
        if len(asked) == 1:
            raise ValueError("a fault of somebody's")
        return real(d, t, later)

    w.cards.w = w.cards.w._replace(empty=empty)
    assert _by_itself(w) and a.state == b.state == FC.IN and not w.later.there and _as_before(w), (a.state, b.state, w.cards.error)
    assert asked == [TIER[3], TIER[3], TIER[4]]


def test_ram_that_stays_in_use_is_asked_for_less_and_less_often(world):
    """Each time nobody can change anything for some seconds."""
    w = world()
    _change(w, [0, 1, 2, 3])
    w.no["home"] = "they live well there"
    _change(w, [0, 1, 2, 3, 4])
    for s in (*FC.RAM_AGAIN_S, FC.RAM_AGAIN_S[-1]):
        assert w.later.there and not _by_itself(w, s - 4.0) and _by_itself(w, 4.0), s
    w.no.clear()
    assert _by_itself(w, FC.RAM_AGAIN_S[-1]) and not w.later.there and not w.cards.owes and not _by_itself(w, 1000.0) and _as_before(w)


def test_a_way_that_was_refused_is_tried_again(world):
    w = world()
    _change(w, [0, 1, 2, 3])
    w.no["rebind2"] = 1
    _change(w, [0, 1, 2, 3, 4])
    c = w.cards.cards[4]
    assert c.state == FC.OUT and "a way to it is not" in c.why
    assert _by_itself(w) and c.state == FC.IN and _as_before(w) and not w.cards.again


@pytest.mark.parametrize("what", ("somebody has it", "it is to stay out"))
def test_what_is_not_wanted_any_more_is_not_tried(world, what):
    """Given to another program while the server waited for its time, or told to stay out: neither comes back by itself."""
    w = world()
    _change(w, [0, 1, 2, 3])
    w.no["rebind2"] = 1
    _change(w, [0, 1, 2, 3, 4])
    if what == "somebody has it":
        w.foreign[4] = 9 * G
    else:
        _change(w, [0, 1, 2, 3], 200)
    assert not _by_itself(w) and w.cards.cards[4].state == FC.OUT and not w.cards.cards[4].needs_restart
    w.foreign[4] = 0
    assert not _by_itself(w) and w.cards.cards[4].state == FC.OUT


def test_a_card_that_could_not_come_back_does_not_go(world):
    """What its driver registers is planned with a margin: with that used up a card would go and not be seen again. The outside reads it before it asks."""
    w = world()
    w.limit = 4 * G - 1
    w.cards._measure()
    s = w.cards.state()["cards"]
    assert not any(c["can_leave"] for c in s) and all("could not come back" in c["why_not"] for c in s[1:])
    got = _change(w, [0, 1, 2, 3], 409)
    assert "V100 b: it could not come back" in got["why"] and not w.log and w.group == set(TIER)
    w.limit = 4 * G
    _change(w, [0, 1, 2, 3])
    assert w.cards.cards[4].state == FC.OUT


@pytest.mark.parametrize("when", ("home", "leaving", "parked", "reading"))
def test_a_long_prompt_is_no_reason_to_give_up(world, monkeypatch, when):
    """Its passes take longer than :data:`STUCK_S` together, and nothing moves meanwhile: neither an expert nor a card's word. What is stuck is told by how often the scheduler came by."""
    w = world()
    monkeypatch.setattr(FC, "STUCK_S", 20.0)
    if when in ("home", "reading"):
        _change(w, [0, 1, 2, 3])
    w.no[{"leaving": "moves"}.get(when, when)] = "a prompt is computed"
    want = [0, 1, 2, 3, 4] if when in ("home", "reading") else [0, 1, 2, 3]
    assert w.cards.want(want)["code"] == 202
    time.sleep(0.5)
    w.passes = 12                                            # (240 s by the clock, 12 looks)
    while w.passes:
        time.sleep(0.01)
    time.sleep(0.2)
    assert w.skew == 240.0 and w.cards.changing, w.cards.error
    w.no.clear()
    w.cards.thread.join(30)
    c = w.cards.cards[4]
    assert c.state == (FC.IN if 4 in want else FC.OUT) and w.cards.error == "" and c.why == "", (c.state, w.cards.error)
    assert _as_before(w) and not w.later.there if 4 in want else not w.memory[4]


def test_what_has_begun_counts(world):
    """A step that is in the middle of it when its time is up, and takes a while, has not been refused: the first round without the card, or with it, would be told and nobody would believe it."""
    w = world()
    n = []

    def slow():
        n.append(1)
        time.sleep(0.4)
        return "done"

    assert w.cards.at_round(slow, "a step", 0.0) == "done" and n == [1]
    with pytest.raises(FC.Refused, match="a step: not in"):
        w.cards.at_round(lambda: n.append(2), "a step", 0.05)
    k = len(n)
    time.sleep(0.05)
    assert len(n) == k, "nobody asks again behind that"


def test_the_ram_stays_until_everybody_has_left_it(world, monkeypatch):
    w = world()
    monkeypatch.setattr(FC, "STUCK_S", 20.0)                 # (nobody is stuck here, however slow the machine is)
    _change(w, [0, 1, 2, 3])
    w.no["home"] = "the exchange is busy with others"
    w.no["ram_named"] = 5                                    # (.. and an order that names one of its rows is answered last)
    assert w.cards.want([0, 1, 2, 3, 4])["code"] == 202
    time.sleep(0.6)
    assert ("give", TIER[4]) not in w.log and ("through", TIER[4]) not in w.log and w.cards.cards[4].state == FC.JOINING and 4 in w.group
    w.no.pop("home")
    w.cards.thread.join(30)
    assert w.cards.cards[4].state == FC.IN and w.log[-2:] == [("give", TIER[4]), ("through", TIER[4])] and _as_before(w) and w.no["ram_named"] == 0


def test_who_moves_in_while_the_last_rounds_run_out_is_not_forgotten(world, monkeypatch):
    """Between "nobody lives there" and "the bytes are void" lie rounds, and somebody whose copy still lies in such a row may move onto it."""
    w = world()
    monkeypatch.setattr(FC, "STUCK_S", 20.0)                 # (nobody is stuck here, however slow the machine is)
    _change(w, [0, 1, 2, 3])
    looks, late = [], (TIER[4], 0, int(np.flatnonzero(w.T[0] == CPU)[0]))

    def over():
        looks.append(1)
        if len(looks) == 1:
            w.no["home"] = "for now"
            w.later.inside.add(late)
        return len(looks) > 1

    real, n = Empty.ram_named, []

    def named(self):
        n.append(bool(self.rest()))
        if sum(n[-20:]) == 20:
            w.no.clear()
        return real(self)

    w.cards.w.drv._bufswap._old_rounds_over = over
    Empty.ram_named = named
    try:
        _change(w, [0, 1, 2, 3, 4])
    finally:
        Empty.ram_named = real
    assert w.cards.cards[4].state == FC.IN and w.cards.error == "" and not w.later.inside and w.log[-2:] == [("give", TIER[4]), ("through", TIER[4])] and len(looks) > 1


def test_ram_somebody_did_not_let_go_of_is_asked_for_again(world):
    w = world()
    _change(w, [0, 1, 2, 3])
    w.no["give"] = "card 2 has not let go of it"
    _change(w, [0, 1, 2, 3, 4])
    assert w.cards.cards[4].state == FC.IN and "that RAM is not free yet" in w.cards.error and w.later.there
    w.no.clear()
    _change(w, [0, 1, 2, 3])
    assert w.cards.cards[4].state == FC.OUT and [x for x in w.log if x[0] in ("take", "give")] == [("take", 5), ("give", 5), ("take", 5)]


# ---- the server's ends -----------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("late", (False, True))
def test_it_is_made_of_what_the_server_has(tmp_path, monkeypatch, caplog, late):
    """At the scheduler's first turn, once; the parts by the names they have there. ``late``: a card has something else to do then, for longer than anybody waits."""
    import torch

    from flliper.srt import formhp_card_orders as CO
    from flliper.srt import formhp_scheduler_hooks as H
    from flliper.srt.layers.moe import formhp_peer_cold as PC
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    caplog.set_level("INFO")
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    monkeypatch.setattr(FC, "_HERE", {"cards": None, "off": ""})
    monkeypatch.setitem(PC.SHARE, "share", None)
    assert FC.due() and not FC.pipeline_rests() and H.round_tick_pending(NS()) == "cards", "the loop does not go to rest in front of its first turn"
    monkeypatch.setattr(FF, "_BORN", time.time() - 5)
    FC.tick()
    assert FC._HERE["cards"] is None and "no room for a card's experts" in FC._HERE["off"] and not FC.due(), "said once"
    assert FF.state()[0] == 404 and "no room for a card's experts" in FF.state()[1]["why"]
    T = np.full((L, E), CPU, np.int8)
    share = NS(layout={"later": {1: {}, 4: {}}, "host_pid": os.getpid(), "born": 77})
    ex = NS(geometry=NS(peers=(1, 2, 3, 4)))
    backend = NS(gone=NS(set=lambda m: True))
    drv = NS(_bufswap=NS(), mailbox=NS(bar=NS(paths=NS(here=1, v100=(2, 3), readers={2: {-1, 3}, 3: {-1, 2}}, stays={}, station=None, opened=False, layers={}, fetch=""))), control=NS(ex=ex), live_map=None, host=NS(graph=NS(backend=backend), exchange=ex, peer_cold="cold"), store=NS(cpu={}), pinned_cpu_rows={},
             executor=NS(tables=NS(tier_of=T, cpu_row=T)))
    monkeypatch.setitem(PC.SHARE, "share", share)
    monkeypatch.setattr(SC, "_INSTALLED", drv)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(FC, "memory_of", lambda d: {"free": 1 * G, "total": 32 * G, "model": "NVIDIA GeForce RTX 5090", "uuid": "GPU-1"})
    about = lambda r: {"free": G, "total": 16 * G, "model": "Tesla V100-SXM2-16GB" if r > 2 else "NVIDIA GeForce RTX 3080", "uuid": f"GPU-{r}"}         # noqa: E731
    cards = [CO.Hands(CO.path_of(str(tmp_path), CO.server_of(share.layout), r), {"card_memory": lambda r=r: about(r), "stock_bytes": lambda: 0}).start() for r in (1, 2, 3, 4)]
    monkeypatch.setattr(FC, "_HERE", {"cards": None, "off": ""})
    monkeypatch.setattr(CO, "_LIVES", {})
    (tmp_path / "formhp-cards.order").write_text('{"n": 5, "what": "want", "more": {"seats": [0, 1, 2]}}')          # (what an earlier server was asked, and said)
    (tmp_path / "formhp-cards.answer").write_text('{"n": 1, "ok": true, "why": "", "got": {"code": 202, "why": "the old one"}}')
    monkeypatch.setattr(FC, "ASK_S", 0.2)
    monkeypatch.setattr(FC, "ASK_AGAIN_S", 0.05)

    def until(cond):
        end = time.monotonic() + 10
        while not cond():
            assert time.monotonic() < end
            time.sleep(0.002)

    if late:
        cards[1].stop = True
        cards[1].thread.join(5)
    try:
        t0 = time.monotonic()
        FC.tick()
        assert time.monotonic() - t0 < 0.15 and FC._HERE["cards"] is None, "the rounds do not wait for a card's answer"
        if late:
            until(lambda: "card 2" in FF.state()[1]["why"])
            assert not FC.due() and H.round_tick_pending(NS()) != "cards" and FF.ask({"in": [0, 1]})[0] == 404 and "card 1" not in FF.state()[1]["why"], "nor does the loop keep awake for it"
            time.sleep(0.6)
            cards[1] = CO.Hands(cards[1].path, cards[1].do).start()
        until(FC.due)
        FC.tick()
        c = FC._HERE["cards"]
        assert c is not None, FC._HERE["off"]
        s = json.load(open(FC.state_path(str(tmp_path))))
        assert [x["name"] for x in s["cards"]] == ["RTX 5090", "RTX 3080 a", "RTX 3080 b", "V100 a", "V100 b"] and s["cards"][3]["uuid"] == "GPU-3" and s["cards"][3]["vram_used_mib"] == 15 << 10
        assert "FORMHP-LATER-ROWS" in s["cards"][2]["why_not"], "a card without an area"
        assert "memory of their own" in s["cards"][1]["why_not"] and s["cards"][3]["can_leave"]
        there, now = [], ["the scheduler's"]                 # (the word and the record go onto the stream of the rounds: test_formhp_card_streams_1229)
        monkeypatch.setattr(torch.cuda, "stream", lambda st: contextlib.nullcontext(now.append(st) if st is not None else None))
        drv.forward_stream = NS(query=lambda: False, wait_stream=lambda st: None)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: "the scheduler's")
        backend.gone.set = lambda m: there.append((m, now[-1])) or True
        c.w.seats.gone = backend.gone.set
        assert c.w.seats._tell({2}) == "" and there == [(4, drv.forward_stream)]
        assert c.w.cold() == "cold" and c.w.seats.gone is backend.gone.set and c.w.seats.busy(3) == "it was never emptied" and not FC.due()
        asked = [r.getMessage() for r in caplog.records if "asked again every" in r.getMessage()]
        assert len(asked) <= 2 * late and (not late or "card 2: " in asked[0]), asked
        said = [r.getMessage() for r in caplog.records if FC.MARK in r.getMessage()][-1]
        assert "RTX 5090 cannot leave" not in said and "RTX 3080 b cannot leave: this server was started without room" in said and "V100 a cannot leave" not in said, said
        time.sleep(3 * CO.LOOK_S)
        assert not c.changing and all(x.state == FC.IN for x in c.cards.values()) and not (tmp_path / "formhp-cards.order").exists() and not (tmp_path / "formhp-cards.answer").exists()
        want = CO.Orders({0: FC.asks_path(str(tmp_path))})
        assert want.all((0,), "want", 5.0, seats=[0, 1, 2, 3, 4])[0]["got"] == {"code": 200, "why": ""}
    finally:
        for h in [*cards, FC._HERE.get("asked")]:
            if h is not None:
                h.stop = True


def test_what_the_log_says_of_who_can_leave(world):
    """Whoever starts the server looks for these words before he asks for a card."""
    w = world()
    assert FC.who_can(w.cards) == "each partner can leave", "that the first card stays is no news"
    w.no["3080"] = "no"
    assert FC.who_can(w.cards) == "RTX 3080 a cannot leave: a 3080 cannot leave yet; RTX 3080 b cannot leave: a 3080 cannot leave yet"


def test_the_names_the_server_has():
    """What :func:`formhp_cards._made` reaches for is there under that name (its test above brings its own)."""
    import inspect

    from flliper.srt import formhp_graph_window as GW
    from flliper.srt import formhp_peerwake as PW
    from flliper.srt import formhp_worker_forward as WF
    from flliper.srt.layers.moe import formhp_cascade_wake as CW
    from flliper.srt.layers.moe import formhp_control as K
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    has = lambda cls, *names: all(f"self.{n} = " in inspect.getsource(cls.__init__) or f"self.{n}:" in inspect.getsource(cls.__init__) for n in names)      # noqa: E731
    assert has(SC.CascadeSwapDriver, "host", "control", "live_map", "mailbox", "store") and has(WF.FormhpHostRuntime, "exchange", "peer_cold", "graph") and has(GW.FormhpGraphRuntime, "backend")
    assert has(K.HostControl, "ex") and callable(PW.ring_ctrl) and callable(CW.notify)


def test_names():
    m = {0: "NVIDIA GeForce RTX 5090", 1: "NVIDIA GeForce RTX 3080", 2: "NVIDIA GeForce RTX 3080", 3: "Tesla V100-SXM2-16GB", 4: "Tesla V100-SXM2-16GB"}
    assert FC.names_of(m) == {0: "RTX 5090", 1: "RTX 3080 a", 2: "RTX 3080 b", 3: "V100 a", 4: "V100 b"}


# ---- the HTTP process ------------------------------------------------------------------------------------------------------------------------------------
def test_the_outside(world, tmp_path, monkeypatch):
    from flliper.srt import formhp_card_orders as CO

    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    monkeypatch.setattr(FF, "_ASK", {"orders": None})
    assert FF.state()[0] == 404 and FF.ask({"in": [0]})[0] == 404
    w = world()
    w.cards.path = FC.state_path(str(tmp_path))
    w.cards.say()
    me = CO.Hands(FC.asks_path(str(tmp_path)), {"want": lambda seats: w.cards.want(seats)}).start()
    try:
        code, s = FF.state()
        assert code == 200 and [c["name"] for c in s["cards"]][3:] == ["V100 a", "V100 b"] and s["cards"][4]["can_leave"] and not s["cards"][0]["can_leave"] and s["cards"][4]["ram_needed_mib"] == 1536
        assert s["host_ram"] == {"available_mib": 60 << 10, "keep_free_mib": 8 << 10}
        assert FF.ask([0, 1])[0] == 400 and FF.ask({"in": [0, 9]})[0] == 400
        code, got = FF.ask({"in": [0, 1, 2, 3]})
        assert code == 202 and got == {"why": ""}
        w.cards.thread.join(30)
        assert FF.state()[1]["cards"][4]["state"] == "out" and json.dumps(FF.state()[1])
        monkeypatch.setattr(FF, "_BORN", time.time() + 5)
        assert FF.state()[0] == 404, "an earlier server's word"
    finally:
        me.stop = True


def test_the_state_is_said_again_while_nothing_changes(world):
    w = world()
    w.cards.keep_saying(0.02)
    w.ram = 33 * G
    end = time.monotonic() + 5
    while json.load(open(w.path))["host_ram"]["available_mib"] != 33 << 10:
        assert time.monotonic() < end
        time.sleep(0.01)


def test_a_switch_that_is_seen_halfway_is_looked_at_again(world):
    """The scheduler's thread writes the tables, the outside's word comes from another."""
    w = world()
    e, slept = np.flatnonzero(w.T[1] == CPU)[:5], []
    w.T[1, e] = TIER[1]                                      # 6 and 5, in an area of 8
    w.cards.sleep = lambda s: (slept.append(s), w.T.__setitem__((1, e), CPU))
    assert w.cards.state()["cards"][1]["can_leave"] and slept == [FC.LOOK_S]
    w.T[1, e] = TIER[1]
    w.cards.sleep = slept.append
    s = w.cards.state()["cards"]
    assert not s[1]["can_leave"] and s[1]["why_not"] == "too many" and s[1]["ram_needed_mib"] == 0 and len(slept) == FC.LOOKS
    assert all(c["can_leave"] and c["ram_needed_mib"] for c in s[2:]), "the others have their word"
    assert w.cards.want([0, 2, 3, 4]) == {"code": 409, "why": "RTX 3080 a: too many"}


def test_a_card_that_cannot_be_reckoned_is_named_and_the_others_have_their_word(world):
    w = world()
    rows = w.cards.w.rows
    w.cards.w = w.cards.w._replace(rows=NS(**{**vars(rows), "nbytes": lambda lay, t, need: rows.nbytes(lay, t, need) if t != TIER[2] else 1 // 0}))
    s = w.cards.state()["cards"]
    assert s[2]["why_not"].startswith("what it takes to empty it is not known: ZeroDivisionError") and [c["can_leave"] for c in s] == [False, True, False, True, True]


def test_a_reason_is_logged_when_it_is_new(world, caplog):
    """Every five seconds the same line, with 59 experts or 60 in it: once."""
    w = world()
    for why in ("layer 33: 59 rows, there are 24", "layer 33: 60 rows, there are 24", "layer 7: 60 rows, there are 24", "no rows", "no rows", "layer 33: 59 rows, there are 24"):
        w.cards.state = lambda why=why: (_ for _ in ()).throw(ValueError(why))
        w.cards.say()
    said = [r.getMessage() for r in caplog.records if "its state is not written" in r.getMessage()]
    assert [m.split("ValueError: ")[1] for m in said] == ["layer 33: 59 rows, there are 24", "no rows", "layer 33: 59 rows, there are 24"]


def test_who_may_ask(tmp_path, monkeypatch):
    """Nobody without the key, from this machine as little as from elsewhere: a proxy here passes on what comes from outside."""
    import ast
    import inspect

    monkeypatch.delenv(FF.KEY_ENV, raising=False)
    assert "nobody can" in FF.allowed({}) and FF.allowed({"x-cards-key": ""}) and FF.allowed({"x-cards-key": "abc"})
    (tmp_path / "key").write_text("abc\n")
    monkeypatch.setenv(FF.KEY_ENV, str(tmp_path / "key"))
    assert FF.allowed({"x-cards-key": "abc"}) == "" and FF.allowed({"x-cards-key": "abd"}) and FF.allowed({}) and FF.allowed({"authorization": "Bearer abc"}), "the admin's word is another one"
    (tmp_path / "key").write_text("other")
    assert FF.allowed({"x-cards-key": "other"}) == "" and FF.allowed({"x-cards-key": "abc"}), "read anew each time"
    (tmp_path / "key").write_text("\n")
    assert FF.allowed({"x-cards-key": ""}) and FF.allowed({}), "an empty key opens nothing"
    # the server asks this of everybody, and before anything else
    path = os.path.join(os.path.dirname(inspect.getfile(FF)), "entrypoints", "http_server.py")
    fn = next(n for n in ast.parse(open(path).read()).body if getattr(n, "name", "") == "cards_change")
    assert ast.unparse(fn.body[1]) == "why = formhp_cards_front.allowed(request.headers)" and ast.unparse(fn.body[2]).startswith("if why:\n    return ORJSONResponse({'why': why}, status_code=403)")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
