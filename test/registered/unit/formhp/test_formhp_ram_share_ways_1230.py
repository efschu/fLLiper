# SPDX-License-Identifier: Apache-2.0
"""FORMHP-RAM-SHARE gives experts in host RAM away only where that ends a layer earlier.

The table that deals them goes by the processor's time as the rounds show it, and everybody reads the same RAM: with cards beside it the processor is slower, so the more was given away the more seemed worth giving. Now both
ways are held against each other in the same rounds. The world here is a server's rounds: layers with some experts in RAM each, the board, the tables as the kernels read them, the clock's sample of every sixteenth round;
how long everybody takes is the test's. What counts is what a round takes in the end, beside the two ways without a question: the processor alone, and the table alone. CPU only."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt.layers.moe import formhp_ram_share as RS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_ram_share_1225 import _board, _host  # noqa: E402
from test_formhp_ram_share_own_1227 import _own  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
L, EVERY, CARDS = 40, 16, 420.0


class Times:
    """us of a layer: the processor for m experts, alone or beside cards that read the RAM; the first card for k; a partner for k."""

    def __init__(self, alone=410.0, beside=610.0, first=(0.0, 1650.0, 3860.0), partner=(0.0, 2340.0, 3620.0, 4840.0, 5900.0), noise=0.15):
        self.alone, self.beside, self.first, self.partner, self.noise = alone, beside, first, partner, noise


#: everybody reads the same RAM: what the cards take the processor loses (a start of DeepSeek-V4.1 with EXL3 experts)
SAME_RAM = Times()
#: a slow processor beside cards that have a way of their own
OWN_WAY = Times(alone=1100.0, beside=1150.0, first=(0.0, 700.0, 1150.0), partner=(0.0, 900.0, 1300.0, 1700.0, 2100.0))


class Server:
    def __init__(self, monkeypatch, seed=1, mode="1", clock=EVERY, partners=(0, 1)):
        monkeypatch.setenv(RS.ENV, "0" if mode == "0" else "1"), monkeypatch.setenv(RS.ENV_LOOK, "0" if mode == "table" else "1")
        self.sh, self.r, self.rng = _board(L, 40), 0, np.random.default_rng(seed)
        self.h = _host(self.sh, cursor=lambda: self.r)
        self.h.every, self.h.own, self.clock = (lambda: clock), _own(self.sh, 2), clock
        self.h.own.off, self.h.costs.first, self.h.costs.own_most = "", (876.0, 502.0), 2
        for s in partners:
            self.sh.ram_ctl[s, RS.C_MAX], self.sh.ram_ctl[s, RS.C_EACH_NS], self.sh.ram_ctl[s, RS.C_OWN_NS], self.sh.ram_ctl[s, RS.C_READY] = 4, 1030000, 300000, RS.READY
        self.gave, self.uses = [], []

    def round(self, t, load=1.0, mean=2.6):
        """One round -> (what it took, how many were given away)."""
        h, r = self.h, self.r
        h.tick()
        h.announce(r)
        n = np.minimum(self.rng.poisson(mean, L), 14)
        ends, tier, legs, gave, cpu_rtt, wait = [], [], [], 0, [], []
        seats, take, mine = h.seat.numpy(), h.take.numpy(), h.own.take.numpy()
        for l in range(L):
            s = int(seats[l])
            k = min(int(take[l % 2, n[l]]), int(n[l])) if s >= 0 else 0
            j = min(int(mine[l % 2, n[l] - k]), int(n[l]) - k)
            m = int(n[l] - k - j)
            slow = load * float(self.rng.lognormal(0.0, t.noise))
            cpu = 0.0 if not m else (50.0 + (t.beside if k + j else t.alone) * m) * slow
            own, part = 200.0 + (t.first[j] - 200.0 if j else 0.0) * load, t.partner[k] * load if k else 0.0
            ready = max(CARDS, own, part)
            h.given[r % RS.RING, l] = RS.word(r, int(n[l]), s if k else -1, k, k, 0)
            h.own.words_h[r % RS.RING, l] = RS.word(r, int(n[l]) - k, -1, j, 0, 0)
            for q in (0, 1):
                self.sh.ram_taken[q, r % RS.RING, l] = RS.word(r, 0, q, k, k, 0) if k and q == s else RS.word(r, 0, -1, 0, 0, 0)
            ends.append(max(ready, cpu)), tier.append(own * 1e3), cpu_rtt.append(max(cpu, ready) * 1e3), wait.append(max(0.0, cpu - ready) * 1e3)
            legs.append([part if q == s and k else 150.0 for q in range(4)])
            gave += k + j
        self.r += 1
        if self.clock and r % self.clock == 0:
            h.observe({"cpu_rtt_l": cpu_rtt, "door_wait_l": wait, "host_tier_l": tier, "legs": {"seat_n_layers": list(range(L)), "seat_n": legs, "seat_c": [120.0] * L}}, r)
        self.gave.append(gave), self.uses.append(tuple(h.ways.use))
        return sum(ends) / 1e3

    def rounds(self, count, t, **k):
        """-> ms of a round, over the second half of them"""
        took = [self.round(t, **{a: (b(i) if callable(b) else b) for a, b in k.items()}) for i in range(count)]
        return float(np.mean(took[count // 2:]))


def test_what_it_costs_where_everybody_reads_the_same_ram(monkeypatch):
    """MUTANT (the table alone, as before): it gives a fifth of them away and every round is longer for it."""
    alone = Server(monkeypatch, mode="0").rounds(2000, SAME_RAM)
    w = Server(monkeypatch, mode="table")
    table = w.rounds(2000, SAME_RAM)
    assert w.h.count["wrong"] == 0 and np.mean(w.gave[1000:]) > 10 and table > 1.05 * alone, (table, alone, np.mean(w.gave[1000:]))
    w = Server(monkeypatch)
    took = w.rounds(2000, SAME_RAM)
    assert took < 1.01 * alone, (took, table, alone)
    plain = [g for r, g in enumerate(w.gave) if r >= 1000 and r % (EVERY * 4)]
    assert max(plain) == 0 and w.h.count["wrong"] == 0 and "nothing is given away" in w.h.line()


def test_where_the_cards_have_a_way_of_their_own_they_take_some(monkeypatch):
    alone, table = (Server(monkeypatch, mode=m).rounds(2000, OWN_WAY) for m in ("0", "table"))
    w = Server(monkeypatch)
    took = w.rounds(2000, OWN_WAY)
    assert table < 0.9 * alone and took < 1.04 * table, (took, table, alone)
    assert "given away at n=" in w.h.line() and w.h.count["wrong"] == 0


def test_nothing_is_given_away_before_both_ways_have_been_seen(monkeypatch):
    """The start: rounds in which the processor has them all, and sampled ones that go both ways, the halves in turn. Later one sampled round in four still does."""
    w = Server(monkeypatch)
    both = []
    for r in range(EVERY * 90):
        known, first = any(w.h.ways.gives), w.h.ways.rounds < RS.Ways.LAST
        w.round(OWN_WAY)
        g = RS.unpack(w.h.given.numpy()[r % RS.RING])
        gave = g["k"] + w.h.own.taken(r) > 0
        if not known and r % EVERY:
            assert not gave.any(), r
        if w.h._way:
            both.append((r, w.h._way, first))
            assert not gave[w.h._way - 1::2].any() and gave[2 - w.h._way::2].any(), r                      # one half is the processor's, the other goes by the table
    first, later = [x for x in both if x[2]], [x for x in both if not x[2]]
    assert any(w.h.ways.gives) and len(first) == RS.Ways.LAST and len(later) >= 10
    assert all(r % EVERY == 0 for r, _w, _k in both) and all(r % (4 * EVERY) == 0 for r, _w, _k in later)
    assert [x for _r, x, _k in later] == [1 + (i + len(first)) % 2 for i in range(len(later))]


@pytest.mark.parametrize("seed", range(2))
def test_it_follows_a_world_that_changes(monkeypatch, seed):
    """It must not stay where it once was: what is not in use is looked at all the time. MUTANT (no look any more once one way is chosen)."""
    best = {id(t): min(Server(monkeypatch, seed=seed, mode=m).rounds(800, t) for m in ("0", "table")) for t in (SAME_RAM, OWN_WAY)}
    w = Server(monkeypatch, seed=seed)
    for t in (SAME_RAM, OWN_WAY, SAME_RAM):
        took = w.rounds(3600, t)
        assert took < 1.06 * best[id(t)], (t is OWN_WAY, took, best[id(t)], w.h.line())


def test_an_n_too_rare_to_be_known_goes_as_the_next_smaller_one(monkeypatch):
    w = RS.Ways()
    for _ in range(RS.Ways.LAST):
        w.add([(1, 500.0), (3, 1500.0 + _), (4, 2000.0 - _)], [(1, 520.0), (3, 900.0 + _), (4, 1200.0 - _)])
    assert w.gives == [False, True, True, True, True] and w.use[1:6] == [False, False, True, True, True] and w.use[RS.MOST]
    for _ in range(RS.Ways.LAST):
        w.add([(1, 500.0), (3, 1500.0 + _), (4, 2000.0 - _), (12, 6000.0 + _)], [(1, 520.0), (3, 900.0 + _), (4, 1200.0 - _), (12, 7000.0 + _)])
    assert w.gives == [False, True, True, True, False] and "10+:" in w.told() and "given away at n=3-4,5-6,7-9" in w.told()


@pytest.mark.parametrize("seed", range(3))
def test_two_ways_that_cost_the_same_do_not_take_turns(monkeypatch, seed):
    """The processor alone ends a layer when the cards beside it do, but for the noise. MUTANT (whichever is ahead by a hair)."""
    w = Server(monkeypatch, seed=seed)
    n_of, us = lambda c: w.rng.integers(3, 9, c), lambda n: float((100.0 + 450.0 * n) * w.rng.lognormal(0.0, 0.25))  # noqa: E731
    uses = []
    for _ in range(1500):
        w.h.ways.add([(int(n), us(n)) for n in n_of(6)], [(int(n), us(n)) for n in n_of(6)])
        uses.append(tuple(w.h.ways.use[3:9]))
    turns = sum(a != b for a, b in zip(uses, uses[1:]))
    assert turns <= 8, turns                                                                                # (1 500 looks are an hour and a half of rounds of 60 ms)


def test_experts_that_change_places_weigh_on_both_ways_alike(monkeypatch):
    """For some hundred rounds at a time everything that reads the RAM takes up to twice as long. The two are never of different times."""
    busy = lambda i: 1.0 + 0.5 * (1 + np.sin(i / 90.0))  # noqa: E731
    for t in (SAME_RAM, OWN_WAY):
        best = min(Server(monkeypatch, mode=m).rounds(1200, t, load=busy) for m in ("0", "table"))
        w = Server(monkeypatch)
        assert w.rounds(3000, t, load=busy) < 1.05 * best
        assert sum(a != b for a, b in zip(w.uses[1500:], w.uses[1501:])) <= 4


def test_a_partner_that_was_slow_once_is_asked_again(monkeypatch):
    """Its price is seen only where it takes some: a figure that keeps it away would never be seen to fall. MUTANT (it does not grow old)."""
    w = Server(monkeypatch, partners=(0,))
    c = w.h.costs
    w.rounds(400, OWN_WAY)
    for _ in range(300):
        for k in range(1, 5):
            c.partner[0][k].add(60000.0)
    assert c.table(0, 4)[0][:9] == [0] * 9
    for n in range(EVERY * 200):
        w.round(OWN_WAY)
        if any(c.table(0, 4)[0][:9]):
            break
    assert EVERY * 20 < n < EVERY * 190
    w.rounds(600, OWN_WAY)
    assert c.partner_us(0, 1) < 2000.0


def test_the_ways_without_a_question(monkeypatch, caplog):
    w = Server(monkeypatch, mode="0")
    w.rounds(200, OWN_WAY)
    assert not any(w.gave) and w.h.ways.rounds == 0
    w = Server(monkeypatch, mode="table")
    w.rounds(200, OWN_WAY)
    assert w.h.ways.rounds == 0 and any(w.gave) and "not held against the processor alone" in w.h.line()
    monkeypatch.setenv(RS.ENV, "0")                                                                         # .. the switch file, while the server runs
    w.round(OWN_WAY)
    assert w.round(OWN_WAY) and w.gave[-1] == 0
    monkeypatch.setenv(RS.ENV, "1"), monkeypatch.setenv(RS.ENV_LOOK, "1")
    w.rounds(EVERY * 40, OWN_WAY)
    assert any(w.h.ways.gives) and w.gave[-1] > 0


def test_a_table_that_does_not_reach_the_card_ends_no_round(monkeypatch, caplog):
    w = Server(monkeypatch)
    w.rounds(100, OWN_WAY)
    monkeypatch.setattr(RS, "_push", lambda *_a: (_ for _ in ()).throw(RuntimeError("no pinned memory")))
    w.h._way = 0
    w.h.announce(EVERY * 8), w.h.announce(EVERY * 8 + 1), w.h.announce(EVERY * 9)
    assert caplog.text.count("did not reach the card") == 1


def test_the_halves_of_the_layers_have_tables_of_their_own():
    """The kernel itself: layer 0 and 2 keep them all, layer 1 gives away what its table says."""
    sh = _board(3)
    own, rnd = _own(sh, 2), torch.zeros(1, dtype=torch.int64)
    own.send([[0] * (RS.MOST + 1), [2] * (RS.MOST + 1)])
    s, ok = torch.tensor([[1, 2, 3, 4, -1, -1]], dtype=torch.int32), torch.ones(sh.R, dtype=torch.int8)
    for l, k in ((0, 0), (1, 2), (2, 0)):
        rnd.fill_(9)
        left, mine = own.split(l, s, ok, rnd)
        assert int((mine >= 0).sum()) == k and int((left >= 0).sum()) == 4 - k and int(own.taken(9)[l]) == k
