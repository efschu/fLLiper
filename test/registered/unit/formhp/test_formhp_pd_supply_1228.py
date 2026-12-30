# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the supply (formhp_pd_supply) and the home card's store (formhp_pd_home) on the CPU: every expert once a piece, nobody writes over one that is still read, whatever stands where; a partner card that
sends its rows over the real lane board on a thread of its own; and the plan (formhp_pd_plan)."""
import ctypes
import random
import threading
import time
import types

import numpy as np
import pytest
import torch

from flliper.srt import formhp_pd_plan as P
from flliper.srt import formhp_pd_supply as S
from flliper.srt.formhp_pd_supply import CARD, OWN, PUSH, RAM, Coming, Source, Supply

HID = 16


class Toy:
    """Experts that are matrices; ``where[(block, expert)]`` = the way each comes. What stands in a slot of the ring is somebody's until his sum is made."""

    def __init__(self, blocks, experts, seed=0, slow=0.0, ways=(OWN, RAM, CARD, PUSH)):
        g, self.rng = torch.Generator().manual_seed(seed), random.Random(seed)
        self.w = {(b, e): torch.randn((HID, HID), generator=g) / 4 for b in range(blocks) for e in range(experts)}
        self.way = {k: self.rng.choice(ways) for k in self.w}
        self.experts, self.slow, self.fails, self.log, self.asked = experts, slow, None, [], 0
        self.ring, self.owner, self.said = None, {}, []
        self.stays_from = 1 << 30                            # (the first slot whose expert stays when his sum is made)

    def open_ring(self, slots):
        self.ring = torch.full((slots, *next(iter(self.w.values())).shape), float("nan"))
        self.owner.clear()

    def close_ring(self):
        self.ring = None

    def sources(self, b):
        own, out = 0, []
        for e in range(self.experts):
            w = self.way[(b, e)]
            out.append(Source(w, (own if w == OWN else e,)))
            own += w == OWN
        return out

    def own(self, b):
        return torch.stack([self.w[(b, e)] for e in range(self.experts) if self.way[(b, e)] == OWN])

    def ahead(self, coming):
        self.said = list(coming)

    def bring(self, wave, after):
        for c in wave:
            if self.fails is not None:
                self.fails(c)
            while self.said and self.said[0] != c:           # (who is left out was announced, too)
                self.said.pop(0)
            assert self.said and self.said.pop(0) == c and c.slot not in self.owner, f"slot {c.slot} is still {self.owner.get(c.slot)}'s, or {c} was not announced"
            self.owner[c.slot] = (c.block, c.expert)
            self.ring[c.slot] = self.w[(c.block, c.expert)]
            if self.slow:
                time.sleep(self.rng.random() * self.slow)

    def kernel(self, out, x, block, where, lanes):
        for e, s in where:
            self.log.append(e)
            rows, k = (lanes.ids == e).nonzero(as_tuple=True)
            assert len(rows) == lanes.count[e]
            out.index_add_(0, rows, (x[rows] @ block[s]) * lanes.given[rows, k, None])
        if block is self.ring:
            for e, s in where:
                if s >= self.stays_from:
                    assert self.owner[s][1] == e, f"slot {s} has {self.owner[s]}, not expert {e}"
                    continue
                self.ring[s] = float("nan")
                del self.owner[s]


def routing(rows, experts, k, seed, of=None):
    """``k`` experts a row, every one of them by some row (if there are rows enough). ``of`` = only these are asked for."""
    g, those = torch.Generator().manual_seed(seed), torch.arange(experts) if of is None else torch.tensor(sorted(of))
    ids = torch.stack([those[torch.randperm(len(those), generator=g)[:k]] for _ in range(rows)])
    for t in range(rows):
        e = those[t % len(those)]
        if e not in ids[t]:
            ids[t, 0] = e
    return ids, torch.rand((rows, k), generator=g) + 0.1


def want(toy, b, x, ids, w):
    return torch.stack([sum((x[t] @ toy.w[(b, int(e))]) * w[t, i] for i, e in enumerate(ids[t])) for t in range(len(x))])


@pytest.mark.parametrize("slots,wave", [(4, 2), (6, 2), (12, 4), (64, 8)])
@pytest.mark.parametrize("ways", [(OWN, RAM, CARD, PUSH), (RAM,), (OWN,)])
def test_every_expert_once_a_piece(slots, wave, ways):
    toy = Toy(5, 13, slots + wave, slow=0.0004, ways=ways)
    toy.open_ring(slots)
    sup = Supply(toy, toy.kernel, lambda _b: 13, slots, wave)
    for piece in range(3):
        sup.begin(range(5))
        for b in range(5):
            ids, w = routing(40, 13, 3, 10 * piece + b)
            x, toy.log = torch.randn((40, HID), generator=torch.Generator().manual_seed(b)), []
            out = torch.zeros((40, HID))
            sup.add(b, out, x, ids, w)
            assert sorted(toy.log) == list(range(13)) and torch.allclose(out, want(toy, b, x, ids, w), atol=1e-4)
        sup.end()
        assert not toy.owner
    assert sup.total["pieces"] == 3 and sum(sup.total[k] for k in (OWN, RAM, CARD, PUSH)) == 3 * 5 * 13


def test_the_ring_may_have_another_length_from_piece_to_piece():
    """As long as the card's room allows: the piece before may have had a longer one or a shorter one, given up in the middle or not."""
    toy = Toy(3, 13, 5, slow=0.0002)
    toy.open_ring(32)
    sup = Supply(toy, toy.kernel, lambda _b: 13, 32, 4)
    for piece, turns in enumerate((2, 8, 3, 3, 7, 2)):
        sup.turns = turns
        sup.begin(range(3))
        for b in range(3 if piece != 2 else 1):
            ids, w = routing(20, 13, 3, 10 * piece + b)
            x, out = torch.randn((20, HID), generator=torch.Generator().manual_seed(b)), torch.zeros((20, HID))
            sup.add(b, out, x, ids, w)
            assert torch.allclose(out, want(toy, b, x, ids, w), atol=1e-4)
        sup.end()
        toy.owner.clear()
    assert sup.total["pieces"] == 5


def test_what_comes_from_card_to_card_comes_first():
    """Of every block, whatever the experts' numbers are: what another card has does not wait behind what the RAM's one link brings."""
    toy = Toy(3, 13, 4, ways=(RAM, OWN, PUSH, CARD))
    toy.open_ring(16)
    sup = Supply(toy, toy.kernel, lambda _b: 13, 16, 4)
    sup.begin([2, 0])
    ways = [[c.source.way for k in sup.todo[i][1] for c in sup.waves[k]] for i in range(2)]
    sup.end()
    for b, got in zip((2, 0), ways):
        assert got == sorted(got, key=(CARD, PUSH, RAM).index) and sorted(got) == sorted(w for (l, _e), w in toy.way.items() if l == b and w != OWN) and len(set(got)) == 3


def test_a_ring_of_another_length_from_piece_to_piece():
    """The compute's card lags behind its host, and the ring has two turns, then eight, then three: no wave is copied before the last compute that read one of its slots is through, whichever wave of the piece before
    that was. MUTANTS: the events of the piece before by their old places (a slot is written too early); a list that is too short (IndexError)."""
    toy, n = Toy(2, 40, 6, ways=(RAM,)), [0]
    toy.open_ring(32)
    sup = Supply(toy, None, lambda _b: 40, 8, 4)
    until = {}                                               # slot -> the event behind the last compute that read it
    bring, now = toy.bring, []

    def looked(wave, after):
        for c in wave:
            assert until.get(c.slot, 0) <= (after or 0), f"slot {c.slot} is read until event {until[c.slot]}, its copy waits for {after}"
        return bring(wave, after)

    def event():
        n[0] += 1
        for s in now:
            until[s] = n[0]
        now.clear()
        return n[0]

    def kernel(_out, _x, _block, where, _lanes):
        for _e, s in where:
            now.append(s)
            del toy.owner[s]

    toy.bring, sup._event, sup.kernel = looked, event, kernel
    for turns in (2, 8, 3, 3, 7):
        sup.turns = turns
        sup.begin([0, 1])
        for b in (0, 1):
            sup.add(b, None, None, *routing(20, 40, 3, b))
        sup.end()
    assert sup.total["pieces"] == 5


def test_the_runs_of_several_pieces_in_one_go():
    """A card of a pipeline computes blocks 3 and 4 of one piece, block 0 of the next, then 3 and 4 again: begun once, and the first wave of a run comes while the run before it is still computed."""
    toy, order = Toy(5, 13, 1, ways=(RAM, OWN, PUSH)), [3, 4, 0, 3, 4, 0, 3, 4]
    toy.open_ring(16)
    sup = Supply(toy, toy.kernel, lambda _b: 13, 16, 4)
    sup.begin(order)
    assert [s[0] + s[1] for s in sup.split] == [13] * len(order)
    ids, w = routing(20, 13, 3, 1)
    with pytest.raises(KeyError, match="block 0 is not the next one: .3, 4, 0, 3"):
        sup.add(0, torch.zeros((20, HID)), torch.randn((20, HID)), ids, w)
    for i, b in enumerate(order):
        x, toy.log, out = torch.randn((20, HID)), [], torch.zeros((20, HID))
        if b == 4:                                           # (nothing of the next run has been asked for by :meth:`add`)
            t0, last = time.monotonic(), sup.todo[i][1][-1]
            while i + 1 < len(order) and len(sup.came) <= last + 1 < len(sup.waves) and last + 1 - sup.turns < len(sup.done) and time.monotonic() - t0 < 5:
                time.sleep(1e-3)
        sup.add(b, out, x, ids, w)
        assert sorted(toy.log) == list(range(13)) and torch.allclose(out, want(toy, b, x, ids, w), atol=1e-4)
    with pytest.raises(KeyError):
        sup.add(3, torch.zeros((20, HID)), torch.randn((20, HID)), ids, w)
    sup.end()
    assert sup.total["pieces"] == 1 and not toy.owner


@pytest.mark.parametrize("given_up", [False, True])
def test_the_next_piece_writes_no_slot_the_card_still_reads(given_up):
    """The host is ahead of its card: when a piece begins, the card may still compute with what the piece before left in the ring. MUTANT (the first waves go at once): their ``after`` is None."""
    toy, seen = Toy(3, 12, 2, ways=(RAM,)), []
    toy.open_ring(8)
    bring = toy.bring
    toy.bring = lambda wave, after: seen.append((wave[0].slot // 4, after)) or bring(wave, after)
    sup, n = Supply(toy, toy.kernel, lambda _b: 12, 8, 4), [0]

    def event():
        n[0] += 1
        return n[0]

    sup._event = event                                       # (numbers in the place of the card's events)
    ids, w = routing(20, 12, 3, 1)
    sup.begin([0, 1])
    for b in [0] if given_up else [0, 1]:
        sup.add(b, torch.zeros((20, HID)), torch.randn((20, HID)), ids, w)
    sup.end()
    assert [a for _s, a in seen[:2]] == [None, None], "the very first ones wait for nobody"
    last, waves = n[0], len(sup.read)
    toy.owner.clear(), seen.clear()
    sup.begin([2])
    sup.add(2, torch.zeros((20, HID)), torch.randn((20, HID)), ids, w)
    sup.end()
    assert [a for _s, a in seen[:waves]] == ([last] * 2 if given_up else [last - 1, last]) and seen[2][1] == last + 1


@pytest.mark.parametrize("slots", [4, 8, 64])
def test_an_expert_nobody_asks_for_is_not_brought_once_that_is_known(slots):
    """The loader is ahead by the ring's length; from the moment the block's routing is known the others come only if a row goes to them. The sums are the same."""
    toy = Toy(3, 30, 9, ways=(RAM, CARD, OWN))
    toy.open_ring(slots)
    sup = Supply(toy, toy.kernel, lambda _b: 30, slots, 2)
    brought = []
    bring = toy.bring

    def looked(wave, after):
        while len(sup.done) < sup.turns and wave[0].block == 0 and sup.counts[0] is None and len(brought) >= min(slots, 6):              # (block 0: the routing is known before the ring is full)
            time.sleep(1e-3)
        brought.extend((c.block, c.expert) for c in wave)
        return bring(wave, after)

    toy.bring = looked
    for piece in range(2):
        brought.clear(), toy.owner.clear()
        sup.begin(range(3))
        for b in range(3):
            some = [e for e in range(30) if (e + b) % 3]     # (a third of the experts has no row)
            ids, w = routing(40, 30, 3, 10 * piece + b, some)
            x, toy.log, out = torch.randn((40, HID)), [], torch.zeros((40, HID))
            sup.add(b, out, x, ids, w)
            assert set(some) <= set(toy.log) <= {e for l, e in brought if l == b} | {e for e in range(30) if toy.way[(b, e)] == OWN} and len(set(toy.log)) == len(toy.log)
            assert torch.allclose(out, want(toy, b, x, ids, w), atol=1e-4)
        sup.end()
        far = [(b, e) for b in range(3) for e in range(30) if toy.way[(b, e)] != OWN]
        none = [(b, e) for b, e in far if not (e + b) % 3]
        assert set(far) - set(none) <= set(brought) and len(brought) == len(far) - sup.total["left out"] * (piece == 0) or piece
    assert sup.total["left out"] > 0 and sup.total["pieces"] == 2
    toy.owner.clear()


def test_who_had_the_most_rows_the_last_time_comes_first():
    toy = Toy(1, 24, 3, ways=(RAM, CARD))
    toy.open_ring(24)
    sup = Supply(toy, toy.kernel, lambda _b: 24, 24, 4)
    ids, w = routing(200, 24, 2, 5, list(range(0, 24, 2)))
    ids[:120, 0], ids[:120, 1] = 6, 8
    for piece in range(2):
        toy.owner.clear()
        sup.begin([0])
        order = [c.expert for wave in sup.waves for c in wave]
        sup.add(0, torch.zeros((200, HID)), torch.randn((200, HID)), ids, w)
        sup.end()
        rows = torch.bincount(ids.flatten(), minlength=24).tolist()
        if piece:
            for way in (CARD, RAM):
                mine = [rows[e] for e in order if toy.way[(0, e)] == way]
                assert mine == sorted(mine, reverse=True) and mine[-1] == 0
            assert [toy.way[(0, e)] for e in order] == sorted((toy.way[(0, e)] for e in order), key=(CARD, RAM).index), "and still from card to card before the RAM"


def test_an_expert_too_few_is_a_wrong_sum():
    toy = Toy(1, 9, 3)
    toy.open_ring(8)
    whole = toy.sources
    toy.sources = lambda b: whole(b)[:-1]
    sup = Supply(toy, toy.kernel, lambda _b: 9, 8, 4)
    sup.begin(range(1))
    ids, w = routing(30, 9, 3, 1)
    with pytest.raises(RuntimeError, match="WRONG SUM"):
        sup.add(0, torch.zeros((30, HID)), torch.randn((30, HID)), ids, w)
    sup.end()


def test_given_up_in_the_middle():
    """The prompt is gone, or a block has failed: the thread ends, the next piece begins with a clean ring."""
    toy = Toy(6, 11, 5, slow=0.001, ways=(RAM,))
    toy.open_ring(8)
    sup = Supply(toy, toy.kernel, lambda _b: 11, 8, 4)
    sup.begin(range(6))
    ids, w = routing(20, 11, 3, 1)
    sup.add(0, torch.zeros((20, HID)), torch.randn((20, HID)), ids, w)
    t = sup.thread
    sup.end()
    assert not t.is_alive() and sup.total["pieces"] == 0
    toy.owner.clear()
    sup.begin(range(2))
    for b in range(2):
        out, x = torch.zeros((20, HID)), torch.randn((20, HID))
        sup.add(b, out, x, ids, w)
        assert torch.allclose(out, want(toy, b, x, ids, w), atol=1e-4)
    sup.end()
    assert sup.total["pieces"] == 1


def test_what_does_not_come_is_said():
    toy = Toy(3, 11, 5, ways=(RAM,))
    toy.open_ring(8)

    def fails(c):
        if c.block == 1 and c.expert == 6:
            raise OSError("no such row")

    toy.fails = fails
    sup = Supply(toy, toy.kernel, lambda _b: 11, 8, 4)
    sup.begin(range(3))
    ids, w = routing(20, 11, 3, 1)
    sup.add(0, torch.zeros((20, HID)), torch.randn((20, HID)), ids, w)
    with pytest.raises(RuntimeError, match="did not come: OSError: no such row"):
        sup.add(1, torch.zeros((20, HID)), torch.randn((20, HID)), ids, w)
    sup.end()
    assert sup.thread is None and sup.total["pieces"] == 0


# ---- the home card's store --------------------------------------------------------------------------------------------------------------------------
class Share:
    """The cold file: two runs of bytes a row, a layer behind the other."""

    def __init__(self, layers, rows, ng, nd, seed):
        self.L, self.R, self.ng, self.nd = layers, rows, ng, nd
        self.flat = torch.from_numpy(np.random.default_rng(seed).integers(0, 255, layers * rows * (ng + nd), np.uint8))
        self.offs = np.array([[((l * rows + r) * (ng + nd), (l * rows + r) * (ng + nd) + ng) for r in range(rows)] for l in range(layers)], np.int64)
        self.held_back = {(l, rows - 1) for l in range(layers)}

    def base_ptr(self):
        return int(self.flat.data_ptr())

    def rows_here(self):
        here = np.ones((self.L, self.R), bool)
        for l, r in self.held_back:
            here[l, r] = False
        return here

    def geometry_of(self, _layer):
        return (self.ng,), (self.nd,), self.ng + self.nd, self.ng


@pytest.mark.parametrize("seed", range(4))
def test_the_home_card_finds_every_expert(monkeypatch, seed):
    """Rows in RAM the card copies itself, rows it may not, a 3080's over the switch, a V100's that sends them on its lane's thread: byte for byte what they are, in a ring shorter than a block."""
    import ctypes

    from flliper.srt import formhp_pd_home as H
    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, peer_tier
    from flliper.srt.layers.moe import formhp_bufswap_lanes as LN

    rng, layers, experts, ng, nd = random.Random(seed), 3, 40, 24, 8
    share = Share(layers, experts, ng, nd, seed)
    bytes_of, tier, slot, row = {}, *(torch.full((layers, experts), -1, dtype=torch.int64) for _ in range(3))
    cards = {s: np.random.default_rng(100 + s).integers(0, 255, (layers, experts, ng + nd), np.uint8) for s in range(4)}
    for l in range(layers):
        for e in range(experts):
            way = rng.choice(["host", "ram", "ram", "ram", 0, 1, 2, 3])
            if way == "host":
                tier[l, e], slot[l, e] = TIER_HOST, e
            elif way == "ram":
                tier[l, e], row[l, e] = TIER_CPU, (e + 7) % experts
                o = int(share.offs[l, int(row[l, e]), 0])
                bytes_of[l, e] = share.flat[o: o + ng + nd].numpy()
            else:
                tier[l, e], slot[l, e] = peer_tier(way), experts - 1 - e
                bytes_of[l, e] = cards[way][l, experts - 1 - e]
    pulled = []

    def runs(seat, l, there, places):
        assert seat in (0, 1)
        pulled.append(there)
        at = cards[seat].ctypes.data + (l * experts + there) * (ng + nd)
        return [(*places["w13"][:1], at, ng), (*places["w2"][:1], at + ng, nd)]

    words = np.zeros(LN.bytes_needed(4, 8) // 8, np.int64)
    board, over = LN.LaneBoard(words, 4, 8, True), threading.Event()
    land = H.Landing("", ng + nd, 8, types.SimpleNamespace(t=torch.zeros(8 * (ng + nd), dtype=torch.uint8)))
    opened = []

    def lane(seat):
        def copy(layer, _expert, at, to, ring_id):
            assert ring_id == LN.RING_LANDING
            to[:] = torch.from_numpy(cards[seat][layer, at].copy())

        lo = LN.SeatLoader(LN.LaneBoard(words, 4, 8, False), seat, {}, copy)
        lo.open_ring = lambda ring_id: opened.append((seat, ring_id)) or land.block.t
        while not over.is_set():
            lo.poll()
            time.sleep(1e-4)

    threads = [threading.Thread(target=lane, args=(s,), daemon=True) for s in (2, 3)]
    [t.start() for t in threads]
    view = lambda gu, down: types.SimpleNamespace(w13=gu, w2=down, su13=gu, sv13=gu, su2=down, sv2=down)   # noqa: E731
    store = H.HomeStore(device="cpu", tier_map=types.SimpleNamespace(host_tables=lambda: (tier, slot, row)), share=share, own=lambda l: "own", bytes=(ng, nd), as_block=view,
                        paths=types.SimpleNamespace(ok=lambda a, b: a == -1 and b < 2, runs=runs), board=board, landing=land, copy=lambda d, s, n: ctypes.memmove(d, s, n))
    store.open_ring(12)
    met = []

    def kernel(_out, _x, block, where, _lanes):
        for e, s in where:
            met.append(e)
            if block == "own":
                assert int(slot[now[0], e]) == s
            else:
                assert (torch.cat([block.w13[s], block.w2[s]]).numpy() == bytes_of[now[0], e]).all(), (now, e)
                block.w13[s] = 0

    now, sup = [0], Supply(store, kernel, lambda _b: experts, 12, 4)
    try:
        for _piece in range(2):
            sup.begin(range(layers))
            for now[0] in range(layers):
                met.clear()
                sup.add(now[0], None, None, *routing(50, experts, 4, seed))
                assert sorted(met) == list(range(experts))
            sup.end()
    finally:
        over.set()
        [t.join() for t in threads]
    away = [int(t) for t in tier.flatten()]
    assert sup.total[OWN] == 2 * away.count(TIER_HOST) and sup.total[RAM] == 2 * away.count(TIER_CPU) and sup.total[CARD] == len(pulled) and sup.total[PUSH] == 2 * sum(away.count(peer_tier(s)) for s in (2, 3))
    assert {r for _s, r in opened} == {LN.RING_LANDING} and len(opened) == 2                    # (each card attached it once)


class Late:
    """A store of one block: 12 experts in RAM, then ``late`` on seat 2 and the others on seat 3, or in rows of the RAM no driver knows. Whoever sends the late ones waits for ``go`` before he writes."""

    def __init__(self, monkeypatch, threads=False, slots=8):
        from flliper.srt import formhp_pd_home as H
        from flliper.srt.formhp_placement import TIER_CPU, peer_tier
        from flliper.srt.layers.moe import formhp_bufswap_lanes as LN

        self.H, self.LN, self.ng, self.nd, self.n, self.threads = H, LN, 24, 8, 20, threads
        self.go, self.over, self.wrote = threading.Event(), threading.Event(), []
        self.share = Share(1, self.n, self.ng, self.nd, 3)
        self.cards = {s: np.random.default_rng(s).integers(0, 255, (self.n, self.ng + self.nd), np.uint8) for s in (2, 3)}
        self.tier, self.slot, self.row = (torch.full((1, self.n), -1, dtype=torch.int64) for _ in range(3))
        self.peer, self.cpu = peer_tier, TIER_CPU
        words = np.zeros(LN.bytes_needed(4, 32) // 8, np.int64)
        board = LN.LaneBoard(words, 4, 32, True)
        self.land = H.Landing("", self.ng + self.nd, slots, types.SimpleNamespace(t=torch.zeros(slots * (self.ng + self.nd), dtype=torch.uint8)))
        moved, late = H.moved, set()

        def copy(seat, _layer, expert, at, to, _ring):
            if seat == 2:
                self.go.wait()
            to[:] = torch.from_numpy(self.cards[seat][at].copy())
            self.wrote.append((seat, expert))

        def slowly(to, at, n):
            if threads and at in self.late:
                self.go.wait()
                self.wrote.append((2, at))
            return moved(to, at, n)

        monkeypatch.setattr(H, "moved", slowly)
        monkeypatch.setattr("flliper.srt.formhp_pd_supply.FIRST", (RAM, CARD, PUSH))          # (here the twelve that wait for nobody go in front of those that come through a place)
        self.late = late

        def lane(seat):
            lo = LN.SeatLoader(LN.LaneBoard(words, 4, 32, False), seat, {}, lambda *a: copy(seat, *a))
            lo.open_ring = lambda _ring: self.land.block.t
            while not self.over.is_set():
                lo.poll()
                time.sleep(1e-4)

        self.lanes = [threading.Thread(target=lane, args=(s,), daemon=True) for s in (2, 3)]
        [t.start() for t in self.lanes]
        view = lambda gu, down: types.SimpleNamespace(w13=gu, w2=down, su13=gu, sv13=gu, su2=down, sv2=down)   # noqa: E731
        self.store = H.HomeStore(device="cpu", tier_map=types.SimpleNamespace(host_tables=lambda: (self.tier, self.slot, self.row)), share=self.share, own=lambda l: "own", bytes=(self.ng, self.nd),
                                 as_block=view, paths=types.SimpleNamespace(ok=lambda a, b: False), board=board, landing=self.land, copy=lambda d, s, n: ctypes.memmove(d, s, n))
        self.store.open_ring(12)
        self.sup = Supply(self.store, self.kernel, lambda _b: self.n, 12, 4)

    def stand(self, late):
        """``late`` of the last 8 experts come from somebody who is late, the others from seat 3; the 12 in front of them stand in rows every card reads."""
        here = torch.ones((1, self.n), dtype=torch.bool)
        self.want = {}
        for e in range(self.n):
            self.tier[0, e], self.row[0, e], self.slot[0, e] = self.cpu, e, -1
            o = int(self.share.offs[0, e, 0])
            self.want[e] = self.share.flat[o: o + self.ng + self.nd].numpy()
            if e >= 12:
                seat = 2 if e - 12 < late else 3
                if seat == 2 and self.threads:
                    here[0, e] = False
                    self.late.update(int(self.share.base_ptr()) + int(v) for v in self.share.offs[0, e])
                else:
                    self.tier[0, e], self.slot[0, e] = self.peer(seat), (7 * e) % self.n
                    self.want[e] = self.cards[seat][int(self.slot[0, e])]
        self.share.rows_here = lambda: here

    def kernel(self, _out, _x, block, where, _lanes):
        self.met += [e for e, _s in where]
        self.first()
        for e, s in where:
            assert (torch.cat([block.w13[s], block.w2[s]]).numpy() == self.want[e]).all(), f"expert {e} is another one"

    def piece(self, first=lambda: None):
        self.met, self.first = [], first
        try:
            self.sup.begin([0])
            self.sup.add(0, None, None, *routing(50, self.n, 4, 1))
        finally:
            self.sup.end()
        assert sorted(self.met) == list(range(self.n))

    def given_up(self, late):
        """A piece that breaks off in its first wave, while eight experts are on their way into the landing places."""
        def no():
            t0 = time.monotonic()
            while self.land.asked < 8 and time.monotonic() - t0 < 5:
                time.sleep(1e-3)
            raise RuntimeError("the piece is given up")

        self.stand(late)
        with pytest.raises(RuntimeError, match="given up"):
            self.piece(no)
        assert self.land.asked == 8 and self.land.taken == 0

    def close(self):
        self.go.set(), self.over.set()
        [t.join(5) for t in self.lanes]


@pytest.fixture
def late(monkeypatch):
    made = []
    yield lambda **k: made.append(Late(monkeypatch, **k)) or made[-1]
    [x.close() for x in made]


@pytest.mark.parametrize("threads", [False, True], ids=["a card", "a thread"])
def test_somebody_still_writes_for_a_piece_that_was_given_up(late, threads):
    """The next piece begins at once and has other experts sent into the same places. The late bytes arrive when the new ones stand there and have not gone to the card yet: they must not be taken for them."""
    w = late(threads=threads)
    w.given_up(8)
    w.stand(0)
    w.want = {e: v.copy() for e, v in w.want.items()}
    threading.Timer(0.2, w.go.set).start()

    def all_of_them_have_written():
        t0 = time.monotonic()
        while sum(s == 2 for s, _e in w.wrote) < (3 if threads else 8) and time.monotonic() - t0 < 5:       # (of the threads three write, the others' jobs have not begun)
            time.sleep(1e-3)
        time.sleep(0.05)

    w.piece(all_of_them_have_written)
    assert list(getattr(w.land, "places", range(8))) == list(range(8))


def test_somebody_who_never_answers_keeps_his_places(late, monkeypatch, caplog):
    """Five of eight: the next piece begins behind the time that is given him, goes through the other three (its waves have four experts for them), and once he has answered they are used again."""
    monkeypatch.setattr("flliper.srt.layers.moe.formhp_landing.QUIET_S", 0.2)
    w = late()
    w.given_up(5)
    w.stand(0)
    t0 = time.monotonic()
    w.piece()
    took = time.monotonic() - t0
    assert len(w.land.places) == 3 and 0.2 <= took < 2.0 and any("are left out" in r.getMessage() for r in caplog.records)
    t0 = time.monotonic()
    w.piece()                                                # (he is not waited for again)
    assert time.monotonic() - t0 < 0.2 + took / 2 and len(w.land.places) == 3
    w.go.set()
    t0 = time.monotonic()
    while sum(s == 2 for s, _e in w.wrote) < 5 and time.monotonic() - t0 < 5:
        time.sleep(1e-3)
    time.sleep(0.05)
    w.piece()
    assert w.land.places == list(range(8)) and not w.land.kept


def test_without_a_single_place_the_piece_does_not_begin(late, monkeypatch):
    monkeypatch.setattr("flliper.srt.layers.moe.formhp_landing.QUIET_S", 0.1)
    w = late()
    w.given_up(8)
    w.stand(0)
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="every one of the 8 landing places"):
        w.sup.begin([0])
    w.sup.end()
    assert time.monotonic() - t0 < 1.0 and w.sup.thread is None


def test_a_copy_that_is_still_under_way_is_waited_for(late):
    """The card reads out of a place for somebody else (another way of a prompt puts its event there): the same rule."""
    w, seen = late(), []
    w.land.busy[2] = types.SimpleNamespace(query=lambda: False, synchronize=lambda: seen.append(2))
    w.land.begin(())
    assert seen == [2] and w.land.places == list(range(8)) and w.land.busy == [None] * 8


def test_behind_a_piece_no_copy_into_its_ring_is_under_way(late):
    """Those of a wave that broke off in the middle have no event anybody waits for: the streams are waited for."""
    w, seen = late(), []
    w.store.streams = [types.SimpleNamespace(synchronize=lambda k=k: seen.append(k)) for k in range(2)]
    w.store.over()
    assert seen == [0, 1]


def test_how_long_any_copy_was_under_way():
    from flliper.srt.formhp_pd_home import covered

    assert covered([]) == 0 and covered([(0, 4), (4, 6)]) == 6 and covered([(5, 9), (0, 4), (3, 6), (5, 7)]) == 9 and covered([(0, 10), (2, 3), (12, 13)]) == 11


# ---- the plan -------------------------------------------------------------------------------------------------------------------------------------
def case(ram_link=25.0, slow=2.6, room=1 << 33):
    blocks = tuple(P.Block(384, 6, "index" if b in (2, 8, 14) else "reads", only=(0,) if b in (0, 1, 2, 8, 14, 19) else ()) for b in range(20))
    model = P.Model(blocks, 11_100_000, 40960, 86016, unit=2)
    cards = (P.Card(0, "home", room, 25.0), P.Card(1, "small", room, 20.0), P.Card(2, "small", room, 20.0), P.Card(3, "old", 0, 12.0, False))
    held = {(r, b): 40 for r in range(4) for b in range(20)}
    line = lambda us: [(8192, us * 8.192), (24576, us * 24.576)]   # noqa: E731
    rates = P.Rates({("home", "reads"): line(4.4), ("home", "index"): line(10.0), ("small", "reads"): line(12.9), ("small", "index"): line(30.0)}, {"home": [(256, 1.0)], "small": [(256, slow)]},
                    {("home", "index"): 0.22, ("small", "index"): 0.62})
    return model, P.Machine(cards, ram_link, held, {(0, 1): 25.0, (0, 2): 25.0, (1, 2): 24.0, (2, 1): 24.0}), rates


def test_the_plan_gives_blocks_away_where_it_pays():
    model, machine, rates = case()
    short, long = P.best(model, machine, rates, 12000), P.best(model, machine, rates, 300000)
    assert {s.rank for s in short.cut} == {0} and {s.rank for s in long.cut} == {0, 1, 2}
    assert all(long.card_of(b) == 0 for b in (0, 1, 2, 8, 14, 19)) and [b for s in long.cut for b in range(s.first, s.end)] == list(range(20))
    alone = min(P.seconds(P._Costs(model, machine, rates, w), [0] * 20, 300000, 0, 2)[0] for w in (8192, 16384, 24576))
    assert long.seconds < 0.85 * alone
    assert P.best(model, machine, rates, 300000, today=lambda n: long.seconds - 1.0) is None and P.best(model, machine, rates, 300000, today=lambda n: long.seconds + 1.0) is not None


def test_the_plan_knows_the_room_and_the_link():
    model, machine, rates = case(room=2 << 30)
    p = P.best(model, machine, rates, 300000)
    assert all(P.room_left(model, machine, c, p.mine(c.rank), p.width, 48) >= 0 for c in machine.cards if p.mine(c.rank)) and p.width < 24576
    why = {}
    assert P.best(*case(room=1 << 28), 300000, why=why) is None and why["no room for home alone"] == 5
    slow_link = P.best(*case(ram_link=5.0), 300000)
    assert slow_link.parts["pace_s"] >= slow_link.parts["ram_link_s"] - 1e-9 and slow_link.width >= P.best(*case(), 300000).width


@pytest.mark.parametrize("tokens,width,unit", [(100001, 24576, 2), (7, 4, 2), (24576, 24576, 2), (24578, 24576, 2), (1, 8, 2)])
def test_pieces_are_as_long_as_each_other(tokens, width, unit):
    got = P.pieces(tokens, width, unit)
    assert sum(got) == tokens // unit * unit and all(0 < n <= width and n % unit == 0 for n in got) and (not got or max(got) - min(got) <= unit)


def test_a_stage_corrects_its_price():
    _m, _k, rates = case()
    b = P.Block(384, 6, "reads")
    was = rates.ms("small", b, 16384)
    for _ in range(40):
        rates.note("small", rates.ms("small", b, 16384), 1.5 * was)
    assert abs(rates.ms("small", b, 16384) / was - 1.5) < 0.02 and rates.ms("home", b, 16384) == rates.ms("home", b, 16384)


def test_the_card_s_clock(monkeypatch):
    """Launches of so many ms on a card that is behind its host or has run dry: every stretch belongs to the part it was launched in, all of them together are the whole, and where the host came late is said."""
    from flliper.srt import formhp_pd_supply as P

    now = {"host": 100.0, "card": 0.0}

    class Event:
        def __init__(self, enable_timing=False):
            assert enable_timing

        def record(self, stream):
            now["card"] = max(now["card"], now["host"] + 5000.0)                # (the card's clock runs 5 s ahead of the host's)
            self.t = now["card"]

        def elapsed_time(self, other):
            return other.t - self.t

    def launch(ms, host=0.01):
        now["host"] += host
        now["card"] = max(now["card"], now["host"] + 5000.0) + ms

    monkeypatch.setattr(torch.cuda, "Event", Event), monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: None)
    monkeypatch.setattr(P.time, "perf_counter", lambda: now["host"] / 1e3)
    c = P.CardClock(0)

    class Text:
        def inner(self, ms):
            launch(ms)
            return ms

    t = Text()
    c.mark("")
    back = c.over(t, "inner", "attention")
    launch(3.0)                                                                  # rest
    with c.part("streams"):
        launch(4.0)
        assert t.inner(7.0) == 7.0
        launch(1.0)
    now["host"] += 40.0                                                          # the host reads a file, the card runs dry
    with c.part("Engram's rows"):
        now["host"] += 20.0
    launch(2.0)
    c.mark("dense")
    back()
    assert "inner" not in t.__dict__
    got = c.read()
    assert got == pytest.approx({"dense": 3.0 + 25.0 + 2.0, "streams": 5.0, "attention": 7.0, "Engram's rows": 20.0}, abs=0.2)
    assert c.dry == pytest.approx({"dense": 25.0, "Engram's rows": 20.0}, abs=0.2)
    assert c.marks == [] and c.inside == ["dense"] and c.read() == {} and c.dry == {}
    none = P.CardClock(None)
    with none.part("streams"):
        none.mark("dense")
    assert none.read() == {}


def test_what_a_card_stood_for():
    """Of two ways that are late only the later one is worth anything, and that much alone by which it was later than all others."""
    from flliper.srt.formhp_pd_supply import held_up

    class At:
        def __init__(self, t):
            self.t = t

        def query(self):
            return self.t is not None

        def elapsed_time(self, other):
            return float(other.t - self.t)

    wave = lambda since, to, **ways: (At(since), At(to), [(At(50), way, At(t)) for way, some in ways.items() for t in some])                     # noqa: E731
    assert held_up([]) == (0.0, {})
    assert held_up([wave(100, 130, card=[90], area=[95, 130], RAM=[110])]) == (30.0, {"area": 20.0}), "10 of the 30 the RAM's were missing as well"
    assert held_up([wave(200, 200, card=[150], RAM=[190])]) == (0.0, {}), "all there"
    assert held_up([wave(300, 340, RAM=[320, 340]), wave(400, 425, landed=[425], card=[410])]) == (65.0, {"RAM": 40.0, "landed": 15.0})
    assert held_up([wave(300, 340, RAM=[340]), wave(400, None, RAM=[None])]) == (40.0, {"RAM": 40.0}), "a prompt that was given up: the card has not come to that wave"
    assert held_up([wave(100, 160), wave(200, 230, area=[230])]) == (90.0, {"area": 30.0}), "somebody else wrote the first wave: it has no copies of this card's"


def test_what_a_piece_says_of_its_times():
    from flliper.srt.models import deepseek_v41_pd as PD

    went = {"dense": 100.0, "streams": 50.0, "attention": 200.0, "router": 9.0, "experts": 700.0}
    assert PD.told(went, {}) == "dense 350 (streams 50, attention 200, rest 100), router 9, experts 700"
    assert PD.told(went, {"dense": 12.0, "router": 0.2}).endswith("; with nothing left to do at their end: dense 12")
    assert PD.told({"dense": 5.0}, {}) == "dense 5"
