# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD: the cards that compute the experts they hold for a wide piece (formhp_pd_help), each a thread here, in memory all of them see. The sums are held against every expert multiplied by hand."""
import collections
import ctypes
import random
import threading
import time
import types

import pytest
import torch
from test_formhp_pd_supply_1228 import HID, Toy, routing

from flliper.srt import formhp_pd_help as H
from flliper.srt.formhp_pd_supply import CARD, OWN, PUSH, RAM, THERE, Source, Supply


class Cards(Toy):
    """The toy's experts, those of the way CARD in slots of the seats 3 and 5."""

    def __init__(self, blocks, experts, seed=0, **kw):
        super().__init__(blocks, experts, seed, **kw)
        self.seats, self.home = (3, 5), {}
        for b in range(blocks):
            n = {s: 0 for s in self.seats}
            for e in range(experts):
                if self.way[(b, e)] == CARD:
                    s = self.rng.choice(self.seats)
                    self.home[(b, e)] = (s, n[s])
                    n[s] += 1
        self.w = {k: v.half().float() for k, v in self.w.items()}

    def sources(self, b):
        return [Source(CARD, (b, *self.home[(b, e)])) if s.way == CARD else s for e, s in enumerate(super().sources(b))]

    def kernel(self, out, x, block, where, lanes):
        self.log += [e for e, _s in where]
        adds(out, x, block, where, lanes)
        if block is self.ring:
            for _e, s in where:
                self.ring[s] = float("nan")
                del self.owner[s]

    def block(self, seat, b):
        some = sorted((slot, e) for (x, e), (s, slot) in self.home.items() if x == b and s == seat)
        return torch.stack([self.w[(b, e)] for _slot, e in some])


def adds(out, x, block, where, lanes):
    """A kernel as the joint one uses its arguments: rows by their number, sums in the type of what they go into."""
    for e, s in where:
        rows, k = (lanes.ids == e).nonzero(as_tuple=True)
        on = lanes.weights[rows, k] != 0
        rows, k = rows[on], k[on]
        assert len(rows) == lanes.count[e]
        if len(rows):
            out.index_add_(0, rows, (x[rows].float() @ block[s].float()) * lanes.weights[rows, k, None].float())


def cards_of(toy, blocks, experts, routes, rows=512, kernel=adds, enter=lambda c: "", first=0, hidden=HID, rest=lambda on: None, streams=None):
    """-> (Help, the parts, what each has been told): the seats' cards as threads."""
    dims, told = (len(toy.seats), blocks, experts, rows, routes), {c: [] for c in range(len(toy.seats))}
    t = torch.zeros(H.Shared.nbytes(*dims), dtype=torch.uint8)
    shared = H.Shared(t, dims)
    x, sums = ([torch.full((rows, hidden), 7.0, dtype=torch.float16) for _ in toy.seats] for _ in range(2))
    routed = [torch.full((H.routing_bytes(rows, routes),), 255, dtype=torch.uint8) for _ in toy.seats]
    parts = [H.Part(H.Shared(t), c, x[c], routed[c], sums[c], lambda b, s=s: toy.block(s, b - first), kernel, lambda c=c: (told[c].append("in"), enter(c))[1], lambda c=c: told[c].append("out")) for c, s in enumerate(toy.seats)]
    threads = [H.start(p) for p in parts]
    for c, th in enumerate(threads):
        th.name = f"card {c}"
    wire = H.Wire(*({c: int(v.data_ptr()) for c, v in enumerate(some)} for some in (x, routed, sums)), lambda to, frm, n: ctypes.memmove(to, frm, n))
    help = H.Help(shared, wire, toy.seats, hidden, rest=lambda on: (help.said.append(on), rest(on)), streams=streams)
    help.said = []
    help.close = lambda: ([setattr(p, "stop", True) for p in parts], [th.join(5) for th in threads])
    help.x = x
    return help, parts, told


def piece(toy, sup, blocks, rows, routes, seed=0, first=0, wide=60, behind=lambda b, e: None):
    """A piece through the blocks in ranges of ``wide`` rows, as the model gives them: what a range computes stands in the block's tensors when it is laid down, and nothing before. ``behind(block, end)`` = in front of
    the next range. -> how far each block's sums are from what they should be."""
    off, edges = [], [*range(0, rows, wide), rows]
    sup.begin(range(first, first + blocks), edges)
    try:
        for b in range(first, first + blocks):
            g = torch.Generator().manual_seed(100 * seed + b)
            x, base = torch.randn((rows, HID), generator=g).half(), torch.randn((rows, HID), generator=g)
            ids, w = routing(rows, toy.experts, routes, 10 * seed + b)
            w[:: 7, 0] = 0.0                                                                    # (a route that counts for nothing)
            x_, out, w_, ids_ = torch.full_like(x, float("nan")), torch.full_like(base, float("nan")), torch.full_like(w, 9.0), torch.zeros_like(ids)
            for a, e in zip(edges, edges[1:]):
                x_[a:e], out[a:e], w_[a:e], ids_[a:e] = x[a:e], base[a:e], w[a:e], ids[a:e]
                sup.lay(b, a, e, out, x_, ids_, w_)
                behind(b, e)
            sup.add(b, out, x_, ids_, w_)
            want = base + torch.stack([sum((x[t].float() @ toy.w[(b, int(e))]) * w[t, i].half().float() for i, e in enumerate(ids[t])) for t in range(rows)])
            off.append(float((out - want).norm() / want.norm()))
    finally:
        sup.end()
    return off


@pytest.mark.parametrize("ways", [(OWN, RAM, CARD, PUSH), (CARD,), (OWN, RAM, PUSH)])
@pytest.mark.parametrize("seed", range(3))
def test_every_expert_once_wherever_he_is_computed(ways, seed):
    toy = Cards(4, 14, seed, ways=ways)
    help, _parts, told = cards_of(toy, 4, 14, 3)
    toy.open_ring(12)
    sup = Supply(toy, toy.kernel, lambda _b: 14, 12, 4, help=help)
    try:
        for p in range(3):
            assert max(piece(toy, sup, 4, 250 + p, 3, seed + p)) < 2e-3                          # (the sums travel in fp16)
        here = sum(w == CARD for w in toy.way.values())
        assert sup.total[THERE] == 3 * here and sup.total[CARD] == 0 and sum(sup.total[w] for w in (OWN, RAM, PUSH, THERE)) == 3 * 4 * 14 and sup.total["pieces"] == 3
        assert all(t == ["in", "out"] * 3 for t in told.values()) and not help.room and help.there is None and help.work is None and help.said == [True, False] * 3
        assert (help.total["blocks"] > 0) == (here > 0)
    finally:
        help.close()


def test_a_card_whose_places_are_taken_sends_its_experts():
    """... this time; the next piece asks it again."""
    toy, taken = Cards(3, 12, 5, ways=(RAM, CARD)), [True]
    help, _parts, told = cards_of(toy, 3, 12, 3, enter=lambda c: "2 experts live there" if c == 1 and taken[0] else "")
    toy.open_ring(8)
    sup = Supply(toy, toy.kernel, lambda _b: 12, 8, 4, help=help)
    sources = toy.sources
    try:
        assert max(piece(toy, sup, 3, 200, 3)) < 2e-3
        mine = {s: sum(v[0] == s for v in toy.home.values()) for s in toy.seats}
        assert sup.total[THERE] == mine[3] and sup.total[CARD] == mine[5] and told == {0: ["in", "out"], 1: ["in"]}
        taken[0] = False
        assert max(piece(toy, sup, 3, 200, 3, 1)) < 2e-3 and sup.total[THERE] == 2 * mine[3] + mine[5]
    finally:
        help.close()


@pytest.mark.parametrize("what", ["it raises", "it computes for other rows", "it says nothing", "a sum is too large"])
def test_a_card_that_does_not_do_its_part_ends_the_piece(monkeypatch, what):
    monkeypatch.setattr(H, "ANSWER_S", 0.5), monkeypatch.setattr(H, "LEAVE_S", 0.2)
    toy, n, gate = Cards(4, 12, 2, ways=(OWN, RAM, CARD)), [0], threading.Event()

    def kernel(out, x, block, where, lanes):
        n[0] += 1
        if n[0] >= 4 and what == "it raises":
            raise torch.OutOfMemoryError("CUDA out of memory")
        if n[0] >= 4 and what == "it says nothing":
            gate.wait(20)
        adds(out, x, block, where, lanes)
        if n[0] >= 4 and what == "a sum is too large":
            out.to[0, 0] = float("inf")

    help, parts, told = cards_of(toy, 4, 12, 3, kernel=kernel)
    if what == "it computes for other rows":
        ask = help._ask

        def wrong(kind, *a):
            help.shared.head[H.NEED: H.NEED + 2] -= kind == H.COMPUTE
            ask(kind, *a)

        help._ask = wrong
    toy.open_ring(8)
    sup = Supply(toy, toy.kernel, lambda _b: 12, 8, 4, help=help)
    try:
        t0 = time.monotonic()
        with pytest.raises(H.HelpFailed):
            piece(toy, sup, 4, 150, 3)
        assert sup.thread is None and not help.here and not help.room and help.owed == (what == "it says nothing") and time.monotonic() - t0 < 3
        assert help.said == [True, False]                                                       # (whatever happened: a round may come again)
        if what != "it says nothing":                                                           # (each has left its places, the one that failed too)
            assert all(t.count("in") == t.count("out") for t in told.values()) and not any(p.inside for p in parts)
        if what != "it says nothing":
            assert int(parts[0].mine[H.STATE]) < 0 or int(parts[1].mine[H.STATE]) < 0
        help.gone("a test")
        sup.help = None
        toy.open_ring(8)
        assert max(piece(toy, sup, 4, 150, 3)) < 1e-3 and help.begin([0, 100]) == []
    finally:
        gate.set()
        help.close()


@pytest.mark.parametrize("edges,most,cut", [([0, 4096, 8192, 12288, 16384, 20480, 24576, 28672, 33654], 13320, [0, 12288, 24576, 33654]), ([0, 4096, 8388], 13320, [0, 8388]), ([0, 100], 40, [0, 40, 80, 100]),
                                            ([0, 60, 120, 130], 64, [0, 60, 120, 130]), ([0, 60, 64], 64, [0, 64]), ([0, 10, 100, 105], 50, [0, 10, 60, 105])])
def test_a_go_ends_with_a_range(edges, most, cut):
    assert H.cuts(edges, most) == cut


@pytest.mark.parametrize("slow", [0.0, 0.004])
@pytest.mark.parametrize("rows,places", [(250, 128), (129, 128), (301, 176), (256, 512), (200, 104), (97, 96)])
def test_a_wide_piece_in_several_goes(rows, places, slow):
    """Every go has its own rows, routing and counts at the cards, two of them side by side in the halves of a card's places; no half is written over while it is still read, however long a card takes."""
    toy, asked = Cards(3, 14, rows, ways=(OWN, RAM, CARD, PUSH)), []

    def kernel(out, x, block, where, lanes):
        asked.append(len(x))
        time.sleep(slow * toy.rng.random())
        adds(out, x, block, where, lanes)

    help, _parts, told = cards_of(toy, 3, 14, 3, rows=places, kernel=kernel)
    toy.open_ring(12)
    sup = Supply(toy, toy.kernel, lambda _b: 14, 12, 4, help=help)
    here = [sum(b == x and True for (x, _e), w in toy.way.items() if w == CARD) for b in range(3)]
    try:
        for p in range(2):
            assert max(piece(toy, sup, 3, rows, 3, 7 * p)) < 2e-3 and not help.left
        goes = len(help.cut) - 1
        assert help.cut[0] == 0 and help.cut[-1] == rows and all(0 < e - a <= places // 2 for a, e in zip(help.cut, help.cut[1:])) and goes >= rows / (places // 2)
        cards = sum(len({toy.home[(b, e)][0] for e in range(14) if toy.way[(b, e)] == CARD}) for b in range(3))
        assert len(asked) == 2 * goes * cards and sum(asked) == 2 * cards * rows and help.total["blocks"] == 2 * sum(n > 0 for n in here) and all(t == ["in", "out"] * 2 for t in told.values())
        assert [int(c[0]) for c in help.clock] == [sum(n > 0 for n in here)] * goes and all(f"go {k + 1} " in help.goes_ms() for k in range(goes))
    finally:
        help.close()


def test_the_cards_compute_while_the_dense_part_does():
    """A go is asked for as soon as its last range is there, and its sums are added in front of the block's end; only the last one's come behind it. The host is never held up in between."""
    toy, seen = Cards(2, 12, 3, ways=(CARD, RAM)), []
    help, _parts, _told = cards_of(toy, 2, 12, 3, rows=240)
    toy.open_ring(8)
    sup = Supply(toy, toy.kernel, lambda _b: 12, 8, 4, help=help)

    def behind(b, e):
        t0 = time.monotonic()
        while help.goes and help.goes[0].e <= e and time.monotonic() - t0 < 5:                  # (as the host does: it looks again and again)
            help.until(None) if e == 300 else help.pump()
            time.sleep(1e-4)
        seen.append((b, e, [g.k for g in help.goes], len(help.come)))

    try:
        assert max(piece(toy, sup, 2, 300, 3, behind=behind)) < 2e-3 and help.cut == [0, 120, 240, 300]
        assert [s[2] for s in seen[:5]] == [[0, 1, 2], [1, 2], [1, 2], [2], []]
        n, begun, us, wait = help.clock[0]
        assert n == 2 and begun < 0 and us >= 0 and wait == 0
    finally:
        help.close()


def test_a_room_is_not_written_over_before_its_sums_are_added(monkeypatch):
    """The third go comes back into the first one's room. Here nobody adds anything until that happens."""
    toy = Cards(2, 12, 6, ways=(CARD,))
    help, _parts, _told = cards_of(toy, 2, 12, 3, rows=120)
    toy.open_ring(8)
    sup, full = Supply(toy, toy.kernel, lambda _b: 12, 8, 4, help=help), []
    monkeypatch.setattr(help, "ready", lambda: help.pump())

    def behind(_b, e):
        t0 = time.monotonic()
        while help.goes and help.goes[0].e <= e and time.monotonic() - t0 < 5:
            help.pump()
        full.append((len(help.come), len(help.room)))

    try:
        assert max(piece(toy, sup, 2, 300, 3, behind=behind)) < 2e-3 and max(full) == (4, 4)                                       # (two cards, two halves)
    finally:
        help.close()


class LateCard:
    """The host's card as the goes use it (``H.Streams``), which does nothing before it must: what its streams have been given stands in queues, whoever asks for an event lets it do a little, in any order the events
    allow. A wait that is missing is a sum that is wrong."""

    def __init__(self, seed):
        self.rng, self.queues, self.most = random.Random(seed), {k: collections.deque() for k in (H.MAIN, H.OUT, H.BACK)}, 0

    def do(self, which, launch):
        self.queues[which].append(launch)
        self.most = max(self.most, len(self.queues[H.MAIN]))

    def event(self, which):
        ev = types.SimpleNamespace(done=False)
        ev.query = lambda: self.go(self.rng.choice((0, 0, 1, 3))) or ev.done
        self.queues[which].append(lambda: setattr(ev, "done", True))
        return ev

    def wait(self, which, ev):
        if ev is not None:
            self.queues[which].append(ev)

    def go(self, steps):
        for _ in range(steps):
            can = [q for q in self.queues.values() if q and (callable(q[0]) or q[0].done)]
            if not can:
                assert not any(self.queues.values()), "the streams wait for each other"
                return
            first = self.rng.choice(can).popleft()
            if callable(first):
                first()

    def synchronize(self):
        self.go(1 << 20)


@pytest.mark.parametrize("missing", ["", "nothing waits for the ranges", "the sums are not waited for", "a room is read late", "a half is written early"])
def test_what_stands_behind_what(monkeypatch, missing):
    """The blocks of a piece in up to five goes, on a card that computes as late and in as strange an order as it may, beside cards that take their time. Without one of the waits the test can tell."""
    if missing == "nothing waits for the ranges":
        monkeypatch.setattr(LateCard, "wait", lambda self, which, ev: None if which == H.OUT else self.queues[which].append(ev) if ev is not None else None)
    if missing == "the sums are not waited for":
        monkeypatch.setattr(LateCard, "wait", lambda self, which, ev: None if which == H.MAIN else self.queues[which].append(ev) if ev is not None else None)
    if missing == "a room is read late":
        monkeypatch.setattr(LateCard, "wait", lambda self, which, ev: None if which == H.BACK else self.queues[which].append(ev) if ev is not None else None)
    worst, rows, routes, experts, blocks = [], 300, 3, 12, 4
    for seed in range(12):
        toy, card = Cards(blocks, experts, seed, ways=(CARD, RAM)), LateCard(seed)
        slow = random.Random(seed)
        help, _parts, _told = cards_of(toy, blocks, experts, routes, rows=144, kernel=lambda *a: time.sleep(4e-4 * slow.random()) or adds(*a), streams=card)
        if missing == "a half is written early":
            fetch = help._fetch
            help._fetch = lambda go, c: (fetch(go, c), help.gone_out.clear())
        edges = [*range(0, rows, 60), rows]
        try:
            seats = help.begin(edges)
            help.holds(0, [[[(e, s) for (x, e), (seat, s) in toy.home.items() if x == b and seat == k] for k in seats] for b in range(blocks)])
            for b in range(blocks):
                g = torch.Generator().manual_seed(100 * seed + b)
                want = [torch.randn((rows, HID), generator=g), torch.randn((rows, HID), generator=g).half(), *routing(rows, experts, routes, 10 * seed + b)]
                base = want[0].clone()
                mine = [torch.full_like(t, float("nan") if t.is_floating_point() else 0) for t in want]
                for a, e in zip(edges, edges[1:]):
                    for t, w in zip(mine, want):
                        card.do(H.MAIN, lambda t=t, w=w, a=a, e=e: t[a:e].copy_(w[a:e]))
                    help.lay(b, a, e, *mine)
                help.until(card.event(H.MAIN))
                own = [(e, None) for e in range(experts) if toy.way[(b, e)] != CARD]

                def theirs(out, some):
                    for e in some:
                        r, k = ((want[2] == e) & (want[3].half() != 0)).nonzero(as_tuple=True)
                        out.index_add_(0, r, (want[1][r].float() @ toy.w[(b, e)].float()) * want[3][r, k, None].half().float())

                for i in range(0, len(own), 3):
                    while help.ready():
                        help.take()
                    card.do(H.MAIN, lambda some=[e for e, _s in own[i: i + 3]]: theirs(mine[0], some))
                while help.left:
                    help.take()
                through = card.event(H.MAIN)
                while not through.done:                      # (what the block is made of goes back to the pool behind the compute's stream: nobody else reads it by then)
                    card.go(1)
                sums, want[0] = mine[0].clone(), base
                theirs(want[0], range(experts))
                worst.append(float((sums - want[0]).norm() / want[0].norm()))
                [t.fill_(float("nan") if t.is_floating_point() else 0) for t in mine]
            assert card.most > 8 and len(help.cut) == 6
        except H.HelpFailed as exc:                          # (a card that counts other rows than the host's says so)
            assert missing and "rows ask this card" in str(exc) or "no number" in str(exc)
            worst.append(float("inf"))
        finally:
            help.end()
            help.close()
    assert all(w < 2e-3 for w in worst) if not missing else not all(w < 2e-3 for w in worst), worst


def test_a_card_that_fails_keeps_its_places_until_the_host_is_through(monkeypatch):
    """The next go's rows may be on their way into them. It answers what else it is asked, without computing, and leaves when it is told to."""
    toy, n = Cards(1, 8, 2, ways=(CARD,)), [0]

    def kernel(*a):
        n[0] += 1
        raise RuntimeError("no")

    help, parts, told = cards_of(toy, 1, 8, 3, kernel=kernel)
    head = help.shared.head
    try:
        help.begin([0, 50])
        help.holds(0, [[[(e, s) for (_b, e), (seat, s) in toy.home.items() if seat == k] for k in toy.seats]])
        for _ in range(2):
            help._ask(H.COMPUTE, 0, 0, 50, 3)
            t0 = time.monotonic()
            while not all(help._has(c) for c in (0, 1)) and time.monotonic() - t0 < 5:
                time.sleep(1e-3)
            assert int(help.shared.words[0][H.STATE]) == -1 and parts[0].inside and told[0] == ["in"]
        assert n[0] == sum(any(seat == s for (seat, _s) in toy.home.values()) for s in toy.seats) and int(head[H.SEQ]) == 3
        help.end()
        assert not parts[0].inside and all(t == ["in", "out"] for t in told.values()) and "RuntimeError: no" in help.off
    finally:
        help.close()


def test_the_cards_have_no_round_waiting_while_they_compute():
    """``rest`` goes out in front of the first request and is taken back behind the last answer; nobody is left resting when no card takes part."""
    toy, order, taken = Cards(2, 12, 3, ways=(CARD,)), [], [False]
    help, _parts, _told = cards_of(toy, 2, 12, 3, kernel=lambda *a: (order.append("computes"), adds(*a)), enter=lambda c: order.append("in") or ("taken" if taken[0] else ""), rest=order.append)
    toy.open_ring(8)
    sup = Supply(toy, toy.kernel, lambda _b: 12, 8, 4, help=help)
    try:
        assert max(piece(toy, sup, 2, 90, 3)) < 2e-3
        assert order[0] is True and order[-1] is False and order.count(True) == order.count(False) == 1 and order.count("in") == 2 and order.count("computes") >= 2
        order.clear()
        taken[0] = True
        assert max(piece(toy, sup, 2, 90, 3)) < 2e-3 and order == [True, "in", "in", False]
    finally:
        help.close()


def test_the_blocks_of_a_piece_have_their_own_numbers():
    """A piece whose first block is not the model's first: the cards read the experts of the block that is meant."""
    toy = Cards(3, 12, 8, ways=(OWN, RAM, CARD))
    moved = types.SimpleNamespace(experts=12, w={(b + 7, e): v for (b, e), v in toy.w.items()})
    help, _parts, _told = cards_of(toy, 3, 12, 3, first=7)
    toy.open_ring(8)
    store = types.SimpleNamespace(sources=lambda b: [Source(s.way, (b, *s.at[1:]) if s.way == CARD else s.at) for s in toy.sources(b - 7)], own=lambda b: toy.own(b - 7), ring=None, ahead=toy.ahead,
                                  bring=lambda wave, after: toy.bring([c._replace(block=c.block) for c in wave], after))
    toy.w.update(moved.w)
    toy.ahead = lambda coming: setattr(toy, "said", list(coming))
    store.ahead, store.ring = toy.ahead, toy.ring
    sup = Supply(store, toy.kernel, lambda _b: 12, 8, 4, help=help)
    try:
        assert max(piece(moved, sup, 3, 120, 3, first=7)) < 2e-3
    finally:
        help.close()


@pytest.mark.parametrize("stands", ["both", "one", "at the beginning"])
def test_a_silent_card_costs_less_than_its_heartbeat(monkeypatch, stands):
    """With the times as they are: a rank that says nothing for 5 s is taken for dead (formhp_detach), and one that stands until its next round begins is silent until somebody sends that round. So the host is
    through with it well before, whoever is silent; when the round has come the card does the rest of its block, hears that the piece is over and leaves."""
    toy, round_, n = Cards(3, 12, 4, ways=(CARD,)), threading.Event(), {3: 0, 5: 0}

    def kernel(out, x, block, where, lanes):
        seat = toy.seats[int(threading.current_thread().name[-1])]
        n[seat] += 1
        if n[seat] == 2 and stands != "at the beginning" and (stands == "both" or seat == 3):
            round_.wait(30)
        adds(out, x, block, where, lanes)

    help, parts, told = cards_of(toy, 3, 12, 3, kernel=kernel, enter=lambda c: round_.wait(30) and "" if stands == "at the beginning" else "")
    toy.open_ring(8)
    sup = Supply(toy, toy.kernel, lambda _b: 12, 8, 4, help=help)
    try:
        t0 = time.monotonic()
        with pytest.raises(H.HelpFailed, match="has not answered"):
            piece(toy, sup, 3, 100, 3)
        assert time.monotonic() - t0 < 3.5 and help.owed and help.silent and sup.thread is None
        assert all(t.count("out") == (stands == "one" and c == 1) for c, t in told.items())    # (the one that stands has its places still)
        round_.set()
        until = time.monotonic() + 5
        while any(p.inside for p in parts) or any(int(p.mine[H.DONE]) != int(help.shared.head[H.SEQ]) for p in parts):
            assert time.monotonic() < until
            time.sleep(1e-3)
        assert all(t.count("in") == t.count("out") for t in told.values())
    finally:
        round_.set()
        help.close()
