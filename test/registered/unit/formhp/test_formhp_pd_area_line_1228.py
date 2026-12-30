# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD: while a line runs through all cards, what the 5090 and a V100 send each other goes through the V100's landing area, both ways, and nothing between two cards through page-locked memory.
CPU only: the stores, the depot and the givers are the real ones, the cards are threads."""
from __future__ import annotations

import ctypes
import logging
import multiprocessing
import os
import tempfile
import threading
import time
import types

import pytest
import torch

from flliper.srt import formhp_pd_store as S
from flliper.srt.formhp_pd_supply import CARD, OWN, PUSH, RAM, Supply
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, peer_tier
from flliper.srt.layers.moe import formhp_landing as LD
from test_formhp_pd_area_1228 import NG, fields_of, station
from test_formhp_pd_store_1228 import BLOCKS, CARDS, CUT, EXPERTS, PER, Later, World, _other, tier_of
from test_formhp_pd_supply_1228 import Share, routing


class Direct(World):
    """The cards as they stand on the rig: the 5090 and the 3080s write into the 3080s' rings, the V100s too, every card reads a 3080, the V100s each other; the 5090 and a V100 have the landing area."""

    def __init__(self, seed=0, places=4, back=True):
        self.station, self.sent = station(places, layers=BLOCKS), []
        if back:                                              # (the 5090's way into a V100's area)
            self.station.gbps.update({(s, -1): 14.0 for s in (2, 3)})
        super().__init__(seed)

    def send(self, card, b, r, asker, place, way):
        self.sent.append((card, asker, place, way))
        if way != S.PLACED:
            return super().send(card, b, r, asker, place, way)
        assert min(card, asker) == 0 and place in S.shares(self.station.geo.n)[asker != 0], "a V100 and the 5090, each through its own places"
        do = lambda: self.station.put(max(card, asker) - 1, b, place, fields_of(self.arena[card][b, r]))   # noqa: E731
        return Later(do, self.ms) if self.ms else do()

    def store(self, me, link=None):
        store = super().store(me, link)

        def runs(seat, b, there, places):
            at = self.arena[seat + 1].ctypes.data + (b * EXPERTS + there) * PER
            return [(*places["w13"][:1], at, NG), (*places["w2"][:1], at + NG, PER - NG)]

        store.paths = types.SimpleNamespace(ok=lambda a, b: a != b and (b in (0, 1) or {a, b} == {2, 3}), runs=runs, station=self.station, reason=lambda a, b: "BAR1 refused it")
        return store

    def by(self, way):
        return {(c, a) for c, a, _p, w in self.sent if w == way}


@pytest.fixture
def world():
    made = []

    def make(*a, **k):
        w = Direct(*a, **k)
        made.append(w)
        [g.start() for g in w.givers.values()]
        return w

    yield make
    for w in made:
        [g.stop() for g in w.givers.values()]


def line(w, pieces=3, cut=CUT):
    """Every card its blocks, at once; the 5090's ring is opened first, as its lead does, and closed last. -> {card: its supply}"""
    got, bad = {}, []
    hold = w.store(0)
    hold.open_ring(8)

    def run(c):
        try:
            got[c] = w.stage(c, cut[c], pieces=pieces)
        except BaseException as exc:  # noqa: BLE001
            bad.append((c, exc))

    first = S.StageStore._line_has_the_places
    try:
        S.StageStore._line_has_the_places = lambda self, on: None                                          # (the world opens a store a stage: the line has one)
        threads = [threading.Thread(target=run, args=(c,)) for c in cut]
        [t.start() for t in threads], [t.join(60) for t in threads]
        assert w.station.pool.free(2) == w.station.pool.free(3) == 0, "the exchange has none of them while the line is open"
    finally:
        S.StageStore._line_has_the_places = first
        hold.close_ring()
    assert not bad, bad
    return got


@pytest.mark.parametrize("seed, places, ms", [(0, 4, 0.0), (1, 2, 0.0), (2, 2, 0.4), (3, 8, 1.0), (4, 4, 0.4)])
def test_the_5090_and_the_v100s_send_each_other_experts_through_the_landing_area(world, seed, places, ms):
    w = world(seed, places)
    w.ms = ms
    got = line(w)                                             # (every byte is looked at where the kernel reads it)
    assert w.by(S.PLACED) == {(3, 0), (4, 0), (0, 3), (0, 4)} and not w.by(S.LANDED), "nothing between two cards through the host's RAM"
    for c, blocks in CUT.items():
        here = [int(t) for t in w.tables[0][blocks].flatten()]
        assert got[c].total[PUSH] == 3 * sum(here.count(tier_of(o)) for o in {0: (3, 4), 1: (0, 3, 4), 2: (0, 3, 4), 3: (0,), 4: (0,)}[c]) and got[c].total[RAM] == 3 * here.count(TIER_CPU)
    assert {p for c, a, p, y in w.sent if y == S.PLACED and a == 0} == set(S.shares(places)[0]) and {p for c, a, p, y in w.sent if y == S.PLACED and a} == set(S.shares(places)[1])
    assert w.station.pool.free(2) == w.station.pool.free(3) == places, "and afterwards they are the exchange's"


def test_the_places_are_shared_by_what_comes():
    assert [tuple(map(len, S.shares(n))) for n in (1, 2, 4, 8)] == [(1, 0), (1, 1), (3, 1), (6, 2)]
    for n in range(1, 12):
        a, b = S.shares(n)
        assert sorted([*a, *b]) == list(range(n))


def test_a_pair_without_an_area_comes_over_the_host_and_every_line_says_so(world, caplog):
    w = world(0, 2, back=False)
    with caplog.at_level(logging.WARNING):
        line(w, pieces=1)
    assert w.by(S.LANDED) == {(0, 3), (0, 4)} and w.by(S.PLACED) == {(3, 0), (4, 0)}
    said = [r.getMessage() for r in caplog.records if "over the host's RAM" in r.getMessage()]
    assert said and all("card 0 has comes to card" in m for m in said), "and nothing of the pairs that have one"


def test_a_place_a_card_may_still_write_into_is_not_the_exchanges(world, monkeypatch):
    """A V100 stops answering in the middle: the piece is given up, the line closed. The exchange gets the place when it has answered, not before."""
    monkeypatch.setattr(S, "ANSWER_S", 0.3), monkeypatch.setattr(LD, "QUIET_S", 0.05)
    w = world(0, 4)
    store = w.store(0)
    store.open_ring(8)
    w.givers[3].stop()
    with monkeypatch.context() as m, pytest.raises(RuntimeError, match="card 3 did not send .* within"):
        m.setattr(S.StageStore, "_line_has_the_places", lambda self, on: None)                             # (the world opens a second store)
        w.stage(0, [0], pieces=1)
    store.close_ring()
    assert w.station.pool.free(3) == 4 and w.station.pool.free(2) < 4 and not [q for q in w.sent if q[0] == 3], "asked, and not answered"
    w.givers[3].start()                                       # (it answers what it was asked meanwhile)
    t0 = time.monotonic()
    while w.station.pool.free(2) < 4 and time.monotonic() - t0 < 5:
        time.sleep(1e-3)
    assert w.station.pool.free(2) == 4
    line(w, pieces=1)


def test_a_line_waits_for_the_exchanges_last_experts_and_does_not_begin_without_the_places(world, monkeypatch):
    monkeypatch.setattr(S, "ANSWER_S", 0.2)
    w = world(0, 2)
    trip = types.SimpleNamespace(over=False, ended=lambda: trip.over)
    w.station.pool.hold(3, lambda k: trip)
    store = w.store(0)
    with pytest.raises(RuntimeError, match="only 1 of the 2 places of seat 3's landing area"):
        store.open_ring(8)
    store.close_ring()                                        # (as its lead does whatever happened)
    assert w.station.pool.free(2) == 2 and w.station.pool.free(3) == 1
    monkeypatch.setattr(S, "ANSWER_S", 10.0)                  # (from here on the place comes: a busy machine may be late with it)
    threading.Timer(0.05, lambda: setattr(trip, "over", True)).start()
    store.open_ring(8)
    assert w.station.pool.free(2) == w.station.pool.free(3) == 0
    store.close_ring()
    assert w.station.pool.free(2) == w.station.pool.free(3) == 2


def test_a_question_whose_place_in_the_lane_has_gone_to_a_later_one_was_answered(world):
    """A place is looked at again when the next piece begins: by then the lane may have carried a hundred questions."""
    w = world(0)
    store = w.store(0)
    b, e = next((b, e) for b in range(BLOCKS) for e in range(EXPERTS) if int(w.tables[0][b, e]) == peer_tier(2))
    c = S.Coming(b, e, S.Source(PUSH, (b, 3, int(w.tables[1][b, e]))), 0)
    first = store._ask(c, 0, S.PLACED)
    first()
    assert not first.writes()
    for _ in range(S.ASKS):
        store._ask(c, 0, S.PLACED)()
    assert not first.writes()


def alone(w, me, blocks, pieces=1):
    """One card's stage, while the others only answer."""
    try:
        return w.stage(me, blocks, pieces=pieces)
    finally:
        w.last.store.close_ring()


@pytest.mark.parametrize("through, me, owner, block, other, stood", [("a landing area", 0, 3, 1, 2, False), ("a landing area", 0, 3, 0, 1, True), ("a landing area", 3, 0, 4, 5, False),
                                                                     ("page-locked memory", 0, 3, 1, 2, False), ("page-locked memory", 0, 3, 0, 1, True), ("page-locked memory", 3, 0, 3, 4, False),
                                                                     ("page-locked memory", 3, 0, 2, 3, True)])
def test_a_card_that_writes_where_nobody_reads_is_found_out_before_anybody_computes_with_it(world, caplog, through, me, owner, block, other, stood):
    """Once a prompt and card the sum of a row is asked for that came through a place on its way, and the slot in the ring has to have it: a card that has another memory under the same name writes there, and nothing else
    would say so. ``stood``: there are as many places as experts in the block, so each of them stands in his since the last prompt and is right, wherever that card writes now. The next block's first one tells then."""
    w, stores = world(0, 4), {}
    make, w.store = w.store, lambda c, link=None: stores[c] if c in stores else stores.setdefault(c, make(c, link))                    # (a card has one store as long as its process lives)
    if through == "page-locked memory":                       # (whatever comes that way shares it, not only what this card sends)
        w.station.gbps.clear()
        places = EXPERTS if stood else 1
        w.land[me] = LD.Landing("", PER, places, types.SimpleNamespace(t=torch.zeros(places * PER, dtype=torch.uint8)))
    else:
        assert stood == (int((w.tables[0][block] == tier_of(owner)).sum()) <= len(S.shares(4)[bool(me)]))
    giver, summed = w.givers[owner], []
    sums, send = giver.sum, giver.send
    giver.sum = lambda b, r: summed.append(r) or sums(b, r)
    alone(w, me, [block], pieces=1)                           # (the first piece of a stage brings them in the order of their numbers, the later ones by the piece before)
    assert len(summed) == 1 and w.by(S.LANDED if through == "page-locked memory" else S.PLACED) >= {(owner, me)}
    giver.send = lambda b, r, asker, place, way: w.sent.append((owner, asker, place, way))                # (his bytes are in a memory of that name nobody here has)
    w.depot.open(2, w.tables)
    found = f"card {owner} has written other bytes into slot .* of this card's ring than its row .* of block {other if stood else block} has .*through {through}"
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError, match=found):
        alone(w, me, [block, other])                          # (the kernel looks at every byte: nothing wrong has been computed with before)
    assert [r.levelname for r in caplog.records if "has written other bytes" in r.getMessage()] == ["ERROR"] and len(summed) == 3 + stood         # (looked at twice)
    assert (owner in stores[me].compared) == stood
    giver.send = send
    w.depot.open(3, w.tables)
    alone(w, me, [block, other], pieces=3)
    assert len(summed) - 3 - stood in (1, 2), "once a prompt, and once more only behind one who may have stood there"
    assert owner in stores[me].compared and "; the first expert of cards " in stores[me].told()


def test_five_processes_and_a_landing_memory_at_another_place():
    """A V100 computes, the four other cards answer out of processes of their own and know its landing memory by its name. It reads another one: that is found out at the first expert, and nothing has been computed. With
    the one of that name every expert is right, byte for byte."""
    lanes = os.path.join(tempfile.mkdtemp(dir="/dev/shm" if os.path.isdir("/dev/shm") else None), "lanes")
    ctx, others = multiprocessing.get_context("spawn"), (0, 1, 2, 4)
    ready, over = {c: ctx.Event() for c in others}, ctx.Event()
    w = World(3)
    w.depot = S.Depot.create(S.depot_path(lanes), CARDS, BLOCKS, EXPERTS)
    w.depot.open(1, w.tables)
    right = LD.Landing(S.landing_of(lanes, 3), PER, 8)
    w.land[3] = LD.Landing("", PER, 8, types.SimpleNamespace(t=torch.zeros(8 * PER, dtype=torch.uint8)))
    procs = [ctx.Process(target=_other, args=(lanes, c, w.arena[c], ready[c], over), daemon=True) for c in others]
    [p.start() for p in procs]
    try:
        assert all(r.wait(120) for r in ready.values())
        with pytest.raises(RuntimeError, match="has written other bytes into slot .* through page-locked memory"):
            w.stage(3, [4], pieces=1)
        w.land[3] = right
        w.depot.open(2, w.tables)
        sup = w.stage(3, [4], pieces=2)                       # (every byte is looked at where the kernel reads it)
        assert sup.total[PUSH] == 2 * sum(int((w.tables[0][4] == tier_of(c)).sum()) for c in (0, 4)) > 0
    finally:
        over.set(), [p.join(20) for p in procs]


def test_nobody_deletes_a_landing_memory_and_nobody_makes_a_second_one_under_its_name(monkeypatch, tmp_path):
    monkeypatch.setitem(LD.HERE, "landing", None), monkeypatch.setattr(S, "_MADE", {})
    lanes = str(tmp_path / "lanes")
    for card in (0, 3):
        path = S.landing_of(lanes, card)
        with open(path, "wb") as fh:
            fh.write(b"somebody else's")
        with pytest.raises(RuntimeError, match="a landing memory stands under .* already, and it is not this one's"):
            S._landing(lanes, card, 64, 4)
        with open(path, "rb") as fh:
            assert fh.read() == b"somebody else's"
    assert LD.HERE["landing"] is None and not S._MADE


@pytest.mark.parametrize("places", [2, 4])
def test_the_stores_of_the_two_processes_with_real_rows(monkeypatch, tmp_path, places):
    """What the 5090's and a V100's process make (:func:`formhp_pd_store.partner_store`), with rows of the format the model has: both compute a block at the same time and have the other one's experts, every field of
    them byte for byte."""
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.expfmt.formats import exl3 as FX
    from flliper.srt.expfmt.kernel_impl import exl3_arena as XA
    from flliper.srt.expfmt.kernel_impl import exl3_cpu as xc
    from flliper.srt.expfmt.kernel_impl import exl3_rows as R
    from flliper.srt.layers.moe import formhp_bufswap_peer as BP
    from flliper.srt.layers.moe import formhp_transport as tr
    from test_formhp_exl3_format_1121 import _ckpt

    layers, experts = 2, 12
    _ckpt(str(tmp_path / "ck"), {b: (3, 3) for b in range(layers)})
    ef.activate_from_checkpoint(str(tmp_path / "ck"))
    try:
        h, i = FX.cpu_geometry()
        g, book = torch.Generator().manual_seed(17), FX.boot_codebook()
        rows = {c: [[xc.synthetic_rows(h, i, 3, 3, g, book) for _ in range(experts)] for _ in range(layers)] for c in (0, 3)}
        ng, nd = int(rows[0][0][0].gu.numel()), int(rows[0][0][0].down.numel())
        share = Share(layers, experts, ng, nd, 0)
        share.held_back, share.spans, share.size = set(), None, int(share.flat.numel())
        share.layout = {"regions": {b: (b * experts * (ng + nd), experts, (ng,), (nd,), ng + nd) for b in range(layers)}}
        arena = {c: {b: R.block_from_rows(torch.stack([r.gu for r in rows[c][b]]), torch.stack([r.down for r in rows[c][b]]), h, i, 3, 3, book) for b in range(layers)} for c in rows}
        tier, slot, row = (torch.full((layers, experts), -1, dtype=torch.int64) for _ in range(3))
        for b in range(layers):                               # (every other expert on the 5090, the others on the V100, each in a row that is not his number)
            for e in range(experts):
                tier[b, e], slot[b, e] = (TIER_HOST, (e + 5) % experts) if e % 2 else (peer_tier(2), (e + 3) % experts)
        fields = {f: int(getattr(arena[0][0], f)[0].numel()) * int(getattr(arena[0][0], f)[0].element_size()) for f in XA.FIELDS}
        st = station(places, seats=(2,), layers=layers, fields=fields)
        st.gbps[2, -1] = 14.0
        far = types.SimpleNamespace(ok=lambda a, b: False, writes={}, takes=lambda w, t: False, station=st, _far=lambda *_a: 1 / 0)
        monkeypatch.setattr(S, "_MADE", {}), monkeypatch.setattr(S, "_KEPT", {}), monkeypatch.setattr(S, "_PINNED", {}), monkeypatch.setitem(LD.HERE, "landing", None)
        monkeypatch.setattr(tr, "register_host_range", lambda p, n: True)
        lanes = BP.paths_for(str(tmp_path / "mailbox"))["lanes"]
        depot = S.Depot.create(S.depot_path(lanes), CARDS, layers, experts)
        S.who_writes(depot, far, [0, 1])
        here = {c: S.partner_store(c, device="cpu", lanes_path=lanes, share=share, blocks_of=arena[c].__getitem__, blocks=[c // 3], paths=far, depot=depot, slots=2) for c in (0, 3)}
        wrong, bad, seen = [], [], {0: [], 3: []}

        def compute(c, b):
            def kernel(_out, _x, block, where, _lanes):
                for e, s in where:
                    seen[c].append(e)
                    of = arena[0 if e % 2 else 3][b]
                    wrong.extend((c, e, f) for f in XA.FIELDS if not torch.equal(getattr(block, f)[s], getattr(of, f)[int(slot[b, e])]))
            try:
                sup = Supply(here[c].store, kernel, lambda _b: experts, 4, 2)
                for _piece in range(3):
                    sup.begin([b])
                    sup.add(b, None, None, *routing(30, experts, 3, b))
                    sup.end()
                assert sup.total[PUSH] == 3 * experts // 2 == sup.total[OWN] and sup.total[CARD] == sup.total[RAM] == 0
            except BaseException as exc:  # noqa: BLE001
                bad.append((c, exc))

        for prompt in (1, 2):
            depot.open(prompt, (tier, slot, row))
            here[0].store.open_ring(4)
            here[3].store.open_ring(4)
            threads = [threading.Thread(target=compute, args=(c, c // 3)) for c in (0, 3)]
            [t.start() for t in threads], [t.join(60) for t in threads]
            [here[c].done() for c in (3, 0)]
            depot.shut()
            assert not bad and not wrong, (bad, wrong[:5])
            assert here[0].giver.gave == here[3].giver.gave == 3 * prompt * experts // 2 and not here[0].giver.failed and not here[3].giver.failed
            assert not here[0].store.landing.asked and not here[3].store.landing.asked and st.pool.free(2) == places
        [x.close() for x in here.values()]
    finally:
        ef.set_current(None)
        FX.set_boot_checkpoint(None)
