# SPDX-License-Identifier: Apache-2.0
"""v100-1224: what a table record costs a V100, and that its two tables are exactly what the former way left behind.

Qwen start 16f (24.12.2026, one session): every eleventh round took 29 ms instead of 14. The 5090 stood in the round's FIRST layer (``pw_l0_us=109.5/15375.9 pw_rest_layer_us=6.5/124.4``) until the V100s began;
they came 15 ms late because a record of 47 layers was written onto the card one expert after the other, two copies a layer, also where nobody of the card was concerned. Now all layers are one step and only
what differs goes to the card. A wrong row would be a wrong expert and only show in bad answers, so here two whole cards (the real board, loader, book, ingest, commit hook and pass of test_formhp_v100_lost_copy_1224)
get the same words, one the new way and one the way before, and every row of every layer is compared after every record -- and against the host's tables."""
from __future__ import annotations

import contextlib
import os
import re
import sys
import threading
import time
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_v100_lost_copy_1224 as LC  # noqa: E402
from flliper.srt import formhp_pf2b_switches as SW  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat as A1  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW  # noqa: E402
from flliper.srt.layers.moe import formhp_onecat_tier as OT  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_copies as VC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
ENV = "FLLIPER_FORMHP_V100_ROWS_AT_ONCE"
HOST, P1, P2, CPU, VA, VB = LC.HOST, LC.P1, LC.P2, LC.CPU, LC.VA, LC.VB
LAYERS = 6
sim = LC.sim


@pytest.fixture
def cards(monkeypatch, sim):
    """Cards that have more layers than the borrowed rig's two, made on demand."""
    monkeypatch.setattr(LC, "LAYERS", LAYERS)
    stream = LC._Stream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", LC._Event)
    monkeypatch.setattr(A1.V100Ingest, "_check_workspace", lambda self: (None, None, "none"))
    return lambda: LC.Card(sim)


def tables(c):
    """Both tables as they stand on the card, every layer."""
    return c.x.g2l.numpy().copy(), {l: t.numpy().copy() for l, t in c.pass_._id_table.items()}


class Twins:
    """Two cards that hear the same words. ``way()`` = the switch of the first card at its next word; the second one always goes the way before."""

    def __init__(self, cards, monkeypatch, way=lambda: "1"):
        self.a, self.b, self.mp, self.way, self.records = cards(), cards(), monkeypatch, way, 0
        self.tm, self.data, self.ing, self.board = self.a.tm, self.a.data, self.a.ing, NS(status=self.status)

    def both(self, fn):
        self.mp.setenv(ENV, self.way())
        got = fn(self.a)
        self.mp.setenv(ENV, "0")
        assert fn(self.b) == got, "the two cards answer differently"
        return got

    def status(self, seat, q):
        return self.both(lambda c: c.board.status(seat, q))

    def post(self, *loads):
        return self.both(lambda c: c.post(*loads))

    def look(self):
        self.both(lambda c: c.look())
        self.same("a look of the lane's thread")

    def promised(self):
        return self.both(lambda c: c.promised())

    def record(self, *rows):
        got = self.both(lambda c: c.record(*rows))
        self.records += 1
        self.same(f"record {self.records} ({len(rows)} cells)")
        if got is None:
            self.right({int(r[0]) for r in rows})
        return got

    def same(self, when):
        (ga, ia), (gb, ib) = tables(self.a), tables(self.b)
        for l in range(LAYERS):
            assert np.array_equal(ga[l], gb[l]), f"{when}: layer {l}: experts {np.flatnonzero(ga[l] != gb[l]).tolist()} stand in other rows than the way before puts them"
            assert np.array_equal(ia[l], ib[l]), f"{when}: layer {l}: the rows {np.flatnonzero(ia[l] != ib[l]).tolist()} have other names than the way before gives them"
            assert np.array_equal(self.a.ing.state[l], self.b.ing.state[l]) and np.array_equal(self.a.ing.owner[l], self.b.ing.owner[l]), (when, l)

    def right(self, named):
        """Against the host's tables, without the way before: everybody they give this card is found by both, and nobody else is routed here."""
        g, ids = tables(self.a)
        t, s = self.tm.tier_of.numpy(), self.tm.slot_of.numpy()
        for l in range(LAYERS):
            here = np.flatnonzero(t[l] == VB)
            assert np.array_equal(np.flatnonzero(g[l] >= 0), here) and np.array_equal(g[l][here], s[l][here]), (l, sorted(named))
            assert np.array_equal(ids[l][s[l][here]], here), (l, sorted(named))


class Trades(LC.Host):
    """The borrowed host (loads and records in every order, dropped groups, experts who leave) and the exchange of the decode on top: pairs between the other cards in many layers, some of them through this card."""

    def trade(self):
        rng, rows = self.rng, []
        for l in range(LAYERS):
            if rng.random() < 0.25:
                continue
            others = [e for e in range(64) if self.at[(l, e)][0] != VB and (l, e) not in {(k, x) for _q, k, x, _r, _d in self.flying}]
            for e in rng.choice(others, min(len(others), 4), replace=False).tolist():
                t = int(rng.choice([HOST, P1, P2, VA]))
                rows.append((l, e, t, 200 + e, -1))
            mine = [e for e in range(64) if self.at[(l, e)][0] == VB]
            if mine and rng.random() < 0.2:
                rows.append((l, int(rng.choice(mine)), P1, 300, -1))
        if rows:
            self.send(rows)


@pytest.mark.parametrize("toggled", [False, True], ids=["stays", "changes"])
@pytest.mark.parametrize("seed", range(6))
def test_after_every_record_both_tables_are_what_the_way_before_leaves(cards, monkeypatch, seed, toggled):
    rng = np.random.default_rng(100 + seed)
    tw = Twins(cards, monkeypatch, way=(lambda: str(int(rng.random() < 0.5))) if toggled else (lambda: "1"))
    h = Trades(tw, seed, asks=bool(seed % 2))
    for _ in range(14):
        for _ in range(int(rng.integers(1, 4))):              # several exchanges before the card's next round
            h.trade()
        h.swing(4)
        for _ in range(int(rng.integers(1, 4))):
            tw.look()
        h.settle()
        if rng.random() < 0.5:
            h.read()
    for _ in range(3):
        tw.look()
        h.settle()
    h.read()
    print(f"seed {seed}: {tw.records} records, {h.switched} experts came, {h.refused} loads refused; homes at the end {[int((tw.tm.tier_of[l] == VB).sum()) for l in range(LAYERS)]}")
    assert tw.records >= 40 and h.switched >= 20


def test_a_home_the_book_calls_a_copy_leaves_both_tables_as_before(cards, monkeypatch):
    """The hook does not release somebody whose row the book calls a copy: the row has to go out of the card's table all the same."""
    tw = Twins(cards, monkeypatch)
    for c in (tw.a, tw.b):
        VC.coming(c.data)[(1, 3)] = 3
    assert tw.both(lambda c: c.record((1, 3, HOST, 210, -1))) is None
    tw.same("a home leaves that the book calls a copy")
    assert int(tw.a.x.g2l[1, 3]) == -1


def test_a_row_nobody_gave_up_by_a_record_is_put_right_by_the_next_one_of_its_layer(cards, monkeypatch):
    """Whatever the books say, a record that names a layer leaves there what the way before leaves: an expert who is routed although the map gives him to another card, one the map gives and nobody routed."""
    tw = Twins(cards, monkeypatch)
    for c in (tw.a, tw.b):
        c.ing.publish(2, 5)
        c.tm.tier_of[2, 5] = P1                               # the map moved without a record of this hook
        c.tm.tier_of[3, 6], c.ing.state[3][6] = P2, A1.LANDED
        c.ing._g2l_store(3, 6, -1, None)
        c.tm.tier_of[3, 6] = VB
    assert tw.both(lambda c: c.record((2, 60, HOST, 211, -1), (3, 61, HOST, 212, -1))) is None
    tw.same("the next record of the layer")
    assert int(tw.a.x.g2l[2, 5]) == -1 and int(tw.a.x.g2l[3, 6]) == 6


@pytest.mark.parametrize("goes, comes", [("1", "1"), ("0", "1"), ("1", "0")])
def test_somebody_who_leaves_and_comes_back_into_his_row_stands_in_both_tables_again(cards, monkeypatch, goes, comes):
    """The rows say again what they said two records ago: what was written in between has to be known, whichever way wrote it."""
    way = ["1"]
    tw = Twins(cards, monkeypatch, way=lambda: way[0])
    for _ in range(2):
        way[0] = goes
        assert tw.record((1, 3, HOST, 210, -1)) is None and int(tw.a.x.g2l[1, 3]) == -1 and int(tw.a.pass_._id_table[1][3]) == -1
        assert tw.both(lambda c: c.load((1, 3, 3))) == [LC.LN.DONE]
        way[0] = comes
        assert tw.record((1, 3, VB, 3, -1)) is None and int(tw.a.x.g2l[1, 3]) == 3 and int(tw.a.pass_._id_table[1][3]) == 3


def _copies(monkeypatch, fn):
    n, was = [0], torch.Tensor.copy_

    def copy_(self, *a, **k):
        n[0] += 1
        return was(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "copy_", copy_)
    try:
        fn()
    finally:
        monkeypatch.setattr(torch.Tensor, "copy_", was)
    return n[0]


def test_an_exchange_of_other_cards_writes_nothing_here(cards, monkeypatch):
    """The device's case: 5090 <-> 3080 in every layer. The way before wrote both tables of every layer."""
    others = [(l, e, t, 220 + e, -1) for l in range(LAYERS) for e, t in ((60, HOST), (61, P1))]
    new, old = cards(), cards()
    monkeypatch.setenv(ENV, "1")
    assert _copies(monkeypatch, lambda: new.record(*others)) == 0
    assert _copies(monkeypatch, lambda: new.record((0, 3, P2, 9, -1), *others)) == 1 + 1            # one of this card's leaves: his layer's two rows, nothing else
    monkeypatch.setenv(ENV, "0")
    assert _copies(monkeypatch, lambda: old.record(*others)) == 2 * LAYERS
    assert tables(new)[0][1:].tolist() == tables(old)[0][1:].tolist()


def test_a_copy_that_goes_back_does_not_write_the_cards_table(cards, monkeypatch):
    """It was never in it; its -1 went out on the loader's side and could have come behind the record that brings the same expert in."""
    c, stores = cards(), []
    monkeypatch.setenv(ENV, "1")
    fill = torch.Tensor.fill_
    assert c.load((0, 40, 9)) == [LC.LN.DONE]
    monkeypatch.setattr(torch.Tensor, "fill_", lambda self, v: (stores.append(int(v)), fill(self, v))[1])
    assert c.data.discard(0, 40) and stores == [] and c.ing.local_of(0, 40) is None
    c.ing.release(0, 2)                                       # a home that goes: he stood in it
    assert stores == [-1] and int(c.x.g2l[0, 2]) == -1


@pytest.mark.parametrize("mod, cls", [(A1, A1.V100Ingest), (RAW, RAW.V100RawIngest)], ids=["1cat", "raw"])
def test_all_layers_in_one_step_are_the_loop(monkeypatch, mod, cls):
    """Every state a row can have (free, landed, live, lent), rows without an owner, an expert in two rows (the last one counts): row by row and state by state what the loop writes; layers the card does not have."""
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda *a, **k: contextlib.nullcontext())
    rng = np.random.default_rng(5)
    E, L = 64, 5

    def make(seed):
        r = np.random.default_rng(seed)
        ing = cls.__new__(cls)
        ing.E, ing.dev, ing.owner, ing.state, ing.cap = E, torch.device("cpu"), {}, {}, {}
        ing.x = NS(g2l=torch.from_numpy(r.integers(-1, 30, (L, E)).astype(np.int32)), li={l + 10: l for l in range(L)})
        ing._g2l_host = ing.x.g2l.numpy().copy()
        for l in range(L):
            cap = 20 + l
            ing.cap[l + 10] = cap
            own = r.choice(E, cap, replace=False).astype(np.int32)
            if l == 3:
                own[7] = own[2]
            st = r.integers(0, 4, cap).astype(np.int8)
            own[st == mod.FREE] = -1
            ing.owner[l + 10], ing.state[l + 10] = own, st
        return ing

    for seed in range(40):
        a, b = make(seed), make(seed)
        tier = np.random.default_rng(seed + 1000).choice([0, 1, 4], (L + 10, E)).astype(np.uint8)
        named = sorted(rng.choice(np.arange(10, 10 + L), int(rng.integers(1, L + 1)), replace=False).tolist())
        monkeypatch.setenv(ENV, "1")
        a.sync_g2l(named, tier, 4)
        monkeypatch.setenv(ENV, "0")
        b.sync_g2l(named, tier, 4)
        assert torch.equal(a.x.g2l, b.x.g2l) and np.array_equal(a._g2l_host, a.x.g2l.numpy()) and np.array_equal(b._g2l_host, b.x.g2l.numpy())
        for l in a.owner:
            assert np.array_equal(a.state[l], b.state[l]) and a.state[l].dtype == np.int8


@pytest.mark.parametrize("mod, cls", [(A1, A1.V100Ingest), (RAW, RAW.V100RawIngest)], ids=["1cat", "raw"])
def test_a_held_row_without_a_name_is_nobodys_and_no_layer_is_nothing(monkeypatch, mod, cls):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setenv(ENV, "1")
    ing = cls.__new__(cls)
    ing.E, ing.dev, ing.owner, ing.state, ing.cap = 8, torch.device("cpu"), {0: np.array([5, -1], np.int32)}, {0: np.array([mod.LANDED, mod.LANDED], np.int8)}, {0: 2}
    ing.x = NS(g2l=torch.full((1, 8), -1, dtype=torch.int32), li={0: 0})
    ing._g2l_host = ing.x.g2l.numpy().copy()
    ing.sync_g2l([], np.full((1, 8), 4, np.uint8), 4)
    assert int(ing.x.g2l.max()) == -1 and ing.state[0].tolist() == [mod.LANDED] * 2
    ing.sync_g2l([0], np.full((1, 8), 4, np.uint8), 4)
    assert ing.x.g2l[0].tolist() == [-1, -1, -1, -1, -1, 0, -1, -1] and ing.state[0].tolist() == [mod.LIVE, mod.LANDED]


def test_the_raw_card_skips_a_layer_it_does_not_have(monkeypatch):
    ing = RAW.V100RawIngest.__new__(RAW.V100RawIngest)
    ing.E, ing.dev, ing.owner, ing.state, ing.cap = 8, torch.device("cpu"), {0: np.array([5], np.int32)}, {0: np.array([1], np.int8)}, {0: 1}
    ing.x = NS(g2l=torch.full((1, 8), -1, dtype=torch.int32), li={0: 0})
    ing._g2l_host = ing.x.g2l.numpy().copy()
    monkeypatch.setenv(ENV, "1")
    try:
        ing.sync_g2l([0, 7], np.full((8, 8), 4, np.uint8), 4)
    except KeyError as exc:
        pytest.fail(f"layer {exc} is not on this card: a record may name it")
    assert ing.x.g2l[0].tolist() == [-1, -1, -1, -1, -1, 0, -1, -1]


def test_the_id_table_follows_a_card_whose_rows_are_fewer_than_the_table_and_the_switch(monkeypatch):
    lib = NS(experts={0: [0, 1, 2, 3], 4: [7]}, dev=torch.device("cpu"), cap={0: 6, 4: 3})
    ad = OT.OneCatTierExperts(lib, decode_max_tokens=8)
    at = {l: t.data_ptr() for l, t in ad._id_table.items()}
    own = {0: np.array([0, 9, -1, 3], np.int32), 4: np.array([7, -1, -1], np.int32)}
    for way in ("1", "0", "1", "1"):
        monkeypatch.setenv(ENV, way)
        ad.refresh_ids([0, 4], own)
        assert ad._id_table[0].tolist() == own[0].tolist() + [-1, -1] and ad._id_table[4].tolist() == own[4].tolist()
        own[0][1], own[4][2] = own[0][1] + 1, own[4][2] + 5
    assert {l: t.data_ptr() for l, t in ad._id_table.items()} == at, "the recorded passes read these addresses"
    own[4] = np.array([7, -1, -1, -1, 8], np.int32)
    with pytest.raises(OT.OneCatTierError, match="layer 4: the arena owns an expert in row >= 3, the id table the graphs read has 3 rows"):
        ad.refresh_ids([4], own)


def test_the_minutes_line_says_what_the_tables_cost_and_which_way_they_went(cards, monkeypatch, caplog):
    c = cards()
    monkeypatch.setenv(ENV, "1")
    c.record((0, 60, HOST, 1, -1))
    monkeypatch.setenv(ENV, "0")
    c.record((0, 60, P1, 1, -1))
    c.lane._look_at = 0.0
    with caplog.at_level("INFO"):
        VC.look(c.lane)
    line = [r.getMessage() for r in caplog.records if VC.MARK in r.getMessage()][-1]
    assert all(re.search(what + r" \d+\.\d\d ms, p90 ", line) for what in ("a record: who comes and goes", "; its cells into the map", "; both tables onto the card", "; both tables onto the card, one expert after the other",
                                                                             "; tables against rows")), line


def test_the_minutes_line_says_how_long_the_rounds_stood_behind_the_lanes_loads(cards, caplog):
    """The thread of the rounds takes the lane's lock at every boundary, the lane holds it while it orders its loads."""
    from flliper.srt.formhp_worker_forward import FormhpPeerRuntime
    from flliper.srt.layers.moe import formhp_bufswap_peer as BP

    c, held = cards(), threading.Event()
    rt = FormhpPeerRuntime.__new__(FormhpPeerRuntime)
    rt._cursor, rt.lanes, rt.pf_relief_peer = NS(next_layer=0, round=7), None, None
    rt.control = NS(commit_hooks=c.hooks, apply_pending=lambda: 0, data=None)

    def lane():
        with BP._PEER_LOCK:
            held.set()
            time.sleep(0.05)

    def told():
        c.lane._look_at = 0.0
        caplog.clear()
        with caplog.at_level("INFO"):
            VC.look(c.lane)
        return [r.getMessage() for r in caplog.records if VC.MARK in r.getMessage()][-1]

    th = threading.Thread(target=lane)
    th.start()
    assert held.wait(10) and rt.apply_control() == 0
    th.join()
    n, together, longest = c.data._stood
    assert (n, together) == (1, longest) and 5 < longest < 5000
    assert f"; 1 boundaries stood behind the lane's loads, {together:.1f} ms in all, {longest:.1f} the longest (look 1," in told()
    c.hooks.stood(0.01)                                       # (a free lock is no wait)
    assert "stood" not in told()


def test_the_switch_is_on_by_default_and_the_running_server_takes_it():
    assert A1.ROWS_AT_ONCE_ENV == RAW.ROWS_AT_ONCE_ENV == ENV and ENV in SW.NAMES
    was = os.environ.pop(ENV, None)
    try:
        assert A1.rows_at_once_on() and RAW.rows_at_once_on() and OT.rows_at_once_on()
    finally:
        if was is not None:
            os.environ[ENV] = was
