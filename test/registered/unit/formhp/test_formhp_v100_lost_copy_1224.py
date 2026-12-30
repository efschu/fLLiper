# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (pd-v100): no copy a V100 has begun or holds ready is lost to a stale word or to an older record, and every expert the tables give it counts in the sum.

Device, 24.12.2026 (start 15): the V100b refused a switch, "no DOWN slot carries its bytes" -- its own loader had given the fresh copy back. Start 13 and 14 have the same place without the check: their
switch went through, the tables said "V100b, row 45", the row was empty and the expert's part was missing in the sums. Here the whole card's side is real -- the lane board, the loader, the card's book, the ingest
with its slot table, the commit hook, the row -> expert table of the recorded passes, the class of the pass and its plan (the kernel's own source on the host simulation of test_formhp_v100grouped_1110); only what
an expert computes is small: numbers that lie in his row.

Records (the tables' changes, taken over at the card's next boundary) and loads (served at once by the lane's thread) come to the card on two ways; every order of the two that the host can produce is a case here."""
from __future__ import annotations

import contextlib
import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_v100grouped_1110 as T0  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat as A1  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_peer as BP  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.srt.layers.moe import formhp_onecat_tier as OT  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.srt.layers.moe import formhp_tier_map as TM  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
HOST, P1, P2, CPU, VA, VB, SEAT = 0, 1, 2, 3, 4, 5, 3
LAYERS, EXPERTS, ROWS, NSH, H, K = 2, 512, 16, 4, 2560, 10
FIELDS = [("w13", "float32", 4), ("w2", "float32", 4), ("c13", "uint8", 1), ("c2", "uint8", 1), ("g13", "float32", 4), ("g2", "float32", 4)]


def numbers(l, e):
    """What makes expert ``e`` of layer ``l`` himself: two numbers a quarter."""
    rng = np.random.default_rng(1000 * l + e + 7)
    return (1 + rng.integers(0, 64, NSH) / 64).astype(np.float32), (1 + rng.integers(0, 64, NSH) / 64).astype(np.float32)


def alone(l, e, x):
    """His output for the rows ``x`` [T, H], exactly."""
    a, b = numbers(l, e)
    return np.tile(x[:, :160], (1, 16)) * float((a.astype(np.float64) * b.astype(np.float64)).sum())


class Pass(T0.FakeGrouped):
    """The V100's pass: the plan is the kernel's own (which lookups are this card's, by the ids and the card's map), the arithmetic takes its numbers from the arena's rows."""

    def w13(self, x16, w13, c13, g13, rows, experts, sizes, total, inter, interleaved, packs_in_flight, tokens):
        for p in range(int(total[0])):
            for lk in rows[p * 8:p * 8 + int(sizes[p])].tolist():
                for s in range(NSH):
                    inter.view(-1, 640)[lk, s * 160:(s + 1) * 160] = (x16[lk // K][:160].float() * float(w13[int(experts[p]) * NSH + s, 0])).half()

    def w2(self, inter, w2, c2, g2, rows, experts, sizes, total, routed, packs_in_flight, tokens):
        for p in range(int(total[0])):
            for lk in rows[p * 8:p * 8 + int(sizes[p])].tolist():
                routed[lk] = sum(inter.view(-1, 640)[lk, s * 160:(s + 1) * 160].float().repeat(16) * float(w2[int(experts[p]) * NSH + s, 0]) for s in range(NSH)).half()


class _Event:
    def record(self, *a):
        pass

    wait = synchronize = record

    def query(self):
        return True


class _Stream:
    def wait_event(self, ev):
        pass

    synchronize = record_event = lambda self, *a: None                          # noqa: E731


@pytest.fixture(scope="module")
def sim():
    return T0.Sim(0)


@pytest.fixture
def card(monkeypatch, sim):
    stream = _Stream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(A1.V100Ingest, "_check_workspace", lambda self: (None, None, "none"))
    return Card(sim)


class Card:
    """One V100 of the server with every class of its own, and the host's word to it: ``load`` (the lane), ``record`` (the control records), ``window`` (a decode window's sum)."""

    def __init__(self, sim, homes=8):
        x = self.x = T0.make_experts(sim, Pass(sim), T0.FakeLookup(), ladder=(1, 32), min_t=32)
        x.layers, x.li, x.interleaved = list(range(LAYERS)), {l: l for l in range(LAYERS)}, False
        x.cap, x.off = {l: ROWS for l in x.layers}, {l: l * ROWS * NSH for l in x.layers}
        for k, dt, _n in FIELDS:
            setattr(x, k, torch.zeros((LAYERS * ROWS * NSH, 1), dtype=getattr(torch, dt)))
        x.view = lambda l: {k: getattr(x, k)[x.off[l]:x.off[l] + ROWS * NSH] for k, _dt, _n in FIELDS}
        x.experts = {l: list(range(homes)) for l in x.layers}
        x.g2l = torch.full((LAYERS, EXPERTS), -1, dtype=torch.int32)
        tier, slot, row = torch.full((LAYERS, EXPERTS), CPU, dtype=torch.uint8), torch.full((LAYERS, EXPERTS), -1, dtype=torch.int16), torch.arange(EXPERTS, dtype=torch.int32).repeat(LAYERS, 1)
        for l in x.layers:
            for e in range(homes):
                x.g2l[l, e], tier[l, e], slot[l, e], row[l, e] = e, VB, e, -1
                a, b = numbers(l, e)
                x.view(l)["w13"][e * NSH:(e + 1) * NSH, 0], x.view(l)["w2"][e * NSH:(e + 1) * NSH, 0] = torch.from_numpy(a), torch.from_numpy(b)
        self.tm = TM.ExpertTierMap(tier, slot, row, device="cpu", n_peers=4)
        self.ing = A1.V100Ingest(x, log=lambda s: None)
        io = NS(ing=self.ing, stream=None, on_freed=None, form=None)
        for name in ("discard", "_freed"):
            setattr(io, name, getattr(A1.OneCatArenaIO, name).__get__(io))
        self.data = SC.PeerSwapData(NS(index=lambda *a: {}, bar=None, codec=NS()), None, VB, SEAT, self.tm, arena_io=io)
        self.said = []
        self.pass_ = OT.OneCatTierExperts(x)
        self.hooks = OT.OneCatCommitHooks(self.data, self.pass_, self.tm, VB, log=self.said.append)
        self.board = LN.LaneBoard(np.zeros(LN.bytes_needed(4, 64) // 8, np.int64), 4, 64, create=True)
        self.rec, off = NSH * sum(n for _k, _dt, n in FIELDS), 0
        fields = []
        for k, dt, n in FIELDS:
            fields.append({"name": k, "dtype": dt, "shape": [NSH, 1], "offset": off, "nbytes": NSH * n})
            off += NSH * n
        ring = np.zeros((LAYERS * EXPERTS, self.rec), np.uint8)
        for l in range(LAYERS):
            for e in range(EXPERTS):
                a, b = numbers(l, e)
                ring[l * EXPERTS + e, :NSH * 4], ring[l * EXPERTS + e, NSH * 4:NSH * 8] = a.view(np.uint8), b.view(np.uint8)
        self.lane = BP.V100BufferLoader(self.ing, fields, self.board, SEAT, torch.from_numpy(ring.reshape(-1)), data=self.data)
        self.seq, self.posted = 0, []

    # -- the host's two ways
    def post(self, *loads):
        """The host writes loads onto the lane; the card's thread sees them at its next look (``look``)."""
        return self.board.post(SEAT, [(l, e, r, LN.RING_ONECAT, (l * EXPERTS + e) * self.rec, self.rec, 1) for l, e, r in loads])

    def look(self):
        """One look of the lane's thread: what is whole is booked and answered, what is new is begun."""
        self.lane.at_round()

    def done(self, seqs):
        return [self.board.status(SEAT, q)[0] for q in seqs]

    def load(self, *loads):
        q = self.post(*loads)
        self.look(), self.look()
        return self.done(q)

    def record(self, *rows):
        """A record as the card's control takes it over: the bytes, the tables, the card's map. -> None or its refusal"""
        cells = np.asarray(rows, np.int32).reshape(-1, 5)
        self.seq += 1
        got = self.hooks.pre_commit(self.seq, cells, 100 + self.seq)
        if got is None:
            FC.apply_cells(self.tm, cells)
            self.hooks.post_cells(self.seq, cells, 100 + self.seq)
        return got

    # -- what counts
    def window(self, l, experts, seed=0):
        """A decode window of 32 rows whose lookups are ``experts`` and others: the V100's part by its own way, the other cards' exactly. -> (the sum, what it should be, each expert's part)"""
        rng = np.random.default_rng(seed)
        ids = np.stack([rng.permutation(np.concatenate([rng.choice(experts, min(len(experts), 4), replace=False), 100 + rng.choice(300, K - min(len(experts), 4), replace=False)])) for _ in range(32)]).astype(np.int64)
        w = (rng.random((32, K)) + 0.1).astype(np.float32)
        h = torch.from_numpy(rng.standard_normal((32, H)).astype(np.float32)).bfloat16()
        x = h.float().numpy().astype(np.float64)
        tier, slot = self.tm.tier_of[l].numpy(), self.tm.slot_of[l].numpy()
        mine = tier[ids] == VB
        part = self.pass_(l, h, torch.from_numpy(np.where(mine, slot[ids], -1).astype(np.int32)).contiguous(), torch.from_numpy(np.where(mine, w, 0)).contiguous()).numpy().astype(np.float64)
        terms = np.stack([[alone(l, int(ids[t, k]), x[t:t + 1])[0] * float(w[t, k]) for k in range(K)] for t in range(32)])
        return part + (terms * ~mine[:, :, None]).sum(1), terms.sum(1), terms, ids

    def whole(self, l, experts, seed=0):
        """Every expert counts; or who is missing, by name: the difference is his part."""
        got, want, terms, ids = self.window(l, experts, seed)
        gone = {}
        for t in np.flatnonzero(np.linalg.norm(got - want, axis=1) > 0.01 * np.linalg.norm(want, axis=1)):
            left = want[t] - got[t]
            for k in range(K):
                if np.linalg.norm(left) > 0.01 * np.linalg.norm(want[t]) and int(self.tm.tier_of[l, int(ids[t, k])]) == VB and self.ing.local_of(l, int(ids[t, k])) is None:
                    left = left - terms[t, k]
                    gone[int(ids[t, k])] = gone.get(int(ids[t, k]), 0) + 1
            assert np.linalg.norm(left) < 0.01 * np.linalg.norm(want[t]), "the sum differs by more than the parts of the experts without bytes"
        return gone

    def promised(self):
        """{(layer, expert)} the tables give to this card and it does not hold where they say."""
        t, s = self.tm.tier_of.numpy(), self.tm.slot_of.numpy()
        return {(int(l), int(e)) for l, e in zip(*np.nonzero(t == VB)) if self.ing.local_of(int(l), int(e)) != int(s[l, e])}


def came_and_went(c, l, e, r):
    """The expert once lived in that row of the V100 (a load, its switch) and went to the CPU again."""
    assert c.load((l, e, r)) == [LN.DONE] and c.record((l, e, VB, r, -1)) is None
    assert c.whole(l, [e]) == {} and c.record((l, e, CPU, -1, e)) is None


def test_the_rig_counts_right(card):
    """Everybody the boot placed is there; a copy that arrives counts from its switch on; and an expert whose bytes are really gone is found by his missing part."""
    c = card
    assert c.whole(0, list(range(8))) == {} and c.promised() == set()
    assert c.load((0, 200, 9)) == [LN.DONE] and c.whole(0, [200]) == {}                 # a copy beside: the CPU still computes him
    assert c.record((0, 200, VB, 9, -1)) is None and c.whole(0, [200, 1, 2]) == {}
    c.x.g2l[0, 200], c.pass_._id_table[0][9] = -1, -1
    c.ing.owner[0][9], c.ing.state[0][9] = -1, 0
    assert set(c.whole(0, [200, 1, 2])) == {200} and c.promised() == {(0, 200)}


def _swing(c, *loads):
    """Loads of one swing and their switch in one record. -> its refusal (None = taken over)"""
    assert c.load(*loads) == [LN.DONE] * len(loads)
    return c.record(*[(l, e, VB, r, -1) for l, e, r in loads])


@pytest.mark.parametrize("order", ["his own load first", "the load into his old row first"])
def test_a_load_into_the_row_an_expert_once_lived_in(card, order):
    """The device's case: 30 lived in row 9 and left. One swing brings him into row 10 and expert 31 into row 9."""
    c = card
    came_and_went(c, 0, 30, 9)
    loads = [(0, 30, 10), (0, 32, 11), (0, 31, 9)]
    got = _swing(c, *(loads if order == "his own load first" else reversed(loads)))
    print(f"SWITCH {'taken over without a word' if got is None else 'refused: ' + got[0][:160]}; experts of the tables without bytes: {sorted(c.promised())}; missing in the sum of a window: {c.whole(0, [30, 31, 32])}")
    assert got is None and c.promised() == set() and c.whole(0, [30, 31, 32]) == {}


@pytest.mark.parametrize("when", ["while the copy is on its way", "when it is booked"])
@pytest.mark.parametrize("older", [1, 2])
def test_an_older_record_is_read_behind_the_load(card, when, older):
    """The 5090 gives rows to a prompt (5090 -> CPU, before that perhaps a 3080 -> 5090) and the exchange fetches one of those experts to the V100 at once: the load is served before the records are read."""
    c = card
    assert c.record((0, 40, HOST if older == 1 else P1, 3, -1)) is None
    q = c.post((0, 40, 9), (0, 41, 10))
    c.look()
    if when == "when it is booked":
        c.look()
    if older == 2:
        assert c.record((0, 40, HOST, 3, -1)) is None
    assert c.record((0, 40, CPU, -1, 40)) is None
    c.look()
    got = c.record((0, 40, VB, 9, -1), (0, 41, VB, 10, -1)) if c.done(q) == [LN.DONE] * 2 else ("not DONE",)
    print(f"SWITCH {'taken over without a word' if got is None else 'refused: ' + got[0][:160]}; experts of the tables without bytes: {sorted(c.promised())}; missing in the sum of a window: {c.whole(0, [40, 41])}")
    assert got is None and c.promised() == set() and c.whole(0, [40, 41]) == {}


# ---- every order of the two ways, many times ---------------------------------------------------------------------------------------------------------------------------------------------------------
class Host:
    """The host as far as the two ways to a card need it: its tables, one record outstanding (``HostControl.send``), loads at any time. ``asks`` = it keeps its two bars (no load of an expert, none into a row, whose
    last record the card has not taken over); without them the card's own rules stand alone, and a load may be refused -- by name, never a copy lost."""

    def __init__(self, c, seed, asks):
        self.c, self.asks, self.rng = c, asks, np.random.default_rng(seed)
        self.at = {(l, e): (int(c.tm.tier_of[l, e]), int(c.tm.slot_of[l, e])) for l in range(LAYERS) for e in range(64)}
        self.open, self.open_rows, self.flying, self.refused, self.switched = None, set(), [], 0, 0

    def read(self):
        """The card's round boundary: the record in flight is taken over."""
        if self.open is not None:
            got = self.c.record(*self.open)
            assert got is None, got
            assert self.c.promised() == set()
            self.open, self.open_rows = None, set()

    def send(self, rows):
        self.read()                                                                     # (the next record waits for the ack of this one)
        self.open = rows
        for l, e, t, s, _r in rows:
            if self.at[(l, e)][0] == VB:
                self.open_rows.add((l, self.at[(l, e)][1]))
            self.at[(l, e)] = (t, s)

    def free(self, l):
        taken = {s for (k, _e), (t, s) in self.at.items() if k == l and t == VB} | {r for q, k, _e, r, _d in self.flying if k == l}
        return [r for r in range(ROWS) if r not in taken and not (self.asks and (l, r) in self.open_rows)]

    def swing(self, n=8):
        """After a rest: a prompt takes rows of the 5090 and the exchange fetches experts to the V100 at the same boundary -- also those that just lost their row; some of the V100's go home."""
        rng, moved = self.rng, {(l, e) for l, e, *_ in (self.open or ())}
        gives = [(l, e, CPU, -1, e) for (l, e), (t, _s) in self.at.items() if t == HOST and rng.random() < 0.5]
        leave = [(l, e, *((HOST, 100 + e, -1) if rng.random() < 0.6 else (CPU, -1, e))) for (l, e), (t, _s) in self.at.items() if t == VB and rng.random() < 0.3]
        if gives + leave:
            self.send(gives + leave)
            moved = {(l, e) for l, e, *_ in self.open}
        loads, busy = [], {(k, e) for _q, k, e, _r, _d in self.flying}
        for _ in range(n):
            l = int(rng.integers(LAYERS))
            rows = [r for r in self.free(l) if (l, r) not in {(a, c) for a, _b, c in loads}]
            es = [e for e in range(64) if self.at[(l, e)][0] != VB and (l, e) not in busy and (l, e) not in {(a, b) for a, b, _c in loads} and not (self.asks and (l, e) in moved)]
            hot = [e for e in es if (l, e) in moved or self.c.ing.local_of(l, e) is not None]
            if rows and es:
                loads.append((l, int(rng.choice(hot if hot and rng.random() < 0.6 else es)), int(rng.choice(rows))))
        order = rng.permutation(len(loads))
        loads = [loads[i] for i in order]
        for q, (l, e, r) in zip(self.c.post(*loads), loads):
            self.flying.append((q, l, e, r, rng.random() < 0.15))                       # one in seven groups is dropped: its copy stays, its switch never comes

    def settle(self):
        """The groups whose loads are done switch, in one record; a dropped one is forgotten."""
        ready, rest = [], []
        for q, l, e, r, dropped in self.flying:
            st = self.c.board.status(SEAT, q)[0]
            if st == LN.PENDING:
                rest.append((q, l, e, r, dropped))
            elif st == LN.FAIL:
                self.refused += 1
            elif not dropped and self.at[(l, e)][0] != VB:
                ready.append((l, e, VB, r, -1))
        self.flying = rest
        if ready:
            self.switched += len(ready)
            self.send(ready)

    def right(self):
        """Nothing under way: the tables, the book and the rows say the same."""
        c = self.c
        assert c.promised() == set()
        for l in range(LAYERS):
            homes = {s: e for (k, e), (t, s) in self.at.items() if k == l and t == VB}
            held = {r: int(e) for r, e in enumerate(c.ing.owner[l].tolist()) if e >= 0 and int(c.ing.state[l][r]) != 0}
            copies = {r: e for r, e in held.items() if homes.get(r) != e}
            assert {r: held.get(r) for r in homes} == homes
            assert {r: e for (k, e), r in c.data.shadow_slots().items() if k == l} == copies                  # the book: the copies, all of them, nothing else
            assert {r: e for (k, r), e in c.data._shadow_at.items() if k == l} == copies
            for r, e in held.items():                                                                          # .. and each row has its expert's bytes
                assert np.array_equal(c.x.view(l)["w13"][r * NSH:(r + 1) * NSH, 0].numpy(), numbers(l, e)[0])
            assert [int(x) for x in c.pass_._id_table[l].tolist()] == [held.get(r, -1) if r in homes else c.pass_._id_table[l][r].item() for r in range(ROWS)]
            assert all(int(c.x.g2l[l, e]) == r for r, e in homes.items()) and int((c.x.g2l[l] >= 0).sum()) == len(homes)


@pytest.mark.parametrize("asks", [True, False], ids=["the host asks first", "the card's rules alone"])
@pytest.mark.parametrize("seed", range(6))
def test_eight_at_once_after_a_rest_again_and_again(card, seed, asks):
    """Swings of eight loads, gives and homecomings; the card reads the lane and the records whenever it likes. Whatever the order: every switch has its bytes, and at rest tables, book and rows agree."""
    h, rng = Host(card, seed, asks), np.random.default_rng(seed + 100)
    for swing in range(120):
        h.swing()
        for _ in range(int(rng.integers(1, 7))):
            (card.look, card.look, h.read, h.settle)[int(rng.integers(4))]()
        if swing % 10 == 9:                                                             # a rest: everything arrives
            for _ in range(4):
                card.look(), h.settle(), h.read()
            assert not h.flying
            h.right()
            l = swing // 10 % LAYERS
            es = [e for (k, e), (t, _s) in h.at.items() if k == l and t == VB]
            if es and swing % 40 == 39:
                assert card.whole(l, es, seed=swing) == {}
    assert h.switched > 200 and (h.refused == 0 or not asks), (h.switched, h.refused)


def test_the_minutes_look(card, monkeypatch, caplog):
    """Once a minute on the lane's thread, idle or not: one line; a difference is an error with the names, and it is counted by row -- somebody else in the row is as wrong as nobody."""
    from flliper.srt.layers.moe import formhp_v100_copies as VC

    c = card
    now = [5.0]
    monkeypatch.setattr(VC.time, "monotonic", lambda: now[0])
    with caplog.at_level("INFO"):
        c.look()
        assert c.load((0, 200, 9), (1, 201, 9)) == [LN.DONE] * 2                        # two copies beside (three looks of the lane, one of the minute)
        assert c.record((0, 200, VB, 9, -1)) is None
        now[0] += 61
        c.look()
        lines = [r for r in caplog.records if VC.MARK in r.message]
        assert len(lines) == 2 and lines[1].levelname == "INFO"
        assert "give this card 17 experts, 17 lie in the row they name, 0 do not; beside them 1 copies (0 on their way, book 1), 0 rows of nobody" in lines[1].message, lines[1].message
        c.ing.owner[0][9], c.ing.state[0][9] = -1, 0                                    # his bytes are gone
        c.tm.slot_of[1, 3] = 4
        c.tm._host_tabs[1][1, 3] = 4                                                    # .. and the tables name another one's row for expert 3
        now[0] += 61
        c.look()
        bad = [r for r in caplog.records if VC.MARK in r.message][-1]
        assert bad.levelname == "ERROR" and "(0, 200) -> row 9, lies in none" in bad.message and "(1, 3) -> row 4, lies in 3" in bad.message and "15 lie in the row they name, 2 do not" in bad.message
        monkeypatch.setenv(VC.LOOK_ENV, "0")
        now[0] += 61
        c.look(), c.look()
        assert [r for r in caplog.records if VC.MARK in r.message][-1] is bad


def test_a_load_that_is_refused_leaves_no_word(card):
    c = card
    assert c.load((0, 300, 2)) == [LN.FAIL]                                             # row 2 is a home
    assert c.data.shadow_slots() == {} and c.data._shadow_at == {} and c.promised() == set() and c.whole(0, [2]) == {}
    assert _swing(c, (0, 300, 9), (0, 301, 10)) is None and c.promised() == set()


def test_a_copy_given_back_on_its_way_is_not_booked_when_its_bytes_arrive(card):
    """A dropped group's load is still flying when its expert, or its row, is loaded anew: the first one's end says nothing about the second."""
    c = card
    a = c.post((0, 50, 9))
    c.look()
    b = c.post((0, 50, 10), (0, 51, 9))
    c.lane.loader.poll()                                                                # the first ends (its answer goes out), the others begin
    assert c.done(a) == [LN.DONE] and c.lane.orphans_dropped == 1
    c.look()
    assert c.done(b) == [LN.DONE] * 2 and c.data.shadow_slots() == {(0, 50): 10, (0, 51): 9}
    assert c.record((0, 50, VB, 10, -1), (0, 51, VB, 9, -1)) is None and c.whole(0, [50, 51]) == {}


def test_a_switch_into_another_row_than_the_copys_is_refused(card):
    """The windows ask by row: a home whose bytes lie next door is as empty as one without."""
    c = card
    assert c.load((0, 60, 9)) == [LN.DONE]
    got = c.record((0, 60, VB, 11, -1))
    assert got is not None and "no DOWN slot carries its bytes" in got[0] and c.promised() == set()


# ---- the host's bar where the loads go out ------------------------------------------------------------------------------------------------------------------------------------------------------------
def _control(lazy=(2, 3)):
    c = FC.HostControl.__new__(FC.HostControl)
    acks = {s: 0 for s in range(4)}
    c.ex, c.layout = NS(_try_read_u32=lambda off, budget: acks[off]), NS(ack_flag=lambda s: s, n_peers=4)
    c.lazy_seats, c.counter_base, c.n_sent = frozenset(lazy), 0, 0
    return c, acks


def test_the_bar_for_many_experts_at_once():
    c, acks = _control()
    assert not c.late_experts_open(3, [0, 1], [7, 7]).any()
    c.n_sent = 1
    c._note_late_cells(np.asarray([(0, 7, CPU, -1, 1), (1, 9, HOST, 3, -1)], np.int32))
    acks.update({0: 1, 1: 1, 2: 1})
    assert c.late_experts_open(3, [0, 0, 1, 1], [7, 9, 7, 9]).tolist() == [True, False, False, True]
    assert not c.late_experts_open(2, [0], [7]).any() and not c.late_experts_open(0, [0], [7]).any()             # who has acked, who is never late
    c._acked_ok_n = 1                                                                                            # a poll of the driver saw every ack: no word is read again
    c.ex._try_read_u32 = None
    assert not c.late_experts_open(3, [0], [7]).any() and not c._late_cells


def test_both_ways_out_ask_the_bar_before_anything_is_posted():
    import inspect

    from flliper.srt.layers.moe import formhp_bufswap_exec as BX

    src = inspect.getsource(BX.BufSwapHost._launch)
    assert 0 < src.index("late(int(s_), int(m.layer), int(m.expert))") < src.index("self.board.post(")
    XB = pytest.importorskip("flliper.srt.layers.moe.formhp_xchg_batch")                                         # (a tree without the exchange's batches has the one way)
    src = inspect.getsource(XB._from_rings)
    assert 0 < src.index("still(int(seat[t]), G[k, 0], G[k, 1])") < src.index("store.lease(") < src.index("post_rows(")
