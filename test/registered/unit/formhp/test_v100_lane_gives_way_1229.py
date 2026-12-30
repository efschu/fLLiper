# SPDX-License-Identifier: Apache-2.0
"""A V100 goes on with its rounds while its lane loads experts, and never computes with half an expert.

The thread of a card's rounds took the lane's lock at every boundary, and the lane holds it while it copies. A V100 that has not registered the experts' RAM copies inside the call, up to eight experts in one look:
the 5090 stood in layer 0 of the next round until they were through. Now a boundary with nothing to take over goes on, and one with a record waits for the one load the lane is at. It is so for every card whose
row is the checkpoint's record (GGUF, EXL3): the arena, the loader and the records are the same, a larger expert only stands in the middle of his copy for longer. The EXL3 rows here are the arena's own, six fields each.

What must not happen: a round that reads a row while somebody else's bytes come into it. Here the lane has its own thread, as in the server, and stands in the middle of a copy; the rounds are the real loop of a
partner card (``FormhpPeerRuntime.serve_round``) with the real control records, hook, arena, board and loader; and a round reads every byte of every row the card's two tables name."""
from __future__ import annotations

import contextlib
import os
import threading
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_worker_forward as FW  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_arena as XA  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat as A1  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_peer as BP  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.srt.layers.moe import formhp_onecat_tier as OT  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.srt.layers.moe import formhp_tier_map as TM  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_exl3 as X3  # noqa: E402
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2  # noqa: E402
from flliper.srt.layers.moe.formhp_transport import FabricTransport, InProcessFabric  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")
ENV = "FLLIPER_FORMHP_V100_LANE_GIVES_WAY"
FORMS = ("gguf", "exl3")
HOST, CPU, MINE, SEAT, LAYERS, EXPERTS, ROWS, HOMES, HALF = 0, 3, 4, 0, 4, 48, 14, 8, 64
LONG = 20.0                                                                                    # (seconds: nobody here waits so long unless something hangs)


def bytes_of(l, e, n=2 * HALF):
    return np.random.default_rng(1000 * l + e).integers(1, 256, n, np.uint8)


class Lib:
    """A V100's experts as its arena asks for them. A copy into a row stands half way until ``half_way`` lets it go on."""

    def __init__(self, fmt="gguf"):
        self.dev, self.H, self.I, self.E, self.fmt, self.selection, self.ckpt = torch.device("cpu"), 1, 1, EXPERTS, fmt, None, None
        self.layers, self.li, self.cap = list(range(LAYERS)), {l: l for l in range(LAYERS)}, {l: ROWS for l in range(LAYERS)}
        self.experts, self.half_way = {l: list(range(HOMES)) for l in self.layers}, lambda l, r: None
        self.g2l = torch.full((LAYERS, EXPERTS), -1, dtype=torch.int32)
        self.g2l[:, :HOMES] = torch.arange(HOMES, dtype=torch.int32)
        self.mem = np.zeros((LAYERS, ROWS, 2 * HALF), np.uint8)
        for l in self.layers:
            for e in range(HOMES):
                self.mem[l, e] = bytes_of(l, e)

    def write_slot(self, l, r, rec, where=""):
        rec = rec.numpy()
        self.mem[l, r, :HALF] = rec[:HALF]
        self.half_way(l, r)
        self.mem[l, r, HALF:] = rec[HALF:]

    def row(self, l, r):
        return self.mem[l, r]

    def codec(self):
        return NS(nbytes=2 * HALF, fmt=self.fmt, record_from_payload=lambda _l, buf: buf)


class Fields(dict):
    """The arena's fields. Whoever writes a row stands still in front of the third of the six (:attr:`Exl3.writes` is his thread's)."""

    lib = None

    def __getitem__(self, f):
        at = getattr(self.lib.writes, "at", None)
        if at is not None and f == XA.FIELDS[2]:
            self.lib.half_way(*at)
        return super().__getitem__(f)


class Exl3(X3.V100ExpertsExl3):
    """The rows of the EXL3 arena, small: its own six fields, its own ``write_slot`` and ``read_slot``, its own payload."""

    def __init__(self):
        self.dev, self.H, self.I, self.E, self.K, self.selection, self.ckpt = torch.device("cpu"), 128, 128, EXPERTS, 2, None, None
        self.layers, self.li, self.cap = list(range(LAYERS)), {l: l for l in range(LAYERS)}, {l: ROWS for l in range(LAYERS)}
        self.bits, self.experts = {l: (2.5, 2.5) for l in self.layers}, {l: list(range(HOMES)) for l in self.layers}
        self.half_way, self.writes = lambda l, r: None, threading.local()
        self.g2l = torch.full((LAYERS, EXPERTS), -1, dtype=torch.int32)
        self.g2l[:, :HOMES] = torch.arange(HOMES, dtype=torch.int32)
        self.f = Fields({f: {l: torch.zeros((ROWS, *shape), dtype=dtype) for l in self.layers} for f, (shape, dtype) in XA.field_shapes(self.H, self.I, *self.bits[0]).items()})
        self.f.lib = self
        read = self.codec()
        for l in self.layers:
            for e in range(HOMES):
                super().write_slot(l, e, read.record_from_payload(l, torch.from_numpy(bytes_of(l, e, read.nbytes))))

    def codec(self):
        c = RAW.Exl3Codec.__new__(RAW.Exl3Codec)
        c.C, c.fields = RAW._codec(), XA.FIELDS
        c.table = c.C.MarlinPayloadCodec.from_layer_shapes({l: dict(XA.field_shapes(self.H, self.I, *self.bits[l])) for l in self.layers})
        return c

    def write_slot(self, L, l, rec, where=""):
        self.writes.at = (int(L), int(l))
        try:
            super().write_slot(L, l, rec, where)
        finally:
            self.writes.at = None

    def row(self, l, r):
        return np.concatenate([t.reshape(-1).view(torch.uint8).numpy() for t in self.read_slot(l, r).values()])


def tier_map():
    tier, slot = torch.full((LAYERS, EXPERTS), CPU, dtype=torch.uint8), torch.full((LAYERS, EXPERTS), -1, dtype=torch.int16)
    tier[:, :HOMES], slot[:, :HOMES] = MINE, torch.arange(HOMES, dtype=torch.int16)
    return TM.ExpertTierMap(tier, slot, torch.where(tier == CPU, torch.arange(EXPERTS, dtype=torch.int32), torch.tensor(-1, dtype=torch.int32)), device="cpu", n_peers=4)


class World:
    """The host (its table, its records, its loads) and one V100: the test's thread is the thread of its rounds, the lane has its own."""

    def __init__(self, monkeypatch, fmt="gguf", plain=False):
        base = dict(host_rank=0, peers=(1,), hidden_size=64, top_k=2, dtype_bytes=2, max_decode_rows=4, prefill_sub_chunk_rows=4, buffer_depth=2, layers_per_round=LAYERS, window_bytes=1)
        probe = FormhpExchangeGeometry(**base)
        base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
        geo, fabric = FC.geometry_with_control(FormhpExchangeGeometry(**base), 256), InProcessFabric()
        ex = {r: FormhpExchangeV2(FabricTransport(fabric, r), geo, r, dtype=torch.bfloat16) for r in (0, 1)}
        self.host_map, self.map, self.round = tier_map(), tier_map(), 1
        self.host = FC.HostControl(ex[0], 256)
        self.host.attach_map(self.host_map)
        self.host.round_fn = lambda: self.round                                                # (the round the host launches next)
        self.lib = Lib(fmt) if fmt == "gguf" or plain else Exl3()
        codec = self.lib.codec()
        self.nb = int(codec.nbytes)
        monkeypatch.setattr(RAW, "make_codec", lambda *_a: codec)
        self.ing = RAW.V100RawIngest(self.lib, log=None)
        io = NS(ing=self.ing, stream=None, on_freed=None, form=None)
        for name in ("discard", "_freed"):
            setattr(io, name, getattr(A1.OneCatArenaIO, name).__get__(io))
        self.data = SC.PeerSwapData(NS(index=lambda *a: {}, bar=None, codec=NS()), None, MINE, SEAT, self.map, arena_io=io)
        self.pass_, self.said = OT.OneCatTierExperts(self.lib, decode_max_tokens=8), []
        self.ctl = FC.PeerControl(ex[1], self.map, 256, data=self.data)
        self.ctl.commit_hooks = OT.OneCatCommitHooks(self.data, self.pass_, self.map, MINE, log=self.said.append)
        self.board = LN.LaneBoard(np.zeros(LN.bytes_needed(4, 64) // 8, np.int64), 4, 64, create=True)
        ring = torch.from_numpy(np.concatenate([bytes_of(l, e, self.nb) for l in range(LAYERS) for e in range(EXPERTS)]))
        self.whole = lambda l, e: self.fields_of(l, torch.from_numpy(bytes_of(l, e, self.nb)))
        self.fields_of = lambda l, buf: buf.numpy() if isinstance(self.lib, Lib) else np.concatenate([t.reshape(-1).view(torch.uint8).numpy() for t in codec.record_from_payload(l, buf).values()])
        self.lane = BP._PEER[id(self.data)] = BP.V100PayloadLoader(self.ing, self.board, SEAT, ring, data=self.data)
        rt = self.rt = FW.FormhpPeerRuntime.__new__(FW.FormhpPeerRuntime)
        rt._cursor, rt.graph, rt.lanes, rt.cold, rt.control = NS(layers=LAYERS, next_layer=0, round=1, broken=None), None, None, None, self.ctl
        rt.idle_poll_s, rt.deadline_s, rt.rounds_served, rt.pf_relief_peer, rt.exchange = 2e-4, LONG, 0, None, NS(rank=1)
        self.ctl.round_fn = lambda: rt._cursor.round
        self.at_request, self.in_round, self.sums = lambda: None, lambda: None, []
        monkeypatch.setattr(FW, "_pf2b_detached_round", lambda _rt: None)
        monkeypatch.setattr(FW, "_peer_request_pending", lambda *a: (self.at_request(), True)[1])
        rt._serve_rest = self._compute
        self.looks, was = {True: 0, False: 0}, BP.at_boundary

        def at_boundary(data, due):
            got = was(data, due)
            self.looks[got] += 1
            return got

        monkeypatch.setattr(BP, "at_boundary", at_boundary)
        BP._start_poller(self.lane)

    def close(self):
        self.lib.half_way = lambda l, r: None
        self.lane._stop = True
        self.lane._poller.join(LONG)
        BP._PEER.pop(id(self.data), None)

    # -- the host
    def load(self, *loads):
        return self.board.post(SEAT, [(l, e, r, LN.RING_MARLIN, (l * EXPERTS + e) * self.nb, self.nb, 1) for l, e, r in loads])

    def status(self, seqs):
        return [self.board.status(SEAT, q)[0] for q in seqs]

    def record(self, *rows):
        cells = np.asarray(rows, np.int32).reshape(-1, 5)
        FC.apply_cells(self.host_map, cells)
        self.host.send(cells, FC.tier_map_digest(self.host_map))

    def homes(self):
        t, s = self.host_map.tier_of.numpy(), self.host_map.slot_of.numpy()
        return {(int(l), int(e)): int(s[l, e]) for l, e in zip(*np.nonzero(t == MINE))}

    # -- the card
    def _compute(self, _layers):
        """A round by the card's own tables: every row they name is read, all of it. -> it says who took part"""
        self.in_round()
        g, who = self.lib.g2l.numpy(), {}
        for l, e in zip(*np.nonzero(g >= 0)):
            l, e, r = int(l), int(e), int(g[l, e])
            assert int(self.pass_._id_table[l][r]) == e, f"row {r} of layer {l} has two names"
            assert np.array_equal(self.lib.row(l, r), self.whole(l, e)), f"layer {l} expert {e}: the round reads row {r} while somebody's bytes come into it"
            who[(l, e)] = r
        self.sums.append(who)
        return 1

    def one_round(self):
        """The card's next round, its request visible at the second look. -> who took part"""
        assert self.rt.serve_round(lambda: False) == 1
        self.rt._cursor.round += 1
        self.round = self.rt._cursor.round
        return self.sums[-1]


@pytest.fixture
def world(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    made = []

    def make(**k):
        made.append(World(monkeypatch, **k))
        return made[-1]

    yield make
    for w in made:
        w.close()


def until(what, s=LONG):
    end = time.monotonic() + s
    while not what():
        assert time.monotonic() < end, "it never came"
        time.sleep(1e-4)


class Gate:
    """The lane's copies stand half way: ``let(n)`` lets so many go on."""

    def __init__(self, w):
        self.at, self._go, w.lib.half_way = [], threading.Semaphore(0), self._stand

    def _stand(self, l, r):
        self.at.append((l, r))
        assert self._go.acquire(timeout=LONG)

    def let(self, n=1):
        self._go.release(n)


def beside(fn):
    """``fn`` on a thread of its own. -> (the thread, what it brings)"""
    got = []
    th = threading.Thread(target=lambda: got.append(fn()), daemon=True)
    th.start()
    return th, got


@pytest.mark.parametrize("fmt", FORMS)
def test_rounds_without_a_record_go_on_while_the_lane_is_in_the_middle_of_a_copy(world, fmt):
    w = world(fmt=fmt)
    gate, homes = Gate(w), w.homes()
    q = w.load((0, 20, 9), (0, 21, 10))
    until(lambda: gate.at == [(0, 9)])
    for _ in range(5):
        assert w.one_round() == homes
    assert w.looks[False] == 10 and w.status(q) == [LN.PENDING] * 2                             # (two looks a round, none has waited)
    gate.let(2)
    until(lambda: w.status(q) == [LN.DONE] * 2)
    assert w.one_round() == homes                                                               # two copies beside: no table names them


@pytest.mark.parametrize("fmt", FORMS)
def test_a_record_that_comes_between_the_look_and_the_round_is_taken_over_whole_before_it(world, fmt):
    """The first look finds nothing and goes on; the record arrives, and behind it the request of the round that counts on it."""
    w = world(fmt=fmt)
    q = w.load((1, 30, 9))
    until(lambda: w.status(q) == [LN.DONE])
    gate = Gate(w)
    w.load((2, 31, 9), (2, 32, 10))
    until(lambda: gate.at == [(2, 9)])
    said = []

    def record_then_request():
        if not said:
            said.append(dict(w.looks))
            w.record((1, 30, MINE, 9, -1), (1, 3, HOST, 60, -1), (2, 5, CPU, -1, 5))
            threading.Timer(0.05, gate.let).start()                                             # the copy the lane is at goes on, the one behind it does not

    w.at_request = record_then_request
    before, got = w.homes(), w.one_round()
    assert said == [{True: 0, False: 1}] and w.looks[True] == 1                                 # one look without the lock, one with it
    assert got == w.homes() == {k: r for k, r in {**before, (1, 30): 9}.items() if k not in {(1, 3), (2, 5)}}
    assert gate.at in ([(2, 9)], [(2, 9), (2, 10)])                                             # (the lane may be at the next one by now, not through with it)
    gate.let(8)


@pytest.mark.parametrize("fmt", FORMS)
def test_a_record_the_armed_graph_meets_is_turned_down_and_taken_over(world, fmt):
    """The round is launched ahead of its request: the kernel looks at the record's flag with the request in hand and declines."""
    w = world(fmt=fmt)
    q = w.load((1, 30, 9))
    until(lambda: w.status(q) == [LN.DONE])
    gate = Gate(w)
    w.load((2, 31, 9))
    until(lambda: gate.at == [(2, 9)])
    calls = []

    def prearmed(_stop):
        if not calls:
            w.record((1, 30, MINE, 9, -1), (1, 3, HOST, 60, -1))
            threading.Timer(0.05, gate.let).start()
        calls.append(w.ctl.pending())
        return "declined" if calls[-1] else w._compute(LAYERS)

    w.rt.graph, w.rt._lane_serve = NS(prearm_ok=True, serve_round_prearmed=prearmed), lambda fn, _stop: fn()
    assert w.one_round() == w.homes() and calls == [True] and w.homes()[(1, 30)] == 9


@pytest.mark.parametrize("fmt", FORMS)
def test_a_record_for_the_next_round_leaves_the_round_under_way_alone(world, fmt):
    w = world(fmt=fmt)
    q = w.load((1, 30, 9))
    until(lambda: w.status(q) == [LN.DONE])
    gate = Gate(w)
    w.load((2, 31, 9))
    until(lambda: gate.at == [(2, 9)])
    before = w.homes()

    def next_ones():
        w.round += 1                                                                            # (this round is out, the host names the next one)
        w.record((1, 30, MINE, 9, -1), (1, 3, HOST, 60, -1))
        w.in_round = lambda: None

    w.in_round = next_ones
    assert w.one_round() == before
    threading.Timer(0.05, gate.let).start()
    assert w.one_round() == w.homes() != before


@pytest.mark.parametrize("fmt", FORMS)
def test_a_record_waits_for_the_load_at_hand_and_not_for_those_behind_it(world, fmt):
    w = world(fmt=fmt)
    gate = Gate(w)
    q = w.load(*[(l, 20 + r, r) for l in range(2) for r in range(8, 12)])
    until(lambda: len(gate.at) == 1)
    w.record((3, 6, HOST, 60, -1))
    th, got = beside(w.one_round)
    time.sleep(0.1)
    assert th.is_alive() and len(gate.at) == 1                                                  # a record and a load do not run side by side
    gate.let(1)
    th.join(LONG)
    assert got == [w.homes()] and (3, 6) not in got[0] and w.status(q).count(LN.PENDING) >= 7
    gate.let(7)
    until(lambda: w.status(q) == [LN.DONE] * 8)
    assert [x[0] for x in gate.at] == [0] * 4 + [1] * 4 and not BP._AT_THE_LOCK                 # nobody was left out, everybody in his turn


@pytest.mark.parametrize("fmt", FORMS)
def test_the_way_before_waits_for_all_of_them(world, monkeypatch, fmt):
    monkeypatch.setenv(ENV, "0")
    w = world(fmt=fmt)
    gate = Gate(w)
    q = w.load((0, 20, 9), (0, 21, 10), (1, 22, 9))
    until(lambda: len(gate.at) == 1)
    th, got = beside(w.one_round)
    time.sleep(0.1)
    assert th.is_alive() and w.looks == {True: 0, False: 0}
    gate.let(2)
    until(lambda: len(gate.at) == 3)
    time.sleep(0.05)
    assert th.is_alive()
    gate.let(1)
    th.join(LONG)
    assert got == [w.homes()] and w.looks[False] == 0
    until(lambda: w.status(q) == [LN.DONE] * 3)


@pytest.mark.parametrize("fmt", FORMS)
def test_a_load_into_a_row_the_table_names_is_refused_and_half_an_expert_would_be_seen(world, fmt):
    """What the skipped lock relies on, and that a round here does see what must not happen."""
    w = world(fmt=fmt)
    q = w.load((0, 20, 2))
    until(lambda: w.status(q) == [LN.FAIL])
    assert w.one_round() == w.homes()
    gate = Gate(w)
    w.load((0, 20, 9))
    until(lambda: gate.at == [(0, 9)])
    w.lib.g2l[0, 20], w.pass_._id_table[0][9] = 9, 20
    with pytest.raises(AssertionError, match="layer 0 expert 20: the round reads row 9 while somebody's bytes come into it"):
        w.one_round()
    gate.let()


@pytest.mark.parametrize("fmt", FORMS)
def test_a_copy_no_table_names_makes_way_for_the_next_one(world, fmt):
    """An expert has come and waits for his record; the host drops him and orders somebody else into his row. The rounds beside that copy read neither of them, and the record finds the second one whole."""
    w = world(fmt=fmt)
    q = w.load((0, 20, 9))
    until(lambda: w.status(q) == [LN.DONE])
    assert w.one_round() == w.homes() and np.array_equal(w.lib.row(0, 9), w.whole(0, 20))
    gate, homes = Gate(w), w.homes()
    q = w.load((0, 21, 9))
    until(lambda: gate.at == [(0, 9)])
    assert w.one_round() == homes and w.one_round() == homes and w.status(q) == [LN.PENDING]
    gate.let()
    until(lambda: w.status(q) == [LN.DONE])
    assert np.array_equal(w.lib.row(0, 9), w.whole(0, 21)) and w.ing.local_of(0, 20) is None
    w.record((0, 21, MINE, 9, -1))
    assert w.one_round() == w.homes() and w.homes()[(0, 21)] == 9


@pytest.mark.parametrize("fmt, so", [("gguf", True), ("exl3", True), ("int4", False), ("nvfp4", False)])
def test_who_gives_way(fmt, so):
    """To load is to copy and nothing else: only there."""
    ing = RAW.V100RawIngest.__new__(RAW.V100RawIngest)
    ing.x, ing.dev = NS(fmt=fmt), None
    ld = BP.V100PayloadLoader(ing, LN.LaneBoard(np.zeros(LN.bytes_needed(4, 64) // 8, np.int64), 4, 64, create=True), SEAT, torch.zeros(8, dtype=torch.uint8))
    assert ld.gives_way is so and (ld.loader.gives_way is not None) is so


def test_a_card_with_two_forms_of_an_expert_waits_as_ever(monkeypatch):
    """Its loader reads the checkpoint beside the lane's bytes and says nothing of giving way: its boundary stands until the lock is free, a record or none."""
    monkeypatch.setenv(ENV, "1")
    data, asked = NS(), []
    monkeypatch.setitem(BP._PEER, id(data), BP.V100BufferLoader.__new__(BP.V100BufferLoader))
    with BP._PEER_LOCK:
        th, got = beside(lambda: BP.at_boundary(data, lambda: asked.append(1)))
        time.sleep(0.05)
        assert th.is_alive() and not asked
    th.join(LONG)
    assert got == [True]
    BP._PEER_LOCK.release()


def test_what_a_boundary_has_to_do():
    c = FC.PeerControl.__new__(FC.PeerControl)
    flagged = [False]
    c.pending = lambda: flagged[0]
    done = threading.Event()
    assert not c.due()
    c._inflight = (1, b"", NS(done=done))
    assert not c.due()
    done.set()
    assert c.due()
    c._inflight, flagged[0] = None, True
    assert c.due()
    flagged[0], c._ack_exc = False, RuntimeError("the early ack")
    assert c.due()


@pytest.mark.parametrize("seed, fmt", [(n, FORMS[n % 2]) for n in range(6)])
def test_rounds_records_and_loads_side_by_side_again_and_again(world, seed, fmt):
    """Loads all the time, each a moment in the middle; records in front of the look, between the look and the round, and during the round (for the next one). Every round reads whole rows and the table it counts on."""
    w, rng = world(fmt=fmt), np.random.default_rng(seed)
    w.lib.half_way = lambda l, r: time.sleep(float(np.random.default_rng().random()) * 1e-3)
    flying, ready, given, records = {}, [], set(), [0, 0, 0]

    def cells():
        """Who is loaded comes in; some of those who live here go. (Their rows are nobody's until the card has answered.)"""
        out = [(l, e, MINE, r, -1) for l, e, r in ready]
        ready.clear()
        homes = w.homes()
        for l in range(LAYERS):
            here = [(e, r) for (k, e), r in homes.items() if k == l]
            for i in rng.permutation(len(here))[:int(rng.integers(0, 3))] if len(here) > 4 else ():
                e, r = here[int(i)]
                out.append((l, e, *((HOST, 60, -1) if rng.random() < 0.5 else (CPU, -1, e))))
                given.add((l, r))
        return out

    def post():
        homes, loads = w.homes(), []
        busy = {(l, r) for (l, _e), r in homes.items()} | {(l, r) for l, _e, r in [*flying.values(), *ready]} | given
        on_the_way = {(l, e) for l, e, _r in [*flying.values(), *ready]}
        for l in range(LAYERS):
            free = [r for r in range(ROWS) if (l, r) not in busy]
            away = [e for e in range(EXPERTS) if (l, e) not in homes and (l, e) not in on_the_way and w.ing.local_of(l, e) is None]
            for r in rng.permutation(free)[:int(rng.integers(0, 3))].tolist():
                loads.append((l, away.pop(int(rng.integers(len(away)))), r))
        if loads and len(flying) + len(loads) < 40:
            flying.update(zip(w.load(*loads), loads))

    for n in range(250):
        for q in [q for q in flying if w.status([q]) != [LN.PENDING]]:
            assert w.status([q]) == [LN.DONE]
            ready.append(flying.pop(q))
        if w.host.acked():
            given.clear()
        post()
        when, w.at_request, w.in_round, sent = int(rng.integers(0, 4)), lambda: None, lambda: None, []

        def send():
            if not sent and w.host.acked():
                sent.append(1)
                c = cells()
                if c:
                    w.record(*c)
                    records[when] += 1

        def for_the_next():
            w.round += 1
            send()

        want = w.homes()
        if when == 0:
            send()
        elif when == 1:
            w.at_request = send
        elif when == 2:
            w.in_round = for_the_next
        got = w.one_round()
        assert got == (want if when == 2 else w.homes()), f"round {n}, a record {('in front of', 'between', 'during', 'nowhere near')[when]} it"
    assert min(records) >= 20 and w.looks[False] >= 20 and w.looks[True] >= 60 and not w.said, (records, w.looks, w.said)


@pytest.mark.parametrize("fmt, registered", [(f, r) for f in FORMS for r in (True, False)])
def test_a_registered_row_is_fetched_behind_the_call(world, monkeypatch, fmt, registered):
    """The lane holds its lock as long as a copy keeps it: out of registered RAM the card fetches the expert by itself, the event behind the copies answers. Where the driver has to stage it, it does so in the call."""
    from flliper.srt.layers.moe import formhp_ram_refill as RF

    w, copies, inside, copy = world(fmt=fmt, plain=True), [], [], torch.Tensor.copy_
    ram = torch.from_numpy(bytes_of(1, 40))
    w.lib.read_slot = lambda l, r: {"w13": torch.from_numpy(w.lib.mem[l, r, :HALF]), "w2": torch.from_numpy(w.lib.mem[l, r, HALF:])}
    w.lib.write_slot = lambda l, r, rec, where="": (inside.append((l, r)), [t.copy_(rec[f]) for f, t in w.lib.read_slot(l, r).items()])[0]
    monkeypatch.setattr(RF, "fields_of_ram", lambda like, _layer, gu, down: {"w13": gu, "w2": down})
    monkeypatch.setattr(BP, "down_of", lambda _share, _layer, _gu: ram[HALF:])
    monkeypatch.setattr(torch.cuda, "stream", lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", lambda: NS(record=lambda st: copies.append(st)))
    ld = BP.V100PayloadLoader(w.ing, w.board, SEAT, ram, stream="the loader's", data=w.data)
    ld.share = ld.ram.share = NS(pinned=registered, base_ptr=ram.data_ptr)
    ld.loader.cmd = NS(seq=1)
    monkeypatch.setattr(torch.Tensor, "copy_", lambda self, src, non_blocking=False: (copies.append(non_blocking), copy(self, src))[1])
    ld._land(1, 40, 9, ram[:HALF], LN.RING_RAM_IN)
    behind = registered
    assert copies == [behind, behind, "the loader's"] and inside == ([] if behind else [(1, 9)])
    assert np.array_equal(w.lib.mem[1, 9], bytes_of(1, 40)) and w.ing.local_of(1, 40) == 9 and int(w.ing.state[1][9]) == RAW.LANDED
