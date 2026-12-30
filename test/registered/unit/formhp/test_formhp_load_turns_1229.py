# SPDX-License-Identifier: Apache-2.0
"""FORMHP-LOAD-TURNS (formhp_copy_gate.Turns): the experts a partner card copies for the exchange go into its copy engine one behind the other, over two streams in turn, and what is small gets in between.

The card here keeps the engine's rule, by which a round of a V100 began up to 34 ms late (six starts of DeepSeek-V4.1): the engine takes copies in the order they come to it, whatever their stream, and a copy comes to it as
soon as nothing on its own stream has to be waited for. The loaders, their lane, the board and the V100's arena are the real ones, the bytes are real, and any stream can be held. CPU only."""
from __future__ import annotations

import collections
import contextlib
import logging
import os
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_capture_gate as CAP
from flliper.srt import formhp_devorder as DO
from flliper.srt import formhp_expert_format as EF
from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_bufswap_peer as BP
from flliper.srt.layers.moe import formhp_card_push as PUSH
from flliper.srt.layers.moe import formhp_card_station as ST
from flliper.srt.layers.moe import formhp_copy_gate as CG
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_peer_ram as RAM
from flliper.srt.layers.moe import formhp_swap_engine as SE
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

ROWS, EXPERTS, GU, DN = 24, 40, 72, 56
FIELDS = {"w13": ("gu", 0, 48), "su13": ("gu", 48, 16), "sv13": ("gu", 64, 8), "w2": ("down", 0, 32), "su2": ("down", 32, 8), "sv2": ("down", 40, 16)}
BYTES = GU + DN


class Card:
    """Streams and one copy engine. ``held``: streams the card does not come to for now."""

    def __init__(self, monkeypatch):
        self.streams, self.engine, self.held, self.ran, self.here, card = [], collections.deque(), set(), [], None, self
        real = torch.Tensor.copy_

        def copy_(dst, src, non_blocking=False):
            if card.here is None:
                return real(dst, src)
            if card.refuse is not None and card.refuse(card.here):
                raise RuntimeError("the driver takes no copy")
            card.put(card.here, ("copy", lambda: real(dst, src), dst.numel()))
            return dst

        class Event:
            def __init__(self, *a, **k):
                self.of = None

            def record(self, stream=None):
                self.of = card.put(stream if stream is not None else card.here, ["mark", False])

            def query(self):
                return self.of is None or self.of[1]

            def synchronize(self):
                card.run(until=self.query)

        @contextlib.contextmanager
        def on(stream):
            was, card.here = card.here, stream
            try:
                yield
            finally:
                card.here = was

        self.refuse = None
        monkeypatch.setattr(torch.Tensor, "copy_", copy_)
        monkeypatch.setattr(torch.cuda, "Event", Event)
        monkeypatch.setattr(torch.cuda, "stream", on)
        self.made = []
        monkeypatch.setattr(DO, "own_stream", lambda dev, **k: self.made.append(self.stream("second")) or self.made[-1])

    def stream(self, name):
        q = collections.deque()
        s = NS(name=name, q=q, cuda_stream=len(self.streams) + 1, device=torch.device("cpu"), synchronize=lambda: self.run(until=lambda: not q and not any(o[-1] is s for o in self.engine)))
        s.wait_event = lambda ev: self.put(s, ("wait", ev.of))
        self.streams.append(s)
        return s

    def put(self, stream, op):
        stream.q.append(op)
        self.flow()
        return op

    def flow(self):
        """What has to be waited for no more comes to the engine."""
        go = True
        while go:
            go = False
            for s in self.streams:
                while s.q and s.name not in self.held:
                    op = s.q[0]
                    if op[0] == "wait":
                        if op[1] is not None and not op[1][1]:
                            break
                    else:
                        self.engine.append((op, s))
                    s.q.popleft()
                    go = True

    def step(self):
        """The engine's next thing. False = it has nothing."""
        self.flow()
        if not self.engine:
            return False
        op, s = self.engine.popleft()
        if op[0] == "copy":
            op[1]()
            self.ran.append((s.name, op[2]))
        else:
            op[1] = True
        self.flow()
        return True

    def run(self, until=lambda: False):
        while not until() and self.step():
            pass
        assert until is None or until() or not self.engine, "the engine stands"

    def small(self, stream):
        """How many bytes of others the engine copies before it comes to a few that are ordered now."""
        done, n = [], len(self.ran)
        self.put(stream, ("copy", lambda: done.append(1), 0))
        self.run(until=lambda: bool(done))
        return sum(b for _s, b in self.ran[n:])


def bytes_of(e):
    return torch.from_numpy(np.random.default_rng(100 + e).integers(1, 200, BYTES, np.uint8))


class World:
    """One partner card of the DeepSeek's kind: a V100 (``V100PayloadLoader``) or a 3080 (``PeerBufferLoader``), and the experts in the host's RAM."""

    def __init__(self, monkeypatch, kind):
        self.card, self.kind, self.asked = Card(monkeypatch), kind, 0
        self.home, self.rounds = self.card.stream("lane"), self.card.stream("rounds")
        monkeypatch.setattr(EF, "current", lambda: NS(ops=NS(cpu_row_fields=lambda _layer: FIELDS), module_params=lambda: tuple((f, f) for f in FIELDS)))
        self.rows = {f: torch.zeros((ROWS, nb), dtype=torch.uint8) for f, (_p, _a, nb) in FIELDS.items()}
        self.flat = torch.cat([bytes_of(e) for e in range(EXPERTS)])
        at = np.arange(EXPERTS).reshape(1, EXPERTS) * BYTES
        self.share = NS(flat=self.flat, offs=np.stack([at, at + GU], 2), base_ptr=lambda: int(self.flat.data_ptr()), pinned=True, geometry_of=lambda _l: ((GU,), (DN,)))
        monkeypatch.setitem(PC.SHARE, "share", self.share)
        self.there = torch.zeros((EXPERTS, BYTES), dtype=torch.uint8)
        monkeypatch.setattr(BP, "card_paths", lambda _d: NS(push=self._push, pull=self._pull, station=None))
        self.board = LN.LaneBoard(np.zeros(LN.bytes_needed(1, 64) // 8, np.int64), 1, 64, create=True)
        if kind == "v100":
            ing = self.ing = RAW.V100RawIngest.__new__(RAW.V100RawIngest)
            ing.cap, ing.E, ing.dev, ing._fence, ing.log = {0: ROWS}, EXPERTS, torch.device("cuda:0"), {}, lambda _s: None
            ing.stats = {"release": 0, "check_fail": 0, "ingest": 0, "ingest_ms": []}
            ing.owner, ing.state = {0: np.full(ROWS, -1, np.int32)}, {0: np.full(ROWS, RAW.FREE, np.int8)}
            ing.x = NS(li={0: 0}, g2l=torch.full((1, EXPERTS), -1, dtype=torch.int32), experts={}, fmt="gguf", read_slot=lambda _l, s: self.row(s))
            ing._g2l_host = np.full((1, EXPERTS), -1, np.int32)
            data = self.data = NS(_shadow={}, _shadow_at={}, _shadow_invalidate=lambda items: None)
            self.ld = BP.V100PayloadLoader(ing, self.board, 0, torch.zeros(8, dtype=torch.uint8), stream=self.home, data=data)
        else:
            block = NS(**self.rows)
            data = self.data = NS(_shadow={}, _shadow_at={}, _shadow_invalidate=lambda items: None, _flip_ev=None, arenas=NS(blocks=[block]), mailbox=None)
            self.ld = BP.PeerBufferLoader(data, self.board, 0, torch.zeros(8, dtype=torch.uint8), stream=self.home)

    def row(self, s):
        return {f: t[int(s)] for f, t in self.rows.items()}

    def _pull(self, _seat, _layer, slot, fields):
        """Row ``slot`` of another card = expert ``slot``."""
        src, n = bytes_of(slot), 0
        for t in fields.values():
            t.copy_(src[n: n + t.numel()], non_blocking=True)
            n += t.numel()

    def _push(self, _seat, _layer, there, fields):
        n = 0
        for t in fields.values():
            self.there[there, n: n + t.numel()].copy_(t, non_blocking=True)
            n += t.numel()

    def order(self, *pairs, ring=LN.RING_RAM_IN):
        """Expert e into row r, for each pair."""
        off = (lambda e: e * BYTES) if ring == LN.RING_RAM_IN else (lambda e: (1 << 24) | e)
        n = GU if ring == LN.RING_RAM_IN else 0
        return self.board.post(0, [(0, e, r, ring, off(e), n, 1) for e, r in pairs])

    def said(self, seqs):
        return [self.board.status(0, s)[0] for s in seqs]

    def there_is(self, e, r):
        return torch.equal(torch.cat([t[r] for t in self.rows.values()]), bytes_of(e))


@pytest.fixture(params=["v100", "3080"])
def world(request, monkeypatch):
    monkeypatch.delenv(CG.TURNS_ENV, raising=False)
    return World(monkeypatch, request.param)


@pytest.mark.parametrize("ring", [LN.RING_RAM_IN, LN.RING_P2P_IN], ids=["out of the RAM", "off another card"])
def test_what_is_small_waits_for_one_expert_at_the_most(world, monkeypatch, ring):
    """MUTANT (all of them over the lane's stream): a round's first copies stand behind 20 experts."""
    w = world
    want = [(e, r) for e, r in zip(range(5, 25), range(20))]
    seqs = w.order(*want, ring=ring)
    w.ld.at_round()
    assert w.card.small(w.rounds) <= BYTES and w.card.small(w.rounds) <= BYTES
    w.card.run()
    w.ld.at_round()
    assert w.said(seqs) == [LN.DONE] * 20 and all(w.there_is(e, r) for e, r in want)
    assert [b for _s, b in w.card.ran].count(48) == 20 and len(w.card.made) == 1 and w.ld.turns.stats["turns"] == 10, "every second one, over one stream more"

    monkeypatch.setenv(CG.TURNS_ENV, "0")                        # (read at every expert: the switch of a running server)
    if w.kind == "v100":
        w = World(monkeypatch, "v100")
    seqs = w.order(*want, ring=ring)
    w.ld.at_round()
    assert w.card.small(w.rounds) >= 20 * BYTES
    w.ld.at_round()
    assert w.said(seqs) == [LN.DONE] * 20


@pytest.mark.parametrize("stands", ["second", "lane"])
def test_an_expert_is_there_when_his_last_byte_is_whatever_the_other_stream_says(world, stands):
    """One stream stands still, the other goes on as far as it may. Nobody whose bytes are not all there is answered for, and nobody behind him. MUTANT (his event on the lane's stream while his bytes go over the other
    one; the lane's stream does not wait for the other): an expert is answered DONE, the host switches to him, and a round computes with an empty row."""
    w, want = world, [(e, r) for e, r in zip(range(7, 13), range(6))]
    seqs = w.order(*want)
    w.card.held.add(stands)
    w.ld.at_round()
    for _ in range(40):
        w.card.step()
        w.ld.at_round()
        for (e, r), s in zip(want, w.said(seqs)):
            assert s == LN.PENDING or s == LN.DONE and w.there_is(e, r), "answered for, and his bytes are not there"
    n = {"second": 1, "lane": 0}[stands]
    assert w.said(seqs) == [LN.DONE] * n + [LN.PENDING] * (6 - n)
    w.card.held.clear()
    w.card.run()
    w.ld.at_round()
    assert w.said(seqs) == [LN.DONE] * 6 and all(w.there_is(e, r) for e, r in want)


def test_whoever_uses_the_lanes_stream_stands_behind_all_of_them(world):
    """As with one stream: the swaps' own copies, the arena's tables. MUTANT (nobody waits for the second stream): he reads a row that is not there yet."""
    w, seen = world, []
    for n in range(1, 6):
        w.order((10 + n, n))
        w.ld.at_round()
        with torch.cuda.stream(w.home):
            w.card.put(w.home, ("copy", lambda n=n: seen.append([w.there_is(10 + k, k) for k in range(1, n + 1)]), 0))
    w.card.run()
    assert seen == [[True] * n for n in range(1, 6)]
    assert [s for s, b in w.card.ran if b == 48] == ["lane", "second", "lane", "second", "lane"]


def test_nobody_takes_a_turn_while_nobody_is_under_way(world):
    w = world
    for n in range(4):
        w.order((20 + n, n))
        w.ld.at_round()
        w.card.run()
        w.ld.at_round()
    assert w.ld.turns.stats == {"experts": 4, "turns": 0} and not w.card.made and {s for s, _b in w.card.ran} == {"lane"}


def test_what_a_v100_sends_to_another_card_takes_its_turn_when_that_one_is_clear(monkeypatch):
    """It is ordered at one look of the lane and copied at another."""
    monkeypatch.delenv(CG.TURNS_ENV, raising=False)
    w, clear = World(monkeypatch, "v100"), {"now": 0}
    seqs = w.order((30, 0), (31, 1), (32, 2))
    w.ld.at_round(), w.card.run(), w.ld.at_round()
    assert w.said(seqs) == [LN.DONE] * 3
    monkeypatch.setattr(LN.LaneBoard, "noted", lambda *_a: clear["now"])
    outs = [w.board.post(0, [(0, 30 + k, k, LN.RING_P2P_OUT, PUSH.pack(1, 5 + k, 40 + k), 0, 1)])[0] for k in range(3)]
    w.ld.at_round()
    n = len(w.card.ran)
    clear["now"] = PUSH.CLEAR
    w.ld.at_round()
    assert w.card.small(w.rounds) <= BYTES
    w.card.run(), w.ld.at_round()
    assert w.said(outs) == [LN.DONE] * 3 and all(torch.equal(w.there[5 + k], bytes_of(30 + k)) for k in range(3))
    assert [s for s, b in w.card.ran[n:] if b == 48] == ["lane", "second", "lane"]


def test_who_goes_by_page_locked_memory_stays_on_the_lanes_stream_also_when_he_begins_later(world, monkeypatch):
    """(FLLIPER_FORMHP_PEER_RAM_LANE=1, RAM this process did not register.) Into the card: the swap engine gives a job to one of its threads by the stream it comes from. Out of it: there are four such rows, so two of six
    experts begin at a later look. MUTANT (each takes a turn): jobs of one lane go to two threads, and who waits begins on the stream his order had, where nobody stands behind him."""
    w, asked = world, []
    seqs = w.order(*[(e, e) for e in range(6)], ring=LN.RING_P2P_IN)
    w.ld.at_round(), w.card.run(), w.ld.at_round()
    assert w.said(seqs) == [LN.DONE] * 6
    monkeypatch.setenv(RAM.ENV, "1")
    monkeypatch.setattr(w.share, "pinned", False)
    monkeypatch.setattr(CAP, "pinned_empty", lambda size, dtype, what="": torch.zeros(size, dtype=dtype))
    monkeypatch.setattr(SE, "staged_ring", lambda *_a: True)
    monkeypatch.setattr(SE, "submit_async", lambda _d, _gu, _ops, _what, stream, staged: asked.append(stream) or len(asked))
    monkeypatch.setattr(SE, "async_done", lambda _h: True)
    monkeypatch.setattr(SE, "async_release", lambda _h: None)
    w.order((20, 10), ring=LN.RING_P2P_IN)                      # somebody is under way
    w.ld.at_round()
    n = len(w.card.ran)
    outs = [w.board.post(0, [(0, e, e, LN.RING_RAM_OUT, (30 + e) * BYTES, GU, 1)])[0] for e in range(6)]
    into = w.order((21, 11), (22, 12))
    w.ld.at_round()
    assert w.said(outs) == [LN.PENDING] * 6 and asked == [w.home.cuda_stream] * 2
    end = time.monotonic() + 30
    while LN.PENDING in w.said(outs + into) and time.monotonic() < end:
        w.card.run(), w.ld.at_round(), time.sleep(0.001)
    assert w.said(outs + into) == [LN.DONE] * 8 and {s for s, _b in w.card.ran[n:]} == {"lane"}
    assert all(torch.equal(w.flat[(30 + e) * BYTES: (31 + e) * BYTES], bytes_of(e)) for e in range(6))


@pytest.mark.parametrize("raw", [True, False], ids=["as he is", "in another form"])
def test_a_change_of_form_stays_on_the_lanes_stream(monkeypatch, raw):
    """A V100 that keeps a form of its own computes the others' in memory of torch's, which torch keeps by stream; the distributor has booked it once (``formhp_card_station.REFORM_MIB``). MUTANT (he takes his turn, at
    once or when the other card is through): 24 MiB a V100 that nobody has booked."""
    monkeypatch.delenv(CG.TURNS_ENV, raising=False)
    card, went = Card(monkeypatch), []
    monkeypatch.setattr(BP, "card_paths", lambda _d: NS(station=NS(ref=object())))
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 64) // 8, np.int64), 2, 64, create=True)
    ld = BP.V100BufferLoader(NS(dev="cpu", local_of=lambda _l, e: e, x=NS()), [], board, 0, torch.zeros(8, dtype=torch.uint8))
    ld.stream = card.stream("lane")

    def copies(*_a):
        went.append(ld.stream.name)
        card.put(ld.stream, ("copy", lambda: None, 8))
        return ld._mark()

    ld._lay, ld._pick_up, ld._pair_of = copies, copies, lambda *_a: None
    other, = board.post(1, [(0, 9, 9, LN.RING_MARLIN, 0, 8, 1)])
    def order(e, ring, as_is, behind=0):
        return board.post(0, [(0, e, e, ring, ST.pack(1, 0, 1, behind, as_is), 0, 1)])[0]

    seqs = [order(0, LN.RING_STATION_GIVE, True), order(1, LN.RING_STATION_GIVE, raw), order(2, LN.RING_STATION_TAKE, raw), order(3, LN.RING_STATION_TAKE, raw, behind=other)]
    ld.at_round()
    assert went == (["lane", "second", "lane"] if raw else ["lane"] * 3), "the fourth waits for the other card"
    board.answer(1, other, LN.DONE, 0)
    seqs.append(order(4, LN.RING_STATION_GIVE, True))
    ld.at_round()
    assert went[3:] == (["second", "lane"] if raw else ["lane", "second"])
    card.run(), ld.at_round()
    assert [board.status(0, s)[0] for s in seqs] == [LN.DONE] * 5


def test_only_copies_change_streams():
    """Whatever is computed on the card while he lands, or what gains nothing by it, goes as before."""
    ram = NS(takes=lambda src, _stream: src == "not registered")
    b3080 = NS(ram=ram, stream=1, data=NS(arenas=NS(blocks=[NS(gs13_f32=None), NS(gs2_f32=torch.zeros(4))])))
    assert not BP.stays(b3080, 0, None, LN.RING_MARLIN) and BP.stays(b3080, 1, None, LN.RING_MARLIN), "the exact scales beside a record are computed with"
    assert not BP.stays(b3080, 1, None, LN.RING_P2P_IN) and not BP.stays(b3080, 1, (1, 0, 1, 5, False), LN.RING_STATION_TAKE)
    v100 = NS(ram=ram, stream=1, data=None, ing=NS(rows_are_records=True, x=NS(_pending_numeric={3})))
    land = (LN.RING_MARLIN, LN.RING_RAM_IN, LN.RING_P2P_IN)
    assert not any(BP.stays(v100, 0, None, r) for r in land) and all(BP.stays(v100, 3, None, r) for r in land), "a layer's first expert: the kernels are tried on him"
    other = NS(ram=ram, stream=1, data=None, ing=NS(rows_are_records=False, x=NS()))
    assert [BP.stays(other, 0, None, r) for r in land] == [True, True, False], "a slot that is made out of the record on the card"
    for ld in (b3080, v100):
        assert BP.stays(ld, 0, None, LN.RING_MARLIN_RAW) and BP.stays(ld, 0, None, LN.RING_CKPT)
        assert BP.stays(ld, 0, "not registered", LN.RING_RAM_OUT) and not BP.stays(ld, 0, "registered", LN.RING_RAM_OUT)


def test_a_copy_that_breaks_off_on_the_second_stream(world):
    """Answered FAIL when what had begun of it is through, and not before; the ones behind it come as ever."""
    w, n = world, [0]
    seqs = w.order((1, 0), (2, 1), (3, 2))

    def refuse(stream):
        n[0] += stream.name == "second"
        return stream.name == "second" and n[0] == 4

    w.card.refuse = refuse
    was, w.home.synchronize = w.home.synchronize, lambda: pytest.fail("the wrong stream is waited for")
    w.ld.at_round()
    w.home.synchronize = was
    assert w.said(seqs)[1] == LN.FAIL and not w.card.made[0].q
    w.card.run(), w.ld.at_round()
    assert w.said(seqs) == [LN.DONE, LN.FAIL, LN.DONE] and w.there_is(1, 0) and w.there_is(3, 2)


@pytest.mark.parametrize("what", ["no stream", "no wait", "no event behind him"])
def test_what_the_driver_refuses_ends_the_turns_and_loses_nobody(world, monkeypatch, caplog, what):
    w, want = world, [(e, r) for e, r in zip(range(1, 7), range(6))]
    if what == "no stream":
        monkeypatch.setattr(DO, "own_stream", lambda dev, **k: 1 / 0)
    real = CG.Turns._mark
    if what == "no wait":
        monkeypatch.setattr(CG.Turns, "_mark", lambda self, st: (_ for _ in ()).throw(RuntimeError("no event")) if self.last is not None and st is w.home else real(self, st))
    if what == "no event behind him":
        monkeypatch.setattr(CG.Turns, "_mark", lambda self, st: (_ for _ in ()).throw(RuntimeError("no event")) if st is not w.home else real(self, st))
    seqs = w.order(*want)
    with caplog.at_level(logging.WARNING, logger=CG.logger.name):
        w.ld.at_round()
    w.card.run(), w.ld.at_round()
    assert w.said(seqs) == [LN.DONE] * 6 and all(w.there_is(e, r) for e, r in want)
    assert w.ld.turns.off and sum("OFF" in r.getMessage() for r in caplog.records) == 1
    assert [s for s, b in w.card.ran if b == 48].count("second") == int(what == "no event behind him")


def test_the_switch_can_be_turned_in_the_running_server():
    from flliper.srt import formhp_pf2b_switches as SW

    assert CG.TURNS_ENV in SW.NAMES and CG.turns_on()
