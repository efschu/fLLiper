# SPDX-License-Identifier: Apache-2.0
"""An expert leaves a V100 while his row is still being copied out of it.

An arena on demand-committed memory gives a row's pages back when its expert is released, behind the rounds that may still read it. The copies out of a row (into the RAM, into a landing area, to another card)
stand on the loader's stream, and the card makes them later: they are not among those rounds. The card would read an address without memory, and the server is gone.

The arena of the one-form formats (``V100RawIngest``), the payload loader, the lane and the page-locked rows are the real ones, over a card whose copies are made when the test says so, or when somebody waits
for them. The bytes are real."""

from __future__ import annotations

import contextlib
import os
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_capture_gate as CG
from flliper.srt import formhp_expert_format as EF
from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_bufswap_peer as BP
from flliper.srt.layers.moe import formhp_card_push as PUSH
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_peer_ram as RAM
from flliper.srt.layers.moe import formhp_ram_refill as RF
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

ROWS, EXPERTS, GU, DN, GONE = 6, 12, 72, 56, 0xEE
FIELDS = {"w13": ("gu", 0, 48), "su13": ("gu", 48, 16), "sv13": ("gu", 64, 8), "w2": ("down", 0, 32), "su2": ("down", 32, 8), "sv2": ("down", 40, 16)}
V = 4


class Card:
    """One stream's copies in their order. A copy reads its row when it is made, not when it is ordered."""

    def __init__(self, monkeypatch):
        self.queue, self.made, self.on, self.faults, self.gone, card = [], 0, False, [], set(), self
        real = torch.Tensor.copy_

        def copy_(dst, src, non_blocking=False):
            if not (non_blocking and card.on):
                return real(dst, src)

            def make():
                if int(src.data_ptr()) in card.gone:
                    card.faults.append("the card reads a row whose memory is gone")
                real(dst, src)
            card.queue.append(make)
            return dst

        class Event:
            def record(self, stream):
                self.at = len(card.queue) if stream is card.stream else 0

            def query(self):
                return card.made >= self.at

            def synchronize(self):
                card.run(self.at)

        @contextlib.contextmanager
        def on(stream):
            was, card.on = card.on, stream is card.stream
            yield
            card.on = was
        self.stream = NS(device=torch.device("cpu"), cuda_stream=0, wait_event=lambda ev: None, synchronize=lambda: self.run())
        monkeypatch.setattr(torch.Tensor, "copy_", copy_)
        monkeypatch.setattr(torch.cuda, "Event", Event)
        monkeypatch.setattr(torch.cuda, "stream", on)

    def run(self, to=None):
        while self.made < (len(self.queue) if to is None else to):
            self.queue[self.made]()
            self.made += 1


@pytest.fixture(params=["0", "1"], ids=["the driver's buffer", "the lane"])
def world(request, monkeypatch):
    """A V100 with six experts of layer 0 in an arena whose memory goes with them, and what they may be copied to."""
    card, rounds = Card(monkeypatch), NS(wait_event=lambda ev: None)
    monkeypatch.setenv(RAM.ENV, request.param)                                                # (all five ways out of a row, with the page-locked one and with the driver's own buffer, which is the default)
    monkeypatch.setattr(EF, "current", lambda: NS(ops=NS(cpu_row_fields=lambda _layer: FIELDS)))
    monkeypatch.setattr(CG, "pinned_empty", lambda size, dtype, what="": torch.zeros(size, dtype=dtype))
    rng = torch.Generator().manual_seed(4)
    rows = {f: torch.randint(0, 200, (ROWS, nb), dtype=torch.uint8, generator=rng) for f, (_p, _a, nb) in FIELDS.items()}
    back = []

    def release_slots(_l, slots, fence):
        if fence is not None:
            fence.synchronize()
        for s in slots:                                        # the driver has the pages: whoever reads here faults
            back.append(int(s))
            for t in rows.values():
                t[s] = GONE
                card.gone.add(int(t[s].data_ptr()))
    ing = RAW.V100RawIngest.__new__(RAW.V100RawIngest)
    ing.cap, ing.E, ing.dev, ing._fence, ing.log = {0: ROWS}, EXPERTS, torch.device("cuda:0"), {}, lambda _s: None
    ing.stats = {"release": 0, "check_fail": 0, "ingest": 0, "ingest_ms": []}
    ing.owner, ing.state = {0: np.arange(ROWS, dtype=np.int32)}, {0: np.full(ROWS, RAW.LIVE, np.int8)}
    ing.x = NS(li={0: 0}, g2l=torch.arange(EXPERTS, dtype=torch.int32)[None], experts={}, read_slot=lambda _l, s: {f: t[s] for f, t in rows.items()},
               release_slots=release_slots, release_slot=lambda l, s: release_slots(l, [s], None))
    ing._g2l_host = np.arange(EXPERTS, dtype=np.int32)[None].copy()

    flat = torch.zeros(EXPERTS * (GU + DN), dtype=torch.uint8)
    at = np.arange(EXPERTS).reshape(1, EXPERTS) * (GU + DN)
    share = NS(flat=flat, offs=np.stack([at, at + GU], 2), base_ptr=lambda: int(flat.data_ptr()), pinned=False, geometry_of=lambda _l: ((GU,), (DN,)))
    monkeypatch.setitem(PC.SHARE, "share", share)
    there = torch.zeros((EXPERTS, GU + DN), dtype=torch.uint8)                 # a place of a landing area, or a row of another card

    def put(k, fields):
        n = 0
        for t in fields.values():
            there[k, n: n + t.numel()].copy_(t, non_blocking=True)
            n += t.numel()
    paths = NS(push=lambda _seat, _l, k, fields: put(k, fields), station=NS(put=lambda _seat, _l, k, fields: put(k, fields), ref=None))
    monkeypatch.setattr(BP, "card_paths", lambda _data: paths)
    monkeypatch.setattr(BP, "card_sources", lambda: torch.zeros(8, dtype=torch.uint8))
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(1, 64) // 8, np.int64), 1, 64, create=True)
    ld = BP.V100PayloadLoader(ing, board, 0, torch.zeros(8, dtype=torch.uint8), stream=card.stream, data=NS(_shadow={}, _shadow_at={}))
    cpu = [NS(gu=flat[a: a + GU], down=flat[a + GU: a + GU + DN]) for a in at[0]]
    drv = NS(seat_of_tier={V: 0}, _bufswap=NS(board=board), _row_backed=lambda _l, _r: True, store=NS(cpu={0: cpu}))
    clear = NS(noted=lambda *_a: 0, said=lambda *_a: LN.PENDING)

    def out(way, e, k):
        """Expert ``e`` of row ``e`` goes to place ``k``: ordered, on the card's stream unless somebody makes him wait. -> the lane's event."""
        ld.loader.cmd = NS(seq=100 + e)
        if way.startswith("the RAM"):
            share.pinned = "registered" in way
            RF.CardOut(drv)(0, e, V, e, k, cpu[k])
            ld.at_round()
            return ld.loader.inflight[-1][1]
        if way == "a landing place":
            return ld._land(0, e, e, there[k], LN.RING_LANDING)
        if way == "a station":
            return ld._land(0, e, e, (0, k, 0, 0, True), LN.RING_STATION_GIVE)
        got = ld._land(0, e, e, (1, k, 7), LN.RING_P2P_OUT)
        got.board = clear
        got.query()
        return got
    w = NS(card=card, ing=ing, ld=ld, rounds=rounds, back=back, out=out, clear=clear, there=there, cpu=cpu, rows=rows, whole=lambda e: torch.cat([t[e] for t in rows.values()]).clone())
    clear.noted = lambda *_a: PUSH.CLEAR
    return w


def _over(w, *evs):
    """The card makes what stands on its stream, and the thread that carries a page-locked row into the RAM comes to its end."""
    while not all([ev.query() for ev in evs]):
        w.card.run()
        for fut in [ev.fut for ev in evs if getattr(ev, "fut", None) is not None]:
            fut.exception(60)


WAYS = ["the RAM", "the RAM, registered", "a landing place", "a station", "another card"]


def _come(w, way, k):
    return torch.cat([w.cpu[k].gu, w.cpu[k].down]) if way.startswith("the RAM") else w.there[k]


@pytest.mark.parametrize("many", [False, True], ids=["one", "with others"])
@pytest.mark.parametrize("way", WAYS)
def test_his_rows_memory_stays_until_the_card_has_read_it(world, way, many):
    w, want = world, world.whole(2)
    ev = w.out(way, 2, 9)
    assert not ev.query() and w.card.queue and not w.card.made, "the copy is ordered, and the card has not come to it"
    if many:
        w.ing.release_many(0, [4, 2, 1], stream=w.rounds)
        assert w.back == [4, 2, 1]
    else:
        w.ing.release(0, 2, stream=w.rounds)
        assert w.back == [2]
    _over(w, ev)
    assert not w.card.faults
    assert torch.equal(_come(w, way, 9), want), "what arrived is not the expert"
    assert w.ing.local_of(0, 2) is None and not w.ing._reads


@pytest.mark.parametrize("way", WAYS)
def test_who_releases_another_row_waits_for_nobody(world, way):
    w = world
    w.out(way, 2, 9)
    w.ing.release(0, 3, stream=w.rounds)
    w.ing.release_many(0, [4, 5], stream=w.rounds)
    assert w.back == [3, 4, 5] and not w.card.made and list(w.ing._reads) == [(0, 2)]


def test_who_left_before_the_other_card_was_clear_is_not_read_any_more(world):
    """His row's memory went with him, and nothing was on its way: the lane answers FAIL, by name, and the card reads nothing."""
    w = world
    w.clear.noted = lambda *_a: 0
    ev = w.out("another card", 2, 9)
    assert not ev.query() and not w.card.queue
    w.ing.release(0, 2, stream=w.rounds)
    w.clear.noted = lambda *_a: PUSH.CLEAR
    assert ev.query() and "expert 2 left slot 2 of this card" in ev.why and not w.card.queue and w.back == [2]


@pytest.mark.parametrize("world", ["1"], indirect=True, ids=["the lane"])
def test_the_line_for_a_page_locked_row(world):
    """More experts than there are such rows: the ones in the line are read when it is their turn, and are waited for from then on only."""
    w = world
    want = {e: w.whole(e) for e in range(ROWS)}
    evs = [w.out("the RAM", e, 6 + e) for e in range(ROWS)]
    assert len(w.ld.ram._line) == ROWS - RAM.OUT_ROWS and sorted(w.ing._reads) == [(0, e) for e in range(RAM.OUT_ROWS)]
    w.ing.release(0, 1, stream=w.rounds)                           # under way: waited for
    w.ing.release(0, ROWS - 1, stream=w.rounds)                    # in the line: his copy is never made
    _over(w, *evs)
    assert not w.card.faults and [bool(ev.why) for ev in evs] == [e == ROWS - 1 for e in range(ROWS)]
    assert all(torch.equal(_come(w, "the RAM", 6 + e), want[e]) for e in range(ROWS - 1)) and not bool(_come(w, "the RAM", 5 + ROWS).any())
