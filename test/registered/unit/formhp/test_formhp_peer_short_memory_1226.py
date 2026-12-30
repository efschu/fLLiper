# SPDX-License-Identifier: Apache-2.0
"""qwen-1226: the 3080s that stood under 400 MiB from the start on (94602ccf9b): what no post named has one, and a card that is short says so once and computes on.

  * the zero-copy steps in the decode graphs are booked at what they take: the plan holds every measured pair of starts, and a card that records none (a V100) books none and keeps its places;
  * what a card's graphs take beyond their posts goes into its book when it is measured;
  * under the line a card says so when it begins and once a minute, not in front of every round;
  * a card with a cold share publishes its free bytes at events, as one without does, not in front of every round of an answer.

(The width of a pass: test_formhp_qwen_peer_short_1223.)"""
from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_peer_graph as pg  # noqa: E402
from flliper.srt import formhp_peer_vram as pv  # noqa: E402
from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_qwen_v100_booking_1223 import _boot, _entries, _env  # noqa: E402,F401

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
MIB = 1 << 20
LADDER = "runtime: peer decode graph ladder"


@pytest.fixture(autouse=True)
def _switches(monkeypatch):
    for n in ("FLLIPER_FORMHP_ZC", "FLLIPER_FORMHP_ZC_PEERS", "FLLIPER_FORMHP_RESERVE_PIN"):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_PLAIN_ROUND", "0")      # (these starts recorded every round once; what the second recordings add: test_v100_plain_round_1226)


# -- the booking ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rows, without, with_steps", [(22, 238, 380), (45, 182, 330), (64, 120, 274)])
def test_the_two_posts_hold_the_graphs_of_every_measured_start(rows, without, with_steps):
    ladder, steps = fp.peer_ladder_graph_mib(64), fp.peer_ladder_zc_mib(64)
    assert ladder + steps >= with_steps and ladder >= without, rows
    assert ladder + steps - 380 < 8, "and no more than that: 130 MiB are an expert in every layer"


def test_a_card_that_records_no_steps_books_none(monkeypatch):
    now = _boot(peer_ladder_rungs=64)
    steps = fp.peer_ladder_zc_mib(64)
    for c in (1, 2):
        assert _entries(now, c)[fp.PEER_LADDER_ZC_ITEM] == pytest.approx(steps)
    for c in (3, 4):
        e = _entries(now, c)
        assert fp.PEER_LADDER_ZC_ITEM not in e and e[LADDER] == pytest.approx(256.0)
        assert sum(v for n, v in e.items() if n.startswith("runtime: ")) == pytest.approx(now.plan.card_terms[c]["runtime"] * 1024)
    monkeypatch.setenv("FLLIPER_FORMHP_RESERVE_PIN", "0")                                   # a start that records none at all
    old = _boot(peer_ladder_rungs=64)
    for c in (3, 4):
        assert now.plan.card_terms[c] == old.plan.card_terms[c] and now.plan.expert_layers[c] == old.plan.expert_layers[c]
    for c in (1, 2):
        assert (now.plan.card_terms[c]["runtime"] - old.plan.card_terms[c]["runtime"]) * 1024 == pytest.approx(steps)


class _Ledger:
    def __init__(self, **e):
        self.entries = {n: types.SimpleNamespace(mib=float(m)) for n, m in e.items()}
        self.said = []

    def book(self, name, mib, phase="serve", source=""):
        self.said.append((name, round(mib, 3), phase))


def test_what_the_graphs_take_beyond_their_posts_is_booked_when_it_is_measured():
    free0 = 15000 * MIB
    led = _Ledger(**{LADDER: 256, fp.PEER_LADDER_ZC_ITEM: 45, "experts": 17479})
    assert pg.book_ladder_rest(64, free0, free0 - 380 * MIB, led) == pytest.approx(79.0) and led.said == [(pg.LADDER_REST_ITEM, 79.0, "capture")]
    led = _Ledger(**{LADDER: 256, fp.PEER_LADDER_ZC_ITEM: 128})
    assert pg.book_ladder_rest(64, free0, free0 - 380 * MIB, led) == 0.0 and led.said == []
    led = _Ledger(**{LADDER: 256, fp.V100_RANK_DECODE_ITEM: 144})
    assert pg.book_ladder_rest(64, free0, free0 - 390 * MIB, led) == 0.0 and led.said == [], "a V100's own post counts"
    assert pg.book_ladder_rest(64, free0, None, led) == 0.0 == pg.book_ladder_rest(0, free0, 0, led) == pg.book_ladder_rest(64, free0, 0, _Ledger(experts=1))


def test_the_warning_reckons_with_both_posts(monkeypatch):
    free0 = 15000 * MIB
    assert pg.ladder_over_booking(64, free0, free0 - 380 * MIB, 4.0, 128.0) == ""
    said = pg.ladder_over_booking(64, free0, free0 - 380 * MIB, 4.0, 44.8)
    assert "hold 380 MiB, the plan booked 301 (4 a rung + 45 for the zero-copy steps): 79 MiB" in said, said
    monkeypatch.setattr(vl, "current", lambda: _Ledger(**{fp.PEER_LADDER_ZC_ITEM: 128}))
    assert pg._ladder_steps_mib(64) == 128.0
    monkeypatch.setattr(vl, "current", lambda: _Ledger(**{LADDER: 256}))
    assert pg._ladder_steps_mib(64) == 0.0, "this card's book has no such item"
    monkeypatch.setattr(vl, "current", lambda: None)
    assert pg._ladder_steps_mib(64) == fp.peer_ladder_zc_mib(64)


def test_graphs_that_lie_in_a_measured_post_are_booked(monkeypatch):
    """DeepSeek-V4.1's partner cards: 901 MiB of the capture were measured with the graphs in them. Eight graphs hold 64 MiB there in every start, and a card said that 32 of them have no post, by a price no plan of
    this model has used. (MUTANT: the price a rung, whatever the card's book has.)"""
    free0, post = 15000 * MIB, "runtime: peer capture (graphs, exchange region less the dispatch post)"
    from flliper.srt import formhp_construct as fc

    for items in (fc.DS41_PEER_RUNTIME_ITEMS_MIB, fc.ML5_POOL_PEER_RUNTIME_ITEMS_MIB):
        led = _Ledger(**{f"runtime: {n}": m for n, m, _phase in items}, experts=17479)
        monkeypatch.setattr(vl, "current", lambda led=led: led)
        assert pg.graphs_measured_post() == post
        line, over = pg.graph_pool_report(1, 0, 8, 8, free0, free0 - 64 * MIB, free0 - 64 * MIB, {8: 4 * MIB, **{r: 8 * MIB for r in range(1, 8)}}, free0 - 64 * MIB)
        assert over == "" == "".join(n for n, *_x in led.said) and "8 round graphs cost 64.0 MiB" in line and f"booked within '{post}'" in line and "seed" not in line, line
    led = _Ledger(**{LADDER: 32, "experts": 17479})          # (a model by the plan's price: said, and booked at once)
    monkeypatch.setattr(vl, "current", lambda: led)
    line, over = pg.graph_pool_report(1, 0, 8, 8, free0, None, free0 - 64 * MIB)
    assert "BOOKED TOO LITTLE: 8 decode graphs hold 64 MiB, the plan booked 32" in over and over.endswith("booked now: 32 MiB") and led.said == [(pg.LADDER_REST_ITEM, 32.0, "capture")]
    assert pg.graphs_measured_post() == "" and "against the booked seed 4 MiB per rung" in line
    monkeypatch.setattr(vl, "current", lambda: None)
    assert pg.graphs_measured_post() == ""


def test_what_torch_had_in_its_cache_is_not_taken_off_the_graphs(monkeypatch):
    """``torch.cuda.graph`` empties the cache in front of a recording. 340 MiB of a 3080 went back at the first one: "8 round graphs cost -276 MiB", and nobody saw what they take."""
    card = types.SimpleNamespace(free=2000 * MIB, cache=340 * MIB)

    def empty():
        card.free, card.cache = card.free + card.cache, 0

    monkeypatch.setattr(pg.torch.cuda, "synchronize", lambda *_a: None)
    monkeypatch.setattr(pg.torch.cuda, "empty_cache", empty)
    monkeypatch.setattr(pg.torch.cuda, "mem_get_info", lambda *_a: (card.free, 20480 * MIB))
    before = pg._free_without_cache("cuda")
    empty()                                                  # (the first recording begins)
    card.free -= 64 * MIB
    assert before - pg._device_free_bytes("cuda") == 64 * MIB and pg._free_without_cache("cpu") is None


# -- a card under the line --------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class _Card:
    class cuda:
        @staticmethod
        def mem_get_info(dev=None):
            return _Card.free * MIB, 20480 * MIB

        @staticmethod
        def memory_allocated(dev=None):
            return 823 * MIB

        @staticmethod
        def memory_reserved(dev=None):
            return 945 * MIB

        @staticmethod
        def empty_cache():
            _Card.emptied += 1


@pytest.fixture()
def card(monkeypatch):
    _Card.free, _Card.emptied = 334, 0
    share = types.SimpleNamespace(stats=np.zeros((3, PC.N_ST), dtype=np.float64), expert_bytes_max=1)
    pv.detach_peer(), pv.detach_host()
    monkeypatch.setitem(pv.MEM, "cuda", _Card.cuda)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 0)
    t = types.SimpleNamespace(now=1000.0)
    monkeypatch.setattr(pv, "_now", lambda: t.now)
    pv.attach_peer(share, 1, None)
    yield types.SimpleNamespace(share=share, t=t, row=share.stats[1])
    pv.detach_peer()


def test_it_is_said_when_it_begins_and_once_a_minute(card, caplog):
    said = lambda: [r.getMessage() for r in caplog.records if "NEAR-OOM" in r.getMessage()]  # noqa: E731
    with caplog.at_level(logging.WARNING, logger=pv.logger.name):
        for _ in range(300):
            pv.round_start(now=card.t.now)
            card.t.now += 0.1
    assert len(said()) == 1 and "free 334 MiB < 400" in said()[0], said()
    assert card.row[PC.ST_PV_LASTMIN] == 334.0 and pv._P["near"] == 300, "the board hears of every one"
    with caplog.at_level(logging.WARNING, logger=pv.logger.name):
        card.t.now += 31.0
        pv.round_start(now=card.t.now)
    assert len(said()) == 2 and "seen 301 times" in said()[1]


def test_another_start_says_it_anew(card, caplog):
    pv.round_start(now=card.t.now)
    pv.attach_peer(card.share, 1, None)
    with caplog.at_level(logging.WARNING, logger=pv.logger.name):
        pv.round_start(now=card.t.now)
    assert [r for r in caplog.records if "seen 1 times" in r.getMessage()]


def _cold(card):
    c = types.SimpleNamespace(_lane_join=lambda: None, _lanes0=0, cuda=True, lent=None, lent_mib=0, blobs=2, two_bufs=False, _last_round_t=0.0, card=1, share=card.share, _room_cap=lambda: 7, clock=types.SimpleNamespace(end=lambda: None, last_line="", tokens=0, experts=0),
                                 __dict__={}, _round_max=0, stats={"prefetch_hits": 0, "prefetch_stale": 0}, _stg_round=0, _stg_win=0, _stg_raw={}, update_ring=lambda: 0, _stream=None)
    c.publish_room = lambda: PC.PeerColdExecutor.publish_room(c)
    return c


def test_a_card_with_a_cold_share_publishes_at_events(card, monkeypatch):
    n = []
    real = pv.round_start
    monkeypatch.setattr(pv, "round_start", lambda *a: n.append(1) or real(*a))
    c = _cold(card)
    tick = lambda: PC.PeerColdExecutor.idle_tick(c)  # noqa: E731
    tick()
    assert len(n) == 1 and card.row[PC.ST_CAP] == 7.0, "the first round"
    for _ in range(100):
        tick()
    assert len(n) == 1, "rounds of an answer move nothing"
    PC.PeerColdExecutor.end_round(c, 48)                                                    # a prompt's pass has ended
    tick(), tick()
    assert len(n) == 2
    card.t.now += pv.PUB_MAX_AGE_S + 0.1
    tick(), tick()
    assert len(n) == 3, "and by age, or the host would call the figure stale"
    monkeypatch.setattr(cf, "saturating_model", lambda: True)
    tick(), tick()
    assert len(n) == 5, "the model that takes its cache back in front of every round goes on doing so"
