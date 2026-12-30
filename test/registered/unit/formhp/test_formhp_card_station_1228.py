# SPDX-License-Identifier: Apache-2.0
"""v100-direkt-qwen-1228: a V100 with a form of its own (Qwen, NVFP4 in 1Cat's order) and everybody else (Marlin) change experts card to card, by way of the V100s' landing areas (formhp_card_station) and with
the form changed on the V100 (formhp_card_reform). CPU: five stand-in cards with real experts in their memory, the real loaders, lane board, ingest, plan of the 5090's engine and exchange."""
import ctypes as C
import functools
import logging
import os
import sys
import threading
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import test_formhp_card_alike_1228 as TA                    # the 5090's and the 3080s' rows
import test_formhp_card_direct_1228 as TD                   # the cards' memory, pins, cuIpc and ranks as threads
import test_formhp_card_reform_1228 as TR                   # the experts, in both forms
import test_formhp_v100_land_block_1116 as T16
import test_formhp_xchg_batch_five_1223 as T5               # the exchange over five cards, a RUN's tick a round
import torch

from flliper.srt import formhp_lend_rows as LR
from flliper.srt import formhp_pf2b_epreg as EPR
from flliper.srt import formhp_plan as FP
from flliper.srt import formhp_vram_ledger as VL
from flliper.srt.expfmt import entry as EN
from flliper.srt.layers.moe import formhp_ahead_copies as AC
from flliper.srt.layers.moe import formhp_arena_1cat as G
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_bufswap_peer as BP
from flliper.srt.layers.moe import formhp_card_direct as CD
from flliper.srt.layers.moe import formhp_card_paths as CP
from flliper.srt.layers.moe import formhp_card_reform as RF
from flliper.srt.layers.moe import formhp_card_station as ST
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.srt.layers.moe import formhp_swap_engine as se
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

CPU, E, L, N = TR.CPU, TR.E, TR.L, TR.N                      # layers, rows a layer and card (the last one is free)
marlin, onecat = TR.marlin, TR.onecat
_five = T5._world                                            # (the fixture of the five-card exchange)
REAL = {k: getattr(se, k) for k in ("submit_moves_async", "async_done", "async_wait", "async_info", "async_release", "async_call_back")}      # (the engine's own, before any stand-in takes their places)


# ------------------------------------------------------------------------------------------------------------------------------------------------- five cards
def home(rank, j, l=0):
    """The expert in row ``j`` of a card (the last row of every layer is free)."""
    return 20 * rank + 3 * j + l


class Cards(TA.Cards):
    """The five of them after their start, the V100s (ranks 3 and 4) with their experts in 1Cat's form."""

    def __init__(self, mp, *, fail=None, trip=lambda r: None, free=(), places=4):
        """``places``: of a landing area (None = as many as a start gives it)."""
        TD.MEM.clear()
        if places is not None:
            mp.setenv(ST.ENV_PLACES, str(places))
        self.libs = {r: TR.Lib({l: [home(r, j, l) for j in range(N - 1)] for l in range(L)}) for r in (3, 4)}
        self.ings = {r: TR.filled(lib) for r, lib in self.libs.items()}
        mp.setattr(EPR, "CudaDriver", TD._Barlink)
        mp.setattr(EPR, "PinDriver", lambda: TD._Pin(TD.BDF[self.w.tls.r], tuple(TD.BDF.values())))
        mp.setattr(EPR, "bar1_pin", lambda fd, p, k, bdf, ioctl=None: {"handle": p, "bar1_offset": p - TD.MEM[bdf][0]})
        mp.setattr(EPR, "bar1_unpin", lambda fd, h, ioctl=None: None)
        mp.setattr(CD, "Block", functools.partial(CD.Block, view=TD._at))
        for way in ("to_marlin", "to_onecat"):
            mp.setattr(RF.Reform, way, lambda ref, *a, was=getattr(RF.Reform, way): trip(self.w.tls.r) or was(ref, *a))
        mp.setattr(TD._Barlink, "map", lambda drv, *a, was=TD._Barlink.map: trip(self.w.tls.r) or was(drv, *a))
        super().__init__(mp, lambda r, l, j: TA._some(r, l, j) if (r, l, j) in free else marlin(l, home(r, j, l))[0], members=(3, 4), fail=fail, trip=trip, more=lambda r: {"lib": self.libs.get(r)})

    def row(self, rank, l, j):
        """What lies in a row, in that card's own form."""
        return self.libs[rank].row(l, j) if rank > 2 else super().row(rank, l, j)

    def holds(self, rank, l, j, e):
        got, want = self.row(rank, l, j), onecat(l, e) if rank > 2 else marlin(l, e)[0]
        return RF.differ({f: t.reshape(-1) for f, t in got.items()}, {f: t.reshape(-1) for f, t in want.items()})


quiet = TA.quiet
PAIRS = [(a, b) for a in range(-1, 4) for b in range(-1, 4) if a != b]


def test_every_pair_of_cards_has_a_way_and_nobody_maps_a_whole_arena(monkeypatch, caplog, quiet):
    """RED before: "not opened (the expert rows differ from card to card) -- partner cards swap over RAM"."""
    mapped, was = [], TD._Barlink.map
    monkeypatch.setattr(TD._Barlink, "map", lambda self, bdf, off, k: mapped.append(k) or was(self, bdf, off, k))
    with caplog.at_level(logging.INFO):
        c = Cards(monkeypatch, places=None)
    p = c.paths[0]
    assert CP.over_ram(p, 4) == {} and all(p.way(a, b) for a, b in PAIRS)
    assert {(a, b) for a, b in PAIRS if p.way(a, b)[0] == "nvidia"} == {(2, 3), (3, 2)} and set(p.gbps) == {(-1, 0), (-1, 1), (0, 1), (1, 0)}
    assert set(p.station.gbps) == {(a, b) for a, b in PAIRS if {a, b} & {2, 3}} and all(set(q.station.gbps) == set(p.station.gbps) and not q.station.why for q in c.paths)
    assert mapped == [22 << 20] * 6, "the 5090 and the 3080s map 22 MiB of each V100"
    said = [r.getMessage() for r in caplog.records]
    assert any("none over the host's RAM" in m for m in said) and not any("over RAM" in m for m in said) and not any(r.levelno >= logging.ERROR for r in caplog.records)
    line = next(m for m in said if ST.MARK in m and "seat 2 ON" in m)
    assert "8 places of 2.64 MiB, 22 MiB in one piece" in line and "an expert changes into the others' form in" in line and "the 5090, seat 0, seat 1, seat 3" in line, line
    # the check has moved copies alone: everybody lies where he lay
    assert all(c.holds(r, l, j, home(r, j, l)) == "" for r in range(5) for l in range(L) for j in range(N - 1))


def test_what_is_booked_is_what_is_allocated(monkeypatch):
    nv, ex = EN.entry_named("nvfp4"), EN.entry_named("exl3")
    assert (ST.places(nv), ST.places(ex)) == (8, 4)
    monkeypatch.setattr(FP, "expert_layer_bytes", lambda *a: 2764804)
    pl = ST.Places({l: {"w13": 1638400, "w2": 819200, "s13": 204800, "s2": 102400, "gs13": 2, "gs2": 2} for l in range(48)}, 8, 5)
    assert pl.stride == 2764928 and CD._up(pl.size) == 22 << 20 == ST.area_bytes(8, 2764804) and ST.post_mib() == 22 + ST.REFORM_MIB == 46
    assert FP.v100_member_posts_mib("v100a", 64)[FP.V100_STATION_ITEM] == 46.0 and VL._TERM_PHASE[FP.V100_STATION_ITEM] == "capture"
    big = {"w13": 7372800, "w2": 3686400, "su13": 8192, "sv13": 8192, "su2": 8192, "sv2": 8192}
    assert CD._up(ST.Places({0: big}, 4, 5).size) == ST.area_bytes(4, sum(big.values())) == 44 << 20
    with monkeypatch.context() as mp:                        # DeepSeek-V4.1, the 422B: nobody changes a form there
        mp.setattr(ST.sd, "_fmt", lambda: ex), mp.setattr(FP, "expert_layer_bytes", lambda *a: sum(big.values()))
        assert ST.post_mib() == FP.v100_station_mib() == 44 and FP.v100_member_posts_mib("v100a", 64)[FP.V100_STATION_ITEM] == 44.0
    for v, want in (("0", 0), ("1", 46)):                    # switched off: no landing area, nothing booked
        monkeypatch.setenv(CD.ENV, v)
        assert ST.post_mib() == want and (FP.V100_STATION_ITEM in FP.v100_member_posts_mib("v100a", 64)) == bool(want)
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_SIDE_MIB", "v100:338")
    assert FP.v100_member_posts_mib("v100a", 64) == {FP.PEER_SIDE_MEASURED_ITEM: 338.0, FP.V100_STATION_ITEM: 46.0}
    from flliper.srt.layers.moe import formhp_v100_experts as FX

    a, b = (FX.vram_plan({0: [1, 2]}, station_bytes=x) for x in (0, 12 << 20))
    assert b["total"] - a["total"] == b["outside"] - a["outside"] == b["station"] == 12 << 20


def test_a_pair_whose_bytes_do_not_arrive_does_not_stand_and_says_why(monkeypatch, caplog, quiet):
    """What the first 3080 writes into the second V100's area is lost: that direction alone is left out, by name."""
    hit = lambda r, d, s, k: r == 1 and k > 1 << 20 and TD.BDF[4] in TD.MEM and 0 <= d - TD.MEM[TD.BDF[4]][0] < 12 << 20  # noqa: E731
    with caplog.at_level(logging.INFO):
        c = Cards(monkeypatch, fail=hit)
    assert set(CP.over_ram(c.paths[0], 4)) == {(3, 0)} and "another check sum" in c.paths[0].reason(3, 0)
    err = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(err) == 1 and "V100 (seat 3) <- 3080 (seat 0) goes over the host's RAM: RuntimeError: layer 0 row 0 arrived with another check sum" in err[0], err


def test_a_free_row_of_another_card_proves_nothing_against_the_v100s_form(monkeypatch, quiet):
    """The check takes a card's first two rows. A layer with one expert on that card has nobody in the second: what is left there are no scales, and it does not come back out of the other form."""
    c = Cards(monkeypatch, free={(1, 0, 1), (0, 0, 1)})
    assert CP.over_ram(c.paths[0], 4) == {}


def test_a_v100_that_does_not_prove_its_form_has_no_way_and_says_why(monkeypatch, caplog, quiet):
    prove = RF.prove
    monkeypatch.setattr(RF, "prove", lambda ref, lib, *a: "layer 0 expert 60 out of this card's form: w13: 5 bytes other than the checkpoint's" if lib.experts[0][0] == home(3, 0) else prove(ref, lib, *a))
    with caplog.at_level(logging.INFO):
        c = Cards(monkeypatch)
    p = c.paths[0]
    assert set(CP.over_ram(p, 4)) == {(a, b) for a, b in PAIRS if 2 in (a, b)} and all("w13: 5 bytes" in p.reason(a, b) for a, b in CP.over_ram(p, 4))
    assert all(p.way(a, b) for a, b in PAIRS if 2 not in (a, b))


def test_whoever_fails_wherever_in_the_start_nobody_waits_for_him(monkeypatch, quiet):
    monkeypatch.setattr(ST, "CHECK_EXPERTS", 1), monkeypatch.setattr(CP, "CHECK_EXPERTS", 1)
    TA.whoever_fails(monkeypatch, lambda mp, trip: Cards(mp, trip=trip), 5, parts=(0.3, 0.9))


# ------------------------------------------------------------------------------------------------------------------------------------------------- an expert on his way
def _host(c):
    def v100(board):
        return [BP.V100BufferLoader(c.ings[r], [], board, r - 1, torch.zeros(8, dtype=torch.uint8), data=NS(_shadow={}, _shadow_at={}, seat=r - 1, mailbox=NS(bar=c.lanes[r]))) for r in (3, 4)]

    return TA.host(c, v100=v100)


@pytest.fixture
def _cards(monkeypatch, quiet):
    eng = TA.Engine(monkeypatch)
    c = Cards(monkeypatch)
    with T16._streams():
        yield c, eng, _host(c)


def _go(bx, loaders, to, source, l=1, j=1, row=N - 1, e=None):
    """The expert in row ``j`` of ``source`` (ranks) into the free row of ``to``."""
    return TA.launch(bx, (home(source, j, l) if e is None else e, source, j, to, row), l=l)


_rounds, _ram, _polled, SEAT = TA.rounds, TA.ram, TA.polled, TA.SEAT


def test_an_expert_goes_from_every_card_to_every_other_with_his_own_bytes(_cards):
    c, _eng, (bx, loaders) = _cards
    l, j = 1, 1
    for to, source in [(a, b) for a in range(5) for b in range(5) if a != b]:
        e, went = home(source, j, l), BX.STATS.get("station_moves", 0)
        assert _go(bx, loaders, to, source, l, j) is not None, (to, source)
        took = _rounds(bx, loaders)
        assert took is not None and c.holds(to, l, N - 1, e) == "" and c.holds(source, l, j, e) == "", (to, source, c.holds(to, l, N - 1, e))
        assert took == (2 if source == 0 and to in (1, 2) else 1), "MUTANT (the second part waits until the host has seen the first): between the 5090 and a V100 two rounds (a 3080 books what the 5090 has written)"
        assert all(c.paths[0].station.pool.free(s) == 4 for s in (2, 3)) and not _ram(), "no place is held, nothing went over the RAM"
        assert BX.STATS.get("station_moves", 0) - went == int(bool({to, source} & {3, 4})), (to, source)
        if to > 0:
            d = loaders[to - 1].data
            assert d._shadow == {(l, e): N - 1}, "the card has booked him: the switch flips without a byte"
            d._shadow.clear(), d._shadow_at.clear()
        if to > 2:
            c.ings[to].owner[l][N - 1], c.ings[to].state[l][N - 1] = -1, G.FREE
        for t in c.row(to, l, N - 1).values():
            t.zero_()
        bx.flights = []


def test_between_the_launch_and_the_next_boundary_the_host_does_nothing(monkeypatch, quiet):
    """The 5090's real engine (its CPU build, with its threads): an expert each way between it and a V100 has arrived before the host looks for the first time. MUTANT (the second part waits for the host's look, as it was): a
    round of 14 to 28 ms later each (Qwen, 28.12.2026)."""
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    monkeypatch.setattr(TA.Engine, "now", None)
    for k, fn in REAL.items():
        monkeypatch.setattr(se, k, fn)
    se.reset_for_tests()
    se.prepare(["cpu"], wait=True)
    try:
        c = Cards(monkeypatch)
        with T16._streams():
            bx, loaders = _host(c)
            for l, seat in ((0, 4), (1, 3)):
                up, down = home(seat, 0, l), home(0, 0, l)
                assert TA.launch(bx, (up, seat, 0, 0, N - 1), (down, 0, 0, seat, N - 1), l=l) is not None
            asked = [0]
            monkeypatch.setattr(se, "async_done", lambda h: asked.__setitem__(0, asked[0] + 1) or REAL["async_done"](h))
            bx._p2p_flush()
            t0 = time.monotonic()
            there = lambda: all(c.holds(0, l, N - 1, home(s, 0, l)) == "" and c.holds(s, l, N - 1, home(0, 0, l)) == "" for l, s in ((0, 4), (1, 3)))  # noqa: E731
            while not there() and time.monotonic() - t0 < 20.0:
                [ld.at_round() for ld in loaders]
                time.sleep(0.0005)
            [ld.at_round() for _ in range(3) for ld in loaders]
            assert there() and asked[0] == 0, "nobody has asked the engine"
            assert len(bx.collect()) == 2 and all(c.paths[0].station.pool.free(s) == 4 for s in (2, 3)) and BX.STATS["xchg_p2p_bytes"] > 4 * 2 << 20 and not _ram()
    finally:
        se.reset_for_tests()


def test_who_has_been_in_his_row_since_before_the_rounds_under_way():
    """MUTANTS: everybody (a row the K/V has given back is named in the table before the copy that fills it is through: he is read half); the row alone, not since when; somebody who has gone and come back counts as
    one who has stayed."""
    s, through = ST.Settled(), set()
    tabs = NS(tier_of=np.full((2, 4), 1), slot_of=np.tile(np.arange(4), (2, 1)), gen=7)

    def look():
        n = s.n + 1
        s.look(tabs, lambda: NS(query=lambda: n in through))
        return s.n

    def move(l, e, tier, row):
        tabs.tier_of[l, e], tabs.slot_of[l, e], tabs.gen = tier, row, tabs.gen + 1

    tabs.tier_of[0, 1] = 0
    assert not s.long(tabs, 0, 1, 1) and look() == 1 and not s.long(tabs, 0, 1, 1), "what the card had been given by then is still under way"
    through.add(1)
    assert s.long(tabs, 0, 1, 1) and not s.long(tabs, 0, 1, 3) and not s.long(tabs, 0, 2, 2)
    move(1, 3, 0, 3)
    assert look() == look() == 2 and s.long(tabs, 0, 1, 1) and not s.long(tabs, 1, 3, 3)
    move(1, 2, 0, 0)
    look()
    through.add(3)
    assert not s.long(tabs, 1, 2, 0) and not s.long(tabs, 1, 3, 3), "one after the other"
    through.add(2)
    assert s.long(tabs, 1, 3, 3) and s.long(tabs, 1, 2, 0) and s.long(tabs, 0, 1, 1)
    move(0, 1, 1, 0), move(0, 1, 0, 1)
    look()
    assert not s.long(tabs, 0, 1, 1) and not s.long(tabs, 1, 3, 3), "two changes since the last look"
    through.add(4)
    assert s.long(tabs, 0, 1, 1) and s.long(tabs, 1, 3, 3)
    s.forget()
    assert not s.long(tabs, 0, 1, 1) and look() == 1 and s.long(tabs, 0, 1, 1)


def test_somebody_who_has_gone_and_come_back_since_the_last_look_has_not_stayed():
    """RED before: he was asked for by what the last look had seen alone. One change may lie between it and the question (the switch of this very boundary), and nobody comes back by one."""
    tabs, over = NS(tier_of=np.zeros((1, 3), int), slot_of=np.arange(3).reshape(1, 3), gen=5), [True]
    bx = object.__new__(BX.BufSwapHost)
    bx.drv, bx._mark = NS(executor=NS(tables=tabs), mailbox=NS(bar=NS(paths=NS(station=NS())))), lambda: NS(query=lambda now=over[0]: now)
    long = bx._long_at_home
    bx._rows_look()
    assert all(long(0, e, e) for e in range(3))
    tabs.tier_of[0, 0], tabs.gen = 1, 6
    assert long(0, 1, 1), "one change: whoever is in his row has stayed there"
    tabs.tier_of[0, 0], tabs.gen = 0, 7                       # (back in the same row, his bytes on their way)
    assert not long(0, 0, 0) and not long(0, 1, 1), "two: nobody knows"
    over[0] = False
    bx._rows_look()
    assert not long(0, 0, 0), "and he begins anew"
    bx.drv.executor.tables = NS(tier_of=tabs.tier_of, slot_of=tabs.slot_of)
    over[0] = True
    bx._rows_look()
    assert not long(0, 1, 1), "tables that do not count their changes"


def test_he_is_copied_into_the_landing_area_beside_the_rounds_and_everything_else_behind_them(_cards):
    c, eng, (bx, loaders) = _cards
    e, marks = home(0, 1, 1), [False]
    bx.drv.executor.tables = NS(tier_of=np.full((L, E), 9), slot_of=np.full((L, E), -1), cpu_row=np.full((L, E), -1), gen=0)
    bx.drv.executor.tables.tier_of[1, e], bx.drv.executor.tables.slot_of[1, e] = 0, 1
    bx._mark = lambda: NS(query=lambda: marks[0])

    def go(to, source, **kw):
        assert _go(bx, loaders, to, source, **kw) is not None and _rounds(bx, loaders)
        bx.flights = []
        for t in c.row(to, 1, N - 1).values():
            t.zero_()
        if to > 2:
            c.ings[to].owner[1][N - 1], c.ings[to].state[1][N - 1] = -1, G.FREE
            loaders[to - 1].data._shadow.clear(), loaders[to - 1].data._shadow_at.clear()
        return eng.beside[-1]

    assert go(3, 0) is False, "nobody has looked yet"
    bx._rows_look()
    assert go(3, 0) is False, "he has just moved in"
    marks[0] = True
    assert go(3, 0) is True and go(4, 0) is True and BX.STATS["station_beside"] == 2
    assert go(0, 4) is False and go(1, 0) is False, "MUTANT (out of a V100 as well): a row of the 5090 is written while a round reads it"
    bx.pf2b_hold = "an episode"
    bx._rows_look()
    del bx.pf2b_hold
    assert go(3, 0) is False, "somebody else had the rows"
    bx._rows_look()
    assert go(3, 0) is True
    bx.hold_for_pf2b(True, "a prompt through all cards"), bx.hold_for_pf2b(False)
    assert go(3, 0) is False, "MUTANT (only a boundary under the hold says so): such a prompt comes and goes without one"
    bx._rows_look()
    bx.drv.executor.tables = NS(tier_of=None)
    bx._rows_look()
    assert go(3, 0) is False and BX.STATS["rows_look_errors"] == 1, "where nobody knows it is as it was"


def test_no_place_free_waits_and_never_goes_over_the_ram(_cards):
    c, _eng, (bx, loaders) = _cards
    pool = c.paths[0].station.pool
    pool.held[2] = [NS(ended=lambda: False)] * 4
    assert _go(bx, loaders, 3, 0) is None and bx._launch_miss == "place" and BX.STATS["station_waits"] == 1 and not bx.flights
    pool.held[2][1] = NS(ended=lambda: True)
    assert _go(bx, loaders, 3, 0) is not None and _rounds(bx, loaders) and c.holds(3, 1, N - 1, home(0, 1, 1)) == ""


@pytest.mark.parametrize("sent", (True, False))
@pytest.mark.parametrize("others", (0, 3))
def test_a_wide_piece_gets_the_place_of_an_expert_who_is_on_his_way_to_the_5090(_cards, monkeypatch, others, sent):
    """Nobody looks for him while the piece waits, no scan comes. RED before, when the end of a scan had to send his copy out of the place: he kept it for the whole piece (others = 0), or the piece waited ten seconds and
    did not begin (others = 3: the rest of the places belongs to somebody who does not come to his end). ``sent``: also where the scan that has begun him has not sent it yet."""
    from flliper.srt import formhp_pd_home as H

    c, _eng, (bx, loaders) = _cards
    l, pool, stuck = 1, c.paths[0].station.pool, NS(ended=lambda: False)
    [pool.hold(2, lambda k: stuck) for _ in range(others)]
    assert _go(bx, loaders, 0, 3, l) is not None and pool.free(2) == 3 - others
    if sent:
        bx._p2p_flush()                                       # the scan that has begun him is over, and the next one comes behind the piece
    monkeypatch.setattr(H, "SEND_S", 1.0), monkeypatch.setattr(H, "ALL_S", 0.3, raising=False)
    monkeypatch.setattr(H, "time", NS(monotonic=time.monotonic, sleep=lambda s: [ld.at_round() for ld in loaders]))              # (the cards look at their lanes meanwhile)
    area = H.Area(c.paths[0].station, 2)
    area.begin([object()])
    assert len(area.places) == 4 - others and pool.free(2) == 0 and c.holds(0, l, N - 1, home(3, 1, l)) == ""
    area.begin(())
    assert pool.free(2) == 4 - others and len(bx.collect()) == 1, "the exchange has its places again, and he has arrived for it as well"


def test_a_pair_of_the_5090_and_a_v100_takes_two_places_and_both_arrive(_cards):
    c, _eng, (bx, loaders) = _cards
    l, up, down = 0, home(4, 0), home(0, 0)
    f = TA.launch(bx, (up, 4, 0, 0, N - 1), (down, 0, 0, 4, N - 1), l=l)
    assert c.paths[0].station.pool.free(3) == 2 and (f.p2p_up, f.p2p_down) == (1, 1) and f.rows == [(0, l, N - 1), (5, l, N - 1)]
    assert _rounds(bx, loaders) and c.holds(0, l, N - 1, up) == "" and c.holds(4, l, N - 1, down) == "" and c.paths[0].station.pool.free(3) == 4


def test_somebody_else_in_the_place_is_not_landed(_cards):
    """The rounded globals of what lies there are not his: the V100 says no. MUTANT (the word is not asked): the row holds another expert under his name."""
    c, eng, (bx, loaders) = _cards
    st = c.paths[3].station
    assert _go(bx, loaders, 3, 0) is not None
    bx._p2p_flush()
    eng.look()                                                # the 5090's copy is through, and TAKE may begin
    other = marlin(1, home(0, 0, 1))[0]
    for f, t in ST.typed(st.fields(1, 0)).items():
        t.copy_(other[f].view(t.shape))
    _polled(loaders, 3)
    assert bx.collect() == [] and not bx.flights and loaders[2].loader.stats["fail"] == 1 and not loaders[2].data._shadow and BX.STATS["failed_groups"] == 1


def test_a_card_that_fails_thrice_rests_by_name_and_is_tried_again(_cards, caplog):
    c, _eng, (bx, loaders) = _cards
    with caplog.at_level(logging.WARNING):
        for i in range(3):
            assert _go(bx, loaders, 1, 3, e=400) is not None   # the V100 holds nobody of that name: it lays nothing down, and the 3080 takes nothing up
            assert _rounds(bx, loaders, 3) is None and not bx.flights and c.paths[0].station.pool.free(2) == 4
    said = [r.getMessage() for r in caplog.records]
    assert any("lies in slot None of this card" in m for m in said) and any("seat 2 did not bring it" in m for m in said)
    assert sum("WAY OFF: seat 0 takes from seat 2 by way of a landing area, 3 experts in a row did not arrive" in m for m in said) == 1
    assert not c.paths[0].station.ok(0, 2) and c.paths[0].station.ok(2, 0) and c.paths[0].way(0, 2) is None and "rests" in c.paths[0].reason(0, 2)
    with caplog.at_level(logging.ERROR):
        bx._over_ram(4, 1, SEAT), bx._over_ram(4, 1, SEAT)
    assert sum("over_ram_seat2>seat0: an expert goes over the host's RAM" in r.getMessage() for r in caplog.records) == 1 and BX.STATS.pop("over_ram_seat2>seat0") == 2
    bx._ways_off = {k: (0.0, off) for k, (_at, off) in bx._ways_off.items()}                          # (its rest is over)
    with caplog.at_level(logging.WARNING):
        assert _go(bx, loaders, 1, 3) is not None and _rounds(bx, loaders) and c.holds(1, 1, N - 1, home(3, 1, 1)) == ""
    assert any("WAY GOOD: seat 0 takes from seat 2" in r.getMessage() for r in caplog.records) and not bx._way_bads and not bx._way_rests


def test_an_expert_with_two_scales_goes_over_the_rings_and_the_way_stands(_cards, caplog):
    """The checkpoint has a global scale for his gate rows and another one for his up rows; Marlin has one for both. MUTANTS: he counts against the way (after three times nobody goes there any more); the V100 lays him down
    all the same (the 5090 computes his up rows with the gate's scale)."""
    c, _eng, (bx, loaders) = _cards
    asked = []
    ring = NS(ready_or_prefetch=lambda keys: asked.extend(keys))
    bx.rings, bx.dst_refused, bx.ring_wait = {LN.RING_MARLIN: ring, LN.RING_ONECAT: ring}, lambda t: None, True
    for to, source, l in ((3, 0, 1), (1, 3, 0), (0, 4, 0)):    # onto a V100, out of one to a 3080, out of one to the 5090
        e = home(source, 1, l)
        c.ings[3 if 3 in (to, source) else 4]._exact_layer(l)[e] = float("nan")
        with caplog.at_level(logging.WARNING):
            assert _go(bx, loaders, to, source, l, 1) is not None and _rounds(bx, loaders, 3) is None and not bx.flights
        assert (l, e) in bx._own_form and not bx.__dict__.get("_way_bads") and bx.straight(*({0: 0, 1: 1, 3: 4, 4: 5}[x] for x in (source, to)), SEAT, c.paths[0].lanes)
        assert _go(bx, loaders, to, source, l, 1) is None and bx._launch_miss == "ring" and asked.pop() == (l, e)
    assert _go(bx, loaders, 3, 0, 0, 0) is not None and _rounds(bx, loaders) and c.holds(3, 0, N - 1, home(0, 0, 0)) == "", "everybody else goes as before"
    assert _go(bx, loaders, 4, 3, 0, 1) is not None and _rounds(bx, loaders) and c.holds(4, 0, N - 1, home(3, 1, 0)) == "", "and he from one V100 to the other: nothing changes the form"
    assert sum("he goes over the host's RAM where the form changes" in r.getMessage() for r in caplog.records) == 3
    assert BX.STATS["station_own_form"] == 3 and not BX.STATS.get("station_failed"), "he is not counted as a way that failed"


def test_a_group_keeps_its_rows_until_its_other_part_is_through(_cards):
    """The V100's expert does not come (it holds nobody of that name), the 5090's is on his way into the V100. MUTANT (the group leaves at once): his row is given to somebody else while he lands."""
    c, eng, (bx, loaders) = _cards
    l = 0
    f = TA.launch(bx, (400, 3, 0, 0, N - 1), (home(0, 0), 0, 0, 3, N - 1), l=l)
    bx._p2p_flush()
    eng.asleep = True                                         # the 5090's engine is at something else: TAKE stands behind its copy
    _polled(loaders, 3)                                       # GIVE is refused
    assert bx.collect() == [] and bx.flights == [f] and f.loads[0].event.failed and not f.loads[1].event.over, "the first part has failed, the second is on its way"
    assert (5 - 1, l, N - 1) in [(t, l_, r) for (t, l_), rs in bx.reserved().items() for r in rs] and c.paths[0].station.pool.free(2) == 3, "his row and his place stay his"
    eng.asleep = False
    _polled(loaders, 3)
    assert bx.collect() == [] and not bx.flights and c.paths[0].station.pool.free(2) == 4 and BX.STATS["station_failed"] == BX.STATS["failed_groups"] == 1
    assert set(bx._way_bads) == {(BX.AREAS, (-1, 2))}, "MUTANT (the whole group counts): the way down rests for nothing"


def test_a_group_between_two_partner_cards_stays_until_the_other_one_has_answered(_cards):
    """The V100 has nobody of that name for the 3080; the 3080's own expert is to be laid down later, and the V100 waits for him. MUTANT (the group leaves with the first FAIL): the V100's row is somebody else's by the
    time he is written into it."""
    c, _eng, (bx, loaders) = _cards
    l = 1
    f = TA.launch(bx, (400, 3, 0, 1, N - 1), (home(1, 0, l), 1, 0, 3, N - 1), l=l)
    [loaders[2].at_round() for _ in range(3)]                 # the V100's lane alone: GIVE is refused, TAKE stands behind the 3080's GIVE
    assert bx.collect() == [] and bx.flights == [f] and c.paths[0].station.pool.free(2) == 2 and f.rows[1] in [(t, l_, r) for (t, l_), rs in bx.reserved().items() for r in rs]
    [ld.at_round() for _ in range(3) for ld in loaders]
    assert bx.collect() == [] and not bx.flights and c.paths[0].station.pool.free(2) == 4 and BX.STATS["failed_groups"] == 1


def test_a_job_the_5090_does_not_take_is_one_failure(_cards, caplog):
    c, eng, (bx, loaders) = _cards
    eng.take = False
    with caplog.at_level(logging.WARNING):
        for j in range(2):
            assert _go(bx, loaders, 3, 0, 0, j, row=N - 1) is not None and _go(bx, loaders, 4, 0, 1, j) is not None
        bx._p2p_flush()
        assert bx.collect() == [] and len(bx.flights) == 4, "the V100s stand behind the copies until they hear that there are none"
        _polled(loaders, 2)
        assert bx.collect() == [] and not bx.flights and BX.STATS["failed_groups"] == 4 and bx._way_bads == {(BX.AREAS, (2, -1)): 1, (BX.AREAS, (3, -1)): 1}
    assert any("copies to the landing area of seat 2 not taken" in r.getMessage() for r in caplog.records)
    eng.take = True
    assert _go(bx, loaders, 3, 0) is not None and _rounds(bx, loaders) and c.holds(3, 1, N - 1, home(0, 1, 1)) == "", "the way is as good as before"


@pytest.mark.parametrize("to, source", [(3, 0), (0, 3), (1, 3), (3, 1), (4, 3)])
def test_a_card_that_is_late_has_not_failed(_cards, monkeypatch, to, source):
    """Two minutes late, in every direction: he arrives, and nothing speaks against the way. RED before for all but the 5090's part: after five seconds he was given up, and after three of them the pair's experts went over the
    host's RAM for a minute."""
    c, eng, (bx, loaders) = _cards
    ahead, now = [0.0], time.monotonic
    monkeypatch.setattr(ST.time, "monotonic", lambda: now() + ahead[0])
    f = _go(bx, loaders, to, source)
    bx._p2p_flush()
    eng.asleep = source == 0
    others = [ld for ld in loaders if ld is not loaders[source - 1] or source == 0]
    [ld.at_round() for _ in range(2) for ld in others]         # (the card that has him does nothing yet)
    ahead[0] = 120.0
    [ld.at_round() for _ in range(2) for ld in others]
    assert bx.collect() == [] and bx.flights == [f] and (to != 0 or eng.wait_s >= 600.0), "he is waited for"
    waits = [ev for ld in others for _c, ev in ld.loader.inflight]
    assert to == 0 or len(waits) == 1 and not waits[0].why and not waits[0].soon(), "MUTANT (always at once): the lane's thread asks 5 000 times a second for as long as the pass takes"
    eng.asleep = False
    _polled(loaders, 3)
    assert bx.collect() == [f] and c.holds(to, 1, N - 1, home(source, 1, 1)) == "" and not bx.__dict__.get("_way_bads") and not BX.STATS.get("station_failed")


def test_a_card_that_never_comes_is_given_up_by_name(_cards, monkeypatch, caplog):
    c, eng, (bx, loaders) = _cards
    monkeypatch.setattr(ST, "WAIT_S", 0.0)
    f = _go(bx, loaders, 4, 1)                                 # (the 3080 does not look at its lane)
    loaders[3].at_round(), time.sleep(0.002)
    with caplog.at_level(logging.WARNING):
        loaders[3].at_round()
    assert bx.board.status(3, f.loads[1].seq)[0] == LN.FAIL and any("seat 0 has not brought it after 0 s" in r.getMessage() for r in caplog.records)


def test_the_memory_of_a_row_does_not_go_before_it_is_read(_cards):
    """A V100's memory comes and goes with its experts (formhp_arena_vmm). MUTANT (the copy out of the row is nobody's business): the memory goes while the card still reads it, Xid 31."""
    c, _eng, (bx, loaders) = _cards
    ld, order = loaders[2], []
    ev = NS(query=lambda: False, synchronize=lambda: order.append("read"))
    ld._mark = lambda: ev
    assert _go(bx, loaders, 1, 3, 1, 0) is not None
    ld.at_round()
    ld.ing.x.release_slot = lambda l, j: order.append(("gone", l, j))
    ev_was, torch.cuda.Event = torch.cuda.Event, lambda: NS(record=lambda *_a: None, synchronize=lambda: order.append("rounds"), query=lambda: True)
    try:
        ld.ing.release(1, home(3, 0, 1))
        assert "read" in order and order[-1] == ("gone", 1, 0)
        order.clear()
        ld.ing.release(0, home(3, 0, 0))
        assert "read" not in order, "the other layers wait for nothing"
    finally:
        torch.cuda.Event = ev_was
        del ld.ing.x.release_slot


def test_an_answer_nobody_has_kept_is_an_answer():
    """MUTANT (status alone): the place of a command whose line has been used again is held for ever."""
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(1, 4) // 8, np.int64), 1, 4, create=True)
    seq = board.post(0, [(0, 0, 0, 0, 0, 0, 0)])[0]
    held = ST.Commands(board, [(0, seq)])
    assert ST.pending(board, 0, seq) and not held.ended()
    board.answer(0, seq, LN.DONE)
    for _ in range(5):
        q = board.post(0, [(0, 0, 0, 0, 0, 0, 0)])[0]
        board.answer(0, q, LN.DONE)
    board._archive.clear()
    assert board.status(0, seq)[0] == LN.UNKNOWN and not ST.pending(board, 0, seq) and held.ended()


@pytest.mark.parametrize("to, source", [(0, 3), (3, 0)])
def test_nobody_has_kept_what_the_v100_said_and_the_row_is_free_when_both_parts_are_through(_cards, monkeypatch, to, source):
    """Out of a V100: it has laid him into the landing area, and its answer is thrown away while the 5090 still copies him into its row. Into one: the 5090's part is through, the V100 has not answered yet. In both the
    row and the place stay his until the other part is through, too. Then the group goes: he does not count as arrived, and the way has nothing on its account. MUTANTS: what is not known counts as arrived; as a
    failure of the way (three of them, and the pair's experts go over the host's RAM); as the end of the 5090's copy, too."""
    c, eng, (bx, loaders) = _cards
    monkeypatch.setattr(LN.LaneBoard, "ARCHIVE_MAX", 1)
    monkeypatch.setattr(se, "async_done", lambda h: None if eng.asleep else eng.done(h))
    f = _go(bx, loaders, to, source)
    bx._p2p_flush()
    trip, his = f.loads[0].event, lambda: (f.rows[0] in [(t, l_, r) for (t, l_), rs in bx.reserved().items() for r in rs], c.paths[0].station.pool.free(2))
    eng.asleep = to == 0

    def answered_and_forgotten():
        [loaders[2].at_round() for _ in range(3)]
        assert bx.board.status(2, trip.seq)[0] == LN.DONE
        for _ in range(bx.board.cap + bx.board.ARCHIVE_MAX + 1):
            bx.board.answer(2, bx.board.post(2, [(0, 0, 0, LN.RING_P2P_BOOK, 0, 0, 0)])[0], LN.DONE)
        assert bx.board.status(2, trip.seq)[0] == LN.UNKNOWN

    if to == 0:
        answered_and_forgotten()
    eng.look()
    for _ in range(3):
        assert bx.collect() == [] and bx.flights == [f] and not trip.over and his() == (True, 3)
    if to == 0:
        eng.asleep = False
        eng.look()
    else:
        answered_and_forgotten()
    assert bx.collect() == [] and not bx.flights and his() == (False, 4)
    assert trip.over and trip.failed and trip.lost and not trip.bad and trip.why == "what seat 2 answered is not kept"
    assert BX.STATS["failed_groups"] == BX.STATS["answers_lost"] == 1 and not BX.STATS.get("station_failed") and not BX.STATS.get("xchg_p2p_failed_groups") and not bx.__dict__.get("_way_bads")


def test_with_one_form_the_v100_lays_and_takes_the_bytes_as_they_are():
    """EXL3 (DeepSeek, the 422B): the 5090's exchange with a V100 whose arena it does not map."""
    rows = {(l, j): {"w13": torch.randint(0, 99, (3, 5), dtype=torch.int16), "su": torch.randn(7, dtype=torch.float16)} for l in range(2) for j in range(3)}
    was = {k: {f: t.clone() for f, t in v.items()} for k, v in rows.items()}
    owner, landed = {(0, 7): 1, (1, 9): 0}, []

    def land_from(l, e, put, *, slot, stream=None):
        put(rows[(l, slot)])
        landed.append((l, e, slot))

    geo = {l: {"w13": 30, "su": 14} for l in range(2)}
    st = ST.Station(ST.Places(geo, 2, 5), True, lambda d, s, k: C.memmove(d, s, k), {})
    st.own = torch.zeros(st.geo.size, dtype=torch.uint8)
    st.base[2] = int(st.own.data_ptr())
    ing = NS(x=NS(read_slot=lambda l, j: rows[(l, j)]), local_of=lambda l, e: owner.get((l, e)), land_from=land_from)
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(3, 8) // 8, np.int64), 3, 8, create=True)
    data = NS(_shadow={}, _shadow_at={}, seat=2, mailbox=NS(bar=NS(paths=NS(station=st))))
    ld = BP.V100PayloadLoader(ing, board, 2, torch.zeros(8, dtype=torch.uint8), data=data)
    give, bad = board.post(2, [(0, 7, 1, LN.RING_STATION_GIVE, ST.pack(2, 1), 0, 1), (1, 9, 2, LN.RING_STATION_GIVE, ST.pack(2, 0), 0, 1)])
    ld.at_round(), ld.at_round()
    assert board.status(2, give)[0] == LN.DONE and board.status(2, bad)[0] == LN.FAIL, "expert 9 lies in row 0, not in 2"
    assert all(torch.equal(t, was[(0, 1)][f].reshape(-1).view(torch.uint8)) for f, t in st.fields(0, 1).items())
    take = board.post(2, [(1, 7, 2, LN.RING_STATION_TAKE, ST.pack(2, 1), 0, 2)])[0]
    ld.at_round(), ld.at_round()
    assert board.status(2, take)[0] == LN.DONE and landed == [(1, 7, 2)] and data._shadow == {(1, 7): 2}
    assert all(torch.equal(t, was[(0, 1)][f]) for f, t in rows[(1, 2)].items()) and all(torch.equal(t, was[(0, 0)][f]) for f, t in rows[(0, 0)].items())


def _at_every_step(monkeypatch, classes, ask):
    """Whenever something is written into an object of these classes, another thread asks, and is through before the next word is written."""
    def also(self, k, v):
        object.__setattr__(self, k, v)
        if threading.get_ident() == here:
            t = threading.Thread(target=ask)
            t.start(), t.join(10)
            assert not t.is_alive(), f"it waits behind {type(self).__name__}.{k}"

    here = threading.get_ident()
    for c in classes:
        monkeypatch.setattr(c, "__setattr__", also)


@pytest.mark.parametrize("who", ["the V100, into it", "the V100, out of it", "the 5090, into it", "the 5090, out of it"])
def test_another_thread_never_hears_that_a_landing_that_failed_has_arrived(_cards, monkeypatch, who):
    """Whoever wants a place in the landing area asks the same question as the exchange. RED before (``over`` first, ``failed`` behind it): between the two words he hears yes, and so would the exchange: somebody else's bytes
    become an expert's home."""
    c, eng, (bx, loaders) = _cards
    down = "into" in who
    f = _go(bx, loaders, *((3, 0) if down else (0, 3)), e=400 if who == "the V100, out of it" else None)      # (the V100 holds nobody of that name)
    t, heard = f.loads[0].event, []
    if who == "the V100, into it":
        loaders[2]._pick_up = lambda *a: (_ for _ in ()).throw(RuntimeError("no memory"))
    if who.startswith("the 5090"):
        done = eng.done
        monkeypatch.setattr(se, "async_done", lambda h: done(h) and False)
    bx._p2p_flush()
    _polled(loaders, 3)
    _at_every_step(monkeypatch, (ST.Trip, ST.Job), lambda: heard.append(t.query()))
    assert bx._state(f) == "fail" and t.failed and t.why and heard and not any(heard), heard


def test_two_threads_ask_the_engine_for_one_copy_once(_cards, monkeypatch):
    """RED before: the one is told that the copy is through and gives its number back; the other asks for a number the engine no longer knows, and what has landed counts as failed."""
    c, eng, (bx, loaders) = _cards
    f, gone, first = _go(bx, loaders, 0, 3), set(), [True]
    j = f.loads[0].event.job
    bx._p2p_flush()
    _polled(loaders, 3)

    def done(h):
        if first and first.pop():
            t = threading.Thread(target=j.look)
            t.start(), t.join(10)
        return h not in gone and eng.done(h)

    monkeypatch.setattr(se, "async_done", done), monkeypatch.setattr(se, "async_release", gone.add)
    assert bx._state(f) == "ready" and not j.failed and c.holds(0, 1, N - 1, home(3, 1, 1)) == ""


def test_no_two_threads_get_one_place():
    """RED before: the second one came while the first was still at his order, and the place was still nobody's."""
    pool, got = ST.Pool(2), []
    t = threading.Thread(target=lambda: got.append(pool.hold(2, lambda k: NS(k=k, ended=lambda: False)).k))

    def order(k):
        t.start(), t.join(0.3)
        return NS(k=k, ended=lambda: False)

    got.append(pool.hold(2, order).k)
    t.join(10)
    assert sorted(got) == [0, 1] and pool.free(2) == 0


def test_a_job_does_not_go_out_with_half_an_expert_nor_on_somebody_elses_thread(_cards, monkeypatch):
    """RED before: another thread that asks three times sent it, behind his own stream and while the exchange was still at it; whoever was put into it then counted as copied."""
    c, eng, (bx, loaders) = _cards
    post = bx.board.post

    def asked(seat, cmds):
        for j in [j for j in bx.__dict__.get("_areas", {}).values() if seat != bx.board.own_seat]:
            t = threading.Thread(target=lambda j=j: [j.look() for _ in range(5)])
            t.start(), t.join(10)
        return post(seat, cmds)

    monkeypatch.setattr(bx.board, "post", asked)
    f = _go(bx, loaders, 3, 0)
    j = f.loads[0].event.job
    assert not j.sent and len(j.items) == 1 and not eng.n
    monkeypatch.setattr(bx.board, "post", post)
    assert _rounds(bx, loaders) and c.holds(3, 1, N - 1, home(0, 1, 1)) == ""


def test_a_row_the_kv_takes_is_let_go_and_nothing_is_written_into_it_any_more(_cards):
    c, eng, (bx, loaders) = _cards
    free, kv = lambda s: c.paths[0].station.pool.free(s), 0xAB  # noqa: E731

    def taken():
        [t.view(torch.uint8).fill_(kv) for t in c.row(0, 1, N - 1).values()]

    assert _go(bx, loaders, 3, 0) is not None and bx.yield_host("kv") == 1 and [f.moves for f in bx.flights] == [[]] and eng.n == 1 and not eng.jobs[1][1], "he has been read out of the 5090's row"
    assert bx._area_job(bx._p2p_ctx(), 2, True).items == [], "MUTANT (a job that is out is filled on): what is put into it counts as copied"
    bx._areas.clear()
    _polled(loaders, 3)
    assert [f.moves for f in bx.collect()] == [[]] and free(2) == 4 and BX.STATS["host_yielded"] == 1 and not BX.STATS.get("station_failed"), "the V100 has him, and nobody will switch to him"
    bx.flights = []                                           # (as a tick does with a group that has nothing to switch)
    # onto the 5090, while the V100 lays him down: called back
    assert _go(bx, loaders, 0, 4) is not None and bx.yield_host("kv") == 1 and [f.moves for f in bx.flights] == [[]] and free(3) == 3, "(the V100 has still to answer)"
    taken()
    _polled(loaders, 3)
    assert bx.collect() == [] and not bx.flights and free(3) == 4 and not bx.__dict__.get("_way_bads"), "called back is no failure of the way"
    assert all(bool((t.view(torch.uint8) == kv).all()) for t in c.row(0, 1, N - 1).values()), "MUTANT (it goes on): the 5090's row is written after it was given away"
    # .. and once the 5090 has begun to fetch him: it is waited for
    assert _go(bx, loaders, 0, 4) is not None
    bx._p2p_flush()
    eng.asleep = True
    _polled(loaders, 3)
    assert eng.jobs[3][1] is not None and len(eng.jobs[3][1]) == 1 and bx.yield_host("kv") == 1 and eng.jobs[3][1] == [] and not bx.flights, "through when yield_host returns"


def test_the_rows_of_the_5090_are_asked_for_until_he_is_there(_cards):
    """He comes from a V100: the 5090 copies him when the V100 has laid him down. A prompt that takes the lent rows back waits for that (formhp_lend_rows.copies_above) while no scan comes.
    MUTANTS: nobody is told (the copy lands in a row without memory: Xid 31); the copy waits for the end of a scan (the prompt stands there for two seconds)."""
    _c, _eng, (bx, loaders) = _cards
    lend, drv = object.__new__(LR.LendRows), NS(_bufswap=bx)
    lend.cut_row = lambda l, keep: N - 1
    assert _go(bx, loaders, 0, 4) is not None and lend.copies_above(drv, 0) == 1, "nothing is copied yet"
    seen = []
    for _ in range(6):
        seen.append(lend.copies_above(drv, 0))
        _polled(loaders)
    assert seen[0] == 1 and seen[-1] == 0 and len(bx.collect()) == 1 and _c.holds(0, 1, N - 1, home(4, 1, 1)) == ""
    bx.flights = []
    lend.cut_row = lambda l, keep: 1
    assert _go(bx, loaders, 4, 0) is not None and lend.copies_above(drv, 0) == 1, "a row he is read out of"
    lend.cut_row = lambda l, keep: 2
    assert lend.copies_above(drv, 0) == 0, "his row stays"
    bx._p2p_flush()
    lend.cut_row = lambda l, keep: 1
    assert lend.copies_above(drv, 0) == 0 and bx.collect() == [] and bx.flights, "he has been read; what is left is the V100's"


def test_a_copy_made_ahead_has_left_the_5090s_row_before_the_kv_gets_it(_cards):
    """formhp_ahead_copies: before, its copies came out of the host's RAM. MUTANT (nobody waits): the K/V writes into the row while the 5090 copies him out of it, and the V100 keeps a mixture under his name."""
    c, eng, (bx, loaders) = _cards
    b, bx.drv.executor.tables.slot_of = AC.Book(), np.full((L, E), -1)
    bx._ahead = b
    e = home(0, 1, 1)
    f = _go(bx, loaders, 4, 0)
    bx.flights, b.loading = [], [f]
    protect = lambda: SC.CascadeSwapDriver.kv_protect(NS(_bufswap=bx, job=None))  # noqa: E731
    assert protect()[1][0] == {e} and not eng.n, "the K/V plans around him"
    assert bx.yield_host("kv") == 0 and eng.n == 1 and not eng.jobs[1][1] and protect() == {}, "taken without asking: he has been read when the row goes"
    for t in c.row(0, 1, 1).values():
        t.view(torch.uint8).fill_(0xAB)                       # the K/V
    _polled(loaders, 2)
    AC.settle(bx)
    assert b.held[(1, e)] == (5, N - 1) and b.n["made"] == 1 and not b.loading and c.holds(4, 1, N - 1, e) == "", "and the copy is made"


def test_more_of_one_group_than_there_are_places_does_not_wait_for_ever(_cards):
    c, _eng, (bx, loaders) = _cards
    asked = []
    ring = NS(ready_or_prefetch=lambda keys: asked.extend(keys))
    bx.rings, bx.dst_refused, bx.ring_wait = {LN.RING_MARLIN: ring, LN.RING_ONECAT: ring}, lambda t: None, True
    c.paths[0].station.geo.n = 1
    c.paths[0].station.pool = ST.Pool(1)
    f = TA.launch(bx, (home(4, 0, 0), 4, 0, 0, N - 1), (home(0, 0, 0), 0, 0, 4, N - 1), l=0)
    assert f is None and bx._launch_miss == "ring" and asked == [(0, home(0, 0, 0))], "the second one goes the way it went before: its record is asked for"


def test_what_a_card_has_begun_is_through_when_it_says_fail(_cards):
    """MUTANT (FAIL at once): the row, or the place, is somebody else's while the first bytes are still on their way into it."""
    _c, _eng, (_bx, loaders) = _cards
    order = []

    def half(*_a):
        order.append("begun")
        raise RuntimeError("CUDA error: out of memory")

    for ld in (loaders[0], loaders[2]):                       # a 3080, a V100
        ld.stream = NS(wait_event=lambda _e: None, synchronize=lambda: order.append("waited"))
    with pytest.raises(RuntimeError, match="out of memory"):
        loaders[0]._issue(half)
    loaders[2]._lay, loaders[2].loader.cmd = half, NS(seq=1)
    with pytest.raises(RuntimeError, match="out of memory"):
        loaders[2]._place(1, home(3, 0, 1), 0, (2, 0, 0, 0, False), LN.RING_STATION_GIVE)
    assert order == ["begun", "waited"] * 2


def test_what_changing_the_form_takes_is_booked():
    """The larger pieces (torch's pool takes 20 MiB from the driver for the first one above 1 MiB, 2 MiB for what is smaller)."""
    ref, l, e = RF.Reform(CPU), 0, 3
    row, (rec, pair), back = onecat(l, e), marlin(l, e), RF.fields_of(RF.record_room(CPU))
    to = RF.row_like(row)
    with torch.profiler.profile(profile_memory=True) as prof:
        ref.to_marlin(row, back), ref.to_onecat(rec, to, pair)
    now, big, small, most = 0, 0, 0, (0, 0)
    held = {}
    for ev in prof.events():
        if ev.name == "[memory]":
            continue
    from torch.autograd import DeviceType  # noqa: F401 -- (the profiler's own names)

    for m in prof.profiler.kineto_results.events():
        if m.name() == "[memory]":
            n = int(m.nbytes())
            if abs(n) >= 1 << 20:
                big += n
            else:
                small += n
            most = max(most[0], big), max(most[1], small)
    assert 0 < most[0] <= 20 << 20 and most[1] <= (ST.REFORM_MIB - 20) << 20, (most, now, held)


def test_two_switches_end_it_while_the_server_runs(_cards, monkeypatch):
    c, _eng, (bx, loaders) = _cards
    p, cards = c.paths[0], (0, 1, 2, 4, 5)
    straight = lambda: {(a, b) for a in cards for b in cards if a != b and bx.straight(a, b, SEAT, p.lanes)}  # noqa: E731
    f = _go(bx, loaders, 3, 0)
    assert len(straight()) == 20 and f is not None
    monkeypatch.setenv(CD.ENV, "0")
    assert straight() == {(a, b) for a in (0, 1, 2) for b in (0, 1, 2) if a != b} and p.reason(2, -1) == "FLLIPER_FORMHP_V100_DIRECT=0" and p.way(3, 2) is None
    assert _rounds(bx, loaders) and c.holds(3, 1, N - 1, home(0, 1, 1)) == "", "who is on his way arrives"
    monkeypatch.setenv(CD.ENV, "1"), monkeypatch.setenv("FLLIPER_FORMHP_CARD_PATHS", "0")
    assert straight() == {(0, 1), (0, 2), (1, 0), (2, 0)} and p.reason(0, 1) == p.reason(0, 2) == "FLLIPER_FORMHP_CARD_PATHS=0"
    monkeypatch.delenv("FLLIPER_FORMHP_CARD_PATHS")
    assert len(straight()) == 20
    monkeypatch.setenv("FLLIPER_FORMHP_HEAT_DIRECT", "0")      # the switch of the exchange's order stops the landing areas too (MUTANT: only the V100's own writes)
    assert straight() == {(a, b) for a in (0, 1, 2) for b in (0, 1, 2) if a != b}


def test_the_words_of_a_command():
    assert ST.Words()[ST.pack(3, 41, 2, 9, True): 5] == (3, 41, 2, 9, True) and ST.Words()[ST.pack(0, 0): 0] == (0, 0, 0, 0, False) and len(ST.Words()) > ST.pack(63, 255, 63, (1 << 32) - 1, True)
    for bad in ((64, 0), (0, 256), (0, 0, 64), (0, 0, 0, 1 << 32), (-1, 0)):
        with pytest.raises(LN.LaneError):
            ST.pack(*bad)
    pl = ST.Places({l: {"a": 100, "b": 3} for l in range(5)}, 4, 5)
    ats = {pl.at(l, k): (l, k) for l in range(5) for k in range(4)}
    assert len(ats) == 20 and max(ats) == -1 and all(pl.find(at, "b") == k * pl.stride + 128 for at, (_l, k) in ats.items()) and pl.stride == 192


# ------------------------------------------------------------------------------------------------------------------------------------------------- the exchange, round by round
class Five(T5.Five):
    """:class:`test_formhp_xchg_batch_five_1223.Five` with landing areas: what lies in a place has a name, and who is laid down, taken up or read under another one is a violation."""

    def __init__(self, mp, *, places=4, stands=lambda to, source: True, late=0.0, fails=0.0, **kw):
        """``late``: how often a card's lane is not looked at; ``fails``: how often a command, or a job of the 5090's, comes to nothing."""
        super().__init__(mp, **kw)
        self.late, self.fails, self.luck = late, fails, np.random.default_rng(77 + kw.get("seed", 0))
        geo, w = ST.Places({l: {"w13": 64} for l in range(T5.L)}, places, 5), self
        st = self.st = ST.Station(geo, False, None, {})
        st.gbps = {(a, b): 12.0 for a in range(-1, 4) for b in range(-1, 4) if a != b and {a, b} & {2, 3} and stands(a, b)}
        three = {0, 1}
        paths = NS(v100={2, 3}, station=st, gbps={}, layouts={}, off=set(), writes_off=set(), ok=lambda a, b: {a, b} == three, takes=lambda a, b: False, reason=lambda a, b: "a test")
        self.area, self.kept, self.trips = {}, {i: {} for i in range(4)}, 0

        class Lanes:
            def __init__(self):
                self.paths = paths

            def has_seat(self, seat):
                return int(seat) in three

            def cross_async(self, seat, items, blocks, *, down, after=(), tell=None, wait_s=None, beside=False):
                hd = max(T5.HANDLES, default=0) + 1
                its = np.asarray(items, int).reshape(-1, 5).tolist()
                mine = [i for i in its if min(i[0], i[3]) < 0]
                assert not mine or len(mine) == len(its)
                if mine and w.luck.random() < w.fails:       # (three jobs with a 3080 that are not taken, and the exchange leaves its engine alone for a minute: not what is looked at here)
                    return None
                T5.HANDLES[hd] = NS(w=w if not mine else None, due=w.now + (0 if beside else 1), seat=int(seat), down=bool(down), items=its, done=False, after=list(after), tell=tell)
                assert bool(mine) == bool(after or tell) and not (beside and not (mine and down))
                if mine:
                    w.trips += len(mine)
                    w.own.append(T5.HANDLES[hd])
                return hd

            def cross_note(self, *_a):
                return 1

        self.own = []
        self.d.mailbox.bar = Lanes()
        self.bx._mark = lambda: (lambda at: NS(query=lambda: self.now > at + 1))(self.now)      # (what the 5090 has been given is through two rounds later)
        for i, ld in enumerate(self.peers):
            ld.rings[LN.RING_STATION_GIVE] = ld.rings[LN.RING_STATION_TAKE] = ST.Words()
            ld.booked = lambda c, i=i: self._settle(i, c)
            ld.land = lambda l, e, r, src, rid, i=i, was=ld.land: self._place(i, l, e, r, src, rid) if rid in (LN.RING_STATION_GIVE, LN.RING_STATION_TAKE) else was(l, e, r, src, rid)

    def _settle(self, i, c):
        x = self.kept[i].pop(c.seq, None)
        if x is not None and x.why:
            raise LN.LaneError(x.why)

    def _place(self, i, l, e, r, src, rid):
        t, (owner, k, by, seq, _raw) = (T5.P1, T5.P2, T5.VA, T5.VB)[i], src
        if self.luck.random() < self.fails:
            raise LN.LaneError("a card that fails now and then")
        if rid == LN.RING_STATION_GIVE:
            if int(self.rows[t][l, r]) != e:
                self.bad.append(f"card {t} lays row {r} of layer {l} down for {e}: it holds {int(self.rows[t][l, r])}")
            self.area[(owner, k)] = (l, e)
            return None

        def take():
            if self.area.get((owner, k)) != (l, e):
                self.bad.append(f"card {t} takes {(l, e)} out of place {k} of seat {owner}: {self.area.get((owner, k))} lies there")
            self.write(t, l, e, r, "out of a landing area")

        if not seq:
            return take()
        x = self.kept[i][self.peers[i].cmd.seq] = ST.After(self.board, by, seq, take)
        return x

    def pump(self):
        for h in self.own:
            if not h.done and h.due <= self.now + 1 and all(TA.line(at)[0] >= seq for at, seq in h.after):
                for (a, e, s, b, d), brought in zip(h.items, [TA.line(at)[:2] == [seq, LN.DONE] for at, seq in h.after] or [True] * len(h.items)):
                    l, k = divmod(-1 - min(a, b), self.st.geo.n)
                    if h.down:
                        if int(self.rows[T5.H][l, s]) != e:
                            self.bad.append(f"the 5090 lays row {s} of layer {l} down for {e}: it holds {int(self.rows[T5.H][l, s])}")
                        self.area[(h.seat, k)] = (l, e)
                    else:
                        if brought and self.area.get((h.seat, k)) != (l, e):
                            self.bad.append(f"the 5090 takes {(l, e)} out of place {k} of seat {h.seat}: {self.area.get((h.seat, k))} lies there")
                        self.write(T5.H, l, e if brought else T5.NOBODY, d, "out of a landing area")       # (nobody was laid down: what comes is nobody's)
                h.done = True
                if h.tell is not None:
                    TA.line(h.tell[0])[1], TA.line(h.tell[0])[0] = LN.DONE, h.tell[1]
        peers = self.peers
        self.peers = [p for p in peers if self.luck.random() >= self.late]
        super().pump()
        self.peers = peers
        [p.poll() for p in peers for _ in range(2) if self.luck.random() >= self.late]


@pytest.mark.parametrize("seed", range(3))
def test_the_exchange_over_five_cards_reads_no_record_any_more(monkeypatch, _five, seed):
    """Every exchange between any two cards, five topics long: nobody lands in a home, nobody is taken for somebody else, and the rings are asked for nobody who comes from a card."""
    w = Five(monkeypatch, seed=seed)
    T5._run(w, 300)
    S = BX.STATS
    ends = {k for k in w.launched if set(k) & {T5.VA, T5.VB}}
    assert len(ends) >= 8 and S["card_groups"] > 15 and S.get("ring_groups", 0) == 0 and w.trips > 5, (w.launched, w.bx.line())
    assert S["station_beside"] > S.get("station_behind", 0), "most of those who leave the 5090 have been there for long"
    assert 0 < S["fly_card5090_n"] < S["fly_card_n"] and 0 < S["fly_card5090_ms"] < S["fly_card_ms"] and not S.get("fly_ring_n"), "what takes how long is told apart"
    assert not _ram() and S.get("loads_host", 0) == 0 and not w.rings[LN.RING_ONECAT].reading
    T5._drain(w)
    w.check()
    assert all(w.st.pool.free(s) == 4 for s in (2, 3))


@pytest.mark.parametrize("seed", range(3))
def test_cards_that_are_late_and_fail_now_and_then_leave_nobody_in_a_strangers_row(monkeypatch, _five, seed):
    """MUTANT (a group is forgotten with its first failure): whoever was still on his way is written into a row that is somebody else's by then."""
    monkeypatch.setattr(BX.BufSwapHost, "WAY_REST_S", 0.0)     # (or each pair of cards would fail three times, once)
    w = Five(monkeypatch, seed=seed, late=0.6, fails=0.12)
    T5._run(w, 300)
    S = BX.STATS
    assert S["station_failed"] > 10 and S["xchg_ways_off"] > 0 and S["card_groups"] > 15 and w.trips > 5, w.bx.line()
    w.fails = w.late = 0.0
    T5._drain(w)
    w.check()
    assert all(w.st.pool.free(s) == 4 for s in (2, 3))


def test_with_one_way_shut_that_pair_alone_goes_by_the_rings_and_is_named(monkeypatch, _five, caplog):
    w = Five(monkeypatch, seed=1, stands=lambda to, source: (to, source) != (2, -1))
    with caplog.at_level(logging.ERROR):
        T5._run(w, 300)
    S = BX.STATS
    ram = _ram()
    assert S["card_groups"] > 5 and S["ring_groups"] > 0 and set(ram) <= {"over_ram_host>seat2", "over_ram_seat2>host"} and ram, ram
    assert sum("an expert goes over the host's RAM" in r.getMessage() for r in caplog.records) == len(ram)


def test_with_two_places_the_rest_waits_a_round_and_nobody_is_lost(monkeypatch, _five):
    w = Five(monkeypatch, seed=2, places=2)
    T5._run(w, 300)
    assert BX.STATS["station_waits"] > 0 and BX.STATS["card_groups"] > 10 and not _ram()
    assert BX.STATS["station_waits"] <= 2 * BX.STATS["xchg_scans"], "MUTANT (every other exchange of the scan asks for the full V100 again)"
    T5._drain(w)
    w.check()
