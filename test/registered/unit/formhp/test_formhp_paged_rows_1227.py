"""ds41-1227: the rows no process registered with its driver (FLLIPER_FORMHP_COLD_PAGED_GIB: the last ones of every layer) are loaded by the cards that registered none at all, the V100s.

A registered card's driver stages such a row inside the copy call, behind all that the card's copy stream still has to do. The rows lie in the order of their heat, so these are the last of a layer's copies: one of
them is enough to hold the thread that serves the 5090 until every copy of the layer is through (65 wide passes of 27.12.: 67 % of the copies' time spent in the copy calls; 17 passes without such rows: 5 %).

  * one for one: a card loads as many experts as the split gave it, every row is loaded once;
  * no V100 ends later for it than the 5090, by the split's own prices -- else the row stays;
  * more such rows than the V100s have to give: the rest is loaded as before, the 5090's go first;
  * a row no partner card can read (outside the shared file) stays on the 5090, whichever way the split was made;
  * the 5090's prefetch and the window's owners read one split; without such rows, or without such a card, nothing changes;
  * what is left of them in a routed window goes to the processor, which gives the card its heaviest registered one (a call that stages such a row stands for 5 ms: 100 to 400 ms of a pass of 342 to 393 rows).
"""

from __future__ import annotations

import os
import random
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("FLLIPER_FORMHP_PFHYB_WAIT_MEASURED", "0")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

import formhp_wp11_kit as kit
import test_formhp_peercold_1026 as pcold
import test_formhp_pfhyb_1027 as hyt
from test_formhp_pfhyb_1027 import rig_factory  # noqa: F401 -- the fixture

from flliper.srt import formhp_construct as CO
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_pfbal as PB
from flliper.srt.layers.moe import formhp_pfhyb as HY
from flliper.srt.layers.moe import formhp_pflevel as LV
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

HOST, V100S = PC.CARD_HOST, (3, 4)


def _rows(split):
    return sorted(r for v in split.values() for r in v)


def _sizes(split):
    return {c: len(v) for c, v in split.items()}


# ---- the trade -----------------------------------------------------------------------------------------------------------------------------------
def test_one_for_one_and_every_row_once():
    split = {0: [0, 1, 30, 2, 31], 1: [3, 32], 2: [4], 3: [5, 6], 4: [7, 8]}
    rows, sizes = _rows(split), _sizes(split)
    assert PC.trade_paged(split, 30, V100S) == (3, 0)
    assert _rows(split) == rows and _sizes(split) == sizes
    assert all(r < 30 for c in (0, 1, 2) for r in split[c]) and split[0][:2] == [0, 1] and split[0][3] == 2      # (what stays keeps its place in the waves)
    assert PC.trade_paged(split, 30, V100S) == (0, 0)


def test_more_of_them_than_the_v100s_have_to_give():
    split = {0: [0, 40, 41, 42], 1: [43, 44], 2: [], 3: [5], 4: [7, 45]}
    rows, sizes = _rows(split), _sizes(split)
    assert PC.trade_paged(split, 40, V100S) == (2, 3)
    assert _rows(split) == rows and _sizes(split) == sizes
    assert sum(r >= 40 for r in split[0]) == 1 and split[1] == [43, 44]            # the 5090's first
    for none in ({0: [0, 40], 3: []}, {0: [0, 40]}):
        before = {c: list(v) for c, v in none.items()}
        assert PC.trade_paged(none, 40, V100S) == (0, 1) and none == before


def test_a_heavier_row_is_taken_within_the_room_alone():
    cnt = {1: 400.0, 40: 500.0, 5: 40.0, 7: 60.0}
    comp = [0.0, 0.0, 0.0, 0.01, 0.01]
    for room, want in (({3: 9.0, 4: 9.0}, 4), ({3: 9.0, 4: 4.3}, 3), ({3: 4.5, 4: 4.3}, None), ({}, None)):      # 4.6 ms more on card 3, 4.4 on card 4
        split = {0: [1, 40], 3: [5], 4: [7]}
        got = PC.trade_paged(split, 40, V100S, cnt, comp, room)
        assert got == ((1, 0) if want else (0, 1)) and [c for c in V100S if 40 in split[c]] == ([want] if want else [])
    split = {0: [1, 40], 3: [5, 9], 4: [7]}
    assert PC.trade_paged(split, 40, V100S, {**cnt, 9: 510.0}, comp, {}) == (1, 0) and split[3] == [5, 40]       # one with as many token rows costs nothing


def test_what_lies_on_the_host_card_already_stays():
    split = {0: [1, 40, 41], 3: [5], 4: [7]}
    assert PC.trade_paged(split, 40, V100S, keep=[40]) == (1, 0) and 40 in split[0] and 41 not in split[0]


# ---- a row no partner card can read ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("checked", [True, False])
@pytest.mark.parametrize("way", ["waterfill", "waterfill-routed", "lpt", "lpt-routed", "level"])
def test_a_row_the_partners_cannot_read_stays(monkeypatch, way, checked):
    """Row 50 has no offset on the board, row 64 lies beyond the shared file's 64: their bytes are the host process's own, a V100 would load others and compute with them. ``checked`` False = without the check:
    both do go to a V100, the test can tell."""
    if not checked:
        orig = PC.trade_paged
        monkeypatch.setattr(PC, "trade_paged", lambda *a, can=None, **k: orig(*a, **k))
    pc = _host(bal=way.startswith("waterfill"))
    _prices(pc, random.Random(2))
    pc.share.offs[0, 50] = -1
    rows = list(range(40)) + [50, 52, 64]
    cnt = {r: 200.0 if r < 48 else 1.0 for r in rows}
    if way == "level":
        pc.level = LV.Level(pc.n_cards, emit=lambda line: None)
        assert pc.level_on(0)
        n = np.asarray([int(cnt[r]) for r in rows])
        split = pc.level_plan(0, np.asarray(rows), n, np.full(len(rows), 1e6)).split          # (the CPU too dear for any of them)
    else:
        split = pc._split(0, rows, cnt if way.endswith("routed") else None, 1600 if way.endswith("routed") else 4096)
    assert _rows(split) == rows
    on_v100 = {r for v in V100S for r in split[v]}
    assert 52 in on_v100
    if checked:
        assert {50, 64} <= set(split[HOST]) and pc.round["paged_left"] == 2
    else:
        assert {50, 64} <= on_v100


# ---- no V100 is the last one for it ----------------------------------------------------------------------------------------------------------------
def _host(n_rows=64, first=48, layers=2, bal=False):
    sh = PC.create_local({"layers": layers, "rows": n_rows, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": 11_106_816, "n_cards": 5})
    sh.offs[:] = 0
    pc = PC.HostPeerCold(sh, layers=layers, stream_all_min=2048)
    assert pc.n_cards == 5 and pc.paged_first == {} and pc.bare_cards == frozenset()
    pc.stream_all_host_only = pc._host_only_env = False
    pc._follow_switches = lambda: None
    pc.paged_first, pc.bare_cards = {l: first for l in range(layers)}, frozenset(V100S)
    if bal:
        pc.bal = PB.PfBal(cuda=False, rt_on=True, copy_mode="stall", dense_overlap=0.0, hostside=False, emit=lambda line: None)
    return pc


def _prices(pc, rng):
    for c in range(pc.n_cards):
        row = pc.share.stats[c]
        row[PC.ST_VALID], row[PC.ST_N], row[PC.ST_CAP] = 1.0, 3.0, (0, 16, 16, 8, 8)[c]
        row[PC.ST_H2D], row[PC.ST_CONV], row[PC.ST_STALL] = rng.uniform(0.4, 6.0), 0.05, rng.uniform(0.1, 3.0)
        row[PC.ST_COMP], row[PC.ST_CET], row[PC.ST_RES] = rng.uniform(0.002, 0.02), rng.uniform(1e-5, 2e-4), rng.uniform(0.001, 0.004)


@pytest.mark.parametrize("bal", [True, False])
def test_the_split_by_counts_makes_no_v100_the_last(bal, monkeypatch):
    rng, traded = random.Random(7), 0
    orig = PC.HostPeerCold._trade
    for _ in range(60):
        pc = _host(bal=bal)
        _prices(pc, rng)
        rows = sorted(rng.sample(range(64), rng.randint(20, 60)))
        cnt = {r: float(rng.randint(1, 900) if r < 48 else rng.randint(1, 300)) for r in rows}
        monkeypatch.setattr(PC.HostPeerCold, "_trade", lambda self, *a, **k: 0)
        plain = pc._split(0, rows, cnt, 1600)
        fin = list(pc.last_finish)
        monkeypatch.setattr(PC.HostPeerCold, "_trade", orig)
        pc.round.pop("paged", None)
        got = pc._split(0, rows, cnt, 1600)
        comp = pc.rates.table()[:, PC.ST_COMP]
        assert _sizes(got) == _sizes(plain) and _rows(got) == rows
        for v in V100S:
            more = float(comp[v]) * (sum(cnt[r] for r in got[v]) - sum(cnt[r] for r in plain[v]))
            assert fin[v] + more <= max(fin[v], fin[HOST]) + 1e-6
        traded += pc.round["paged"]
    assert traded > 60


def test_the_level_split_makes_no_v100_the_last(monkeypatch):
    monkeypatch.setenv(PC.FAR_CPU_ENV, "0")                                # (the trade between the cards alone)
    rng, traded = random.Random(11), 0
    for k in range(60):
        pc = _host()
        _prices(pc, rng)
        pc.level = LV.Level(pc.n_cards, emit=lambda line: None)
        rows = np.asarray(sorted(rng.sample(range(64), rng.randint(20, 60))))
        cnt = np.asarray([rng.randint(1, 900) if r < 48 else rng.randint(1, 300) for r in rows])
        cost = 0.05 + 0.01 * cnt
        assert pc.level_on(k)
        plain = pc.level.plan(rows, cnt, cost, pc._lv_caps, readable=np.ones(rows.size, dtype=bool))
        here = plain.split[HOST][-1:]
        got = pc.level_plan(0, rows, cnt, cost, here=None)
        n = dict(zip(rows.tolist(), cnt.tolist()))
        assert got.cpu_rows == plain.cpu_rows and _sizes(got.split) == _sizes(plain.split) and _rows(got.split) == _rows(plain.split)
        assert all(v == sorted(v) for v in got.split.values()) and pc.level_split[0] is got.split
        for v in V100S:
            end = pc.level.lead[v] + pc.level.price(v) * len(plain.split[v])
            more = float(pc._lv_comp[v]) * (sum(n[r] for r in got.split[v]) - sum(n[r] for r in plain.split[v]))
            assert end + more <= max(end, plain.end_ms) + 1e-6
        traded += pc.round["paged"]
        if here:
            assert set(here) <= set(pc.level_plan(0, rows, cnt, cost, here=here).split[HOST])
    assert traded > 60


# ---- the processor takes the rest --------------------------------------------------------------------------------------------------------------------
def _narrow(rng, k, first=48, bare=V100S, unread=()):
    """A window of a few hundred rows: most experts have a handful of them. -> the board object, its rows, their token rows, the processor's price of each, the prices of the cards as in start 47."""
    pc = _host(first=first)
    _prices(pc, rng)
    pc.bare_cards = frozenset(bare)
    pc.level = LV.Level(pc.n_cards, emit=lambda line: None)
    assert pc.level_on(k)
    pc.level.lead, pc.level.per = [7.1, 12.0, 12.0, 8.6, 9.0], [1.45, 2.37, 2.78, 11.2, 12.8]
    for r in unread:
        pc.share.offs[0, r] = -1
    rows = np.asarray(sorted(rng.sample(range(64), 60)))
    cnt = np.asarray([1 + int(rng.expovariate(1 / 4.0)) for _ in rows])
    return pc, rows, cnt, 2.0 * np.maximum(0.240, 0.1066 * cnt)


def test_the_processor_takes_what_no_card_has_registered(monkeypatch):
    rng, moved, left = random.Random(4), 0, 0
    for k in range(80):
        pc, rows, cnt, cost = _narrow(rng, k, unread=(50, 5))
        monkeypatch.setenv(PC.FAR_CPU_ENV, "0")
        plain = pc.level_plan(0, rows, cnt, cost)
        before = dict(pc.take_round())
        monkeypatch.setenv(PC.FAR_CPU_ENV, "1")
        got = pc.level_plan(0, rows, cnt, cost)
        now = dict(pc.take_round())
        n, ms = dict(zip(rows.tolist(), cnt.tolist())), dict(zip(rows.tolist(), cost.tolist()))
        assert sorted(got.cpu_rows + _rows(got.split)) == rows.tolist()                                           # every row once
        assert _sizes(got.split) == _sizes(plain.split) and len(got.cpu_rows) == len(plain.cpu_rows)              # one for one
        assert all(v == sorted(v) for v in (got.cpu_rows, *got.split.values())) and pc.level_split[0] is got.split
        far = {c: [r for r in got.split[c] if r >= 48] for c in (0, 1, 2)}
        was = sum(r >= 48 for c in (0, 1, 2) for r in plain.split[c])
        stand = pc.share.expert_bytes / (PC.FAR_COPY_GBPS * 1e6)
        took = was - sum(len(v) for v in far.values())
        assert now.get("far_cpu", 0) == took and now["paged_left"] == before["paged_left"] - took
        assert got.cpu_ms == pytest.approx(sum(ms[r] for r in got.cpu_rows)) and got.cpu_ms - plain.cpu_ms <= stand * took + 1e-9
        assert all(ms[r] - min(ms.values()) >= stand - 2 * 0.1066 * max(n.values()) for v in far.values() for r in v)       # what stays is dear for the processor, too
        assert all(got.split[v] == plain.split[v] for v in V100S)
        assert not {5, 50} & set(got.split[1] + got.split[2] + got.split[3] + got.split[4])                       # what no partner can read stays with the 5090 or the processor
        moved, left = moved + took, left + sum(len(v) for v in far.values())
    assert moved > 100 and left < 0.1 * moved, (moved, left)


def test_a_row_too_heavy_for_the_processor_stays():
    pc, rows, _cnt, _cost = _narrow(random.Random(8), 0)
    cnt = np.where(rows >= 48, 60, 2)                                       # 12.8 ms on the processor, 5 in the copy call
    got = pc.level_plan(0, rows, cnt, 2.0 * np.maximum(0.240, 0.1066 * cnt))
    assert not [r for r in got.cpu_rows if r >= 48] and any(r >= 48 for c in (0, 1, 2) for r in got.split[c]) and not pc.take_round().get("far_cpu")


def test_where_every_row_is_registered_the_processor_takes_none():
    rng = random.Random(2)
    pc, rows, cnt, cost = _narrow(rng, 0)
    pc.paged_first = {}
    want = pc.level.plan(rows, cnt, cost, pc._lv_caps, readable=np.ones(rows.size, dtype=bool))
    assert pc.level_plan(0, rows, cnt, cost) == want and "far_cpu" not in pc.round
    pc.share.first_out = {0: 40}                                            # rows this process's driver did not take: far to this card alone
    got = pc.level_plan(0, rows, cnt, cost)
    n = dict(zip(rows.tolist(), cnt.tolist()))
    assert all(r < 40 or 2 * 0.1066 * n[r] > 5.0 for r in got.split[HOST]) and _sizes(got.split) == _sizes(want.split) and got.split[1] == want.split[1] and got.split[2] == want.split[2]


# ---- a wide pass -----------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bal", [True, False])
def test_a_wide_pass_prefetches_what_it_owns(bal):
    """Every row costs a card the same: the V100s' projected end is the one of before, none of the unregistered rows is left on another card while they have one of their own."""
    pc, off = _host(bal=bal), _host(bal=bal)
    off.bare_cards = frozenset()
    rng = random.Random(3)
    _prices(pc, rng)
    off.share.stats[:] = pc.share.stats
    arena = [pcold._E() for _ in range(64)]
    slots = torch.full((4, 2), -1, dtype=torch.int32)
    for p in (pc, off):
        p.assign(0, 0, slots, arena, 4096, stream=True, n_cold=-1)
    ahead = pc.predict(1, 64, 4096)
    pc.assign(1, 1, slots, arena, 4096, stream=True, n_cold=-1)
    assert ahead == pc.last[1][HOST] and _rows(pc.last[0]) == _rows(off.last[0]) == list(range(64))
    assert _sizes(pc.last[0]) == _sizes(off.last[0]) and pc.finish_of(0) == off.finish_of(0)
    n_v = sum(len(pc.last[0][v]) for v in V100S)
    n_far = sum(r >= 48 for c in (0, 1, 2) for r in off.last[0][c])
    left = sum(r >= 48 for c in (0, 1, 2) for r in pc.last[0][c])
    assert n_v > 0 and n_far > 0 and left == max(0, 16 - n_v)
    own = pc.share.owners[1]
    assert all(int(own[1 + r]) == c for c, v in pc.last[1].items() for r in v)          # what the cards read


@pytest.fixture
def staged(monkeypatch):
    """The driver stages an unregistered row inside the copy call (FORMHP-LANDED switched off)."""
    monkeypatch.setenv("FLLIPER_FORMHP_LANDED", "0")


def _with_hybrid(pc, n_rows=64, per_row_us=200.0, falls=12.0):
    """Expert e lies in row e, and the rows in the order of their heat."""
    heat = np.tile(np.exp(-np.arange(n_rows) / falls), (pc.L, 1))
    pc.hyb = HY.HybridColdSet(heat_fn=lambda: heat, rows_fn=lambda: np.tile(np.arange(n_rows), (pc.L, 1)), cpu_costs_fn=lambda: (300.0, per_row_us, 1.0), expert_bytes=11_106_816, top_k=6,
                              emit=lambda s: None)
    pc._hyb_on, pc._hyb_budget, pc._first_rows = True, lambda T: (1e9, 1 << 20), lambda T: None            # (the cards have time for all: the choice by the heat leaves the processor nothing)
    return pc


@pytest.mark.parametrize("bal", [True, False])
def test_what_the_v100s_cannot_take_of_a_wide_window_is_the_processors(bal, monkeypatch, staged):
    """The first long prompts of a start: the V100s have fewer rows to give than there are unregistered ones. One of them in a copy call is enough to hold the 5090's thread."""
    arena, slots, moved = [pcold._E() for _ in range(64)], torch.full((4, 2), -1, dtype=torch.int32), 0
    for k in range(24):
        got = {}
        for way in ("routed", "1"):
            monkeypatch.setenv(PC.FAR_CPU_ENV, way)
            pc = _with_hybrid(_host(bal=bal), falls=6.0)
            _prices(pc, random.Random(k))
            pc.share.stats[3:, PC.ST_CAP] = k % 6
            pc.assign(0, 0, slots, arena, 4096, stream=True, n_cold=-1)
            got[way] = pc.last[0], pc.dropped_of(0, 4096), dict(pc.take_round()), pc
        (was, none, before, _), (split, left, now, pc) = got["routed"], got["1"]
        far = [r for c in (0, 1, 2) for r in was[c] if r >= 48]
        assert none == [] and before["paged_left"] == len(far)
        assert left == sorted(far) and sorted(left + _rows(split)) == list(range(64))                              # every row once, and none of them in a copy call
        assert {c: [r for r in v if r not in left] for c, v in was.items()} == split                             # nobody else's rows moved
        assert (now["paged_left"], now.get("far_cpu", 0)) == (0, len(far)) and pc.predict(0, 64, 4096) == split[HOST]
        own = pc.share.owners[0]
        assert all(int(own[1 + r]) == PC.NO_OWNER for r in left) and all(int(own[1 + r]) == c for c, v in split.items() for r in v)
        moved += len(far)
    assert moved > 100


def test_the_processors_part_of_a_wide_window_stays_below_the_links(staged):
    """64 rows of 0.43 ms: it takes the cheapest ones it can have done meanwhile, the others are loaded as before."""
    pc = _with_hybrid(_host(), per_row_us=100.0)
    pc.bare_cards = frozenset()
    _prices(pc, random.Random(1))
    pc.assign(0, 0, torch.full((4, 2), -1, dtype=torch.int32), [pcold._E() for _ in range(64)], 4096, stream=True, n_cold=-1)
    left, split = pc.dropped_of(0, 4096), pc.last[0]
    cost = pc.hyb.prices(0, list(range(48, 64)), 4096)
    assert 0 < len(left) < 16 and left == list(range(64 - len(left), 64)) and sorted(left + _rows(split)) == list(range(64))          # the coldest are the cheapest
    assert sum(cost[r] for r in left) <= (64 - len(left)) * pc.hyb.stream_ms < sum(cost[r] for r in left) + cost[63 - len(left)] + pc.hyb.stream_ms
    assert pc.take_round()["paged_left"] == 16 - len(left)


def test_where_the_landing_place_takes_them_the_card_keeps_what_is_asked_for(monkeypatch):
    """A prompt's first piece has shown nothing of its own: all of them stay. Behind it the cheap ones go to the processor, not the one it would need longer for than the card for its bytes."""
    monkeypatch.setenv("FLLIPER_FORMHP_LANDED", "1")
    pc = _with_hybrid(_host(), falls=6.0)
    pc.bare_cards = frozenset()
    _prices(pc, random.Random(1))
    arena, slots = [pcold._E() for _ in range(64)], torch.full((4, 2), -1, dtype=torch.int32)
    monkeypatch.setenv("FLLIPER_FORMHP_LANDED", "0")
    plain = pc._split(0, list(range(64)), None, 4096)
    monkeypatch.setenv("FLLIPER_FORMHP_LANDED", "1")
    pc.take_round()
    pc.assign(0, 0, slots, arena, 4096, stream=True, n_cold=-1)
    assert pc.dropped_of(0, 4096) == [] and pc.take_round()["paged_left"] == 16
    assert set(range(48, 64)) <= set(pc.last[0][HOST]) and any(r >= 48 for c in range(1, 5) for r in plain[c])       # (their driver's call would hold the partner's thread: they are this card's, one for one)
    assert _sizes(pc.last[0]) == _sizes(plain) and _rows(pc.last[0]) == list(range(64))
    routed = torch.arange(64, dtype=torch.int32).repeat(40)[:, None]                  # 40 of 2 560 rows for every expert ..
    routed = torch.cat((routed, torch.full((2560, 1), 50, dtype=torch.int32)), dim=1)     # .. and every row for the one in row 50
    pc.hyb.note_routed(0, routed)
    pc.assign(0, 1, slots, arena, 256, stream=True, n_cold=-1)
    pc.stream_all_min = 128
    pc.assign(0, 2, slots, arena, 256, stream=True, n_cold=-1)
    left = pc.dropped_of(0, 256)
    assert left and 50 not in left and all(r >= 48 for r in left) and 50 in _rows(pc.last[0]) and sorted(left + _rows(pc.last[0])) == list(range(64))


def test_a_round_that_leaves_the_processor_nothing_stays_as_it_is(staged):
    for why in ("no heat", "big"):
        pc = _with_hybrid(_host())
        pc.bare_cards = frozenset()
        _prices(pc, random.Random(1))
        if why == "no heat":                                                # (the first wide pass of a start: nothing has been measured)
            pc.hyb.heat_fn = lambda: None
        else:
            orig = pc.hyb.freeze
            pc.hyb.freeze = lambda *a, **k: (orig(*a, **k), setattr(pc.hyb, "_big", True))
        pc.assign(0, 0, torch.full((4, 2), -1, dtype=torch.int32), [pcold._E() for _ in range(64)], 4096, stream=True, n_cold=-1)
        assert pc.dropped_of(0, 4096) == [] and pc.take_round()["paged_left"] == 16, why


def test_nothing_changes_without_such_rows_or_such_a_card():
    want = None
    for first, bare in ((None, V100S), (48, ()), (64, V100S)):
        pc = _host(bal=True)
        _prices(pc, random.Random(5))
        pc.paged_first = {} if first is None else {0: first, 1: first}
        pc.bare_cards = frozenset(bare)
        got = pc._split(0, list(range(64)), None, 4096)
        want = got if want is None else want
        assert got == want
        assert ("paged" in pc.take_round()) == (first is not None)
    assert any(r >= 48 for r in want[HOST])


def test_the_first_row_comes_from_the_file(monkeypatch):
    lay = {"layers": 2, "rows": 64, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": 4096, "regions": {0: (0, 64, (1,), (1,), 4096), 1: (1 << 20, 32, (1,), (1,), 4096)}}
    for gib, want in (("", {}), (str(2 * 10 * 4096 / 2**30), {0: 54, 1: 22})):
        monkeypatch.setenv(PC.PAGED_ENV, gib)
        assert PC.HostPeerCold(PC.create_local(lay), layers=2, stream_all_min=2048).paged_first == want == PC.paged_from(lay["regions"])


def test_the_cards_that_registered_none(monkeypatch):
    from flliper.srt import formhp_topology as TO

    class Card:
        def __init__(self, kernel):
            self.kernel = kernel

    monkeypatch.setattr(CO, "_peer_cards", lambda n: [Card(TO.KERNEL_MARLIN), Card(TO.KERNEL_MARLIN), Card(TO.KERNEL_SM70_NVFP4_FP16), Card(TO.KERNEL_SM70_NVFP4_FP16)][:n])
    monkeypatch.setenv(PC.PIN_V100_ENV, "0")
    assert CO.cards_without_registration(4) == frozenset(V100S) and CO.cards_without_registration(2) == frozenset()
    monkeypatch.setenv(PC.PIN_V100_ENV, "1")
    assert CO.cards_without_registration(4) == frozenset()


# ---- the numbers ----------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("wide", [True, False])
def test_the_answer_is_the_dense_reference(rig_factory, wide):  # noqa: F811
    """The host window against its dense reference, exactly: unregistered rows on every card, one partner card that takes them, more of them than it can."""
    rig, _calls = hyt._hyb_rig(rig_factory, True)
    pc = rig.host.peer_cold
    if not wide:
        pc.stream_all_min = rig.host.cold_stream.stream_all_min = 1 << 30
    pc.paged_first, pc.bare_cards = {l: 1 for l in range(kit.L)}, frozenset({2})
    rig.forward(12)
    rig.forward(12)
    rig.close()
    got = pc.take_round()
    assert pc.stats["fallbacks"] == 0 and "paged" in got


@pytest.mark.parametrize("late", [False, True])
def test_the_processors_part_of_a_wide_window_is_in_the_answer(rig_factory, monkeypatch, late, staged):  # noqa: F811
    """No row but the first is registered and no card takes them by a lane: the processor has all it may take, exact against the dense reference. ``late``: the call is the shorter one, those the rows ask for come after all."""
    rig, calls = hyt._hyb_rig(rig_factory, True)
    pc = rig.host.peer_cold
    pc.paged_first, pc.bare_cards, pc._hyb_budget = {l: 1 for l in range(kit.L)}, frozenset(), lambda T: (1e9, 1 << 20)
    monkeypatch.setattr(HY.HybridColdSet, "stream_ms", property(lambda self: 1.0))              # (the toy's experts are a few bytes: the link would have them before the processor has one)
    moved, orig = [], pc._far_beside

    def beside(layer, split, dropped, T):
        out = orig(layer, split, dropped, T)
        assert not [r for v in split.values() for r in v if r >= 1]
        moved.append(len(out) - len(dropped))
        return out

    pc._far_beside = beside
    if late:
        monkeypatch.setattr(PC, "FAR_COPY_GBPS", 1e12)
        monkeypatch.setattr(PC, "FAR_STAND_MS", 0.0)
        pc.hyb.kappa = 0.0
    for _ in range(4):
        rig.forward(12)
    rig.close()
    assert sum(moved) > 0 and bool(calls) is not late and pc.stats["fallbacks"] == 0 and pc.hyb.fallbacks == 0
    assert (pc.hyb.total["rescued"] > 0) is late and pc.hyb.total["dropped"] >= sum(moved)


def test_the_processors_part_is_in_the_answer(rig_factory, monkeypatch):  # noqa: F811
    """Routed windows split over the processor and the cards in one step, all rows but one registered by nobody: exact against the dense reference, some of them with the processor for the one it had."""
    rig, calls = hyt._hyb_rig(rig_factory, True)
    pc = rig.host.peer_cold
    pc.stream_all_min = rig.host.cold_stream.stream_all_min = 1 << 30
    pc.level = LV.Level(pc.n_cards, emit=lambda line: None)
    pc.paged_first, pc.bare_cards = {l: 1 for l in range(kit.L)}, frozenset()
    monkeypatch.setattr(PC, "FAR_COPY_GBPS", 1e-6)                          # (the toy's experts are a few bytes, and cheap for its processor: that would take them all)
    monkeypatch.setattr(LV.Level, "plan", lambda self, rows, *a, **k: LV.Plan(rows[:1].tolist(), {0: rows[1:2].tolist(), 1: rows[2:3].tolist(), 2: rows[3:].tolist()}, 0.1, 1.0))
    plans, orig = [], pc.level_plan
    pc.level_plan = lambda *a, **k: plans.append(orig(*a, **k)) or plans[-1]
    for _ in range(6):
        rig.forward(12)
    rig.close()
    assert sum(any(r >= 1 for r in p.cpu_rows) for p in plans) >= 6 and calls and pc.level.rounds == 6 and pc.stats["fallbacks"] == 0
