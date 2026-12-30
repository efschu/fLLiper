# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (pd-v100, FORMHP-SMALL-PASS-ROOM): the 5090 hands its spare VRAM to expert rows but leaves the next follow-up's pass its bytes -- start 15c took them back in front of nearly every question (37 gives in
45 s, 45 to 280 ms each on the scheduler thread) and cut questions in two for what was left. The real Hauptverteiler over the ceiling's interface (test_formhp_surplus_f2_1109), the real ChunkFit's price."""
from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

import test_formhp_surplus_f2_1109 as F2
from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_vram_haus as VH
from flliper.srt.formhp_pf2b_switches import NAMES
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
boss = pytest.fixture(F2.boss.__wrapped__ if hasattr(F2.boss, "__wrapped__") else F2.boss)
MIB, LV = 1 << 20, 126.6


@pytest.fixture(autouse=True)
def _as_the_operation(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_REFILL_HARD_LINE", "1")
    monkeypatch.delenv(CF.SMALL_PASS_ROOM_ENV, raising=False)


def _fit(price_mib):
    """What the household sees of the width planner: its price of ``rows`` rows and the pass it decided."""
    f = types.SimpleNamespace(cap=16384, _pend=None, demand_fit=lambda: None, _need_fn=lambda hull, live=True: (lambda r: int(price_mib(r) * MIB)), _pend_price_floor=lambda: 0)
    CF._ACTIVE_FIT[:] = [f]
    return f


def _card(boss, avail, line=400.0, **k):
    F2._acct(900.0)
    ex = boss.surplus_exec = F2.FakeCeiling(level_mib=LV, k_cap=147, k_max=160, **k)
    boss.surplus_probe = F2.probe(avail, line=line)
    return ex


def test_the_experts_take_all_but_the_next_small_pass(boss):
    """1 180 MiB measured, 400 the line: 5 levels went to the experts, 556 were left, and the next question (492 MiB) took 240 back."""
    _fit(lambda r: 1027.0 if r == 1024 else 0.0)
    ex = _card(boss, 1180.0)
    out = boss.surplus_event("handback-closed")
    assert out["grown"] == 0.0 and out["surplus"] == pytest.approx(0.0) and ex.arena.k_cap == 147                      # the room stands: all that is free over the line is the next pass's
    ex = _card(boss, 2400.0)
    out = boss.surplus_event("handback-closed")
    assert out["surplus"] == pytest.approx(2400 - 400 - 1027) and 0 < out["grown"] <= 973.0                          # .. what is above it goes to the experts as before
    assert 2400 - out["grown"] >= 400 + 1027


def test_switched_off_they_take_it_again(boss, monkeypatch):
    _fit(lambda r: 1027.0)
    monkeypatch.setenv(CF.SMALL_PASS_ROOM_ENV, "0")
    ex = _card(boss, 1180.0)
    out = boss.surplus_event("handback-closed")
    assert out["surplus"] == pytest.approx(780.0) and out["grown"] == pytest.approx(5 * LV) and ex.arena.k_cap == 152
    monkeypatch.setenv(CF.SMALL_PASS_ROOM_ENV, "300")                                                                  # a number is a number
    ex = _card(boss, 1180.0)
    assert boss.surplus_event("handback-closed")["surplus"] == pytest.approx(480.0) and ex.arena.k_cap > 147
    assert CF.SMALL_PASS_ROOM_ENV in NAMES                                                                             # both in one boot


def test_what_grows_stays_under_the_item(boss):
    _fit(lambda r: 1027.0)
    seen = []
    ex = _card(boss, 5000.0)
    real = ex.grow_ceiling
    ex.grow_ceiling = lambda mib: (seen.append(mib), real(mib))[1]
    out = boss.surplus_event("pass_end")
    assert out["surplus"] == pytest.approx(5000 - 400 - 1027) and seen and seen[0] <= 5000 - 400 - 1027


def test_it_is_a_named_item_of_the_main_distributor(boss, monkeypatch):
    """A Posten in the card's account, not a higher reserve."""
    _fit(lambda r: 1027.0)
    VH.arm(0, 32607.0)
    _card(boss, 1180.0)
    boss.surplus_event("handback-closed")
    k = boss.konten()[0]
    assert k["posten"][VH.NEXT_PASS] == pytest.approx(780.0) and f"{VH.NEXT_PASS}:780" in boss.konto_line(0, "probe")   # as much of the 1 027 as lies there
    monkeypatch.setenv(CF.SMALL_PASS_ROOM_ENV, "0")                                                                    # off: no item
    boss.surplus_event("handback-closed")
    assert VH.NEXT_PASS not in boss.konten()[0]["posten"]


@pytest.mark.parametrize("places,item", [(40, 780.0), (0, 780.0 - 3 * LV), (2, 780.0 - LV)])
def test_nobody_goes_to_the_cpu_for_it(boss, monkeypatch, places, item):
    """main: whoever leaves the 5090 for the item stands on a partner card; where those are full the item gets smaller. The real arena: three experts of each layer stand on the CPU."""
    A = F2.ke if hasattr(F2, "ke") else __import__("flliper.srt.formhp_kv_elastic", fromlist=["x"])
    import test_formhp_surplus_experts_1109 as SE

    w = SE._world(va=6)
    cpu = [int((t == A.TIER_CPU).sum()) for t in w.mirror.tier_of]
    assert cpu == [3, 3], cpu
    monkeypatch.setattr(A, "_places_to_live_in", lambda drv: {l: places for l in range(w.L)})
    assert w.ex.levels_without_a_place() == max(0, 3 - places)
    monkeypatch.setattr(A, "_places_to_live_in", lambda drv: None)                                                      # no partner cards at all: whoever stands on the CPU counts
    assert w.ex.levels_without_a_place() == 3
    monkeypatch.setattr(A, "_places_to_live_in", lambda drv: {l: places for l in range(w.L)})
    _fit(lambda r: 1027.0)
    ex = _card(boss, 1180.0)
    ex.levels_without_a_place = w.ex.levels_without_a_place
    out = boss.surplus_event("handback-closed")
    assert boss._next_pass[0] == pytest.approx(item) and out["surplus"] == pytest.approx(780.0 - item)
    assert ex.arena.k_cap - 147 >= (3 - places if places < 3 else 0) - 1                                                # (the map's own margin of 64 MiB may cost the last one: it comes with the next event)


def test_a_count_that_fails_leaves_everything_as_it_was(boss):
    _fit(lambda r: 1027.0)
    ex = _card(boss, 1180.0)
    ex.levels_without_a_place = lambda: 1 / 0
    out = boss.surplus_event("handback-closed")
    assert out["surplus"] == pytest.approx(780.0) and out["grown"] > 0 and boss._next_pass[0] == 0.0


def test_under_the_line_it_gives_what_is_missing_there_and_no_more(boss):
    """The kept room is for growing only: a card under its line gives back to the line, not to the line plus a pass nobody asked for."""
    _fit(lambda r: 1027.0)
    ex = _card(boss, 300.0)
    ex.arena.k_cap += 4                                                                                                # (grown before)
    boss.books_laid_fn = lambda: 0
    try:
        boss.surplus_event("room_landed")
    finally:
        boss.books_laid_fn = None
    assert ex.given == [pytest.approx(100.0)]


def test_the_price_is_the_planners_own(monkeypatch):
    fit = CF.ChunkFit(16384, 64)
    CF._ACTIVE_FIT[:] = [fit]
    monkeypatch.setattr(CF, "_pool_credit", lambda r: 0)                                                               # (whatever another file of this process left in the kept pool)
    try:
        want = fit._need_fn(fit.demand_fit(), live=False)(CF.SMALL_PASS_ROWS) / MIB
        got = CF.small_pass_room_mib()
        assert got == pytest.approx(min(CF.SMALL_PASS_ROOM_MAX_MIB, want)) and 200 < got <= CF.SMALL_PASS_ROOM_MAX_MIB
        monkeypatch.setattr(CF, "_pool_credit", lambda r: 1 << 40)
        assert CF.small_pass_room_mib() == 0.0                                                                         # bytes the pass pool kept are there already: no second room for them
        monkeypatch.setattr(CF, "_pool_credit", lambda r: 0)
        fit._need_fn = lambda *a, **k: 1 / 0                                                                           # no price: as before
        assert CF.small_pass_room_mib() == 0.0
        CF._ACTIVE_FIT[:] = []
        assert CF.small_pass_room_mib() == 0.0
    finally:
        CF._ACTIVE_FIT[:] = []


def test_no_import_of_the_planner_by_the_household():
    src = open(VH.__file__, encoding="utf-8").read()
    body = src[src.index("def _next_pass_item"):src.index("def room_back_keeps")]
    assert 'sys.modules.get("flliper.srt.formhp_chunk_fit")' in body and "import" not in body.split('"""')[2]
