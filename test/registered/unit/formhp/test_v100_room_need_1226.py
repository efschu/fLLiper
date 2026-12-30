# SPDX-License-Identifier: Apache-2.0
"""v100-1226 FORMHP-ROOM-VA by need: of what a prompt borrows only so much is unmapped as the driver lacks for the pass.

The driver must have what a pass takes beside its pool. Until now the topmost 1 200 MiB of a lend were unmapped for it, whatever it had: a running Qwen lent 305 times and its passes took 22 to 1 306 MiB beside their pools.
Here: what is remembered of the passes, what a lend, a pass and a seat make of it, that the three ways can be turned in one run, and that a range with a gap still carries a lend.

Real: the arena with the 5090's rows (addresses, no bytes), its second mapping, the pool's allocator, the lend and the return, the sizing object in front of a pass, the ledger's hold. The card is a sum. CPU only."""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_room_seat_1223 as ST  # noqa: E402
import test_formhp_room_va_1223 as RV  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_room_va as rva  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")
_fresh = RV._fresh
MIB, FLOOR, ROOM = 1 << 20, 400, ST.ROOM


def _passes(rows, *mib):
    for m in mib:
        rva.note_beside(rows, m * MIB)


# -- what is remembered of the passes ----------------------------------------------------------------------------------------------------------
def test_until_three_passes_of_a_width_have_ended_it_is_never_less_than_todays_part(monkeypatch, _fresh):
    monkeypatch.delenv(rva.ENV_TOP)
    assert rva.beside_bytes(3000) == (1200 * MIB, 0)
    _passes(3000, 380, 90)
    assert rva.beside_bytes(3000) == (1200 * MIB, 2)
    _passes(3000, 642)
    assert rva.beside_bytes(3000) == (642 * MIB, 3)
    assert rva.beside_bytes(4096) == rva.beside_bytes(2049) == (642 * MIB, 3) and rva.beside_bytes(4097) == (1200 * MIB, 0)          # above 4 096 rows as well: the measured figure as soon as there is one
    _passes(9000, 1306)
    assert rva.beside_bytes(9000) == (1306 * MIB, 1), "one pass that took more counts at once"
    monkeypatch.setenv(rva.ENV_TOP, "900")
    assert rva.beside_bytes(200) == (900 * MIB, 0)


def test_a_wider_pass_takes_no_less_and_sixteen_passes_are_asked(_fresh):
    _passes(200, 700, 10, 10)
    _passes(14000, 300, 310, 320)
    assert rva.beside_bytes(14000)[0] == rva.beside_bytes(300_000)[0] == 700 * MIB and rva.beside_bytes(100)[0] == 700 * MIB
    _passes(200, *[20] * 13)
    assert rva.beside_bytes(14000)[0] == 700 * MIB
    _passes(200, 20)
    assert rva.beside_bytes(14000)[0] == 320 * MIB and rva.beside_bytes(200) == (20 * MIB, 16)


@pytest.mark.parametrize("rows", [130, 3000, 14400])
def test_every_pass_with_a_pool_is_remembered_whatever_its_width(monkeypatch, _fresh, rows):
    """What it took more than its pool grew by; what an empty_cache in front of it had handed back was free before."""
    fit = cf.ChunkFit(16384, 64)
    monkeypatch.setattr(cf, "note_took", lambda *a, **k: None)
    lp = dict(rows=rows, res_start=46_000 * MIB, pool_start=0, pool_after=850 * MIB, own_peak=47_170 * MIB, emptied=0, returned=0)
    fit._note_took_pool(lp, 47_500 * MIB)
    fit._note_took_pool(dict(lp, pool_start=850 * MIB), 47_500 * MIB)
    fit._note_took_pool(dict(lp, emptied=1, returned=200 * MIB), 47_500 * MIB)
    assert len(rva.BESIDE) == 1, "nothing is remembered of it"
    (e, seen), = rva.BESIDE.items()
    assert e >= rows and list(seen) == [320 * MIB, 1170 * MIB, 120 * MIB]


# -- a lend --------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def world(monkeypatch, _fresh):
    """The 5090 with ``free`` MiB the experts have not got; the switch as the code has it."""
    monkeypatch.delenv(rva.ENV_NEED)
    held = []
    monkeypatch.setattr(vl, "hold", lambda name, mib, **k: held.append((name, float(mib))))
    monkeypatch.setattr(vl, "held_mib", lambda name: next((m for n, m in reversed(held) if n == name), None), raising=False)
    monkeypatch.setattr(vl, "card_floor_mib", lambda default=0.0: float(FLOOR))
    monkeypatch.setattr(cf, "ceiling_mapup_pending_bytes", lambda: 0)
    monkeypatch.setattr(cf, "seat_map_pending_bytes", lambda: 0)
    monkeypatch.setattr(cf, "_driver_free", lambda t: t.cuda.mem_get_info())

    def make(free, **k):
        r = ST.Rig(monkeypatch, _fresh, base=free * MIB, lend=False, **k)
        r.held = held
        r.ex.fill_free = lambda *a, **kw: 0                      # (the experts of this world are another arena's)
        r.level = max(r.ar.mapped(k) - r.ar.mapped(k - 1) for k in range(20, ST.BOOT + 1)) // MIB       # 96 to 176: the scales' pages hold twenty rows
        r.booked = lambda: next((m for n, m in reversed(held) if n == ke._ALIAS_OUTSIDE_HOLD), 0.0)
        return r

    return make


def test_what_the_driver_has_already_is_not_unmapped_for_it(world):
    r = world(free=1100)
    _passes(3000, 640, 600, 610)
    r.lend(ctx=(64, 3000, 3000, 64))
    assert r.card.gone == 0 and r.ar.alias_held_bytes() >= ROOM and r.free() == 1100 * MIB
    assert r.piece() * MIB > r.ar.alias_held_bytes() - 16 * MIB, "the room is not one piece"


@pytest.mark.parametrize("free, took, lacks", [(1100, 906, 206), (500, 642, 542), (300, 900, 1000), (20, 1306, 1686)])
def test_only_what_it_lacks_goes_in_whole_levels_from_the_top(world, free, took, lacks):
    r = world(free=free)
    _passes(3000, took, 300, 310)
    r.lend(ctx=(64, 3000, 3000, 64))
    gone = r.free() // MIB - free
    assert lacks <= gone < lacks + r.level, (gone, lacks)
    assert r.free() >= (took + FLOOR) * MIB, "the pass finds less than such passes took"
    assert r.ar._hold_band[0] == r.ar.rows_on and r.ar._hold_band[1] < ST.BOOT, "not from the top"
    assert r.piece() * MIB > r.ar.alias_held_bytes() - 16 * MIB


def test_it_is_the_widest_pass_the_rest_can_make_that_counts(world):
    """This ask is for 512 rows; what runs may be 9 000 of the 9 000 that wait."""
    r = world(free=900)
    _passes(512, 40, 40, 40)
    _passes(9000, 846, 500, 500)
    r.lend(ctx=(64, 9000, 512, 64))
    assert r.free() >= (846 + FLOOR) * MIB and r.ex._room_rows == 9000


def test_a_second_ask_for_the_same_prompt_takes_nothing_more_for_the_driver(world):
    r = world(free=500)
    _passes(9000, 800, 700, 700)
    r.lend(ROOM // 2, ctx=(64, 9000, 4000, 64))
    first = r.card.gone
    assert first > 0
    r.lend(ROOM, ctx=(4000, 9000, 9000, 64))
    assert r.card.gone == first and r.ar.alias_held_bytes() > ROOM // 2


def test_the_whole_need_is_booked_until_the_decision_books_the_pass(world):
    r = world(free=1500)
    _passes(3000, 640, 600, 610)
    r.lend(ctx=(64, 3000, 3000, 64))
    assert r.card.gone == 0 and r.booked() == 640.0, "nobody says that these 640 MiB are spoken for"
    cf.ChunkFit(16384, 64)._pre_chunk_returns(torch, 3000, False)
    assert r.booked() == 0.0


@pytest.mark.parametrize("way", ["0", "1"], ids=["today's part", "by need"])
def test_the_pass_is_no_narrower_than_with_todays_part(world, monkeypatch, way):
    """What the sizing counts is the driver's part and the held one together. It is the same sum both ways: every byte that was lent; and the pass's share is in the right one."""
    r = world(free=700)
    monkeypatch.setenv(rva.ENV_NEED, way)
    _passes(9000, 948, 800, 900)
    r.lend(ctx=(64, 9000, 9000, 64))
    lent = r.ar.mapped(ST.BOOT) - r.ar.mapped(int(r.ar.rows_on))
    assert r.free() + r.ar.alias_held_bytes() == 700 * MIB + lent and lent >= ROOM
    assert r.free() >= (948 + FLOOR) * MIB
    gone = r.free() // MIB - 700
    assert 648 <= gone < 648 + r.level if way == "1" else 1200 <= gone < 1200 + 2 * r.level, gone


# -- the three ways in one run -----------------------------------------------------------------------------------------------------------------
def _back(r):
    ST._home(r)
    r.ex.k = ST.BOOT
    assert int(r.ar.rows_on) == ST.BOOT and not r.ar._alias_hold


def _idle(r):
    n = 0
    while r.ex.room_va_due() and n < 200:
        r.ex.room_va_refill()
        n += 1
    return n


def test_the_ways_can_be_turned_while_it_runs(world, monkeypatch, caplog):
    """Off, today's part, by need, and back again, whatever came before: each lend takes what its own way says."""
    r = world(free=900)
    monkeypatch.setattr(RV.ra.RoomAlias, "maxreq_bytes", lambda self: 1 << 30)          # (as behind the first wide pass of a server: no area of an allocation is as large as the pool's largest request)
    monkeypatch.setenv(rva.ENV_TOP, "1200")
    _passes(3000, 640, 600, 610)
    want = {("0", "1"): ROOM // MIB, ("1", "0"): 1200, ("1", "1"): 640 + FLOOR - 900}
    with caplog.at_level("INFO"):
        for on, need in (("1", "1"), ("1", "0"), ("0", "1"), ("1", "1"), ("0", "1"), ("1", "0"), ("1", "1")):
            monkeypatch.setenv(rva.ENV, on)
            monkeypatch.setenv(rva.ENV_NEED, need)
            _idle(r)
            r.lend(ctx=(64, 3000, 3000, 64))
            gone = r.free() // MIB - 900
            assert want[on, need] <= gone < want[on, need] + (1 if need == "1" and on == "1" else 2) * r.level, (on, need, gone)
            _back(r)
    said = [x for x in caplog.text.split() if x.startswith("room_va=")]
    assert [x.split(",")[0] for x in said] == ["room_va=need", "room_va=plain", "room_va=off", "room_va=need", "room_va=off", "room_va=plain", "room_va=need"]
    assert "need:640,free:900,floor:400,short:140" in said[0] and "pages_missing:0" in said[0]


# -- a seat, a pass, and gaps in the range ---------------------------------------------------------------------------------------------------------
#: way -> what the seats take so that the passes behind them lack something; what a pass must find then: by need what such passes took, else the learned price and the books
WAYS = pytest.mark.parametrize("way, seats, must", [("1", 702, 700), ("0", 3 * 702, (ST.OUTSIDE + ST.BOOKS) // MIB)], ids=["by need", "today's part"])


@WAYS
def test_what_a_seat_took_comes_off_the_top_and_the_next_lend_still_holds(world, monkeypatch, way, seats, must):
    """No idle moment between the two prompts: what left the range is still missing. It lies at the top, where the driver's part of a lend comes from anyway."""
    r = world(free=1100)
    monkeypatch.setenv(rva.ENV_NEED, way)
    _passes(9000, 700, 600, 600)
    r.lend(ctx=(64, 9000, 9000, 64))
    hi = r.ar._hold_band[1]
    assert (r.card.gone == 0 and hi == ST.BOOT) if way == "1" else (r.free() >= 2300 * MIB and hi < ST.BOOT)
    r.seats = seats * MIB
    cf.ChunkFit(16384, 64)._pre_chunk_returns(torch, 9000, False)
    assert r.free() >= (must + FLOOR) * MIB and r.ar._hold_band[1] < hi and r.ar._hold_band[0] == r.ar.rows_on
    n = r.card.gone
    cf.ChunkFit(16384, 64)._pre_chunk_returns(torch, 9000, False)
    assert r.card.gone == n, "the same is given twice"
    r.seats = 0
    _back(r)
    r.lend(ctx=(64, 9000, 9000, 64))
    assert r.ar.room_why == "" and r.ar.alias_held_bytes() > ROOM - (900 if way == "1" else 2700) * MIB


@WAYS
def test_with_the_pools_blocks_up_there_the_low_end_goes_and_the_next_lend_holds_what_lies_above_the_gap(world, monkeypatch, way, seats, must):
    r = world(free=1100)
    monkeypatch.setenv(rva.ENV_NEED, way)
    _passes(9000, 700, 600, 600)
    r.lend(ctx=(64, 9000, 9000, 64))
    hi, top = r.ar._hold_band[1], ST._pool(r, 2000)
    r.seats = seats * MIB
    cf.ChunkFit(16384, 64)._pre_chunk_returns(torch, 9000, False)
    lo = r.ar._hold_band[0]
    assert lo > r.ar.rows_on and r.ar._hold_band[1] == hi and r.free() >= (must + FLOOR) * MIB
    top()
    r.seats = 0
    _back(r)
    assert r.ar.room_va.lacks() > 0
    r.lend(ctx=(64, 9000, 9000, 64))
    assert r.ar._hold_band[0] >= lo and r.ar.alias_held_bytes() > ROOM - (900 if way == "1" else 2700) * MIB, "one gap at the bottom, and the lends keep nothing until the server is idle"
    assert r.piece() * MIB > r.ar.alias_held_bytes() - 16 * MIB
    _back(r)
    _idle(r)
    r.lend(ctx=(64, 9000, 9000, 64))
    assert r.ar._hold_band[0] == r.ar.rows_on and r.ar.alias_held_bytes() >= ROOM - (0 if way == "1" else 1400) * MIB


def test_a_seat_counts_with_what_the_passes_took(world):
    r = world(free=2000)
    _passes(9000, 700, 600, 600)
    assert r.ex.room_pass_share_mib() is None
    r.lend(ctx=(64, 9000, 9000, 64))
    assert r.ex.room_pass_share_mib() == 700.0
    assert r.ex.room_yield_for(702.0, "seat") == 0.0 and r.card.gone == 0, "the driver has 2 000: 700 + 400 + 702 fit"
    r.seats = 300 * MIB
    assert r.ex.room_yield_for(702.0, "seat") >= 102.0


def test_what_is_under_way_to_the_card_is_not_the_drivers_any_more(world, monkeypatch):
    r = world(free=1100)
    _passes(3000, 640, 600, 610)
    monkeypatch.setattr(cf, "ceiling_mapup_pending_bytes", lambda: 200 * MIB)
    monkeypatch.setattr(cf, "seat_map_pending_bytes", lambda: 300 * MIB)
    r.lend(ctx=(64, 3000, 3000, 64))
    assert 440 <= r.free() // MIB - 1100 < 440 + r.level


# -- when there is no range --------------------------------------------------------------------------------------------------------------------------
def test_a_lend_without_a_range_says_why_there_is_none(world, monkeypatch, caplog):
    r = world(free=900)
    _passes(3000, 640, 600, 610)
    monkeypatch.setattr(RV.ra.RoomAlias, "maxreq_bytes", lambda self: 1 << 30)
    r.ar.room_va.close()
    r.ar.room_va, r.ex._room_va_why = None, "RuntimeError: cuMemAddressReserve rc=2"
    with caplog.at_level("WARNING"):
        r.lend(ctx=(64, 3000, 3000, 64))
    assert "kept NOTHING mapped: there is no second mapping: RuntimeError: cuMemAddressReserve rc=2" in caplog.text
    _back(r)
    r.ex._room_va_why = f"{rva.ENV}=0"
    caplog.clear()
    with caplog.at_level("WARNING"):
        r.lend(ctx=(64, 3000, 3000, 64))
    assert "there is no second mapping yet, it is made when nothing runs" in caplog.text


def test_nothing_that_can_be_read_leaves_the_rule_of_before(world, monkeypatch):
    r = world(free=900)
    _passes(3000, 640, 600, 610)
    monkeypatch.setattr(cf, "_driver_free", lambda t: 1 / 0)
    r.lend(ctx=(64, 3000, 3000, 64))
    short = (ST.OUTSIDE + ST.BOOKS) // MIB + FLOOR - 900
    assert short <= r.free() // MIB - 900 < short + 2 * r.level                # the learned price and the books


def test_where_it_hangs():
    from flliper.srt import formhp_model_switches as MS
    from flliper.srt import formhp_pf2b_switches as SW

    assert {rva.ENV, rva.ENV_NEED} <= set(SW.NAMES) and all(MS.DEFAULTS[m][k] == "0" for m in (MS.QWEN, MS.ML5, MS.ML5_EXL3) for k in (rva.ENV, rva.ENV_NEED))
    os.environ.pop(rva.ENV_NEED, None)
    assert rva.by_need() and rva.top_mib() == 0
