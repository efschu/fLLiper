# SPDX-License-Identifier: Apache-2.0
"""formhp-ceiling-1112 (hf7e, boot cf7dfaa70c_1112_151641): the ledger's PHYSICAL CEILING (formhp-k4-overbook-1102) clamped CHUNK-FIT's avail from 4217 to 1024 MiB although the driver had 4249 MiB free
('physical room -163 MiB = NVML total - booked without this chunk - user reserve - near-OOM', ledger-ceiling-pessimistic gap_mib=3193): the pass fell to 64 rows, the room widening lent 7958 MiB for 6720 rows
(hf7d2 at the same point: 1536 rows, +3064 MiB) and the experts never came back. A booking that stands ABOVE the card's real use by more than the pessimistic gap no longer decides: the MEASURED card does
(driver free - the card's floor + the plan line; the book's cap stays the floor of the cap). CPU only."""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_k4_overbook_1102 import ROOM, _card, _need_mib  # noqa: E402,F401
from test_formhp_vramledger_1029 import FakeMem, _booking  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.srt import formhp_vram_rest as vr  # noqa: E402
from flliper.srt.planner import graph_pool_ledger as gpl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_FILE", str(tmp_path / "ledger.json"))
    for k in ("FLLIPER_FORMHP_CHUNK_FIT_LEDGER_CEILING", "FLLIPER_FORMHP_CHUNK_FIT_CEILING_MEASURED", "FLLIPER_FORMHP_CHUNK_FIT_UNMEASURED_ANCHOR"):
        monkeypatch.delenv(k, raising=False)
    vl._CARD["ledger"] = None
    cf._CEIL_FREE_HIST.clear()
    gpl._LAST_PRIVATE_FREE.update(bytes=None, excluded=0)
    yield
    vl._CARD["ledger"] = None
    gpl._LAST_PRIVATE_FREE.update(bytes=None, excluded=0)


def _overbooked_ledger(booked=32370, extra=None, reserve=0, step=0):
    """The booking: 32607 total, room = total - booked - 400 = -163 MiB (the plan already books over the card)."""
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(reserve=reserve, step=step), key="k", boot="t", mem=FakeMem(total_mib=32111))
    led.book("plan entries", booked, "load")
    for name, mib in (extra or {}).items():
        with led._lock:
            led.scopes[name] = float(mib)               # an open scope as the ledger holds it (hold() would ask the card's free reading, which this fake does not have)
    vl._CARD["ledger"] = led
    return led


def test_the_15_23_06_case_the_chunk_follows_the_measured_room_not_64_rows(monkeypatch):
    led = _overbooked_ledger()
    assert led.hard_room_mib(cf.CHUNK_HOLD_NAME) == pytest.approx(-163.0, abs=1.0)
    _card(monkeypatch, 4249, 1575)
    f = cf.ChunkFit(16384, 64)
    f.sample = (1088, int(0.66 * 1088) * MIB)
    f.cap = 16384
    rows = f.decide(1, first_rem=89779)
    assert rows >= 1024, rows                                                   # the measured card (4249 MiB free) decides: not the 64 rows of the clamp
    floor = int(led.floor_mib())
    assert _need_mib(f, rows) <= 4249 - floor + 1e-6                            # ... and never more than the card physically has free above its floor
    assert "ceiling-measured" in f._said[1] and "ledger-ceiling" in f._said[1]
    assert f._avail // MIB > 1024 + 1000                                        # not the 1024 of the clamp


def test_with_the_switch_off_the_old_clamp_stands(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_FIT_CEILING_MEASURED", "0")
    _overbooked_ledger()
    _card(monkeypatch, 4249, 1575)
    f = cf.ChunkFit(16384, 64)
    f.sample = (1088, int(0.66 * 1088) * MIB)
    f.cap = 16384
    rows = f.decide(1, first_rem=89779)
    assert f._avail // MIB <= 1024 and "ceiling-measured" not in f._said[1] and "ledger-ceiling" in f._said[1]     # the named fallback: the old clamp exactly
    assert rows <= 128, rows


def test_a_card_with_little_free_stays_clamped_the_measured_cap_never_exceeds_the_real_free(monkeypatch):
    _overbooked_ledger()
    _card(monkeypatch, 700, 3000)                                               # allocator avail high (cache), real free only 700 MiB: the measured cap (700 - floor + plan line) is small
    f = cf.ChunkFit(16384, 64)
    f.sample = (1088, int(0.66 * 1088) * MIB)
    f.cap = 16384
    f.decide(1, first_rem=89779)
    assert f._avail // MIB <= (700 - 400) + cf.plan_line_mib() + 1                # bounded by the driver's free: no cache is assumed usable beyond the book's own number


def test_the_164649_case_is_unchanged_the_book_is_looser_than_the_measured_free(monkeypatch):
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(reserve=0), key="k", boot="164649", mem=FakeMem(total_mib=32111))
    led.book("plan entries", 31310, "load")
    led.hold(ROOM, 4861, lent=True)
    vl._CARD["ledger"] = led
    _card(monkeypatch, 4395, 3359)
    f = cf.ChunkFit(16384, 64)
    f.sample = (16256, 11959 * MIB)
    f.decide(1, first_rem=312700)
    hard = 32607 - (31310 - 4861) - 400
    assert f._avail // MIB <= int(hard) + cf.plan_line_mib()                    # the ceiling still holds at the book's number (max(book, measured) = book here)
    assert "ceiling-measured" not in f._said[1]


def test_the_note_names_where_the_books_room_went(monkeypatch, caplog):
    led = _overbooked_ledger(booked=31000, extra={"swap staging (booked)": 256, "kv-ahead pool": 355, "fill transient": 84})
    _card(monkeypatch, 4249, 1575)
    f = cf.ChunkFit(16384, 64)
    f.sample = (1088, int(0.66 * 1088) * MIB)
    f.cap = 16384
    cf.CEILING_MEASURED["t"] = -1e18
    with caplog.at_level(logging.WARNING):
        f.decide(1, first_rem=89779)
    note = f._said[1]
    assert "book parts entries=31000" in note and "open scopes=" in note and "swap staging (booked):256" in note   # the open scopes of the gap, largest first
    assert any("ceiling-measured" in r.getMessage() for r in caplog.records)


def test_ledger_booked_parts_follow_the_same_sums_as_hard_room():
    led = _overbooked_ledger(booked=30000, extra={"a": 100, "b": 300})
    p = led.booked_parts(cf.CHUNK_HOLD_NAME, 2)
    assert p["entries"] == 30000 and p["unlent"] == 400 and p["uses"] == 0 and p["room"] == 0
    assert p["unlent_top"] == [("b", 300.0), ("a", 100.0)]
    assert led.hard_room_mib(cf.CHUNK_HOLD_NAME) == pytest.approx(32607 - (p["entries"] + p["unlent"] + p["uses"] - p["room"]) - led.booking.base_floor_mib)
    assert vl.booked_parts(cf.CHUNK_HOLD_NAME, 1)["unlent_top"] == [("b", 300.0)]


def test_source_pins():
    src = open(cf.__file__, encoding="utf-8").read()
    assert "_room + plan_line_mib() * MIB" in src and "if _meas_cap_b > cap_b:" in src
    assert 'if _switch("FLLIPER_FORMHP_CHUNK_FIT_CEILING_MEASURED"):' in src


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# formhp-ceiling-a1-1112 (A1, review of 84546fbd0a): measured = min(now, window minimum) - the bytes the Hauptverteiler is giving back / owes; not overruled while a return is open
# ---------------------------------------------------------------------------------------------------------------------------------------------------

def _decide_at(monkeypatch, free, cache=1575):
    _card(monkeypatch, free, cache)
    f = cf.ChunkFit(16384, 64)
    f.sample = (1088, int(0.66 * 1088) * MIB)
    f.cap = 16384
    f.decide(1, first_rem=89779)
    return f


def test_a_momentarily_high_free_does_not_widen_the_chunk_the_window_minimum_decides(monkeypatch):
    _overbooked_ledger()
    f0 = _decide_at(monkeypatch, 1500)                                          # the card was tight a moment ago (inside the window)
    tight = f0._avail // MIB
    f1 = _decide_at(monkeypatch, 4249)                                          # now a high instantaneous reading (a pass just freed / a return's bytes not mapped yet)
    assert f1._avail // MIB <= tight + 1 and "window 1500" in f1._said[1]       # min(4249, 1500): never wider than the window's lowest reading


def test_the_window_forgets_readings_older_than_it_is(monkeypatch):
    t0 = 1000.0
    assert cf._ceiling_free_window_min(1500, now=t0) == 1500 * 1
    assert cf._ceiling_free_window_min(4000, now=t0 + 2.0) == 1500
    assert cf._ceiling_free_window_min(4000, now=t0 + cf.CEILING_FREE_WINDOW_S + 2.5) == 4000   # the 1500 reading aged out


def test_the_bytes_a_return_owes_are_not_free_for_the_chunk(monkeypatch):
    _overbooked_ledger()
    ex = types.SimpleNamespace(return_open=lambda: True, transient=3000 * MIB, arena=types.SimpleNamespace(alias_held_bytes=lambda: 500 * MIB))
    ke = types.SimpleNamespace(installed=lambda: ex)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_kv_elastic", ke)
    assert cf._return_owed_bytes() == 2500 * MIB                                # the lent room not yet mapped back, less the alias cells that cost the driver nothing
    f_owed = _decide_at(monkeypatch, 4249)
    ex.return_open = lambda: False
    f_none = _decide_at(monkeypatch, 4249)
    assert f_owed._avail < f_none._avail                                        # not overruled by bytes the refill is about to take
    assert "owed return 2500 -" in f_owed._said[1]


def test_a_return_owing_more_than_the_free_leaves_the_book_standing(monkeypatch):
    _overbooked_ledger()
    ex = types.SimpleNamespace(return_open=lambda: True, transient=9000 * MIB, arena=types.SimpleNamespace(alias_held_bytes=lambda: 0))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_kv_elastic", types.SimpleNamespace(installed=lambda: ex))
    f = _decide_at(monkeypatch, 4249)
    assert f._avail // MIB <= 1024 and "ceiling-measured" not in f._said[1]     # the measured room is 0: the clamp stands, the refill is not starved


def test_mutant_instant_free_alone_is_red(monkeypatch):
    _overbooked_ledger()
    monkeypatch.setattr(cf, "_ceiling_free_window_min", lambda free_now, now=None: int(free_now))
    f0 = _decide_at(monkeypatch, 1500)
    f1 = _decide_at(monkeypatch, 4249)
    assert f1._avail // MIB > f0._avail // MIB + 500                            # without the window the high reading widens: the test above would be red


# formhp-ceiling-a1-1112 (qwen (78)): the 1-GB plan line is no runtime gate -- a book room <= 0 with a SMALL gap (< CEILING_PESSIMISTIC_GAP_MIB) no longer clamps the chunk to the plan line (budget 0 -> 64 rows)
def _no_room_decide(monkeypatch, free, cache, measured):
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_FIT_CEILING_MEASURED", "1" if measured else "0")
    cf._CEIL_FREE_HIST.clear()
    _card(monkeypatch, free, cache)
    f = cf.ChunkFit(16384, 64)
    f.sample = (1088, int(0.66 * 1088) * MIB)
    f.cap = 16384
    rows = f.decide(1, first_rem=89779)
    return f, rows


def test_a_book_room_at_or_below_zero_follows_the_measured_room_not_64_rows(monkeypatch):
    led = _overbooked_ledger()
    assert led.hard_room_mib(cf.CHUNK_HOLD_NAME) <= 0
    f_old, rows_old = _no_room_decide(monkeypatch, 1100, 100, measured=False)
    assert rows_old <= 128, rows_old                                            # the old clamp: the plan line IS the budget -> the page
    f, rows = _no_room_decide(monkeypatch, 1100, 100, measured=True)
    assert rows >= 256, (rows, rows_old)                                        # the measured room (free 1100 - the floor) pays more than the page
    assert _need_mib(f, rows) <= 1100 - int(led.floor_mib()) + 1e-6             # ... and never below the hard floor
    assert "ceiling-measured" in f._said[1]
    assert "ledger-ceiling-pessimistic" not in f._said[1], f._said[1]                # the gap stays below the pessimistic threshold: only the no-room branch lifted it


def test_the_no_room_branch_is_what_lifts_the_small_gap_case(monkeypatch):
    led = _overbooked_ledger()
    f, rows = _no_room_decide(monkeypatch, 1100, 100, measured=True)
    # the book's gap here stays below the pessimistic threshold: only the no-room branch can have lifted it
    assert "ledger-ceiling-pessimistic" not in f._said[1], f._said[1]
    assert rows >= 256


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# review of the chain, F1 / F2 (before the boot)
# ---------------------------------------------------------------------------------------------------------------------------------------------------

def test_f2_the_side_books_are_taken_off_the_measured_room(monkeypatch):
    """The books (fill 84 + swap staging 256 here) are booked, not yet on the card: ``avail`` took them off, the measured room must too -- the general cache G of ``avail`` must not cover them."""
    led = _overbooked_ledger()
    _card(monkeypatch, 4249, 3000)                                              # a large allocator cache: min(avail, ...) would hide the missing books
    f = cf.ChunkFit(16384, 64)
    f.sample = (1088, int(0.66 * 1088) * MIB)
    f.cap = 16384
    rows = f.decide(1, first_rem=89779)
    floor = int(led.floor_mib())
    books = 84 + 256
    assert f._avail // MIB <= (4249 - books - floor) + cf.plan_line_mib() + 1, (f._avail // MIB)
    assert _need_mib(f, rows) <= 4249 - books - floor + 1e-6                    # the chunk takes no driver bytes that the booked side streams are about to take
    assert "side books 340" in f._said[1]


def test_f2_with_a_user_reserve_and_an_oom_step_the_reserve_is_taken_off_once_and_the_floor_is_the_cards(monkeypatch):
    """reserve 256 + OOM step 256 -> floor 912 (the ledger's, not a bare 400); the reserve sits in ``books`` AND in the floor: it is taken off once (books - reserve + floor)."""
    led = _overbooked_ledger(reserve=256, step=256)
    assert int(led.floor_mib()) == 256 + 400 + 256
    _card(monkeypatch, 4249, 3000)
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 256 * MIB)             # after _card (it pins the reserve to 0): the reserve is in ``books`` now
    f = cf.ChunkFit(16384, 64)
    f.sample = (1088, int(0.66 * 1088) * MIB)
    f.cap = 16384
    rows = f.decide(1, first_rem=89779)
    keep = vr.pass_rest_mib() if cf.soft_rest_on() else 400                     # FORMHP-SOFT-LINE-REST: the measured rest in the place of near-OOM; the reserve and a step somebody switched on stay whole
    room = 4249 - (84 + 256) - (256 + 256 + keep)                               # side books without the reserve, the card's floor
    assert _need_mib(f, rows) <= room + 1e-6, (_need_mib(f, rows), room)         # a floor without the reserve or without the step (mutants) would reach 256 MiB further
    assert _need_mib(f, rows + f.page) > room - 1e-6                            # ... and the reserve is not taken off twice (mutant: a chunk page short of the room, ~256 MiB)
    assert "driver free 4249 - floor 912" in f._said[1] and "side books 340" in f._said[1]


def test_f1_avail_at_or_below_the_plan_line_no_booked_room_the_hard_budget_follows_the_measured_room(monkeypatch):
    """free 1300, floor 400, side books 340: ~560 MiB are usable. The book's cap is the plan line, avail (960) sits BELOW it, ``cap_b < avail`` is False -- the measured branch still runs, but ``avail``
    stays what the allocator shows (the Hauptverteiler is asked with it): the LEDGER side of the hard budget is lifted and fit_rows' soft plan line widens to it when the page clears it."""
    monkeypatch.setattr(cf, "plan_line_mib", lambda: 1024)
    led = _overbooked_ledger()
    assert led.hard_room_mib(cf.CHUNK_HOLD_NAME) <= 0
    f_old, rows_old = _no_room_decide(monkeypatch, 1300, 0, measured=False)
    avail_old = f_old._avail
    assert avail_old // MIB <= 1024 and rows_old <= 128, (avail_old // MIB, rows_old)    # the old clamp: the page
    f, rows = _no_room_decide(monkeypatch, 1300, 0, measured=True)
    room = 1300 - 340 - int(led.floor_mib())
    assert rows >= 256, (rows, rows_old)
    assert _need_mib(f, rows) <= room + 1e-6                                    # never above the measured room
    assert f._avail == avail_old                                                # NOT raised: the household is asked with the allocator's own figure
    assert "the plan line is a target" in f._said[1]


def test_f1_a_page_that_does_not_fit_the_measured_room_is_not_widened_and_avail_stays(monkeypatch):
    """The Hauptverteiler's soft path must not be handed a free that the page does not fit: need(page) > room -> the chunk stays at the page, avail is not raised, the ask lends as before."""
    monkeypatch.setattr(cf, "plan_line_mib", lambda: 1024)
    led = _overbooked_ledger()
    f_old, rows_old = _no_room_decide(monkeypatch, 775, 0, measured=False)
    f, rows = _no_room_decide(monkeypatch, 775, 0, measured=True)               # room = 775 - 340 - 400 = 35 MiB < need(page) (~42 MiB)
    assert _need_mib(f, f.page) > 775 - 340 - int(led.floor_mib())
    assert rows == rows_old == f.page and f._avail == f_old._avail


def test_f1_a_card_without_room_above_its_floor_stays_at_the_page(monkeypatch):
    monkeypatch.setattr(cf, "plan_line_mib", lambda: 1024)
    led = _overbooked_ledger()
    f, rows = _no_room_decide(monkeypatch, 700, 0, measured=True)               # 700 - 340 - 400 < 0
    assert rows <= 128 and f._avail // MIB <= 1024
