# SPDX-License-Identifier: Apache-2.0
"""ds41-1228: the 5090's book says "over the card" where it is, and nowhere else.

DeepSeek-V4.1, start 49: 178 lines "OVERBOOKED", none of them memory that was not there. The cases are those lines' own scopes, on a book of that start (32 282 MiB of entries, the pass's post of 4 200 and the allocator
cache's of 1 044 among them; 243 MiB of small scopes; 32 607 on the card):

  * 141 of them, twice a pass by 14 and by 302 MiB: the landing buffers of the partners' answers, booked as they came and in the pass's price already;
  * a short pass beside lent rows, by 701 to 1 001: what it takes was put down to the rows;
  * 33 back in a decode, by 378 and 801: lent rows the lend had MEASURED room for, in posts booked at a peak the decode does not reach.

What is over the card stays over the card: rows without a measured room, a pass beyond its post and the cache's, landing buffers without a pass.
"""
from __future__ import annotations

import logging
import os
import random
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

from test_formhp_passpost_1219 import CHUNK, KEPT, TOTAL, _led, _quiet_env, _said  # noqa: F401
from test_formhp_vramledger_1029 import _store, roomy_card  # noqa: F401 -- (_store autouse)
from flliper.srt import formhp_vram_ledger as vl
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")
POST, CACHE, REST, SMALL = 4200, 1044, 32282 - 4200 - 1044, 243


@pytest.fixture
def book(caplog):
    caplog.set_level(logging.WARNING)
    led = _led(REST, POST)
    led.book("allocator cache", CACHE, "serve")
    led.post("small scopes", SMALL)
    assert led.booked_mib("serve") == 32282 + SMALL and not _said(caplog)
    led.said = lambda: _said(caplog)
    led.lines = lambda **scopes: [led.hold({"kept": KEPT, "chunk": CHUNK, "rows": vl.LEND_ROWS_SCOPE}[k], v, lent=True) for k, v in scopes.items()]
    return led


@pytest.mark.parametrize("kept, chunk, land", [(3284, 1471, (96, 384)), (3108, 746, (352,)), (2870, 1553, (416,)), (0, 3229, (352,)), (3550, 766, (416,))])
def test_the_answers_that_land_are_in_the_pass_s_price(book, kept, chunk, land):
    posts = book.booked_mib("serve")
    book.lines(kept=kept, chunk=chunk)
    before = book.booked_mib("serve")
    for mib in land:
        book.post(vl.LAND_SCOPE, mib)
        assert book.booked_mib("serve") == before
    assert not book.said() and before == min(TOTAL, posts + max(0, kept + chunk - POST))      # (beyond its post a pass takes what the plan leaves of the card, 82 MiB, then the cache's post)
    assert book.hard_room_mib(vl.LAND_SCOPE) >= chunk >= land[-1]        # and that is where their room is asked for (it was "room -318 MiB < need 96 MiB")
    book.lines(chunk=0)                                                  # the pass is over, an answer still lands: it counts for itself
    assert book.hard_room_mib(vl.LAND_SCOPE) < 0
    assert book.booked_mib("serve") == posts + land[-1]
    book.lines(chunk=100)                                                # never more than the pass's hold has left
    assert book.booked_mib("serve") == posts + land[-1] - 100
    book.post(vl.LAND_SCOPE, 0)
    assert book.booked_mib("serve") == posts


@pytest.mark.parametrize("rows, chunk, land", [(3812, 1374, 96), (4659, 746, 0), (4659, 965, 0)])
def test_a_short_pass_beside_lent_rows(book, rows, chunk, land):
    book.rows_room(5460)
    book.lines(rows=rows, chunk=chunk)
    if land:
        book.post(vl.LAND_SCOPE, land)
    assert not book.said() and book.booked_mib("serve") <= TOTAL
    book.lines(chunk=chunk + CACHE + POST)                               # .. but one that needs more than the posts it may stand in is named
    assert book.said() and book.booked_mib("serve") > TOTAL


@pytest.mark.parametrize("rows, over", [(4659, 377), (5082, 800)])
def test_rows_in_what_was_measured_free_are_no_overbooking(book, rows, over):
    book.lines(rows=rows)                                                # nobody measured anything: over the card, as said
    assert f"by {over} MiB" in book.said()[0]
    n = len(book.said())
    book.lines(rows=0)
    book.rows_room(5460)
    book.lines(rows=rows)
    assert book.booked_mib("serve") == TOTAL and len(book.said()) == n    # all of the card is given away, and not more
    book.rows_room(rows - 100)                                           # rows beyond the measured room are named again
    book.lines(rows=rows)
    assert book.booked_mib("serve") > TOTAL


def test_rows_fill_the_plan_s_air_first():
    """The 422B, 27.12.: 3 416 MiB lent on a post of 2 574 beside a cache that stood full. The rows stand where the plan leaves room, and the book has them on top: used and booked agree."""
    led = _led(26000, 2574)
    led.book("allocator cache", 1044, "serve")
    led.rows_room(3416)
    led.hold(vl.LEND_ROWS_SCOPE, 3416, lent=True)
    assert led.booked_mib("serve") == 26000 + 1044 + 3416


def test_the_book_never_says_less_than_what_stands_there():
    """Whatever stands beside whatever: what goes beyond the pass's post is in the book whole, or the card is full in it. Over the card it says only what no post at a peak can hold: the cache's for a pass, for rows
    none but a measured room."""
    rng = random.Random(1228)
    seen = {"room": 0, "full": 0, "over": 0}
    for _ in range(600):
        rest, post, cache = rng.randrange(24000, 30000), rng.randrange(0, 6000), rng.choice((0, 400, 1044))
        rows, kept, chunk = rng.choice((0, rng.randrange(0, 7000))), rng.choice((0, rng.randrange(0, 4000))), rng.randrange(0, 5000)
        led = _led(rest, post)
        if cache:
            led.book("allocator cache", cache, "serve")
        measured = rng.choice((0, rng.randrange(0, 8000)))
        led.rows_room(measured)
        for k, v in ((vl.LEND_ROWS_SCOPE, rows), (KEPT, kept), (CHUNK, chunk)):
            led.hold(k, v, lent=True)
        beyond = max(0, rows + kept + chunk - post)
        whole, got = rest + post + cache + beyond, led.booked_mib("serve")
        rows_beyond = max(0, rows - post)
        held = min(cache, beyond - rows_beyond) + (rows_beyond if rows <= measured else 0)
        assert got == pytest.approx(whole if whole <= TOTAL else max(TOTAL, whole - held)), (rest, post, cache, rows, kept, chunk, measured)
        seen["room" if whole <= TOTAL else "full" if got == TOTAL else "over"] += 1
    assert min(seen.values()) > 30, seen


def test_the_lend_says_what_it_measured(monkeypatch):
    from flliper.srt import formhp_lend_rows as LR
    from test_formhp_k48_lend_height_1222 import _Arena

    seen = []
    monkeypatch.setattr(vl, "rows_room", lambda mib: seen.append(("room", mib)))
    monkeypatch.setattr(vl, "hold", lambda name, mib, **k: seen.append((name, mib)))
    monkeypatch.setattr(LR, "_kv_index_idle_mib", lambda: 60.0)
    z = LR.LendRows(_Arena(), pass_post_mib=4200.0)
    z.pass_post_mib = 5460.0                                             # measured since (``measure_room`` / ``_beside_a_decode_mib``)
    z._book()
    assert seen == [("room", 5520.0), (vl.LEND_ROWS_SCOPE, 0.0)]         # before the rows
    monkeypatch.undo()
    monkeypatch.setitem(vl._CARD, "ledger", types.SimpleNamespace())     # a stand-in without the notion
    vl.rows_room(100.0)
    monkeypatch.setitem(vl._CARD, "ledger", None)
    vl.rows_room(100.0)
