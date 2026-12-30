# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (FORMHP-TOOK-PRICE): a short pass is priced by what such passes took in this run.

Start 16h (d31ce7837c), 24.12.2026, the agent set's first round: nine questions of 996 to 2 277 new tokens, nine loans of 762 to 1 524 MiB of the 5090's expert rows, 110 to 190 ms a pass for the
experts that had left for them. 25 passes of that run were priced at 1 497 MiB on average and took 643, none more than its price. Over the hard line lay 1 066 to 1 552 MiB in front of the nine.

Here: the table with the real price functions; the reading of a pass as the run's own lines have it; and the nine questions over the REAL width decision, room decision, household and ceiling (the rig of
test_formhp_soft_line_1224, a card that is a sum)."""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

import test_formhp_soft_line_1224 as SL
from flliper.srt import formhp_boot_measure as BM
from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_pf2b_switches as SW
from flliper.srt import formhp_pfpool as PP
from flliper.srt import formhp_vram_haus as VH
from flliper.srt import formhp_vram_ledger as VL
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=25, suite="base-a-test-cpu")
_as_the_operation = SL._as_the_operation
MIB, ROOM = 1 << 20, CF.TOOK_ROOM // (1 << 20)
#: rows, MiB of the pool the pass made, MiB it took beside it (FORMHP-PFPOOL PASS; 996 rows run without a pool: FORMHP-PF-LAYERMEM peak_over_start)
BOOT = ((2112, 898, 106), (2048, 914, 364))
ROUND = ((2028, 502, 322), (996, 0, 340), (2277, 816, 198), (1246, 474, 82), (1730, 404, 252), (1120, 338, 158), (2221, 514, 276), (1041, 268, 162), (1922, 540, 320))
TOOK = {r: p + b for r, p, b in BOOT + ROUND}


def old(rows):
    """The run's price, MiB: "demand 0.56 MiB/row x 1.25 + 256 + ring 168" up to 1 023 rows, "booked_line=1038+0.1676*rows" and 276 outside from there on; 54 MiB of K/V staging."""
    r = int(rows)
    return 84.0 if r <= 64 else (478.0 + 0.70 * r if r < 1024 else 1368.0 + 0.1676 * r)


@pytest.fixture(autouse=True)
def _empty(monkeypatch):
    monkeypatch.delenv(CF.TOOK_ENV, raising=False)
    monkeypatch.delenv(CF.SMALL_PASS_ROWS_ENV, raising=False)
    monkeypatch.setattr(CF, "_took_context", lambda rows: 0)
    monkeypatch.setattr(CF, "ring_bytes", lambda rows: max(2, int(rows) // 512) * 32 * 2764800)      # (as it books it: groups of 32 experts)
    monkeypatch.setattr(CF, "ring_second_bytes", lambda rows: 0)                         # (the run's model sends nothing ahead: test_formhp_took_second_1229)
    CF._CEIL_FREE_HIST.clear()
    CF.TOOK.clear(), CF.TOOK_SEED.clear()
    yield
    CF.TOOK.clear(), CF.TOOK_SEED.clear()


def _note(*passes, cold=True):
    for r, pool, beside in passes:
        CF.note_took(r, None if pool is None else pool * MIB, beside * MIB, cold=cold)


def _price(rows, before=5000):
    return CF.took_price_bytes(rows, before * MIB) / MIB


# ---------------------------------------------------------------------------------------------------------------------------------------------- the table
def test_without_three_measured_passes_the_old_price_stands():
    assert _price(1246) == 5000
    _note((1246, 474, 82), (1120, 338, 158))
    assert _price(1246) == _price(1100) == 5000
    _note((1300, 312, 166))
    assert _price(1246) == _price(1100) == 474 + 166 + ROOM                              # the most of each, pool and the rest, of all three -- not the dearest pass alone
    assert _price(1100, before=690) == 690                                               # the old price where it is the smaller one ..
    assert _price(1100, before=600) == 474 + 82 + ROOM                                   # .. but nobody books less than one of them took in all
    assert _price(1300) == 5000 and _price(1537) == 5000 and _price(4097) == 5000 and _price(64) == 5000          # no wider one was measured; the wide passes and the decode window have their own prices


def test_a_wider_pass_bounds_a_narrower_one_and_a_dear_narrow_one_every_wider():
    _note(*BOOT, (2028, 502, 322))
    assert _price(1000) == 914 + 364 + ROOM                                              # nobody of this width yet: what three wider ones took is enough for it
    assert _price(2300) == 5000                                                          # one pass of 2 112 rows says too little about its class, and nobody ran wider
    _note((2221, 514, 276), (2277, 816, 198))
    assert _price(2300) == 914 + 364 + ROOM and _price(2816) == 5000                     # never under what a narrower one took
    _note((700, 1500, 0))
    assert _price(700) == _price(512) == _price(2300) == 1500 + 364 + ROOM and _price(700, before=1000) == 1500 + ROOM and _price(512, before=1000) == 1000


def test_a_pass_without_cold_experts_says_nothing_about_the_ring():
    """3 045 rows each: three passes without a cold expert, then one with 78."""
    _note((3045, 702, 512), (3045, 702, 530), (3045, 738, 510), cold=False)
    assert _price(3045) == pytest.approx(738 + 422 + 530 + ROOM, abs=1) and _price(3045) >= 1124 + 476       # (the fourth took 1 600: with their pools alone it had been priced at 1 332)
    _note((3045, 1124, 476))
    assert _price(3045) == pytest.approx(1160 + 530 + ROOM, abs=1)                       # .. and that one had 78 of them: the next may have more
    _note((3045, 1300, 476))
    assert _price(3045) == 1300 + 530 + ROOM and _price(3045, before=1500) == 1776 + ROOM


def test_a_pass_that_takes_more_than_any_before_prices_the_next_at_once(caplog):
    _note((1246, 474, 82), (1120, 338, 158), (1300, 312, 166))
    with caplog.at_level("INFO"):
        CF.note_took(1200, 900 * MIB, 700 * MIB, (1216, 704 * MIB))
    text = caplog.records[-1]
    assert text.levelname == "WARNING" and "took 1600 MiB" in text.getMessage() and "priced at 704 for 1216 rows: MORE than its price" in text.getMessage() and CF.TOOK_STATS["over"] >= 1
    assert _price(1246, before=1000) == 1600 + ROOM                                      # above the price of before, too: nobody books less than what was taken
    assert _price(3000, before=1000) == 1600 + ROOM and _price(700, before=1000) == 1000
    CF.TOOK.clear()
    _note((1246, 900, 700))
    assert _price(1246, before=1000) == 1600 + ROOM                                      # and one pass is enough for that direction


def test_among_small_passes_each_width_has_its_own_bound(monkeypatch):
    """The hull over this run's small passes stands above every one of them, width by width; a class of widths would price 320 rows like 448. And it is a bound: above the price of before where they took more."""
    monkeypatch.setattr(CF, "small_measured_bytes", lambda r: (100 + r) * MIB if r <= 960 else None)
    _note((300, 330, 0), (320, 340, 0), (448, 540, 0))
    assert _price(320, before=450) == 450 and _price(320, before=390) == 420 and _price(448, before=700) == 540 + ROOM
    assert _price(1000, before=390) == 540 + ROOM                                        # no hull there: the most a narrower one took


def test_every_pass_has_its_line(caplog):
    with caplog.at_level("INFO"):
        CF.note_took(1246, 474 * MIB, 82 * MIB, (1536, 1651 * MIB))
        CF.note_took(1500, None, 230 * MIB, (1536, 1651 * MIB), cold=False)
        CF.note_took(48, 0, 10 * MIB)
        CF.note_took(9000, 2000 * MIB, 0)
    said = [r.getMessage() for r in caplog.records if "FORMHP-TOOK-PRICE" in r.getMessage()]
    assert len(said) == 2 and "a pass of 1246 rows took 556 MiB (pool 474 anew + beside 82), priced at 1651 for 1536 rows" in said[0] and "not in force: 1 of 3 passes" in said[0] and "pool kept + beside 230, no cold expert)" in said[1]


def test_a_kept_pool_says_nothing_about_a_need_but_what_lies_beside_it_counts():
    _note((1246, None, 82), (1120, None, 158), (1200, None, 700))
    assert _price(1246) == 5000 and CF.took_pool_bytes(1246) is None
    _note((1246, 474, 82), (1120, 338, 158), (1041, 268, 162))
    assert _price(1246) == 474 + 700 + ROOM


def test_the_kept_pool_pays_its_part_of_the_price_and_no_more(monkeypatch):
    monkeypatch.setattr(PP, "kept_credit", lambda rows: 3778 * MIB)
    assert CF._pool_credit(1246) == 3778 * MIB
    _note((1246, 474, 82), (1120, 338, 158), (1300, 312, 166))
    assert CF._pool_credit(1246) == 474 * MIB and CF._pool_credit(9000) == 3778 * MIB
    fit = CF.ChunkFit(16384, 64)
    assert CF.TOOK == {}                                                                 # (a new planner starts without another one's passes)
    _note((1246, 474, 82), (1120, 338, 158), (1300, 312, 166))
    monkeypatch.setattr(CF, "_kv_staging", lambda r: 0)
    assert fit._need_fn(None, live=False)(1280) == (166 + ROOM) * MIB                     # what it takes beside the pool comes from the card, however large the pool is


def test_the_switch_acts_in_the_running_server_and_the_memo_sees_it(monkeypatch):
    fit = CF.ChunkFit(16384, 64)
    monkeypatch.setattr(CF, "_kv_staging", lambda r: 0)
    before = fit._need_fn(None, live=False)(1280)
    _note((1246, 74, 82), (1120, 38, 58), (1300, 12, 66))
    now = fit._need_fn(None, live=False)(1280)
    assert now == (74 + 82 + ROOM) * MIB < before
    monkeypatch.setenv(CF.TOOK_ENV, "0")
    assert fit._need_fn(None, live=False)(1280) == before and CF.took_parts(1280) is None and CF.took_pool_bytes(1280) is None and CF.TOOK_ENV in SW.NAMES
    monkeypatch.setenv(CF.TOOK_ENV, "1")
    assert fit._need_fn(None, live=False)(1280) == now
    _note((1200, 200, 82))
    assert fit._need_fn(None, live=False)(1280) == (200 + 82 + ROOM) * MIB               # .. and every new pass


@pytest.mark.parametrize("lp,peak,want", [
    (dict(rows=2028, pool_start=0, pool_after=502, res_start=45616, own_peak=46440, emptied=0, returned=0), 46440, (502, 322)),
    (dict(rows=1595, pool_start=2120, pool_after=2120, res_start=46744, own_peak=47130, emptied=0, returned=0), 47400, (None, 386)),          # a kept pool; the decision's own peak came before the pass
    (dict(rows=1595, pool_start=2120, pool_after=2200, res_start=46744, own_peak=47130, emptied=0, returned=0), 47130, (None, 386)),          # .. that grew: the growth came from the card as well
    (dict(rows=1246, pool_start=0, pool_after=474, res_start=45000, own_peak=46400, emptied=1, returned=700), 46400, (474, 226)),             # the cache was handed back in front of it: free at the decision
    (dict(rows=1246, pool_start=0, pool_after=474, res_start=45000, own_peak=0, emptied=0, returned=0), 45600, (474, 126)),                   # no watch of its own: the decision's peak
])
def test_the_reading_of_a_pass(monkeypatch, lp, peak, want):
    got = []
    monkeypatch.setattr(CF, "note_took", lambda rows, pool, beside, priced=None, cold=True, second=0, kv=0: got.append((rows, pool, beside, priced)))
    fit = CF.ChunkFit(16384, 64)
    fit._priced_at = (2048, 7)
    fit._note_took_pool({k: v * (1 if k in ("rows", "emptied") else MIB) for k, v in lp.items()}, peak * MIB)
    assert got == [(lp["rows"], None if want[0] is None else want[0] * MIB, want[1] * MIB, (2048, 7))]


@pytest.mark.parametrize("rows,after,beside,staged,priced,staging,took", [
    (2039, 2214, 26, 635, 2263, 97, 1605),                                               # behind 100 000 tokens: the prompt's cells of all layers on the card
    (4039, 2498, 82, 647, 2675, 98, 1933),
    (4090, 1878, 82, 25, 2705, 4, 1935),                                                 # .. and behind none
])
def test_the_keys_and_values_of_the_prompt_are_in_no_figure_of_a_width(monkeypatch, rows, after, beside, staged, priced, staging, took):
    """They are booked by the prompt's length on top of any price: three passes of the 422B, as its log has them. MUTANT (they are left in): 2 039 rows "took" 2 240 MiB, every later pass of up to 4 096 is priced by that, and a short
    one behind a long prompt counts as over a price that was right."""
    monkeypatch.setattr(BM, "note_took", lambda t: None)
    CF.TOOK.clear()
    fit = CF.ChunkFit(16384, 64)
    fit._priced_at, fit._priced_kv = (4096, priced * MIB), staging * MIB
    got, real = [], CF.note_took
    monkeypatch.setattr(CF, "note_took", lambda *a, **k: (got.append((a[3], k["kv"])), real(*a, **k)))
    lp = dict(id=0, rows=rows, pool_start=0, pool_after=after * MIB, res_start=13000 * MIB, own_peak=(13000 + after + beside) * MIB, emptied=0, returned=0)
    over = CF.TOOK_STATS["over"]
    fit._note_took_pool(lp, (13000 + after + beside) * MIB, staged * MIB)
    e = next(x for x in CF.TOOK_EDGES if x >= rows)
    assert CF.TOOK[e][4] == took * MIB and got == [((4096, (priced - staging) * MIB), staged * MIB)] and CF.TOOK_STATS["over"] == over
    fit._note_took_pool(dict(lp, pool_start=after * MIB), (13000 + beside) * MIB, staged * MIB)              # a pool it found: nothing of it is the pass's, nothing is taken off
    assert got[1] == ((4096, priced * MIB), 0) and CF.TOOK[e][4] == took * MIB


@pytest.mark.parametrize("booked, ran, off", [(647, 647, 647), (0, 100, 0), (1, 50, 1), (95, 51, 51)])
def test_no_more_comes_off_than_was_booked(monkeypatch, booked, ran, off):
    """MUTANT (all that ran comes off): 100 MiB nobody had booked are in no price of the next pass either."""
    from flliper.srt import formhp_kvstream as KS

    monkeypatch.setitem(KS._STAGE, "priced", booked * MIB)
    assert CF._staged_booked(ran * MIB) == off * MIB


def test_a_few_rows_do_not_pay_twice_for_the_keys_and_values(monkeypatch):
    """121 rows behind 20 010 tokens of the 422B: 908 MiB, 125 of them the prompt's keys and values. They are on top of every price of a width, with a decision and without. MUTANT (they are left in what the pass took): the next such
    question is priced at 908 + 125 and goes the long way for it."""
    from flliper.srt import formhp_kvstream as KS

    monkeypatch.setattr(BM, "note_took", lambda t: None)
    monkeypatch.setitem(KS._STAGE, "priced", 125 * MIB)
    monkeypatch.setattr(PP, "small_pass_reading", lambda: dict(id=1, rows=121, base_alloc=0, peak_alloc=500 * MIB, base_res=0, peak_res=908 * MIB))
    CF.TOOK.clear()
    fit = CF.ChunkFit(16384, 64)
    fit._small_id0, fit._priced_at, fit._priced_kv = 0, (121, 900 * MIB), 11 * MIB
    got, real = [], CF.note_took
    monkeypatch.setattr(CF, "note_took", lambda *a, **k: (got.append((a[3], k["kv"])), real(*a, **k)))
    fit._note_small_pass(None, None, 0, 121, CF._staged_booked(125 * MIB))
    assert CF.TOOK[128][4] == 783 * MIB and got == [((121, 889 * MIB), 125 * MIB)]
    fit._small_id0 = 0
    monkeypatch.setitem(KS._STAGE, "priced", 0)                                          # nobody had booked them: they stay
    fit._note_small_pass(None, None, 0, 121, CF._staged_booked(125 * MIB))
    assert CF.TOOK[128][4] == 908 * MIB


def test_what_a_pass_without_a_decision_staged_is_not_the_next_ones(monkeypatch):
    """79 rows went without a decision and staged 58 MiB; the pass decided behind them had 647 of its own and was said to have had 705. MUTANT (the look without a pending decision leaves the figure standing)."""
    from flliper.srt import formhp_kvstream as KS

    for k in ("peak", "arena_ran"):
        monkeypatch.setitem(KS._STAGE, k, 0)
    fit = CF.ChunkFit(16384, 64)
    assert fit._last is None
    KS.note_staged(58 * MIB)
    assert fit._collect(None, 1) is True and KS.peek_staged_peak() == 0
    KS.note_arena_made(647 * MIB)
    assert CF._staged_ran() == 647 * MIB


# ------------------------------------------------------------------------------------------------------------------------ the nine questions
def _world(monkeypatch, free=1953.0, book=1190.0):
    """``book`` = the ledger's room for the pass (it holds peaks that are not on the card): 1 190 MiB at every question of the run."""
    monkeypatch.setattr(VL, "hard_room_mib", lambda name: book + (w.ex.transient / MIB if w is not None else 0.0))      # (what the experts lent is the pass's in the book, too)
    CF._CEIL_FREE_HIST.clear()
    w = None
    w = SL.World(monkeypatch, 128, free, price_of=lambda r: CF.took_price_bytes(int(r), int(old(r) * MIB)) / MIB)
    monkeypatch.setattr(CF, "_effective_raw", lambda r, *a, took=True, **k: CF.took_price_bytes(int(r), int(old(r) * MIB)) if took else int(old(r) * MIB))
    return w


def _round(monkeypatch, on, free=1953.0, seen=BOOT, rest="0"):
    monkeypatch.setenv(CF.TOOK_ENV, "1" if on else "0")
    monkeypatch.setenv(CF.SOFT_REST_ENV, rest)                                           # ("0": a width without a measured price against the book's room, as the run had it)
    w = _world(monkeypatch, free)
    w.price_of = lambda rows: TOOK.get(int(rows), old(rows))                             # what the card really loses; ``World.ask`` holds the lowest free against the hard line after every pass
    _note(*seen)
    out = []
    for rows, pool, beside in ROUND:
        widths, loans = w.ask(rows)
        _note((rows, pool, beside))
        out.append((rows, len(widths), sum(loans)))
    return w, out


def test_the_nine_questions(monkeypatch):
    with monkeypatch.context() as m:
        _w, before = _round(m, False)
    assert all(lent or n > 1 for _r, n, lent in before), before                          # as in the run: a loan or a second pass, every one of them
    w, now = _round(monkeypatch, True)
    assert [n for _r, n, _l in now] == [1] * 9 and [r for r, _n, lent in now if lent] == [2028, 2277, 2221], now   # each while fewer than three passes of its width or a wider one had been seen
    w2, again = _round(monkeypatch, True, seen=(*BOOT, *ROUND))
    assert again == [(r, 1, 0) for r, _p, _b in ROUND]                                   # the same nine once more: one pass each, nobody borrows
    item = CF.small_pass_room_mib()
    assert item == _price(2304) == 914 + 364 + ROOM < old(1024) and w2.card.free() - 400.0 >= item - 1e-6      # the next question's place: for 2 304 rows, in fewer bytes than 1 024 cost before
    assert w.lowest >= 400.0 and w2.lowest >= 400.0


def test_against_the_card_alone_some_of_them_need_no_loan(monkeypatch):
    """main-1224 (FORMHP-SOFT-LINE-REST): the prices of before, held against the card's reading with the measured rest: who still borrows misses the bytes, not the book's."""
    _w, before = _round(monkeypatch, False)
    _w, now = _round(monkeypatch, False, rest="1")
    assert sum(1 for _r, _n, lent in now if lent) < sum(1 for _r, _n, lent in before if lent) and [r for r, _n, lent in now if not lent][:2] == [996, 1120] and all(n == 1 for _r, n, _l in now)


def test_what_a_pass_may_take_the_cards_reading_where_its_price_was_measured_else_the_books(monkeypatch):
    monkeypatch.setenv(CF.SOFT_REST_ENV, "0")                                             # (main-1224: every other pass asks the card, too, with the rest that was measured: test_formhp_soft_line_rest_1224)
    fit = CF.ChunkFit(16384, 64)
    monkeypatch.setattr(CF, "lend_keep_oom_step_mib", lambda: 0)
    fit._avail, fit._hard_b, fit._meas_room = 1953 * MIB, 1190 * MIB, 1500 * MIB
    assert fit._over_hard(rows=1280) == fit._over_hard() == 1190 * MIB                    # no pass of this width yet
    _note((1246, 474, 82), (1120, 338, 158), (1041, 268, 162))
    assert fit._over_hard(rows=1280) == 1500 * MIB and fit._over_hard(rows=9000) == fit._over_hard(rows=2048) == fit._over_hard() == 1190 * MIB
    assert fit._over_hard(1700 * MIB, 1280) == 1300 * MIB                                # never more than what the pass can reach
    fit._meas_room = 900 * MIB
    assert fit._over_hard(rows=1280) == 900 * MIB                                        # and the card decides where it has less than the book says
    monkeypatch.setenv(CF.TOOK_ENV, "0")
    assert fit._over_hard(rows=1280) == 1190 * MIB


def test_mutant_held_against_the_books_room_the_measured_questions_borrow_all_the_same(monkeypatch):
    real = CF.ChunkFit._over_hard
    monkeypatch.setattr(CF.ChunkFit, "_over_hard", lambda self, avail=None, rows=None: real(self, avail))
    _w, again = _round(monkeypatch, True, seen=(*BOOT, *ROUND))
    assert [r for r, _n, lent in again if lent] == [2028, 2277, 1730, 2221, 1922]


def test_the_user_s_reserve_stays_free(monkeypatch):
    """A gigabyte of it: the same nine questions, the experts have left it before; no pass takes from it."""
    monkeypatch.setattr(VL, "card_floor_mib", lambda default: 1400)
    w = _world(monkeypatch, free=2953.0, book=2190.0)
    monkeypatch.setattr(CF, "user_reserve_bytes", lambda: 1000 * MIB)
    monkeypatch.setattr(CF, "_switch", lambda name, *a, _r=CF._switch: True if name == "FLLIPER_FORMHP_CHUNK_FIT_SIDE_BOOK" else _r(name, *a))
    _note(*BOOT, *ROUND)
    w.price_of = lambda rows: TOOK.get(int(rows), old(rows))
    w.fit.decide(1, first_rem=2277)
    assert w.fit._meas_room == (2953 - 1400) * MIB and w.fit._over_hard(rows=2304) <= (2953 - 1400) * MIB


def test_the_place_for_the_next_question(monkeypatch):
    w = _world(monkeypatch)
    before = min(CF.SMALL_PASS_ROOM_MAX_MIB, int(old(1024)))
    assert CF.small_pass_room_mib() == pytest.approx(before, abs=1)                      # nothing measured: the place of before
    _note((1246, 474, 82), (1120, 338, 158), (1041, 268, 162))
    assert _price(1024, before=1540) < 800 and CF.small_pass_room_mib() == pytest.approx(before, abs=1)       # .. and it stays until wide ones were seen: the experts would take what the next one borrows again
    _note(*BOOT, (2221, 514, 276), (2277, 816, 198))
    assert CF.small_pass_room_mib() == _price(2304) == 914 + 364 + ROOM                   # three of up to 2 304 rows: their place, in fewer bytes than 1 024 cost before
    _note((2300, 700, 1200))
    assert _price(2304) > CF.SMALL_PASS_ROOM_MAX_MIB
    assert CF.small_pass_room_mib() == CF.SMALL_PASS_ROOM_MAX_MIB                         # one wide pass was dear: the item is as large as it was before, not larger -- and not smaller
    monkeypatch.setenv(CF.SMALL_PASS_ROWS_ENV, "512")
    assert CF.small_pass_room_mib() == int(w.fit._need_fn(w.fit.demand_fit(), live=False)(512)) / MIB           # whoever says a figure gets it
    monkeypatch.delenv(CF.SMALL_PASS_ROWS_ENV)
    monkeypatch.setenv(CF.TOOK_ENV, "0")
    assert CF.small_pass_room_mib() == pytest.approx(before, abs=1)


def test_a_question_that_took_too_much_borrows_the_next_time(monkeypatch):
    w, _now = _round(monkeypatch, True)
    CF.note_took(2277, 1500 * MIB, 900 * MIB, (2304, 1342 * MIB))
    TOOK_BIG = 2400.0
    w.price_of = lambda rows: TOOK_BIG if rows > 2048 else TOOK.get(int(rows), old(rows))
    widths, loans = w.ask(2277)
    assert loans and len(widths) == 1 and w.lowest >= 400.0
    widths, loans = w.ask(1246)
    assert len(widths) == 1 and loans == []                                              # a narrower one is none of its business


# ------------------------------------------------------------------------------------------------------------------------ over a restart
@pytest.fixture
def store(monkeypatch, tmp_path):
    """Two boots' worth of a store: the file is the one of FORMHP-BOOT-MEASURE, written without its side thread."""
    path = str(tmp_path / "formhp-boot-measure.json")
    monkeypatch.setenv("FLLIPER_FORMHP_BOOT_MEASURE_FILE", path)
    monkeypatch.setattr(BM, "_side_job", lambda: False)
    for d in (BM._ACTIVE, BM._PEND, BM._PEND_POOL, BM._PEND_TOOK, BM._POOL_SEEN, BM._SEEN_MAX):
        monkeypatch.setattr(BM, next(k for k, v in vars(BM).items() if v is d), {})

    def boot(tag, key="modell/32607MiB/8seats"):
        CF.TOOK.clear()
        BM.arm(key, chunk_rows=16384, boot=tag, model="m", card_total_mib=32607)
        return CF.arm_took(key)

    return types.SimpleNamespace(path=path, boot=boot)


def test_the_first_question_behind_a_restart_costs_what_the_last_boots_passes_took(store, caplog, monkeypatch):
    with caplog.at_level("INFO"):
        assert "no boot of this model has measured enough" in store.boot("one")
        _note(*BOOT, *ROUND)
        said = store.boot("two")
    assert "11 passes of 1 boot(s) price widths up to 2304 rows from the first question on" in said and "FORMHP-TOOK-PRICE SEED" in caplog.text
    dearer = lambda x: int(x * MIB * CF.TOOK_SEED_MARGIN) / MIB
    assert _price(2277) == _price(2028) == pytest.approx(dearer(914) + dearer(364) + ROOM, abs=0.1) and _price(2816) == 5000
    _note((1246, 474, 82), (1120, 338, 158))
    assert _price(1246) == pytest.approx(dearer(474) + dearer(340) + ROOM, abs=0.1)        # two of its own: with the last boots' (340 = the 996 rows' without a pool)
    _note((1041, 268, 162))
    assert _price(1246) == 474 + 162 + ROOM                                              # three of its own: the last boots are not asked any more
    assert "the last boots' with them" not in caplog.records[-1].getMessage()


def test_a_first_pass_that_takes_more_ends_the_last_boots_say(store, caplog):
    store.boot("one"), _note(*BOOT, *ROUND), store.boot("two")
    before = _price(1246)
    assert before < 1000
    CF.note_took(1300, 1200 * MIB, 900 * MIB, (1344, int(before * MIB)))
    assert CF.TOOK_SEED == {} and "SEED forgotten" in caplog.text and _price(1246) == 5000 and _price(1500, before=1000) == 2100 + ROOM


def test_the_nine_questions_behind_a_restart(store, monkeypatch):
    store.boot("one"), _note(*BOOT, *ROUND), store.boot("two")
    w, now = _round(monkeypatch, True, seen=())
    assert now == [(r, 1, 0) for r, _p, _b in ROUND] and w.lowest >= 400.0


def test_the_store_keeps_eight_boots_each_models_own_and_the_switch_leaves_it_alone(store, monkeypatch):
    for i in range(11):
        store.boot(f"b{i}"), _note((1246, 400 + i, 80), (1120, 300, 150), (1041, 268, 162))
    said = store.boot("last")
    assert "24 passes of 8 boot(s)" in said and CF.TOOK_SEED[1280] == [24, 410 * MIB, 0, 162 * MIB, 490 * MIB]
    assert "no boot of this model" in store.boot("x", key="anderes/32607MiB/8seats") and CF.TOOK_SEED == {}
    monkeypatch.setattr(CF, "_switch", lambda name, *a, _r=CF._switch: False if name == "FLLIPER_FORMHP_PFPOOL_BOOT_SEED" else _r(name, *a))
    assert "nothing is taken over" in store.boot("y") and CF.TOOK_SEED == {}


def test_a_broken_store_is_said_and_the_boot_goes_on(store, monkeypatch):
    store.boot("one"), _note(*ROUND)
    with open(store.path, "w") as f:
        f.write('{"modell/32607MiB/8seats": {"took": {"a": {"by": {"1280": [3, 5]}}, "b": 7, "c": {"by": {"1280": [3, -5, 1, 1, 1]}}}}}')
    assert "no boot of this model" in store.boot("two")
    monkeypatch.setattr(BM, "took_table", lambda *a: 1 / 0)
    assert "could not be read (ZeroDivisionError" in store.boot("three")


def test_the_boot_asks_for_it():
    src = open(os.path.join(os.path.dirname(CF.__file__), "formhp_construct.py"), encoding="utf-8").read()
    assert src.index("_pp_seed.arm_seed(boot.measure_key") < src.index("_cf_seed.arm_took(boot.measure_key)")


def test_mutant_a_price_under_what_was_taken_runs_into_the_hard_line(monkeypatch):
    monkeypatch.setattr(CF, "TOOK_ROOM", -700 * MIB)
    with pytest.raises(AssertionError):
        w, _now = _round(monkeypatch, True, free=1100.0)
        w.price_of = lambda rows: 900.0 if rows > 512 else 84.0
        for r in (2277, 2221, 1922):
            w.ask(r)
