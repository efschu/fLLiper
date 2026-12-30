# SPDX-License-Identifier: Apache-2.0
"""FORMHP-SOFT-LINE-REST: a wide prompt pass is held against the card's own reading, and what stays free beside it is what such passes ever took over their booking -- not 400 MiB, not the book's room, not a gigabyte.

The Qwen, 24.12.2026 (start 16h): 131 of 718 widths were narrower than the prompt with 1 024 MiB left beside the pass; 63 of them would have saved a pass at the hard line, had the width been asked. Over the planner and
the card of test_formhp_soft_line_1224. CPU only."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

import test_formhp_soft_line_1224 as SL
import test_formhp_took_price_1224 as TP
from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_vram_ledger as VL
from flliper.srt import formhp_vram_rest as R
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
MIB = 1 << 20
_as_the_operation = SL._as_the_operation


@pytest.fixture(autouse=True)
def _rest(monkeypatch):
    monkeypatch.delenv(CF.SOFT_REST_ENV, raising=False)
    monkeypatch.setattr(R, "no_second_try_mib", lambda: 56.0)
    monkeypatch.setattr(R, "_begun_with", lambda: 44.0)                                    # 100 MiB stay free
    R.reset_for_tests()
    CF.PASS_LESS.clear()
    CF.PASS_LESS.update(n=0, low_mib=None)
    yield
    R.reset_for_tests()


def _line(rows):
    return 300.0 + 0.25 * int(rows)


def _planner(monkeypatch, free, book=None, bookings=0.0, reserve=0.0):
    """A planner whose decision has just read the card: ``free`` MiB at the driver, ``bookings`` that come in this step, the user's ``reserve``, ``book`` = the book's room."""
    w = SL.World(monkeypatch, 130, 8000.0, price_of=_line)
    f = w.fit
    f._avail = int((free - bookings - reserve) * MIB)
    f._meas_room = int(max(0.0, free - bookings - reserve - 400.0) * MIB)
    f._hard_b = int((free if book is None else book) * MIB)
    return f


NEED = _line(12032)                                                                        # five passes for 60 000 rows instead of six of 11 264


@pytest.mark.parametrize("spare, want", [(0, 12032), (-1, 11264), (300, 12032), (4000, 15040)])
def test_the_pass_that_just_fits_and_the_one_that_does_not(monkeypatch, spare, want):
    f = _planner(monkeypatch, NEED + 100 + spare)
    rows, note = f._pass_less(11264, 60000, f._avail, f.demand_fit())
    assert rows == want and (f"soft-line 11264 -> {want} rows (reads 60000 in {-(-60000 // want)} pass(es) instead of 6" in note) == (want > 11264)
    monkeypatch.setenv(CF.SOFT_REST_ENV, "0")
    f.sample, f.demand_points = (14784, 1), []
    assert f._pass_less(11264, 60000, f._avail, f.demand_fit())[0] == (12032 if spare >= 300 else 11264)        # the line of before: 400 free


def test_what_torch_holds_unused_counts_as_far_as_the_book_has_it(monkeypatch):
    """A pass gets torch's unused blocks back in front of it; the driver does not count them as free. Without the book's word for them they are not there (a cache nobody can reach took a card to 1 MiB once)."""
    f = _planner(monkeypatch, 1000.0, book=NEED - 300)                                     # 1 000 free, the rest of it in torch's cache: 400 + the book's room - 100 = the need
    f._avail = int((NEED + 3000) * MIB)
    assert f._pass_less(11264, 60000, f._avail, f.demand_fit())[0] == 12032
    f._hard_b = int((NEED - 301) * MIB)
    assert f._pass_less(11264, 60000, f._avail, f.demand_fit())[0] == 11264
    R.note_pass(12032, 3308.0, 3308.0 + 544.0)                                             # a rest above near-OOM binds there, too: 600 instead of 400
    f._hard_b = int((NEED + 199) * MIB)
    assert f._pass_less(11264, 60000, f._avail, f.demand_fit())[0] == 11264
    f._hard_b = int((NEED + 200) * MIB)
    assert f._pass_less(11264, 60000, f._avail, f.demand_fit())[0] == 12032


def test_the_books_peaks_that_do_not_come_in_this_pass_make_it_no_narrower(monkeypatch):
    f = _planner(monkeypatch, NEED + 100, book=1190)
    assert f._pass_less(11264, 60000, f._avail, f.demand_fit())[0] == 12032
    monkeypatch.setenv(CF.SOFT_REST_ENV, "0")
    f.sample, f.demand_points = (14784, 1), []
    assert f._pass_less(11264, 60000, f._avail, f.demand_fit())[0] == 11264


@pytest.mark.parametrize("bookings, reserve", [(256.0, 0.0), (0.0, 1000.0), (256.0, 1000.0)])
def test_what_runs_beside_it_and_the_users_reserve_are_taken_off(monkeypatch, bookings, reserve):
    f = _planner(monkeypatch, NEED + 100 + bookings + reserve, bookings=bookings, reserve=reserve)
    assert f._pass_less(11264, 60000, f._avail, f.demand_fit())[0] == 12032
    f = _planner(monkeypatch, NEED + 99 + bookings + reserve, bookings=bookings, reserve=reserve)
    assert f._pass_less(11264, 60000, f._avail, f.demand_fit())[0] == 11264


def test_a_pass_over_its_booking_narrows_the_next_ones_by_so_much(monkeypatch):
    f = _planner(monkeypatch, NEED + 100 + 200)
    assert f._pass_less(11264, 60000, f._avail, f.demand_fit())[0] == 12032
    R.note_pass(12032, 3308.0, 3308.0 + 244.0)                                             # 244 over: 300 have to stay from now on, and they do
    assert f._pass_less(11264, 60000, f._avail, f.demand_fit())[0] == 12032
    R.note_pass(12032, 3308.0, 3308.0 + 245.0)
    assert f._pass_less(11264, 60000, f._avail, f.demand_fit())[0] == 11264


def test_where_the_widest_pass_saves_none_no_price_is_asked(monkeypatch):
    """Every card stands while the width is searched; on a prompt of 220 000 tokens the second search took 3 to 5 ms in front of every pass and mostly found that nothing is saved."""
    f = _planner(monkeypatch, NEED + 4000)
    known = min(int(f.cap), f._soft_rows())
    asked = []
    price = f._need_fn(f.demand_fit())
    monkeypatch.setattr(f, "_need_fn", lambda hull: (lambda r: asked.append(int(r)) or price(r)))
    saves = 0
    for rows in (4096, 7808, 11264, known - f.page):
        for n in range(rows + 1, 130000, 977):
            del asked[:]
            got = f._pass_less(rows, n, f._avail, f.demand_fit())[0]
            if -(-n // known) >= -(-n // rows):
                assert got == rows and not asked, (rows, n)
            else:
                assert asked and got >= rows, (rows, n)                                    # .. and where one may be saved it is searched as before
                saves += got > rows
    assert saves > 20


def test_the_comparison_with_the_line_of_before_is_a_line_now_and_then(monkeypatch):
    f = _planner(monkeypatch, NEED + 100)
    f.sample, f.demand_points = (14784, 1), []
    said = ["by the line of before" in f._pass_less(11264, 60000, f._avail, f.demand_fit())[1] for _ in range(70)]
    assert said == [i < 8 or i == 63 for i in range(70)] and CF.PASS_LESS["n"] == 70


def test_the_line_says_what_the_line_of_before_would_have_given(monkeypatch):
    f = _planner(monkeypatch, NEED + 100)
    f.sample, f.demand_points = (8192, 1), []
    _rows, note = f._pass_less(11264, 60000, f._avail, f.demand_fit())
    assert "by the line of before 11264 rows in 6, so far 5 passes instead of 6" in note and "pass rest 100 MiB = 56 without a second try + 44 over a booking" in note
    f = _planner(monkeypatch, NEED + 400)
    f.sample, f.demand_points = (14784, 1), []
    _rows, note = f._pass_less(11264, 60000, f._avail, f.demand_fit())
    assert "by the line of before 12032 rows in 5, so far 10 passes instead of 11" in note  # where the old line gives the same it says so


def test_the_decision_reads_the_card_and_asks_so(monkeypatch):
    """Through the real decision: the reading of the card less near-OOM (with the user's reserve) is what the pass is held against, plus what the measured rest is smaller."""
    monkeypatch.setattr(VL, "card_floor_mib", lambda default: 1400)                        # the user keeps 1 000
    w = TP._world(monkeypatch, free=6000.0, book=2190.0)
    monkeypatch.setattr(CF, "user_reserve_bytes", lambda: 1000 * MIB)
    monkeypatch.setattr(CF, "_switch", lambda name, *a, _r=CF._switch: True if name == "FLLIPER_FORMHP_CHUNK_FIT_SIDE_BOOK" else _r(name, *a))
    f = w.fit
    f.decide(1, first_rem=60000)
    assert f._meas_room == (6000 - 1400) * MIB
    assert f._over_hard(rows=16384) == f._over_hard() == (6000 - 1000 - 100) * MIB
    f._hard_b = 1190 * MIB                                                                 # the book holds peaks that are not there
    assert f._over_hard(rows=16384) == (6000 - 1000 - 100) * MIB
    monkeypatch.setenv(CF.SOFT_REST_ENV, "0")
    assert f._over_hard(rows=16384) == 1190 * MIB


@pytest.mark.parametrize("family, asked", [("qwen", True), ("ml5", True), ("ml5-exl3", False)])
def test_a_model_that_starts_without_the_soft_line_never_asks_it(monkeypatch, family, asked):
    """The 422B starts with FLLIPER_FORMHP_SOFT_LINE=0 (formhp_model_switches): no width, no loan and no kept pool of it is held against what this rule allows. The 95B has been measured with it."""
    from flliper.srt.formhp_model_switches import DEFAULTS

    w = TP._world(monkeypatch, free=3000.0, book=1190.0)
    monkeypatch.delenv(CF.SOFT_LINE_ENV, raising=False)
    for k, v in DEFAULTS[family].items():
        monkeypatch.setenv(k, v)
    seen, real = [], CF.ChunkFit._over_hard
    monkeypatch.setattr(CF.ChunkFit, "_over_hard", lambda self, *a, **k: seen.append(1) or real(self, *a, **k))
    for i, rest in enumerate((25, 835, 4000, 14000, 60000)):
        w.fit.decide(i + 1, first_rem=rest)
        w.fit.note_forward(i + 1, w.fit.last_width)
    assert bool(seen) == asked and w.fit._soft_rows() == (16384 if asked else 0)


def test_the_switch(monkeypatch):
    from flliper.srt.environ import envs
    from flliper.srt.formhp_pf2b_switches import NAMES

    assert CF.SOFT_REST_ENV in NAMES and envs.FLLIPER_FORMHP_SOFT_LINE_REST.get() is True and CF.soft_rest_on()
    f = CF.ChunkFit(16384, 64)
    assert f._soft_rows() == 16384
    monkeypatch.setenv(CF.SOFT_REST_ENV, "0")
    assert not CF.soft_rest_on() and f._soft_rows() == CF.SMALL_PASS_ROWS
