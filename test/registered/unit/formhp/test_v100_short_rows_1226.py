# SPDX-License-Identifier: Apache-2.0
"""A partner card over its line narrows a prefill pass only as far as the pass's own rows make room (formhp_peer_vram.short_rows).

What a pass takes on a partner card is a fixed part, paid by one row as by sixteen thousand, and a small part a row, up to one sub-chunk. 94602ccf9b decided 254 times for 64 rows, for a card with 262 MiB
beside its fixed part, where a full sub-chunk takes 80; 9e40ed63da, whose K/V page is one row, cut a prompt of 4 870 tokens to one row a pass for a card with 346 MiB beside it, where a full sub-chunk takes 48.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_peer_vram as pv  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

KNEE = 2048


@pytest.fixture
def board(monkeypatch):
    pv.detach_peer()
    pv.detach_host()
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_SHORT_HALF", raising=False)
    sh = PC.create_local(PC.ColdShare.layout_board_only(3))
    pv.attach_host(sh)
    yield sh
    pv.detach_host()


def card(sh, c, *, free, ret=0.0, a=0.0, amax=None, b=0.0391, cap=1, sblob=7.91, rounds=9):
    """What the card said last: its free and trimmable MiB, its measured line, its ring."""
    r = sh.stats[c]
    r[PC.ST_PV_FREE], r[PC.ST_PV_RET] = free, ret
    r[PC.ST_PV_SUB], r[PC.ST_PV_SBLOB], r[PC.ST_PV_PHYS] = KNEE, sblob, b
    r[PC.ST_PV_A], r[PC.ST_PV_B], r[PC.ST_PV_AMAX], r[PC.ST_PV_ROUNDS] = a, b, a if amax is None else amax, rounds
    r[PC.ST_CAP], r[PC.ST_PV_RING] = cap, 64


@pytest.mark.parametrize("have, fixed, b, page, rows", [
    (271, 9, 0.0391, 64, 15936),            # 94602ccf9b: 64 rows, 139 times
    (301, 9, 0.0391, 64, 15936),            # 94602ccf9b: 64 rows, 111 times
    (457, 8, 0.0759, 64, 15936),            # 94602ccf9b, the price of a card that has measured none: 1 792 rows, 225 times
    (1164, 818, 0.0234, 1, 4096),           # 9e40ed63da: one row
])
def test_the_passes_that_were_cut_run_at_their_full_width(have, fixed, b, page, rows):
    assert pv.short_rows(have, fixed, b, KNEE, page, rows) == rows


def test_a_fixed_part_above_all_there_is_cuts_nothing_the_rows_do_not_need():
    assert pv.short_rows(500, 818, 0.0234, KNEE, 1, 4096) == 4096            # no width would be free of the 818: 48 MiB of rows are there
    assert pv.short_rows(40, 818, 0.0234, KNEE, 1, 4096) == int(40 / (1.5 * 0.0234))


def test_where_the_rows_are_the_need_the_width_follows_the_room():
    got = pv.short_rows(100, 9, 0.0759, KNEE, 64, 15936)
    assert got == 768 and got % 64 == 0
    assert 9 + 1.5 * 0.0759 * got <= 100 < 9 + 1.5 * 0.0759 * (got + 64)     # the rows and half of what they take fit, 64 more do not


@pytest.mark.parametrize("page", [1, 64])
def test_more_memory_never_makes_a_pass_narrower_and_none_is_under_64_rows(page):
    last = 0
    for have in range(10, 700):
        n = pv.short_rows(have, 9, 0.0759, KNEE, page, 15936)
        assert n >= last and n >= 64 and n % page == 0, (have, n, last)
        last = n
    assert last == 15936


def test_a_pass_of_fewer_rows_stays_as_it_is():
    assert pv.short_rows(12, 9, 0.3, KNEE, 1, 20) == 20


def test_the_host_plans_the_whole_piece_for_a_card_below_its_line(board):
    card(board, 1, free=271)
    card(board, 2, free=1500)
    rows, note, binding = pv.cap_rows(15936, 64)
    assert (rows, note, binding) == (15936, "", None)


def test_one_row_is_no_piece_on_a_model_whose_page_is_one_row(board):
    card(board, 1, free=561, ret=18, a=2, amax=248, b=0.0234, cap=20, sblob=15.83)      # 248 + 317 of 579 MiB: 14 are left, 48 is what a full sub-chunk takes
    card(board, 2, free=1500)
    rows, note, binding = pv.cap_rows(4096, 1)
    assert binding == "peer1" and 64 <= rows < KNEE and "BELOW ITS LINE" in note, (rows, note)
    card(board, 1, free=561, ret=18, a=2, amax=248, b=0.0234, cap=36, sblob=15.83)      # the staging alone is more than there is: a narrower pass takes it as well
    assert pv.cap_rows(4096, 1)[0] == 4096


def test_the_users_reserve_is_no_room_for_a_pass(board, monkeypatch):
    card(board, 1, free=500)
    card(board, 2, free=9000)
    hard = pv.hard_line_mib()
    assert pv.cap_rows(15936, 64)[0] == 15936
    monkeypatch.setattr(pv, "hard_line_mib", lambda: hard + 420)                        # 420 MiB are to stay free for somebody else: 71 of the 500 are the pass's
    monkeypatch.setattr(pv, "plan_line_mib", lambda: 1024 + 420)
    rows, _note, binding = pv.cap_rows(15936, 64)
    assert binding == "peer1" and rows == int((80 - 7.91) / (1.5 * 0.0391)) // 64 * 64


def test_switched_off_a_short_card_runs_64_rows_as_before(board, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_SHORT_HALF", "0")
    card(board, 1, free=271)
    card(board, 2, free=1500)
    assert pv.cap_rows(15936, 64)[0] == 64
    assert pv.cap_rows(4096, 1)[0] == 64
