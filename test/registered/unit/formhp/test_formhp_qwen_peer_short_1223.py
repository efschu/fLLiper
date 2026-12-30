# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223: a partner card that lacks a few MiB no longer sends every prefill into pieces of 64 rows -- nor, since 26.12., into pieces of 1 024.

Device 23.12.2026 (92787686a3): "peer1 binds 64 rows (free 517 + trimmable 112 - HARD line (soft fallback: the plan line gives < 1 page) = 229 MiB; measured price 235 + 0.0391
MiB/row; room: staging 8 MiB (cap 1 of ring 64 x 7.91) + row term to the knee 2048; BELOW ONE PAGE: runs one page". 14 MiB were missing: 215 tok/s instead of ~4000. The way out that was
there -- the card lends the tail of its experts -- was asked for 658 MiB (up to the 1-GB plan line) and refused at every pass: 193 of 242 victims without a home.

  * those numbers, and 94602ccf9b's (free 334 + trimmable 91 MiB, 138 above the line are missing: 5 937 tokens took four passes instead of one): every width, said aloud -- the card computes one
    sub-chunk at a time, so a narrower pass takes as much but for its rows;
  * 80 MiB less, and 97 less: every width as well (v100-1226: half a sub-chunk and one page until then, which freed 40 and 80 MiB of 226 and 209);
  * where the rows of a full sub-chunk do not fit with half as much beside them: as wide as they do, and the tail is asked for what the pass lacks above the hard line;
  * the room landed (pool on the board): every width again; a card that said no is not asked again for 10 s;
  * a configured reserve is no room for any of this;
  * MUTANTS: FLLIPER_FORMHP_PEER_SHORT_HALF=0 -> 64 rows, FLLIPER_FORMHP_PEER_ROOM_HARD_LINE=0 -> the ask of 658 MiB."""
from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_peer_vram as pv  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

LINES = dict(plan_mib=1024, hard_mib=400)
#: the 3080s of the device log: what the board showed of card 1
CARD = dict(free=517.0, ret=112.0, a=235.0, b=0.0391, cap=1.0, sblob=7.91, sub=2048.0)


@pytest.fixture
def board(monkeypatch):
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    pv.detach_peer()
    pv.detach_host()
    pv.MEM["cuda"] = None
    pv._SHORT_SAID["n"] = 0
    monkeypatch.setattr(pv, "model_price", lambda: (0.0, 0.0))
    b = types.SimpleNamespace(stats=np.zeros((3, PC.N_ST), dtype=np.float64))
    pv.attach_host(b)
    yield b
    pv.detach_host()


def _put(b, card, pool=0.0, **kw):
    c = dict(CARD, **kw)
    r = b.stats[card]
    r[PC.ST_PV_FREE], r[PC.ST_PV_RET], r[PC.ST_PV_A], r[PC.ST_PV_AMAX], r[PC.ST_PV_B], r[PC.ST_PV_ROUNDS] = c["free"], c["ret"], c["a"], c["a"], c["b"], 8
    r[PC.ST_PV_SUB], r[PC.ST_PV_SBLOB], r[PC.ST_CAP], r[PC.ST_PV_RING], r[PC.ST_PV_LASTMIN], r[PC.ST_PV_PHYS] = c["sub"], c["sblob"], c["cap"], 64, c["free"], 0.0391
    r[PC.ST_PV_POOL] = pool


def _said(caplog, card=1):
    return [r.getMessage() for r in caplog.records if f"SHORT card={card}" in r.getMessage()]


def test_fourteen_mib_short_carries_every_width_and_says_so(board, caplog):
    _put(board, 1)
    _put(board, 2, free=519.0)
    with caplog.at_level(logging.WARNING, logger=pv.logger.name):
        assert pv.cap_rows(16384, 64, **LINES) == (16384, "", None)
    assert "lacks 94 MiB above the hard line" in _said(caplog)[0] and "computes the pass at its full width all the same (16384 rows), 306 MiB stay free" in _said(caplog)[0] and "not booked" in _said(caplog)[0]


@pytest.mark.parametrize("free, ret, lacks, stay", [(355.0, 120.0, 88, 312), (334.0, 91.0, 138, 262)])
def test_the_3080s_of_94602ccf9b_narrow_no_pass(board, caplog, free, ret, lacks, stay):
    for card in (1, 2):
        _put(board, card, free=free, ret=ret, a=0.0)
        board.stats[card][PC.ST_PV_B] = 0.0759
    with caplog.at_level(logging.WARNING, logger=pv.logger.name):
        assert pv.cap_rows(14464, 64, **LINES)[0] == 14464
    assert f"lacks {lacks} MiB" in _said(caplog)[0] and f"{stay} MiB stay free" in _said(caplog)[0]
    w = pv.widths(14464, 64, **LINES)
    assert [w[c]["w"] for c in (1, 2)] == [14464.0, 14464.0]


@pytest.mark.parametrize("free, stay", [(437.0, 226), (420.0, 209)])                 # half a sub-chunk until v100-1226, and one page
def test_eighty_mib_less_narrow_no_pass_either(board, caplog, free, stay):
    _put(board, 1, free=free)
    _put(board, 2, free=519.0)
    with caplog.at_level(logging.WARNING, logger=pv.logger.name):
        assert pv.cap_rows(16384, 64, **LINES) == (16384, "", None)
    assert f"{stay} MiB stay free" in _said(caplog)[0]


def test_where_the_rows_do_not_fit_the_pass_is_as_wide_as_they_do(board, caplog):
    _put(board, 1, free=191.0)                                                       # 60 MiB beside the fixed part: the rows of half a sub-chunk take 40
    _put(board, 2, free=519.0)
    with caplog.at_level(logging.WARNING, logger=pv.logger.name):
        rows, note, binding = pv.cap_rows(16384, 64, **LINES)
    assert (rows, binding) == (1024, "peer1")
    assert "BELOW ITS LINE: runs 1024 rows" in note and "20 MiB stay physically free" in note
    assert "lacks 420 MiB above the hard line" in _said(caplog)[0] and "the pass is cut to 1024 of 16384 rows" in _said(caplog)[0]


def test_between_half_and_a_whole_one_the_line_cuts_nothing_either(board):
    _put(board, 1, free=580.0)                                                       # 49 MiB above the fixed part: 1 216 rows on the hard line, 369 MiB free beside a full sub-chunk
    assert pv.cap_rows(16384, 64, **LINES)[0] == 16384


def test_a_configured_reserve_is_no_room_for_it(board):
    _put(board, 1)
    assert pv.cap_rows(16384, 64, plan_mib=1289, hard_mib=665)[0] == 16384           # a reserve of 265 MiB: 121 beside the fixed part are the pass's
    assert pv.cap_rows(16384, 64, plan_mib=1349, hard_mib=725)[0] == 1024            # ... of 325: 61 are


def test_mutant_without_the_rule_the_cliff_is_back(board, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_SHORT_HALF", "0")
    _put(board, 1)
    rows, note, _binding = pv.cap_rows(16384, 64, **LINES)
    assert rows == 64 and "BELOW ONE PAGE: runs one page" in note


def test_a_card_that_carries_little_above_the_line_is_not_worse_off_than_one_below_it(board):
    _put(board, 1, free=535.0)                                                       # 4 MiB above its fixed part: 102 rows on the line -- the cliff's other edge
    assert pv.cap_rows(16384, 64, **LINES)[0] == 16384


def test_a_stale_figure_is_no_reason_to_go_wide(board, monkeypatch, caplog):
    _put(board, 1)
    board.stats[1][PC.ST_PV_PUB_T] = pv._now() - 10.0 * pv.PUB_STALE_S
    with caplog.at_level(logging.WARNING, logger=pv.logger.name):
        rows, note, _binding = pv.cap_rows(16384, 64, **LINES)
    assert rows == 64 and "STALE" in note and not _said(caplog), "it is old, which says nothing of a post that is missing"


def _rooms(homes):
    return {c: {"lend_ok": True, "ceiling_mib": 4000.0, "targets": [(4, homes)], "move_mib": 2.64} for c in (1, 2)}


@pytest.mark.parametrize("hard", ["1", "0"])
def test_the_tail_is_asked_for_what_the_pass_lacks_not_for_a_gigabyte(board, monkeypatch, hard):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ROOM_HARD_LINE", hard)
    _put(board, 1, free=191.0)
    _put(board, 2, free=193.0)
    vh.reset_for_tests()
    vh.arm(0, 32607, plan_line_mib=1024.0, hard_floor_mib=656.0, clock=lambda: 0.0)
    pw = vh.BOSS.plan_width(14848, 14848, 14848, 64, pv.widths(14848, 64, **LINES), rooms=_rooms(49), host_targets=[(4, 49)])
    assert pw.w > 1024 and set(pw.room_mib) == {1, 2}, pw
    if hard == "1":
        assert pw.room_mib[1] == pytest.approx(420.0, abs=1.5) and pw.room_mib[2] == pytest.approx(418.0, abs=1.5)
    else:
        assert pw.room_mib[1] > 900.0                                                # MUTANT: a corridor of 1 GB -- 242 victims for 49 homes, refused at every pass


def test_both_rules_turn_in_a_running_server():
    from flliper.srt.formhp_pf2b_switches import NAMES

    assert {"FLLIPER_FORMHP_PEER_SHORT_HALF", "FLLIPER_FORMHP_PEER_ROOM_HARD_LINE"} <= set(NAMES)


def test_a_card_that_said_no_is_not_asked_again_at_every_pass(monkeypatch):
    vh.reset_for_tests()
    vh.arm(0, 32607, plan_line_mib=1024.0, hard_floor_mib=656.0, clock=lambda: 0.0)
    asked, now = [], [100.0]
    monkeypatch.setattr(vh.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(vh.BOSS, "peer_room_starter", lambda card, kept, mib: asked.append((card, mib)) or ("193 of 242 victim(s) of the tail have no partner home" if mib > 200 else None))
    for _ in range(50):
        assert vh.BOSS.peer_room_lend(1, {}, 658.0) is False
    assert asked == [(1, 658.0)]
    assert vh.BOSS.peer_room_lend(1, {}, 94.0) is True                               # a room a seventh of that size is another question
    vh.BOSS.peer_room_landed(1, False, "refused by the peer")
    assert vh.BOSS.peer_room_lend(1, {}, 94.0) is False and len(asked) == 2
    now[0] += vh.PEER_ROOM_AGAIN_S + 1.0
    assert vh.BOSS.peer_room_lend(1, {}, 94.0) is True and len(asked) == 3


def test_the_landed_room_gives_every_width_back(board):
    _put(board, 1, pool=127.0)                                                       # one place a layer: 48 x 2.64 MiB in the card's prefill pool
    _put(board, 2, free=519.0, pool=127.0)
    assert pv.cap_rows(16384, 64, **LINES) == (16384, "", None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
