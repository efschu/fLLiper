# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1223 (CPU only; device nacht30): what a wide prefill keeps goes back before the short last piece and before a partner's next round; a dropped pool voids the
low readings; a partner under the hard line says so."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

import inspect
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

import test_formhp_peervram_1102 as P
from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_lend_rows as LR
from flliper.srt import formhp_peer_vram as PV
from flliper.srt import formhp_pfpool as PP
from flliper.srt.layers.moe import formhp_peer_cold as PC

M = CF.MIB
_clean = P._clean


@pytest.fixture(autouse=True)
def _the_422b(monkeypatch):
    monkeypatch.setattr(CF, "saturating_model", lambda: True)              # (these rules are this model's: its plan profile says so)


def test_a_kept_pool_marks_the_last_piece_of_a_long_prompt(monkeypatch):
    monkeypatch.setattr(PP, "on", lambda: True)
    monkeypatch.setattr(PP, "kept_free_bytes", lambda: 3506 * M)
    assert CF._kept_pass_pool() is True
    monkeypatch.setattr(PP, "kept_free_bytes", lambda: 0)
    assert CF._kept_pass_pool() is False
    src = inspect.getsource(CF)                              # the decision: beside a kept pool, under the line, the trim is not left to the side thread
    i = src.index("_long = _long or (_own and int(free) < _line_t and _kept_pass_pool())")
    assert i < src.index("now_please=_long, line=_line_t", i)


def test_a_dropped_pool_voids_the_low_readings(monkeypatch):
    """MUTANT (nacht30): 818 MiB held 13 passes at one row with 5 388 free."""
    monkeypatch.setitem(CF.CACHE_TRIM, "t", -1e9)
    CF._CEIL_FREE_HIST.clear()
    assert CF._ceiling_free_window_min(818 * M, now=1e6) == 818 * M and CF._ceiling_free_window_min(5388 * M, now=1e6 + 2) == 818 * M
    left = [3728.0]
    monkeypatch.setattr(PP, "active", lambda: False, raising=False)
    monkeypatch.setattr(PP, "release", lambda why: left.__setitem__(0, 0.0))
    monkeypatch.setattr(LR, "_kept_pool_mib", lambda: left[0])
    assert LR._drop_kept_pool(3728.0) == 0.0
    assert CF._ceiling_free_window_min(5388 * M, now=1e6 + 3) == 5388 * M


def test_a_partners_cache_goes_back_before_every_round_under_the_line(monkeypatch, caplog):
    c = P.card(monkeypatch, free=614, reserved=1532, allocated=274, returns=1216)
    b = P.board()
    PV.attach_peer(b, 1, "cpu")
    PV.round_start(now=100.0)
    assert c.empties == 1 and c.free == 1830 * M
    c.free, c.reserved, c.returns = 116 * M, 2030 * M, 1714 * M                       # the next round, inside the trim's period
    with caplog.at_level(logging.WARNING, logger=PV.logger.name):
        PV.round_start(now=101.0)
    assert c.empties == 2 and c.free == 1830 * M
    assert "NEAR-OOM" in caplog.text and "free 116 MiB" in caplog.text
    assert b.stats[1, PC.ST_PV_NEAR] == 1 and b.stats[1, PC.ST_PV_LASTMIN] == pytest.approx(116.0) and b.stats[1, PC.ST_PV_NEAR_T] > 0      # "last NEAR-OOM never" no more


def test_a_partner_makes_room_for_the_next_rounds_staging_once_behind_a_prefill(monkeypatch, caplog):
    """MUTANT (nacht30 / 31 / 32): 970 MiB free beside 964 of cache lay above the line, nothing went back, and the next round took its two staging buffers anew: 116 MiB free."""
    c = P.card(monkeypatch, free=970, reserved=1238, allocated=274, returns=922)
    b = P.board()
    PV.attach_peer(b, 1, "cpu")
    PV._P["pf_ran"] = False
    b.stats[1, PC.ST_CAP] = 50.0
    monkeypatch.setitem(PV._P, "sblob", 15.83)
    PV.round_start(now=100.0)                                                          # a decode round: the line as it was
    assert c.empties == 0
    PV.prefill_begin()                                                                 # a prefill round ran
    with caplog.at_level(logging.WARNING, logger=PV.logger.name):
        PV.round_start(now=101.0)
    assert c.empties == 1 and c.free == 1892 * M                                       # 912 + 50 x 15.83 = 1 703 MiB are there before the round
    assert "NEAR-OOM" not in caplog.text
    c.free, c.reserved, c.returns = 970 * M, 1238 * M, 922 * M                          # decode rounds behind it: never round after round
    for i in range(5):
        PV.round_start(now=102.0 + i)
    assert c.empties == 1
    monkeypatch.setitem(PV._P, "sblob", 0.0)                                           # a card without a cold share: the line as it was
    PV.prefill_begin()
    PV.round_start(now=110.0)
    assert c.empties == 1


def test_the_room_for_the_next_staging_hangs_on_the_staging_not_on_the_model(monkeypatch):
    """main-1224: any boot whose partner card stages cold experts itself makes the room once behind a prefill round; one without (the Qwen, the 95B: 0.00 MiB a ring row) is left as it was, above the
    line and below it: there the side thread is asked. MUTANT: the model's name alone decides."""
    from flliper.srt import formhp_side_mem as SM

    asked = []
    monkeypatch.setattr(SM, "request_trim", lambda why, **k: asked.append(why) or True)
    monkeypatch.setattr(CF, "saturating_model", lambda: False)
    c = P.card(monkeypatch, free=970, reserved=1238, allocated=274, returns=922)
    b = P.board()
    PV.attach_peer(b, 1, "cpu")
    PV._P["pf_ran"] = False
    b.stats[1, PC.ST_CAP] = 50.0
    monkeypatch.setitem(PV._P, "sblob", 0.0)
    PV.prefill_begin()
    PV.round_start(now=100.0)
    assert c.empties == 0 and not asked                                                # no staging, above the line: nobody trims
    c.free = 600 * M
    PV.round_start(now=101.0)
    assert c.empties == 0 and asked == ["chunk-fit line"]                              # below it: the side thread, as before
    c.free = 970 * M
    monkeypatch.setitem(PV._P, "sblob", 5.6)                                           # smaller experts, but staged on this card
    PV.round_start(now=102.0)
    assert c.empties == 1 and c.free == 1892 * M


def test_the_lend_books_the_growth_the_second_pass_of_a_prompt_brings(monkeypatch):
    """MUTANT (nacht37): two levels of 284.7 MiB stayed beside a first pass of 3 446 MiB; the second pass grew the pool by 756: 335 MiB free."""
    import types

    lend = types.SimpleNamespace(stopped=None, pass_post_mib=4100.0, level_bytes=284.7 * M, k_boot=0, k_now=0, arena=types.SimpleNamespace(backed_to=0), levels_lendable=lambda: 16,
                                 lent_levels=lambda: 0, levels_for=lambda mib: int(max(0.0, mib) // 284.7))
    monkeypatch.setattr(LR, "_kv_index_idle_mib", lambda: 0.0)
    monkeypatch.setattr(LR, "driver_free_mib", lambda: None)
    keep = lambda need, kept=0.0: LR.LendRows.keep_levels(lend, need, kept)  # noqa: E731
    assert int((4100 - 3446) // 284.7) == 2 and keep(3446.0) == 0
    assert keep(300.0) == int((4100 - 300) // 284.7)                                   # a small pass: nothing grows
    assert keep(600.0, 3700.0) == 0 and keep(100.0, 2000.0) == int(2000 // 284.7)      # inside a kept pool: its growth has been or is in the price
