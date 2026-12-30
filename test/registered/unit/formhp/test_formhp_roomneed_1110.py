# SPDX-License-Identifier: Apache-2.0
"""formhp-roomneed-1110 (CPU only): the chunk room is priced for the width the pass can really RUN, not for the wish.

Befund (7xc4e 184343): every follow-up chunk asked 'need=16290 rows=16384' (the wish) while the pass ran 5568-9984 rows; the room went 6738 -> 9243 -> 11749 beside a
need of ~6200 (room/need median 1.58), slots/layer 123 -> 35-45, host_slots 3371 -> 254, recovery 1-3 min. The kept pass pool (PFPOOL 2872 MiB) counted ~307 MiB because kept_credit() of a
width above the lend's widest pass is the WIDEN credit. Pinned: the ask names min(wish, the width the ceiling can pay) -- never below rows_fit or one page --, the pool credit is looked up for
that width, the lend is the need of THAT width, the S4a cut and its held-room rule are untouched, the switch off restores the wish.
"""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_vramhaus_1108 as vt  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    # review 1112 EVEN: kein EVENWIDTH-Pin mehr noetig. Diese Tests rufen room() ohne first_rem auf (kein Forecast im Harness);
    # _haus_even_rows laesst bei first_rem None die entschiedene Breite unveraendert (Schutz), also preisen sie wie zuvor die
    # Wunschbreite. Die EVEN-Breite selbst steht in test_formhp_roomalias_runwidth_1111.py.
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    vh.reset_for_tests()
    cf.LONGREST_EP.clear()
    cf.LONGREST_EP["on"] = False
    yield
    vh.reset_for_tests()
    cf.LONGREST_EP.clear()
    cf.LONGREST_EP["on"] = False


def _fit(monkeypatch, slots_boot, avail_mib=1170, pool_free_mib=0):
    f, ex = vt._room_fit(monkeypatch, avail_mib=avail_mib, pool_free_mib=pool_free_mib)
    ex.arena.slots_boot = slots_boot          # a small arena: its ceiling pays less than the 16384-row wish
    asks = []
    orig = f._haus_ask

    def spy(hh, ex_, held, need_bytes, rows, credit_rows=None, **kw):   # (**kw: the a3width line adds rows_fit)
        asks.append((int(need_bytes) // MIB, int(rows), None if credit_rows is None else int(credit_rows)))
        return orig(hh, ex_, held, need_bytes, rows, credit_rows=credit_rows, **kw)

    monkeypatch.setattr(f, "_haus_ask", spy)
    return f, ex, asks


def test_the_ask_names_the_width_the_ceiling_can_pay_not_the_wish(monkeypatch):
    f, ex, asks = _fit(monkeypatch, slots_boot=40)       # ceiling ~ 85 % of 40 x 127 MiB: far below the 5115 MiB of 16384 rows
    ceil_b = cf.room_ceiling_bytes(ex)
    run = f._rows_for_extra(ceil_b - 0, 16384)
    assert 64 <= run < 16384, run
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    need_mib, rows, credit_rows = asks[0]
    assert rows == run and need_mib >= vt._need(run) // MIB and credit_rows == run
    assert need_mib < vt._need(16384) // MIB                                # NOT the wish
    assert f.run_width_cuts == 1 and ex.transient <= ceil_b


def test_a_wish_the_ceiling_can_pay_is_asked_as_it_is(monkeypatch):
    f, ex, asks = _fit(monkeypatch, slots_boot=175)
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    assert asks[0][1] == 16384 and getattr(f, "run_width_cuts", 0) == 0


def test_the_cut_never_goes_below_the_width_that_fits_as_it_is(monkeypatch):
    f, ex, _asks = _fit(monkeypatch, slots_boot=40)
    assert f._haus_run_rows(16384, ex, 0, 6000) >= 6000
    assert f._haus_run_rows(16384, ex, 0, 0) >= f.page


def test_the_held_room_is_part_of_the_ceiling_budget(monkeypatch):
    f, ex, _asks = _fit(monkeypatch, slots_boot=40)
    ceil_b = cf.room_ceiling_bytes(ex)
    w_free = f._haus_run_rows(16384, ex, 0, 64)
    w_held = f._haus_run_rows(16384, ex, ceil_b - 100 * MIB, 64)         # only 100 MiB of the ceiling are left to lend
    assert w_held <= w_free


def test_mutant_the_switch_off_asks_the_wish_again(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_RUNWIDTH", "0")
    f, ex, asks = _fit(monkeypatch, slots_boot=40)
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    assert asks[0][1] == 16384 and getattr(f, "run_width_cuts", 0) == 0


def test_the_lend_follows_the_run_width_need_so_the_room_never_outgrows_it(monkeypatch):
    f, ex, asks = _fit(monkeypatch, slots_boot=40)
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    need_run = vt._need(asks[0][1])
    lack = need_run - (f._avail - cf.plan_line_mib() * MIB)
    assert ex.transient < max(0, lack) + 2 * 127 * MIB                  # room <= need - free (+ slot rounding), not the ceiling
    assert ex.transient > 0


# --- review BLOCK: held room + F5-1 net sizing must not take ``held`` twice -------------------------------------------------------------


def _standing_second_pass(monkeypatch, slots_boot=40):
    f, ex, asks = _fit(monkeypatch, slots_boot=slots_boot)
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)          # pass 1: the room lands (held > 0)
    held1 = int(ex.transient)
    assert held1 > 0
    hh = vh.get(0)
    hh.pass_end(True, event=2, room_mib=held1 / MIB)                                  # the next pass is admitted: the room STANDS
    assert hh.state == vh.STANDING
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)          # pass 2 over the real pass_start
    return f, ex, asks, hh, held1


def test_a_standing_room_is_sized_net_so_the_run_width_does_not_count_held_twice(monkeypatch):
    f, ex, asks, hh, held1 = _standing_second_pass(monkeypatch)
    ceil_b = cf.room_ceiling_bytes(ex)
    run_net = f._rows_for_extra(ceil_b, 16384)                                        # the grant can deliver the whole ceiling on top of the free
    run_add = f._rows_for_extra(max(0, ceil_b - held1), 16384)                        # the additive form: held counted a second time
    assert run_add < run_net, "the scenario must show the double count (held > 0 and the ceiling binds)"
    need_mib, rows, credit = asks[1]
    assert rows == run_net, (rows, run_net, run_add)


def test_the_grant_covers_the_run_width_and_decide_does_not_refit_narrower(monkeypatch):
    f, ex, asks, hh, held1 = _standing_second_pass(monkeypatch)
    need_mib, rows, _credit = asks[1]
    plan_mib = cf.plan_line_mib()
    free_plan = max(0.0, f._avail / MIB - plan_mib)
    T = float(hh._last_target)                                                        # the household's room total for pass 2 (net: need - free - pool)
    assert need_mib <= free_plan + T + 127 + 1, (need_mib, free_plan, T)              # the grant pays the ask (slot rounding up)
    # the width the card pays AFTER the grant (decide's re-fit: avail above the plan line + the granted room) is not narrower than the ask
    assert f._rows_for_extra(int(T * MIB), 16384) >= rows


def test_a_room_that_does_not_stand_keeps_the_additive_form(monkeypatch):
    f, ex, asks = _fit(monkeypatch, slots_boot=40)
    ceil_b = cf.room_ceiling_bytes(ex)
    held = ceil_b // 2
    hh = vh.get(0) or vh.arm(0, 32607, plan_line_mib=float(cf.plan_line_mib()), hard_floor_mib=400.0)
    assert hh.state != vh.STANDING
    add = f._haus_run_rows(16384, ex, held, 64, hh)
    assert add == f._haus_run_rows(16384, ex, held, 64, None) == max(64, min(16384, f._rows_for_extra(ceil_b - held, 16384)))
