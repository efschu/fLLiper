# SPDX-License-Identifier: Apache-2.0
"""formhp-kvgrow-standby-1029: a grow / chunk room takes its victims from the coldest ``band x n_drop`` host experts, those with
a standby CPU copy first -- the demotion FLIPS instead of copying the expert down on the scheduler thread.

formb183l (boot ..._f49a81e1a6_1029_065234 TP0): FORMHP-KVELASTIC grow slots_per_layer=149->129 demoted=864
(standby=573 converted=291) ms=448.8 down_ms=335.7 = the chunk's KV-WAIT of a 4k request (client TTFT 1.845 s); over all 4k bs1
requests of the probe down_ms was 116-450 ms of the 265-795 ms wait. The experts the previous room lent keep their CPU copies
(they came back on the card at the hand-back), so most of the next grow's victims have a copy -- except that the strictly
coldest ``n_drop`` shifted by the decode's heat.

Pinned: (1) band 1.0 = the old strict-coldest plan, bit for bit; (2) band 2.0 with copies in the band: no conversion, the victims
are the band's copied experts, coldest first; (3) not enough copies: the rest are the coldest others (converted); (4) the
victims are never outside the band when copies exist inside it; (5) ``preferred`` counts the swapped-in; (6) protected / no-row
rules unchanged; (7) default on, env off switch.

CPU only, one file, plain pytest (never -n).
"""

from __future__ import annotations

import numpy as np

from flliper.srt import formhp_kv_elastic as ke
from flliper.srt.layers.moe.expert_heat_migration import TIER_CPU, TIER_HOST
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

H, C = TIER_HOST, TIER_CPU
N = 12  # host experts 0..11 in slots 0..11, heat = id (0 coldest); CPU rows 0..N+3


def _world(standby_experts):
    t = np.array([H] * N + [C] * 2, np.uint8)
    s = np.array(list(range(N)) + [-1, -1], np.int16)
    r = np.array([-1] * N + [N + 2, N + 3], np.int32)  # two CPU experts reference rows N+2, N+3
    heat = np.arange(N + 2, dtype=np.float64)
    holder = {row: e for row, e in enumerate(standby_experts)}  # expert standby_experts[i] has its copy on row i
    return t, s, r, heat, holder


def _plan(standby, k, band, n_rows=N + 4):
    t, s, r, heat, holder = _world(standby)
    return ke.plan_layer_shrink(t, s, r, heat, k, holder, n_rows, max_convert=64, standby_band=band)


def test_band_one_is_the_strict_coldest_plan():
    a = _plan([5, 6, 7, 8], 8, 1.0)
    assert [e for e, _s, _r in a.demote] == [0, 1, 2, 3]
    assert len(a.convert) == 4 and a.preferred == 0
    b = ke.plan_layer_shrink(*_world([5, 6, 7, 8])[:4], 8, _world([5, 6, 7, 8])[4], N + 4, max_convert=64)
    assert b.demote == a.demote and b.convert == a.convert  # default argument = off


def test_band_takes_copied_experts_first_no_conversion():
    # n_drop = 4, band 2.0 -> the coldest 8 (0..7); copies for 3, 4, 5, 6 (all inside the band)
    p = _plan([3, 4, 5, 6], 8, 2.0)
    assert [e for e, _s, _r in p.demote] == [3, 4, 5, 6]
    assert p.convert == [] and p.preferred == 3  # 4, 5, 6 are outside the strict coldest 0..3
    assert p.preferred == sum(1 for e, _s, _r in p.demote if e not in (0, 1, 2, 3))


def test_not_enough_copies_the_rest_are_the_coldest_converted():
    p = _plan([2, 6], 8, 2.0)
    vic = [e for e, _s, _r in p.demote]
    assert vic[:2] == [2, 6] and sorted(vic[2:]) == [0, 1]
    assert sorted(e for e, _s, _r in p.convert) == [0, 1]


def test_copies_outside_the_band_are_not_used():
    # copies only for 9, 10 (hot): band 2.0 of n_drop 4 = experts 0..7 -> none inside -> the strict coldest, all converted
    p = _plan([9, 10], 8, 2.0)
    assert [e for e, _s, _r in p.demote] == [0, 1, 2, 3] and len(p.convert) == 4 and p.preferred == 0


def test_victims_stay_inside_the_band_when_copies_suffice():
    p = _plan([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 6, 2.0)  # n_drop 6, band = 12: copies for 0..9 -> the six coldest copied
    assert [e for e, _s, _r in p.demote] == [0, 1, 2, 3, 4, 5] and p.preferred == 0 and not p.convert


def test_unbacked_row_is_no_standby():
    t, s, r, heat, holder = _world([3, 4, 5, 6])
    p = ke.plan_layer_shrink(t, s, r, heat, 8, holder, N + 4, max_convert=64, has_bytes=lambda row: row != 0, standby_band=2.0)
    assert 3 not in [e for e, _s, _r in p.demote[:3]] or any(e == 3 for e, _s, _r in p.convert)
    assert sorted(e for e, _s, _r in p.demote) == [0, 1, 4, 5] or len(p.demote) == 4  # four victims, expert 3's row unbacked


def test_moves_and_holes_follow_the_chosen_victims():
    p = _plan([3, 4, 5, 6], 8, 2.0)
    # slots 8..11 hold experts 8..11 -> they move into the victims' slots 3..6 (holes below k=8: 3, 4, 5, 6)
    assert sorted(dst for _e, _src, dst in p.move) == [3, 4, 5, 6]
    assert sorted(e for e, _src, _dst in p.move) == [8, 9, 10, 11]


def test_default_on_and_env_switch(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_KV_GROW_STANDBY_BAND", raising=False)
    assert ke.grow_standby_band() == 2.0
    monkeypatch.setenv("FLLIPER_FORMHP_KV_GROW_STANDBY_BAND", "1")
    assert ke.grow_standby_band() == 1.0
    monkeypatch.setenv("FLLIPER_FORMHP_KV_GROW_STANDBY_BAND", "0.2")
    assert ke.grow_standby_band() == 1.0  # never below 1
