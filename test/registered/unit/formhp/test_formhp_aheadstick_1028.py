# SPDX-License-Identifier: Apache-2.0
"""formhp-aheadstick-1028: a STANDING KV-AHEAD target keeps the victims it has copies for -- no copy-down / RESERVE release
pendulum beside a decode without load. CPU only.

formb165 (db57bff9f) bs1 probe without agent load TP0: ``FORMHP-KV-AHEAD copy rows=82..223`` every second,
``FORMHP-KVELASTIC RESERVE release rows=150..295`` every ~5 s (total_mib 17365 -> 19000 in 16 s), ``FORMHP-RESERVE-PIN
rows=3072 gib=7.91`` twice; py-spy TP0 (pyspy_tp0_bs1_165): release_tick -> _release_rows -> _default_unpin / _default_madvise
0.47 ms a round on the scheduler thread; formb169 (1b67d81a2): release_tick 0.59 + ahead_tick 0.61 ms a round. The standing
room's victims are re-picked by heat every AHEAD_REFRESH_S as the coldest n_drop host experts; the cold band's ranks move
with every swap job and a decode's lookups, so an expert without a copy keeps sliding in -- the copy-down writes it, the
release takes the copies that left the band (aheadkeep's band of 2 x n_drop only absorbs shifts inside it).

Pinned (CPU only, one file, plain pytest, never -n):
  * repro: after the release, a heat shift puts an expert without a copy at the coldest rank -- the old pick made it a
    victim and started a copy-down; now the victims stay the band's copied experts, the pump says ready;
  * the victims are still band members (coldest first among the copied) and keep is the band;
  * FLLIPER_FORMHP_KV_AHEAD_STICKY=0 = the old pick; a target that is not standing picks the coldest n_drop as before.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_aheadkeep_1028 as AK  # noqa: E402
import test_formhp_roomstand_1028 as RS  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_knobs = AK._knobs  # same knobs (autouse fixture)

#: e2 (no copy after the release: outside the band) drops to the coldest rank
SHIFT = [9, 1, 0.5, 2, 7, 3, 0, 0, 0, 5, 6, 4]


def _settle(w):
    ex = w.ex
    AK._standing(w, 100.0)
    assert ex._ahead is not None and ex._ahead.get("standing")
    assert ex._ahead["victims"] == {0: [1, 3], 1: [1, 3]}
    AK._released_after_hold(w)
    for l in range(w.L):  # the band (e1, e3, e5, e4) kept its copies, e2 / e0 went back to the OS
        assert set(RS._copies(ex, l)) == {1, 3, 5, 4}, (l, RS._copies(ex, l))
    return ex.counters.get("ahead_jobs", 0)


def test_repro_formb165_a_cold_expert_without_a_copy_does_not_become_a_victim_of_the_standing_target():
    w = RS._world()
    ex = w.ex
    jobs = _settle(w)
    AK._shift(w, SHIFT)
    did = AK._standing(w, 100.0 + ke.AHEAD_REFRESH_S + 9.0)
    # before: victims {l: [2, 1]} and a copy-down of e2 into a released row (FORMHP-RESERVE-PIN pins it again)
    assert ex._ahead["victims"] == {0: [1, 3], 1: [1, 3]}, ex._ahead["victims"]
    assert did == "ready" and ex.counters.get("ahead_jobs", 0) == jobs
    assert ex._ahead["keep"] == {0: [2, 1, 3, 5], 1: [2, 1, 3, 5]}  # keep is the band (heat order)


def test_switch_off_and_a_pending_prefill_pick_the_coldest_as_before(monkeypatch):
    w = RS._world()
    ex = w.ex
    _settle(w)
    AK._shift(w, SHIFT)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_AHEAD_STICKY", "0")
    AK._standing(w, 100.0 + ke.AHEAD_REFRESH_S + 9.0)
    assert ex._ahead["victims"] == {0: [2, 1], 1: [2, 1]}
    monkeypatch.delenv("FLLIPER_FORMHP_KV_AHEAD_STICKY")
    assert ke.ahead_sticky_on()
    ex.ahead_target(4, why="pending", now=100.0 + 2 * ke.AHEAD_REFRESH_S + 20.0, standing=False)
    assert not ex._ahead.get("standing") and ex._ahead["victims"] == {0: [2, 1], 1: [2, 1]}


def test_sticky_victims_are_band_members_coldest_first_and_fill_up_with_the_coldest():
    w = RS._world()
    ex = w.ex
    h = np.array([SHIFT] * w.L, np.float64)
    victims, keep = ex._victim_band(4, 2.0, heat=h, sticky={0: {5, 4}, 1: set()})
    assert keep == {0: [2, 1, 3, 5], 1: [2, 1, 3, 5]}
    assert victims[0] == [5, 2]  # e5 has a copy (in the band), e4 has one too but is outside the band; filled with e2
    assert victims[1] == [2, 1]  # no copies: the coldest n_drop
