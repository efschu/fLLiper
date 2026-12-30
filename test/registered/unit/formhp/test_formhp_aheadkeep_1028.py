# SPDX-License-Identifier: Apache-2.0
"""formhp-aheadkeep-1028: a KV-AHEAD target keeps the copies of its near-cold band -- no copy-down / RESERVE release ping-pong
beside the decode. CPU only.

formb155 (c771eb0a5, roomstand) and formb156 (72410cec5): with no long prefill pending the STANDING room keeps a KV-AHEAD target
for good. Its victims are re-picked by heat every AHEAD_REFRESH_S; a victim that slid one rank out of the coldest n_drop lost
the release protection (``_ahead_protected`` = holder rows of the CURRENT victims only), the RESERVE release took its copy after
hold_s=5, and when it slid back the copy-down wrote it again. formb156 ``boot_..._72410cec58_1028_185531``:
``FORMHP-KV-AHEAD copy rows=123..159 mib=324..419 ms=300..375`` once a second (642 jobs in 12 min; formb154 b9ac7eed6: 68 in
its whole boot) and ``FORMHP-KVELASTIC RESERVE release rows=224..392`` every 5 s (total_rows 18098 -> 18633 in 10 s; formb155
2098 jobs, 58547 rows released). py-spy TP0 (30 s): 75 ``formhp-kv-ahead`` threads, 1298 samples (~22 % of a core in
the scheduler's process), ahead_tick 2.7 % of the scheduler thread. Decode fresh bs6 38.7 ms (formb154 36.1, formb135 35.9),
s_rest +1.9 ms, door/peer wait +1.9 ms.

Pinned (CPU only, one file, plain pytest, never -n):

  * repro: a standing target, the release after the hold, then a small heat shift inside the cold band -- the old code
    released the band's copies and started a copy-down for the expert that slid in; now its copy stands, the pump says ready;
  * a copy OUTSIDE the band is still released (the host RAM holds only the band, ``FLLIPER_FORMHP_KV_AHEAD_KEEP_BAND``);
  * ``FLLIPER_FORMHP_KV_AHEAD_KEEP_BAND=1`` = the band is the victims (the old protection);
  * the victims (what the grow demotes) are unchanged: the coldest n_drop.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_roomstand_1028 as RS  # noqa: E402
from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _knobs(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.setattr(ke, "ahead_on", lambda: True)
    monkeypatch.setattr(ke, "ahead_sync_max", lambda: 0)
    monkeypatch.setattr(ke, "room_hold_s", lambda: 10.0)
    monkeypatch.setattr(ke, "AHEAD_ROOM_STEP", 1)
    monkeypatch.setattr(CF, "effective_need_bytes", lambda rows, *a, **k: int(rows) // 10)
    for k in ("FLLIPER_FORMHP_KV_ROOM_STANDING", "FLLIPER_FORMHP_KV_ROOM_STANDING_S", "FLLIPER_FORMHP_KV_AHEAD_KEEP_BAND"):
        monkeypatch.delenv(k, raising=False)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


#: hostram's fake heat for experts 0..5 (host): coldest first e1 (1), e3 (2), e5 (3), e4 (7), e2 (8), e0 (9)
HEAT = [9, 1, 8, 2, 7, 3, 0, 0, 0, 5, 6, 4]


def _standing(w, t):
    return ke.ahead_tick(RS._sched(), w.ex, RS._MS, RS._CEN, now=t)


def _released_after_hold(w):
    ex = w.ex
    ex.release_reserve(now=101.0, hold_s=5.0, every_s=0.0)
    return ex.release_reserve(now=107.0, hold_s=5.0, every_s=0.0)


def _shift(w, heat):
    h = np.array([heat] * w.L, np.float64)
    w.ex.heat = lambda: h


def test_repro_formb156_a_heat_shift_inside_the_band_neither_releases_nor_copies_again():
    """RED on the old code: the standing target (k=4: victims e1, e3 per layer) protected only e1/e3's copies -- the release
    took e5's (rank 3), and when e5 slid below e3 the pump started a copy-down for it (one per refresh, for good)."""
    w = RS._world()
    ex = w.ex
    _standing(w, 100.0)
    assert ex._ahead is not None and ex._ahead.get("standing") and ex.k == 6
    assert ex._victims_for(4) == {0: [1, 3], 1: [1, 3]}
    rep = _released_after_hold(w)
    for l in range(w.L):  # the band (coldest 2 x n_drop = e1, e3, e5, e4) kept its copies; e2 / e0 went back to the OS
        assert set(RS._copies(ex, l)) == {1, 3, 5, 4}, (l, RS._copies(ex, l))
    assert rep["rows"] == 4
    jobs = ex.counters["ahead_jobs"]
    _shift(w, [9, 1, 8, 2, 7, 1.5, 0, 0, 0, 5, 6, 4])  # e5 slides below e3: the victims become e1, e5
    did = _standing(w, 100.0 + ke.AHEAD_REFRESH_S + 9.0)
    assert ex._ahead["victims"] == {0: [1, 5], 1: [1, 5]}
    assert did == "ready" and ex.counters["ahead_jobs"] == jobs  # e5's copy stands: nothing is copied again


def test_a_copy_outside_the_band_is_released_and_a_band_of_one_is_the_old_protection(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_AHEAD_KEEP_BAND", "1")
    w = RS._world()
    ex = w.ex
    _standing(w, 100.0)
    rep = _released_after_hold(w)
    for l in range(w.L):
        assert set(RS._copies(ex, l)) == {1, 3}, (l, RS._copies(ex, l))
    assert rep["rows"] == 8


def test_the_band_follows_the_victim_count_and_never_exceeds_the_host_experts(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_AHEAD_KEEP_BAND", "10")
    w = RS._world()
    ex = w.ex
    _standing(w, 100.0)
    rep = _released_after_hold(w)
    assert rep["rows"] == 0  # 10 x 2 victims > 6 host experts: every host expert's copy is in the band
    assert ex._ahead["victims"] == {0: [1, 3], 1: [1, 3]}  # what the grow demotes is still the coldest n_drop
    assert ke.ahead_keep_band() == 10.0
    monkeypatch.setenv("FLLIPER_FORMHP_KV_AHEAD_KEEP_BAND", "0.5")
    assert ke.ahead_keep_band() == 1.0  # below 1 the band would drop victims: never
    monkeypatch.setenv("FLLIPER_FORMHP_KV_AHEAD_KEEP_BAND", "x")
    assert ke.ahead_keep_band() == 2.0
