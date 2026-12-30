# SPDX-License-Identifier: Apache-2.0
"""formhp-pfbundle2-1103 (strand 4; decision):
the fixed cost is the CAP of a bundle hold, the hold runs only while the measured
arrival rate of small prompts beside a decode pays it (lambda x fixed_ms >= 1), and the release lands at the cap, not one
scheduler pass after it.

RED on fa861408e with 230ao3's numbers (boot ..._fa861408ee_1103_011415, FORMHP-PF-BUNDLE): 3 holds, 0 joins, waited
1332 / 1373 / 1544 ms against fixed 1113 / 1028 / 970 ms -- phase-choice HARM (queue_wait p90 1229 / max 1523 ms)."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import logging
import types

import pytest

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_pfbundle_effect as PE
from flliper.srt import formhp_scheduler_hooks as H

FIXED = 1028.0   # 230ao3 release


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF_BUNDLE", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_BUNDLE_ADAPTIVE", raising=False)
    monkeypatch.setattr(CF, "chunk_fixed_ms", lambda points=None: FIXED)


_N = {"i": 0}


def _req(new: int = 194, cached: int = 30000):
    _N["i"] += 1
    return types.SimpleNamespace(origin_input_ids=list(range(cached + new)), prefix_indices=list(range(cached)),
                                 rid=f"r{_N['i']}")


def _sched(queue=None, running: int = 1, seats: int = 6):
    s = types.SimpleNamespace(waiting_queue=list(queue or []), chunked_req=None,
                              running_batch=types.SimpleNamespace(reqs=[object()] * running))
    s.get_num_allocatable_reqs = lambda bs: seats
    return s


def _arrive(s, t, n=1):
    """n small prompts arrive and are admitted at once (the queue empties again): only the arrival process is fed."""
    for _ in range(n):
        s.waiting_queue.append(_req())
    H._pf_arrivals(s).observe(s, s.waiting_queue, 6720, t)
    s.waiting_queue.clear()
    H._pf_arrivals(s).observe(s, s.waiting_queue, 6720, t)


def test_230ao3_unmeasured_rate_goes_at_once():
    s = _sched([_req()])
    assert H.pf_bundle_hold(s, 320, now=100.0) is False           # was: held 1373 ms for nobody
    assert getattr(s, "_pf_bundle_t0", None) is None


def test_sparse_arrivals_do_not_pay_a_hold():
    s = _sched()
    for i in range(5):
        _arrive(s, 100.0 + 5.0 * i)                                # one small prompt every 5 s: lambda x 1028 ms = 0.21
    s.waiting_queue.append(_req())
    assert H.pf_bundle_hold(s, 6720, now=120.1) is False
    assert "lambda_x_fixed=0.2" in H._pf_arrivals(s).describe(120.1, FIXED)


def test_dense_arrivals_hold_and_a_stopped_stream_no_longer_does():
    s = _sched()
    for i in range(6):
        _arrive(s, 100.0 + 0.3 * i)                                # every 300 ms: lambda x 1028 = 3.4 -> hold
    s.waiting_queue.append(_req())
    assert H.pf_bundle_hold(s, 6720, now=101.8) is True
    s2 = _sched()
    for i in range(6):
        _arrive(s2, 100.0 + 0.3 * i)
    _arrive(s2, 160.0)                                             # then 58 s of silence: the gap enters the EMA
    s2.waiting_queue.append(_req())
    assert H.pf_bundle_hold(s2, 6720, now=170.0) is False          # 0.8 x ~300 + 0.2 x 58500 ms -> lambda x fixed << 1
    assert H._pf_arrivals(s2).rate_per_ms(170.0) * FIXED < 1.0


def test_the_release_lands_at_the_cap_not_one_pass_after(monkeypatch):
    """230ao3: the check came only at the next _get_new_batch_prefill_raw -- +219 / +345 / +574 ms past the cap. With 400-ms
    passes the hold ends at the last check before the cap."""
    monkeypatch.setattr(H._PfArrivals, "rate_per_ms", lambda self, t: 1.0)   # a partner always expected: only the cap decides
    s = _sched([_req()])
    assert H.pf_bundle_hold(s, 6720, now=100.0) is True
    assert H.pf_bundle_hold(s, 6720, now=100.4) is True       # first interval: 400 ms measured from here on
    assert H.pf_bundle_hold(s, 6720, now=100.8) is False      # 800 + 400 >= 1028: released at 800 ms, not at 1200


def test_effect_line_saved_minus_waited(monkeypatch):
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    t = {"now": 1000.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    fe.reset_for_tests()
    fe.tick()
    PE.note_release(1373.0, 0, FIXED, overshoot_ms=345.0, reason="timeout")    # 230ao3: a hold for nobody
    PE.note_skip("rate")
    t["now"] += fe.window_s() + 1.0
    ln = [x for x in fe.tick() if f"name={PE.NAME} " in x][0]
    assert "verdict=HARM" in ln and "holds=1 joins_per_hold=0" in ln and "overshoot_ms_max=345" in ln and "skipped_by=rate:1" in ln
    PE.note_release(400.0, 1, FIXED, reason="full")                             # one partner spares a chunk: +628 ms
    t["now"] += fe.window_s() + 1.0
    ln = [x for x in fe.tick() if f"name={PE.NAME} " in x][0]
    assert "verdict=OK" in ln and "released_by=full:1" in ln
    fe.reset_for_tests()


def test_switch_off_keeps_the_plain_cap_wait(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_BUNDLE_ADAPTIVE", "0")
    s = _sched([_req()])
    assert H.pf_bundle_hold(s, 6720, now=100.0) is True       # unmeasured rate, but the gate is off: the old hold


# ------------------------------------------------------------------------------------------ pfbundle3 (delta review B, 1103)
def _dense(s):
    for i in range(6):
        _arrive(s, 100.0 + 0.3 * i)


def test_released_at_the_first_small_partner_and_its_wait_counts(monkeypatch, caplog):
    """lambda x F >= 1 is the threshold for 'wait until the first join, then go' -- so the hold goes at the first small partner;
    the effect line charges the partner's own wait too."""
    seen = []
    monkeypatch.setattr(PE, "note_release", lambda w, j, f, **k: seen.append((w, j, k.get("join_wait_ms"), k.get("reason"))))
    s = _sched()
    _dense(s)
    s.waiting_queue.append(_req())
    assert H.pf_bundle_hold(s, 6720, now=102.0) is True
    s.waiting_queue.append(_req())                      # a small partner arrives
    H._pf_arrivals(s).observe(s, s.waiting_queue, 6720, 102.2)
    with caplog.at_level(logging.INFO, logger=H.logger.name):
        assert H.pf_bundle_hold(s, 6720, now=102.25) is False
    line = [r.getMessage() for r in caplog.records if "FORMHP-PF-BUNDLE release" in r.getMessage()]
    assert line and "reason=join" in line[0] and "joins=1" in line[0]
    w, j, jw, why = seen[-1]
    assert j == 1 and why == "join" and abs(w - 250.0) < 1e-6 and abs(jw - 50.0) < 1e-6


def test_a_long_newcomer_is_no_join(monkeypatch):
    seen = []
    monkeypatch.setattr(PE, "note_release", lambda w, j, f, **k: seen.append((j, k.get("reason"))))
    s = _sched()
    _dense(s)
    s.waiting_queue.append(_req())
    assert H.pf_bundle_hold(s, 6720, now=102.0) is True
    s.waiting_queue.append(_req(new=8000, cached=0))    # fills the chunk alone: "long", not a bundle gain
    assert H.pf_bundle_hold(s, 6720, now=102.2) is False
    assert seen[-1] == (0, "long")


def test_arrivals_in_the_same_pass_give_no_zero_gap():
    s = _sched()
    _arrive(s, 100.0, n=5)                               # five seen in one pass
    _arrive(s, 100.0, n=3)
    a = H._pf_arrivals(s)
    assert a.arrivals == 8 and a.gaps == 0 and a.rate_per_ms(100.5) is None


def test_a_quiet_stretch_without_decode_ages_the_rate():
    """Delta review MED: after a burst, a stretch without decode dropped the gap and kept the burst's pace -- the next small prompt was
    held to the cap (the 230ao3 class). The arrival process is measured with or without decode now."""
    s = _sched(running=0)                                # nothing decodes
    for i in range(6):
        _arrive(s, 100.0 + 0.05 * i)                     # a burst
    _arrive(s, 140.0)                                    # 40 s later, still no decode
    s.running_batch = types.SimpleNamespace(reqs=[object()])
    s.waiting_queue.append(_req())
    assert H.pf_bundle_hold(s, 6720, now=140.5) is False   # 0.8 x ~50 + 0.2 x 40000 ms -> lambda x F << 1


def test_a_failing_census_never_stops_the_admission(monkeypatch):
    def _boom(self, *a, **k):
        raise RuntimeError("census")

    monkeypatch.setattr(H._PfArrivals, "observe", _boom)
    s = _sched([_req()])
    assert H.pf_bundle_hold(s, 6720, now=100.0) is False   # unmeasured -> go; no exception into the scheduler
