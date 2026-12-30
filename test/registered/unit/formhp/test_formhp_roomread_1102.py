# SPDX-License-Identifier: Apache-2.0
"""formhp-roomread-1102 (T2): the chunk room's ops split by READ (``formhp_room_read``): first lend / top-up / shrink inside a read /
shrink at its end, so a hold across the chunks of one read -- or across reads -- is priced from the boot's own numbers.

Evidence this pins (boot 145213, 558 ``FORMHP-CHUNK-ROOM give`` lines joined to the KV-elastic op before each):
first lend 215 gives 23.6 s, shrink at a read's end 315 gives 12.9 s, grow inside a read 18 gives 2.8 s, shrink inside a read
10 gives 1.0 s -> 3.8 of 40 s are between chunks of ONE read. Log only: no decision reads the ledger.
"""
from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_room_read as rr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MIB = cf.MIB


@pytest.fixture(autouse=True)
def _fresh():
    rr.LEDGER.__init__()
    cf.SWALLOWED.pop("room_read", None)
    yield
    rr.LEDGER.__init__()


def _read(led, t0, first=112.0, topups=(), mid=(), end=(42.0,), gap_to=None):
    """One read: a first lend, top-ups, shrinks inside it, the hand-back's shrinks at remaining 0."""
    t = t0
    led.note(t, True, first, 5000)
    for ms in topups:
        t += 0.5
        led.note(t, True, ms, 3000)
    for ms in mid:
        t += 0.5
        led.note(t, False, ms, 1500)
    for ms in end:
        t += 0.5
        led.note(t, False, ms, 0)
    return t


def test_ops_are_classified_by_read():
    led = rr.ReadLedger()
    _read(led, 0.0, topups=(90.0,), mid=(30.0,), end=(40.0, 25.0))
    assert led.n == {"first": 1, "topup": 1, "mid_shrink": 1, "end_shrink": 2}
    assert led.ms["first"] == 112.0 and led.ms["end_shrink"] == 65.0
    assert led.reads == 1


def test_the_hand_backs_second_step_does_not_open_a_new_read_and_gaps_run_from_the_first_end_shrink():
    led = rr.ReadLedger()
    end1 = _read(led, 0.0, end=(40.0, 25.0))          # the first end shrink at t=0.5, the second at 1.0
    _read(led, 3.5)                                     # the next read opens 3.0 s after the FIRST end shrink
    assert led.reads == 2 and led.gaps == [3.0]
    assert end1 == 1.0 or end1 > 0


def test_the_hours_shape_between_reads_dominates():
    """215 first lends / 315 end shrinks vs 18 top-ups / 10 mid shrinks, at the measured per-op ms."""
    led = rr.ReadLedger()
    t = 0.0
    for i in range(215):
        topups = (153.0,) if i < 18 else ()
        mid = (100.0,) if i < 10 else ()
        end = (41.0,) if i < 100 else (41.0, 41.0)
        t = _read(led, t + 10.0, first=110.0, topups=topups, mid=mid, end=end)
    s = led.summary()
    assert s["reads"] == 215 and s["n"]["first"] == 215
    assert s["n"]["topup"] == 18 and s["n"]["mid_shrink"] == 10
    assert s["n"]["end_shrink"] == 100 + 2 * 115
    assert s["between_share"] > 0.9
    assert abs(s["within_read_ms"] - (18 * 153.0 + 10 * 100.0)) < 1e-6


def test_the_price_terms_are_the_measured_ones():
    assert rr.MS_PER_COLD == pytest.approx(0.0532)
    led = rr.ReadLedger()
    _read(led, 0.0)
    s = led.summary(cold_lent=478.0, cold_free=256.0, cold_frac=0.87)
    assert s["decode_extra_cold_per_round"] == 222.0
    assert s["decode_ms_lost_per_round_lent"] == pytest.approx(222.0 * 0.0532, abs=0.01)   # +11.8 ms on a ~50 ms round
    assert s["avoided_ms_per_hold"] == 112.0 + 42.0


def test_one_line_per_period_naming_the_split(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_READ_LINE_S", "300")
    led = rr.ReadLedger()
    with caplog.at_level(logging.INFO, logger=rr.logger.name):
        assert led.note(0.0, True, 100.0, 5000) is None          # the period starts here
        assert led.note(10.0, False, 40.0, 0) is None
        line = led.note(301.0, True, 100.0, 5000)
    assert line is not None and line.startswith("FORMHP-ROOM-READ reads=2 ")
    assert "first=2/200 ms" in line and "end_shrink=1/40 ms" in line and "between reads" in line
    assert any("FORMHP-ROOM-READ" in r.message for r in caplog.records)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_READ_LINE_S", "0")
    assert rr.ReadLedger().note(0.0, True, 1.0, 1) is None and rr.ReadLedger().note(1e6, False, 1.0, 0) is None


def test_chunkfit_notes_every_landed_change_and_the_ledger_never_decides(monkeypatch):
    """The real ``ChunkFit.room``: a lend, a decode-protect shrink inside the read, the hand-back at remaining 0 -- noted by kind;
    the room's own numbers are what they were without the ledger (it only logs)."""
    from flliper.srt import formhp_kv_elastic as KE

    calls = []

    class Ex:
        transient = 0
        k = 124
        arena = types.SimpleNamespace(mapped=lambda k: 40000 * MIB, slots_boot=132)

        def set_transient(self, n):
            calls.append(n // MIB)
            self.transient = n
            return types.SimpleNamespace(ms=77.0, converted=0)

    ex = Ex()
    monkeypatch.setattr(KE, "installed", lambda: ex)
    monkeypatch.setattr(cf, "plan_need_bytes", lambda rows: int((1000 + 0.36 * rows) * MIB))
    monkeypatch.setattr(cf, "room_linger_s", lambda: 0.0)
    fit = cf.ChunkFit(16384, 64)
    fit._avail = 3000 * MIB
    fit.room(64, 90000)                                   # the first lend
    assert calls and calls[-1] > 0
    fit.room(64, 90000, decoding=True)                    # decode-protect: a shrink with the read still open (remaining > 0)
    fit._room_said = None
    assert rr.LEDGER.n["first"] == 1 and rr.LEDGER.n["mid_shrink"] == 1
    ex.transient = 2000 * MIB
    fit._room_said = None
    fit.room(16384, 0)                                    # the idle hand-back: remaining 0
    assert rr.LEDGER.n["end_shrink"] >= 1 and rr.LEDGER.ms["first"] == 77.0


def test_a_failing_ledger_is_swallowed_and_named(monkeypatch):
    monkeypatch.setattr(rr.LEDGER, "note", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    fit = cf.ChunkFit(16384, 64)
    fit._note_read(0, 100, types.SimpleNamespace(ms=1.0), 5000, False)       # must not raise
    assert cf.SWALLOWED.get("room_read") == 1


def test_both_landing_sites_note_and_no_decision_reads_the_ledger():
    import inspect

    src = inspect.getsource(cf.ChunkFit.room)
    assert src.count("self._note_read(") == 2                 # the main landing and the partial-grow landing
    assert "formhp_room_read" not in src and "LEDGER" not in src
    for name in ("room", "_room_saves", "_room_topup", "room_balance", "decide"):
        assert "formhp_room_read" not in inspect.getsource(getattr(cf.ChunkFit, name)), name
