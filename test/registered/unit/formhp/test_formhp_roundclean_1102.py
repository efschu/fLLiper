# SPDX-License-Identifier: Apache-2.0
"""formhp-roundclean-1102: a round window inside which a side read / side chunk ran is no clean decode-round measurement.

230y restart (boot_..._1102_074700): one round window of 20 rounds held a 4565-row side chunk -- transient 1783 MiB against
109-281 for every clean window. With fewer than 8 values for 6 seats the booking takes the max: CHUNK-FIT booked 1782 MiB "decode
round beside the side read", avail fell to 0 and every pass ran at 64 rows. The close-time check (side read active NOW)
missed it: the side chunk ran inside the window and the read was between chunks at the close."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_pdconc as P
from flliper.srt import formhp_round_transient as RT
from flliper.srt.model_executor import vram_peak_window as vpw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20


class _FakeCuda:
    def __init__(self):
        self.a = self.r = self.pa = self.pr = 0

    def alloc(self, n):
        self.a += n
        self.r = max(self.r, self.a)
        self.pa = max(self.pa, self.a)
        self.pr = max(self.pr, self.r)

    def free(self, n):
        self.a -= n

    def memory_stats(self):
        return {"allocated_bytes.all.peak": self.pa, "reserved_bytes.all.peak": self.pr,
                "allocated_bytes.all.current": self.a, "reserved_bytes.all.current": self.r}

    def reset_peak_memory_stats(self):
        self.pa, self.pr = self.a, self.r

    def mem_get_info(self):
        return (32 << 30) - self.r, 32 << 30


class _Mode:
    def __init__(self, decode):
        self._d = decode

    def is_decode(self):
        return self._d

    def is_extend(self):
        return not self._d

    def is_target_verify(self):
        return False


class _FB:
    def __init__(self, bs=6):
        self.forward_mode = _Mode(True)
        self.batch_size = bs


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_ROUND_CLEAN", raising=False)
    monkeypatch.setattr(vpw, "_enabled", lambda: True)
    monkeypatch.setattr(vpw, "_capturing", lambda cuda: False)
    monkeypatch.setattr(vpw, "_round_every", lambda: 10 ** 9)  # the test closes the windows itself
    import flliper.srt.model_executor.vram_family_census as vfc
    monkeypatch.setattr(vfc, "_rank_of", lambda runner: 0)
    RT.reset_for_tests()
    P.reset_for_tests()
    vpw._STATE.pop("side_dirty", None)
    vpw._STATE["rounds"] = 0
    yield
    RT.reset_for_tests()
    P.reset_for_tests()
    vpw._STATE.pop("side_dirty", None)


def _window(monkeypatch, cu, busy_ticks, transient_mib, busy_at_close=False):
    """Open a round window, tick 20 rounds (``busy_ticks`` of them with a side chunk live), allocate the transient, close."""
    vpw._STATE["start_alloc"] = cu.a
    vpw._STATE["t0"] = None
    cu.reset_peak_memory_stats()
    for i in range(20):
        live = i in busy_ticks
        monkeypatch.setattr(P, "side_chunk_in_flight", lambda live=live: live)
        monkeypatch.setattr(P, "side_read_active", lambda live=live: live)
        vpw.on_forward_end(object(), _FB(), cu) if hasattr(vpw, "on_forward_end") else _tick(cu)
    cu.alloc(transient_mib * MIB)
    cu.free(transient_mib * MIB)
    monkeypatch.setattr(P, "side_read_active", lambda: busy_at_close)
    vpw._close(cu, 0, "round")


def _tick(cu):
    vpw._round_hook(object(), _FB(), cu)


def test_repro_230y_a_side_chunk_inside_the_window_is_not_a_clean_round(monkeypatch):
    cu = _FakeCuda()
    cu.alloc(35000 * MIB)
    # clean windows: 109-281 MiB
    for t in (278, 279, 168, 144, 150, 279, 109, 275, 281):
        _window(monkeypatch, cu, busy_ticks=(), transient_mib=t)
    # the window: a side chunk ran on ticks 3..9, the read was between chunks at the close
    _window(monkeypatch, cu, busy_ticks=range(3, 10), transient_mib=1783)
    assert RT.count() == 9
    assert RT.max_bytes() == 281 * MIB
    assert RT.book_bytes(True, 6) <= 281 * MIB


def test_without_the_fix_the_window_was_noted(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROUND_CLEAN", "0")
    cu = _FakeCuda()
    cu.alloc(35000 * MIB)
    _window(monkeypatch, cu, busy_ticks=range(3, 10), transient_mib=1783)
    assert RT.count() == 1 and RT.max_bytes() == 1783 * MIB


def test_the_close_time_check_still_holds(monkeypatch):
    cu = _FakeCuda()
    cu.alloc(35000 * MIB)
    _window(monkeypatch, cu, busy_ticks=(), transient_mib=900, busy_at_close=True)
    assert RT.count() == 0


def test_the_mark_is_per_window(monkeypatch):
    cu = _FakeCuda()
    cu.alloc(35000 * MIB)
    _window(monkeypatch, cu, busy_ticks=(5,), transient_mib=1500)
    _window(monkeypatch, cu, busy_ticks=(), transient_mib=200)
    assert RT.count() == 1 and RT.max_bytes() == 200 * MIB


def _window_n(cu, rounds, start_extra_mib, peak_extra_mib, end_extra_mib):
    """A round window with ``rounds`` rounds: allocated start, a peak, and what stays allocated at the close."""
    vpw._STATE["start_alloc"] = cu.a
    vpw._STATE["t0"] = None
    vpw._STATE["rounds"] = int(rounds)
    cu.reset_peak_memory_stats()
    cu.alloc(peak_extra_mib * MIB)
    cu.free((peak_extra_mib - end_extra_mib) * MIB)
    vpw._close(cu, 0, "round")


def test_repro_230z2_a_window_of_one_round_is_no_decode_measurement(monkeypatch):
    monkeypatch.setattr(P, "side_read_active", lambda: False)
    cu = _FakeCuda()
    cu.alloc(33139 * MIB)
    _window_n(cu, 1, 0, 2211, 44)  # Start 33139, peak 35350, end 33183
    assert RT.count() == 0


def test_repro_230z2_permanent_growth_in_the_window_is_not_transient(monkeypatch):
    monkeypatch.setattr(P, "side_read_active", lambda: False)
    cu = _FakeCuda()
    cu.alloc(32930 * MIB)
    _window_n(cu, 64, 0, 2034, 1437)  # Start 32930, peak 34964, end 34367
    assert RT.count() == 1 and RT.max_bytes() == (2034 - 1437) * MIB


def test_notaus_keeps_the_old_measure(monkeypatch):
    monkeypatch.setattr(P, "side_read_active", lambda: False)
    monkeypatch.setenv("FLLIPER_FORMHP_ROUND_CLEAN", "0")
    cu = _FakeCuda()
    cu.alloc(33139 * MIB)
    _window_n(cu, 1, 0, 2211, 44)
    assert RT.count() == 1 and RT.max_bytes() == 2211 * MIB


# ---- formhp-roundforeign-1102 (review 40): allocation-aware foreign marks + starvation alarm ------------------


def _mk_counter(vals):
    it = iter(vals)

    def _mem():
        try:
            return next(it)
        except StopIteration:
            return vals[-1]

    return _mem


def test_continuous_fills_without_allocation_keep_the_turns_clean(monkeypatch):
    """Review 40 MUST: fills into booked staging allocate nothing -> the meter must not starve."""
    monkeypatch.setattr(P, "side_read_active", lambda: False)
    monkeypatch.setattr(vpw, "_mem_allocated", _mk_counter([1000 * MIB] * 40))
    cu = _FakeCuda()
    cu.alloc(33139 * MIB)
    for _ in range(6):                                  # hand-back ticks / fill steps with a flat allocator counter
        vpw.note_foreign_begin()
        vpw.note_foreign_work()
    _window_n(cu, 64, 0, 240, 20)
    assert RT.count() == 1 and RT.max_bytes() == (240 - 20) * MIB


def test_fill_above_the_bound_marks_the_window(monkeypatch):
    monkeypatch.setattr(P, "side_read_active", lambda: False)
    monkeypatch.setattr(vpw, "_mem_allocated", _mk_counter([30000 * MIB, 30100 * MIB]))  # +100 MiB during the fill
    cu = _FakeCuda()
    cu.alloc(33139 * MIB)
    vpw.note_foreign_begin()
    vpw.note_foreign_work()                             # begin/end pair over the issuing work
    _window_n(cu, 64, 0, 400, 40)
    assert RT.count() == 0


def test_lambda_form_measures_around_the_callable(monkeypatch):
    monkeypatch.setattr(P, "side_read_active", lambda: False)
    monkeypatch.setattr(vpw, "_mem_allocated", _mk_counter([30000 * MIB, 30060 * MIB]))  # +60 MiB: under the bound
    calls = []

    def work():
        calls.append(1)

    out = vpw.note_foreign_work(work)
    assert calls == [1] and out is None                 # callable ran, return value passed through
    cu = _FakeCuda()
    cu.alloc(33139 * MIB)
    _window_n(cu, 64, 0, 240, 20)
    assert RT.count() == 1                              # 60 MiB < 64 MiB: clean


def test_starvation_alarm_books_the_smallest_dirty_transient(monkeypatch, caplog):
    import logging

    monkeypatch.setattr(P, "side_read_active", lambda: False)
    monkeypatch.setattr(vpw, "_starve_after_s", lambda: 0.0)   # deterministic: alarm on the first dirty close
    monkeypatch.setattr(vpw, "_mem_allocated", lambda: 30000 * MIB)   # flat counter: marks come from short windows
    cu = _FakeCuda()
    cu.alloc(33139 * MIB)
    vpw._STATE["seats"] = 6                             # seats decode -> the guard sees a decoding host
    _window_n(cu, 64, 0, 240, 20)                       # clean turn -> the alarm's clock base
    assert RT.count() == 1
    vpw._STATE["seats"] = 6
    _window_n(cu, 2, 0, 260, 200)                       # too-short window (transient 60 MiB): dirty, alarms, falls back
    w = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING and "starved" in r.getMessage()]
    assert w and "booked 220" in w[0]          # review 40b: floored at the last CLEAN value, not the shorter 60 MiB dirty
    assert "smallest dirty 60" in w[0] and "last clean 220" in w[0]
    assert RT.count() == 2                              # clean value + fallback from the smallest dirty transient
    vpw._STATE["seats"] = 6
    _window_n(cu, 1, 0, 900, 800)                       # second dirty window: already logged, no re-book
    assert RT.count() == 2
