# SPDX-License-Identifier: Apache-2.0
"""formhp-sideread-1102: stage 1b-S runs a chunk's target forward on thread B while the seats decode on the main thread -- the chunk's
transient and the decode round's are live at once, and CHUNK-FIT (``books = fill + ahead + stage + reserve``) priced only the chunk. 230t
(host card, 655 round windows): round transient p50 122, p90 423, max 1272 MiB. The decode round's transient is now MEASURED (rolling
window of 256 closed ``phase=round`` windows, no seed) and booked while a read runs -- or is about to run -- beside the seats; unmeasured,
the side read does not start (stage 1, the serial decode turns, runs)."""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_pdconc as P
from flliper.srt import formhp_round_transient as RT
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.srt.utils.common import Range  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SIDE_ROUND_BOOK", raising=False)
    for k in list(os.environ):
        if k.startswith("FLLIPER_FORMHP_PDCONC"):
            monkeypatch.delenv(k, raising=False)
    RT.reset_for_tests()
    P.reset_for_tests()
    yield
    RT.reset_for_tests()
    P.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------
# the meter
# ---------------------------------------------------------------------------------------------------------------------------
def test_unmeasured_books_nothing_and_has_no_value():
    assert RT.p90_bytes() is None and not RT.measured() and RT.book_bytes(True) == 0


def test_under_eight_values_the_booking_is_the_max_seen():
    for v in (100, 423, 122):
        RT.note(v * MIB)
    assert RT.count() == 3 and RT.p90_bytes() == 423 * MIB  # the strict side, no percentile of three samples
    assert RT.book_bytes(True) == 423 * MIB and RT.book_bytes(False) == 0


def test_rolling_p90_is_the_nearest_rank_over_the_window():
    for v in range(1, 101):  # 1..100 MiB
        RT.note(v * MIB)
    assert RT.p90_bytes() == 90 * MIB  # ceil(0.9 * 100) = 90th value


def test_the_window_keeps_the_last_256_and_forgets_an_old_outlier():
    RT.note(1272 * MIB)  # the 230t max
    for _ in range(RT.WINDOW):
        RT.note(122 * MIB)
    assert RT.count() == RT.WINDOW and RT.max_bytes() == 122 * MIB and RT.p90_bytes() == 122 * MIB


def test_no_measurement_from_nothing_or_a_negative_reading():
    RT.note(None)
    RT.note(-5)
    assert RT.count() == 0


def test_switch_off_books_nothing(monkeypatch):
    RT.note(423 * MIB)
    monkeypatch.setenv("FLLIPER_FORMHP_SIDE_ROUND_BOOK", "0")
    assert RT.book_bytes(True) == 0


def test_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_SIDE_ROUND_BOOK.get() is True


# ---------------------------------------------------------------------------------------------------------------------------
# the measurement hook: a closed phase=round window feeds the meter, chunk windows do not
# ---------------------------------------------------------------------------------------------------------------------------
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


def test_a_closed_round_window_feeds_the_meter():
    from flliper.srt.model_executor import vram_peak_window as vpw

    cu = _FakeCuda()
    cu.alloc(39000 * MIB)
    vpw._STATE["start_alloc"] = cu.a
    vpw._STATE["rounds"] = 64  # formhp-roundclean2-1102: a window of < 8 rounds is no decode-round measurement
    cu.reset_peak_memory_stats()
    cu.alloc(423 * MIB)
    cu.free(423 * MIB)
    vpw._close(cu, 0, "round")
    assert RT.count() == 1 and RT.p90_bytes() == 423 * MIB
    vpw._STATE["start_alloc"] = cu.a
    cu.alloc(900 * MIB)
    cu.free(900 * MIB)
    vpw._close(cu, 0, "chunk", rows=640)  # a chunk window is not a round
    assert RT.count() == 1


def test_a_round_window_closed_beside_a_side_read_is_not_a_clean_round(monkeypatch):
    """the allocator peak is process-wide: a chunk on thread B inside the window would be counted twice"""
    from flliper.srt.model_executor import vram_peak_window as vpw

    monkeypatch.setattr(P, "side_read_active", lambda: True)
    cu = _FakeCuda()
    cu.alloc(39000 * MIB)
    vpw._STATE["start_alloc"] = cu.a
    cu.reset_peak_memory_stats()
    cu.alloc(1500 * MIB)
    cu.free(1500 * MIB)
    vpw._close(cu, 0, "round")
    assert RT.count() == 0


# ---------------------------------------------------------------------------------------------------------------------------
# the side read waits for the first measurement; the overlap decision
# ---------------------------------------------------------------------------------------------------------------------------
class _FM:
    def __init__(self, extend):
        self.e = extend

    def is_extend(self):
        return self.e

    def is_decode(self):
        return not self.e


class _Batch:
    def __init__(self, reqs, extend):
        self.reqs = list(reqs)
        self.forward_mode = _FM(extend)
        self.is_prefill_only = False
        self.chunked_req = None

    def is_empty(self):
        return not self.reqs


class _Worker:
    def forward_extend_prepare(self):
        pass

    forward_extend_target = forward_extend_finish = forward_extend_prepare


class _Sched:
    _formhp_solo = True
    enable_overlap = True
    enable_unified_memory = False
    chunked_req = None
    model_worker = _Worker()

    def __init__(self, seats=2):
        self.running_batch = _Batch([object()] * seats, extend=False)


class _Req:
    rid = "r"
    origin_input_ids = [0] * 200000
    prefix_indices: list = []
    extend_range = Range(0, 3392)


def test_side_read_waits_for_the_first_measured_round_stage_1_runs_instead():
    d = P.SideDriver(_Sched(), None)
    kind, why = d.eligible(_Batch([_Req()], extend=True))
    assert kind == "off" and "not measured" in why
    RT.note(122 * MIB)
    kind2, why2 = d.eligible(_Batch([_Req()], extend=True))
    assert not (kind2 == "off" and "not measured" in why2), (kind2, why2)


def test_switch_off_does_not_hold_the_side_read_back(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SIDE_ROUND_BOOK", "0")
    d = P.SideDriver(_Sched(), None)
    kind, why = d.eligible(_Batch([_Req()], extend=True))
    assert not (kind == "off" and "not measured" in why), (kind, why)


def test_overlap_expected_only_for_a_beside_read_with_decoding_seats():
    s = _Sched(seats=2)
    assert P.side_overlap_expected(s, 200000) is True
    assert P.side_overlap_expected(s, 4000) is False  # <= kReadAlone: runs alone
    assert P.side_overlap_expected(_Sched(seats=0), 200000) is False  # nobody decodes beside it


def test_the_book_is_the_measured_round_only_while_overlapping():
    s = _Sched(seats=2)
    assert P.side_round_book_bytes(s, 200000) == 0  # unmeasured: nothing booked
    RT.note(423 * MIB)
    assert P.side_round_book_bytes(s, 200000) == 423 * MIB
    assert P.side_round_book_bytes(s, 4000) == 0 and P.side_round_book_bytes(_Sched(seats=0), 200000) == 0


def test_a_live_side_read_books_even_for_a_short_rest(monkeypatch):
    RT.note(423 * MIB)
    monkeypatch.setattr(P, "side_read_active", lambda: True)
    assert P.side_round_book_bytes(_Sched(seats=1), 500) == 423 * MIB  # the read is already beside the seats


def test_side_off_or_disabled_driver_books_nothing(monkeypatch):
    RT.note(423 * MIB)
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_SIDE", "0")
    assert P.side_round_book_bytes(_Sched(seats=2), 200000) == 0


# ---------------------------------------------------------------------------------------------------------------------------
# CHUNK-FIT: the booked round narrows the width and is named
# ---------------------------------------------------------------------------------------------------------------------------
def _decide_with(monkeypatch, side_book_mib, caplog):
    class _Cu:
        """the allocator facts the fit reads; every other call (peak counters, reset, snapshot) is a no-op returning 0"""

        mem_get_info = staticmethod(lambda *a, **k: (945 * MIB, 32111 * MIB))
        memory_reserved = staticmethod(lambda *a, **k: 42000 * MIB)
        memory_allocated = staticmethod(lambda *a, **k: 39000 * MIB)
        is_available = staticmethod(lambda: True)

        def __getattr__(self, name):
            return lambda *a, **k: 0

    cuda = _Cu()
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda, device=lambda *a, **k: None))
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 968 * MIB)
    f = cf.ChunkFit(16384, 64)
    f.side_book_bytes = side_book_mib * MIB
    with caplog.at_level("INFO"):
        f.decide(1, first_rem=100000)
    return f


def test_chunk_fit_books_the_round_beside_the_side_read(monkeypatch, caplog):
    f0 = _decide_with(monkeypatch, 0, caplog)
    f1 = _decide_with(monkeypatch, 423, caplog)
    assert f0._avail - f1._avail == 423 * MIB  # the round's bytes are out of the pass's avail
    assert any("decode round beside the side read 423 (measured p90)" in r.getMessage() for r in caplog.records)


def test_side_book_default_is_zero():
    assert cf.ChunkFit(16384, 64).side_book_bytes == 0


# ---------------------------------------------------------------------------------------------------------------------------
# review v2: B1 rows from the request, B2 seat-aware booking, B3 the true reason when the windows are off
# ---------------------------------------------------------------------------------------------------------------------------
def _store_read_waiting(n=180000):
    """a waiting 180k-token prompt whose store read span covers it: the admission estimate reads 0 rows, the real rest is the prompt"""
    return types.SimpleNamespace(rid="w", origin_input_ids=[0] * n, prefix_indices=[], host_hit_length=0,
                                 num_matched_prefix_tokens=0, _prefetch_span_tokens=n - 1, _prefetch_registered_prefix_len=0,
                                 prefetch_deferred=None, extend_range=None)


def test_b1_a_waiting_store_read_prompt_books_the_round_though_the_admission_forecast_says_zero(monkeypatch):
    RT.note(423 * MIB, 2)
    monkeypatch.setitem(cf._TREE_CACHE, "tc", None)  # no tree cache: _read_credit keeps the span (the formb143 form)
    req = _store_read_waiting()
    assert cf.uncached_rows(req) <= 1  # the trap: pass_shape_forecast hands THIS to the booking
    s = _Sched(seats=2)
    s.waiting_queue = [req]
    assert P.exact_rest_rows(req) == 180000
    assert P.side_overlap_expected(s, 0) is True  # was False: the widest first side chunk ran unbooked
    assert P.side_round_book_bytes(s, 0) == 423 * MIB


def test_b1_the_chunked_request_comes_before_the_waiting_one(monkeypatch):
    RT.note(423 * MIB, 2)
    s = _Sched(seats=2)
    s.chunked_req = types.SimpleNamespace(rid="c", origin_input_ids=[0] * 5000, prefix_indices=list(range(4000)),
                                          extend_range=Range(3936, 4000))  # 1000 rows left: a short read
    s.waiting_queue = [_store_read_waiting()]
    assert P.side_overlap_expected(s, 0) is False


def test_b1_a_short_waiting_request_books_nothing():
    RT.note(423 * MIB, 2)
    s = _Sched(seats=2)
    s.waiting_queue = [types.SimpleNamespace(rid="s", origin_input_ids=[0] * 900, prefix_indices=[], extend_range=None)]
    assert P.side_round_book_bytes(s, 0) == 0


def test_b1_the_scheduler_hook_sets_the_book_from_the_request(monkeypatch):
    """chunk_fit_width -> fit.side_book_bytes with a waiting store-read prompt (forecast 0)"""
    from flliper.srt import formhp_scheduler_hooks as H

    RT.note(423 * MIB, 2)
    monkeypatch.setitem(cf._TREE_CACHE, "tc", None)
    s = _Sched(seats=2)
    s.waiting_queue = [_store_read_waiting()]
    monkeypatch.setattr(H, "pass_shape_forecast", lambda sched: (0, False))
    fit = types.SimpleNamespace(side_book_bytes=-1)
    first_rem, _more = H.pass_shape_forecast(s)
    from flliper.srt import formhp_pdconc as _pdc

    fit.side_book_bytes = int(_pdc.side_round_book_bytes(s, int(first_rem or 0)))
    assert fit.side_book_bytes == 423 * MIB
    import inspect

    assert "side_round_book_bytes(self, int(_first_rem or 0))" in inspect.getsource(H.chunk_fit_width)


def test_b2_the_booking_reads_the_windows_with_at_least_todays_seats():
    for _ in range(10):
        RT.note(120 * MIB, 2)
    for _ in range(10):
        RT.note(400 * MIB, 6)
    assert RT.p90_bytes(1) == 400 * MIB  # all 20 windows, p90 of 10x120 + 10x400
    assert RT.p90_bytes(2) == 400 * MIB
    assert RT.p90_bytes(6) == 400 * MIB  # only the six-seat windows
    assert RT.p90_bytes(8) == 400 * MIB  # no window that large yet: the MAX of all, not a smaller round's percentile
    assert RT.book_bytes(True, 6) == 400 * MIB


def test_b2_windows_with_more_seats_count_for_fewer_seats_too_the_strict_side():
    for _ in range(12):
        RT.note(120 * MIB, 2)
    for _ in range(3):
        RT.note(900 * MIB, 6)  # a few big-batch windows
    assert RT.p90_bytes(2) == 900 * MIB  # 15 windows have >= 2 seats: the 14th of 15 sorted values
    assert RT.p90_bytes(6) == 900 * MIB  # 3 windows (< 8): their max
    for _ in range(40):
        RT.note(120 * MIB, 2)  # the six-seat windows stay a small share of the 55 with >= 2 seats: p90 is the 2-seat round
    assert RT.p90_bytes(2) == 120 * MIB and RT.p90_bytes(6) == 900 * MIB


def test_b2_the_hook_notes_the_windows_seats():
    from flliper.srt.model_executor import vram_peak_window as vpw

    cu = _FakeCuda()
    cu.alloc(39000 * MIB)
    vpw._STATE["start_alloc"] = cu.a
    vpw._STATE["seats"] = 5
    vpw._STATE["rounds"] = 64  # formhp-roundclean2-1102: a window of < 8 rounds is no decode-round measurement
    cu.reset_peak_memory_stats()
    cu.alloc(300 * MIB)
    cu.free(300 * MIB)
    vpw._close(cu, 0, "round")
    assert RT._RING[-1] == (300 * MIB, 5)


def test_b3_with_the_round_windows_off_the_reason_is_named(monkeypatch):
    from flliper.srt.model_executor import vram_peak_window as vpw

    monkeypatch.setattr(vpw, "_enabled", lambda: False)
    d = P.SideDriver(_Sched(), None)
    kind, why = d.eligible(_Batch([_Req()], extend=True))
    assert kind == "off" and "FLLIPER_PDFLIP_VRAM_PEAK=0" in why and "SIDE_ROUND_BOOK=0" in why
    monkeypatch.setenv("FLLIPER_FORMHP_SIDE_ROUND_BOOK", "0")  # the named way out: side reads with no round booked
    kind2, why2 = d.eligible(_Batch([_Req()], extend=True))
    assert not (kind2 == "off" and "VRAM_PEAK" in why2), (kind2, why2)
