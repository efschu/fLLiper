"""formhp-pleconv-1028: the bookings behind the formb126 OOM (ec9e5fddc, 28.10., TP0, Qwen4ExpPLELayer, wanted 192 MiB,
free 145 MiB, 1.01 GiB reserved-but-unallocated).

Log facts (boot_weg2_..._1028_012540.D.log): the deciding line 16952 "FORMHP-CHUNK-FIT rows=9904 need=3954 MiB avail=4108 MiB
(free 379 + cache 4478 - graph-private 748)" -- the price did not fit avail - near-OOM (3708 MiB); the GOOD floor lifted the width
to 9904 rows because 9904 rows had run at avail 4150 MiB as ONE request (#969 EXTENT n=77/78), and the pass became #969 EXTENT
n=79: 8795 rows of a request at prefix 77456 + 1024 rows of a new one. No fill ran in the whole boot (0 lines with free_left=,
0 FORMHP-ROOM-HANDBACK): the Paket-G fill was not involved; its transient is booked here anyway (it can overlap the last chunk).

1. a floor from a single-request run does not lift a pass forecast to carry several requests; it still lifts single passes, and a
   floor from a multi-request run lifts every pass;
2. ``note_forward(reqs=)`` records the shape of the run that sets the floor;
3. FORMHP-CHUNK-FIT books the fill's transient in ``avail``;
4. ``HostKvElastic.fill_transient_bytes``: the measured pool when held, the estimate while a fill is owed, 0 otherwise / off CUDA;
5. the async fill's batch shrinks when the driver-free VRAM above the near-OOM line does not pay it (never below 1).
"""

import sys
from types import SimpleNamespace

import pytest

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_kv_elastic as KE
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MIB = 1 << 20


class _Torch:
    class cuda:
        free = 379 * MIB
        alloc = 36664 * MIB
        reserved = alloc + 4478 * MIB
        peak = alloc

        @staticmethod
        def mem_get_info():
            return _Torch.cuda.free, 32111 * MIB

        @staticmethod
        def memory_reserved():
            return _Torch.cuda.reserved

        @staticmethod
        def memory_allocated():
            return _Torch.cuda.alloc

        @staticmethod
        def max_memory_reserved():
            return max(_Torch.cuda.peak, _Torch.cuda.reserved)

        @staticmethod
        def max_memory_allocated():
            return _Torch.cuda.peak

        @staticmethod
        def reset_peak_memory_stats():
            _Torch.cuda.peak = _Torch.cuda.alloc


@pytest.fixture
def fit126(monkeypatch):
    """The formb126 decision: free 379 + cache 4478 - graph-private 748; the priced width 9088 rows (< the floor's 9904)."""
    monkeypatch.setitem(sys.modules, "torch", _Torch)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 748 * MIB)
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 0)
    monkeypatch.setattr(cf, "plan_need_bytes", lambda r: int(r) * MIB // 4)
    monkeypatch.setattr(cf, "fit_rows", lambda *a, **k: 9088)
    fit = cf.ChunkFit(16384, 64)
    fit._good = (9904, 4150 * MIB)  # n=77: 9904 rows ran at avail 4150 MiB
    fit._good_reqs = 1  # ... as one request
    return fit


def test_single_request_floor_does_not_lift_a_multi_request_pass(fit126):
    # formb126 n=79: the chunked request has 8795 rows left, a new request waits -> the pass carries two requests
    assert fit126.decide(1, first_rem=8795, more_waiting=True) == 9088
    assert fit126._avail == (379 + 4478 - 748) * MIB  # 4108 MiB, the logged avail


def test_floor_still_lifts_single_request_passes(fit126):
    assert fit126.decide(1, first_rem=19900, more_waiting=True) == 9856  # the first request fills the chunk alone (experts-1225: a piece of it, cut at whole pages: 154 of them)
    assert fit126.decide(2, first_rem=8795, more_waiting=False) == 9904  # nothing behind it
    assert fit126.decide(3) == 9904  # no forecast: the floor as before


def test_floor_from_a_multi_request_run_lifts_every_pass(fit126):
    fit126._good_reqs = 2
    assert fit126.decide(1, first_rem=8795, more_waiting=True) == 9904


def test_the_width_that_ran_holds_a_whole_rest_and_cuts_a_longer_one_at_a_page(fit126, monkeypatch):
    """experts-1225: what ran may have been the END of a prompt, no number of pages. As many rows once more are one pass; a longer rest is cut at a page. (A rest that fits the card is read whole, unless the
    model's start says no.)"""
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_WHOLE_REST", "0")
    fit126._good = (9810, 4150 * MIB)
    assert fit126.decide(1, first_rem=9810) == 9810 and fit126.last_even is None
    assert fit126.decide(2, first_rem=10051) == 5056 and fit126._last[0] == 9810 and fit126.last_even == (5056, 2, 4995, "even")


def test_note_forward_records_the_floor_runs_shape(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _Torch)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 0)
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 0)
    monkeypatch.setattr(cf, "plan_need_bytes", lambda r: int(r) * MIB // 4)
    monkeypatch.setattr(cf, "fit_rows", lambda *a, **k: 9088)
    fit = cf.ChunkFit(16384, 64)
    fit.decide(5)
    _Torch.cuda.peak = _Torch.cuda.alloc + 2600 * MIB
    fit.note_forward(6, 9000, reqs=2)
    fit.decide(6)
    _Torch.cuda.peak = _Torch.cuda.alloc
    assert fit._good is not None and fit._good[0] == 9000
    assert fit._good_reqs == 2
    fit.note_forward(7, 9050)  # an older caller without reqs counts as one request
    fit.decide(7)
    assert fit._good[0] == 9050 and fit._good_reqs == 1


def test_fill_transient_is_booked_in_avail(fit126, monkeypatch):
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 84 * MIB)
    fit126.decide(1)
    assert fit126._avail == (379 + 4478 - 748 - 84) * MIB


def _ex(**kw):
    ex = SimpleNamespace(fill_pool_bytes=0, _fill_lane=None, _fill_job=None, _want_fill=False, _handback=None,
                         fill_batch=None, _fill_oom_batch=None, _fill_async_broken=None, counters={})
    for k, v in kw.items():
        setattr(ex, k, v)
    return ex


def test_fill_transient_bytes(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(KE, "handback_async_on", lambda: True)
    monkeypatch.setattr(KE, "handback_fill_batch", lambda: 16)
    f = KE.HostKvElastic.fill_transient_bytes
    assert f(_ex()) == 0  # nothing owed, no pool
    est = KE.fill_transient_estimate(16)
    assert est == 2 * 16 * 2_764_824  # ~84 MiB, package G measured ~85-90 MiB
    assert f(_ex(_handback={"t0": 0.0})) == est  # a hand-back is open: its fill comes
    assert f(_ex(_want_fill=True, _fill_oom_batch=4)) == KE.fill_transient_estimate(4)
    lane = SimpleNamespace(cuda=True)
    assert f(_ex(fill_pool_bytes=90 * MIB, _fill_lane=lane)) == 90 * MIB  # the pool the fill stream keeps
    assert f(_ex(_handback={"t0": 0.0}, _fill_async_broken="x")) == 0  # the synchronous fill: no side-stream pool
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert f(_ex(_handback={"t0": 0.0})) == 0


def test_fill_batch_shrinks_on_a_tight_card(monkeypatch):
    import torch

    per = KE.fill_transient_estimate(1)
    fb = KE.HostKvElastic._fill_batch_fit
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (400 * MIB + 3 * per, 32111 * MIB))
    ex = _ex()
    assert fb(ex, 16, None) == 3
    assert ex.counters["fill_batch_cut"] == 1
    assert fb(_ex(fill_pool_bytes=16 * per), 16, None) == 16  # the pool it already holds pays the batch
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (100 * MIB, 32111 * MIB))
    assert fb(_ex(), 16, None) == 1  # never below 1, never a refusal
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (8000 * MIB, 32111 * MIB))
    assert fb(_ex(), 16, None) == 16
