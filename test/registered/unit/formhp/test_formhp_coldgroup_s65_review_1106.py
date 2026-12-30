# SPDX-License-Identifier: Apache-2.0
"""§65 (item 6): reviews s40 + s47-s49 of the cold-group price -- H1 over_price was identically 0, M4 unlocked / blanket-excepted measurement, bucket = ring groups,
M1 the term booked where no batch can exist, M3 the fixed deduction poisoning the ratio line, the live-rows cap."""

import logging
import threading
import types

import pytest
import torch

from flliper.srt import formhp_plan as P
from flliper.srt.layers.moe import formhp_cold_stream as cst
from test_formhp_coldgroup_measured_s47_1106 import _CS, runtime  # noqa: F401  (the fixture and the 230dy ring)


def _note(cs, T, nbytes):
    cst._group_batch_note(cs, T, (torch.zeros(int(nbytes), dtype=torch.uint8),))


def test_h1_a_layer_above_its_price_is_counted_once_the_bucket_is_measured(runtime):
    cs = _CS()
    for _ in range(cst.GROUP_MIN_LAYERS):
        _note(cs, 2048, 275 * 2**20)                          # measured: price = 275 x 1.25 + pair
    st = cs.__dict__["_gb"]
    over0 = st["over"]
    price = P.cold_group_batch_bytes(2048)
    _note(cs, 2048, price + 64 * 2**20)                       # a layer ABOVE its booked price (a new expert mix)
    assert st["over"] == over0 + 1                            # was identically 0: the bucket max already held this layer when it was compared


def test_h1_the_old_order_goes_red(monkeypatch, runtime):
    real = cst._group_batch_note

    def old_order(cs, T, parts):
        b = cst._tensor_bytes(parts)
        with cst._GROUP_LOCK:
            m = cst.GROUP_MEASURED.setdefault(cst._group_bucket(int(T), cs), [0, 0])
            m[0] += 1
            m[1] = max(int(m[1]), int(b))
        return real(cs, T, parts)                              # the price is read AFTER the update

    monkeypatch.setattr(cst, "_group_batch_note", old_order)
    with pytest.raises(AssertionError):
        test_h1_a_layer_above_its_price_is_counted_once_the_bucket_is_measured(runtime)


def test_m4_the_measurement_is_read_from_a_snapshot_under_the_lock(runtime):
    stop = threading.Event()
    errs = []

    def writer():
        i = 0
        while not stop.is_set():
            with cst._GROUP_LOCK:
                cst.GROUP_MEASURED[1000 + (i % 400)] = [cst.GROUP_MIN_LAYERS, i]   # keys appear and the dict changes size
            i += 1

    t = threading.Thread(target=writer)
    t.start()
    try:
        for _ in range(3000):
            try:
                cst.group_measured_bytes(2048, _CS())
            except Exception as e:  # noqa: BLE001
                errs.append(e)
    finally:
        stop.set()
        t.join()
    assert not errs


def test_m4_an_unreadable_measurement_keeps_the_geometry_bound_not_zero(runtime, monkeypatch, caplog):
    per = P.expert_layer_bytes()
    monkeypatch.setattr(cst, "group_measured_bytes", lambda T, cs=None: (_ for _ in ()).throw(RuntimeError("dictionary changed size during iteration")))
    with caplog.at_level(logging.WARNING):
        assert P.cold_group_batch_bytes(2048) == 4 * 32 * per * 2        # the bound, never the pre-§40 price 0
    assert any("measured batch could not be read" in r.getMessage() for r in caplog.records)


def test_m3_the_bucket_is_the_ring_group_count_so_a_cap_that_doubles_inside_a_width_range_has_its_own_measurement(runtime):
    per = P.expert_layer_bytes()
    for _ in range(cst.GROUP_MIN_LAYERS):
        _note(_CS(), 1100, 150 * 2**20)                       # T 1100 = 2 ring groups (the old bit_length bucket 11 also held T 2048 = 4 groups)
    assert P.cold_group_batch_bytes(1100) == int(150 * 2**20 * cst.GROUP_MARGIN) + int(per * 2)
    assert P.cold_group_batch_bytes(2048) == 4 * 32 * per * 2        # 4 groups: not measured -> the bound, not 150 x 1.25 for a doubled cap


def test_m1_no_term_where_no_batch_can_be_built(runtime, monkeypatch):
    from flliper.srt import formhp_worker_forward as fwf

    cs = _CS()
    cs.stream_all_min, cs.fused = 1728, None
    monkeypatch.setattr(fwf, "get_formhp_host_runtime", lambda: types.SimpleNamespace(cold_stream=cs))
    assert P.cold_group_batch_bytes(1024) > 0                  # >= half of the floor: the cell / explore forcing can run it
    assert P.cold_group_batch_bytes(200) == 0                  # far below the floor: grouped never runs
    cs.fused = object()
    assert P.cold_group_batch_bytes(2048) == 0                 # the fused FP4 path takes the layer: the term is dead weight


def test_live_rows_cap_the_slots_of_the_geometry_bound(runtime, monkeypatch):
    from flliper.srt import formhp_worker_forward as fwf

    per = P.expert_layer_bytes()
    cs = _CS()
    cs.live_rows_hw = 50                                       # 230dt: ~50 live rows a layer against a ring of 128 slots
    monkeypatch.setattr(fwf, "get_formhp_host_runtime", lambda: types.SimpleNamespace(cold_stream=cs))
    assert P.cold_group_batch_bytes(2048) == int(-(-50 * cst.GROUP_MARGIN // 1)) * per * 2


def test_the_cold_stream_keeps_the_live_rows_high_water():
    cs = cst.GpuStreamColdWave.__new__(cst.GpuStreamColdWave)
    cs.live_rows = lambda layer: list(range(37)) if layer == 0 else list(range(52))
    cs.stats = {"rows_skipped": 0}
    cs._round_skipped = 0
    cs.all_rows(0, 100)
    cs.all_rows(1, 100)
    cs.all_rows(0, 100)
    assert cs.live_rows_hw == 52


def test_m3_pfpool_a_fixed_term_above_the_whole_growth_is_not_taken_off(monkeypatch):
    from flliper.srt import formhp_pfpool as pp

    monkeypatch.setattr(pp, "fmt_fixed_bytes", lambda rows: 2024 * 2**20)    # the geometry term at 16k rows
    pp._RATIO.clear()
    pp._PTS.clear()
    pp._FRESH_ROWS.clear()
    r = pp.note_pass(16384, 0, 400 * 2**20)                                   # a 16k pass that grew the pools by 400 MiB (the fixed term 2024 MiB is above it)
    assert r is not None and r > 0 and pp._PTS and pp._PTS[-1][1] == pytest.approx(400.0)   # the (denom, 0) poison point is gone: nothing was taken off
