# SPDX-License-Identifier: Apache-2.0
"""formhp-f2gil-1109: the GIL share and the L3 write-behind share of other_ms / tick_ms.
Measurement only. CPU only, plain pytest, never -n. Pure number checks on synthetic stamps (no boot log fixture):

* MP-C: the overlap formula on known slices, the open slice, the ring's truncation flag, the stamps of the REAL write-behind pass (virtual clock);
* MP-B: FORMHP-PFGAP carries other_gil_ms / gil_lo_ms / other_l3wb_ms / l3wb_slice_max_ms; a foreign thread that holds the GIL;
* MP-A: FORMHP-PREFILLCLOCK carries between_host_gil_ms (only the growth BETWEEN windows) / _gil_share / between_host_thr;
* FEATURE-EFFECT f2-gil-l3wb: the shares by the formulas of the design;
* switch off = the lines as before (PFGAP: the line minus the segment is the off line; PREFILLCLOCK: the key sets differ by exactly the new keys).
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_f2gil as F  # noqa: E402
from flliper.srt import formhp_gilclock as GC  # noqa: E402
from flliper.srt import formhp_pfgap as G  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

F2_PFGAP_KEYS = ("other_gil_ms", "gil_lo_ms", "sched_cpu_ms", "other_l3wb_ms", "l3wb_slices", "l3wb_slice_max_ms", "l3wb_trunc")
F2_CLOCK_KEYS = ("between_host_gil_ms", "between_host_gil_share")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PFGAP", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_F2GIL", raising=False)
    F.reset_switch()
    F.l3wb_reset()
    GC.reset()
    yield
    F.reset_switch()
    F.l3wb_reset()
    GC.reset()


def _fields(line: str) -> dict:
    return dict(p.split("=", 1) for p in line.split() if "=" in p)


def _batch(rows=1024):
    fm = types.SimpleNamespace(is_extend=lambda: True)
    return types.SimpleNamespace(forward_mode=fm, reqs=[], extend_num_tokens=rows)


# ---------------------------------------------------------------------------------------------------------------------
# MP-C: the overlap formula
# ---------------------------------------------------------------------------------------------------------------------
def test_overlap_is_the_sum_of_slice_and_pass_intersections():
    sl = [(0.000, 0.010), (0.020, 0.045), (0.090, 0.100), (0.200, 0.210)]
    o = F.overlap(0.005, 0.095, slices=sl)
    # 5 ms of the first (cut at t0) + 25 ms of the second + 5 ms of the third (cut at t1); the fourth lies after the pass
    assert o["ms"] == pytest.approx(35.0)
    assert o["n"] == 3
    assert o["slice_max_ms"] == pytest.approx(25.0)   # the whole longest overlapping slice: the sum's error bound
    assert not o["trunc"]
    assert F.overlap(0.5, 0.6, slices=sl)["ms"] == 0.0


def test_the_open_slice_counts_up_to_the_pass_end_and_is_not_counted_twice():
    o = F.overlap(0.0, 0.050, slices=[(0.010, 0.020)], open_a=0.040)
    assert o["ms"] == pytest.approx(10.0 + 10.0) and o["n"] == 2 and o["slice_max_ms"] == pytest.approx(10.0)
    # the slice that just ended is in the ring with the same start: the open stamp must not add it again
    o2 = F.overlap(0.0, 0.050, slices=[(0.010, 0.020), (0.040, 0.045)], open_a=0.040)
    assert o2["ms"] == pytest.approx(15.0) and o2["n"] == 2
    # an open slice that starts after the pass window adds nothing
    assert F.overlap(0.0, 0.050, slices=[], open_a=0.060)["ms"] == 0.0


def test_a_wrapped_ring_is_flagged_not_hidden():
    sl = [(0.001 * i, 0.001 * i + 0.0005) for i in range(10, 14)]
    assert F.overlap(0.0, 1.0, slices=sl, maxlen=4)["trunc"] is True   # full, and its oldest slice ends after t0: older ones may be gone
    assert F.overlap(0.0, 1.0, slices=sl, maxlen=5)["trunc"] is False   # not full
    assert F.overlap(0.5, 1.0, slices=sl, maxlen=4)["trunc"] is False   # the oldest ended before the pass began: nothing lost


def test_slice_stamps_ring_and_open_slot():
    F.l3wb_slice_open(1.0)
    assert F._OPEN[0] == 1.0
    F.l3wb_slice_done(1.0, 1.5)
    assert F._OPEN[0] is None and list(F._SLICES) == [(1.0, 1.5)]
    F.l3wb_slice_open(2.0)
    F.l3wb_open_clear()
    assert F._OPEN[0] is None


# ---------------------------------------------------------------------------------------------------------------------
# MP-C: the stamps of the REAL write-behind pass (the scaffold and the virtual clock of test_l3wb_slice_budget_0930)
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
def test_the_real_write_behind_pass_stamps_every_slice(tmp_path, monkeypatch):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "mem_cache"))
    import test_l3wb_slice_budget_0930 as B

    from flliper.srt.mem_cache import hicache_storage as HS
    from flliper.srt.mem_cache import l3_write_behind as gate

    gate._reset_for_tests()
    try:
        be, _arena, _stems = B._backend(tmp_path, monkeypatch, 80)
        clock = B._Clock()
        monkeypatch.setattr(HS, "time", clock)
        B._slow_stat(be, clock, monkeypatch)
        passes = B._drive(be)
        n_slices = sum(p["slices"] for p in passes)
        stamps = list(F._SLICES)
        assert n_slices > 1 and len(stamps) == n_slices        # one (start, end) pair per slice, nothing else stamped
        assert F._OPEN[0] is None                                # every opened slice was closed
        assert all(b >= a for a, b in stamps)
        # the pair of a slice IS its sl_ms: the longest stamped slice is the pass's slice_max_ms (the virtual clock is exact)
        assert max((b - a) * 1e3 for a, b in stamps) == pytest.approx(max(p["slice_max_ms"] for p in passes))
        # and a window over the whole run sees the whole busy time (the slices are back to back in virtual time or apart, never lost)
        busy = sum((b - a) for a, b in stamps) * 1e3
        assert F.overlap(stamps[0][0], stamps[-1][1] + 1.0, slices=stamps)["ms"] == pytest.approx(busy)
    finally:
        gate._reset_for_tests()


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
def test_write_behind_switch_off_stamps_nothing(tmp_path, monkeypatch):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "mem_cache"))
    import test_l3wb_slice_budget_0930 as B

    from flliper.srt.mem_cache import l3_write_behind as gate

    gate._reset_for_tests()
    try:
        monkeypatch.setenv("FLLIPER_FORMHP_F2GIL", "0")
        F.reset_switch()
        be, _arena, _stems = B._backend(tmp_path, monkeypatch, 20)
        be.l3_write_behind_pass(budget_bytes=1 << 40, quiet=B._no_quiet, slice_s=0)
        assert len(F._SLICES) == 0 and F._OPEN[0] is None
    finally:
        gate._reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------
# MP-B + MP-C on the FORMHP-PFGAP line
# ---------------------------------------------------------------------------------------------------------------------
def test_pfgap_line_carries_the_gil_and_overlap_fields_by_the_formulas():
    G._P["n"] = 0
    G.begin()
    now = time.perf_counter()
    G._P["t0"] = now - 1.0                       # the pass began exactly 1 s before ``now``
    # one slice wholly inside the pass (100 ms), one cut by the pass's start (50 ms of 100), one long before it
    F.l3wb_slice_done(now - 2.0, now - 1.5)      # (stamped in order of their ends, as the one write-behind thread does)
    F.l3wb_slice_done(now - 1.05, now - 0.95)
    F.l3wb_slice_done(now - 0.8, now - 0.7)
    GC.baton(2_000_000)                          # 2 ms of GIL hand-over wait inside the pass
    line = G.emit(types.SimpleNamespace(chunked_req=None), _batch(), 1000.0)
    f = _fields(line)
    for k in F2_PFGAP_KEYS:
        assert k in f, k
    assert float(f["other_l3wb_ms"]) == pytest.approx(150.0, abs=0.06)
    assert f["l3wb_slices"] == "2" and float(f["l3wb_slice_max_ms"]) == pytest.approx(100.0, abs=0.06)
    assert f["l3wb_trunc"] == "0"
    assert float(f["gil_lo_ms"]) == pytest.approx(2.0, abs=0.06)
    # the upper bound = pass wall minus the thread's on-CPU ms: the thread slept ~nothing on CPU for ~1 s of wall
    assert float(f["other_gil_ms"]) >= float(f["gil_lo_ms"])
    wall = float(f["other_gil_ms"]) + float(f["sched_cpu_ms"])        # wall = hi + on-CPU: the pass window, >= the 1 s it was set back
    assert 999.9 <= wall < 3000.0


def test_a_foreign_thread_holding_the_gil_gives_a_lower_bound_under_the_upper_bound():
    stop = threading.Event()

    def spin():
        x = 0
        while not stop.is_set():
            x += 1

    th = threading.Thread(target=spin, name="f2-spinner", daemon=True)
    th.start()
    try:
        G.begin()
        time.sleep(0.001)
        GC.native_wait(time.monotonic_ns() - 1_000_000)   # a GIL-free wait that ended 1 ms ago, taken back under the spinner's GIL
        time.sleep(0.01)
        line = G.emit(types.SimpleNamespace(chunked_req=None), _batch(), 12.0)
    finally:
        stop.set()
        th.join(2.0)
    f = _fields(line)
    assert float(f["gil_lo_ms"]) > 0.0
    assert float(f["other_gil_ms"]) >= float(f["gil_lo_ms"])


def test_pfgap_switch_off_is_the_line_as_before(monkeypatch):
    def run():
        G._P["n"] = 0
        G.begin()
        return G.emit(types.SimpleNamespace(chunked_req=None), _batch(), 25.0)

    on_line = run()
    monkeypatch.setenv("FLLIPER_FORMHP_F2GIL", "0")
    F.reset_switch()
    off_line = run()
    assert on_line is not None and off_line is not None
    for k in F2_PFGAP_KEYS:
        assert k + "=" not in off_line and k + "=" in on_line
    seg = re.compile(r"other_gil_ms=\S+ gil_lo_ms=\S+ sched_cpu_ms=\S+ other_l3wb_ms=\S+ l3wb_slices=\S+ l3wb_slice_max_ms=\S+ l3wb_trunc=\S+ ")
    assert seg.sub("", on_line) == off_line


# ---------------------------------------------------------------------------------------------------------------------
# MP-A on the FORMHP-PREFILLCLOCK line
# ---------------------------------------------------------------------------------------------------------------------
def _round(gap_gil_ns: int = 3_000_000, gap_s: float = 0.01):
    from flliper.srt.layers.moe import formhp_cold_stream as CS

    lines = []
    clk = CS.PrefillClock(rank=0, emit=lines.append)
    clk.begin_window(1, 128)
    GC.baton(7_000_000)          # before the first window: not a gap between windows
    clk.window_start()
    clk.window_end()
    GC.baton(gap_gil_ns)         # inside the gap between window 0 and window 1
    time.sleep(gap_s)
    clk.window_start()
    clk.window_end()
    GC.baton(11_000_000)         # after the last window: not a gap either
    clk.end_window()
    assert len(lines) == 1
    return lines[0]


def test_prefillclock_counts_only_the_growth_between_the_windows():
    f = _fields(_round())
    for k in F2_CLOCK_KEYS:
        assert k in f, k
    assert float(f["between_host_gil_ms"]) == pytest.approx(3.0, abs=0.01)   # not 7, not 11, not 21
    wait = float(f["other_between_wait_ms"])
    assert wait > 5.0                                                        # the 10 ms sleep sits in the gap
    assert float(f["between_host_gil_share"]) == pytest.approx(3.0 / wait, abs=0.02)
    assert "between_host_thr" not in f and "round_run_ms" not in f           # review P2: no census on the PREFILLCLOCK line (join FORMHP-PFPY over round=)


def test_prefillclock_switch_off_adds_no_key(monkeypatch):
    on_keys = set(_fields(_round()))
    monkeypatch.setenv("FLLIPER_FORMHP_F2GIL", "0")
    F.reset_switch()
    off_keys = set(_fields(_round()))
    assert on_keys - off_keys == set(F2_CLOCK_KEYS)
    assert off_keys <= on_keys


def test_window_edges_cost_integer_reads_only():
    """MP-A at a window edge: the gil clock's two integer fields, no lock, no census (the census runs at the round's begin and end)."""
    GC.baton(5)
    GC.native_wait(time.monotonic_ns() - 1000)
    assert GC.acc_ns() == GC.snapshot()["native"]["ns"] + GC.snapshot()["baton"]["ns"]
    import inspect

    from flliper.srt.layers.moe import formhp_cold_stream as CS

    for fn in (CS.PrefillClock.window_start, CS.PrefillClock.window_end, CS.PrefillClock.begin_window, CS.PrefillClock.end_window):
        src = inspect.getsource(fn)
        assert "census" not in src and "_LOCK" not in src and "snapshot" not in src


def test_census_text_deltas_and_the_missing_census():
    a = {1: ("main", (1e6, 2e6)), 2: ("wb", (0.0, 0.0)), 3: ("quiet", (5.0, 5.0))}
    b = {1: ("main", (4e6, 3e6)), 2: ("wb", (9e6, 1e6)), 3: ("quiet", (5.0 + 1e4, 5.0))}
    t = GC.census_text(a, b, 1, 10.0)
    assert t.startswith("run_ms=3.0 rq_ms=1.0 sleep_ms=6.0 thr=wb:9.0")
    assert "quiet" not in t                     # < 0.05 ms on CPU
    assert GC.census_text({}, b, 1, 10.0).startswith("run_ms=- rq_ms=- sleep_ms=-")


# ---------------------------------------------------------------------------------------------------------------------
# FEATURE-EFFECT f2-gil-l3wb: the shares by the design's formulas
# ---------------------------------------------------------------------------------------------------------------------
def _fe_line():
    from flliper.srt import feature_effect as fe

    return fe, fe.line_for(fe._FEATURES[F.NAME], 60.0)


def test_feature_effect_shares_follow_the_formulas():
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    # two passes: sched 100, other 30, tick 20 (other+tick = 50); gil upper 40, lower 10, overlap 25, longest slice 25
    for _ in range(2):
        F.observe_pass(100.0, 30.0, 20.0, {"hi_ms": 40.0, "lo_ms": 10.0, "l3wb_ms": 25.0, "l3wb_n": 1, "l3wb_slice_max_ms": 25.0, "l3wb_trunc": 0, "wb_t0": True})
    F.observe_between(3_000_000, 10.0)
    F.observe_between(1_000_000, 10.0)
    fe_, line = _fe_line()
    f = _fields(line)
    assert f["passes"] == "2" and float(f["other_tick_ms"]) == 100.0
    assert float(f["gil_lo_share"]) == pytest.approx(0.2) and float(f["gil_hi_share"]) == pytest.approx(0.8)
    assert float(f["l3wb_share"]) == pytest.approx(0.5)
    assert float(f["gil_hi_of_sched"]) == pytest.approx(0.4) and float(f["l3wb_of_sched"]) == pytest.approx(0.25)
    assert float(f["l3wb_slice_max_ms"]) == 25.0 and f["rounds"] == "2"
    assert float(f["between_gil_share"]) == pytest.approx(4.0 / 20.0)
    # labels over the SAME pass pair (of_sched): lo 10/100 = 0.1 < 0.25, hi 40/100 = 0.4 >= 0.25 -> the upper bound names the GIL; two overlapped passes
    # and no clean pass to compare with
    assert f["verdict"] == "GIL_UB+L3WB_NOREF" and f["passes_ov"] == "2" and f["passes_cl"] == "0"
    fe.reset_for_tests()


def test_feature_effect_label_names_a_certain_gil_and_neither():
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    F.observe_pass(100.0, 40.0, 10.0, {"hi_ms": 45.0, "lo_ms": 30.0, "l3wb_ms": 0.0, "l3wb_n": 0, "l3wb_slice_max_ms": 0.0, "l3wb_trunc": 0, "wb_t0": False})
    assert _fields(_fe_line()[1])["verdict"] == "GIL"       # lo 30 / sched 100 >= 0.25, no overlapped pass -> no L3WB token
    fe.reset_for_tests()
    F.observe_pass(100.0, 40.0, 10.0, {"hi_ms": 1.0, "lo_ms": 0.0, "l3wb_ms": 0.0, "l3wb_n": 0, "l3wb_slice_max_ms": 0.0, "l3wb_trunc": 0, "wb_t0": False})
    assert _fields(_fe_line()[1])["verdict"] == "NEITHER"
    fe.reset_for_tests()


def _pass(ov: bool, den: float = 50.0, hi: float = 1.0, lo: float = 0.0, sched: float = 100.0, overlap_during: bool = None):
    """``ov`` = a write-behind slice was open at the pass's begin (the class); ``overlap_during`` = a slice overlapped the pass (default: as ``ov``)."""
    od = ov if overlap_during is None else overlap_during
    F.observe_pass(sched, den * 0.6, den * 0.4, {"hi_ms": hi, "lo_ms": lo, "l3wb_ms": 10.0 if od else 0.0, "l3wb_n": 1 if od else 0,
                                                 "l3wb_slice_max_ms": 10.0 if od else 0.0, "l3wb_trunc": 0, "wb_t0": ov})


def test_lo_is_never_above_hi_in_the_window_sums():
    """review P4: the raw gil_lo of a pass may exceed its upper bound (process-wide clock); the window uses min(lo, hi)."""
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    _pass(False, hi=5.0, lo=80.0)
    f = _fields(_fe_line()[1])
    assert float(f["gil_lo_of_sched"]) == pytest.approx(0.05) and float(f["gil_hi_of_sched"]) == pytest.approx(0.05)
    fe.reset_for_tests()


def test_l3wb_label_is_the_difference_between_overlapped_and_clean_passes():
    """review P5: the natural A/B of one window: other+tick per pass WITH a write-behind overlap vs WITHOUT, with a minimum pass count."""
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    for _ in range(F.MIN_PASSES):
        _pass(True, den=100.0)
        _pass(False, den=40.0)
    f = _fields(_fe_line()[1])
    assert f["verdict"] == "L3WB" and float(f["other_tick_mean_ov_ms"]) == 100.0 and float(f["other_tick_mean_cl_ms"]) == 40.0
    assert f["passes_ov"] == str(F.MIN_PASSES) and f["passes_cl"] == str(F.MIN_PASSES)
    fe.reset_for_tests()
    for _ in range(F.MIN_PASSES):          # overlapped passes as cheap as the clean ones: the write-behind is not the cause
        _pass(True, den=42.0)
        _pass(False, den=40.0)
    assert _fields(_fe_line()[1])["verdict"] == "NEITHER"
    fe.reset_for_tests()
    for _ in range(F.MIN_PASSES - 1):      # too few overlapped passes
        _pass(True, den=100.0)
    _pass(False, den=40.0)
    assert _fields(_fe_line()[1])["verdict"] == "L3WB_THIN"
    fe.reset_for_tests()
    for _ in range(F.MIN_PASSES):          # nothing to compare with
        _pass(True, den=100.0)
    assert _fields(_fe_line()[1])["verdict"] == "L3WB_NOREF"
    fe.reset_for_tests()


def test_a1_a_thin_clean_class_is_no_reference():
    """review A1: 25 passes with write-behind at their start against ONE clean pass is noise, not an L3WB finding."""
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    for _ in range(25):
        _pass(True, den=100.0)
    _pass(False, den=10.0)
    f = _fields(_fe_line()[1])
    assert f["verdict"] == "L3WB_THIN" and f["passes_ov"] == "25" and f["passes_cl"] == "1"
    fe.reset_for_tests()


def test_a2_the_class_is_the_state_at_t0_not_the_overlap_during_the_pass():
    """review A2: long passes meet a slice more often than short ones. Here the passes have NO write-behind effect (other+tick 100 for the long
    ones, 40 for the short ones, whatever the write-behind does): every long pass overlaps a slice that BEGAN inside it, the short ones do not.
    Classed by overlap-during the old way gives L3WB; classed by the state at t0 (nothing was open at any begin) there is no ov pass at all."""
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    for _ in range(30):
        _pass(False, den=100.0, overlap_during=True)
        _pass(False, den=40.0, overlap_during=False)
    f = _fields(_fe_line()[1])
    assert f["passes_ov"] == "0" and f["passes_cl"] == "60" and "L3WB" not in f["verdict"]
    assert float(f["l3wb_share"]) > 0.0                    # the overlap itself stays a field
    fe.reset_for_tests()
    # the old classing (what A2 replaced): the same passes with ov = overlap-during would read L3WB
    for _ in range(30):
        _pass(True, den=100.0)
        _pass(False, den=40.0)
    assert _fields(_fe_line()[1])["verdict"] == "L3WB"
    fe.reset_for_tests()


def test_pass_begin_takes_the_open_slice_state_at_t0():
    F.l3wb_slice_open(5.0)
    assert F.pass_begin()[2] is True
    F.l3wb_slice_done(5.0, 5.1)
    assert F.pass_begin()[2] is False
    F.l3wb_slice_open(6.0)
    G._P["n"] = 0
    G.begin()
    assert G._P["f2"][2] is True
    f = F.pass_fields(time.perf_counter() - 0.01, G._P["f2"], time.perf_counter(), time.thread_time_ns())
    assert f["wb_t0"] is True
    F.l3wb_open_clear()


def test_h5_the_open_slice_is_matched_against_every_scanned_start():
    sl = [(0.010, 0.020), (0.030, 0.040), (0.050, 0.055)]       # the open slice (start .030) ended since the stamp was read; 2 newer slices followed
    o = F.overlap(0.0, 0.100, slices=sl, open_a=0.030)
    assert o["ms"] == pytest.approx(10.0 + 10.0 + 5.0) and o["n"] == 3


def test_h6_a_failed_pass_figure_is_counted_as_f2_err(monkeypatch):
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()

    def boom(*a, **k):
        raise RuntimeError("deque mutated during iteration")

    monkeypatch.setattr(F, "overlap", boom)
    G._P["n"] = 0
    G.begin()
    line = G.emit(types.SimpleNamespace(chunked_req=None), _batch(), 20.0)
    assert line is not None and "other_gil_ms=" not in line
    assert fe._FEATURES[F.NAME].counters.get("err") == 1.0
    fe.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------
# review P1: the ring scan costs O(slices of the pass), not O(ring)
# ---------------------------------------------------------------------------------------------------------------------
class _CountingRing:
    """An ordered ring that counts the entries a scan touches (``reversed``) -- the pin of the early exit."""

    def __init__(self, items):
        self.items = list(items)
        self.touched = 0

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

    def __reversed__(self):
        for it in reversed(self.items):
            self.touched += 1
            yield it


def _full_ring(n=F.SLICES_MAX):
    return [(0.025 * i, 0.025 * i + 0.010) for i in range(n)]    # 10 ms slices every 25 ms, ends monotone


def _naive(slices, t0, t1):
    return sum(max(0.0, min(b, t1) - max(a, t0)) for a, b in slices) * 1e3


def test_full_ring_scan_touches_only_the_slices_of_the_pass_and_equals_the_full_scan():
    ring = _full_ring()
    end = ring[-1][1]
    t0, t1 = end - 0.250, end + 0.001           # a 250 ms pass at the end of the ring: 10 slices
    cr = _CountingRing(ring)
    o = F.overlap(t0, t1, slices=cr)
    assert o["ms"] == pytest.approx(_naive(ring, t0, t1))
    assert cr.touched <= 12, cr.touched          # the 10 slices of the pass + the first one that ended before it (the stop)
    assert o["trunc"] is False                   # full ring, but its oldest slice ended long before t0: nothing lost
    # a pass that began before the oldest stamped slice ended: flagged, in O(1)
    o2 = F.overlap(ring[0][0] - 1.0, t1, slices=ring)
    assert o2["trunc"] is True


def test_full_ring_overlap_is_fast_on_the_real_ring():
    F.l3wb_reset()
    for a, b in _full_ring():
        F.l3wb_slice_done(a, b)
    end = F._SLICES[-1][1]
    best = min(_time_it(lambda: F.overlap(end - 0.250, end + 0.001)) for _ in range(30))
    assert best < 0.4e-3, best                   # the full copy + set cost ~2.3 ms at this size (review P1); the scan stops after ~11 entries


def _time_it(fn):
    t = time.perf_counter()
    fn()
    return time.perf_counter() - t


def test_overlap_retries_once_when_the_ring_is_mutated_during_the_scan():
    class _Flaky(_CountingRing):
        calls = 0

        def __reversed__(self):
            _Flaky.calls += 1
            if _Flaky.calls == 1:
                raise RuntimeError("deque mutated during iteration")
            return super().__reversed__()

    ring = _Flaky([(0.0, 0.010), (0.020, 0.030)])
    assert F.overlap(0.0, 1.0, slices=ring)["ms"] == pytest.approx(20.0) and _Flaky.calls == 2
    _Flaky.calls = 0

    class _Always(_Flaky):
        def __reversed__(self):
            raise RuntimeError("again")

    with pytest.raises(RuntimeError):
        F.overlap(0.0, 1.0, slices=_Always([(0.0, 0.01)]))


# ---------------------------------------------------------------------------------------------------------------------
# review P3: the stamp only where an extend can form; the unstamped extend pass is counted
# ---------------------------------------------------------------------------------------------------------------------
def test_stamp_only_with_a_waiting_or_chunked_request_and_ungated_extends_are_counted():
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    idle = types.SimpleNamespace(waiting_queue=[], chunked_req=None)
    G.begin(idle)
    assert G._P["f2"] is None                    # a decode / idle iteration pays no syscall
    G.begin(types.SimpleNamespace(waiting_queue=[object()], chunked_req=None))
    assert G._P["f2"] is not None
    G.begin(types.SimpleNamespace(waiting_queue=[], chunked_req=object()))
    assert G._P["f2"] is not None
    G.begin()                                    # no scheduler handed over (tests, old callers): stamped
    assert G._P["f2"] is not None
    # an extend pass that formed although the gate saw nothing: no f2 fields, counted as f2_ungated
    G.begin(idle)
    line = G.emit(types.SimpleNamespace(chunked_req=None), _batch(), 20.0)
    assert line is not None and "other_gil_ms=" not in line
    assert fe._FEATURES[F.NAME].counters.get("ungated") == 1.0
    fe.reset_for_tests()


def test_stamp_sits_next_to_t0_and_the_pass_end_uses_the_one_now():
    import inspect

    src = inspect.getsource(G.begin)
    assert src.index('_P["f2"] = _f2gil.pass_begin()') < src.index("_counters()")   # before the counters: they are not in the upper bound
    esrc = inspect.getsource(G.emit)
    assert "pass_fields(t0, f2base, now, cpu_end)" in esrc
    assert "import" not in inspect.getsource(F.pass_begin)      # no import inside the per-iteration function


def test_scheduler_passes_itself_to_pfgap_begin():
    import inspect

    from flliper.srt.managers import scheduler as S

    assert "_formhp_pfgap.begin(self)" in inspect.getsource(S)


def test_acc_ns_is_the_running_total():
    GC.reset()
    assert GC.acc_ns() == 0
    GC.baton(5)
    GC.native_wait(time.monotonic_ns() - 1000)
    snap = GC.snapshot()
    assert GC.acc_ns() == snap["native"]["ns"] + snap["baton"]["ns"] > 5
    GC.reset()
    assert GC.acc_ns() == 0


def test_feature_effect_is_fed_by_pfgap_and_quiet_when_off(monkeypatch):
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    G._P["n"] = 0
    G.begin()
    G.emit(types.SimpleNamespace(chunked_req=None), _batch(), 25.0)
    assert F.NAME in fe._FEATURES and fe._FEATURES[F.NAME].counters.get("passes") == 1.0
    fe.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_F2GIL", "0")
    F.reset_switch()
    G.begin()
    G.emit(types.SimpleNamespace(chunked_req=None), _batch(), 25.0)
    assert F.NAME not in fe._FEATURES
    fe.reset_for_tests()


def test_switch_defaults_on_in_the_registry():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_F2GIL.get() is True
