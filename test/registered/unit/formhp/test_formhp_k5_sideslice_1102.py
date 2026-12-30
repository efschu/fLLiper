# SPDX-License-Identifier: Apache-2.0
"""formhp-k5-sideslice-1102: the side chunk and the decode rounds take turns on the card at thread B's layer boundaries (Basalt b9f9b125
generate.cpp:9018 decode_share / :9670 the read between decode windows), instead of running at once.

230z5 (boot_weg2_..._1102_110326.D.log TP0): a 7552-row side chunk beside a decoding seat ran 12819 ms (589 tok/s) with
cold_compute 5214 ms, host_tier 1220, moe_card 11131 against 450 / 88 / 1563 for a serial 9024-row chunk (2304 ms); the rounds beside it took
~100 ms (bs1 best 18.7). CPU only, plain pytest, never -n.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import threading
import time

import pytest

from flliper.srt import formhp_pdconc as P
from flliper.srt import formhp_round_gate as RG
from flliper.srt.model_executor import vram_peak_window as vpw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Log:
    def __init__(self):
        self.lock = threading.Lock()
        self.items = []

    def add(self, *x):
        with self.lock:
            self.items.append(x)


class _Cuda:
    """torch.cuda for the gate: a per-thread current stream ("side" on thread B, "decode" elsewhere), events that remember the stream that
    recorded them, ``wait_event`` logged."""

    def __init__(self, log, side_ident):
        self.log, self.side_ident = log, side_ident

    def _name(self):
        return "side" if threading.get_ident() == self.side_ident[0] else "decode"

    def is_current_stream_capturing(self):
        return False

    def current_stream(self):
        cu = self

        class _S:
            def wait_event(self, e):
                cu.log.add("wait", cu._name(), e.stream)
        return _S()

    def Event(self):
        cu = self

        class _E:
            stream = None

            def record(self):
                self.stream = cu._name()
                cu.log.add("record", self.stream)
        return _E()


def _gate(monkeypatch, log, side_ident):
    g = getattr(P, "_SLICE", None)
    if g is None:
        return None
    g.cuda = _Cuda(log, side_ident)
    monkeypatch.setattr(P, "on_side_thread_now", lambda: threading.get_ident() == side_ident[0])
    return g


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in list(os.environ):
        if k.startswith("FLLIPER_FORMHP_PDCONC"):
            monkeypatch.delenv(k, raising=False)
    vpw._STATE.pop("round_wall_ms", None)
    RG.reset_for_tests(True)
    g = getattr(P, "_SLICE", None)
    if g is not None:
        g.deactivate()
        g.reset()
        g.cuda = None
    yield
    if g is not None:
        g.deactivate()
        g.reset()
        g.cuda = None
    if hasattr(RG, "set_round_hooks"):
        RG.set_round_hooks(None, None)
    vpw._STATE.pop("round_wall_ms", None)


def _run(monkeypatch, layers=12, rounds=5, layer_s=0.004, round_s=0.002, want=True, hook=True):
    """Thread B: ``layers`` layers (the layer hook at each start, then its kernels); the scheduler thread: ``rounds`` decode rounds (enter -> the
    round's kernels -> leave). Returns the log."""
    log = _Log()
    side_ident = [None]
    g = _gate(monkeypatch, log, side_ident)
    if g is not None:
        g.activate(want)
    started = threading.Event()

    def side():
        side_ident[0] = threading.get_ident()
        started.set()
        for i in range(layers):
            if hook and g is not None:
                g.boundary()
            log.add("layer", i, "begin")
            time.sleep(layer_s)
            log.add("layer", i, "end")

    th = threading.Thread(target=side)
    th.start()
    started.wait()
    t_end = time.perf_counter() + 2.0
    while hook and g is not None and want and g.t_boundary is None and time.perf_counter() < t_end:
        time.sleep(0.0005)  # the rounds come once thread B is inside its layer loop (a loaded host schedules it late)
    time.sleep(0.001)
    for k in range(rounds):
        RG.enter()
        log.add("round", k, "begin")
        time.sleep(round_s)
        log.add("round", k, "end")
        RG.leave()
        time.sleep(0.001)
    th.join(5)
    if g is not None:
        g.deactivate()
    return log.items, g


def _inside_rounds(items):
    """Chunk layers that STARTED while a decode round ran (between its begin and end)."""
    out, open_ = [], None
    for x in items:
        if x[0] == "round":
            open_ = x[1] if x[2] == "begin" else None
        elif x[0] == "layer" and x[2] == "begin" and open_ is not None:
            out.append((open_, x[1]))
    return out


def test_the_decode_round_runs_alone_and_the_chunk_resumes_behind_it(monkeypatch):
    items, g = _run(monkeypatch)
    assert _inside_rounds(items) == [], _inside_rounds(items)
    # GPU order by events: the round's stream waits for the chunk's park event, the chunk's stream for the round's event
    assert ("wait", "decode", "side") in items and ("wait", "side", "decode") in items
    assert g.stats["rounds_alone"] == 5 and g.stats["rounds_beside"] == 0


def test_without_the_layer_hook_the_round_never_waits(monkeypatch):
    t0 = time.perf_counter()
    items, g = _run(monkeypatch, hook=False, rounds=5)
    assert g.stats["rounds_alone"] == 0 and g.stats["d_wait_ms_max"] == 0.0
    assert time.perf_counter() - t0 < 1.0


def test_a_round_beside_a_long_layer_is_bounded_and_counted(monkeypatch):
    """Thread B inside one long layer: the scheduler waits at most its bound (1.5 x the measured layer interval, at most 250 ms) and the round
    runs beside the chunk -- the decode is never held behind a whole chunk."""
    items, g = _run(monkeypatch, layers=3, rounds=3, layer_s=0.4, round_s=0.002)
    assert g.stats["rounds_beside"] >= 1
    assert g.stats["d_wait_ms_max"] <= 1e3 * P._SliceGate.PARK_BOUND_MAX_S + 50.0


def test_no_decoding_seat_no_park(monkeypatch):
    items, g = _run(monkeypatch, want=False)
    assert g.stats["slices"] == 0 and g.stats["rounds_alone"] == 0


def test_the_slice_follows_the_measured_round_wall_and_decode_share(monkeypatch):
    """Slice = measured round wall / decode_share (Basalt 0.5): 25 ms rounds -> the chunk runs 50 ms between two parks; unmeasured -> it parks at
    every layer boundary (the decode side of the trade, no assumed number)."""
    log = _Log()
    g = _gate(monkeypatch, log, [None])
    g.activate(True)
    assert g.budget_s == 0.0  # unmeasured
    vpw._STATE["round_wall_ms"] = 25.0
    g.activate(True)
    assert abs(g.budget_s - 0.050) < 1e-9
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_DECODE_SHARE", "0.3")
    g.activate(True)
    assert abs(g.budget_s - 25.0 / 1e3 / 0.3) < 1e-9


def test_deactivate_releases_a_parked_chunk_and_clears_the_hooks(monkeypatch):
    log = _Log()
    side_ident = [None]
    g = _gate(monkeypatch, log, side_ident)
    g.activate(True)
    done = threading.Event()

    def side():
        side_ident[0] = threading.get_ident()
        g.boundary()  # parks (unmeasured budget)
        done.set()

    th = threading.Thread(target=side)
    th.start()
    assert g.parked.wait(1.0)
    g.deactivate()
    assert done.wait(1.0)
    th.join(1)
    assert RG._HOOKS == [None, None]


# ---------------------------------------------------------------------------------------------------------------------------
# review 53: no new cold-expert copy while the chunk is parked; the park bound follows the measured round wall
# ---------------------------------------------------------------------------------------------------------------------------
class _ColdSelf:
    """The state ``GpuStreamColdWave._prefetch_ahead`` reads, with no layer left to queue (``arenas.get`` -> None): a call that issues reaches
    the queue loop and moves the cursor; a held call returns before it."""

    def __init__(self):
        self.stats = {"prefetch_capped": 0, "prefetched_waves": 0}
        self._pf_cursor = None
        self._ahead = {}
        self.arenas = {}
        self.inflight_cap_experts = 0


def test_review53_a_parked_chunk_issues_no_new_prefetch_copy(monkeypatch):
    from flliper.srt.layers.moe.formhp_cold_stream import GpuStreamColdWave

    monkeypatch.setattr(P, "on_side_thread_now", lambda: True)  # the issuer runs on thread B
    g = P._SLICE if hasattr(P, "_SLICE") else None
    if g is not None:
        g.activate(True)  # unmeasured slice: the park is due at once
    cs = _ColdSelf()
    GpuStreamColdWave._prefetch_ahead(cs, 7, 8, [object(), object()], [None, None])
    assert cs._pf_cursor is None and cs.stats.get("prefetch_parked") == 1  # held: nothing issued, the cursor did not move
    g.set_want(False)  # no seat decodes any more: the chunk runs on
    GpuStreamColdWave._prefetch_ahead(cs, 7, 8, [object(), object()], [None, None])
    assert cs._pf_cursor == (8, 0)  # released: the prefetch walks on
    g.set_want(True)
    g.deactivate()
    cs2 = _ColdSelf()
    GpuStreamColdWave._prefetch_ahead(cs2, 3, 8, [object()], [None])
    assert cs2._pf_cursor == (4, 0) and "prefetch_parked" not in cs2.stats  # no side read: the classic prefetch


def test_review53_the_park_bound_follows_the_measured_round_wall(monkeypatch):
    g = P._SLICE
    assert g.park_max_s() == P._SliceGate.PARK_MAX_S  # unmeasured: the old bound
    vpw._STATE["round_wall_ms"] = 30.0
    assert abs(g.park_max_s() - 0.060) < 1e-9  # 2 x the measured round wall
