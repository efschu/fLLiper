# SPDX-License-Identifier: Apache-2.0
"""formhp-pdconc-1029, Q1 review pdconc1b round 2 (30.10.): R2-1 a PREPARE / a finished copy's ack is applied while the other
lane is open (COMMIT / LAND still wait), R2-2 no wait on the other lane's end event without a record, R2-3 a side read that
failed mid-round completes its lane-P round and goes on on stage 1, R2-4 the side stream is the warmed one, S12 the
green-context event self-test (FAIL = stage 1, named)."""

from __future__ import annotations

import os
import sys
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

from flliper.srt import formhp_pdconc as P
from flliper.srt import formhp_pdconc_tsafe as T
from flliper.srt.layers.moe import formhp_lane as fl
from flliper.srt.layers.moe.formhp_control import KIND_COMMIT, KIND_LAND, KIND_PREPARE, kind_holds_rounds
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in list(os.environ):
        if k.startswith("FLLIPER_FORMHP_PDCONC"):
            monkeypatch.delenv(k, raising=False)
    P.reset_for_tests()
    yield
    P.reset_for_tests()


# --- R2-1 / R2-2 -----------------------------------------------------------------------------------------------------------
class Ctl:
    """PeerControl's surface for the lanes: one outstanding record of ``kind``; an asynchronous PREPARE copy finishes when
    ``copy_done`` is set; ``_finish_inflight`` acks it (the map untouched), ``_apply_one`` applies the flagged record."""

    def __init__(self, kind):
        self.flag, self.applied, self.kind = 0, 0, kind
        self._inflight = None
        self.copy_done = threading.Event()
        self.acked = []
        self.map_flips = 0
        self.copy_started_at = None

    def pending(self):
        return self.flag > self.applied

    def pending_holds_rounds(self):
        return self.pending() and kind_holds_rounds(self.kind)

    def _finish_inflight(self):
        if self._inflight is None or not self.copy_done.is_set():
            return 0
        self.acked.append(self._inflight)
        self._inflight = None
        return 1

    def _apply_one(self):
        self.applied = self.flag
        if self.kind == KIND_PREPARE:
            self._inflight = ("prepare", self.flag)
            self.copy_started_at = time.monotonic()
        else:
            self.map_flips += 1
        return 1

    def apply_pending(self):
        n = self._finish_inflight()
        while self.pending():
            n += self._apply_one()
        return n


def _lanes(kind):
    ctl = Ctl(kind)

    def rt():
        return SimpleNamespace(control=ctl, exchange=SimpleNamespace(window=None, liveness=None))

    d, p = rt(), rt()
    lanes = fl.PeerLanes(d, p, wait_s=0.001)
    return lanes, ctl, d, p


def test_r2_1_prepare_applied_at_the_chunk_start_while_lane_d_is_armed():
    lanes, ctl, d, p = _lanes(KIND_PREPARE)
    assert lanes.begin(d)  # the pre-armed decode round is open
    ctl.flag = 1  # the cascade's PREPARE at the P chunk's round start
    t0 = time.monotonic()
    assert lanes.apply_control(p) == 1  # lane P at its boundary: the copy starts NOW, beside the open D round
    assert ctl.copy_started_at is not None and ctl.copy_started_at - t0 < 0.05
    assert lanes.stats["applied_beside_open"] == 1 and ctl.map_flips == 0
    ctl.copy_done.set()  # the copy finished while D is still open
    assert lanes.apply_control(p) == 1 and ctl.acked == [("prepare", 1)]  # acked without a D boundary
    lanes.end(d)


@pytest.mark.parametrize("kind", [KIND_COMMIT, KIND_LAND])
def test_r2_1_commit_and_land_still_wait_for_the_other_lanes_boundary(kind):
    lanes, ctl, d, p = _lanes(kind)
    assert lanes.begin(d)
    ctl.flag = 1
    assert lanes.apply_control(p) == 0 and ctl.map_flips == 0 and lanes.stats["deferred"] == 1
    lanes.end(d)
    assert lanes.apply_control(p) == 1 and ctl.map_flips == 1  # applied at a boundary with D closed


def test_r2_2_no_record_no_wait_on_the_other_lanes_end_event(monkeypatch):
    waits = []
    monkeypatch.setattr(fl, "_wait_event", lambda ev: waits.append(ev))
    lanes, ctl, d, p = _lanes(KIND_PREPARE)
    for _ in range(5):
        assert lanes.apply_control(p) == 0
    assert waits == []
    ctl.flag = 1
    lanes.apply_control(p)
    assert len(waits) == 1


# --- R2-3 --------------------------------------------------------------------------------------------------------------------
def _host_lanes():
    def rt():
        return SimpleNamespace(_cursor=SimpleNamespace(next_layer=0, round=0, broken=None),
                               tier_map=SimpleNamespace(tier_of=SimpleNamespace(device=torch.device("cpu"))),
                               exchange=SimpleNamespace(window=torch.zeros(4, dtype=torch.uint8),
                                                        geometry=SimpleNamespace(max_decode_rows=4)))

    return fl.HostLanes(rt(), rt())


def test_r2_3_side_abort_mid_round_completes_the_p_round_and_goes_on(monkeypatch):
    from flliper.srt import formhp_pfgraph as pf

    lanes = _host_lanes()
    fl.install_host(lanes)
    lanes.begin(fl.LANE_P)
    lanes.rt[fl.LANE_P]._cursor.next_layer = 5
    seen = []

    def finish(rows, device, why):
        seen.append((rows, device))
        lanes.rt[fl.LANE_P]._cursor.next_layer = 0  # the dummy windows 5..L-1 ran
        return "round-complete"

    monkeypatch.setattr(pf, "finish_open_round", finish)
    fl.abort("side read failed (test)", rows=16384, device="cpu")
    assert seen == [(16384, "cpu")]
    assert lanes.fatal is None and not lanes.is_open(fl.LANE_P) and fl.ready()[0] is False
    lanes.begin(fl.LANE_D)  # decode goes on, no named end
    lanes.end(fl.LANE_D)


def test_r2_3_round_completion_failing_still_ends_named(monkeypatch):
    from flliper.srt import formhp_pfgraph as pf

    lanes = _host_lanes()
    fl.install_host(lanes)
    lanes.begin(fl.LANE_P)
    lanes.rt[fl.LANE_P]._cursor.next_layer = 5
    monkeypatch.setattr(pf, "finish_open_round", lambda *a: (_ for _ in ()).throw(RuntimeError("door")))
    fl.abort("x", rows=128, device="cpu")
    assert lanes.fatal is not None and "layer 5" in lanes.fatal


def test_r2_3_side_driver_passes_the_chunk_rows(monkeypatch):
    got = []
    P.register_side_adapters(lane_abort=lambda why, rows=None, device=None: got.append((rows, device)))
    try:
        d = P.SideDriver(object(), ops=SimpleNamespace(fail=lambda *a: None))
        d._fail(SimpleNamespace(extend_num_tokens=8192), {"device": 0}, RuntimeError("b failed"))
        assert got == [(8192, 0)]
    finally:
        P.register_side_adapters(lane_abort=None)


# --- R2-4 --------------------------------------------------------------------------------------------------------------------
def test_r2_4_side_stream_is_the_warmed_tsafe_stream(monkeypatch):
    monkeypatch.setattr(T, "side_stream", lambda device=None: "tsafe-side-stream")
    assert P.side_stream_for([None]) == "tsafe-side-stream"
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_TSAFE", "0")
    own = ["own-stream"]
    assert P.side_stream_for(own) == "own-stream"


# --- S12 ---------------------------------------------------------------------------------------------------------------------
class _Res:
    def __init__(self, n):
        self.sm = SimpleNamespace(smCount=n)


def _splitter(dev, counts):
    return ["P-stream", "D-stream"], [_Res(88), _Res(82)]


def test_s12_green_selftest_ok_builds_the_partition():
    calls = []
    assert P.green_split(device="cuda:0", splitter=_splitter,
                         selftest=lambda s, d: calls.append(s) or (True, "ordered")) == ("P-stream", "D-stream")
    assert calls == ["P-stream"] and P.green_selftest_failed() is None


def test_s12_green_selftest_fail_is_stage_1_named(monkeypatch):
    assert P.green_split(device="cuda:0", splitter=_splitter, selftest=lambda s, d: (False, "sum 0 != 7168")) is None
    assert "7168" in P.green_selftest_failed()
    monkeypatch.setattr(P, "lane_ready", lambda: (True, "lane"))
    ok, why = P.side_path_ready()
    assert not ok and "self-test FAIL" in why


def test_s12_the_real_selftest_reports_without_cuda():
    ok, line = P.green_event_selftest(object(), "cpu")
    assert ok is False and line  # no CUDA here: named, never raises
