# SPDX-License-Identifier: Apache-2.0
"""formhp-pfgil-1028: what the GIL costs a prefill round (FORMHP-PFPY gil fields) and the round-scoped switch interval.

A prefill window's flag spins run in C++ with the GIL released
(formhp_pfcpp, ctypes.CDLL); when the flag is in, the thread needs the GIL back -- held by a background Python thread it waits up
to the switch interval (5 ms default). The wavefront hands the baton between its range threads with a Condition: the woken range
needs the GIL too. Both delays are measured (the C side stamps when its wait ended) and printed per round; a round that measured
them raises the next prefill rounds' switch interval cap (sys.setswitchinterval, restored at every round end).
"""

import os
import sys
import threading
import time

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_gilclock as G  # noqa: E402
from flliper.srt import formhp_pfpy as PF  # noqa: E402
from flliper.srt.layers.moe import formhp_pfcpp as PC  # noqa: E402


def _fields(line):
    out = {}
    for tok in line.split(" (")[0].split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


@pytest.fixture(autouse=True)
def _fresh():
    G.reset()
    base = sys.getswitchinterval()
    yield
    sys.setswitchinterval(base)
    G.reset()


def test_native_wait_counts_the_gil_reentry_after_a_c_wait():
    end = time.monotonic_ns() - 2_000_000  # the C side ended its wait 2 ms ago
    d = G.native_wait(end)
    assert d >= 2_000_000
    s = G.snapshot()
    assert s["native"]["n"] == 1 and s["native"]["slow"] == 1 and s["native"]["ns"] >= 2_000_000
    G.native_wait(time.monotonic_ns() + 10_000)  # a clock ahead of us: clamped to 0, never negative
    assert G.snapshot()["native"]["n"] == 2 and G.snapshot()["native"]["ns"] >= 2_000_000


def test_pfcpp_wait_stamps_its_end_and_feeds_the_clock():
    PC.prepare(("cpu",), wait=True)
    win = torch.zeros(16, dtype=torch.uint8)
    win[4:8].view(torch.uint32).fill_(5)
    n0 = G.snapshot()["native"]["n"]
    got = PC.wait_u32(win, 4, 5, 0.5)
    assert got is not None and got[0]
    assert G.snapshot()["native"]["n"] == n0 + 1

    # a background thread that holds the GIL in pure Python while the flag comes in: the re-entry is measured
    stop = threading.Event()

    def hog():
        while not stop.is_set():
            sum(range(2000))

    th = threading.Thread(target=hog)
    w = win[8:12].view(torch.uint32)

    def late():
        time.sleep(0.02)
        w.fill_(7)

    sys.setswitchinterval(0.005)
    th.start()
    lt = threading.Thread(target=late)
    lt.start()
    try:
        before = G.snapshot()["native"]["ns"]
        for _ in range(20):
            PC.wait_u32(win, 8, 7, 0.5)
        lt.join()
    finally:
        stop.set()
        th.join()
    assert G.snapshot()["native"]["ns"] > before  # some re-entry time was measured (a hog was running)


def test_round_gil_fields_are_deltas_of_the_round():
    G.native_wait(time.monotonic_ns() - 3_000_000)  # before the round: not counted
    r = G.RoundGil(switch=G.PrefillSwitch(engage_ms=1e9, interval_s=0.0))
    r.begin()
    G.native_wait(time.monotonic_ns() - 1_000_000)
    G.baton(700_000)
    f = _fields("X " + r.end(wall_ms=100.0))
    assert f["gil_n"] == "1" and 0.9 <= float(f["gil_ms"]) < 2.9
    assert f["baton_n"] == "1" and float(f["baton_ms"]) == pytest.approx(0.7, abs=0.01) and f["baton_slow"] == "1"
    assert "run_ms" in f and "thr" in f and f["switch_us"] == "-"


def test_switch_engages_after_a_measured_round_and_restores_every_round():
    base = sys.getswitchinterval()
    sw = G.PrefillSwitch(engage_ms=2.0, interval_s=0.00025)
    r = G.RoundGil(switch=sw)
    r.begin()
    assert sys.getswitchinterval() == base  # not engaged yet: untouched
    G.native_wait(time.monotonic_ns() - 3_000_000)  # 3 ms measured >= 2 ms
    f = _fields("X " + r.end(wall_ms=50.0))
    assert sw.engaged and sys.getswitchinterval() == base and f["switch_us"] == "-"
    r.begin()
    assert sys.getswitchinterval() == pytest.approx(0.00025)
    f = _fields("X " + r.end(wall_ms=50.0))
    assert sys.getswitchinterval() == base and f["switch_us"] == "250"


def test_a_round_left_open_never_strands_the_lowered_interval():
    base = sys.getswitchinterval()
    sw = G.PrefillSwitch(engage_ms=0.0, interval_s=0.0002)
    sw.engaged = True
    r = G.RoundGil(switch=sw)
    r.begin()
    assert sys.getswitchinterval() == pytest.approx(0.0002)
    r.begin()  # the previous round never ended (an exception mid-round): the base comes back first
    r.cancel()
    assert sys.getswitchinterval() == base


def test_switch_off_by_zero_interval_and_never_raises_the_interval():
    base = sys.getswitchinterval()
    sw = G.PrefillSwitch(engage_ms=0.0, interval_s=0.0)
    sw.engaged = True
    sw.enter()
    assert sys.getswitchinterval() == base
    sw.leave(0.0)
    sys.setswitchinterval(0.0001)
    sw2 = G.PrefillSwitch(engage_ms=0.0, interval_s=0.0005)
    sw2.engaged = True
    sw2.enter()
    assert sys.getswitchinterval() == pytest.approx(0.0001)  # a lower base (another owner's choice) is kept
    sw2.leave(0.0)
    assert sys.getswitchinterval() == pytest.approx(0.0001)


def test_pfpy_line_carries_the_gil_fields_and_cancel_restores():
    lines = []
    sw = G.PrefillSwitch(engage_ms=0.0, interval_s=0.0003)
    sw.engaged = True
    c = PF.PfPyClock(1, "peer", PF.PEER_SECTIONS, emit=lines.append, gil=G.RoundGil(switch=sw))
    base = sys.getswitchinterval()
    c.begin(4, 0)
    assert sys.getswitchinterval() == pytest.approx(0.0003)
    c.cancel()  # a decode round: no line, the interval is back
    assert not c.active and sys.getswitchinterval() == base and lines == []
    c.begin(5, 64)
    c.window_start()
    G.native_wait(time.monotonic_ns() - 1_000_000)
    c.window_end(chunks=1)
    line = c.end()
    f = _fields(line)
    assert lines == [line] and f["gil_n"] == "1" and f["switch_us"] == "300" and sys.getswitchinterval() == base


def test_wavefront_baton_handover_is_measured():
    from flliper.srt import formhp_pf_overlap as O

    wf = O.Wavefront(10, 5)
    order = []

    def a():
        order.append("a0")
        wf.switch()
        order.append("a1")

    def b():
        order.append("b0")
        wf.switch()
        order.append("b1")

    n0 = G.snapshot()["baton"]["n"]
    wf.run(a, b)
    assert order == ["a0", "b0", "a1", "b1"]
    assert G.snapshot()["baton"]["n"] - n0 >= 2
