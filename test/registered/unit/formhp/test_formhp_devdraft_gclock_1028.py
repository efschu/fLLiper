# SPDX-License-Identifier: Apache-2.0
"""formhp-devdraft-gclock-1028: FORMHP-GRAPHCLOCK with the fused put+door launch (FORMHP-PUTDOOR, 7611377d2).

formb167 (c4c11009b): every GRAPHCLOCK sample invalid (``samples=0 invalid=8 marks=0/0``) -- the clock refused any layer whose door store
did not start after the put ended, and the fused launch runs the two blocks side by side. The clock now segments a fused layer as one
launch (put = the launch, door_store = 0, host tier from the launch's end) and keeps the serial order check unchanged otherwise.
CPU only. Red on 57376eae9."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

from flliper.srt import formhp_graphclock as gc  # noqa: E402


def _table(layers, *, fused, start=10_000_000, dense=1_000_000):
    """One replay's stamps (ns). Fused: the door block starts 1 us after the put block and ends 2 us after it (overlap)."""
    X = torch.zeros((layers, gc.TRACE_STRIDE), dtype=torch.int64)
    D = torch.zeros((layers, gc.TRACE_STRIDE), dtype=torch.int64)
    t = start
    for l in range(layers):
        if l:
            t += dense
        x0 = t
        x1 = x0 + 10_000
        if fused:
            d0, d1 = x0 + 1_000, x1 + 2_000
        else:
            d0, d1 = x1 + 1_000, x1 + 11_000
        end = max(x1, d1)
        x2 = end + 50_000
        x3 = x2 + 100_000
        x4 = x3 + 6_000
        d2 = x4 + 2_000
        d3 = d2 + 1_000
        d4 = d3 + 5_000
        X[l, :5] = torch.tensor([x0, x1, x2, x3, x4])
        D[l, :5] = torch.tensor([d0, d1, d2, d3, d4])
        t = d4
    return X, D


def test_fused_layers_are_valid_samples_with_put_as_the_launch():
    X, D = _table(3, fused=True)
    assert gc.segments_from_trace(X, D, 3) is None  # the serial order check refuses an overlapping put / door store
    s = gc.segments_from_trace(X, D, 3, put_door_fused=True)
    assert s is not None
    assert s["put"] == 3 * 12_000.0  # max(X1, D1) - min(X0, D0)
    assert s["door_store"] == 0.0
    assert s["host_tier"] == 3 * 50_000.0
    assert s["dense"] == 2 * 1_000_000.0
    assert s["peer_wait"] == 3 * 100_000.0


def test_serial_layers_are_priced_as_before():
    X, D = _table(3, fused=False)
    s = gc.segments_from_trace(X, D, 3)
    assert s is not None and s["put"] == 3 * 10_000.0 and s["door_store"] == 3 * 10_000.0 and s["host_tier"] == 3 * 50_000.0


def test_fused_still_refuses_a_torn_block():
    X, D = _table(2, fused=True)
    D[1, 1] = D[1, 0] - 1  # the door block's end before its start
    assert gc.segments_from_trace(X, D, 2, put_door_fused=True) is None
    X, D = _table(2, fused=True)
    X[1, 2] = X[1, 1] - 5_000  # the peer wait entered before the launch ended
    assert gc.segments_from_trace(X, D, 2, put_door_fused=True) is None


def test_clock_counts_fused_samples_when_told():
    lines = []
    clk = gc.FormhpGraphClock(3, "cpu", every=1, per_line=2, emit=lines.append)
    X, D = _table(3, fused=True)
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(D)
    clk.put_door_fused_fn = lambda: True
    for _ in range(2):
        clk.before_replay()
        clk.after_replay()
    kv = gc.parse_clock_line(lines[0])
    assert kv["samples"] == "2" and kv["invalid"] == "0"
    assert kv["put_ms"] == "0.04/0.04" and kv["door_store_ms"] == "0.00/0.00"
