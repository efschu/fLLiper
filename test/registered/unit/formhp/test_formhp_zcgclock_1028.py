# SPDX-License-Identifier: Apache-2.0
"""formhp-zcgclock-1028: the chain fused put+door launch -> FORMHP-GRAPHCLOCK sample -> ZC cost model -> the 5090 in the ZC plan.

formb167 (c4c11009b) / 57376eae9: FORMHP-PUTDOOR (7611377d2) made every GRAPHCLOCK sample invalid (``samples=0 invalid=8``), so
``formhp_zc.observe_clock`` was never called: the whole boot ran on the seeds (``base_ms host/peer1/peer2=0.190/0.100/0.100@rows=0
base_obs=0 door_bind=- probes=0``) and the 5090 got no zero-copy share in any of 324 plans (``experts cpu/host/peer1/peer2=113/0/31/6``).
b5901c73f segments the fused launch; formb169 (1b67d81a2) measured host_tier_ms 4.82-5.16 over 48 layers again and the 5090 took
55/51/48/9-like shares at rows 29/46. The existing tests check the two halves apart (segments_from_trace; observe_clock with a hand-made
sample); this one runs the clock's own poll into an installed ZcHost, so a stamp layout the clock refuses shows up as the 5090
dropping out of the plan. CPU only. Red on 57376eae9."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_formhp_zc3_1027 import BS6_DOOR, _world  # noqa: E402

from flliper.srt import formhp_graphclock as gc  # noqa: E402
from flliper.srt.layers.moe import formhp_zc as Z  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

L = 2
ROWS = 43  # formb169/170 bs6 verify rows (FORMHP-ZC @rows=43)
HOST_TIER_NS = 104_000  # formb169 GRAPHCLOCK host_tier_ms ~5.0 over 48 layers -> ~0.104 ms a layer (seed: 0.19)
DOOR_WAIT_NS = 40_000  # the CPU door answers last in every layer (> DOOR_BIND_NS): door_bind 1.0, the plan probes a GPU without a share


def _fused_table(layers, host_tier_ns=HOST_TIER_NS, door_wait_ns=DOOR_WAIT_NS, start=10_000_000, dense=140_000):
    """One replay's stamps (ns) as FORMHP-PUTDOOR writes them: put and door store as two blocks of ONE launch, side by side."""
    X = torch.zeros((layers, gc.TRACE_STRIDE), dtype=torch.int64)
    D = torch.zeros((layers, gc.TRACE_STRIDE), dtype=torch.int64)
    t = start
    for l in range(layers):
        if l:
            t += dense
        x0 = t
        x1 = x0 + 8_000
        d0, d1 = x0 + 500, x1 + 400  # the door block overlaps the put block
        x2 = max(x1, d1) + host_tier_ns
        x3 = x2 + 3_000
        x4 = x3 + 8_000
        d2 = x4 + 1_000
        d3 = d2 + door_wait_ns
        d4 = d3 + 2_000
        X[l, :5] = torch.tensor([x0, x1, x2, x3, x4])
        D[l, :5] = torch.tensor([d0, d1, d2, d3, d4])
        t = d4
    return X, D


def _clock_with_zc(fused_fn):
    _a, _sh, zc, tier, cpu_row, heat = _world(R=16)
    # the formb167 start: the seed plan at bs6 door work gives the 5090 nothing (its seed existing load 0.19 ms a layer)
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=ROWS, door=BS6_DOOR)
    assert all(c[Z.OWNER_HOST] == 0 for c in zc.last_counts), zc.last_counts
    zc.last_rows = ROWS
    clk = gc.FormhpGraphClock(L, "cpu", every=1, per_line=8, emit=lambda s: None)
    X, D = _fused_table(L)
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(D)
    if fused_fn is not None:
        clk.put_door_fused_fn = fused_fn
    return zc, clk, (tier, cpu_row, heat)


def _replays(clk, n):
    for _ in range(n):
        clk.before_replay()
        clk.after_replay()


def test_fused_put_door_samples_reach_the_zc_model_and_the_5090_takes_a_share():
    zc, clk, (tier, cpu_row, heat) = _clock_with_zc(lambda: True)
    Z.install(zc)
    try:
        _replays(clk, 32)
    finally:
        Z.install(None)
    assert int(zc.stats.get("base_obs", 0)) == 32, zc.line()
    host_base = zc.base_by_rows[ROWS][Z.OWNER_HOST]
    assert 0.09 < host_base < 0.12, zc.base_by_rows  # converges onto the measured ~0.104, not the 0.19 seed
    assert zc.door_bind_frac is not None and zc.door_bind_frac >= 0.5, zc.door_bind_frac
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=ROWS, door=BS6_DOOR)
    # formb166: door_bind 0.27-0.60, probes 8622 -- the 5090 the min-max gives nothing is probed back with a share it measures with
    assert zc.probes > 0, zc.line()
    assert all(c[Z.OWNER_HOST] > 0 for c in zc.last_counts), (zc.last_counts, zc.line())
    assert int(((zc.owner_h == Z.OWNER_HOST)).sum()) >= L, zc.owner_h  # the owner table the kernels read carries 5090 rows
    line = zc.line()
    assert "base_obs=32" in line and f"@rows={ROWS}" in line and "door_bind=1.00" in line, line


def test_unwired_clock_refuses_the_fused_samples_and_the_5090_stays_out():
    # the formb167 state (put+door fused, the clock not told): every sample refused, the model never observes, host keeps 0
    zc, clk, (tier, cpu_row, heat) = _clock_with_zc(None)
    Z.install(zc)
    try:
        _replays(clk, 32)
    finally:
        Z.install(None)
    assert int(zc.stats.get("base_obs", 0)) == 0
    assert zc.door_bind_frac is None
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=ROWS, door=BS6_DOOR)
    assert zc.probes == 0
    assert all(c[Z.OWNER_HOST] == 0 for c in zc.last_counts), zc.last_counts
    line = zc.line()
    assert "base_obs=0" in line and "door_bind=-" in line and "probes=0" in line, line  # the formb167 line
