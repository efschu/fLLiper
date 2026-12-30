# SPDX-License-Identifier: Apache-2.0
"""formhp-d2d-1029: FORMHP-GRAPHCLOCK D2D fields -- the grid put's three parts (door trace PUT_GO / PUT_PAYLOAD) and the TRUE peer round
trip of the layers where the 5090 waited (rtt_waited). CPU only: the arithmetic, the header constants, the line, and the real grid put
kernel (host simulation) writing the two stamps in order.

Why rtt_waited: ``peer_rtt`` = request stored -> wait done = max(peer round trip, the 5090's own host tier); the S5 "flight 18-21 us"
(peer_rtt - compute - xfer) measured the host where the 5090 came later, against a measured BAR1 ping-pong of 1.6 us per direction
(d2d_bench_1029_133200).
"""

from __future__ import annotations

import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

import test_formhp_barput_1029 as bp
from test_formhp_barput_1029 import xsim  # noqa: F401 -- fixture
from flliper.srt import formhp_graphclock as gc
from flliper.srt.layers.moe import formhp_door as door
from flliper.srt.layers.moe import formhp_graph_ops as ops
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def test_put_slots_are_the_header_constants():
    text = open(door.header_path()).read()
    want = {k: int(v) for k, v in re.findall(r"#define FORMHP_TRACE_(\w+) (\d+)", text)}
    assert (want["PUT_GO"], want["PUT_PAYLOAD"]) == (gc.PUT_GO, gc.PUT_PAYLOAD)
    assert gc.PUT_GO not in (gc.STORE_ENTER, gc.REQ_STORED, gc.WAIT_ENTER, gc.WAIT_OK, gc.COPY_END, gc.DOOR_SKIPPED)


def test_put_split_arithmetic_and_refusals():
    L = 3
    X = torch.zeros((L, 8), dtype=torch.int64)
    D = torch.zeros((L, 8), dtype=torch.int64)
    for l in range(L):
        t = 1_000_000 * (l + 1)
        X[l, gc.STORE_ENTER], X[l, gc.REQ_STORED] = t, t + 19_000
        D[l, gc.PUT_GO], D[l, gc.PUT_PAYLOAD] = t + 6_000, t + 15_000
    D[2, gc.PUT_PAYLOAD] = 0  # an unstamped layer (the two-block put / older library)
    s = gc.put_split_from_trace(X, D, L)
    assert s == {"put_lead": [6.0, 6.0], "put_pay": [9.0, 9.0], "put_flag": [4.0, 4.0], "put_confirm": [], "put_own": [], "put_go": []}     # no stamp behind the settle: the lead stays whole
    D[1, gc.PUT_GO] = int(X[1, gc.REQ_STORED]) + 1  # out of order: skipped
    assert len(gc.put_split_from_trace(X, D, L)["put_lead"]) == 1


def test_the_lead_apart_waiting_for_the_host_and_the_kernels_own():
    """v100-1223: the settle's end is stamped; the layer behind one whose DONE wait was put off reads the host's memory in it, a round's first layer and the layer behind CPU lookups do not."""
    L = 4
    X, D = torch.zeros((L, 8), dtype=torch.int64), torch.zeros((L, 8), dtype=torch.int64)
    for l, (settled, put_off) in enumerate(((2_500, 1), (5_500, 1), (5_700, 0), (2_600, 0))):                # layer 3 stands behind layer 2, which waited for the CPU itself
        t = 1_000_000 * (l + 1)
        X[l, gc.STORE_ENTER], X[l, gc.REQ_STORED] = t, t + 19_000
        D[l, gc.STORE_ENTER], D[l, gc.PUT_GO], D[l, gc.PUT_PAYLOAD], D[l, gc.DOOR_SKIPPED] = t + settled, t + settled + 1_000, t + 15_000, put_off
    s = gc.put_split_from_trace(X, D, L)
    assert s["put_own"] == [2.5, 2.6] and s["put_confirm"] == [5.5, 5.7] and s["put_go"] == [1.0] * 4 and s["put_lead"] == [3.5, 6.5, 6.7, 3.6]


def test_rtt_waited_only_where_the_host_waited():
    L = 2
    X = torch.zeros((L, 8), dtype=torch.int64)
    for l, (we, f0, f1) in enumerate([(50_000, 40_000, 45_000), (50_000, 60_000, 80_000)]):  # layer 0: partials in before the wait
        X[l, gc.REQ_STORED], X[l, gc.WAIT_ENTER], X[l, gc.WAIT_OK] = 10_000, we, 90_000
        X[l, gc.SEAT_SEEN[0]], X[l, gc.SEAT_SEEN[1]], X[l, gc.SEATS_STAMPED] = f0, f1, 1
    legs = gc.legs_from_trace(X, L)
    assert legs["rtt_waited"] == [70.0]  # only layer 1: max seen 80 us - request stored 10 us
    assert len(legs["seat0"]) == 2


def test_grid_put_kernel_stamps_go_and_payload_in_order(xsim):  # noqa: F811
    x, d = bp._eps(2)
    xt = torch.zeros((bp.LAYERS, gc.TRACE_STRIDE), dtype=torch.int64)
    dt = torch.zeros((bp.LAYERS, gc.TRACE_STRIDE), dtype=torch.int64)
    s = ops._PutDoorScratch(x, d, lambda n: torch.zeros(int(n), dtype=torch.uint8), 8, round_no=3)
    s.xep.trace, s.dep.trace = xt.data_ptr(), dt.data_ptr()
    gen = torch.Generator().manual_seed(2)
    h = torch.randn(8, bp.HID, generator=gen).to(torch.bfloat16)
    ids = torch.randint(0, 32, (8, bp.TOPK), generator=gen, dtype=torch.int32)
    w = torch.rand(8, bp.TOPK, generator=gen)
    tier = torch.randint(0, 3, (32,), generator=gen, dtype=torch.uint8)
    for order in (0, 1):
        bp._put_grid(xsim, 3, order)(s.xep, s.dep, h, ids, w, 8, 1, tier, 32, s.seat_ctl, ids, w, s.door_ctl)
        X, Dd = xt[1].tolist(), dt[1].tolist()
        assert 0 < X[gc.STORE_ENTER] <= Dd[gc.PUT_GO] <= Dd[gc.PUT_PAYLOAD] <= X[gc.REQ_STORED], (order, X, Dd)
        sp = gc.put_split_from_trace(xt, dt, bp.LAYERS)
        assert len(sp["put_lead"]) >= 1


def test_graphclock_line_carries_the_new_fields():
    import test_formhp_graphclock_1026 as tg

    lines = []
    clk = gc.FormhpGraphClock(3, "cpu", every=1, per_line=1, rank=0, emit=lines.append)
    X, D = tg._table(3)
    for l in range(3):  # grid-put stamps inside each layer's put
        D[l, gc.PUT_GO] = int(X[l, gc.STORE_ENTER]) + 1_000
        D[l, gc.PUT_PAYLOAD] = int(X[l, gc.STORE_ENTER]) + 3_000
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(D)
    clk.before_replay()
    clk.after_replay()
    kv = gc.parse_clock_line(lines[0])
    assert kv["put_lead_us"] == "1.0/1.0" and kv["put_pay_us"] == "2.0/2.0"
    assert {"put_confirm_us", "put_own_us", "put_go_us"} <= set(kv)
    assert "rtt_waited_us" in kv and "rtt_waited_n" in kv


def test_readback_and_fence_once_switches_on_both_endpoints(monkeypatch):
    """KERNEL_NO_READBACK (default on) drops bit 0, KERNEL_FENCE_ONCE (default on) sets bit 1, on the host's exchange endpoint and on the
    peer's endpoint; the old FLLIPER_FORMHP_BAR1_FENCE=0 still turns the read-back off either way."""
    import test_formhp_graph_ops_v1025 as go
    from flliper.srt import formhp_peer_graph as pg

    for nrb, once, bar1, want_rb in (("1", "1", "1", 0), ("0", "1", "1", 1), ("0", "0", "1", 1), ("0", "1", "0", 0)):
        monkeypatch.setenv("FLLIPER_FORMHP_KERNEL_NO_READBACK", nrb)
        monkeypatch.setenv("FLLIPER_FORMHP_KERNEL_FENCE_ONCE", once)
        monkeypatch.setenv("FLLIPER_FORMHP_BAR1_FENCE", bar1)
        ex, _g = go._host_exchange()
        ep = ops.xchg_endpoint(ex, 0xD000, deadline_ns=1)
        want = want_rb * ops.READBACK_ON | (ops.FENCE_ONCE if once == "1" else 0)
        assert ep.readback == want, (nrb, once, bar1, ep.readback)
        src = __import__("inspect").getsource(pg.peer_endpoint)
        assert "kernel_no_readback_on" in src and "readback_word" in src
