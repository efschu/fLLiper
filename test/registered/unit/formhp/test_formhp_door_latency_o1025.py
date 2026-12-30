"""formhp-o-1025: the poller's latency options and instruments (CPU only, the C++ poller on a Python-played mailbox).

What is covered: the additive opts/stats_ex/trace API and its ABI, the per-request trace ring, the hiccup meter (a stall injected from inside
the poller thread through the store-trace hook), the in-round no-nap policy against the old nap policy (reqs_after_nap), SCHED_FIFO when the
sandbox allows it, the clwb write-back leaving the response bit-identical, the runtime wiring and the new defaults (deadline >= 500 ms).
No GPU, no busy loop: the only spinning is a few milliseconds on one pinned core.
"""

import ctypes
import os
import struct
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_formhp_door_wp15a import (  # noqa: E402,F401  (fixtures + the Python producer of the WP15a tests)
    EXIT_RELEASED,
    RUNNING,
    STORE_TRACE,
    Rig,
    lib as _lib_fixture,
    rigs,
)

from flliper.srt.layers.moe import formhp_door as D  # noqa: E402
from flliper.srt.layers.moe import formhp_door_runtime as R  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="stage-a-test-cpu")

lib = _lib_fixture
u32, u64, i32 = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32


@pytest.fixture(scope="module")
def olib(lib):
    L = lib
    L.formhp_poller_opts_abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
    L.formhp_poller_opts_defaults.argtypes = [ctypes.POINTER(R.PollerOptsC)]
    L.formhp_poller_set_opts.argtypes = [ctypes.c_void_p, ctypes.POINTER(R.PollerOptsC)]
    L.formhp_poller_set_opts.restype = ctypes.c_int
    L.formhp_poller_stats_ex.argtypes = [ctypes.c_void_p, ctypes.POINTER(R.PollerStatsExC)]
    L.formhp_poller_trace_read.argtypes = [ctypes.c_void_p, ctypes.POINTER(R.PollerTraceRecC), ctypes.c_int]
    L.formhp_poller_trace_read.restype = ctypes.c_int
    return L


def set_opts(olib, rig, **kw):
    o = R.PollerOptsC()
    olib.formhp_poller_opts_defaults(ctypes.byref(o))
    for k, v in kw.items():
        setattr(o, k, v)
    return olib.formhp_poller_set_opts(rig.h, ctypes.byref(o))


def stats_ex(olib, rig):
    x = R.PollerStatsExC()
    olib.formhp_poller_stats_ex(rig.h, ctypes.byref(x))
    return x


def serve(rig, n, gap_s=0.0):
    """P publishes seq 1..n one by one (each answered before the next), `gap_s` between requests."""
    for seq in range(1, n + 1):
        rig.p_publish(seq, 2, seed=seq)
        code, _ = rig.p_wait_done(seq)
        assert code == D.WAIT_OK, (seq, code)
        if gap_s:
            time.sleep(gap_s)


def test_opts_abi_and_defaults(olib):
    buf = (u64 * 3)()
    assert olib.formhp_poller_opts_abi(buf, 3) == 3
    assert tuple(buf) == (ctypes.sizeof(R.PollerOptsC), ctypes.sizeof(R.PollerStatsExC), ctypes.sizeof(R.PollerTraceRecC))
    o = R.PollerOptsC()
    olib.formhp_poller_opts_defaults(ctypes.byref(o))
    assert (o.inround_spin, o.sched_fifo_prio, o.resp_flush, o.trace_cap) == (1, 1, 0, 0)  # latency behaviours ON; clwb write-back OFF (formhp-s: measured net loss 5090 28.4 vs 21.1 us, 3080 30.8 vs 27.7 us); the trace is a diagnostic


def test_set_opts_only_before_start_and_validated(olib, rigs):
    r = rigs(lpr=2)
    assert set_opts(olib, r, sched_fifo_prio=100) == -1
    assert set_opts(olib, r, sched_fifo_prio=0, trace_cap=8) == 0
    r.start()
    assert set_opts(olib, r) == -1  # a running poller never changes policy under its own feet


def test_trace_ring_and_instruments(olib, rigs):
    r = rigs(lpr=3, nice=19)
    assert set_opts(olib, r, trace_cap=4, sched_fifo_prio=0) == 0  # cap 4: the ring keeps the LAST four of six
    r.start()
    serve(r, 6)
    buf = (R.PollerTraceRecC * 16)()
    n = olib.formhp_poller_trace_read(r.h, buf, 16)
    assert n == 4 and [buf[i].seq for i in range(n)] == [3, 4, 5, 6]
    for i in range(n):
        assert 0 < buf[i].t_seen_ns <= buf[i].t_tier0_ns <= buf[i].t_tier1_ns <= buf[i].t_done_ns
    x = stats_ex(olib, r)
    assert x.max_req_seen == 6 and x.tier_ns_sum > 0 and x.tier_ns_max > 0
    assert x.max_req_seen == r.status().next_seq - 1  # the request census and the served counter agree
    r.stop()


def test_trace_is_off_by_default(olib, rigs):
    r = rigs(lpr=2, nice=19).start()
    serve(r, 2)
    buf = (R.PollerTraceRecC * 4)()
    assert olib.formhp_poller_trace_read(r.h, buf, 4) == 0
    r.stop()


def test_hiccup_meter_sees_a_stall_injected_into_the_thread(olib, rigs, lib):
    """The poller thread is stopped for 40 ms from inside (the store-trace callback runs on it, at its heartbeat store): the meter must
    report a gap of that size, which is what a CFS starvation looks like from inside. A thread that never stalls reports a small gap."""
    r = rigs(lpr=4, nice=19)
    assert set_opts(olib, r, sched_fifo_prio=0) == 0
    seen = {"n": 0}

    def cb(addr, value):
        if addr == r.mb.base + D.OFF_BEAT:
            seen["n"] += 1
            if seen["n"] == 3:
                time.sleep(0.04)

    keep = STORE_TRACE(cb)
    lib.formhp_set_store_trace(keep)
    try:
        r.start()
        deadline = time.monotonic() + 5.0
        while seen["n"] < 4 and time.monotonic() < deadline:
            time.sleep(0.005)
    finally:
        lib.formhp_set_store_trace(STORE_TRACE(0))
    assert seen["n"] >= 4
    x = stats_ex(olib, r)
    assert x.max_gap_ns >= 30_000_000 and x.gaps_gt_10ms >= 1 and x.gaps_gt_1ms >= 1, (x.max_gap_ns, x.gaps_gt_10ms)
    assert x.max_gap_seq == 1  # it was waiting for the first request
    assert x.max_req_seen == 0  # and had never seen one: "stalled before a request" is distinguishable from "request lost"
    r.stop()


def _pinned_rig(rigs, olib, inround, **opts):
    allowed = sorted(os.sched_getaffinity(0))
    r = rigs(lpr=4, cpus=[allowed[-1]], nice=19, spin_ns=1000, sleep_ns=100_000)
    assert set_opts(olib, r, inround_spin=inround, sched_fifo_prio=0, **opts) == 0
    return r.start()


@pytest.mark.parametrize("inround", [1, 0])
def test_inround_policy_never_naps_between_the_layers_of_a_round(olib, rigs, inround):
    """spin window 1 us, nap 100 us, 5 ms between requests (a layer of GPU compute): with the new policy a request INSIDE a round finds the
    poller awake (reqs_after_nap counts only the idle-wait request, seq 1); with the WP15 policy every in-round request finds it napping."""
    r = _pinned_rig(rigs, olib, inround)
    time.sleep(0.03)  # idle: the first wait naps in both policies
    serve(r, 4, gap_s=0.005)
    x = stats_ex(olib, r)
    assert x.inround_spin_active == inround
    if inround:
        assert x.reqs_after_nap <= 1, x.reqs_after_nap  # only seq 1 (first of the round) may have been caught napping
    else:
        assert x.reqs_after_nap >= 3, x.reqs_after_nap  # seq 2..4 were all caught napping
    r.stop()


def test_inround_policy_needs_a_pinned_thread(olib, rigs):
    r = rigs(lpr=2, nice=19)  # unpinned: the bounded WDSPIN-1023 window stays
    assert set_opts(olib, r, inround_spin=1, sched_fifo_prio=1) == 0
    r.start()
    time.sleep(0.02)
    x = stats_ex(olib, r)
    assert x.inround_spin_active == 0 and x.rt_errno == 0 and x.sched_policy == 0  # unpinned: no FIFO either
    r.stop()


def test_sched_fifo_is_requested_for_a_pinned_poller_and_a_refusal_is_recorded(olib, rigs):
    allowed = sorted(os.sched_getaffinity(0))
    r = rigs(lpr=2, cpus=[allowed[-1]], nice=19, spin_ns=1000, sleep_ns=100_000)
    assert set_opts(olib, r, sched_fifo_prio=1) == 0
    r.start()
    time.sleep(0.05)
    x = stats_ex(olib, r)
    assert (x.sched_policy == 1 and x.rt_errno == 0) or (x.sched_policy == 0 and x.rt_errno != 0), (x.sched_policy, x.rt_errno)
    r.stop()


def test_probe_sched_fifo_returns_an_errno_or_zero():
    rc = R.probe_sched_fifo()
    assert isinstance(rc, int) and rc >= 0


@pytest.mark.parametrize("flush", [1, 0])
def test_response_write_back_leaves_the_response_bit_identical(olib, rigs, flush):
    r = rigs(lpr=2, nice=19)
    assert set_opts(olib, r, resp_flush=flush, sched_fifo_prio=0) == 0
    r.start()
    for seq in (1, 2):
        x, _ids, _w = r.p_publish(seq, 3, seed=seq)
        assert r.p_wait_done(seq)[0] == D.WAIT_OK
        want = b"".join(struct.pack("<I", int.from_bytes(x[i : i + 2], "little") << 16) for i in range(0, len(x), 2))
        assert r.resp_rows(seq, 3) == want  # stub tier: bf16 -> f32 widen, flush or not
    ex = stats_ex(olib, r)
    assert ex.resp_flush_active in (0, 1) and (flush == 1 or ex.resp_flush_active == 0)
    if ex.resp_flush_active:
        assert ex.flush_ns_sum > 0
    r.stop()


# ------------------------------------------------------------------------------------------------ constants / runtime wiring
def test_new_defaults_in_the_protocol():
    C = D.C
    assert C["FORMHP_DOOR_DEADLINE_DONE_NS"] >= 500_000_000 and C["FORMHP_DOOR_DEADLINE_REQ_NS"] >= 500_000_000  # soak: 50 ms aborted 7 of 10
    assert C["FORMHP_DOOR_COPY_THREADS"] <= C["FORMHP_DOOR_COPY_THREADS_MAX"] and C["FORMHP_DOOR_COPY_UNROLL"] <= C["FORMHP_DOOR_COPY_UNROLL_MAX"]
    # one fused copy trip pulls a whole default response: threads x unroll x 16 B >= max_rows x hidden x 4 B
    assert C["FORMHP_DOOR_COPY_THREADS"] * C["FORMHP_DOOR_COPY_UNROLL"] * 16 >= C["FORMHP_DOOR_MAX_ROWS"] * C["FORMHP_DOOR_HIDDEN"] * 4
    assert (C["FORMHP_COPY_SERIAL"], C["FORMHP_COPY_MLP"], C["FORMHP_COPY_FUSED"]) == (0, 1, 2)


def test_door_config_defaults_and_env(monkeypatch):
    for n in ("POLLER_RT_PRIO", "INROUND_SPIN", "RESP_FLUSH", "POLLER_TRACE_CAP"):
        monkeypatch.delenv(f"FLLIPER_FORMHP_DOOR_{n}", raising=False)
    c = R.DoorConfig.from_env()
    assert (c.poller_rt_prio, c.poller_inround_spin, c.resp_flush, c.poller_trace_cap) == (1, True, False, 4096)   # formhp-winfix-1102: the trace ring is on by default (FORMHP-GRAPHCLOCK door_prep_us / door_pub_us / door_turn_us)  # resp_flush default OFF (formhp-s)
    monkeypatch.setenv("FLLIPER_FORMHP_DOOR_POLLER_RT_PRIO", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_DOOR_INROUND_SPIN", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_DOOR_RESP_FLUSH", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_DOOR_POLLER_TRACE_CAP", "64")
    c = R.DoorConfig.from_env()
    assert (c.poller_rt_prio, c.poller_inround_spin, c.resp_flush, c.poller_trace_cap) == (0, False, True, 64)  # an explicit 1 still turns the write-back on


def test_runtime_wires_the_options_and_reports_the_scheduling(caplog):
    import logging

    from test_formhp_door_runtime_wp15c import make_runtime  # noqa: E402

    rt = make_runtime("shared", poller_rt_prio=0, poller_inround_spin=False, resp_flush=False, poller_trace_cap=16, poller_nice=19)
    try:
        with caplog.at_level(logging.INFO, logger="flliper.formhp.door"):
            rt.start()
        x = rt.status_ex(0)
        assert x.sched_policy == 0 and not x.resp_flush_active and not x.inround_spin_active and x.max_req_seen == 0
        assert rt.poller_trace(0) == []
        assert any("FORMHP-DOOR-POLLER-SCHED" in m for m in caplog.messages)  # said once per epoch what the poller really got
        with caplog.at_level(logging.WARNING, logger="flliper.formhp.door"):
            rt.restart_epoch(producer_quiesced=True, cause="o1025 test")
        assert rt.status_ex(0).max_gap_ns >= 0
    finally:
        rt.close()
