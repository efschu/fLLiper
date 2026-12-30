# SPDX-License-Identifier: Apache-2.0
"""formhp-pf1-1107 (PF1): the host's V100 flag and request put never block the issuing thread.

230v5k: ``PeerBar1Mapping.set_flag`` copied a pageable ctypes word into the V100 window (host-synchronous behind the compute stream):
1152 puts x 0.9-3.2 ms = 1.35 s of an 11k pass. Now flag and request put run through the C++ put ring (formhp_pfcpp.put), the consumed
flag on the inbox stream. CPU box: host memory is the window, the CPU build of the ring (formhp_pf_sim.cpp) executes the same call."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import ctypes
import logging
import os
import re
import sys
import time
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_pf1_effect as fx
from flliper.srt import formhp_pfpy as PF
from flliper.srt.layers.moe import formhp_pfcpp as PC
from flliper.srt.layers.moe import formhp_v100_host as vh
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2
from flliper.srt.layers.moe.formhp_transport import Bar1ExchangeTransport, RoutedExchangeTransport

PC.prepare(("cpu",), wait=True)

MOE = os.path.join(os.path.dirname(vh.__file__))
SEQ_PAD = 1 << 32


class _MockCuda:
    """barlink_bar1._Cuda's calls on host memory (UVA); ``memcpy_async`` is the HOST-SYNCHRONOUS pageable copy of the old path."""

    def __init__(self):
        self.calls = []

    def register_io(self, address, length):
        pass

    def dev_ptr(self, host_address):
        return host_address

    def memcpy_async(self, dst, src, n, stream):
        ctypes.memmove(dst, src, n)
        self.calls.append(("copy", dst, n))

    def memcpy(self, dst, src, n):
        ctypes.memmove(dst, src, n)

    def unregister(self, address):
        return True

    def sync(self):
        pass


class _Mapped:
    def __init__(self, n):
        self.buf = ctypes.create_string_buffer(n)
        self.address = ctypes.addressof(self.buf)

    def close(self):
        pass


def _mapping(*, ring=True, sim=True, fence=True, size=1 << 16):
    cu = _MockCuda()
    m = _Mapped(size)
    rw = {"kind": "bar1", "bdf": "0000:14:00.0", "bar1_offset": 0, "size": size, "runs": 1}
    r = vh.PeerBar1Mapping.map(rw, cuda=cu, mapper=lambda path, length, offset: m, stream=None, pf_sim=sim)
    r.ring_on, r.fence_on = ring, fence
    return r, cu


@pytest.fixture(autouse=True)
def _fresh():
    PC.reset_for_tests()
    for k in vh.PF1_STATS:
        vh.PF1_STATS[k] = 0
    vh._PF1_NAMED.clear()
    fx.reset_for_tests()
    vh.CONSUMED_PROBE.n, vh.CONSUMED_PROBE.pending, vh.CONSUMED_PROBE.done = 0, [], []
    yield
    PC.reset_for_tests()


def _payload(rows, seed=0):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn((rows, 16), generator=g).to(torch.bfloat16)
    ids = torch.randint(0, 99, (rows, 4), generator=g, dtype=torch.int32)
    w = torch.rand((rows, 4), generator=g)
    return h, ids, w


# ----------------------------------------------------------------------------------------------------- (1) set_flag on the ring
def test_set_flag_goes_through_the_ring_not_the_pageable_copy():
    r, cu = _mapping()
    r.set_flag(3, 8, 0xDEADBEEF)
    r.set_flag(3, 12, (1 << 32) + 5)
    assert int.from_bytes(r.read(8, 4), "little") == 0xDEADBEEF and int.from_bytes(r.read(12, 4), "little") == 5
    assert cu.calls == []  # MUTANT GUARD: any cudaMemcpyAsync of a pageable word (the host-synchronous copy) is red
    assert vh.PF1_STATS["ring_flags"] == 2 and vh.PF1_STATS["fallback_flags"] == 0
    with pytest.raises(vh.V100JoinError, match="overrun"):
        r.set_flag(3, (1 << 16) - 2, 1)


def test_ring_off_runs_the_old_copy_exactly():
    r, cu = _mapping(ring=False)
    r.set_flag(3, 8, 0xDEADBEEF)
    assert [c[0] for c in cu.calls] == ["copy"] and cu.calls[0][1:] == (r.dev_ptr + 8, 4)
    assert int.from_bytes(r.read(8, 4), "little") == 0xDEADBEEF
    assert vh.PF1_STATS["ring_flags"] == 0 and vh.PF1_STATS["fallback_flags"] == 0  # a switch off is no defect


def test_a_refused_ring_falls_back_by_name_and_counts(monkeypatch, caplog):
    r, cu = _mapping()
    monkeypatch.setattr(PC, "put", lambda *a, **k: False)
    with caplog.at_level(logging.WARNING):
        r.set_flag(3, 8, 7)
        r.set_flag(3, 12, 8)
    assert len(cu.calls) == 2 and int.from_bytes(r.read(8, 4), "little") == 7
    assert vh.PF1_STATS["fallback_flags"] == 2
    assert sum("FORMHP-PF1" in x.message and "did not take a flag" in x.message for x in caplog.records) == 1  # named once
    h, ids, w = _payload(2)
    assert r.put_parts(3, 0, (1, 0, 1, 2), (h, ids, w), flag=(64, 1)) is False  # the caller packs + puts
    assert vh.PF1_STATS["fallback_puts"] == 1


# ---------------------------------------------------------------------------------------- (2) put_parts with the flag in one entry
@pytest.mark.parametrize("rows", [1, 7])
def test_put_parts_with_flag_writes_the_python_bytes_and_the_fence(rows):
    h, ids, w = _payload(rows, seed=rows)
    seq, chunk, n_chunks, off, flag_off = (1 << 32) - 3, 1, 3, 0, 2048
    a, ca = _mapping()
    assert a.put_parts(3, off, (seq, chunk, n_chunks, rows), (h, ids, w), flag=(flag_off, (1 << 32) + 5))
    b, cb = _mapping(ring=False)
    payload = FormhpExchangeV2._pack(object.__new__(FormhpExchangeV2), seq, chunk, n_chunks, (h, ids, w))
    b.stage(payload)
    b.put(3, payload.data_ptr(), payload.numel(), off)
    b.set_flag(3, flag_off, (1 << 32) + 5)
    assert a.read(0, 4096) == b.read(0, 4096)          # the same bytes: header, rows, ids, weights, flag
    assert ca.calls == [] and len(cb.calls) == 2       # the ring made no pageable copy; the old path made two
    assert vh.PF1_STATS["ring_puts"] == 1 and vh.PF1_STATS["fences"] == 1
    # the fence ran: it read the window's first word (the header's seq) into the local fence word, BEFORE the flag
    assert int(a._fence_word[0]) & 0xFFFFFFFF == seq % SEQ_PAD


def test_fence_follows_a_payload_only_and_can_be_switched_off():
    r, _ = _mapping()
    r.set_flag(3, 8, 1)                       # no payload in front: no fence
    assert vh.PF1_STATS["fences"] == 0
    h, ids, w = _payload(2)
    assert r.put_parts(3, 0, (1, 0, 1, 2), (h, ids, w))   # payload without flag: dirty
    r.set_flag(3, 8, 2)                       # the flag behind it: fenced
    assert vh.PF1_STATS["fences"] == 1
    r.set_flag(3, 8, 3)                       # clean again
    assert vh.PF1_STATS["fences"] == 1
    r.order_after_current()                   # kernel puts through the device pointer (compact): dirty
    r.set_flag(3, 8, 4)
    assert vh.PF1_STATS["fences"] == 2
    q, _ = _mapping(fence=False)
    assert q.put_parts(3, 0, (1, 0, 1, 2), (h, ids, w), flag=(64, 9)) and vh.PF1_STATS["fences"] == 2
    assert q._fence_word is None


def test_put_parts_declines_what_python_must_name():
    r, _ = _mapping()
    h, ids, w = _payload(2)
    big = torch.zeros(1 << 17, dtype=torch.uint8)
    assert not r.put_parts(3, 0, (0, 0, 1, 1), (big,))                      # overruns the window
    assert not r.put_parts(3, 0, (0, 0, 1, 1), (torch.zeros(4, 4)[:, :2],))  # not contiguous
    assert not r.put_parts(3, 0, (0, 0, 1, 1), (h,), flag=(1 << 16, 1))      # flag outside the window
    off, _ = _mapping(ring=False)
    assert not off.put_parts(3, 0, (0, 0, 1, 1), (h,))                       # switch off: the packed path


def test_routed_transport_hands_the_flag_to_the_v100_route_and_names_nonblocking_routes():
    r, cu = _mapping()
    h, ids, w = _payload(3)

    class _Own:
        def local_window(self, n):
            return torch.zeros(n, dtype=torch.uint8)

        def stage(self, t):
            pass

        def read_flag(self, off):
            return 0

    reg = type("R", (), {"peers": {}, "fence_word": None, "closed": False})()
    bar1 = Bar1ExchangeTransport(reg, 0, lambda n: torch.zeros(n, dtype=torch.uint8), put_fn=lambda *a, **k: None)
    rt = RoutedExchangeTransport(0, _Own(), {})
    vh.attach_external_route(rt, 3, r)
    rt.routes[1] = bar1
    assert rt.put_parts_flag and rt.put_parts(3, 128, (5, 0, 1, 3), (h, ids, w), flag=(8, 7)) is True
    assert int.from_bytes(r.read(8, 4), "little") == 7 and cu.calls == []
    assert rt.flag_nonblocking(3) is True
    assert rt.flag_nonblocking(1) is False and rt.flag_nonblocking(9) is False   # 3080 route / no route: unchanged
    r.ring_on = False
    assert rt.flag_nonblocking(3) is False


# --------------------------------------------------------------------------------- (3) the consumed flag on the inbox stream
class _Ex:
    """The part of FormhpExchangeV2 the consumed-flag helper touches."""

    _write_consumed = FormhpExchangeV2._write_consumed
    _consumed_inbox_on = FormhpExchangeV2._consumed_inbox_on

    def __init__(self, transport, inbox_stream="INBOX"):
        self.transport = transport
        self.stats = {"inbox_async": 5}
        self._inbox_stream = inbox_stream
        self.cur = "COMPUTE"
        self.flags = []

    def _on_stream(self, st):
        ex = self

        class _C:
            def __enter__(s):
                s.prev, ex.cur = ex.cur, st

            def __exit__(s, *a):
                ex.cur = s.prev

        return _C()

    def _write_flag(self, dst, off, value):
        self.flags.append((self.cur, dst, off, value))


class _T:
    def __init__(self, nb):
        self.nb = nb

    def flag_nonblocking(self, dst):
        return self.nb

    def flag_stream(self, dst):
        return "ROUTE"


def test_consumed_flag_rides_the_inbox_stream_for_a_nonblocking_route_only():
    ex = _Ex(_T(True))
    ex.stats["inbox_async"] = 6                       # this seat's partial took the inbox copy
    ex._write_consumed(3, 40, 9, 5)
    assert ex.flags == [("INBOX", 3, 40, 9)] and vh.PF1_STATS["consumed_inbox"] == 1 and ex.cur == "COMPUTE"
    ex.flags.clear()
    ex._write_consumed(3, 40, 9, 6)                   # no inbox copy since (counter unchanged): the compute stream, as before
    ex._write_consumed(3, 40, 9, -1)
    assert [f[0] for f in ex.flags] == ["COMPUTE", "COMPUTE"]
    for t in (_T(False), object()):                   # a 3080 / host-staged route, a transport without the question: unchanged
        ex2 = _Ex(t)
        ex2.stats["inbox_async"] = 6
        ex2._write_consumed(3, 40, 9, 5)
        assert ex2.flags == [("COMPUTE", 3, 40, 9)]
    ex3 = _Ex(_T(True), inbox_stream=None)            # no inbox stream (FLLIPER_FORMHP_INBOX_ASYNC=0): unchanged
    ex3.stats["inbox_async"] = 6
    ex3._write_consumed(3, 40, 9, 5)
    assert ex3.flags[0][0] == "COMPUTE"


def test_consumed_switch_off_keeps_the_compute_stream(monkeypatch):
    ex = _Ex(_T(True))
    ex._pf1_consumed_on = False
    ex.stats["inbox_async"] = 6
    ex._write_consumed(3, 40, 9, 5)
    assert ex.flags[0][0] == "COMPUTE"


def test_collect_chunk_uses_the_helper_on_both_dense_and_compact_branches():
    src = open(os.path.join(MOE, "formhp_exchange.py")).read()
    body = src[src.index("    def collect_chunk("):src.index("    def _inbox_to_device(")]
    assert body.count("self._write_consumed(peer, cons_off, use, inbox_n0)") == 2
    assert "self._write_flag(peer, cons_off, use)" not in body  # MUTANT GUARD: the compute-stream consumed flag is gone
    assert "inbox_n0 = self.stats.get(\"inbox_async\", 0)" in body


# ------------------------------------------------------------------------------------------------ memory order, host time, ON line
def test_the_ring_issues_payload_then_fence_then_flag_on_one_stream():
    src = open(os.path.join(MOE, "formhp_csrc", "formhp_pf.cu")).read()
    f = src[src.index("int formhp_pf_put("):src.index("int formhp_pf_stream_flag(")]
    i_hdr, i_parts, i_fence, i_flag = (f.index("e = cudaMemcpyAsync(dst, dw, 16"), f.index("p->src[k]"), f.index("p->fence_dst, p->fence_src"),
                                       f.index("p->flag_dst, dw + 4"))
    assert i_hdr < i_parts < i_fence < i_flag
    assert len(re.findall(r"cudaMemcpyAsync\([^;]*,\s*s\)", f)) >= 6 and "cudaStreamSynchronize" not in f   # one stream, no host sync


def test_host_time_per_put_is_microseconds_not_milliseconds():
    r, _ = _mapping()
    h, ids, w = _payload(4)
    n = 200
    t0 = time.perf_counter()
    for i in range(n):
        r.put_parts(3, 0, (1, i, n, 4), (h, ids, w), flag=(2048 + 4 * (i % 8), i + 1))
    put_us = (time.perf_counter() - t0) / n * 1e6
    t0 = time.perf_counter()
    for i in range(n):
        r.set_flag(3, 64 + 4 * (i % 8), i)
    flag_us = (time.perf_counter() - t0) / n * 1e6
    print(f"PF1 host time (CPU sim, ctypes + python only): put_parts+flag {put_us:.1f} us, set_flag {flag_us:.1f} us")
    assert put_us < 500 and flag_us < 500   # the old path: 900-3200 us (a driver wait); the ring: the ctypes call


def test_on_line_names_switches_and_the_effect(caplog):
    with caplog.at_level(logging.INFO):
        _mapping()
    line = next(x.message for x in caplog.records if x.message.startswith("FORMHP-PF1 ON"))
    for k in ("FLLIPER_FORMHP_PF1_RING", "FLLIPER_FORMHP_PF1_FENCE", "FLLIPER_FORMHP_PF1_CONSUMED_INBOX", "pf1-v100-flag", "put_flag+put_xfer <= 60", "6648 tok/s"):
        assert k in line
    assert vh.PF1_STATS["routes"] == 1 and "read-back fence=1" in line     # the default: ON (RlxdOrd+)


# --------------------------------------------------------------------------------------------------------- FEATURE-EFFECT + PFPY
@pytest.fixture
def effect():
    fe.reset_for_tests()
    fe._FEATURES.pop(fx.NAME, None)
    yield
    fe.reset_for_tests()
    fe._FEATURES.pop(fx.NAME, None)


def _round(clock, tokens, put_flag, coll_flag, put_xfer=5.0, wall=None):
    clock.begin(1, tokens)
    clock.window_start()
    clock.add("put_flag", put_flag)
    clock.add("coll_flag", coll_flag)
    clock.add("put_xfer", put_xfer)
    clock.window_end(1)
    if wall is not None:
        clock.t0 = time.perf_counter() - wall / 1000.0
    return clock.end()


def _merge():
    with fe._LOCK:
        fe._merge_locked()


def _verdict():
    _merge()
    return fx._verdict(fe._FEATURES[fx.NAME], 60.0)


def _window_end():
    _merge()
    fe._FEATURES[fx.NAME].clear()


def _host():
    return PF.PfPyClock(0, "host", PF.HOST_SECTIONS, emit=lambda s: None)


def test_effect_metric_is_put_flag_plus_put_xfer_with_a_limit(effect):
    c = _host()
    _round(c, 11456, 900.0, 160.0)
    assert fx.NAME not in fe._FEATURES               # no V100 route (3-card form): nothing booked, nothing registered
    vh.PF1_STATS["routes"] = 1
    _round(c, 4096, 900.0, 160.0)                    # < 8k: counted only
    _merge()
    assert fe._FEATURES[fx.NAME].samples.get("metric") is None and fe._FEATURES[fx.NAME].counters.get("small") == 1
    for _ in range(4):                               # put_flag ~0 by construction (it rides in put_parts), the cost stands in put_xfer
        _round(c, 11456, 0.1, 8.0, put_xfer=30.0, wall=1700.0)
    v, why, extra = _verdict()
    assert v == "OK" and "passes=4" in extra and "put_xfer_ms_p50=30" in extra and "tok_s_p50=6" in extra, (v, why, extra)
    assert "limits=put_flag+put_xfer<=60,coll_flag<=30ms,tok_s>=6648" in extra
    _window_end()
    for _ in range(4):                               # a put_xfer that blocks (put_flag stays ~0): the OLD metric would have said OK
        _round(c, 11456, 0.1, 8.0, put_xfer=290.0, wall=1700.0)
    v, why, _ = _verdict()
    assert v == "HARM" and "put_flag+put_xfer p90" in why


def test_effect_judges_the_prefill_rate_against_the_soll(effect):
    vh.PF1_STATS["routes"] = 1
    c = _host()
    for _ in range(3):
        _round(c, 11456, 0.1, 8.0, put_xfer=20.0, wall=3229.0)       # the 230v5k pass: 3.5k tok/s
    v, why, extra = _verdict()
    assert v == "HARM" and "tok/s (Soll 6648" in why and "wall_ms_p50=" in extra
    _window_end()
    for _ in range(3):
        _round(c, 11456, 0.1, 8.0, put_xfer=20.0, wall=1900.0)       # the hypothesis: ~6.0k..6.7k -> use a faster pass for the OK case
    _window_end()
    for _ in range(3):
        _round(c, 11456, 0.1, 8.0, put_xfer=20.0, wall=1500.0)       # 7.6k tok/s
    v, why, _ = _verdict()
    assert v == "OK" and "tok/s" in why


def test_one_early_fallback_taints_its_window_only(effect):
    """Review M2: the C++ library still built in the background -> one fallback; the FE says HARM in THAT window, not for the rest of the boot."""
    vh.PF1_STATS["routes"] = 1
    c = _host()
    vh.PF1_STATS["fallback_flags"] = 3
    _round(c, 11456, 0.1, 8.0, put_xfer=20.0, wall=1500.0)
    v, why, extra = _verdict()
    assert v == "HARM" and "3 host-synchronous copies" in why and "fallback_flags_window=3" in extra
    _window_end()
    _round(c, 11456, 0.1, 8.0, put_xfer=20.0, wall=1500.0)
    v, why, extra = _verdict()
    assert v == "OK" and "fallback_flags_window=0" in extra            # cumulative stays 3, the window is clean
    assert vh.PF1_STATS["fallback_flags"] == 3
    _window_end()
    vh.PF1_STATS["fallback_puts"] += 1
    _round(c, 4096, 0.1, 8.0)                                           # a small pass books the delta too
    assert _verdict()[0] == "HARM"


def test_effect_ignores_peer_clocks_and_switch(effect, monkeypatch):
    vh.PF1_STATS["routes"] = 1
    c = PF.PfPyClock(1, "peer", PF.PEER_SECTIONS, emit=lambda s: None)
    c.begin(1, 11456)
    c.end()
    assert fx.NAME not in fe._FEATURES
    monkeypatch.setenv(fx.ENV, "0")
    _round(_host(), 11456, 900.0, 160.0)
    assert fx.NAME not in fe._FEATURES


def test_pfpy_line_still_carries_put_flag_and_coll_flag():
    lines = []
    c = PF.PfPyClock(0, "host", PF.HOST_SECTIONS, emit=lines.append)
    _round(c, 11456, 3.0, 8.0)
    assert " put_flag_ms=3.0 " in lines[0] and " coll_flag_ms=8.0 " in lines[0]


# ------------------------------------------------------------------------------------------ M3: the consumed flag's wait is measured
class _Ev:
    stamp = [0.0]

    def __init__(self):
        self.t = None

    def record(self, stream):
        _Ev.stamp[0] += 2.0
        self.t, self.stream = _Ev.stamp[0], stream

    def query(self):
        return self.stream != "BUSY"

    def elapsed_time(self, other):
        return other.t - self.t


def test_consumed_wait_probe_samples_every_nth_and_reads_without_waiting():
    p = vh.ConsumedWaitProbe(event_factory=_Ev)
    got = []
    for i in range(32):
        ev0 = p.begin("INBOX")
        got.append(ev0 is not None)
        p.end(ev0, "ROUTE")
    assert sum(got) == 2 and got[15] and got[31]
    assert p.take() == [pytest.approx(2.0)] * 2                          # the two sampled flags: end event - begin event
    p.n = 15
    ev0 = p.begin("INBOX")
    p.end(ev0, "BUSY")                                                   # the route stream has not reached it: stays pending, no wait
    assert p.take() == [] and len(p.pending) == 1
    p.pending[0][1].stream = "ROUTE"
    assert len(p.take()) == 1 and p.pending == []


def test_write_consumed_samples_the_route_wait_and_feeds_the_effect(effect):
    ex = _Ex(_T(True))
    ex.stats["inbox_async"] = 6
    vh.CONSUMED_PROBE._factory = _Ev
    try:
        for i in range(vh.ConsumedWaitProbe.EVERY):
            ex._write_consumed(3, 40, i, 5)
        assert len(vh.CONSUMED_PROBE.take()) == 1 and vh.PF1_STATS["consumed_inbox"] == vh.ConsumedWaitProbe.EVERY
        vh.PF1_STATS["routes"] = 1
        for i in range(vh.ConsumedWaitProbe.EVERY):
            ex._write_consumed(3, 40, i, 5)
        _round(_host(), 11456, 0.1, 8.0, put_xfer=20.0, wall=1500.0)     # PfPyClock.end -> note_round takes the probe's samples
        v, why, extra = _verdict()
        assert "consumed_wait_ms_p50=" in extra and "(n=1)" in extra
    finally:
        vh.CONSUMED_PROBE._factory = None


def test_consumed_docstring_does_not_claim_the_route_is_free_of_the_compute_stream():
    src = open(os.path.join(MOE, "formhp_exchange.py")).read()
    doc = src[src.index("    def _write_consumed("):src.index("        if (inbox_n0 >= 0")]
    assert "needs nothing the compute stream still has queued" not in doc and "IN ORDER" in doc and "CONSUMED_PROBE" in doc
    assert "must not clear it" in open(os.path.join(MOE, "formhp_v100_host.py")).read()   # the _dirty note for a future own stream


# --------------------------------------------------------------------------------------------------- N1: the effective state is named
def test_on_line_shows_the_effective_state_and_set_flag_warns_when_the_ring_cannot_serve(caplog, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_CPP", "0")
    PC.reset_for_tests()
    with caplog.at_level(logging.INFO):
        r, cu = _mapping(ring=True, sim=False)
    on = next(x.message for x in caplog.records if x.message.startswith("FORMHP-PF1"))
    assert "FORMHP-PF1 OFF" in on and "ring=0 (FLLIPER_FORMHP_PF_CPP=0" in on and "EVERY flag and put runs the old host-synchronous" in on
    with caplog.at_level(logging.WARNING):
        r.set_flag(3, 8, 5)
        r.set_flag(3, 12, 6)
    w = [x.message for x in caplog.records if "OLD host-synchronous" in x.message]
    assert len(w) == 1 and "FLLIPER_FORMHP_PF_CPP=0" in w[0]              # once per cause
    assert len(cu.calls) == 2 and vh.PF1_STATS["fallback_flags"] == 2


def test_put_parts_refusal_names_a_library_that_is_not_loaded(caplog, monkeypatch):
    r, _ = _mapping()
    monkeypatch.setattr(PC, "put", lambda *a, **k: False)
    monkeypatch.setattr(PC, "lib", lambda kind: None)                     # still building in the background
    h, ids, w = _payload(2)
    with caplog.at_level(logging.WARNING):
        assert r.put_parts(3, 0, (1, 0, 1, 2), (h, ids, w), flag=(64, 1)) is False
    assert any("not loaded" in x.message and "builds in the background" in x.message for x in caplog.records)
    monkeypatch.setattr(PC, "lib", lambda kind: object())                 # loaded, the call itself was refused
    vh._PF1_NAMED.clear()
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        r.put_parts(3, 0, (1, 0, 1, 2), (h, ids, w), flag=(64, 1))
    assert any("refused by CUDA" in x.message for x in caplog.records) and not any("not loaded" in x.message for x in caplog.records)


# --------------------------------------------------------------------------------- N2: who reads the parts, and why that is safe
def test_parts_are_protected_on_the_route_stream_and_the_protocol_argument_is_written_down(monkeypatch):
    # formhp-oom7w-1108: protected by a pendfree hold whose release event lies on the ROUTE stream, no longer by record_stream (a stream use
    # parks the free for the whole pass while the kept pass pool routes: 230v7w, 1337 MiB pending)
    from flliper.srt import formhp_pendfree as PFREE

    r, _ = _mapping()
    rec = []
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, st: rec.append((self.data_ptr(), st)), raising=False)
    evs = []
    monkeypatch.setattr(PFREE, "_PF", PFREE.PendFree(event_factory=lambda st: evs.append(st) or types.SimpleNamespace(query=lambda: False),
                                                     capturing=lambda: False))
    r._stream = "ROUTE-STREAM"
    h, ids, w = _payload(3)
    assert r.put_parts(3, 0, (1, 0, 1, 3), (h, ids, w), flag=(64, 1))
    assert rec == [] and evs == ["ROUTE-STREAM"]
    held = [e for e in PFREE.get()._queue]
    assert len(held) == 1 and {t.data_ptr() for t in held[0].tensors} == {h.data_ptr(), ids.data_ptr(), w.data_ptr()}
    src = open(os.path.join(MOE, "formhp_v100_host.py")).read()
    note = src[src.index("# N2 -- who reads the parts"):src.index("if st is not None:  # the route stream still reads")]
    for k in ("Protocol", "collects every peer's partial", "READ this request", "record_stream"):
        assert k in note
    # the protocol argument as ordering: the flag that makes the request readable is the LAST write of the call, so a partial (which
    # needs the seat to have read the request) implies the route stream's copies of the parts are done (see the ring-order test above)
    f = open(os.path.join(MOE, "formhp_csrc", "formhp_pf.cu")).read()
    f = f[f.index("int formhp_pf_put("):f.index("int formhp_pf_stream_flag(")]
    assert f.index("p->flag_dst, dw + 4") > f.rindex("p->src[k]")


# -------------------------------------------------------------------------------- N3: the arrival-order collect takes the same rule
def test_arrival_order_collect_uses_the_consumed_helper():
    src = open(os.path.join(MOE, "formhp_exchange.py")).read()
    body = src[src.index("    def _push_read("):src.index("    def _seat_pairs(")]
    assert body.count("self._write_consumed(peer, g.peer_part_consumed_flag(slot), use, inbox_n0)") == 2
    assert "self._write_flag(" not in body and "inbox_n0 = self.stats.get(\"inbox_async\", 0)" in body


def test_routed_transport_names_the_route_stream():
    r, _ = _mapping()
    r._stream = "S"
    rt = RoutedExchangeTransport(0, object(), {})
    vh.attach_external_route(rt, 3, r)
    assert rt.flag_stream(3) == "S" and rt.flag_stream(9) is None


# ================================================================================================================================
# boot 2e8632409d: the 5090 died (Xid 13 SM exception + Xid 31 MMU fault at 0x0, ENGINE GRAPHICS) in the first prefill window on the ring
# ================================================================================================================================
class _RecRing:
    """A fake ring: records every call's destination / source / fence / flag pointers and stream, then runs the CPU build."""

    def __init__(self, monkeypatch):
        self.calls = []
        real = PC.put

        def rec(kind, **kw):
            self.calls.append(dict(kind=kind, **kw))
            return real(kind, **kw)

        monkeypatch.setattr(PC, "put", rec)


def _window(r):
    return r.dev_ptr, r.dev_ptr + r.size


def test_every_pointer_a_ring_call_gets_is_valid(monkeypatch):
    """The pointer flow: no call carries destination 0, a zero source of a non-empty part, a half fence, and every window address lies in
    the V100 window; the fence word is a real local tensor. (A kernel / driver copy kernel that gets one of these dies at address 0.)"""
    rec = _RecRing(monkeypatch)
    r, _ = _mapping(fence=True)
    h, ids, w = _payload(5)
    lo, hi = _window(r)
    for i in range(6):                                  # past the traced calls, so the single call shape is seen too
        assert r.put_parts(3, 128 * i, (7, i, 6, 5), (h, ids, w), flag=(2048 + 4 * i, i + 1))
        r.set_flag(3, 64 + 4 * i, i)
    assert rec.calls
    for c in rec.calls:
        assert pf1_ok(c, lo, hi), c
    parts_src = {h.data_ptr(), ids.data_ptr(), w.data_ptr()}
    seen = {p for c in rec.calls for p, _n in c.get("parts", ())}
    assert seen == parts_src
    fences = [c for c in rec.calls if c.get("fence_src")]
    assert fences and all(c["fence_dst"] == r._fence_word.data_ptr() and c["fence_dst"] != 0 for c in fences)
    assert all(c["fence_src"] == r.dev_ptr and lo <= c["fence_src"] <= hi - 4 for c in fences)   # exactly the window start, inside the range


def pf1_ok(c, lo, hi):
    if c.get("parts") or c.get("header") is not None:
        n = 16 + sum(nb for _p, nb in c.get("parts", ()))
        if not (c["dst"] and lo <= c["dst"] and c["dst"] + n <= hi):
            return False
        if any(nb > 0 and not p for p, nb in c.get("parts", ())):
            return False
    if c.get("flag_dst") and not (lo <= c["flag_dst"] <= hi - 4):
        return False
    if bool(c.get("fence_src")) != bool(c.get("fence_dst")):
        return False
    if c.get("fence_src") and not (lo <= c["fence_src"] <= hi - 4):
        return False
    return True


def test_a_null_or_foreign_pointer_never_reaches_the_ring(monkeypatch, caplog):
    rec = _RecRing(monkeypatch)
    r, cu = _mapping()
    h, ids, w = _payload(3)
    r.dev_ptr = 0                                       # a window that was never device-mapped
    cu.memcpy_async = lambda dst, src, n, stream: cu.calls.append(("copy", dst, n))   # (the mock must not memmove to address 8)
    with caplog.at_level(logging.WARNING):
        assert r.put_parts(3, 0, (1, 0, 1, 3), (h, ids, w), flag=(64, 1)) is False
        r.set_flag(3, 8, 5)
    assert rec.calls == [] and vh.PF1_STATS["bad_ptr"] >= 2
    assert any("REFUSED before the driver saw it" in x.message for x in caplog.records)
    assert len(cu.calls) == 1                           # the flag took the old copy (and only that)
    # the pure check, one case each
    ck = lambda **k: vh.pf1_check_ptrs(k.pop("kind", "cuda"), k.pop("stream", 5), window=(1000, 2000), **k)
    assert ck(dst=1000, header=True, parts=[(7, 100)]) is None
    assert "stream handle 0" in ck(stream=0, flag_dst=1000)
    assert "destination 0" in ck(dst=0, header=True)
    assert "source pointer 0" in ck(dst=1000, header=True, parts=[(0, 8)])
    assert ck(dst=1000, header=True, parts=[(0, 0)]) is None                       # an empty part has no pointer to give
    assert "outside" in ck(dst=1990, header=True, parts=[(7, 100)])
    assert "outside" in ck(flag_dst=1999)
    assert "half-given" in ck(fence_src=1000)
    assert ck(kind="cpu", stream=0, flag_dst=1000) is None
    assert "window's device pointer is 0" in vh.pf1_check_ptrs("cpu", 0, window=(0, 4096), flag_dst=8)


def test_the_read_back_fence_is_on_by_default():
    """The 5090 has RlxdOrd+: payload and flag are ordered by the read-back fence, not by stream order (the old code by a time gap)."""
    assert vh._pf1_env("FLLIPER_FORMHP_PF1_FENCE", True) is True
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_PF1_FENCE.get() is True
    m = vh.PeerBar1Mapping("b", 0, 4096)
    assert m.fence_on is True
    doc = vh.PeerBar1Mapping.__doc__
    assert "RlxdOrd+" in doc and "_gather_ple_embedding_gated_kernel" in doc and "time gap" in doc


def test_no_ring_call_inside_a_stream_capture(monkeypatch, caplog):
    """A capture is never branched (wait_stream) and never given the old pageable copy: the route raises a NAMED error."""
    rec = _RecRing(monkeypatch)
    r, cu = _mapping()
    h, ids, w = _payload(3)
    waits = []
    r._stream = types.SimpleNamespace(wait_stream=lambda s: waits.append(s), cuda_stream=5, device=None)
    monkeypatch.setattr(vh, "_capturing", lambda: True)
    assert r.put_parts(3, 0, (1, 0, 1, 3), (h, ids, w), flag=(64, 1)) is False        # declines (the ring is not issued)
    assert r.flag_nonblocking is False                                                 # the consumed flag keeps its compute-stream form too
    for op, call in (("set_flag", lambda: r.set_flag(3, 8, 5)), ("_strm", lambda: r._strm()),
                     ("order_after_current", lambda: r.order_after_current())):
        with pytest.raises(vh.PF1CaptureError, match=r"PF1 V100 window used inside a CUDA graph capture: " + op):
            call()
    p = torch.arange(16, dtype=torch.uint8)
    r.stage(p)
    with pytest.raises(vh.PF1CaptureError, match="_strm"):                             # the Python put reaches _strm too
        r.put(3, p.data_ptr(), 16, 0)
    assert rec.calls == [] and cu.calls == [] and waits == []                          # not one ring call, memcpy_async or wait_stream
    assert issubclass(vh.PF1CaptureError, vh.V100JoinError)
    monkeypatch.setattr(vh, "_capturing", lambda: False)
    r.set_flag(3, 12, 6)
    assert len(rec.calls) >= 1


def test_the_first_calls_run_in_logged_single_steps(monkeypatch, caplog):
    rec = _RecRing(monkeypatch)
    r, _ = _mapping(fence=True)
    h, ids, w = _payload(3)
    with caplog.at_level(logging.INFO):
        assert r.put_parts(3, 0, (1, 0, 1, 3), (h, ids, w), flag=(64, 1))
    steps = [("payload" if c.get("parts") else "fence" if c.get("fence_src") else "flag") for c in rec.calls]
    assert steps == ["payload", "fence", "flag"]                                   # same copies, same order, one at a time
    msgs = [x.message for x in caplog.records if "TRACE" in x.message]
    assert len(msgs) == 6
    kinds = [m.split()[3] for m in msgs]
    assert kinds == ["BEGIN", "OK"] * 3 and "payload" in msgs[0] and "fence" in msgs[2] and "flag" in msgs[4]
    assert "parts=[" in msgs[0] and "dst=0x" in msgs[0]
    rec.calls.clear()
    for i in range(vh.TRACE_FIRST):                                                  # the rest of the traced calls ...
        r.put_parts(3, 0, (1, i, 1, 3), (h, ids, w), flag=(64, 2 + i))
    rec.calls.clear()
    r.put_parts(3, 0, (1, 9, 1, 3), (h, ids, w), flag=(64, 99))
    assert len(rec.calls) == 1 and rec.calls[0].get("flag_dst") and rec.calls[0].get("parts")  # ... then ONE call as before


def test_the_traced_bytes_equal_the_untraced_bytes(monkeypatch):
    h, ids, w = _payload(4, seed=3)
    a, _ = _mapping(fence=True)
    vh.PF1_STATS["traced"] = 0
    assert a.put_parts(3, 0, (9, 1, 2, 4), (h, ids, w), flag=(2048, 5))
    vh.PF1_STATS["traced"] = vh.TRACE_FIRST
    b, _ = _mapping(fence=True)
    assert b.put_parts(3, 0, (9, 1, 2, 4), (h, ids, w), flag=(2048, 5))
    assert a.read(0, 4096) == b.read(0, 4096) and int(a._fence_word[0]) == int(b._fence_word[0])
