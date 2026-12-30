# SPDX-License-Identifier: Apache-2.0
"""formhp-pfcollect-1107: the host's prefill collect in READY order, every credit handed back at once (FORMHP-PFCOLLECT).

Finding (230v7e, FORMHP-PREFILLCLOCK rank 0): a 15-16k pass spent 1.3-1.5 s in collect; the serial seat-order loop's spins were
3080a 612 / 3080b 64 / V100 x16 286 / V100 x4 285 ms (their SUM), and the 3080s stood ~900 ms in send_credit. Pinned here (CPU only, one
file, plain pytest, never -n), on the in-process fabric with FOUR peer seats (the live shape: 2x 3080 + 2 V100, push, pull False):

  * ready order: seat 3 in before seat 0 -> seat 3 is read first; every seat exactly once; the sum is the same rows' sum;
  * early credit: the consumed flag of a seat is VISIBLE to its peer before the next seat is read, and while the host is still waiting for
    a late seat (checked from the host's own idle callback, i.e. during the wait);
  * C++ multi-flag wait (formhp_pfcpp.wait_any_u32): first-ready mask, every ready word, headers, budget end, stale count, refusals;
    the Python scan (a test clock injected) behaves the same;
  * mutant "serial order" (the wait looks at the first open seat only) -> the ready-order checks are red;
  * the switch ``collect_ready=False`` keeps the serial loop and its measurement; decode windows stay serial and unmeasured;
  * instrument: the pass text (spin per seat, max_spin, win_max_spin, nonfirst_bottleneck, credit hold) and FEATURE-EFFECT pf-collect-ready.
"""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_pfcollect as pcc
from flliper.srt.layers.moe import formhp_exchange as FX
from flliper.srt.layers.moe import formhp_pfcpp
from flliper.srt.layers.moe import formhp_transport as ft
from flliper.srt.layers.moe.formhp_exchange import (FormhpExchangeGeometry, FormhpExchangeV2, FormhpPeerDeadline, plan_chunks)
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

H = 16
LAYER = 2
_ORIG_READ = FormhpExchangeV2._collect_seat_read   # (a test that wraps it twice would double the wrap)
PEERS = (1, 2, 3, 4)   # seat 0..3 = 3080a, 3080b, V100 x16, V100 x4 in the live boot


def _geo(peers=PEERS):
    base = dict(host_rank=0, peers=tuple(peers), hidden_size=H, top_k=2, dtype_bytes=2, max_decode_rows=4,
                prefill_sub_chunk_rows=8, buffer_depth=2, layers_per_round=4, window_bytes=1)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    return FormhpExchangeGeometry(**base)


def _world(peers=PEERS):
    geo = _geo(peers)
    fab = ft.InProcessFabric()
    exs = {r: FormhpExchangeV2(ft.FabricTransport(fab, r), geo, r, dtype=torch.bfloat16) for r in (0, *peers)}
    assert not any(ex.pull for ex in exs.values())   # the push shape of the live boot
    return geo, exs


@pytest.fixture(scope="module", autouse=True)
def _cpu_lib():
    formhp_pfcpp.prepare(("cpu",), wait=True)   # the C++ multi-flag wait is built before the first window, as the boot does at construction
    yield


def _plan(geo, rows=16):
    return plan_chunks(rows, geo.prefill_sub_chunk_rows)


def _spy_reads(host, monkeypatch, geo, exs, plan, rnd, events=None):
    """Record the seats in the order ``_collect_seat_read`` serves them; optionally check the credit of every seat served before."""
    served = []
    orig = FormhpExchangeV2._collect_seat_read

    def spy(self, seat, peer, base, slot, use, seq, chunk_k, *a, **k):
        for s_prev, p_prev in served:
            # the credit of every seat read before this one is already in ITS peer's consumed word
            assert exs[p_prev]._read_u32(geo.peer_part_consumed_flag(slot)) == use, (
                f"the credit of seat {s_prev} was not handed back before seat {seat} was read")
        served.append((seat, peer))
        if events is not None:
            events.append(("read", seat))
        return orig(self, seat, peer, base, slot, use, seq, chunk_k, *a, **k)

    monkeypatch.setattr(FormhpExchangeV2, "_collect_seat_read", spy)
    return served


def _send(exs, geo, plan, rnd, k, peers, value=None):
    _s, c = exs[0]._slice_of(plan, k)
    for p in peers:
        exs[p].send_partial(torch.full((c, H), float(geo.peers.index(p) + 1) if value is None else value), rnd, LAYER, k, plan.n_chunks)


# ---------------------------------------------------------------------------------------------------------------------
# the checks (shared with the mutant)
# ---------------------------------------------------------------------------------------------------------------------
def _check_ready_order(monkeypatch, *, python_scan=False):
    """Seats 4, 3, 2 are in; peer 1 (seat 0) is late: the host reads seat 1..3 first, each credit at once, seat 0 last."""
    geo, exs = _world()
    host = exs[0]
    if python_scan:
        host.clock = lambda: time.monotonic()   # an injected clock: the Python scan runs
    plan = _plan(geo)
    served = _spy_reads(host, monkeypatch, geo, exs, plan, 0)
    total = torch.zeros(16, H)
    for k in range(plan.n_chunks):
        served.clear()
        _s, c = host._slice_of(plan, k)
        _send(exs, geo, plan, 0, k, (4, 3, 2))
        t_start = time.perf_counter()
        sent = {}
        seen_during_wait = []

        def idle(k=k, c=c, t_start=t_start, sent=sent, seen=seen_during_wait):
            # the host is waiting for the late seat 0 HERE: the credits of the seats already read must be out by now
            use = host._use(0, LAYER, k)
            seen.append(all(exs[p]._read_u32(geo.peer_part_consumed_flag(k % geo.buffer_depth)) == use for p in (2, 3, 4)))
            if not sent and time.perf_counter() - t_start > 0.03:
                sent["x"] = True
                exs[1].send_partial(torch.full((c, H), 1.0), 0, LAYER, k, plan.n_chunks)

        host.idle = idle
        host.collect_chunk(0, LAYER, k, plan, total, deadline_s=5.0)
        host.idle = None
        assert [s for s, _p in served] == [1, 2, 3, 0], served       # ready order: seat 0 (late) is read LAST, every seat exactly once
        assert seen_during_wait and seen_during_wait[-1], "the early seats' credits were not out while the host waited for the late seat"
    assert torch.equal(total, torch.full((16, H), 10.0))             # 1 + 2 + 3 + 4 per row, whatever the order of the adds


def _check_seat3_before_seat0(monkeypatch):
    geo, exs = _world()
    host = exs[0]
    plan = _plan(geo)
    served = _spy_reads(host, monkeypatch, geo, exs, plan, 0)
    total = torch.zeros(16, H)
    for k in range(plan.n_chunks):
        served.clear()
        _send(exs, geo, plan, 0, k, (4,))     # only seat 3 (peer 4) is in when the host looks
        late = {}

        def idle(k=k, late=late):
            if not late:
                late["x"] = True
                _send(exs, geo, plan, 0, k, (1, 2, 3))

        host.idle = idle
        host.collect_chunk(0, LAYER, k, plan, total, deadline_s=5.0)
        host.idle = None
        assert served[0][0] == 3, f"seat 3 was in first but seat {served[0][0]} was read first"
        assert sorted(s for s, _p in served) == [0, 1, 2, 3]
    assert torch.equal(total, torch.full((16, H), 10.0))


def test_ready_order_late_seat0_read_last_credits_early(monkeypatch):
    _check_ready_order(monkeypatch)


def test_ready_order_python_scan_same(monkeypatch):
    _check_ready_order(monkeypatch, python_scan=True)


def test_seat3_in_before_seat0_is_read_first_each_seat_once(monkeypatch):
    _check_seat3_before_seat0(monkeypatch)


def test_cpp_multi_flag_wait_was_used():
    geo, exs = _world()
    host = exs[0]
    plan = _plan(geo)
    n0 = formhp_pfcpp.stats["waits"]
    total = torch.zeros(16, H)
    for k in range(plan.n_chunks):
        _send(exs, geo, plan, 0, k, PEERS)
        host.collect_chunk(0, LAYER, k, plan, total, deadline_s=5.0)
    assert formhp_pfcpp.lib("cpu") is not None and hasattr(formhp_pfcpp.lib("cpu"), "formhp_pf_wait_any_u32")
    assert formhp_pfcpp.stats["waits"] > n0 and host.stats.get("pf_cpp_waits", 0) >= 4 * plan.n_chunks
    assert host.stats["ready_collects"] == plan.n_chunks
    assert torch.equal(total, torch.full((16, H), 10.0))


def test_all_in_before_the_host_looks_every_seat_once_in_one_scan(monkeypatch):
    geo, exs = _world()
    host = exs[0]
    plan = _plan(geo)
    served = _spy_reads(host, monkeypatch, geo, exs, plan, 0)
    total = torch.zeros(16, H)
    for k in range(plan.n_chunks):
        served.clear()
        _send(exs, geo, plan, 0, k, PEERS)
        host.collect_chunk(0, LAYER, k, plan, total, deadline_s=5.0)
        assert sorted(s for s, _p in served) == [0, 1, 2, 3] and len(served) == 4
    assert torch.equal(total, torch.full((16, H), 10.0))
    lc = host.last_collect
    assert lc is not None and 0.0 <= lc[0] < 50.0


def test_dead_seat_raises_the_deadline_naming_the_peers():
    geo, exs = _world()
    host = exs[0]
    plan = _plan(geo)
    _send(exs, geo, plan, 0, 0, (1, 2, 3))   # peer 4 never sends
    with pytest.raises(FormhpPeerDeadline) as e:
        host.collect_chunk(0, LAYER, 0, plan, torch.zeros(16, H), deadline_s=0.05)
    assert e.value.counterparty == 4 if hasattr(e.value, "counterparty") else "4" in str(e.value)
    assert host.stats["aborts"] == 1


def test_decode_window_stays_serial_and_unmeasured():
    geo, exs = _world()
    rows = geo.max_decode_rows
    plan = plan_chunks(rows, geo.prefill_sub_chunk_rows)
    assert plan.n_chunks == 1 and not geo.is_prefill_window(rows, plan.n_chunks)
    for r in PEERS:
        exs[r].send_partial(torch.ones(rows, H), 0, LAYER, 0, plan.n_chunks)
    exs[0].collect_chunk(0, LAYER, 0, plan, torch.zeros(rows, H), deadline_s=5.0)
    assert exs[0].last_collect is None and "ready_collects" not in exs[0].stats


def test_switch_off_is_the_serial_seat_order(monkeypatch):
    geo, exs = _world()
    host = exs[0]
    host.collect_ready = False
    plan = _plan(geo)
    served = _spy_reads(host, monkeypatch, geo, exs, plan, 0)
    total = torch.zeros(16, H)
    for k in range(plan.n_chunks):
        served.clear()
        _send(exs, geo, plan, 0, k, PEERS)
        host.collect_chunk(0, LAYER, k, plan, total, deadline_s=5.0)
        assert [s for s, _p in served] == [0, 1, 2, 3]
    assert "ready_collects" not in host.stats and host.last_collect is not None
    assert torch.equal(total, torch.full((16, H), 10.0))


def _window_wall(monkeypatch, ready: bool, read_ms=8.0, late_s=0.04):
    """Wall of one chunk window when three seats are in at the start, seat 0 is late by ``late_s`` and every seat's read costs ``read_ms``."""
    geo, exs = _world()
    host = exs[0]
    host.collect_ready = ready
    plan = _plan(geo)
    orig = _ORIG_READ

    def slow(self, *a, **k):
        time.sleep(read_ms / 1000.0)   # the H2D copy + add of a ~20 MB partial, in miniature
        return orig(self, *a, **k)

    monkeypatch.setattr(FormhpExchangeV2, "_collect_seat_read", slow)
    _send(exs, geo, plan, 0, 0, (4, 3, 2))
    t0 = time.perf_counter()
    sent = {}

    def idle():
        if not sent and time.perf_counter() - t0 > late_s:
            sent["x"] = True
            _send(exs, geo, plan, 0, 0, (1,))

    host.idle = idle
    host.collect_chunk(0, LAYER, 0, plan, torch.zeros(16, H), deadline_s=5.0)
    return time.perf_counter() - t0


def test_ready_order_overlaps_the_reads_with_the_wait_for_the_late_seat(monkeypatch):
    """Serial: wait for the late seat 0, THEN read 4 seats (late + 4 reads). Ready: 3 reads happen during the wait, only seat 0's read is after it."""
    serial = _window_wall(monkeypatch, False)
    ready = _window_wall(monkeypatch, True)
    assert serial >= 0.04 + 4 * 0.008 - 0.005, serial
    assert ready < serial - 0.015, (ready, serial)      # ~ 3 reads (24 ms) hidden under the wait


def _pfpy_round(ready: bool):
    """One host prefill round through a real PfPyClock; returns (info seen by the round listener, the FORMHP-PFPY line)."""
    from flliper.srt import formhp_pfpy as pp

    geo, exs = _world()
    host = exs[0]
    host.collect_ready = ready
    clk = pp.PfPyClock(0, "host", pp.HOST_SECTIONS, emit=lambda _l: None)
    host.pfpy = clk
    seen = []
    listener = seen.append
    pp.ROUND_LISTENERS.append(listener)
    try:
        plan = _plan(geo)
        total = torch.zeros(16, H)
        clk.begin(1, 16)
        clk.window_start()
        for k in range(plan.n_chunks):
            _send(exs, geo, plan, 0, k, PEERS)
            host.collect_chunk(0, LAYER, k, plan, total, deadline_s=5.0)
        clk.window_end(plan.n_chunks)
        line = clk.end()
    finally:
        pp.ROUND_LISTENERS.remove(listener)
    assert torch.equal(total, torch.full((16, H), 10.0))
    return seen[-1], line


def test_pfpy_info_names_the_collect_order_arrival_and_serial():
    """The planner's per-seat cost reads info["collect_order"]: "arrival" after the ready-order collect, "serial" in the fallback."""
    info, line = _pfpy_round(True)
    assert info["collect_order"] == "arrival" and "collect_order=arrival" in line and " arr_ms=0:" in line
    info, line = _pfpy_round(False)
    assert info["collect_order"] == "serial" and "collect_order=serial" in line


def _arrivals_round(ready: bool, late_s=0.03):
    """A PFPY round of 2 chunk windows with peer 1 (seat 0) late by ``late_s`` in each; returns the round info."""
    from flliper.srt import formhp_pfpy as pp

    geo, exs = _world()
    host = exs[0]
    host.collect_ready = ready
    clk = pp.PfPyClock(0, "host", pp.HOST_SECTIONS, emit=lambda _l: None)
    host.pfpy = clk
    seen = []
    pp.ROUND_LISTENERS.append(seen.append)
    try:
        plan = _plan(geo)
        clk.begin(1, 16)
        clk.window_start()
        for k in range(plan.n_chunks):
            _send(exs, geo, plan, 0, k, (2, 3, 4))
            t_start = time.perf_counter()
            sent = {}

            def idle(k=k, t_start=t_start, sent=sent):
                if not sent and time.perf_counter() - t_start > late_s:
                    sent["x"] = True
                    _send(exs, geo, plan, 0, k, (1,))

            host.idle = idle
            host.collect_chunk(0, LAYER, k, plan, torch.zeros(16, H), deadline_s=5.0)
        host.idle = None
        clk.window_end(plan.n_chunks)
        clk.end()
    finally:
        pp.ROUND_LISTENERS.remove(seen.append)
    return seen[-1], plan.n_chunks


def test_pfpy_info_carries_absolute_arrivals_per_seat_and_window_ready_order():
    info, n = _arrivals_round(True)
    a = info["arrivals"]
    assert len(a["win_t0_ms"]) == n and len(a["last_seat"]) == n
    assert sorted(a["arr_ms"]) == [0, 1, 2, 3] and all(len(v) == n for v in a["arr_ms"].values())
    assert a["win_t0_ms"] == sorted(a["win_t0_ms"]) and a["win_t0_ms"][0] > 0.0          # one monotonic clock, windows in order
    assert a["last_seat"] == [0] * n                                                      # the late seat 0 is the critical seat of every window
    for w in range(n):
        assert a["arr_ms"][0][w] >= 25.0 and a["exact"][0][w] is True                   # blocked waiting for it: the arrival itself
        assert all(a["arr_ms"][s][w] <= a["arr_ms"][0][w] for s in (1, 2, 3))             # the others were in before it
        assert a["exact"][1][w] is False or a["arr_ms"][1][w] < 5.0                       # seen at once after the first scan: not blocked on them
    assert info["collect_order"] == "arrival"
    # the cost seat's field: info["seat_ms"][seat]["arr_ms"] = the flag-seen ms, summed over the pass's collected windows
    for seat in (0, 1, 2, 3):
        assert info["seat_ms"][seat]["arr_ms"] == pytest.approx(sum(a["arr_ms"][seat]))
    assert info["seat_ms"][0]["arr_ms"] >= 25.0 * n
    # the late seat was waited for (exact: no censored share); the seats already in when the host looked are an upper bound (all censored)
    assert info["seat_ms"][0]["arr_cens_ms"] == 0.0
    assert all(info["seat_ms"][s]["arr_cens_ms"] == pytest.approx(info["seat_ms"][s]["arr_ms"]) for s in (1, 2, 3))


def test_the_cost_seat_reads_the_ready_order_info_as_arrival_and_finds_the_late_seat_critical():
    """The planner's interface (formhp_class_cost.seat_arrivals / seat_marginals): with collect_order "arrival" and info seat_ms[seat]["arr_ms"] the
    arrival is taken as is (uncensored) and the seat seen last -- the late seat 0 -- is the critical one."""
    from flliper.srt import formhp_class_cost as cc

    info, n = _arrivals_round(True)
    seats = {int(k): v for k, v in info["seat_ms"].items() if int(k) >= 0}
    ar = cc.seat_arrivals(seats, info["collect_order"])
    assert ar[0]["cens_ms"] is None                                       # waited for: exact
    assert all(ar[k]["cens_ms"] == pytest.approx(ar[k]["lat_ms"]) for k in (1, 2, 3))   # already in when the host looked: left-censored
    assert ar[0]["lat_ms"] == pytest.approx(seats[0]["arr_ms"]) and ar[0]["lat_ms"] >= 25.0 * n
    mg = cc.seat_marginals(seats, info["collect_order"])
    assert [k for k, v in mg.items() if v["crit"]] == [0]


def test_pfpy_info_carries_arrivals_in_the_serial_fallback_censored():
    info, n = _arrivals_round(False)
    a = info["arrivals"]
    assert info["collect_order"] == "serial" and a["last_seat"] == [3] * n               # seat order: the last seat of the order is seen last
    for w in range(n):
        assert a["arr_ms"][0][w] >= 25.0 and a["exact"][0][w] is True                   # the first seat was waited for (it IS the late one)
        assert a["exact"][3][w] is False                                                  # seats 1..3 were in long before: seen only when the loop got there
    # serial windows note NO arr_ms in the seat notes (their seen-times are the chain of the serial loop, not arrivals; the cost seat rebuilds them
    # from spin / pull): only the absolute per-window list above carries them, marked censored
    assert all("arr_ms" not in info["seat_ms"][seat] for seat in (0, 1, 2, 3))
    assert a["arr_ms"][3][0] >= a["arr_ms"][0][0]       # the last seat is seen only after the reads of the seats before it


def test_pfpy_info_collect_order_defaults_to_serial_without_a_collect():
    from flliper.srt import formhp_pfpy as pp

    clk = pp.PfPyClock(0, "host", pp.HOST_SECTIONS, emit=lambda _l: None)
    clk.begin(1, 16)
    assert clk.collect_order == "serial"


def test_a_mixed_round_is_serial():
    """One ready-order window and one serial window in a round: collect_order is "serial" (the per-seat sums would blend two definitions)."""
    from flliper.srt import formhp_pfpy as pp

    clk = pp.PfPyClock(0, "host", pp.HOST_SECTIONS, emit=lambda _l: None)
    clk.begin(1, 16)
    clk.note_collect("arrival")
    assert clk.collect_order == "arrival"
    clk.note_collect("serial")
    assert clk.collect_order == "serial"
    clk.note_collect("arrival")
    clk.note_collect("arrival")
    assert clk.collect_order == "serial"          # not "more arrival than serial": any serial window makes the round serial
    clk.begin(2, 16)
    assert clk.collect_order == "serial" and not clk.collect_n


def test_class_cost_marks_an_all_censored_arrival_seat_left_censored():
    from flliper.srt import formhp_class_cost as cc

    seats = {0: {"spin_ms": 30.0, "pull_ms": 2.0, "arr_ms": 31.0, "arr_cens_ms": 0.0},
             1: {"spin_ms": 0.0, "pull_ms": 2.0, "arr_ms": 5.0, "arr_cens_ms": 5.0},
             2: {"spin_ms": 1.0, "pull_ms": 2.0, "arr_ms": 12.0, "arr_cens_ms": 4.0}}     # partly blocked-for: kept as an arrival
    ar = cc.seat_arrivals(seats, "arrival")
    assert ar[0]["cens_ms"] is None and ar[1]["cens_ms"] == 5.0 and ar[2]["cens_ms"] is None
    old = {0: {"spin_ms": 30.0, "pull_ms": 2.0, "arr_ms": 31.0}}                            # no arr_cens_ms: as before (exact)
    assert cc.seat_arrivals(old, "arrival")[0]["cens_ms"] is None


# ---------------------------------------------------------------------------------------------------------------------
# device window (the live host window is a CUDA uint8 tensor), scan counters, the WARN, the review's gaps
# ---------------------------------------------------------------------------------------------------------------------
class _DevWindow:
    """A window that says ``is_cuda`` (the live landing window): everything else is the CPU tensor underneath."""

    is_cuda = True

    def __init__(self, t):
        self._t = t

    def __getattr__(self, name):
        return getattr(self._t, name)

    def __getitem__(self, k):
        return self._t[k]


def test_exchange_hands_a_device_window_to_the_c_wait_and_the_result_is_the_same(monkeypatch):
    """The live host window is a device tensor: the multi-flag wait must be ATTEMPTED in C++ for it (not the Python scan) -- the exchange passes the
    window as it is; (no GPU here: the library call is replaced by the CPU body, the CUDA body is compiled with -Werror in the image build)."""
    geo, exs = _world()
    host = exs[0]
    real = host.window
    host.window = _DevWindow(real)
    monkeypatch.setattr(formhp_pfcpp, "read_words", lambda *a, **k: None)   # no cuda library on this box: the plain tensor reads
    calls = []
    real_wait = formhp_pfcpp.wait_any_u32

    def spy(window, items, budget_s, hdr_words=0):
        calls.append((bool(window.is_cuda), len(items)))
        return real_wait(window._t, items, budget_s, hdr_words)   # the CPU body over the tensor underneath

    monkeypatch.setattr(formhp_pfcpp, "wait_any_u32", spy)
    plan = _plan(geo)
    total = torch.zeros(16, H)
    for k in range(plan.n_chunks):
        _send(exs, geo, plan, 0, k, PEERS)
        host.collect_chunk(0, LAYER, k, plan, total, deadline_s=5.0)
    assert calls and all(dev for dev, _n in calls) and calls[0][1] == 4
    assert host.stats.get("scan_cpp", 0) >= plan.n_chunks and host.stats.get("scan_py", 0) == 0
    assert torch.equal(total, torch.full((16, H), 10.0))


class _FakeLib:
    """A library whose formhp_pf_wait_any_u32 records the struct the Python side built (device mode) and answers 'words 0 and 2 ready'."""

    def __init__(self):
        self.seen = None
        self.formhp_pf_wait_any_u32 = self._call

    def _call(self, wref, oref):
        w, o = wref._obj, oref._obj
        self.seen = dict(block_addr=w.block_addr, block_words=w.block_words, cuda_device=w.cuda_device, n=w.n, open_mask=w.open_mask,
                         word_idx=list(w.word_idx)[: w.n], want=list(w.want)[: w.n], hdr_words=w.hdr_words,
                         hdr_addr=[w.hdr_addr[i] for i in range(w.n)], addr0=w.addr[0], budget_ns=w.budget_ns)
        o.ready_mask = 0b101
        o.hdr[0][:] = (7, 1, 2, 3)
        o.hdr[2][:] = (9, 4, 5, 6)
        o.polls = 3
        o.end_ns = 0
        return 0


class _FakeDevT:
    is_cuda = True
    device = type("D", (), {"index": 1})()

    def data_ptr(self):
        return 0x10000


def test_device_mode_marshalling_one_block_one_copy_and_word_indices(monkeypatch):
    fake = _FakeLib()
    monkeypatch.setattr(formhp_pfcpp, "_lib_for_window", lambda window: fake)
    # arrive flags of one slot for seats 0..3 at depth 2: 4*depth + 4*(seat*depth + slot) -> 8, 16, 24, 32 (slot 0); headers elsewhere
    items = [(8, 5, 4096), (16, 5, 4160), (24, 5, 4224), (32, 5, 4288)]
    ready, polls, stale = formhp_pfcpp.wait_any_u32(_FakeDevT(), items, 0.002, 4)
    s = fake.seen
    assert s["block_addr"] == 0x10000 + 8 and s["block_words"] == 7 and s["cuda_device"] == 1       # ONE block [lowest, highest flag]
    assert s["word_idx"] == [0, 2, 4, 6] and s["n"] == 4 and s["open_mask"] == 0b1111 and s["want"] == [5] * 4
    assert s["hdr_words"] == 4 and s["hdr_addr"] == [0x10000 + 4096, 0x10000 + 4160, 0x10000 + 4224, 0x10000 + 4288]
    assert not s["addr0"] and s["budget_ns"] == 2_000_000                                               # device mode: no host word pointers
    assert [(i, h) for i, h in ready] == [(0, (7, 1, 2, 3)), (2, (9, 4, 5, 6))] and polls == 3
    # a block longer than the limit, an unaligned flag: the Python scan (named)
    assert formhp_pfcpp.wait_any_u32(_FakeDevT(), [(0, 5, None), (4 * 2000, 5, None)], 0.01) is None and "flag block" in formhp_pfcpp.LAST_WHY
    assert formhp_pfcpp.wait_any_u32(_FakeDevT(), [(2, 5, None)], 0.01) is None and "unaligned" in formhp_pfcpp.LAST_WHY


def test_python_scan_is_counted_and_named_once_per_boot_and_the_effect_is_harm(monkeypatch, caplog, effect):
    """No C++ wait (here: refused) in a live-clock boot: the scan serves, scan=py:N is in pfcollect=, ONE WARN names the reason, FEATURE-EFFECT HARM."""
    import logging

    FX._SCAN_WARNED = False
    monkeypatch.setattr(formhp_pfcpp, "wait_any_u32", lambda *a, **k: (setattr(formhp_pfcpp, "LAST_WHY", "no cuda library loaded (test)"), None)[1])
    geo, exs = _world()
    host = exs[0]
    plan = _plan(geo)
    total = torch.zeros(16, H)
    with caplog.at_level(logging.WARNING):
        for rnd in range(2):
            for k in range(plan.n_chunks):
                _send(exs, geo, plan, rnd, k, PEERS)
                host.collect_chunk(rnd, LAYER, k, plan, total, deadline_s=5.0)
    warns = [r.getMessage() for r in caplog.records if "FORMHP-PFCOLLECT WARN" in r.getMessage()]
    assert len(warns) == 1 and "PYTHON scan" in warns[0] and "no cuda library loaded (test)" in warns[0]      # once per boot, with the reason
    assert host.stats["scan_py"] == 2 * plan.n_chunks and host.stats.get("scan_cpp", 0) == 0
    txt = host.pfcollect.take_round(8192, 400.0)
    assert f"scan=cpp:0,py:{2 * plan.n_chunks}" in txt
    _merge()
    v, why, _x = pcc._verdict(fe._FEATURES[pcc.NAME], 60.0)
    assert v == "HARM" and "PYTHON scan" in why


def test_the_c_path_counts_scan_cpp_and_stays_quiet(caplog):
    import logging

    FX._SCAN_WARNED = False
    geo, exs = _world()
    host = exs[0]
    plan = _plan(geo)
    with caplog.at_level(logging.WARNING):
        for k in range(plan.n_chunks):
            _send(exs, geo, plan, 0, k, PEERS)
            host.collect_chunk(0, LAYER, k, plan, torch.zeros(16, H), deadline_s=5.0)
    assert not [r for r in caplog.records if "FORMHP-PFCOLLECT WARN" in r.getMessage()]
    assert f"scan=cpp:{plan.n_chunks},py:0" in host.pfcollect.take_round()


def test_compact_seat_x4_in_ready_order_sums_to_the_dense_reference():
    """The compact seat (the x4 V100) through the ready-order collect: the pfcompact scenario (exact weights, dense reference, byte for byte), now with
    the ready order serving it -- and the ready order really ran."""
    import test_formhp_pfcompact_1106 as pcm

    tmap = pcm._tier_map4()
    totals, got_rows, host = pcm._run_round(pcm._geo(), tmap, pcm._arenas(tmap), compact=True, pull=False, mode="random")
    assert host.stats.get("ready_collects", 0) > 0 and host.stats.get("scan_cpp", 0) > 0
    assert pcm.X4 in host._compact


def test_peer_gone_is_raised_naming_the_silent_peer():
    geo, exs = _world()
    host = exs[0]
    host.liveness_every_s = 0.01
    host.liveness = lambda peer: "process exited" if peer == 3 else None
    plan = _plan(geo)
    _send(exs, geo, plan, 0, 0, (1, 2, 4))        # peer 3 (seat 2) is silent and gone
    with pytest.raises(FX.FormhpPeerGone) as e:
        host.collect_chunk(0, LAYER, 0, plan, torch.zeros(16, H), deadline_s=5.0)
    assert "3" in str(e.value) and host.stats["aborts"] == 1


@pytest.mark.parametrize("python_scan", [False, True], ids=["c-wait", "python-scan"])
def test_stale_flags_do_not_end_the_wait_and_are_counted(python_scan):
    """The previous round's flags (older use counter) are in the slots: rejected and counted as stale; the fresh partials end the wait."""
    geo, exs = _world()
    host = exs[0]
    if python_scan:
        host.clock = lambda: time.monotonic()
    plan = _plan(geo)
    _send(exs, geo, plan, 0, 0, PEERS)             # round 0, chunk 0: flags of the old use, never collected
    t_start = time.perf_counter()
    sent = {}

    def idle():
        if not sent and time.perf_counter() - t_start > 0.02:
            sent["x"] = True
            _send(exs, geo, plan, 1, 0, PEERS)

    host.idle = idle
    total = torch.zeros(16, H)
    host.collect_chunk(1, LAYER, 0, plan, total, deadline_s=5.0)
    assert host.stats["stale"] > 0
    _s, c = host._slice_of(plan, 0)
    assert torch.equal(total[:c], torch.full((c, H), 10.0))


def test_deadline_dumps_every_open_peer(monkeypatch):
    geo, exs = _world()
    host = exs[0]
    dumped = []
    monkeypatch.setattr(FormhpExchangeV2, "_deadline_dump", lambda self, peer, kind, exp, waited: dumped.append(peer))
    plan = _plan(geo)
    _send(exs, geo, plan, 0, 0, (1, 2))            # peers 3 and 4 are silent
    with pytest.raises(FormhpPeerDeadline):
        host.collect_chunk(0, LAYER, 0, plan, torch.zeros(16, H), deadline_s=0.05)
    assert dumped == [3, 4]


def test_mutant_credit_before_the_read_is_red(monkeypatch):
    """The credit (consumed flag) written BEFORE the seat's rows are added: the peer may overwrite a slot the host has not read. The checker asserts that
    every credit sees the seat's contribution already in the accumulator; the mutant swaps the two lines."""
    import inspect
    import textwrap

    def check():
        geo, exs = _world()
        host = exs[0]
        plan = _plan(geo)
        total = torch.zeros(16, H)
        snap = []
        orig_wc = FormhpExchangeV2._write_consumed

        def wc(self, peer, offset, value, inbox_n0):
            snap.append(float(total[0, 0]))
            return orig_wc(self, peer, offset, value, inbox_n0)

        monkeypatch.setattr(FormhpExchangeV2, "_write_consumed", wc)
        _send(exs, geo, plan, 0, 0, PEERS)
        host.collect_chunk(0, LAYER, 0, plan, total, deadline_s=5.0)
        # all four seats were in before the host looked (served in seat order, values 1, 2, 3, 4): at the k-th credit the accumulator holds the
        # first k seats' rows -- the credit follows the read
        assert snap == [1.0, 3.0, 6.0, 10.0], f"a credit was written before the seat's rows were added: {snap}"

    check()                                         # the real code passes
    src = textwrap.dedent(inspect.getsource(FormhpExchangeV2._collect_seat_read))
    needle = "    dest += part\n    t4 = _pc() if pf is not None else 0.0\n    self._write_consumed(peer, cons_off, use, inbox_n0)\n"
    assert src.count(needle) == 1
    swapped = src.replace(needle, "    self._write_consumed(peer, cons_off, use, inbox_n0)\n    dest += part\n    t4 = _pc() if pf is not None else 0.0\n")
    ns = {}
    exec(compile(swapped, FX.__file__, "exec"), FX.__dict__.copy(), ns)
    monkeypatch.undo()
    monkeypatch.setattr(FormhpExchangeV2, "_collect_seat_read", ns["_collect_seat_read"])
    with pytest.raises(AssertionError, match="credit was written before"):
        check()


# ---------------------------------------------------------------------------------------------------------------------
# the C++ wait itself
# ---------------------------------------------------------------------------------------------------------------------
def _window_words(n=8):
    w = torch.zeros(4096, dtype=torch.uint8)
    return w, w[: 4 * 64].view(torch.uint32)


def test_wait_any_u32_first_ready_mask_headers_and_budget():
    w, words = _window_words()
    # items: flag words at byte offsets 0, 4, 8; headers at 256, 272, 288
    items = [(0, 5, 256), (4, 5, 272), (8, 5, 288)]
    hdr = w[256:256 + 48].view(torch.uint32)
    for i, v in enumerate([7, 1, 2, 3, 8, 4, 5, 6, 9, 7, 8, 9]):
        hdr[i] = v
    # nothing in: the budget ends, empty
    t0 = time.perf_counter()
    got = formhp_pfcpp.wait_any_u32(w, items, 0.01, 4)
    assert got is not None and got[0] == [] and 0.009 <= time.perf_counter() - t0 < 1.0
    # word 2 in (value 5), word 1 stale (value 4 < want 5)
    words[1] = 4
    words[2] = 5
    ready, polls, stale = formhp_pfcpp.wait_any_u32(w, items, 1.0, 4)
    assert [i for i, _h in ready] == [2] and ready[0][1] == (9, 7, 8, 9) and stale >= 1
    # words 0 and 2 in: every ready word comes back, in item order, with its own header
    words[0] = 6   # newer than want: ready
    ready, _p, _s = formhp_pfcpp.wait_any_u32(w, items, 1.0, 4)
    assert [i for i, _h in ready] == [0, 2] and ready[0][1] == (7, 1, 2, 3)
    # headers only when asked: hdr_words 0 returns None headers
    ready, _p, _s = formhp_pfcpp.wait_any_u32(w, [(0, 5, None), (8, 5, None)], 1.0, 0)
    assert [i for i, _h in ready] == [0, 1] and all(h is None for _i, h in ready)


def test_wait_any_u32_refusals_return_none():
    w, _words = _window_words()
    assert formhp_pfcpp.wait_any_u32(w, [], 0.01) is None
    assert formhp_pfcpp.wait_any_u32(w, [(4 * i, 1, None) for i in range(9)], 0.01) is None   # more than 8 words: the Python scan runs


def test_wait_any_u32_wakes_on_a_late_writer_without_the_gil():
    import threading

    w, words = _window_words()
    t0 = time.perf_counter()
    threading.Timer(0.03, lambda: words.__setitem__(3, 9)).start()
    ready, polls, _s = formhp_pfcpp.wait_any_u32(w, [(0, 1, None), (12, 1, None)], 2.0)
    assert [i for i, _h in ready] == [1] and 0.02 <= time.perf_counter() - t0 < 1.5 and polls > 10


# ---------------------------------------------------------------------------------------------------------------------
# mutant: the wait looks at the FIRST open seat only (= the serial seat order) -> the ready-order checks go red
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def serial_wait_mutant(monkeypatch):
    orig = FormhpExchangeV2._wait_any_flags

    def mutant(self, open_items, use, **kw):
        got = orig(self, open_items[:1], use, **kw)   # waits for seat order's first open seat only
        return got

    monkeypatch.setattr(FormhpExchangeV2, "_wait_any_flags", mutant)


def test_mutant_serial_order_is_red_in_the_spin_test(monkeypatch, serial_wait_mutant):
    with pytest.raises(AssertionError):
        _check_ready_order(monkeypatch)


def test_mutant_serial_order_is_red_seat3_first(monkeypatch, serial_wait_mutant):
    with pytest.raises(AssertionError, match="seat 3 was in first"):
        _check_seat3_before_seat0(monkeypatch)


def test_mutant_credit_after_the_loop_is_red(monkeypatch):
    """The credit written only after ALL seats are read (the old stall): the early-credit check goes red."""
    orig = FormhpExchangeV2._write_consumed
    held = []

    def late(self, peer, offset, value, inbox_n0):
        held.append((peer, offset, value, inbox_n0))   # the flag is withheld until the window ends

    monkeypatch.setattr(FormhpExchangeV2, "_write_consumed", late)
    with pytest.raises(AssertionError, match="credit"):
        _check_seat3_before_seat0(monkeypatch)
    assert held and orig is not None


# ---------------------------------------------------------------------------------------------------------------------
# the instrument + FEATURE-EFFECT
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def effect():
    fe.reset_for_tests()
    fe._FEATURES.pop(pcc.NAME, None)
    yield
    fe.reset_for_tests()
    fe._FEATURES.pop(pcc.NAME, None)


def _merge():
    with fe._LOCK:
        fe._merge_locked()


def test_clock_text_fields_and_bottleneck_counts():
    c = pcc.PfCollectClock()
    # window 1: seat 0 stalled the host most (the first seat is the bottleneck); window 2: seat 3 (not the first)
    c.window("ready", [0, 1, 2, 3], [2.0, 0.5, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0], [0.1, 0.1, 0.1, 0.1], 1)
    c.window("ready", [0, 1, 2, 3], [0.0, 0.0, 0.2, 3.0], [3.2, 3.2, 3.2, 3.2], [0.0, 0.0, 0.1, 0.4], 0)
    c.window("ready", [0, 1, 2, 3], [0.0, 0.0, 0.0, 0.0], [0.0] * 4, [0.0] * 4, 0)   # no stall: not asked
    txt = c.take_round()
    assert txt.startswith("pfcollect=windows:3,mode:ready:3,spin_ms:5.7,")
    for key in ("seat_spin:0:2.0,1:0.5,2:0.2,3:3.0", "max_spin:3.0", "win_max_spin:5.0", "last_flag_ms:5.2", "nonfirst_bottleneck:1/2",
                "first_served_not_seat0:1/3", "credit_hold_ms:", "credit_hold_max:0.40"):
        assert key in txt, (key, txt)
    assert c.take_round() == "" and c.windows == 0                    # taken: reset


def test_exchange_feeds_the_clock_and_the_text(monkeypatch):
    geo, exs = _world()
    host = exs[0]
    assert host.pfcollect is not None
    plan = _plan(geo)
    total = torch.zeros(16, H)
    for k in range(plan.n_chunks):
        _send(exs, geo, plan, 0, k, PEERS)
        host.collect_chunk(0, LAYER, k, plan, total, deadline_s=5.0)
    txt = host.pfcollect.take_round()
    assert f"windows:{plan.n_chunks},mode:ready:{plan.n_chunks}" in txt and "seat_spin:0:" in txt and "nonfirst_bottleneck:" in txt
    # the serial A/B books its windows as mode serial
    host.collect_ready = False
    _send(exs, geo, plan, 1, 0, PEERS)
    host.collect_chunk(1, LAYER, 0, plan, torch.zeros(16, H), deadline_s=5.0)
    assert "mode:serial:1" in host.pfcollect.take_round()


def test_feature_effect_metric_per_1k_tokens_and_verdict(effect):
    snap = dict(windows=48, ready=48, spin=400.0, win_max=380.0, last_flag=500.0, nonfirst=20, stalled=40, hold=30.0)
    pcc.note_pass(16000, 960.0, snap)      # 60 ms/1k: under the aim
    pcc.note_pass(15000, 1050.0, snap)     # 70 ms/1k
    pcc.note_pass(1000, 90.0, snap)        # small: counted, not judged
    _merge()
    f = fe._FEATURES[pcc.NAME]
    v, why, extra = pcc._verdict(f, 60.0)
    assert v == "OK" and "collect p50" in why and "prior=90ms/1k" in extra and "passes=2 small_passes=1" in extra
    f.clear()
    pcc.note_pass(16000, 1600.0, snap)     # 100 ms/1k: worse than the serial prior
    _merge()
    v, why, _ = pcc._verdict(fe._FEATURES[pcc.NAME], 60.0)
    assert v == "HARM" and "no better than the serial prior" in why


def test_feature_effect_serial_pass_is_the_ab_reference_not_a_verdict(effect):
    pcc.note_pass(16000, 1440.0, dict(windows=48, ready=0, spin=1247.0, win_max=0.0, last_flag=0.0, nonfirst=0, stalled=0, hold=0.0))
    _merge()
    f = fe._FEATURES[pcc.NAME]
    assert f.counters.get("serial_pass") == 1 and f.samples.get("metric") is None
    v, _why, extra = pcc._verdict(f, 60.0)
    assert v == "OK" and "serial_per_1k_p50=90" in extra


def test_take_round_books_the_pass_into_the_effect(effect):
    c = pcc.PfCollectClock()
    c.window("ready", [0, 1], [0.3, 0.0], [0.3, 0.3], [0.0, 0.0], 0)
    c.take_round(8192, 400.0)
    _merge()
    assert fe._FEATURES[pcc.NAME].samples["metric"] == [pytest.approx(400.0 / 8.192)]
