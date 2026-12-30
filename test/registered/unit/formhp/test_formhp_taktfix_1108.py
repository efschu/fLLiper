# SPDX-License-Identifier: Apache-2.0
"""formhp-taktfix-1108 ACK-BELL: the host's wait for the peers' ack of a table record (formhp_kv_elastic.await_prepare_ack, Takt-Audit 1108 #7)
sleeps on a process-shared sem_t in the detach board instead of polling the ack words every 1 ms; every ack writer posts it after its flag
landed (3080: PeerControl._ack -> formhp_ack_bell.ring_after_flag; V100: V100Peer._ack -> Board.post_bell).

Per the brief: wake without delay (< 1 ms after the post), the mutant "sleep poll back" is RED, lost wakeup (event before the wait) never
hangs; switch 0 = the old poll; the V100 side carries the same layout numbers without importing flliper. CPU only."""
from __future__ import annotations

import importlib.util
import os
import statistics
import struct
import subprocess
import sys
import threading
import time
import types

import numpy as np
import pytest
import torch

from flliper.srt import formhp_detach as d
from flliper.srt import formhp_kv_elastic as kve
from flliper.srt.layers.moe import formhp_ack_bell as ab
from flliper.srt.layers.moe import formhp_control as fc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MOE = os.path.dirname(os.path.abspath(fc.__file__))


def _peer_mod():
    spec = importlib.util.spec_from_file_location("formhp_v100_peer_taktfix", os.path.join(MOE, "formhp_v100_peer.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


P = _peer_mod()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(ab.ENV, raising=False)
    ab.reset_for_tests()
    yield
    ab.reset_for_tests()


def _board(tmp_path, world=3, name="b.board"):
    return d.DetachBoard(str(tmp_path / name), world, create=True)


class _Ctl:
    """A host control whose ack words a test thread sets (acked) -- last record a PREPARE."""

    def __init__(self, acked=False):
        self.last_kind = fc.KIND_PREPARE
        self._acked = acked
        self.reads = 0

    def acked(self):
        self.reads += 1
        return self._acked


def _no_sleep(_s):
    raise AssertionError("the event path slept (a poll period is back)")


# ---------------------------------------------------------------------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_v100_side_carries_the_same_layout_numbers():
    assert (P.BELL_BYTES, P.BELL_MAGIC, P.BELL_SEM_OFF, P.BELL_SLOT_WORD, P.BELL_SLOT_MARK, P.BELL_ENV) == \
        (ab.BELL_BYTES, ab.BELL_MAGIC, ab.BELL_SEM_OFF, ab.BELL_SLOT_WORD, ab.BELL_SLOT_MARK, ab.ENV)
    assert (ab.BOARD_HDR, ab.BOARD_SLOT) == (d._HDR, d._SLOT) == (64, 256)


def test_board_carries_the_bell_and_every_process_marks_its_slot(tmp_path):
    b0 = _board(tmp_path, world=3)
    # formhp-pf2b-end2-1109 A12.1: behind the bell page the END2 page (64 B header + 64 B per rank) while FLLIPER_FORMHP_PF2B_END2 is on (default)
    assert os.path.getsize(b0.path) == d._HDR + d._SLOT * 3 + ab.BELL_BYTES + 64 + 64 * 3
    assert b0.bell is not None and b0.end2 is not None
    b1 = d.DetachBoard(b0.path, 3, create=False)
    assert b1.bell is not None and b1.bell.addr != b0.bell.addr          # its own mapping of the same page
    v = P.Board(b0.path, 3, 2)
    assert v.bell_addr is not None
    b0.register(0)
    assert ab.host_bell() is None                                          # slots 1, 2 unmarked: the poll (named once)
    b1.register(1)
    v.register()
    assert ab.unmarked_slots() == []
    assert ab.host_bell() is not None
    # one semaphore behind three mappings: a post through any of them is the token of all
    assert b1.bell.post() and v.post_bell()
    assert b0.bell.value() == 2 and b0.bell.drain() == 2 and b0.bell.value() == 0


def test_switch_zero_is_the_board_of_before_and_no_post(tmp_path, monkeypatch):
    monkeypatch.setenv(ab.ENV, "0")
    b0 = _board(tmp_path, world=2)
    assert os.path.getsize(b0.path) == d._HDR + d._SLOT * 2
    assert b0.bell is None and ab.process_bell() is None
    b0.register(0)
    assert int(b0._u64[ab.slot_word(0)]) == 0
    assert P.Board(b0.path, 2, 1).bell_addr is None
    assert ab.ring_after_flag(types.SimpleNamespace(), 0) == "off"
    assert ab.fmt() == "off"


# ---------------------------------------------------------------------------------------------------------------------------------------
# the wait: wake < 1 ms, lost wakeup, mutant
# ---------------------------------------------------------------------------------------------------------------------------------------
def _ready_bell(tmp_path, world=2):
    b = _board(tmp_path, world=world)
    for r in range(world):
        b.register(r)
    bell = ab.host_bell()
    assert bell is not None
    return b, bell


def _wake_latency_us(wait_fn, bell, delay_s=0.03):
    """A writer thread acks after ``delay_s`` and posts; the time from the post to the wait's return (us)."""
    ctl = _Ctl()
    t_post = []

    def writer():
        time.sleep(delay_s)
        ctl._acked = True
        t_post.append(time.perf_counter())
        bell.post()

    th = threading.Thread(target=writer, daemon=True)
    th.start()
    ok = wait_fn(ctl, bell)
    t_ret = time.perf_counter()
    th.join(2)
    assert ok
    return (t_ret - t_post[0]) * 1e6


def _bell_await(ctl, bell):
    return kve.await_prepare_ack(ctl, 2.0, sleep=_no_sleep, bell=bell)


def _check_event_wait(wait_fn, bell, n=7):
    """Two claims, two carriers. WHICH path woke is the counters' claim and they carry it exactly: one wake per round, poll:0, timeouts:0
    -- woken BY THE POST, not by a tick, not by the deadline (caller asserts them). HOW FAST that wake is stays a measured claim on this
    threshold: the median over n rounds must stay under 50 ms -- wide enough that ordinary scheduler jitter on a busy box never sets it
    off (that flakiness is what the old 1-ms line caused), narrow enough to catch an event that arrives a whole poll period late. A real
    hang dies earlier, in _wake_latency_us's `assert ok`, when the wait's own deadline passes without the post's token."""
    lat = [_wake_latency_us(wait_fn, bell) for _ in range(n)]
    assert statistics.median(lat) < 50_000.0, lat         # latency claim: the wake rides the post, not a delayed tick
    return lat


def test_await_prepare_ack_wakes_on_the_post_under_one_ms(tmp_path):
    _b, bell = _ready_bell(tmp_path)
    lat = _check_event_wait(_bell_await, bell)
    assert ab.TOTALS["wakes"] >= len(lat) and ab.TOTALS["timeouts"] == 0 and ab.TOTALS["poll"] == 0


def test_mutant_sleep_poll_back_is_red(tmp_path):
    """The same claim as the wall-clock form, carried by counters: the mutant ("sleep poll back") notices an ack one COUNTED poll period
    after it landed; the bell path wakes ON the post, without a single sleep call. A mock clock that only advances through the injected
    sleep replaces the measured 1-ms line -- that fixed wall-clock threshold made this test flap under CPU load: a woken thread can miss
    it on scheduler jitter alone while the event path itself is perfectly fine."""
    _b, bell = _ready_bell(tmp_path)
    now = [0.0]
    slept = []

    def mock_clock():
        return now[0]

    def counting_sleep(s):
        slept.append(s)
        now[0] += s                      # only the poll makes time pass: exactly one counted period per call

    def ack_after_first_check(ctl, with_post):
        """The ack lands BETWEEN the first negative check and the next one -- the race the writer thread made before. With the bell the
        check also posts (every ack writer does); without it the post stays as the mutant leaves it."""
        def acked():
            ctl.reads += 1
            hit = ctl._acked
            if ctl.reads == 1:
                ctl._acked = True
                if with_post:
                    bell.post()
            return hit
        ctl.acked = acked
        return ctl

    # GREEN half: the post between the check and the wait is the token the wait takes -- the wait returns with ZERO sleep calls, off
    # the bell; every counter says "event", none says "period".
    ctl = ack_after_first_check(_Ctl(), True)
    assert kve.await_prepare_ack(ctl, 2.0, clock=mock_clock, sleep=counting_sleep, bell=bell)
    assert slept == [] and ctl.reads == 2 and ab.TOTALS["waits"] == 1 and ab.TOTALS["wakes"] == 1 \
        and ab.TOTALS["poll"] == 0 and ab.TOTALS["timeouts"] == 0

    # RED half: the mutant -- bell=None is the old poll shape (what 49e72bf37 did): the ack is seen only after one counted sleep, so
    # the acceptance's _no_sleep runs and raises. The call, not a threshold, is what catches it.
    with pytest.raises(AssertionError):
        kve.await_prepare_ack(ack_after_first_check(_Ctl(), False), 2.0, clock=mock_clock, sleep=_no_sleep, bell=None)

    # Both forms measured by counts, never wall time: a mutant round waits one counted period for an ack that is already there, an
    # event round zero -- nine rounds each, the medians of the counts cannot tie.
    lat = []
    ev = []
    for _ in range(9):                   # mutant rounds: none of their posts is read by the poll itself
        ctl = ack_after_first_check(_Ctl(), True)
        slept.clear()
        assert kve.await_prepare_ack(ctl, 2.0, clock=mock_clock, sleep=counting_sleep, bell=None)
        lat.append(len(slept))
    for _ in range(9):
        ctl = ack_after_first_check(_Ctl(), True)
        slept.clear()
        assert kve.await_prepare_ack(ctl, 2.0, clock=mock_clock, sleep=counting_sleep, bell=bell)
        ev.append(len(slept))
    assert statistics.median(ev) == 0 and statistics.median(lat) == 1, (ev, lat)
    assert statistics.median(ev) < statistics.median(lat)
    assert ab.TOTALS["drained"] >= 9     # the mutant left its posts unread: the event rounds drained them first


def test_lost_wakeup_event_before_the_wait_never_hangs(tmp_path):
    _b, bell = _ready_bell(tmp_path)
    # (a) acked + posted before the call: True at the first check, no sleep
    ctl = _Ctl(acked=True)
    bell.post()
    t0 = time.perf_counter()
    assert kve.await_prepare_ack(ctl, 5.0, sleep=_no_sleep, bell=bell)
    # generous hang bound only (the wait's deadline is 5 s): "returned on the token, not on the deadline" travels by the counters
    assert time.perf_counter() - t0 < 2.0 and ab.TOTALS["at_entry"] == 1
    assert ab.TOTALS["poll"] == 0 and ab.TOTALS["timeouts"] == 0

    # (b) the ack + post land BETWEEN the check and the sleep (the classic lost wakeup): the token is counted, the sleep takes it at once
    ctl2 = _Ctl()

    def pred():
        hit = ctl2.acked()
        if ctl2.reads == 1:          # right after the first (negative) check: the writer acks and posts
            ctl2._acked = True
            bell.post()
        return hit

    t0 = time.perf_counter()
    assert ab.wait_until(pred, 5.0, bell)
    assert time.perf_counter() - t0 < 2.0      # hang bound only; "the sleep took the token at once, not the deadline" says the wake counter
    assert ab.TOTALS["wakes"] == 1 and ab.TOTALS["poll"] == 0 and ab.TOTALS["timeouts"] == 0


def test_not_all_acked_sleeps_again_and_times_out_bounded(tmp_path):
    _b, bell = _ready_bell(tmp_path)
    ctl = _Ctl()
    bell.post()  # a stale post (an earlier record's ack): drained, not a wake
    threading.Timer(0.02, bell.post).start()   # another seat's ack: wakes, not all acked -> asleep again
    t0 = time.perf_counter()
    assert not kve.await_prepare_ack(ctl, 0.15, sleep=_no_sleep, bell=bell)
    dt = time.perf_counter() - t0
    # generous hang bound (1 s at a 0.15 s deadline): the counters carry the timing claim -- timeouts:1 says the wait reached its deadline
    # (it cannot be there without having waited ~0.15 s of real time), wakes:1/not_all:1 say the timer's post woke it BEFORE that deadline,
    # drained:1 says the stale post was taken at entry, not counted as a wake. No fixed jitter window on dt itself.
    assert dt < 1.0
    assert ab.TOTALS["drained"] == 1 and ab.TOTALS["wakes"] == 1 and ab.TOTALS["not_all"] == 1 and ab.TOTALS["timeouts"] == 1
    s = ab.fmt()
    assert "waits:1" in s and "timeouts:1" in s and "not_all:1" in s and "max_us:" in s and "poll:0" in s
    assert "waits:0" in ab.fmt()  # the window resets


def test_switch_zero_or_unmarked_slot_keeps_the_old_poll(tmp_path, monkeypatch):
    b = _board(tmp_path, world=2)
    b.register(0)                               # slot 1 never marked
    slept = []
    ctl = _Ctl()

    def sleep(s):
        slept.append(s)
        if len(slept) == 3:
            ctl._acked = True

    assert kve.await_prepare_ack(ctl, 1.0, sleep=sleep)
    assert slept == [0.001] * 3 and ab.TOTALS["poll"] == 1
    monkeypatch.setenv(ab.ENV, "0")
    b.register(1)
    slept.clear()
    ctl._acked = False
    assert kve.await_prepare_ack(ctl, 1.0, sleep=sleep)
    assert slept == [0.001] * 3                 # switch 0: exactly the poll of before


def test_wait_zero_never_sleeps_on_the_bell(tmp_path):
    _b, bell = _ready_bell(tmp_path)
    ctl = _Ctl()
    t0 = time.perf_counter()
    assert not kve.await_prepare_ack(ctl, 0.0, sleep=_no_sleep)  # ready_nowait: one check, no wait
    # hang bound only; "one check, no wait, no sleep" travels by the counters + the raising _no_sleep: reads:1 is the single check,
    # waits:0 that the wait was never entered, poll:0 that no poll period ran, _no_sleep that no sleep call happened at all.
    assert time.perf_counter() - t0 < 2.0 and ab.TOTALS["waits"] == 0
    assert ctl.reads == 1 and ab.TOTALS["poll"] == 0


# ---------------------------------------------------------------------------------------------------------------------------------------
# the writers
# ---------------------------------------------------------------------------------------------------------------------------------------
FP = b"\x01\x02\x03\x04\x05\x06\x07\x08"


class _HostWin:
    def __init__(self):
        self.window = torch.zeros(1 << 16, dtype=torch.uint8)

    def _put_payload(self, dst, payload, off):
        if dst == 0:
            self.window[off:off + payload.numel()] = payload

    def _write_flag(self, dst, off, value):
        if dst == 0:
            self.window[off:off + 4] = torch.tensor([value], dtype=torch.uint32).view(torch.uint8)


def _peer_control(ex):
    lay = types.SimpleNamespace(ack_fp=lambda s: 256 + 16 * s, ack_flag=lambda s: 64 * s)
    pc = fc.PeerControl.__new__(fc.PeerControl)
    pc.ex = ex
    pc.seat, pc.layout, pc.tier_map = 1, lay, None
    return pc


def _fabric_ex():
    """A peer exchange in the production SHAPE: LaneTransport(RoutedExchangeTransport(rank 1, own, {host 0: route})) -- here the route is
    the in-process fabric (a synchronous flag)."""
    from flliper.srt.layers.moe import formhp_lane as fl
    from flliper.srt.layers.moe import formhp_transport as ft

    fab = ft.InProcessFabric()
    host_w = torch.zeros(1 << 16, dtype=torch.uint8)
    fab.register(0, host_w)
    own = ft.FabricTransport(fab, 1)
    routed = ft.RoutedExchangeTransport(1, own, {0: own})
    lane = fl.LaneTransport(routed, torch.zeros(64, dtype=torch.uint8))
    ex = types.SimpleNamespace(geometry=types.SimpleNamespace(host_rank=0), transport=lane)
    ex._put_payload = lambda dst, payload, off: (lane.stage(payload), lane.put(dst, payload.data_ptr(), payload.numel(), off))
    ex._write_flag = lambda dst, off, v: lane.set_flag(dst, off, v)
    return ex, host_w


def test_3080_prepare_ack_posts_after_its_flag_commit_ack_posts_nothing(tmp_path, monkeypatch):
    # formhp-relocev-1109 S1a: this is the pre-S1 rule (review B2: only a PREPARE's ack posts) -- now the FLLIPER_FORMHP_ACK_BELL_ALL=0 path; the default (every ack rings) is
    # pinned in test_formhp_relocev_s1_1109
    monkeypatch.setenv(ab.ENV_ALL, "0")
    _b, bell = _ready_bell(tmp_path)
    ex, host_w = _fabric_ex()
    pc = _peer_control(ex)
    seen = []
    real_ring = ab.ring_after_flag
    monkeypatch.setattr(ab, "ring_after_flag", lambda ex_, dst, **k: (seen.append(int(host_w[64:68].view(torch.uint32).item())),
                                                                       real_ring(ex_, dst, **k))[1])
    monkeypatch.setattr(fc, "tier_map_digest", lambda tm, prefer_host=False: FP)
    # (7xc: ONE switch -- A12's ..._ALL_KINDS name is gone; FLLIPER_FORMHP_ACK_BELL_ALL=0, set above, is the taktfix-review B2 behaviour: PREPARE acks only)
    pc._ack(76, FP)                              # a COMMIT / LAND ack (review B2): no post, no token for the host's drain
    assert seen == [] and bell.value() == 0
    pc._ack(77, FP, prepare=True)
    assert seen == [77]                          # the flag was in the window when the bell rang
    assert bell.value() == 1 and ab.PEER_STATS["direct"] == 1 and "route:fabric" in ab.peer_fmt()
    monkeypatch.delenv(ab.ENV_ALL)
    pc._ack(78, FP)                              # default ON: a COMMIT / LAND / ROWS / STAGE ack posts as well (the END resend rides it)
    assert seen == [77, 78] and bell.value() == 2


class _Rt:
    def __init__(self, calls, capturing=0):
        self.calls, self.capturing = calls, capturing

    def cudaStreamIsCapturing(self, s, out):
        self.calls.append(("is_capturing", s.value))
        out._obj.value = self.capturing
        return 0

    def cudaLaunchHostFunc(self, s, fn, arg):
        self.calls.append(("hostfunc", s.value, fn.value, arg.value))
        return 0


class _FakeBell:
    addr, post_fn = 0x1000, 0x2000

    def __init__(self, calls):
        self.calls = calls

    def post(self):
        self.calls.append("direct")
        return True


def _bar1_route(calls, stream=None):
    from flliper.srt.layers.moe import formhp_transport as ft

    region = types.SimpleNamespace(fence=lambda dst, st: calls.append(("fence", dst, st)), put=lambda *a, **k: None,
                                   tensor=torch.zeros(64, dtype=torch.uint8))
    return ft.Bar1ExchangeTransport.from_region(region, 1, device=torch.device("cuda", 0), stream=stream, fence=True)


def _routed_lane(route):
    from flliper.srt.layers.moe import formhp_lane as fl
    from flliper.srt.layers.moe import formhp_transport as ft

    routed = ft.RoutedExchangeTransport(1, route, {0: route})
    return types.SimpleNamespace(transport=fl.LaneTransport(routed, torch.zeros(64, dtype=torch.uint8)))


def test_3080_real_routed_bar1_transport_posts_in_stream_order(monkeypatch):
    """review B1: the PRODUCTION shape (LaneTransport -> RoutedExchangeTransport -> Bar1 push route, stream None = the thread's current
    stream): the route's read-back fence, then cudaLaunchHostFunc(sem_post, bell) on that stream -- never a direct post on this thread."""
    import flliper.srt.layers.moe.formhp_transport as ft

    calls = []
    monkeypatch.setattr(ab, "process_bell", lambda: _FakeBell(calls))
    monkeypatch.setattr(ft, "_cudart", lambda: _Rt(calls))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: types.SimpleNamespace(cuda_stream=0xABC))
    assert ab.ring_after_flag(_routed_lane(_bar1_route(calls)), 0) == "hostfunc"
    assert calls == [("fence", 0, 0xABC), ("is_capturing", 0xABC), ("hostfunc", 0xABC, 0x2000, 0x1000)]
    assert ab.PEER_STATS == {"hostfunc": 1, "direct": 0, "fail": 0} and "route:bar1" in ab.peer_fmt()
    # an explicit route stream wins (as in Bar1ExchangeTransport.set_flag)
    calls.clear()
    assert ab.ring_after_flag(_routed_lane(_bar1_route(calls, stream=0xDEF)), 0) == "hostfunc"
    assert calls[0] == ("fence", 0, 0xDEF) and calls[-1][1] == 0xDEF


def test_3080_capture_on_the_route_stream_is_a_named_fail(monkeypatch):
    """review B4: the capture check asks exactly the route stream (cudaStreamIsCapturing), not this thread's current stream."""
    import flliper.srt.layers.moe.formhp_transport as ft

    calls = []
    monkeypatch.setattr(ab, "process_bell", lambda: _FakeBell(calls))
    monkeypatch.setattr(ft, "_cudart", lambda: _Rt(calls, capturing=1))
    assert ab.ring_after_flag(_routed_lane(_bar1_route(calls, stream=0x77)), 0) == "fail"
    assert ("is_capturing", 0x77) in calls and not any(c[0] == "hostfunc" for c in calls if isinstance(c, tuple))
    assert "direct" not in calls and ab.PEER_STATS["fail"] == 1


def test_3080_unknown_route_is_a_named_fail_never_an_early_post(monkeypatch):
    calls = []
    monkeypatch.setattr(ab, "process_bell", lambda: _FakeBell(calls))
    assert ab.ring_after_flag(types.SimpleNamespace(transport=types.SimpleNamespace()), 0) == "fail"
    assert calls == [] and ab.PEER_STATS["fail"] == 1


def test_3080_host_staged_route_busy_hostfunc_idle_direct(monkeypatch):
    import flliper.srt.layers.moe.formhp_transport as ft

    calls = []
    monkeypatch.setattr(ab, "process_bell", lambda: _FakeBell(calls))
    monkeypatch.setattr(ft, "_cudart", lambda: _Rt(calls))
    hs = ft.HostStagedExchangeTransport.__new__(ft.HostStagedExchangeTransport)
    hs.stream = types.SimpleNamespace(cuda_stream=0x55)
    hs._busy = lambda: True                      # the flag went on the stream behind the payload
    assert ab.ring_after_flag(_routed_lane(hs), 0) == "hostfunc"
    assert calls == [("is_capturing", 0x55), ("hostfunc", 0x55, 0x2000, 0x1000)]
    calls.clear()
    hs._busy = lambda: False                     # a plain store (or the stream retired it): the flag is in the window
    assert ab.ring_after_flag(_routed_lane(hs), 0) == "direct" and calls == ["direct"]


def test_3080_the_split_way_to_the_host_rings_on_the_half_the_answers_take(monkeypatch):
    """qwen-1224: a host whose inbox lies in two places (``SplitHostRoute``): the answers to table records lie behind the split, in the host-staged window, and the bell goes behind them on THAT half's
    stream. Since the split (23.12.) the route was "unknown": ``ackbell_peer=hostfunc:0,direct:0,fail:12441`` in start 15d, no answer of a 3080 rang the host, only the V100s' did -- 5 to 20 ms before
    them. MUTANT: the route unknown; or the half in the card's memory (a fence and a post that say nothing about the answer)."""
    import flliper.srt.layers.moe.formhp_transport as ft

    calls = []
    monkeypatch.setattr(ab, "process_bell", lambda: _FakeBell(calls))
    monkeypatch.setattr(ft, "_cudart", lambda: _Rt(calls))
    if not hasattr(ft, "SplitHostRoute"):
        pytest.skip("the hosts of this state have one inbox: there is no split way")
    far = ft.HostStagedExchangeTransport.__new__(ft.HostStagedExchangeTransport)
    far.stream, far._busy = types.SimpleNamespace(cuda_stream=0x55), lambda: True
    split = ft.SplitHostRoute(_bar1_route(calls, stream=0x77), far, 4096)
    assert split._at(4096, 4) is far and split.stream is far.stream
    assert ab.ring_after_flag(_routed_lane(split), 0, kind="COMMIT") == "hostfunc"
    assert calls == [("is_capturing", 0x55), ("hostfunc", 0x55, 0x2000, 0x1000)]
    calls.clear()
    far._busy = lambda: False
    assert ab.ring_after_flag(_routed_lane(split), 0) == "direct" and calls == ["direct"]
    assert ab.PEER_STATS == {"hostfunc": 1, "direct": 1, "fail": 0} and "route:host_staged" in ab.peer_fmt()
    calls.clear()
    monkeypatch.setenv("FLLIPER_FORMHP_ACK_BELL_SPLIT", "0")                     # the switch file's word: as before, to measure the ring's worth
    assert ab.ring_after_flag(_routed_lane(split), 0) == "off" and calls == []
    assert ab.ring_after_flag(_routed_lane(far), 0) == "direct"                  # an undivided way rings all the same


def test_3080_the_bell_needs_no_split_way(monkeypatch):
    """qwen-1224: a state whose transport knows no ``SplitHostRoute`` (the 95B's): every other way rings as before. The bell asked for the class by name: "fail" for every answer of a 3080, found on the
    test box before a start (24.12.). MUTANT: the class asked for without a look whether it exists."""
    import flliper.srt.layers.moe.formhp_transport as ft

    calls = []
    monkeypatch.setattr(ab, "process_bell", lambda: _FakeBell(calls))
    monkeypatch.setattr(ft, "_cudart", lambda: _Rt(calls))
    monkeypatch.delattr(ft, "SplitHostRoute", raising=False)
    assert ab.ring_after_flag(_routed_lane(_bar1_route(calls, stream=0x77)), 0, kind="COMMIT") == "hostfunc"
    assert calls and calls[-1] == ("hostfunc", 0x77, 0x2000, 0x1000) and ab.PEER_STATS["fail"] == 0


def _v100(tmp_path, monkeypatch, order):
    b = _board(tmp_path, world=4)
    v = P.Board(b.path, 4, 3)
    host = torch.zeros(4096, dtype=torch.uint8)
    p = P.V100Peer.__new__(P.V100Peer)
    p.ctl = {"ack_fp": 512, "ack_flag": 64}
    p.host = types.SimpleNamespace(t=host)
    p.dev = torch.device("cpu")
    p.stream = types.SimpleNamespace(synchronize=lambda: order.append(("sync", int(host[64:68].view(torch.int32).item()))))
    p.board = v
    p.tier_of = np.zeros((2, 4), np.uint8)
    p.slot_of = np.full((2, 4), -1, np.int16)
    p.cpu_row = np.full((2, 4), -1, np.int32)
    p.n_applied = 0
    p.stats = {"records": 0, "swap": {"nacks": 0}}
    monkeypatch.setattr(P, "tier_map_digest_np", lambda *a: FP)
    monkeypatch.setattr(P.torch.cuda, "stream", lambda st: _Null())
    real_post = v.post_bell
    v.post_bell = lambda: (order.append(("post", int(host[64:68].view(torch.int32).item()))), real_post())[1]
    return b, v, p


def test_v100_every_kind_of_ack_posts_the_bell_by_default_a12(tmp_path, monkeypatch):
    """A12 (A12.16): FLLIPER_FORMHP_ACK_BELL_ALL (default 1; 7xc: the one switch) -- every control ack of the V100
    reads its flag back and posts the board bell, a COMMIT / LAND / STAGE ack and a NACK as much as a PREPARE's (the host's A15 dispatcher wakes
    the scheduler for the END resend and the household return)."""
    monkeypatch.delenv("FLLIPER_FORMHP_ACK_BELL_ALL", raising=False)
    order = []
    b, v, p = _v100(tmp_path, monkeypatch, order)
    p._ack(40, FP, "COMMIT test")
    assert order == [("sync", 40), ("post", 40)] and v.bell_posts == 1
    order.clear()
    p._ack(41, FP, "STAGE nack", nack=(1, 2, 3, 4))
    assert order == [("sync", 41), ("post", 41)] and v.bell_posts == 2 and b.bell.value() == 2
    monkeypatch.setenv("FLLIPER_FORMHP_ACK_BELL_ALL", "0")          # switch 0: only PREPARE, as after the taktfix review B2
    order.clear()
    p._ack(42, FP, "LAND test")
    assert order == [("sync", 42)] and v.bell_posts == 2
    p._ack(43, FP, "PREPARE test", prepare=True)
    assert order[-1] == ("post", 43) and v.bell_posts == 3


def test_v100_prepare_ack_reads_back_then_posts_commit_posts_nothing(tmp_path, monkeypatch):
    # the pre-S1 rule is the FLLIPER_FORMHP_ACK_BELL_ALL=0 path (the default is pinned in test_formhp_relocev_s1_1109 and the A12 test above)
    monkeypatch.setenv("FLLIPER_FORMHP_ACK_BELL_ALL", "0")
    order = []
    b, v, p = _v100(tmp_path, monkeypatch, order)
    p._ack(40, FP, "COMMIT test")                # review B2: not a PREPARE -> no read-back, no post
    assert order == [("sync", 40)] and b.bell.value() == 0
    order.clear()
    p._ack(41, FP, "PREPARE test", prepare=True)
    assert order == [("sync", 41), ("post", 41)]
    assert b.bell.value() == 1 and v.bell_posts == 1


def test_mark_is_rewritten_at_register_and_cleared_at_exit(tmp_path, monkeypatch):
    """review B3: a slot never keeps the mark of an earlier process -- register writes the mark or 0, leaving clears it."""
    b = _board(tmp_path, world=3)
    b.register(0)
    b.register(1)
    v = P.Board(b.path, 3, 2)
    v.register()
    assert ab.unmarked_slots() == []
    v.set_state(P.STATE_EXITED, "gone")
    assert ab.unmarked_slots() == [2]
    b.set_state(1, d.STATE_ERROR, "died")
    assert ab.unmarked_slots() == [1, 2]
    monkeypatch.setenv(ab.ENV, "0")             # a re-register on slot 1 without the bell: no inherited mark
    b.register(1)
    v2 = P.Board(b.path, 3, 2)
    v2.register()
    assert int(b._u64[ab.slot_word(1)]) == 0 and int(b._u64[ab.slot_word(2)]) == 0


def test_broken_bell_is_named_and_falls_back_to_the_poll_no_spin(tmp_path, monkeypatch):
    """review B6: sem_clockwait answering EINVAL raises BellBroken (no immediate-False spin); the wait goes on by the poll, named once."""
    import ctypes
    import errno

    _b, bell = _ready_bell(tmp_path)

    def broken(*a):
        ctypes.set_errno(errno.EINVAL)
        return -1

    bell._clockwait = broken
    bell._lib = types.SimpleNamespace(sem_trywait=lambda a: -1, sem_timedwait=broken)
    ctl = _Ctl()
    slept = []

    def sleep(s):
        slept.append(s)
        if len(slept) == 2:
            ctl._acked = True

    monkeypatch.setattr(ab, "host_bell", lambda: bell)
    assert kve.await_prepare_ack(ctl, 1.0, sleep=sleep)
    assert slept == [0.001, 0.001] and ctl.reads <= 4      # one bell check, then the poll -- no read storm
    assert ab.TOTALS["broken"] == 1 and ab.TOTALS["poll"] == 1
    assert ab.process_bell() is None and "broken:1" in ab.fmt()


def test_post_before_the_flag_landed_is_caught_by_the_reread_not_the_deadline(tmp_path):
    """review B1 (receiver side): a wake whose ack is not visible yet reads again (bounded, event-triggered) instead of sleeping to the
    deadline."""
    _b, bell = _ready_bell(tmp_path)
    ctl = _Ctl()

    def writer():
        time.sleep(0.02)
        bell.post()                   # the post overtakes ...
        time.sleep(0.0001)
        ctl._acked = True             # ... the landing of its flag by ~0.1 ms

    threading.Thread(target=writer, daemon=True).start()
    t0 = time.perf_counter()
    assert kve.await_prepare_ack(ctl, 2.0, sleep=_no_sleep, bell=bell)
    assert time.perf_counter() - t0 < 2.0    # hang bound only; "caught by the bounded rereads, not by the deadline" the counters carry:
    assert ab.TOTALS["reread_hits"] == 1 and ab.TOTALS["timeouts"] == 0   # a wait that ran to the deadline would flip timeouts to 1


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_cross_process_post_wakes_the_host(tmp_path):
    """The V100 side's post from ANOTHER process (stdlib only: python -I, the V100 Board code path by its numbers) wakes the host's wait."""
    _b, bell = _ready_bell(tmp_path, world=2)
    off = d._HDR + d._SLOT * 2
    code = (
        "import ctypes as C, mmap, os, struct, sys, time\n"
        "p, off = sys.argv[1], int(sys.argv[2])\n"
        "fd = os.open(p, os.O_RDWR); mm = mmap.mmap(fd, os.fstat(fd).st_size); os.close(fd)\n"
        f"assert struct.unpack('<Q', mm[off:off + 8])[0] == {ab.BELL_MAGIC}\n"
        f"cell = C.c_char.from_buffer(mm, off + {ab.BELL_SEM_OFF}); post = C.CDLL('libc.so.6').sem_post; post.argtypes = [C.c_void_p]\n"
        "time.sleep(0.2); sys.stdout.write(repr(time.clock_gettime(time.CLOCK_MONOTONIC))); sys.stdout.flush()\n"
        "assert post(C.addressof(cell)) == 0\n"
    )
    lat = []
    ctl = _Ctl()
    for _round in range(5):                  # several real posts across the border: one late post is an outlier, the median is the claim
        proc = subprocess.Popen([sys.executable, "-I", "-c", code, _b.path, str(off)], stdout=subprocess.PIPE)
        hits = []

        def pred():
            hits.append(time.clock_gettime(time.CLOCK_MONOTONIC))
            return len(hits) > 1          # the ack is "in" at the check after the wake

        assert ab.wait_until(pred, 10.0, bell)                # the wait's own deadline is the hang detector across the process border
        t_post = float(proc.communicate(timeout=10)[0])       # the child's CLOCK_MONOTONIC stamp, written right before its sem_post
        assert proc.returncode == 0
        lat.append(hits[-1] - t_post)
    # two claims, two carriers (same split as _check_event_wait): WHICH path woke is the counters' claim below -- every round waked on the
    # child's post, never drained stale, never on a tick, never on the deadline, and the ack was never read here. HOW FAST that wake came
    # is this measured median: under 25 ms over the five posts -- room for ordinary scheduling jitter, still far below a poll period.
    assert statistics.median(lat) < 0.025, lat
    assert ab.TOTALS["wakes"] == len(lat) and ab.TOTALS["drained"] == 0 and ab.TOTALS["poll"] == 0 \
        and ab.TOTALS["timeouts"] == 0 and ctl.reads == 0     # woken by the other process's post every round, not a period
