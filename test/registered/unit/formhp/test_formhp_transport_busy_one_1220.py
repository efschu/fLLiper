# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (k39): the host-staged exchange transport asks ONE event whether its stream is busy.

Profile 20.12. (karte/serve/evidence-betrieb/prof_2300/pf14kcpu-TP-0, CPU + CUDA with stacks, 3 prefill chunks of a 19.8k request):
43 008 of the forward thread's 44 920 cudaEventQuery came from ``set_flag -> _busy``: ``_reap`` asked every in-flight event, then ``any(...)``
asked the whole flag ring (256 events) until it met a busy one -- ~256 questions a flag, 46 ms. No wait at all: a scan. Every tracked
event (payload copy, flag write, the caller-order marker) is recorded on the transport's ONE stream, so the newest retires last: its answer
is the answer.

Pinned with a simulated stream (ops run in order, events retire with them): (1) a flag never overtakes the caller's work it was ordered
behind (``order_after_current``) or a payload in flight -- busy -> the flag goes through the stream; mutant: busy taken away -> the flag is in
the window before the work ran; (2) an idle stream with a full ring of retired flags costs ONE question (the old scan: 256); (3) a busy
stream keeps its keep-alives bounded (retired ones leave from the front). CPU."""
from __future__ import annotations

import ctypes
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_transport as ft  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

QUERIES = {"n": 0}


class FakeStream:
    """Ops run in order on ``run``; an event retires when the stream ran past it; ``wait_stream`` holds until the other stream ran its ops."""

    def __init__(self, name: str):
        self.name, self.ops, self.done = name, [], 0
        self.cuda_stream = id(self)
        self.device = torch.device("cpu")

    def enqueue(self, fn):
        self.ops.append(fn)

    def wait_stream(self, other: "FakeStream"):
        upto = len(other.ops)
        self.enqueue(lambda: other.done >= upto)

    def run(self, n: int = 10 ** 9) -> int:
        k = 0
        while self.done < len(self.ops) and k < n:
            if self.ops[self.done]() is False:
                break                                      # a wait that is not satisfied yet holds the stream
            self.done += 1
            k += 1
        return k

    def synchronize(self):
        self.run()


class FakeEvent:
    def __init__(self, *a, **k):
        self.stream, self.at = None, 0

    def record(self, stream: FakeStream):
        self.stream, self.at = stream, len(stream.ops)

    def query(self) -> bool:
        QUERIES["n"] += 1
        return self.stream is None or self.stream.done >= self.at

    def synchronize(self):
        if self.stream is not None:
            self.stream.run()


@pytest.fixture()
def tr(monkeypatch):
    win = torch.zeros(4096, dtype=torch.uint8)
    windows = types.SimpleNamespace(tensor=win, pinned=False,
                                    layout=types.SimpleNamespace(span=lambda dst, off, n: (dst * 1024 + off, dst * 1024 + off + n)))
    t = ft.HostStagedExchangeTransport(windows, rank=0, device=None)
    t.stream = FakeStream("transport")
    caller = FakeStream("caller")

    def memcpy_async(dst, src, n, stream_handle):
        assert stream_handle == t.stream.cuda_stream
        buf = bytes((ctypes.c_uint8 * n).from_address(src))          # the source word as it is at the launch (the fence ring keeps it)
        t.stream.enqueue(lambda: ctypes.memmove(dst, buf, n) and None)
        return True

    monkeypatch.setattr(ft, "_memcpy_async", memcpy_async)
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: caller)
    QUERIES["n"] = 0
    return t, caller, win


def _flag(win, dst=1, off=0):
    return int(win[dst * 1024 + off: dst * 1024 + off + 4].view(torch.uint32).item())


def test_a_flag_never_overtakes_the_callers_work_it_is_ordered_behind(tr):
    t, caller, win = tr
    caller.enqueue(lambda: None)                           # the caller's work (a peer's partial into its out-slot) -- not run yet
    t.order_after_current()
    t.set_flag(1, 0, 7)
    assert _flag(win) == 0 and t.stats["stream_flags"] == 1 and t.stats["direct_flags"] == 0
    t.stream.run()
    assert _flag(win) == 0                                 # the stream holds: the caller's work has not run
    caller.run()
    t.stream.run()
    assert _flag(win) == 7
    assert not t._busy() and t._inflight == [] and t._last_ev is None


def test_mutant_without_the_busy_answer_the_flag_is_there_before_the_work(tr, monkeypatch):
    t, caller, win = tr
    caller.enqueue(lambda: None)
    t.order_after_current()
    monkeypatch.setattr(t, "_busy", lambda: False)         # the wait taken away
    t.set_flag(1, 0, 7)
    assert _flag(win) == 7 and caller.done == 0            # the peer reads the flag while the work it announces never ran


def test_an_idle_stream_costs_one_question_where_the_ring_scan_cost_256(tr):
    t, caller, win = tr
    for k in range(ft.FENCE_RING):                         # a full ring of flags that went through the stream
        caller.enqueue(lambda: None)
        t.order_after_current()
        t.set_flag(1, 4, k + 1)
    caller.run()
    t.stream.run()
    assert _flag(win, off=4) == ft.FENCE_RING
    QUERIES["n"] = 0
    t.set_flag(1, 8, 99)                                   # the stream is idle: a direct store after ONE question
    assert _flag(win, off=8) == 99 and t.stats["direct_flags"] == 1
    assert QUERIES["n"] == 1
    # the scan before k39 on the same state: every retired ring event asked
    QUERIES["n"] = 0
    assert not any(e is not None and not e.query() for e in t._flag_events)
    assert QUERIES["n"] == ft.FENCE_RING


def test_a_busy_stream_keeps_its_keepalives_bounded(tr):
    t, caller, win = tr
    for k in range(3 * t.REAP_AT):
        caller.enqueue(lambda: None)
        t.order_after_current()
    caller.run()
    t.stream.run(2 * t.REAP_AT)                            # the first two thirds retired, the rest still on the stream
    assert t._busy()
    assert len(t._inflight) <= t.REAP_AT + 1
    t.stream.run()
    assert not t._busy() and t._inflight == []
