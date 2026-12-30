# SPDX-License-Identifier: Apache-2.0
"""FLLIPER_FORMHP_STAGED_KEEP: a payload on its way into the host window is held by the transport until its copy has run, and then it is free. It is not marked for the allocator as well: torch < 2.13 parks a
marked block for as long as a pool routes the allocations, i.e. until the prompt pass is over."""
from __future__ import annotations

import os
import types
import weakref

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_transport as ft  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

SWITCH = "FLLIPER_FORMHP_STAGED_KEEP"
ROW_BYTES = 2 * 1536 + 10 * 4 + 10 * 4                     # the 422B's rows, ids and weights


class Stream:
    """Copies run in order when the test says so; an event is over once everything before it ran."""

    def __init__(self):
        self.ops, self.done, self.cuda_stream, self.device = 0, 0, 1, torch.device("cpu")

    def wait_stream(self, other):
        pass

    def synchronize(self):
        self.done = self.ops


class Event:
    asked = 0

    def record(self, stream):
        self.stream, self.at = stream, stream.ops

    def query(self):
        Event.asked += 1
        return self.stream.done >= self.at


class Pool:
    """What torch < 2.13 does with a freed block while a pool routes: one with a stream use stays (parked) until the pass is over."""

    def __init__(self):
        self.live = self.parked = self.peak = 0

    def take(self, n):
        self.live += n
        self.peak = max(self.peak, self.live + self.parked)

    def free(self, n, marked):
        self.live -= n
        if marked["used"]:
            self.parked += n


class Payload:
    """A payload on the card: a CPU tensor that says it is on one."""

    def __init__(self, n, pool=None):
        self.data, self.mark, self.device = torch.zeros(n, dtype=torch.uint8), {"used": 0}, types.SimpleNamespace(type="cuda")
        if pool is not None:
            pool.take(n)
            weakref.finalize(self, pool.free, n, self.mark)

    def numel(self):
        return self.data.numel()

    def element_size(self):
        return 1

    def data_ptr(self):
        return self.data.data_ptr()

    def reshape(self, *_):
        return self

    def view(self, *_):
        return self

    def record_stream(self, stream):
        self.mark["used"] += 1


@pytest.fixture()
def tr(monkeypatch):
    windows = types.SimpleNamespace(tensor=torch.zeros(1 << 20, dtype=torch.uint8), pinned=True,
                                    layout=types.SimpleNamespace(span=lambda dst, off, n: (off, off + n)))
    t = ft.HostStagedExchangeTransport(windows, rank=0, device=None)
    t.stream = Stream()

    def copy(dst, src, n, handle):
        t.stream.ops += 1
        return True

    monkeypatch.setattr(ft, "_memcpy_async", copy)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: "the put stream")
    monkeypatch.delenv(SWITCH, raising=False)
    Event.asked = 0
    return t


def _put(t, p):
    t.stage(p)
    t.put(1, p.data_ptr(), p.numel(), 0)
    t.stage(None)


def test_a_payload_is_held_until_its_copy_ran_and_is_free_then(tr):
    p = Payload(64)
    mark, ref = p.mark, weakref.ref(p)
    _put(tr, p)
    del p
    assert mark["used"] == 0, "marked for the allocator: the block stays until the pass is over"
    assert ref() is not None, "the copy has not read it yet"
    _put(tr, Payload(64))                                  # the stream has not moved: still held
    assert ref() is not None and len(tr._inflight) == 2
    tr.stream.done = 1                                     # the first copy ran, the second did not
    _put(tr, Payload(64))
    assert ref() is None and len(tr._inflight) == 2
    assert tr.stats["async_puts"] == 3


def test_switched_off_the_block_is_marked_and_nobody_looks(tr, monkeypatch):
    monkeypatch.setenv(SWITCH, "0")
    for k in range(5):
        p = Payload(64)
        _put(tr, p)
        assert p.mark["used"] == 1
        tr.stream.synchronize()
    assert len(tr._inflight) == 5 and Event.asked == 0


def test_a_pass_of_36_windows_leaves_nothing_behind(tr, monkeypatch):
    """Two chunks a window, the partials of a window are in before the next one is put: what is pending at the last window is what the start logs show, and with the switch one window's payload."""
    rows, windows, chunk = 4096, 36, 2048
    seen = {}
    for on in ("0", "1"):
        monkeypatch.setenv(SWITCH, on)
        pool = Pool()
        for w in range(windows):
            for _ in range(rows // chunk):
                _put(tr, Payload(chunk * ROW_BYTES, pool))
            if w < windows - 1:
                tr.stream.synchronize()
            tr._busy()                                     # (the arrival flag of the window)
        seen[on] = pool.peak
        tr.sync()
    assert seen["0"] == pytest.approx(windows * rows * ROW_BYTES)
    assert seen["1"] <= 2 * rows * ROW_BYTES
    assert (seen["0"] - seen["1"]) / rows >= 34 * ROW_BYTES


def test_a_lagging_stream_costs_one_question_a_put(tr):
    for _ in range(40):
        _put(tr, Payload(8))
    assert Event.asked == 39 and len(tr._inflight) == 40   # (the first put has nobody to ask about)
    tr.stream.synchronize()
    Event.asked = 0
    _put(tr, Payload(8))
    assert Event.asked == 40 and len(tr._inflight) == 1    # each payload once, and never again


@pytest.mark.parametrize("raw, on", [(None, True), ("", True), ("1", True), ("0", False), ("off", False), ("no", False)])
def test_the_switch_is_on_and_can_be_changed_while_the_server_runs(monkeypatch, raw, on):
    from flliper.srt import formhp_pf2b_switches as sw

    monkeypatch.delenv(SWITCH, raising=False)
    if raw is not None:
        monkeypatch.setenv(SWITCH, raw)
    assert ft.staged_keep_on() is on
    assert SWITCH in sw.NAMES
