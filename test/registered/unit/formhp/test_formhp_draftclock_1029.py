# SPDX-License-Identifier: Apache-2.0
"""formhp-draftclock-1029: FORMHP-DSTEP draft_gpu_ms -- the draft forward's card time by a CUDA event pair. CPU only (fake events).

formb178d: the decode round is card-bound (verify span 91 % / 88 % of the round at bs6 / bs1); the draft's own card time was only
bounded from above (round - span <= 3.25 / 1.98 ms). Pinned: a pair is recorded around the draft forward + selection and read
WITHOUT a sync once the card passed it (query), oldest first, into ``draft_gpu_ms=med/max draft_gpu_n=``; nothing while a stream
captures, without CUDA, or with FLLIPER_DFLASH_DRAFT_GPU_CLOCK=0; a full ring drops (counted) instead of growing; no tensor op.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from flliper.srt import formhp_dstep as ds
from flliper.srt.speculative import dflash_draft_clock as dc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _Card:
    """A fake device timeline: an event is 'passed' once the card time reached its record time."""

    def __init__(self):
        self.now = 0.0
        self.passed = 0.0


class _Ev:
    def __init__(self, card):
        self.card, self.t = card, None
        self.queries = 0

    def record(self):
        self.t = self.card.now

    def query(self):
        self.queries += 1
        return self.t is not None and self.t <= self.card.passed

    def elapsed_time(self, other):
        return other.t - self.t


@pytest.fixture
def card(monkeypatch):
    monkeypatch.delenv("FLLIPER_DFLASH_DRAFT_GPU_CLOCK", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return _Card()


def _clock(card, got):
    return dc.DraftGpuClock(got.append, event_factory=lambda: _Ev(card))


def test_pairs_are_read_without_a_sync_once_the_card_passed_them(card):
    got = []
    clk = _clock(card, got)
    for i in range(3):  # three rounds: draft 1.5 ms of card time each, the card lags two rounds behind the host
        card.now = 10.0 * i
        clk.start()
        card.now += 1.5
        clk.stop()
    assert got == [] and len(clk._flight) == 3  # nothing passed yet: nothing read, nothing waited for
    card.passed = 12.0  # the card has run the first two drafts
    clk.poll()
    assert got == [1.5, 1.5] and len(clk._flight) == 1
    card.passed = 99.0
    card.now = 40.0
    clk.start()  # the next round reads the rest first
    assert got == [1.5, 1.5, 1.5] and len(clk._free) == 2  # pairs are reused, not reallocated


def test_off_while_capturing_without_cuda_or_by_switch(card, monkeypatch):
    got = []
    clk = _clock(card, got)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    clk.start(); clk.stop()
    assert not clk._flight
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    clk.start(); clk.stop()
    assert not clk._flight
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("FLLIPER_DFLASH_DRAFT_GPU_CLOCK", "0")
    assert not dc.clock_on()
    clk.start(); clk.stop()
    assert not clk._flight and got == []


def test_a_full_ring_drops_instead_of_growing(card):
    clk = _clock(card, [])
    card.now = 1.0  # recorded after the card's position: never passed
    for _ in range(dc._RING + 3):  # the card never passes anything
        clk.start(); clk.stop()
    assert len(clk._flight) == dc._RING and clk.dropped == 3


def test_the_clock_runs_no_tensor_op(card):
    class _Ops(TorchDispatchMode):
        n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            _Ops.n += 1
            return func(*args, **(kwargs or {}))

    clk = _clock(card, [])
    with _Ops():
        for _ in range(4):
            clk.start(); card.now += 1.0; clk.stop(); card.passed = card.now
    assert _Ops.n == 0


def test_dstep_line_carries_draft_gpu_ms():
    lines = []
    d = ds.FormhpDStep(every=2, emit=lines.append, cpu_clock=None)
    for ms in (1.0, 3.0, 2.0):
        d.begin(rows=8)
        d.value("draft_gpu", ms)
        d.mark("d_wait")
        d.end()
    assert lines and "draft_gpu_ms=" in lines[0] and "draft_gpu_n=" in lines[0]
    assert not d._vals["draft_gpu"] or len(d._vals["draft_gpu"]) <= 1  # the window restarts after the line


def test_module_value_is_a_no_op_without_dstep(monkeypatch):
    monkeypatch.setattr(ds, "_ACTIVE", None)
    ds.value("draft_gpu", 1.0)  # no error, nothing to write to
    inst = ds.FormhpDStep(every=0, emit=lambda s: None, cpu_clock=None)
    monkeypatch.setattr(ds, "_ACTIVE", inst)
    ds.value("draft_gpu", 2.5)
    assert inst._vals["draft_gpu"] == [2.5]


def test_value_lands_inside_the_chain_suspension(monkeypatch):
    """The chained draft (x_chain) runs under ds.suspended(): marks drop, the draft's card time still reaches the line, and
    suspended() stays a context manager (value() sits right above it in the module)."""
    inst = ds.FormhpDStep(every=0, emit=lambda s: None, cpu_clock=None)
    monkeypatch.setattr(ds, "_ACTIVE", inst)
    with ds.suspended():
        assert ds._SUSPENDED == 1
        ds.value("draft_gpu", 1.25)
    assert ds._SUSPENDED == 0
    assert inst._vals["draft_gpu"] == [1.25]
