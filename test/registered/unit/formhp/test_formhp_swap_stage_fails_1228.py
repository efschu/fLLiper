# SPDX-License-Identifier: Apache-2.0
"""The old cascade (``CascadeSwapDriver``; it moves the experts where the exchange is switched off or not attached): a staging that fails in the middle. The job is dropped on it and its
rows are free, while the copies before the failure are still on the staging's own stream. The threads are the driver's own, the card is a stream that runs its copies when it is let.
CPU only."""
from __future__ import annotations

import contextlib
import os
import queue
import threading
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.attention import formhp_commit_graph as cg  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class Stream:
    """The card: what is put on it runs in order, behind :attr:`let`."""

    def __init__(self):
        self.let, self.q, self.left = threading.Event(), queue.SimpleQueue(), 0
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        self.let.wait(20)
        while True:
            self.q.get()()

    def put(self, copy):
        self.q.put(copy)

    def synchronize(self, *_a, **_k):
        through = threading.Event()
        self.q.put(through.set)
        assert through.wait(20)


@pytest.fixture
def card(monkeypatch):
    s = Stream()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda st: contextlib.nullcontext())
    monkeypatch.setattr(cg, "private_capture_stream", lambda dev: s)
    monkeypatch.setattr(SC, "_register_side_stream", lambda st: None)
    monkeypatch.setattr(SC._bs, "wait_stream", lambda st, **k: st.synchronize())
    yield s
    s.let.set()


def driver():
    d = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
    d.device, d.settings = torch.device("cuda", 0), SimpleNamespace(background=True)
    d._thread = d._up_thread = d._stream = None
    d._q, d._up_q, d._done, d._up_done = queue.Queue(), queue.Queue(), threading.Event(), threading.Event()
    d._bg_error = d._up_error = None
    d._paced = lambda units, fn, **k: [fn(u) for u in units]
    d._lane_cpu = lambda ms: None
    return d


def by_the_worker(d, unit):
    d._run_bg(unit)
    return d._done, lambda: d._bg_error


def by_the_second_worker(d, unit):
    d._run_up(unit)
    return d._up_done, lambda: d._up_error


def by_a_lane(d, unit):
    done, err = threading.Event(), []

    def run():
        try:
            d._lane_run_inner([unit], SimpleNamespace(unbounded=True, urgent=False))
        except BaseException as exc:  # noqa: BLE001 -- as the pool's future keeps it
            err.append(exc)
        done.set()

    threading.Thread(target=run, daemon=True).start()
    return done, lambda: err[0] if err else None


@pytest.mark.parametrize("way", (by_the_worker, by_the_second_worker, by_a_lane))
def test_a_row_is_free_behind_the_copies_of_a_staging_that_failed(card, way):
    row = torch.zeros(8)

    def unit():
        card.put(lambda: row.fill_(1.0))                         # the first of its copies ...
        raise torch.OutOfMemoryError("CUDA out of memory")       # ... and the second cannot be made

    done, err = way(driver(), unit)
    early = done.wait(0.5)
    if early:                                                    # the job is dropped: whoever gets the row next writes into it
        row.fill_(7.0)
    card.let.set()
    assert done.wait(10) and isinstance(err(), torch.OutOfMemoryError)
    if not early:
        row.fill_(7.0)
    card.synchronize()
    assert row.tolist() == [7.0] * 8


@pytest.mark.parametrize("way", (by_the_worker, by_the_second_worker, by_a_lane))
def test_a_staging_that_succeeds_is_waited_for_once(card, way, monkeypatch):
    n = []
    monkeypatch.setattr(SC._bs, "wait_stream", lambda st, **k: n.append(k.get("site")))
    done, err = way(driver(), lambda: None)
    assert done.wait(10) and err() is None and len(n) == 1
