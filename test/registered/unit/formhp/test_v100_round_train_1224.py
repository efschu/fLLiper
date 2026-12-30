"""v100-1224 (FORMHP-ROUNDTRAIN): each decode round's own time on the card beside the experts that were sent on their way. Real classes: the decode clock (DecodeHostSplit with its device marks), the exchange's
batch of copies (_P2PBatch). Every docstring names its MUTANT."""
from __future__ import annotations

import logging
import os
import re
import sys
import types

import numpy as np
import pytest

from flliper.srt import formhp_round_train as rt
from flliper.srt.layers.moe import formhp_bufswap_exec as bx
from flliper.srt.layers.moe import formhp_swap_engine as se
from flliper.srt.managers.scheduler_components import decode_host_split as dhs
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "managers"))


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    t = rt.RoundTrain()
    for m in (rt, dhs, bx):
        monkeypatch.setattr(m, "TRAIN", t)
    return t


def _parse(line):
    ms = re.search(r" ms=([\d.,-]+) sent=", line)[1].split(",")
    a, b = map(int, re.search(r"rounds=(\d+)\.\.(\d+)", line).groups())
    return a, b, [None if x == "-" else float(x) for x in ms], re.search(r"sent=(\S+)", line)[1]


def _exchange(n, seats=(0, 1)):
    """The exchange hands its copies to the engine: n experts down to every seat and n up."""
    lanes = types.SimpleNamespace(cross_async=lambda seat, its, blocks, down: 1)
    p = bx._P2PBatch(lanes, {})
    for s in seats:
        for down in (True, False):
            p.put(s, down, np.zeros((n, 5), np.int64))
    assert p.flush()


def test_the_line_shows_the_round_an_exchange_made_long(_fresh, caplog):
    """64 rounds of 8 ms with the device marks of the Nano's rounds, one exchange handed over while round 130 is launched, round 131 twice as long. MUTANT: the copies carry no round; the times are those of the
    host; the line comes every round."""
    import test_decode_host_split_h58 as h58

    caplog.set_level(logging.INFO, logger=rt.logger.name)
    dev = h58._Dev()
    probe = dhs.DeviceGapProbe(backend=h58._Backend(dev))
    split = dhs.DecodeHostSplit(rank=0, period=64, counters=dhs.SplitCounters(), h49=h58.HostCostCounters(), probe=probe)
    for r in range(100, 170):
        split.on_round_open(round_id=r, mono=float(r))
        for point, dt in ((dhs.MARK_DRAFT_BEGIN, 0.0), (dhs.MARK_DRAFT_END, 0.5), (dhs.MARK_VERIFY_LAUNCH, 0.0), (dhs.MARK_VERIFY_END, 15.0 if r == 131 else 7.0), (dhs.MARK_DEXT_BEGIN, 0.0), (dhs.MARK_DEXT_END, 0.5)):
            dev.at += dt
            probe.mark(point)
        dev.now = dev.at + 1e-6
        if r == 130:
            _exchange(23)
    lines = [m for m in caplog.messages if m.startswith(rt.MARK)]
    assert len(lines) == 1
    a, b, ms, sent = _parse(lines[0])
    assert (a, b) == (100, 163) and ms[31] == pytest.approx(16.0) and ms[30] == ms[32] == pytest.approx(8.0) and "mid=8.00" in lines[0] and "over=2%" in lines[0]
    assert sent == "130:0^23,130:0v23,130:1^23,130:1v23"


def test_the_rounds_of_the_cxx_run_give_the_same_line(_fresh, caplog):
    """The Qwen's rounds come from the engine, by its own period; a run's first round has none. MUTANT: a round without a time counts as zero."""
    caplog.set_level(logging.INFO, logger=rt.logger.name)
    split = dhs.DecodeHostSplit(rank=0, period=1, counters=dhs.SplitCounters(), probe=types.SimpleNamespace(harvest=lambda: [], begin=lambda r: None))
    for r in range(64):
        if r == 20:
            _exchange(5, seats=(1,))
        split.run_round(round_id=7000 + r, period_ms=None if r in (0, 40) else 14.0, host_ms=0.2, spin_ms=13.0)
    a, b, ms, sent = _parse(next(m for m in caplog.messages if m.startswith(rt.MARK)))
    assert (a, b) == (7000, 7063) and ms[0] is ms[40] is None and ms[1] == 14.0 and sent == "7019:1^5,7019:1v5"
    assert not _fresh.ms and not _fresh.sent                                                  # the next line begins anew


def test_a_refused_copy_is_none_and_the_list_does_not_grow(_fresh, monkeypatch):
    """MUTANT: a job the engine did not take is listed; without rounds the list grows for ever."""
    monkeypatch.setattr(se, "async_wait", lambda h: None)
    monkeypatch.setattr(se, "async_release", lambda h: None)
    p = bx._P2PBatch(types.SimpleNamespace(cross_async=lambda *a, **k: None), {})
    p.put(0, True, np.zeros((3, 5), np.int64))
    assert not p.flush() and not _fresh.sent
    for _ in range(10000):
        _fresh.copies(0, True, 1)
    assert len(_fresh.sent) <= 4096
