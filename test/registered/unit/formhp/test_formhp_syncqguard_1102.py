"""formhp-syncqguard-1102 (py-spy on 230t TP0: 2 of the 8 post-verify main-thread samples in ``_q_guard_report``'s ``.tolist()``): the every-256th host read of the
selector Q-guard counters is read lagged (pinned non-blocking copy + event) instead of blocking on the stream. Pinned: the same values reach the same line, the read
waits for its event and never blocks, the Notaus keeps the old blocking read, a recording still returns early."""
from __future__ import annotations

import logging
import types

import torch

from flliper.srt.speculative import dflash_worker_v2 as dw


class _CudaLike(torch.Tensor):
    @property
    def is_cuda(self):
        return True


class _Ev:
    def __init__(self):
        self.done = False

    def record(self):
        pass

    def query(self):
        return self.done


def _worker(stats):
    w = types.SimpleNamespace(_q_guard_rounds=255, _q_guard_stats=stats, _q_guard_last=None, tp_rank=0)
    return w


def test_the_lagged_read_reaches_the_same_line_a_few_rounds_later_and_never_blocks(monkeypatch, caplog):
    vals = torch.tensor([10, 2, 0, 5], dtype=torch.int64)
    stats = vals.as_subclass(_CudaLike)
    ev = _Ev()
    real_empty = torch.empty
    monkeypatch.setattr(dw.torch, "empty", lambda *a, **k: real_empty(*a, **{kk: v for kk, v in k.items() if kk != "pin_memory"}))
    monkeypatch.setattr(dw.torch.cuda, "Event", lambda: ev)
    monkeypatch.setattr(dw, "_cxx_recording_now", lambda: False)
    w = _worker(stats)
    f = dw.DFlashWorkerV2._q_guard_report
    with caplog.at_level(logging.WARNING):
        f(w)                                                     # round 256: queued, nothing read, nothing logged
        assert w._q_guard_pend is not None and w._q_guard_last is None and not caplog.records
        f(w)                                                     # event not done: still nothing (no wait)
        assert w._q_guard_last is None
        ev.done = True
        f(w)                                                     # done: the values of the 256th round are read and logged
    assert w._q_guard_last == [10, 2, 0, 5] and w._q_guard_pend is None
    assert any("DFLASH-Q-INVALID" in r.getMessage() for r in caplog.records)


def test_the_notaus_keeps_the_blocking_read_and_a_recording_returns_early(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_QGUARD_ASYNC", "0")
    monkeypatch.setattr(dw, "_cxx_recording_now", lambda: False)
    w = _worker(torch.tensor([1, 3], dtype=torch.int64))
    dw.DFlashWorkerV2._q_guard_report(w)
    assert w._q_guard_last == [1, 3] and "_q_guard_pend" not in w.__dict__
    monkeypatch.setattr(dw, "_cxx_recording_now", lambda: True)
    w2 = _worker(torch.tensor([1, 3], dtype=torch.int64))
    dw.DFlashWorkerV2._q_guard_report(w2)
    assert w2._q_guard_rounds == 255 and w2._q_guard_last is None
