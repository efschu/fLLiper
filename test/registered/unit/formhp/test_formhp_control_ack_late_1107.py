# SPDX-License-Identifier: Apache-2.0
"""formhp-p1cascade-1107: a table ack that runs into its deadline is NAMED right before the (single) deadline raises.

The 5-card host died on "table record N not acked by every peer 10.0 s after it was sent" -- the cause (found by the
hotfix formhp-hotack-1107): the wall clock ran through an idle pause, the first round after it raised before any peer could ack. The ONE deadline is now
the rounds clock of the hotfix (HostControl._ack_clock_s: idle never counts); this module adds only the diagnostic line (record, kind, job, seats/ranks
without ack, the host's lane gate) once, directly before that deadline raises. (An earlier soft-deadline / hard-limit pair with two switches was removed
again on the decision: a second mechanism at the same place would hide errors.) CPU only."""

from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _Ex:
    def __init__(self):
        self.is_host = True
        self.exchange_mode = "put"
        self.rank = 0
        self._counter_base = 7
        self.geometry = types.SimpleNamespace(required_host_window_bytes=0, required_peer_window_bytes=0, peers=(1, 2), window_bytes=1 << 16)
        self.window = torch.zeros(1 << 16, dtype=torch.uint8)

    def _read_u32(self, off):
        return int(self.window[off:off + 4].view(torch.uint32).item())

    def _put_payload(self, dst, payload, off):
        pass

    def _write_flag(self, dst, off, value):
        pass

    def _spin(self, ready, **kw):
        if not ready():
            raise fc.FormhpPeerDeadline(1, "table-ack", "test", 0.0)


def _ack(ex, ctl, seat, fp):
    off = ctl.layout.ack_flag(seat)
    ex.window[off:off + 4] = torch.tensor([ctl.want], dtype=torch.uint32).view(torch.uint8)
    o = ctl.layout.ack_fp(seat)
    ex.window[o:o + 8] = torch.from_numpy(np.frombuffer(fp, np.uint8).copy())


def _sent(kind=fc.KIND_COMMIT, job=44):
    ex = _Ex()
    ctl = fc.HostControl(ex)
    ctl.send(np.zeros((1, fc.CELL_WORDS), np.int32), b"\x01" * 8, kind=kind, job=job)
    return ex, ctl


@pytest.fixture(autouse=True)
def _env():
    fc.ACKED_STATS.update(late=0, late_records=0)


class _Clock:
    def __init__(self):
        self.t = 5000.0

    def __call__(self):
        return self.t


def _rounds(ctl, clk, seconds, step=0.5, **kw):
    """Layer-0 checks of running rounds, ``step`` s apart, for ``seconds`` of rounds."""
    out = None
    for _ in range(int(seconds / step)):
        clk.t += step
        out = ctl.verify(block=False, deadline_s=10.0)
    return out


def _sent(monkeypatch, kind=fc.KIND_COMMIT, job=44):
    clk = _Clock()
    monkeypatch.setattr(fc.time, "monotonic", clk)
    ex = _Ex()
    ctl = fc.HostControl(ex)
    ctl.send(np.zeros((1, fc.CELL_WORDS), np.int32), b"\x01" * 8, kind=kind, job=job)
    return ex, ctl, clk


def test_the_diagnostic_line_comes_once_right_before_the_deadline_raises(monkeypatch, caplog):
    ex, ctl, clk = _sent(monkeypatch)
    ctl.gate = lambda count="x": "lane P has a round open"
    _ack(ex, ctl, 0, b"\x01" * 8)                        # seat 0 acked, seat 1 (rank 2) did not
    with caplog.at_level(logging.ERROR):
        assert _rounds(ctl, clk, 9.0) is False             # 9 s of rounds: no line, no raise
        assert not [r for r in caplog.records if fc.ACK_LATE_MARK in r.getMessage()]
        with pytest.raises(fc.FormhpControlError, match="s of rounds after it was sent"):
            _rounds(ctl, clk, 3.0)
    line = [r.getMessage() for r in caplog.records if fc.ACK_LATE_MARK in r.getMessage()]
    assert len(line) == 1
    assert "record=1" in line[0] and "kind=COMMIT" in line[0] and "job=44" in line[0] and "[(1, 2)]" in line[0]     # record, kind, job, seat/rank
    assert "lane P has a round open" in line[0]                                                                       # the stage
    assert fc.ACKED_STATS["late_records"] == 1


def test_there_is_exactly_one_deadline_no_soft_switch_no_hard_limit():
    assert not hasattr(fc, "ack_soft_on") and not hasattr(fc, "ack_hard_x")
    import inspect

    src = inspect.getsource(fc)
    assert "FLLIPER_FORMHP_CONTROL_ACK_SOFT" not in src and "FLLIPER_FORMHP_CONTROL_ACK_HARD_X" not in src


def test_an_ack_before_the_deadline_clears_the_record_and_prints_nothing(monkeypatch, caplog):
    ex, ctl, clk = _sent(monkeypatch)
    with caplog.at_level(logging.ERROR):
        assert _rounds(ctl, clk, 5.0) is False
        _ack(ex, ctl, 0, b"\x01" * 8)
        _ack(ex, ctl, 1, b"\x01" * 8)
        assert ctl.verify(block=False, deadline_s=10.0) is True and ctl.expected_fp is None
    assert not [r for r in caplog.records if fc.ACK_LATE_MARK in r.getMessage()]


def test_a_divergent_ack_is_still_named_as_divergence(monkeypatch):
    ex, ctl, clk = _sent(monkeypatch)
    assert _rounds(ctl, clk, 2.0) is False
    _ack(ex, ctl, 0, b"\x01" * 8)
    _ack(ex, ctl, 1, b"\x02" * 8)
    with pytest.raises(fc.FormhpTierMapDivergence):
        ctl.verify(block=False, deadline_s=10.0)


def test_idle_never_counts_and_prints_nothing(monkeypatch, caplog):
    ex, ctl, clk = _sent(monkeypatch)
    clk.t += 150.0                                         # an idle pause between the send and the first round
    with caplog.at_level(logging.ERROR):
        assert ctl.verify(block=False, deadline_s=10.0) is False
    assert not [r for r in caplog.records if fc.ACK_LATE_MARK in r.getMessage()]


def test_a_prepare_is_never_fatal_and_prints_nothing(monkeypatch, caplog):
    ex, ctl, clk = _sent(monkeypatch, kind=fc.KIND_PREPARE)
    with caplog.at_level(logging.ERROR):
        assert _rounds(ctl, clk, 30.0) is False
    assert not [r for r in caplog.records if fc.ACK_LATE_MARK in r.getMessage()]
