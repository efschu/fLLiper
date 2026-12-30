# SPDX-License-Identifier: Apache-2.0
"""WDSPIN-1023: the abort-word watchdog must not SPIN a host core.

Metal (NF rc36p D, boot ..._cebd0da264_1023_201915, 23.10.): the TP0
"barlink-peer-watchdog" thread had burnt 1037 s CPU in ~37 min (host per-TID
utime), 13 of 25 py-spy samples inside ``torch.cuda.Stream.synchronize`` --
``cudaStreamSynchronize`` under ``cudaDeviceScheduleAuto`` spins until the
4-byte D2H retires. TP2's watchdog: 127 s, 0 of 14 samples there. The fix waits
on a ``blocking=True`` event recorded on the SAME private stream after the copy.

Danger direction pinned here: a regression back to ``stream.synchronize()``
(the spin) on either transport fails these tests; so does an event recorded on
any stream other than the poll's own (that would wait for the model).
Hermetic: no GPU; methods run unbound against stubs, as in the tests.
"""

from __future__ import annotations

import contextlib
import types

import pytest
import torch

from flliper.srt.distributed.device_communicators import barlink_abort_gate as gate
from flliper.srt.distributed.device_communicators.barlink_bar1 import BarlinkBar1Transport
from flliper.srt.distributed.device_communicators.barlink_device import (
    BarlinkDeviceTransport,
)


class _Stream:
    def __init__(self):
        self.synchronized = 0

    def synchronize(self) -> None:  # the spin: must not be reached with an event
        self.synchronized += 1


class _Event:
    def __init__(self):
        self.recorded_on = []
        self.synchronized = 0

    def record(self, stream=None) -> None:
        self.recorded_on.append(stream)

    def synchronize(self) -> None:
        self.synchronized += 1


@pytest.fixture()
def _no_cuda_stream(monkeypatch):
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext(), raising=False)


# --------------------------------------------------------------------------- helper


class TestWaitPollCopy:
    def test_event_wait_never_touches_the_spinning_stream_sync(self):
        s, e = _Stream(), _Event()
        gate.wait_poll_copy(s, e)
        assert s.synchronized == 0
        assert e.recorded_on == [s]  # recorded on the poll's OWN stream
        assert e.synchronized == 1

    def test_no_event_keeps_the_previous_wait(self):
        s = _Stream()
        gate.wait_poll_copy(s, None)
        assert s.synchronized == 1

    def test_event_is_built_blocking(self, monkeypatch):
        seen = {}

        class _E:
            def __init__(self, **kw):
                seen.update(kw)

        monkeypatch.setattr(torch.cuda, "Event", _E)
        monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
        assert isinstance(gate.make_poll_wait_event(0), _E)
        assert seen.get("blocking") is True

    def test_event_build_failure_degrades_to_none(self, monkeypatch):
        def _boom(**kw):
            raise RuntimeError("no CUDA")

        monkeypatch.setattr(torch.cuda, "Event", _boom)
        assert gate.make_poll_wait_event(None) is None


# --------------------------------------------------------------------------- BAR1 transport


def _bar1_stub(**kw):
    base = dict(
        _abort_poll_active=True,
        _abort_code_seen=0,
        _ctl_dev=torch.zeros(2, dtype=torch.int32),
        _abort_poll_dst=torch.zeros(1, dtype=torch.int32),
        _abort_poll_stream=_Stream(),
        _abort_poll_event=_Event(),
        _round_dev=None,
        _round_mirror=None,
        group="g",
    )
    base.update(kw)
    s = types.SimpleNamespace(**base)
    s._abort_poll_arg_refusal = lambda: None
    s._abort_poll_disarm = lambda why: setattr(s, "_abort_poll_active", False)
    return s


class TestBar1PollDoesNotSpin:
    def test_clean_word_waits_on_the_event(self, _no_cuda_stream, monkeypatch):
        monkeypatch.setattr(gate, "gate_disarmed", lambda: None)
        s = _bar1_stub()
        assert BarlinkBar1Transport.poll_status_word(s) is False
        assert s._abort_poll_stream.synchronized == 0
        assert s._abort_poll_event.synchronized == 1
        assert s._abort_poll_event.recorded_on == [s._abort_poll_stream]

    def test_trip_still_seen_and_sticky(self, _no_cuda_stream, monkeypatch):
        monkeypatch.setattr(gate, "gate_disarmed", lambda: None)
        s = _bar1_stub(_ctl_dev=torch.tensor([3, 0], dtype=torch.int32))
        assert BarlinkBar1Transport.poll_status_word(s) is True
        assert s._abort_code_seen == 3
        waits = s._abort_poll_event.synchronized
        s._ctl_dev = torch.zeros(2, dtype=torch.int32)
        assert BarlinkBar1Transport.poll_status_word(s) is True
        assert s._abort_poll_event.synchronized == waits  # no further read

    def test_without_event_the_old_wait_remains(self, _no_cuda_stream, monkeypatch):
        monkeypatch.setattr(gate, "gate_disarmed", lambda: None)
        s = _bar1_stub(_abort_poll_event=None)
        assert BarlinkBar1Transport.poll_status_word(s) is False
        assert s._abort_poll_stream.synchronized == 1


# --------------------------------------------------------------------------- device transport


def _dev_stub(**kw):
    base = dict(
        _abort_poll_active=True,
        _abort_code_seen=0,
        _seq_dev=torch.zeros(2, dtype=torch.int64),
        _abort_poll_dst=torch.zeros(1, dtype=torch.int64),
        _abort_poll_stream=_Stream(),
        _abort_poll_event=_Event(),
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


class TestDevicePollDoesNotSpin:
    def test_clean_word_waits_on_the_event(self, _no_cuda_stream):
        s = _dev_stub()
        assert BarlinkDeviceTransport.poll_status_word(s) is False
        assert s._abort_poll_stream.synchronized == 0
        assert s._abort_poll_event.synchronized == 1
        assert s._abort_poll_event.recorded_on == [s._abort_poll_stream]

    def test_trip_is_seen(self, _no_cuda_stream):
        s = _dev_stub(_seq_dev=torch.tensor([0, 7], dtype=torch.int64))
        assert BarlinkDeviceTransport.poll_status_word(s) is True
        assert s._abort_code_seen == 7

    def test_without_event_the_old_wait_remains(self, _no_cuda_stream):
        s = _dev_stub(_abort_poll_event=None)
        assert BarlinkDeviceTransport.poll_status_word(s) is False
        assert s._abort_poll_stream.synchronized == 1


# --------------------------------------------------------------------------- arm wiring


class TestArmBuildsTheEvent:
    """Both arms must build the blocking event (a stub-only fix would not ship)."""

    def test_source_of_both_arms_calls_the_helper(self):
        import inspect

        bar1 = inspect.getsource(BarlinkBar1Transport._arm_abort_poll)
        dev = inspect.getsource(BarlinkDeviceTransport._arm_status_poll)
        for src in (bar1, dev):
            assert "make_poll_wait_event" in src
        for meth in (BarlinkBar1Transport.poll_status_word, BarlinkDeviceTransport.poll_status_word):
            src = inspect.getsource(meth)
            assert "wait_poll_copy" in src
            assert "_abort_poll_stream.synchronize()" not in src
