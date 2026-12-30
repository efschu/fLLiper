"""formhp-acknoblock-1027: the table-ack check after the verify launch does not wait.

(1) verify(block=False) with a COMMIT whose acks are out returns False at once (no spin).
(2) the same check raises FormhpControlError once the record is older than deadline_s (the old blocking deadline).
(3) acks in, fingerprints not compared yet: the next send compares them first -- a divergent peer is still named.
(4) the cascade wiring passes block=False.
"""
from __future__ import annotations

import os
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402


class _Ex:
    """A host exchange stand-in: a CPU window, two peers, acks written by the test."""

    def __init__(self):
        self.is_host = True
        self.exchange_mode = "put"
        self.rank = 0
        self._counter_base = 7
        self.geometry = types.SimpleNamespace(required_host_window_bytes=0, required_peer_window_bytes=0,
                                              peers=(1, 2), window_bytes=1 << 16)
        self.window = torch.zeros(1 << 16, dtype=torch.uint8)
        self.puts = 0
        self.spins = 0

    def _read_u32(self, off):
        return int(self.window[off:off + 4].view(torch.uint32).item())

    def _put_payload(self, dst, payload, off):
        self.puts += 1

    def _write_flag(self, dst, off, value):
        pass

    def _spin(self, ready, **kw):
        self.spins += 1
        if not ready():
            raise fc.FormhpPeerDeadline(1, "table-ack", "test", 0.0)


def _ack(ex, ctl, seat, fp):
    off = ctl.layout.ack_flag(seat)
    ex.window[off:off + 4] = torch.tensor([ctl.want], dtype=torch.uint32).view(torch.uint8)
    o = ctl.layout.ack_fp(seat)
    ex.window[o:o + 8] = torch.from_numpy(np.frombuffer(fp, np.uint8).copy())


def _cells():
    return np.zeros((1, fc.CELL_WORDS), np.int32)


def test_nonblocking_check_returns_at_once_while_acks_are_out():
    ex = _Ex()
    ctl = fc.HostControl(ex)
    ctl.send(_cells(), b"\x01" * 8)
    t0 = time.perf_counter()
    assert ctl.verify(block=False, deadline_s=10.0) is False
    assert time.perf_counter() - t0 < 0.05 and ex.spins == 0
    assert ctl.expected_fp is not None, "an unchecked record keeps its fingerprint for the next check"


def test_nonblocking_check_raises_after_the_deadline(monkeypatch):
    ex = _Ex()
    ctl = fc.HostControl(ex)
    ctl.send(_cells(), b"\x01" * 8)
    ctl.t_sent -= 11.0
    # formhp-hotack-1107: the deadline counts ROUNDS -- 11 s of rounds ran (the last check one round ago), never acked
    import time as _t
    ctl._ack_clock_t0 = ctl.t_sent
    ctl._ack_last_check = _t.monotonic() - 0.02
    with pytest.raises(fc.FormhpControlError, match="not acked"):
        ctl.verify(block=False, deadline_s=10.0)


def test_acks_in_then_check_compares_fingerprints():
    ex = _Ex()
    ctl = fc.HostControl(ex)
    fp = b"\x02" * 8
    ctl.send(_cells(), fp)
    for seat in range(2):
        _ack(ex, ctl, seat, fp)
    assert ctl.verify(block=False) is True and ctl.expected_fp is None


def test_next_send_compares_an_unchecked_record_first():
    ex = _Ex()
    ctl = fc.HostControl(ex)
    ctl.send(_cells(), b"\x03" * 8)
    _ack(ex, ctl, 0, b"\x03" * 8)
    _ack(ex, ctl, 1, b"\x09" * 8)  # seat 1 diverged; nobody called verify after its ack
    with pytest.raises(fc.FormhpTierMapDivergence):
        ctl.send(_cells(), b"\x04" * 8)


def test_cascade_wiring_checks_without_blocking():
    import inspect

    from flliper.srt import formhp_construct as c

    src = inspect.getsource(c._wire_cascade)
    assert "rt.after_layer0 = lambda: control.verify(deadline_s=deadline_s, block=False)" in src
