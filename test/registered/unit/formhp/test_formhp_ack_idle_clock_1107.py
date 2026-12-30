# SPDX-License-Identifier: Apache-2.0
"""formhp-hotack-1107: the non-blocking table-ack deadline counts ROUNDS, not idle time.

230v5m 07.11.: record 501 went out, then no request; the first round after the pause raised
FormhpControlError at layer 0 before any peer could ack (a peer acks at its round start) -- the host died (also)."""

import pytest

from flliper.srt.layers.moe import formhp_control as ctl



class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _ctl(monkeypatch, clock, acked):
    cls = next(v for v in vars(ctl).values() if isinstance(v, type) and hasattr(v, "verify") and hasattr(v, "_ack_clock_s"))
    c = cls.__new__(cls)
    c.n_sent = 501
    c.expected_fp = b"\0" * 8
    c.last_kind = ctl.KIND_COMMIT
    c.t_sent = clock()
    c._acked_prompt = lambda: acked[0]
    monkeypatch.setattr(ctl.time, "monotonic", clock)
    return c


def test_idle_after_send_does_not_count(monkeypatch):
    clock, acked = _Clock(), [False]
    c = _ctl(monkeypatch, clock, acked)
    clock.t += 150.0  # idle pause, no round, no check
    assert c.verify(deadline_s=10.0, block=False) is False  # first round after the pause: clock restarts, no raise
    for _ in range(50):  # rounds 20 ms apart: 1 s of rounds
        clock.t += 0.02
        assert c.verify(deadline_s=10.0, block=False) is False
    assert c._ack_idle_rearms == 1


def test_idle_between_rounds_does_not_count(monkeypatch):
    clock, acked = _Clock(), [False]
    c = _ctl(monkeypatch, clock, acked)
    clock.t += 0.02
    assert c.verify(deadline_s=10.0, block=False) is False
    clock.t += 300.0
    assert c.verify(deadline_s=10.0, block=False) is False


def test_dead_peer_still_raises_under_running_rounds(monkeypatch):
    clock, acked = _Clock(), [False]
    c = _ctl(monkeypatch, clock, acked)
    with pytest.raises(ctl.FormhpControlError, match="s of rounds after it was sent"):
        for _ in range(2000):  # 0.5 s per round, never acked -> > 10 s of rounds
            clock.t += 0.5
            c.verify(deadline_s=10.0, block=False)


def test_prepare_never_raises(monkeypatch):
    clock, acked = _Clock(), [False]
    c = _ctl(monkeypatch, clock, acked)
    c.last_kind = ctl.KIND_PREPARE
    for _ in range(100):
        clock.t += 0.5
        assert c.verify(deadline_s=10.0, block=False) is False
