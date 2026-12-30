"""The disarm path of the abort gate names a variable that does not exist.

fnFL2w30, group D, TP0 -- the first boot that ever got this far:

    File ".../barlink_abort_gate.py", line 468, in poll_status_words
        _disarm = getattr(t, "_abort_poll_disarm", None)
    NameError: name 't' is not defined
    Fatal Python error: Segmentation fault

The loop is named `for transport in registered()`; at this one
spot stands `t`. The block is the fix against exactly this class --
its comment calls it "fault-amplifier ... three sites, one fault, and
two of them innocent" and describes a boot that "in the driver a
moment later with a segfault" died. The fix reproduced the same shape
it was meant to prevent: the NameError in the error path
prevented the disarm, the next poll poisoned the context, and TP0
died in the segfault instead of the exception.

The path is only reachable when a poll REALLY fails -- that's why
no test and no boot has ever entered it.
"""

import pytest

from flliper.srt.distributed.device_communicators import barlink_abort_gate as gate


class _BrokenTransport:
    """Its poll throws -- exactly the case for which the disarm is built."""

    def __init__(self):
        self.disarmed_mit = None

    def poll_status_word(self):
        raise RuntimeError("the status row is not mapped")

    def _abort_poll_disarm(self, reason):
        self.disarmed_mit = reason


def test_failed_poll_disarms_its_transport(monkeypatch):
    """THE CASE THAT KILLED TP0 IN w30."""
    t = _BrokenTransport()
    # `poll_status_words` rises out BEFORE the loop when `_transports` is empty
    # and then reads the list over `registered()`; both must be set,
    # otherwise the test checks nothing (first run: red for the wrong reason).
    monkeypatch.setattr(gate, "_transports", [t])
    monkeypatch.setattr(gate, "registered", lambda: [t])
    monkeypatch.setattr(gate, "abort_check_enabled", lambda: True)
    monkeypatch.setattr(gate, "polling_paused", lambda: False)
    gate.poll_status_words()          # may NOT throw NameError
    assert t.disarmed_mit is not None, "the transport was not shut down"
    assert "poll" in t.disarmed_mit.lower()


def test_without_disarm_method_no_crash(monkeypatch):
    """A transport without the method is permissible -- getattr(..., None)."""
    class _Without:
        def poll_status_word(self):
            raise RuntimeError("kaputt")
    o = _Without()
    monkeypatch.setattr(gate, "_transports", [o])
    monkeypatch.setattr(gate, "registered", lambda: [o])
    monkeypatch.setattr(gate, "abort_check_enabled", lambda: True)
    monkeypatch.setattr(gate, "polling_paused", lambda: False)
    gate.poll_status_words()


def test_healthy_transport_is_not_disarmed(monkeypatch):
    class _Heil:
        def __init__(self): self.disarmed_mit = None
        def poll_status_word(self): return 0
        def _abort_poll_disarm(self, reason): self.disarmed_mit = reason
    h = _Heil()
    monkeypatch.setattr(gate, "_transports", [h])
    monkeypatch.setattr(gate, "registered", lambda: [h])
    monkeypatch.setattr(gate, "abort_check_enabled", lambda: True)
    monkeypatch.setattr(gate, "polling_paused", lambda: False)
    gate.poll_status_words()
    assert h.disarmed_mit is None


class _CountingTransport:
    """Counts whether it was polled at all."""

    def __init__(self):
        self.polls = 0
        self.disarmed_mit = None

    def poll_status_word(self):
        self.polls += 1
        return False

    def _abort_poll_disarm(self, reason):
        self.disarmed_mit = reason


def test_failed_poll_ends_the_whole_round(monkeypatch):
    """(fnFL2w32/w33): the SECOND poll tore down the process.

    Measured: the poll failed twice in the same round -- once per
    registered transport --, after that TP0 died silently (no traceback, no
    signal). The cause was a cu_mem_create OOM that left the control-word
    mapping unusable; its signatures are in no poison list,
    so the loop kept running on a damaged context.
    """
    kaputt = _BrokenTransport()
    after_state = _CountingTransport()
    monkeypatch.setattr(gate, "_transports", [kaputt, after_state])
    monkeypatch.setattr(gate, "registered", lambda: [kaputt, after_state])
    monkeypatch.setattr(gate, "abort_check_enabled", lambda: True)
    monkeypatch.setattr(gate, "polling_paused", lambda: False)
    gate.poll_status_words()
    assert kaputt.disarmed_mit is not None, "the thrower was not shut down"
    assert after_state.polls == 0, (
        "after a failed poll, another device was read -- "
        "exactly the second access that killed TP0 in w32/w33"
    )


def test_metal_signature_is_not_poison_but_aborts(monkeypatch):
    """The crosscheck against the marker list: the text deceives, the behavior does not.

    `unknown parameter type` is NOT a poison marker (and should not become one --
    the list would again miss the next signature). The abort must
    therefore not hinge on the text.
    """
    class _Metall(_BrokenTransport):
        def poll_status_word(self):
            raise RuntimeError("unknown parameter type")

    kaputt = _Metall()
    after_state = _CountingTransport()
    assert not gate.is_poison_error(RuntimeError("unknown parameter type")), (
        "if this signature WERE Gift, this test would not check the #100 path"
    )
    monkeypatch.setattr(gate, "_transports", [kaputt, after_state])
    monkeypatch.setattr(gate, "registered", lambda: [kaputt, after_state])
    monkeypatch.setattr(gate, "abort_check_enabled", lambda: True)
    monkeypatch.setattr(gate, "polling_paused", lambda: False)
    gate.poll_status_words()
    assert after_state.polls == 0


def test_without_error_all_transports_still_polled(monkeypatch):
    """So that the `break` does not cut off the normal case (otherwise nothing is checked)."""
    a = _CountingTransport()
    b = _CountingTransport()
    monkeypatch.setattr(gate, "_transports", [a, b])
    monkeypatch.setattr(gate, "registered", lambda: [a, b])
    monkeypatch.setattr(gate, "abort_check_enabled", lambda: True)
    monkeypatch.setattr(gate, "polling_paused", lambda: False)
    gate.poll_status_words()
    assert (a.polls, b.polls) == (1, 1), "the Disarm-break applies in the normal case"
