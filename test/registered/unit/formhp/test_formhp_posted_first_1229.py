"""What hangs on a round's end (its sampler, the drafter) is queued on the card in front of the window's own copies of its counters, and both behind the round (formhp_graph_window.after_replay)."""
import types

import pytest

from flliper.srt import formhp_graph_window as GW


class Window:
    """A runtime of which only the order of its calls counts: what nobody has defined is a call that does nothing."""

    def __init__(self, log, native):
        self.log, self.rounds_replayed, self._ticked = log, 0, None
        self.clock = types.SimpleNamespace(after_replay=lambda: log.append("clock"))
        self.stats = types.SimpleNamespace(heat_cum=False, _pending=False, snapshot_async=lambda: log.append("copies"))
        self.rt = types.SimpleNamespace(_cursor=types.SimpleNamespace(round=4, advance_round=lambda: log.append("round")), after_layer0=None, hostclock=None, replay_done_event=None, lanes=None)
        self._wl = types.SimpleNamespace(post=lambda: (log.append("copies"), True)[1], replay_event="over") if native else None

    def _record_replay_done(self):
        self.rt.replay_done_event = "over"

    def _after_launch_scan(self):
        self.log.append("scan")

    def __getattr__(self, name):
        return lambda *a, **k: None


@pytest.mark.parametrize("native", [True, False])
def test_the_sampler_does_not_wait_for_the_counters(monkeypatch, native):
    """MUTANT (behind the copies, as before): red."""
    monkeypatch.setattr(GW, "tick_beside", lambda: False)
    log = []
    w = Window(log, native)
    GW.FormhpGraphRuntime.after_replay(w, posted=lambda: log.append("posted"))
    assert log == ["clock", "round", "posted", "copies", "scan"] and w.rt.replay_done_event == "over" and w.rounds_replayed == 1
    del log[:]
    GW.FormhpGraphRuntime.after_replay(w)                            # (every other model: nothing hangs on it here)
    assert log == ["clock", "round", "copies", "scan"]
