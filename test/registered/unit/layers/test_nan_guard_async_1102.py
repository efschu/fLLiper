"""formhp-nanguard-async-1102: the NaN guard's CUDA check is read lagged (no per-layer host<->device sync).

CPU-only: the device path is driven through fake events / host slots; the synchronous CPU path is the old one.
"""
import collections

import torch

from flliper.srt.layers import nan_guard as G


class _Ev:
    def __init__(self, done=True):
        self.done = done
        self.synced = 0

    def query(self):
        return self.done

    def synchronize(self):
        self.synced += 1
        self.done = True


def _entry(ev, finite, tag="mlp_out", layer=7):
    slot = torch.tensor([bool(finite)])
    return (ev, slot, tag, layer, 100, "EXTEND", 64, 262912)


def test_cpu_tensor_keeps_the_synchronous_check(monkeypatch):
    G._reset_for_tests(True)
    t = torch.tensor([1.0, float("nan")])
    assert G.check("mlp_out", t, 3) is False
    assert G.hits() == {("mlp_out", 3): 1}
    assert G.check("mlp_out", torch.ones(4), 3) is True
    assert not G._ASYNC["q"]


def test_guard_off_is_free():
    G._reset_for_tests(False)
    assert G.check("mlp_out", torch.tensor([float("nan")]), 1) is True
    assert G.hits() == {}


def test_a_lagged_hit_is_logged_and_arms_synchronous_checks(caplog):
    G._reset_for_tests(True)
    G._ASYNC["q"] = collections.deque([_entry(_Ev(True), True, layer=5), _entry(_Ev(True), False, layer=6)])
    with caplog.at_level("ERROR"):
        G._drain()
    assert not G._ASYNC["q"]
    assert G.hits() == {("mlp_out", 6): 1}
    assert G._ASYNC["sync_left"] == G.SYNC_AFTER_HIT and G._ASYNC["lagged_hits"] == 1
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "FIRST non-finite mlp_out at layer 6" in msg and "read lagged" in msg and "context depth=262912" in msg


def test_an_unfinished_event_does_not_block_and_keeps_order():
    G._reset_for_tests(True)
    first = _Ev(False)
    G._ASYNC["q"] = collections.deque([_entry(first, False, layer=1), _entry(_Ev(True), False, layer=2)])
    G._drain()
    assert len(G._ASYNC["q"]) == 2 and first.synced == 0 and G.hits() == {}   # nothing read past the unfinished head
    G._drain(block_oldest=True)
    assert first.synced == 1 and not G._ASYNC["q"]
    assert set(G.hits()) == {("mlp_out", 1), ("mlp_out", 2)}


def test_async_switch_reads_the_env(monkeypatch):
    G._reset_for_tests(True)
    monkeypatch.setenv("FLLIPER_NAN_GUARD_ASYNC", "0")
    assert G.nan_guard_async_on() is False
    G._reset_for_tests(True)
    monkeypatch.delenv("FLLIPER_NAN_GUARD_ASYNC", raising=False)
    assert G.nan_guard_async_on() is True


def test_sync_window_after_a_hit_counts_down_for_cuda_tensors(monkeypatch):
    """A 'CUDA' tensor (faked) inside the window after a hit takes the synchronous check and returns its verdict.
    formhp-nanguard-flag-1105: this drives the ASYNC Altpfad, so the flag path is switched off here."""
    G._reset_for_tests(True)
    monkeypatch.setenv("FLLIPER_NAN_GUARD_FLAG", "0")
    assert G.nan_guard_flag_on() is False
    G._ASYNC["sync_left"] = 2

    class _T:
        is_cuda = True

        def __init__(self, ok):
            self._t = torch.tensor([1.0 if ok else float("nan")])

        def numel(self):
            return 1

        def dim(self):
            return 1

        @property
        def shape(self):
            return self._t.shape

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    _orig = torch.isfinite
    monkeypatch.setattr(G.torch, "isfinite", lambda x: _orig(x._t if isinstance(x, _T) else x))
    assert G.check("mlp_out", _T(False), 9) is False          # synchronous: the discriminator would run
    assert G._ASYNC["sync_left"] == 1
    assert G.check("mlp_out", _T(True), 9) is True
    assert G._ASYNC["sync_left"] == 0
    called = []
    monkeypatch.setattr(G, "_check_async", lambda *a: called.append(a) or True)
    assert G.check("mlp_out", _T(False), 9) is True           # window spent: back to the lagged check
    assert called


def test_context_depth_host_never_reads_a_device_tensor():
    class _FB:
        seq_lens_cpu = torch.tensor([10, 300])
    assert G._context_depth_host(_FB()) == 300
    class _FB2:
        seq_lens_cpu = None
    assert G._context_depth_host(_FB2()) == -1
