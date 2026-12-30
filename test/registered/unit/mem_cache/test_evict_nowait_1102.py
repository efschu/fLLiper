"""formhp-evictnowait-1102 (230ak, py-spy stall_220727: 6 s in synchronize <- writing_check <- _s108_drain_own <-
_evict_device_leaf): a device leaf whose own L2 write has not landed is held in pass 1 of the peel instead of waited for; pass 2 keeps
the blocking drain. Form B host (world of one) only."""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_detach as fd  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components import ComponentType  # noqa: E402
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as URC  # noqa: E402
from flliper.srt.pdflip import ud_last as udl  # noqa: E402
from flliper.srt.mem_cache.unified_radix_cache import _OngoingWriteThrough  # noqa: E402


class _Ev:
    def __init__(self, done):
        self.done = done
        self.waited = 0

    def query(self):
        return self.done

    def synchronize(self):
        self.waited += 1


def _tree(done, hold_open=True):
    ev = _Ev(done)
    node_ = types.SimpleNamespace(id=7)
    # the eviction's write is write_backup(write_back=True): tracked WITHOUT a lock (P0B-F4 B1: the hold takes the lock itself)
    t = types.SimpleNamespace(ongoing_write_through={7: _OngoingWriteThrough(node_, None, [node_])},
                              cache_controller=types.SimpleNamespace(ack_write_queue=[(None, ev, [7])]), locks=[],
                              inc_lock_ref=lambda n: (t.locks.append(n.id), types.SimpleNamespace(to_dec_params=lambda: ("lp", n.id)))[1])
    setattr(t, udl.HOLD_ATTR, [] if hold_open else None)
    cd = [types.SimpleNamespace(value=None, host_value=None) for _ in range(int(ComponentType.FULL) + 2)]
    cd[int(ComponentType.FULL)].value = torch.arange(64)
    node = types.SimpleNamespace(id=7, component_data=cd)
    return t, node, ev


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    fe.reset_for_tests()
    monkeypatch.delenv("FLLIPER_FORMHP_EVICT_NOWAIT", raising=False)
    monkeypatch.setattr(fd, "host_is_detached", lambda: True)
    yield
    fe.reset_for_tests()


def test_a_leaf_whose_write_is_running_is_held_in_pass_1_without_a_wait():
    t, node, ev = _tree(done=False)
    assert URC._evict_nowait_hold(t, node) is True
    assert getattr(t, udl.HOLD_ATTR) == [node] and ev.waited == 0
    assert t.locks == [7] and t.ongoing_write_through[7].lock_params == ("lp", 7), "P0B-F4 B1: held under a real lock, released by the ack"


def test_a_landed_write_takes_the_old_path():
    t, node, ev = _tree(done=True)
    assert URC._evict_nowait_hold(t, node) is False and getattr(t, udl.HOLD_ATTR) == []


def test_pass_2_and_form_a_and_the_switch_keep_the_blocking_drain(monkeypatch):
    t, node, _ = _tree(done=False, hold_open=False)  # pass 2: take() closed the hold list
    assert URC._evict_nowait_hold(t, node) is False
    t, node, _ = _tree(done=False)
    monkeypatch.setattr(fd, "host_is_detached", lambda: False)  # a Form A group: no rank-local hold
    assert URC._evict_nowait_hold(t, node) is False
    monkeypatch.setattr(fd, "host_is_detached", lambda: True)
    monkeypatch.setenv("FLLIPER_FORMHP_EVICT_NOWAIT", "0")
    assert URC._evict_nowait_hold(t, node) is False and getattr(t, udl.HOLD_ATTR) == []


def test_a_node_without_its_own_write_in_flight_is_not_held():
    t, node, _ = _tree(done=False)
    t.ongoing_write_through = {}
    assert URC._s108_own_pending(t, 7) is False and URC._evict_nowait_hold(t, node) is False
