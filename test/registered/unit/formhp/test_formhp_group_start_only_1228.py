"""p2p-rest-1228, the ranks' common groups 'world' and 'tp': under the detach nothing goes over them once the start is over. They are built small, say at the detach what they carried, and give their memory back."""
import types

import pytest
import torch

from flliper.srt import formhp_detach as D
from flliper.srt.distributed.device_communicators import barlink as B


class _Transport:
    """Takes everything; what it is asked to do is counted, a second close is an error."""

    def __init__(self):
        self._shm, self.closed = types.SimpleNamespace(size=10 * 2**20 + 4096), 0

    def handles(self, op, nbytes):
        return True

    def close(self):
        self.closed += 1
        assert self.closed == 1, "unpinned twice"


def _comm(captured=False):
    c = B.BarlinkCommunicator.__new__(B.BarlinkCommunicator)
    c.transport, c._closed, c.group, c.traffic = _Transport(), False, "tp:0", {}
    c.state = {"achieved": "host"}
    if captured:
        c._closed_with_captured_launches = True
    return c


def _world(monkeypatch, **groups):
    """The process's coordinators: name -> its communicator (None = a group without barlink)."""

    class Coordinator:
        def __init__(self, name, comm):
            self.unique_name, self.barlink_comm, self.world_size = name, comm, 5

    monkeypatch.setattr(D, "_coordinator_class", lambda: Coordinator)
    return types.SimpleNamespace(**{k: Coordinator(f"{k}:0", c) for k, c in groups.items()}, _groups={})


@pytest.fixture(autouse=True)
def _form_b(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    for k in ("FLLIPER_FORMHP_PEER_DETACH", "FLLIPER_FORMHP_GROUP_START_ONLY"):
        monkeypatch.delenv(k, raising=False)


def test_a_group_of_form_b_is_built_small_every_other_one_as_before(monkeypatch):
    assert B.host_segment_sizes() == (2**20, 0)
    five = 4096 + 5 * 2 * 2**20
    assert five < 11 * 2**20 < 4096 + 5 * 2 * B._SLOT_BYTES
    for k in ("FLLIPER_FORMHP_GROUP_START_ONLY", "FLLIPER_FORMHP_PEER_DETACH", "FLLIPER_FORMHP"):
        monkeypatch.setenv(k, "0")
        assert B.host_segment_sizes() == (B._SLOT_BYTES, None), k
        monkeypatch.setenv(k, "1")


def test_at_the_detach_every_group_says_what_it_carried_and_gives_its_memory_back(monkeypatch, caplog):
    tp, world = _comm(), _comm()
    tp._select("all_reduce", 4096), tp._select("all_reduce", 4096), tp._select("broadcast", 16)
    with caplog.at_level("INFO"):
        got = {d["group"]: d for d in D.release_group_transports(_world(monkeypatch, tp=tp, world=world, plain=None))}
    assert set(got) == {"tp:0", "world:0"} and all(d["closed"] for d in got.values())
    assert got["tp:0"]["traffic"] == {"all_reduce": (2, 8192), "broadcast": (1, 16)} and got["world:0"]["traffic"] == {}
    assert tp.transport.closed == world.transport.closed == 1
    assert "'tp:0' (barlink host): 3 tensor collective(s), 8208 B since the start (all_reduce 2x 8192 B, broadcast 1x 16 B), none from here on; its transport is closed, 10 MiB" in caplog.text
    assert "'world:0' (barlink host): 0 tensor collective(s), 0 B since the start, none from here on" in caplog.text


def test_a_collective_behind_the_detach_is_refused_and_the_process_may_close_once_more(monkeypatch):
    tp = _comm()
    D.release_group_transports(_world(monkeypatch, tp=tp))
    with pytest.raises(RuntimeError, match="transports are closed"):
        tp._select("all_reduce", 4096)
    tp.close()                                  # GroupCoordinator.destroy at the process's end
    assert tp.transport.closed == 1


def test_a_transport_a_captured_graph_uses_stays_and_so_does_every_one_with_the_switch_off(monkeypatch, caplog):
    held = _comm(captured=True)
    with caplog.at_level("INFO"):
        assert [d["closed"] for d in D.release_group_transports(_world(monkeypatch, tp=held))] == [False]
    assert held.transport.closed == 0 and "its transport stays" in caplog.text
    monkeypatch.setenv("FLLIPER_FORMHP_GROUP_START_ONLY", "0")
    tp = _comm()
    assert [d["closed"] for d in D.release_group_transports(_world(monkeypatch, tp=tp))] == [False] and not tp.transport.closed


def test_every_rank_lets_go_behind_the_last_collective_and_before_the_host_becomes_a_world_of_one():
    import inspect

    src = inspect.getsource(D.detach_after_scheduler_init)
    at = [src.index(x) for x in ('rv.gather("twin-built")', "stop_watchdog()", "release_group_transports(ps_mod)", 'if role == "host":\n        _HOST_OUTCOME')]
    assert at == sorted(at)
    assert torch is not None
