# SPDX-License-Identifier: Apache-2.0
"""formhp-oom230ce-1105: the 230ce OOM chain, pinned on CPU.

  * the KVSTREAM monitor's poll runs only inside barlink_abort_gate's capture exclusion: while a capture is open (pause_polling) it makes
    no device call and no line; after the capture it polls again (the trigger: its sync invalidated the decode graph capture);
  * parallel_state._unwind_failed_capture_routes drops a route a failed capture left on a capture pool (endAllocateToPool + releasePool,
    once per left route), touches nothing when no route is left (endAllocateToPool raises), and never raises itself (the amplifier:
    a left route froze empty_cache for the rest of the process).

CPU only (CUDA_VISIBLE_DEVICES=, TRITON_INTERPRET=1); the sim library of formhp_kvstream as in test_formhp_kvstream_missclass_1104."""

from __future__ import annotations

import logging
import os
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["TRITON_INTERPRET"] = "1"

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

RB = 512
POOL_ROWS = 8192
SLOTS = 1024


@pytest.fixture(scope="module")
def ks():
    from flliper.srt import formhp_kvstream as m

    return m


def _layer(ks):
    import torch

    hk = torch.randint(0, 256, (POOL_ROWS, RB), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
    hv = torch.randint(0, 256, (POOL_ROWS, RB), dtype=torch.uint8, generator=torch.Generator().manual_seed(2))
    ak = torch.zeros(SLOTS * 4, RB, dtype=torch.uint8)
    av = torch.zeros(SLOTS * 4, RB, dtype=torch.uint8)
    return ks.LayerStream(hk, hv, ak, av, SLOTS)


def _sel(blocks):
    import torch

    cells = [b * 4 + c for b in blocks for c in range(4)]
    row = torch.full((1, len(cells)), -1, dtype=torch.int32)
    row[0, :] = torch.tensor(cells, dtype=torch.int32)
    return row


def _pool(ks, layer):
    C = ks.pool_class()
    pool = object.__new__(C)
    pool.layer_streams = [layer]
    pool._stream_plan = types.SimpleNamespace(n_slots=SLOTS)
    return pool


def test_monitor_makes_no_device_call_while_a_capture_is_open(ks, monkeypatch, caplog):
    from flliper.srt.distributed.device_communicators import barlink_abort_gate as gate

    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_LOG_S", "0.3")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_LOG_ROUNDS", "0")  # pure time trigger: a line at every poll with calls
    layer = _layer(ks)
    pool = _pool(ks, layer)
    layer.resolve(_sel(range(20)))
    reads = {"n": 0}
    orig = pool.counters_read

    def counted():
        assert not gate.polling_paused(), "the monitor read the device inside an open capture exclusion"
        reads["n"] += 1
        return orig()

    pool.counters_read = counted
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_kvstream"):
        with gate.pause_polling():  # what parallel_state.graph_capture holds for the whole capture
            t = pool.start_monitor()
            assert t is not None
            time.sleep(1.2)  # ~4 ticks inside the capture
            assert reads["n"] == 0, "a poll ran inside the capture"
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and reads["n"] == 0:
            time.sleep(0.05)
        t._stop_event.set()
    assert reads["n"] >= 1, "the monitor never polled again after the capture"
    assert not any("monitor stopped" in r.getMessage() for r in caplog.records), caplog.text
    # the pass registration is balanced: a capture can open right away (no in-flight pass left behind)
    t.join(timeout=3)
    assert gate._poll_in_flight == 0


class _FakeAlloc:
    """captures_underway as torch keeps it: a list of pool ids; end raises without a route, release counts."""

    def __init__(self, routes):
        self.routes = list(routes)
        self.released = []

    def end(self, dev, pid):
        key = tuple(pid)
        if key not in self.routes:
            raise RuntimeError("endAllocatePool: not currently recording to mempool_id")
        self.routes.remove(key)

    def release(self, dev, pid):
        self.released.append(tuple(pid))


def _arm(monkeypatch, alloc, pools, graph_pool_id=None):
    import torch

    from flliper.srt.distributed import parallel_state as ps
    from flliper.srt.distributed.device_communicators import pynccl_allocator as pa
    from flliper.srt.layers.attention import formhp_commit_graph as cg
    from flliper.srt.runtime_context import get_resources

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: object())
    monkeypatch.setattr(torch._C, "_cuda_endAllocateToPool", alloc.end, raising=False)
    monkeypatch.setattr(torch._C, "_cuda_releasePool", alloc.release, raising=False)
    gen = {"n": 0}

    def fake_gen(side):
        gen["n"] += 1
        return True

    monkeypatch.setattr(cg, "_end_generator_capture", fake_gen)
    monkeypatch.setattr(pa, "_graph_pool_id", graph_pool_id)
    res = get_resources()
    monkeypatch.setattr(res, "graph_memory_pool", dict(pools))
    return ps, gen


def test_unwind_drops_the_route_a_failed_capture_left(monkeypatch, caplog):
    alloc = _FakeAlloc([(0, 7)])
    ps, gen = _arm(monkeypatch, alloc, {None: (0, 7)}, graph_pool_id=(0, 7))
    with caplog.at_level(logging.ERROR):
        n = ps._unwind_failed_capture_routes(RuntimeError("CUDA error: operation failed due to a previous error during capture"))
    assert n == 1 and alloc.routes == [] and alloc.released == [(0, 7)], (n, alloc.routes, alloc.released)
    assert gen["n"] == 1
    assert any("FORMHP-CAPTURE-UNWIND dev=0" in r.getMessage() and "(0, 7)" in r.getMessage() for r in caplog.records), caplog.text


def test_unwind_touches_nothing_after_a_clean_capture_end(monkeypatch, caplog):
    alloc = _FakeAlloc([(0, 9)])  # a route of ANOTHER pool (e.g. a thread_local SEGGRAPH capture in flight) stays
    ps, gen = _arm(monkeypatch, alloc, {None: (0, 7), 0: (0, 8)}, graph_pool_id=(0, 7))
    with caplog.at_level(logging.ERROR):
        n = ps._unwind_failed_capture_routes(ValueError("body error, capture_end was clean"))
    assert n == 0 and alloc.routes == [(0, 9)] and alloc.released == [] and gen["n"] == 0
    assert not any("FORMHP-CAPTURE-UNWIND" in r.getMessage() for r in caplog.records)


def test_unwind_never_raises(monkeypatch):
    alloc = _FakeAlloc([(0, 7)])
    ps, _ = _arm(monkeypatch, alloc, {None: (0, 7)})

    def boom(dev, pid):
        raise OSError("release exploded")

    import torch

    monkeypatch.setattr(torch._C, "_cuda_releasePool", boom, raising=False)
    assert ps._unwind_failed_capture_routes(RuntimeError("x")) == 1  # the route is gone, the failed release is named, nothing raised
    assert alloc.routes == []


def test_graph_capture_unwinds_on_the_way_out():
    import inspect

    from flliper.srt.distributed import parallel_state as ps

    src = inspect.getsource(ps.graph_capture)
    assert "except BaseException as exc:" in src and "_unwind_failed_capture_routes(exc)" in src and src.rstrip().endswith("raise")
