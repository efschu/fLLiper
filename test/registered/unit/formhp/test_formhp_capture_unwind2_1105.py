# SPDX-License-Identifier: Apache-2.0
"""formhp-unwind2-1105: the three residual risks the oom230ce review named, pinned on CPU.

  * SOLL a (review (a) rest window): the KVSTREAM monitor makes its side stream and pinned ctl buffer at start_monitor, not in the
    first poll -- idempotent, skipped by a sim layer, skipped (named) while a capture is open; every pass is timed and the line
    carries poll_ms_max, the number PAUSE_WAIT_S is judged against.
  * SOLL b (review (b) residual 1): after the unwind dropped a route, the pool id is BURNED (the pinned-host route is not droppable
    from Python, torch 2.14): the lane entry is cleared, get_or_create hands a fresh handle, a burned handle is never returned
    again, and the registry is bounded.
  * SOLL c (review (b) residual 3): a capture_begin that failed BEFORE registering a route still gets the generator repair when the
    exception reads like a capture failure; a plain body error stays untouched (the pre-existing behaviour).

CPU only (CUDA_VISIBLE_DEVICES=, TRITON_INTERPRET=1); fake torch hooks as in test_formhp_oom230ce_1105.py, sim library as in
test_formhp_kvstream_missclass_1104."""

from __future__ import annotations

import collections
import logging
import os
import re
import time
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["TRITON_INTERPRET"] = "1"

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

RB = 512
POOL_ROWS = 8192
SLOTS = 1024


@pytest.fixture(scope="module")
def ks():
    from flliper.srt import formhp_kvstream as m

    # triage 1105: import the pool class (memory_pool -> breakable_cuda_graph) BEFORE a test fakes torch.cuda.Stream; that
    # module's import-time annotation ``torch.cuda.Stream | None`` breaks on the fake (order-dependent red, standalone too)
    m.pool_class()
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


class _FakeStream:
    """Counts torch.cuda.Stream constructions and hands out sentinels (no CUDA in this process)."""

    def __init__(self):
        self.n = 0

    def __call__(self, device=None):
        self.n += 1
        return f"side-stream-{self.n}"


def _duck_layer(sim=False):
    """A LayerStream stand-in carrying only what poll_buffers touches (device, sim, layer)."""
    import torch

    lay = types.SimpleNamespace(sim=sim, arena_k=torch.zeros(1), layer=0)
    # triage 1105: start_monitor calls ``ls.poll_buffers()`` on each layer -- the duck needs the real method bound, else the
    # pre-make dies on AttributeError (caught, named) and the monitor-start test measures nothing
    from flliper.srt import formhp_kvstream as _ks

    lay.poll_buffers = types.MethodType(_ks.LayerStream.poll_buffers, lay)
    return lay


# -- SOLL a: the pass buffers at monitor start, and the measured pass ----------------------------------------------------------------

def test_poll_buffers_are_idempotent_and_a_sim_layer_needs_none(ks, monkeypatch):
    import torch

    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self, raising=True)
    ctor = _FakeStream()
    monkeypatch.setattr(torch.cuda, "Stream", ctor)
    lay = _duck_layer(sim=False)
    ks.LayerStream.poll_buffers(lay)
    ks.LayerStream.poll_buffers(lay)  # the second call (the first pass would be this) makes nothing again
    assert ctor.n == 1 and lay._side == "side-stream-1" and lay._ctl_host is not None
    real = _layer(ks)  # a sim layer polls without any device object
    real.poll_buffers()
    assert getattr(real, "_side", None) is None and ctor.n == 1


def test_buffers_are_made_at_monitor_start_not_in_the_first_pass(ks, monkeypatch, caplog):
    import torch

    from flliper.srt.distributed.device_communicators import barlink_abort_gate as gate

    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_LOG_S", "0.3")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_LOG_ROUNDS", "0")
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self, raising=True)
    ctor = _FakeStream()
    monkeypatch.setattr(torch.cuda, "Stream", ctor)
    layer = _duck_layer(sim=False)
    pool = _pool(ks, layer)
    pool.counters_read = lambda: {"calls": 0}  # a tick that reads nothing else: the device work would be the pass
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_kvstream"):
        t = pool.start_monitor()
        assert t is not None
        # start_monitor returned AFTER the pre-make (it runs before the thread starts, once per layer):
        assert ctor.n == 1 and layer._side == "side-stream-1" and layer._ctl_host is not None
        time.sleep(0.8)  # ~2 ticks at wait=0.3 s: a pass must not re-make anything
        t._stop_event.set()
    assert ctor.n == 1, "a poll pass made a stream/pinned buffer of its own"
    assert not any("monitor stopped" in r.getMessage() for r in caplog.records), caplog.text
    t.join(timeout=3)
    assert gate._poll_in_flight == 0  # the pre-make's own pass registration is balanced


def test_start_monitor_defers_the_pre_make_while_a_capture_is_open(ks, monkeypatch, caplog):
    import torch

    from flliper.srt.distributed.device_communicators import barlink_abort_gate as gate

    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_LOG_S", "0.3")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_LOG_ROUNDS", "0")
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self, raising=True)
    ctor = _FakeStream()
    monkeypatch.setattr(torch.cuda, "Stream", ctor)
    layer = _duck_layer(sim=False)
    pool = _pool(ks, layer)
    reads = {"n": 0}

    def _no_poll():  # pytest.fail from the monitor thread would not reach the test: count and raise there
        reads["n"] += 1
        raise AssertionError("a poll ran while the capture exclusion was open")

    pool.counters_read = _no_poll
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_kvstream"):
        with gate.pause_polling():  # the state parallel_state.graph_capture holds for a whole capture
            t = pool.start_monitor()
            assert t is not None
            assert ctor.n == 0, "the pre-make made device objects inside an open capture exclusion"
            assert any("capture is open" in r.getMessage() for r in caplog.records), caplog.text
            time.sleep(0.7)  # ~2 ticks inside the capture: skipped, counted, no device object made
            t._stop_event.set()
        t.join(timeout=3)
    assert reads["n"] == 0 and ctor.n == 0
    assert int(getattr(pool, "_capture_skips", 0)) >= 1
    assert gate._poll_in_flight == 0


def test_the_line_carries_poll_ms_max_and_the_monitor_measures_the_pass(ks, monkeypatch, caplog):
    import torch

    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_LOG_S", "0.3")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_LOG_ROUNDS", "0")
    layer = _layer(ks)
    layer.resolve(_sel(range(20)))  # calls > 0: the line exists
    pool = _pool(ks, layer)
    line0 = pool.counters_line()
    assert line0 is not None and "poll_ms_max=0.0" in line0, line0  # a pool without a monitor: an honest zero
    orig = pool.counters_read

    def slow():
        time.sleep(0.05)  # a pass slower than real (real: a copy + a wait); the measurement must catch it
        return orig()

    pool.counters_read = slow
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_kvstream"):
        t = pool.start_monitor()
        deadline = time.monotonic() + 6.0
        seen = None
        while time.monotonic() < deadline:
            for r in caplog.records:
                m = re.search(r"poll_ms_max=([0-9.]+)", r.getMessage())
                if m and "FORMHP-KVSTREAM" in r.getMessage():
                    seen = float(m.group(1))
                    break
            if seen is not None:
                break
            time.sleep(0.05)
        t._stop_event.set()
    t.join(timeout=3)
    assert seen is not None, "no printed line carried poll_ms_max"
    assert seen >= 45.0, seen  # the injected 50 ms pass, minus clock slop
    assert float(getattr(pool, "_poll_ms_max", 0.0)) >= 45.0


# -- SOLL b + c: the unwind retires the pool and repairs the generator on an early capture_begin failure ------------------------------------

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
    from flliper.srt.model_executor.runner_utils import pool as pool_store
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
    # a per-test burn registry: the module-level one would leak burned sentinels into later tests
    monkeypatch.setattr(pool_store, "_retired_pool_keys", collections.OrderedDict())
    return ps, gen


def test_unwind_retires_the_lane_pool_after_dropping_a_route(monkeypatch, caplog):
    from flliper.srt.model_executor.runner_utils import pool as pool_store
    from flliper.srt.runtime_context import get_resources

    alloc = _FakeAlloc([(0, 7)])
    ps, gen = _arm(monkeypatch, alloc, {None: (0, 7)}, graph_pool_id=(0, 7))
    with caplog.at_level(logging.ERROR):
        n = ps._unwind_failed_capture_routes(RuntimeError("CUDA error: operation failed due to a previous error during capture"))
    assert n == 1 and alloc.released == [(0, 7)]
    assert gen["n"] == 1
    res = get_resources()
    assert res.graph_memory_pool[None] is None  # the burned entry is cleared, not left to rot
    assert pool_store.is_retired_graph_memory_pool((0, 7))
    dev = types.SimpleNamespace(graph_pool_handle=lambda: (0, 99))
    assert pool_store.get_or_create_global_graph_memory_pool(dev) == (0, 99)  # the NEXT capture: a fresh handle
    assert res.graph_memory_pool[None] == (0, 99)
    assert not pool_store.is_retired_graph_memory_pool((0, 99))
    assert any("FORMHP-CAPTURE-UNWIND dev=0" in r.getMessage() and "fresh handle" in r.getMessage() for r in caplog.records), caplog.text


def test_a_burned_handle_is_never_returned_again(monkeypatch):
    from flliper.srt.model_executor.runner_utils import pool as pool_store
    from flliper.srt.runtime_context import get_resources

    monkeypatch.setattr(pool_store, "_retired_pool_keys", collections.OrderedDict())
    res = get_resources()
    monkeypatch.setattr(res, "graph_memory_pool", {})
    n = {"h": 0}

    def handle():
        n["h"] += 1
        return (0, 100 + n["h"])

    dev = types.SimpleNamespace(graph_pool_handle=handle)
    first = pool_store.get_or_create_global_graph_memory_pool(dev)
    assert pool_store.get_or_create_global_graph_memory_pool(dev) is first and n["h"] == 1  # healthy: stock reuse
    assert pool_store.retire_global_graph_memory_pool(first) == [None]
    assert pool_store.get_or_create_global_graph_memory_pool(dev) != first and n["h"] == 2
    assert pool_store.get_or_create_global_graph_memory_pool(dev) != first and n["h"] == 2  # the fresh one sticks


def test_the_burn_registry_is_bounded(monkeypatch):
    from flliper.srt.model_executor.runner_utils import pool as pool_store

    monkeypatch.setattr(pool_store, "_retired_pool_keys", collections.OrderedDict())
    for i in range(pool_store._RETIRED_MAX + 100):
        pool_store.retire_global_graph_memory_pool(("burn", i))
    assert len(pool_store._retired_pool_keys) == pool_store._RETIRED_MAX
    assert not pool_store.is_retired_graph_memory_pool(("burn", 0))  # FIFO: the oldest burn ages out
    assert pool_store.is_retired_graph_memory_pool(("burn", pool_store._RETIRED_MAX + 99))


def test_unwind_repairs_the_generator_when_capture_begin_failed_before_registering_a_route(monkeypatch, caplog):
    from flliper.srt.model_executor.runner_utils import pool as pool_store
    from flliper.srt.runtime_context import get_resources

    alloc = _FakeAlloc([])  # no route anywhere: capture_begin threw before beginAllocateToPool
    ps, gen = _arm(monkeypatch, alloc, {None: (0, 7)}, graph_pool_id=(0, 7))
    with caplog.at_level(logging.ERROR):
        n = ps._unwind_failed_capture_routes(RuntimeError("CUDA error: operation not permitted when stream is capturing"))
    assert n == 0 and alloc.released == []  # nothing to drop, nothing was dropped
    assert gen["n"] == 1, "#171263: no route must not mean no generator repair"
    assert any("FORMHP-CAPTURE-UNWIND dev=0" in r.getMessage() and "NO allocator route" in r.getMessage() for r in caplog.records), caplog.text
    # the pool the failed begin targeted is retired as well (the host allocator may hold its route; _TorchGraph._recover precedent)
    assert pool_store.is_retired_graph_memory_pool((0, 7))
    assert get_resources().graph_memory_pool[None] is None


def test_unwind_repairs_on_the_171263_allocator_assert(monkeypatch, caplog):
    alloc = _FakeAlloc([])
    ps, gen = _arm(monkeypatch, alloc, {None: (0, 7)}, graph_pool_id=(0, 7))
    exc = RuntimeError("expected: use_count > 0\nINTERNAL ASSERT FAILED at CUDACachingAllocator.cpp:2799, please report a bug to PyTorch.")
    with caplog.at_level(logging.ERROR):
        assert ps._unwind_failed_capture_routes(exc) == 0
    assert gen["n"] == 1


def test_unwind_stays_silent_for_a_plain_body_error(monkeypatch, caplog):
    from flliper.srt.model_executor.runner_utils import pool as pool_store
    from flliper.srt.runtime_context import get_resources

    alloc = _FakeAlloc([])
    ps, gen = _arm(monkeypatch, alloc, {None: (0, 7)}, graph_pool_id=(0, 7))
    with caplog.at_level(logging.ERROR):
        n = ps._unwind_failed_capture_routes(ValueError("body error, capture_end was clean"))
    assert n == 0 and gen["n"] == 0 and alloc.released == []
    assert not any("FORMHP-CAPTURE-UNWIND" in r.getMessage() for r in caplog.records), caplog.text
    assert not pool_store.is_retired_graph_memory_pool((0, 7))
    assert get_resources().graph_memory_pool[None] == (0, 7)  # a healthy pool is never touched


def test_the_backends_reconsult_a_burned_cached_handle():
    # a backend caches self._pool once -- the cached copy must not outlive its burning; pinned as source text
    # (importing the backend modules needs device libraries this CPU unit context does not have)
    root = Path(__file__).resolve().parents[4]
    for rel in (
        "python/flliper/srt/model_executor/runner_backend/full_cuda_graph_backend.py",
        "python/flliper/srt/model_executor/runner_backend/breakable_cuda_graph_backend.py",
        "python/flliper/srt/model_executor/runner_backend/tc_piecewise_cuda_graph_backend.py",
    ):
        src = (root / rel).read_text(encoding="utf-8")
        assert "is_retired_graph_memory_pool(self._pool)" in src, rel


# -- formhp-capturediag-1107 (230v6a): the whole exception chain is logged -----------------------------------------------------------------

def _chained():
    try:
        try:
            raise RuntimeError("Cannot copy between CPU and CUDA tensors during CUDA graph capture")
        except RuntimeError:
            raise RuntimeError("capturing stream has unjoined work")  # the head the old lines printed; the real error is __context__
    except RuntimeError as head:
        return head


def test_chain_text_names_head_context_and_cause_and_cuts_cycles():
    from flliper.srt.formhp_exc_chain import chain_text

    head = _chained()
    t = chain_text(head)
    assert t.startswith("RuntimeError: capturing stream has unjoined work") and "[context] RuntimeError: Cannot copy between CPU and CUDA" in t
    e = ValueError("outer")
    e.__cause__ = KeyError("inner " + "x" * 600)
    assert "[cause] KeyError:" in chain_text(e) and len(chain_text(e)) < 400
    a, b = RuntimeError("a"), RuntimeError("b")
    a.__context__, b.__context__ = b, a
    assert chain_text(a) == "RuntimeError: a <- [context] RuntimeError: b"  # a cycle is cut
    assert chain_text(None) == "-"


def test_unwind_line_carries_the_context_of_the_capture_error(monkeypatch, caplog):
    alloc = _FakeAlloc([(0, 7)])
    ps, _gen = _arm(monkeypatch, alloc, {None: (0, 7)}, graph_pool_id=(0, 7))
    with caplog.at_level(logging.ERROR):
        ps._unwind_failed_capture_routes(_chained())
    line = [r.getMessage() for r in caplog.records if "FORMHP-CAPTURE-UNWIND dev=0" in r.getMessage()][0]
    assert "unjoined work" in line and "Cannot copy between CPU and CUDA tensors during CUDA graph capture" in line


def test_graph_fallback_line_carries_the_context_of_the_capture_error():
    from flliper.srt import formhp_worker_forward as fw

    line = fw.formhp_graph_capture_fallback(types.SimpleNamespace(is_draft_worker=False), _chained())
    assert line.startswith("FORMHP-GRAPH FALLBACK eager") and "unjoined work" in line and "[context]" in line
    assert "Cannot copy between CPU and CUDA tensors during CUDA graph capture" in line
