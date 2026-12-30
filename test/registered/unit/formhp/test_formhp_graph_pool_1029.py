# SPDX-License-Identifier: Apache-2.0
"""formhp-cgcapture-1029: a failed graph capture must never kill the server (FORMHP-GRAPHPOOL).

formb174 (db0068606f, boot_..._1029_001502.D.log l.2238-2291, again 1029_002056): first decode round after the boot, bs1
greedy warm-up. TP0 "FORMHP-COMMITGRAPH selftest ok bs=1" -> "capture failed ... use_count > 0 INTERNAL ASSERT FAILED at
CUDACachingAllocator.cpp:2799" -> the draft graph replay dies with "Offset increment outside graph capture encountered
unexpectedly". In the boot that lived (1028_235755) the selector-accept SEGGRAPH had captured first and kept a graph alive
in the same shared pool.

These CPU tests replace torch.cuda by a small model of the torch 2.11 state machine the failure runs through (one fake per
C++ object, same order of side effects):
* CUDAGraph::capture_begin: default generator ``capture_prologue`` (capturing_ = true) FIRST, then the device allocator's
  ``create_or_incref_pool`` (asserts ``use_count > 0`` on a known id) + routing entry, then the pinned-host allocator's
  (same assert, CachingHostAllocator.h:773), then cudaStreamBeginCapture;
* capture_end: cudaStreamEndCapture (may fail: invalidated capture), device + host ``endAllocateToPool``, generator
  ``capture_epilogue``; ``reset``/destructor releases one use count on both allocators only after a clean end;
* releasePool at use_count 0 parks the pool as freeable, the id stays known (only empty_cache erases it);
* CUDAGeneratorState::increase outside a capture raises while capturing_ is set (replay_prologue of a graph that draws
  random numbers, every eager torch.rand).
"""

import functools
import logging

import pytest
import torch

from flliper.srt.layers.attention import formhp_commit_graph as cg


class _Sim:
    def __init__(self):
        self.next_id = 100
        self.dev = {}  # pool id -> [use_count, segments]
        self.dev_freeable = set()
        self.dev_routes = []  # (pool id, graph)
        self.host = {}
        self.host_freeable = set()
        self.host_routes = []
        self.gen_capturing = False  # CUDAGeneratorState::capturing_
        self.gen_offset = 0  # philox_offset_per_thread_
        self.capturing_streams = set()
        self.cur = None
        self.fail_begin = None  # None | "after_host" : cudaStreamBeginCapture fails
        self.fail_end = False  # cudaStreamEndCapture: capture invalidated
        self.captures = 0
        self.begins = 0

    def new_id(self):
        self.next_id += 1
        return self.next_id

    @staticmethod
    def _incref(pools, pid, where):
        if pid not in pools:
            pools[pid] = [1, 0]
            return
        if pools[pid][0] <= 0:
            raise RuntimeError(f'it->second->use_count > 0 INTERNAL ASSERT FAILED at "{where}"')
        pools[pid][0] += 1

    @staticmethod
    def _release(pools, freeable, pid):
        pools[pid][0] -= 1
        assert pools[pid][0] >= 0, "use_count < 0"
        if pools[pid][0] == 0:
            assert pid not in freeable
            freeable.add(pid)

    def increase(self, n):
        if self.cur in self.capturing_streams:
            assert self.gen_capturing
            return
        if self.gen_capturing:
            raise RuntimeError("Offset increment outside graph capture encountered unexpectedly.")
        self.gen_offset += n

    def empty_cache(self):  # device allocator only, like torch.cuda.empty_cache
        for pid in list(self.dev_freeable):
            self.dev_freeable.discard(pid)
            del self.dev[pid]


class _FakeStream:
    def __init__(self, sim, device=None):
        self.sim = sim
        self.device = torch.device("cpu")

    def wait_stream(self, other):
        pass


def _make_graph_cls(sim):
    class FakeCUDAGraph:
        def __init__(self, rng_increment=0):
            self.pid = None
            self.ended = False
            self.rng_increment = rng_increment
            self.whole = 0
            self.stream = None

        def capture_begin(self, pool=None, capture_error_mode="global"):
            sim.begins += 1
            sim.gen_capturing = True  # default generator capture_prologue runs first
            self.pid = pool if pool is not None and tuple(pool) != (0, 0) else (sim.new_id(), 0)
            sim._incref(sim.dev, self.pid, "/pytorch/c10/cuda/CUDACachingAllocator.cpp:2799")
            if any(p == self.pid for p, _ in sim.dev_routes):
                raise RuntimeError("beginAllocateToPool: already recording to mempool_id")
            sim.dev_routes.append((self.pid, self))
            sim._incref(sim.host, self.pid, "ATen/core/CachingHostAllocator.h:773")
            if any(p == self.pid for p, _ in sim.host_routes):
                raise RuntimeError("beginAllocateToPool: already recording to mempool_id")
            sim.host_routes.append((self.pid, self))
            if sim.fail_begin == "after_host":
                sim.fail_begin = None
                raise RuntimeError("CUDA error: operation not permitted when stream is capturing (cudaStreamBeginCapture)")
            self.stream = sim.cur
            sim.capturing_streams.add(sim.cur)
            sim.dev[self.pid][1] = max(1, sim.dev[self.pid][1])  # the capture allocates into the pool (a segment)

        def capture_end(self):
            sim.capturing_streams.discard(self.stream)
            if sim.fail_end:
                sim.fail_end = False
                raise RuntimeError("CUDA error: operation failed due to a previous error during capture")
            for i, (p, g) in enumerate(sim.dev_routes):
                if p == self.pid:
                    del sim.dev_routes[i]
                    break
            else:
                raise RuntimeError("endAllocatePool: not currently recording to mempool_id")
            for i, (p, g) in enumerate(sim.host_routes):
                if p == self.pid:
                    del sim.host_routes[i]
                    break
            sim.gen_capturing = False  # capture_epilogue
            self.whole = self.rng_increment
            self.ended = True
            sim.captures += 1

        def replay(self):
            assert sim.cur not in sim.capturing_streams
            if self.whole:
                sim.increase(self.whole)  # replay_prologue

        def __del__(self):
            if self.ended:
                sim._release(sim.dev, sim.dev_freeable, self.pid)
                sim._release(sim.host, sim.host_freeable, self.pid)

    return FakeCUDAGraph


class _StreamCtx:
    def __init__(self, sim, s):
        self.sim, self.s = sim, s

    def __enter__(self):
        self.prev = self.sim.cur
        self.sim.cur = self.s

    def __exit__(self, *a):
        self.sim.cur = self.prev
        return False


@pytest.fixture
def sim(monkeypatch):
    s = _Sim()
    main = _FakeStream(s)
    s.cur = main
    G = _make_graph_cls(s)
    s.Graph = G

    def end_alloc(device, pid):
        for i, (p, g) in enumerate(s.dev_routes):
            if p == tuple(pid):
                del s.dev_routes[i]
                return
        raise RuntimeError("endAllocatePool: not currently recording to mempool_id")

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: s.cur)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None, **k: _FakeStream(s, device))
    monkeypatch.setattr(torch.cuda, "stream", lambda st: _StreamCtx(s, st))
    monkeypatch.setattr(torch.cuda, "CUDAGraph", G)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (0, s.new_id()))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: s.cur in s.capturing_streams)
    monkeypatch.setattr(torch._C, "_cuda_endAllocateToPool", end_alloc, raising=False)
    monkeypatch.setattr(torch._C, "_cuda_releasePool", lambda device, pid: s._release(s.dev, s.dev_freeable, tuple(pid)),
                        raising=False)
    # fresh per-process state of the module's capture helper
    for name, val in (("_pool", None), ("_streams", {}), ("_pools", {}), ("_graveyard", [])):
        if hasattr(cg._TorchGraph, name) or name in ("_pools", "_graveyard"):
            monkeypatch.setattr(cg._TorchGraph, name, val, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_COMMIT_GRAPH", "1")
    return s


def _draft_graph(sim):
    """The draft decode graph captured at boot (its own pool) -- it draws random numbers, so every replay runs
    replay_prologue -> increase()."""
    g = sim.Graph(rng_increment=4)
    side = _FakeStream(sim)
    with _StreamCtx(sim, side):
        g.capture_begin()
        g.capture_end()
    return g


def _bundle():
    return cg.CommitBundle(
        replay=False,
        conv=torch.zeros(1, 16, 4, 3),
        inter_conv=torch.zeros(1, 8, 9, 4, 3),
        ssm=torch.zeros(1, 16, 2, 2),
        inter_ssm=torch.zeros(1, 8, 9, 2, 2),
        ple_pairs=(),
    )


def _selftest_like(b, **kw):
    """What selftest_bundle does to the allocator: ONE capture on the shared pool through the module's capture helper, one
    replay, then the graph is dropped (it is a local of the self-test)."""
    g = cg._TorchGraph()
    g.capture(lambda: None)
    g.replay()
    return True


def _runner(**kw):
    return cg.CommitGraph(body=lambda *a: None, require_cuda=False, selftest=kw.pop("selftest", _selftest_like),
                          warmup=2, **kw)


_B = None


def _round(r, bs=1, b=None):
    global _B
    if b is None:
        if _B is None:
            _B = _bundle()  # one live pool: its tensors' pointers are in the key
        b = _B
    state = torch.arange(1, bs + 1, dtype=torch.int32)
    last = torch.zeros(bs, dtype=torch.int64)
    return r.run(b, state, None, last, state + 4, last.clone())


# -- the formb174 death, reproduced ------------------------------------------------------------------------------------


def test_formb174_first_key_capture_after_selftest_keeps_the_draft_replay_alive(sim):
    draft = _draft_graph(sim)
    draft.replay()
    r = _runner()
    ran = [_round(r) for _ in range(3)]  # warm-up x2, then self-test + capture + replay
    draft.replay()  # formb174: RuntimeError Offset increment outside graph capture encountered unexpectedly
    assert sim.gen_offset == 8
    assert not sim.gen_capturing
    assert ran == [False, False, True]
    assert r.counts["error"] == 0 and r.counts["graph"] == 1
    for _ in range(3):
        assert _round(r)


def test_shared_pool_stays_anchored_when_every_graph_in_it_is_dropped(sim):
    """Device AND pinned-host allocator: the shared pool id never reaches use_count 0 while the process captures into it,
    so no later capture can meet the drained-pool assert (torch 2.11 erases a drained id only in empty_cache)."""
    g = cg._TorchGraph()
    g.capture(lambda: None)
    pid = g._g.pid
    del g
    assert sim.dev[pid][0] >= 1 and sim.host[pid][0] >= 1
    assert pid not in sim.dev_freeable and pid not in sim.host_freeable
    g2 = cg._TorchGraph()
    g2.capture(lambda: None)
    assert g2._g.pid == pid  # still ONE shared pool


def test_seggraph_and_commitgraph_share_one_pool(sim):
    from flliper.srt.speculative import formhp_segment_graph as sg

    a = cg._TorchGraph()
    a.capture(lambda: None)
    b = sg._TorchGraph()
    b.capture(lambda: None)
    assert a._g.pid == b._g.pid


# -- a capture that fails anyway: the server lives, nothing is left behind ---------------------------------------------


def _state(sim):
    return dict(cap=sim.gen_capturing, off=sim.gen_offset, routes=list(p for p, _ in sim.dev_routes))


def _assert_recovered(sim, before, draft):
    assert not sim.gen_capturing, "default generator left in capture mode"
    assert sim.gen_offset == before["off"], "philox offset moved"
    assert [p for p, _ in sim.dev_routes] == before["routes"], "device allocator still routes to the failed capture"
    assert not sim.capturing_streams
    draft.replay()
    assert sim.gen_offset == before["off"] + 4


def test_begin_failure_after_the_allocators_registered_is_recovered(sim, caplog):
    draft = _draft_graph(sim)
    warm = cg._TorchGraph()
    warm.capture(lambda: None)  # the shared pool exists with a live graph
    pid = warm._g.pid
    uc_before = sim.dev[pid][0]
    before = _state(sim)
    sim.fail_begin = "after_host"
    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="cudaStreamBeginCapture"):
            cg._TorchGraph().capture(lambda: None)
    _assert_recovered(sim, before, draft)
    assert sim.dev[pid][0] == uc_before - 1  # the anchor of the retired pool is gone, the live graph keeps it
    assert any("FORMHP-GRAPHPOOL" in r.message and "retired" in r.message for r in caplog.records)
    # the host allocator still lists the failed capture (no Python API drops it): the next capture uses a NEW pool
    nxt = cg._TorchGraph()
    nxt.capture(lambda: None)
    assert nxt._g.pid != pid
    assert not sim.gen_capturing


def test_invalidated_capture_end_is_recovered(sim):
    draft = _draft_graph(sim)
    g0 = cg._TorchGraph()
    g0.capture(lambda: None)  # pool + anchor exist
    before = _state(sim)
    sim.fail_end = True

    def body():
        raise RuntimeError("operation not permitted when stream is capturing")  # a host read inside the body

    with pytest.raises(RuntimeError, match="not permitted"):
        cg._TorchGraph().capture(body)
    _assert_recovered(sim, before, draft)
    g = cg._TorchGraph()
    g.capture(lambda: None)
    assert not sim.gen_capturing


def test_body_error_with_clean_end_keeps_the_pool(sim):
    draft = _draft_graph(sim)
    g0 = cg._TorchGraph()
    g0.capture(lambda: None)
    before = _state(sim)

    def body():
        raise ValueError("python-side error before any launch")

    with pytest.raises(ValueError):
        cg._TorchGraph().capture(body)
    _assert_recovered(sim, before, draft)
    g1 = cg._TorchGraph()
    g1.capture(lambda: None)
    assert g1._g.pid == g0._g.pid  # a clean end leaves nothing behind: same pool


def test_drained_pool_assert_is_recovered_without_touching_foreign_routes(sim):
    """The formb174 assert itself (device create_or_incref on a drained id) inside capture_begin: the generator comes out
    of capture and no routing entry of another capture is removed."""
    draft = _draft_graph(sim)
    g0 = cg._TorchGraph()
    g0.capture(lambda: None)
    pid = g0._g.pid
    for p in list(sim.dev):
        if p == pid:
            sim.dev[p][0] = 0  # drained behind our back
    before = _state(sim)
    with pytest.raises(RuntimeError, match="use_count > 0"):
        cg._TorchGraph().capture(lambda: None)
    _assert_recovered(sim, before, draft)
    g1 = cg._TorchGraph()
    g1.capture(lambda: None)
    assert g1._g.pid != pid


def test_commitgraph_capture_error_stays_eager_and_alive(sim, caplog):
    draft = _draft_graph(sim)
    r = _runner()
    _round(r)
    _round(r)
    before = _state(sim)
    sim.fail_end = True  # the self-test capture ends invalidated
    with caplog.at_level(logging.WARNING):
        assert _round(r) is False
    assert r.counts["selftest"] == 1
    _assert_recovered(sim, before, draft)


def test_retire_budget_refuses_before_any_capture_begin(sim, monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPHPOOL_RETIRE_MAX", "2")
    draft = _draft_graph(sim)
    for _ in range(2):
        sim.fail_end = True
        with pytest.raises(RuntimeError):
            cg._TorchGraph().capture(lambda: None)
    before = _state(sim)
    n = sim.begins
    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="refused"):
            cg._TorchGraph().capture(lambda: None)
    assert sim.begins == n  # nothing begun
    _assert_recovered(sim, before, draft)
