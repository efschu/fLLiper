# SPDX-License-Identifier: Apache-2.0
"""formhp-commitgraph-1028: the post-verify GDN/mamba commit as one graph launch (FORMHP-COMMITGRAPH).

CPU part: the runner's flow (switch, device gate, warm-up, capture on static inputs, staging of every round's inputs, re-key
on a moved pool tensor, self-test failure -> eager) with an injected graph class, the synthetic shrink geometry and the
256-round counter line. CUDA part (skipped without a device): capture + replay against the eager chain on a synthetic pool.
"""

import logging

import pytest
import torch

from flliper.srt.layers.attention import formhp_commit_graph as cg


class _FakeGraph:
    """Stands in for torch.cuda.CUDAGraph: capture runs the body once (recording its static args), replay re-runs it."""

    def __init__(self):
        self.body = None
        self.replays = 0

    def capture(self, body):
        body()  # a real capture runs the Python body too (it records the launches instead of executing them)
        self.body = body

    def replay(self):
        self.replays += 1
        self.body()


def _bundle(n_slots=16, dev="cpu"):
    return cg.CommitBundle(
        replay=False,
        conv=torch.zeros(1, n_slots, 4, 3, device=dev),
        inter_conv=torch.zeros(1, 8, 9, 4, 3, device=dev),
        ssm=torch.zeros(1, n_slots, 2, 2, device=dev),
        inter_ssm=torch.zeros(1, 8, 9, 2, 2, device=dev),
        ple_pairs=(),
    )


class _Recorder:
    """Body stand-in: records the tensors it was handed and the values they held when it ran."""

    def __init__(self):
        self.calls = []

    def __call__(self, bundle, state_idx, rows, last, track_idx, track_steps):
        self.calls.append(
            dict(
                state_idx=state_idx,
                last=last,
                track_idx=track_idx,
                vals=(state_idx.tolist(), last.tolist(), None if track_idx is None else track_idx.tolist()),
            )
        )


def _runner(monkeypatch, **kw):
    monkeypatch.setenv("FLLIPER_FORMHP_COMMIT_GRAPH", kw.pop("switch", "1"))
    rec = _Recorder()
    r = cg.CommitGraph(
        body=rec,
        graph_cls=_FakeGraph,
        require_cuda=False,
        selftest=kw.pop("selftest", lambda *a, **k: True),
        every=kw.pop("every", 256),
        warmup=2,
    )
    return r, rec


def _inputs(vals, last):
    return torch.tensor(vals, dtype=torch.int32), torch.tensor(last, dtype=torch.int64)


def test_switch_off_is_eager(monkeypatch):
    r, rec = _runner(monkeypatch, switch="0")
    si, last = _inputs([3, 4], [1, 2])
    assert r.run(_bundle(), si, None, last, None, None) is False
    assert rec.calls == []
    assert r.counts["off"] == 1


def test_cpu_tensors_are_eager_without_test_override(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_COMMIT_GRAPH", "1")
    r = cg.CommitGraph(body=_Recorder(), graph_cls=_FakeGraph)
    si, last = _inputs([3], [1])
    assert r.run(_bundle(), si, None, last, None, None) is False
    assert r.counts["device"] == 1


def test_warmup_capture_then_replay_with_staged_values(monkeypatch):
    r, rec = _runner(monkeypatch)
    b = _bundle()
    # two warm-up rounds: the caller runs its eager chain
    for _ in range(2):
        si, last = _inputs([3, 4], [1, 2])
        assert r.run(b, si, None, last, None, None) is False
    assert r.counts["warmup"] == 2 and rec.calls == []
    # third round: capture on the static buffers, then replay with THIS round's values
    si, last = _inputs([5, 6], [0, 3])
    assert r.run(b, si, None, last, None, None) is True
    assert rec.calls[-1]["vals"] == ([5, 6], [0, 3], None)
    static_si = rec.calls[-1]["state_idx"]
    assert static_si.data_ptr() != si.data_ptr()  # the graph reads the statics, never the caller's tensors
    # later rounds: staged values, same statics
    si, last = _inputs([7, 9], [2, 2])
    assert r.run(b, si, None, last, None, None) is True
    assert rec.calls[-1]["vals"] == ([7, 9], [2, 2], None)
    assert rec.calls[-1]["state_idx"].data_ptr() == static_si.data_ptr()
    assert r.counts["graph"] == 2


def test_track_rounds_get_their_own_graph(monkeypatch):
    r, rec = _runner(monkeypatch)
    b = _bundle()
    for _ in range(3):
        si, last = _inputs([3], [1])
        r.run(b, si, None, last, None, None)
    ti, ts = torch.tensor([8], dtype=torch.int32), torch.tensor([0], dtype=torch.int64)
    si, last = _inputs([3], [1])
    assert r.run(b, si, None, last, ti, ts) is False  # new key (track) -> warm-up again
    assert r.counts["warmup"] >= 3


def test_moved_pool_tensor_rekeys(monkeypatch):
    r, rec = _runner(monkeypatch)
    b = _bundle()
    for _ in range(3):
        si, last = _inputs([3], [1])
        r.run(b, si, None, last, None, None)
    assert r.counts["graph"] == 1
    b2 = _bundle()  # same shapes, new storage (the pool was re-allocated)
    si, last = _inputs([3], [1])
    assert r.run(b2, si, None, last, None, None) is False
    assert r.counts["warmup"] == 3  # 2 + the new key's first round


def test_selftest_failure_switches_off(monkeypatch, caplog):
    r, rec = _runner(monkeypatch, selftest=lambda *a, **k: False)
    b = _bundle()
    with caplog.at_level(logging.WARNING):
        for _ in range(4):
            si, last = _inputs([3], [1])
            assert r.run(b, si, None, last, None, None) is False
    assert r.counts["selftest"] >= 1
    assert any("SELFTEST FAIL" in m for m in caplog.messages)
    assert rec.calls == []


def test_capture_error_is_eager_and_named(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("not capturable")

    monkeypatch.setenv("FLLIPER_FORMHP_COMMIT_GRAPH", "1")
    r = cg.CommitGraph(body=boom, graph_cls=_FakeGraph, require_cuda=False, selftest=lambda *a, **k: True, warmup=1)
    b = _bundle()
    si, last = _inputs([3], [1])
    r.run(b, si, None, last, None, None)
    si, last = _inputs([3], [1])
    assert r.run(b, si, None, last, None, None) is False
    assert r.counts["error"] == 1
    si, last = _inputs([3], [1])
    assert r.run(b, si, None, last, None, None) is False  # the key stays eager
    assert r.counts["error"] == 2


def test_counter_line_every_n(monkeypatch, caplog):
    r, rec = _runner(monkeypatch, every=4)
    b = _bundle()
    with caplog.at_level(logging.INFO, logger=cg.logger.name):
        for _ in range(4):
            si, last = _inputs([3], [1])
            r.run(b, si, None, last, None, None)
    lines = [m for m in caplog.messages if m.startswith(cg.MARK)]
    assert lines, caplog.messages
    assert "n=4" in lines[-1] and "graph=2" in lines[-1] and "warmup:2" in lines[-1]


def test_shrink_keeps_strides_of_an_overlapping_view():
    base = torch.arange(2 * 5 * 3 * 10, dtype=torch.float32).view(2, 5, 3, 10)
    # deduplicated sliding window: [L, slots, steps, dim, win] with steps overlapping by stride 1 along the last axis
    view = base.as_strided((2, 5, 4, 3, 7), (base.stride(0), base.stride(1), 1, base.stride(2), 1))
    buf, small = cg.shrink_like(view, layer_dim=True, keep=3)
    assert small.shape == (1, 3, 4, 3, 7)
    assert small.stride() == view.stride()
    assert buf.numel() == 1 + sum((s - 1) * st for s, st in zip(small.shape, small.stride()))
    small.fill_(1.0)  # every element addressable
    buf2, flat = cg.shrink_like(torch.zeros(40, dtype=torch.int32), layer_dim=False, keep=6)
    assert flat.shape == (6,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture needs a device")
def test_cuda_graph_matches_eager_on_synthetic_pool():
    dev = "cuda"
    b = _bundle(dev=dev)
    b.inter_ssm.normal_()
    b.inter_conv.normal_()
    assert cg.selftest_bundle(b, bs=2, block=9, has_track=True) is True
    assert cg.selftest_bundle(b, bs=2, block=9, has_track=False) is True


class _DeferredGraph:
    """Like a real graph: capture records (runs nothing), replay runs the body on the statics' CURRENT values."""

    def capture(self, body):
        self.body = body

    def replay(self):
        self.body()


class _BakedGraph:
    """A broken graph that froze the capture-time values: runs the body at capture, replay does nothing."""

    def capture(self, body):
        body()

    def replay(self):
        pass


def _cpu_body(b, state_idx, rows, last, track_idx, track_steps):
    """CPU stand-in for the commit: masked gather-scatter, plus a ring-cursor advance on the replay route."""
    pairs = [(state_idx, last)] + ([(track_idx, track_steps)] if track_idx is not None else [])
    for idx, steps in pairs:
        for i in range(idx.shape[0]):
            s = int(steps[i])
            if s >= 0:
                b.conv[:, int(idx[i])] = b.inter_conv[:, i, s]
                if b.inter_ssm is not None:
                    b.ssm[:, int(idx[i])] = b.inter_ssm[:, i, s]
    if b.replay:
        for i in range(rows.shape[0]):
            b.write_pos[int(rows[i])] += int(last[i]) + 1
            b.ssm[:, int(state_idx[i])] += b.d[:, int(rows[i])].sum()


def _replay_bundle():
    base = torch.randn(2, 12, 4, 9)
    return cg.CommitBundle(
        replay=True,
        conv=torch.zeros(2, 20, 4, 3),
        inter_conv=base.as_strided((2, 12, 7, 4, 3), (base.stride(0), base.stride(1), 1, base.stride(2), 1)),
        ssm=torch.zeros(2, 20, 2, 2),
        d=torch.randn(2, 20, 3),
        k=torch.randn(2, 20, 3),
        g=torch.randn(2, 20, 3),
        write_pos=torch.arange(20, dtype=torch.int32) % 5,
        cache_base=torch.zeros(20, dtype=torch.int32),
        is_flush=torch.zeros(20, dtype=torch.int32),
        max_cache_len=16,
        max_spec_len=8,
    )


@pytest.mark.parametrize("track", [False, True])
@pytest.mark.parametrize("bs", [1, 3, 6])
def test_selftest_passes_a_faithful_graph(bs, track):
    for b in (_bundle(), _replay_bundle()):
        assert cg.selftest_bundle(b, bs=bs, has_track=track, body=_cpu_body, graph_cls=_DeferredGraph) is True


@pytest.mark.parametrize("bs", [1, 4])
def test_selftest_rejects_a_graph_that_froze_capture_values(bs):
    for b in (_bundle(), _replay_bundle()):
        assert cg.selftest_bundle(b, bs=bs, has_track=False, body=_cpu_body, graph_cls=_BakedGraph) is False


def test_selftest_leaves_the_live_pool_untouched():
    b = _replay_bundle()
    snap = [t.clone() for t in b.tensors()]
    assert cg.selftest_bundle(b, bs=2, has_track=True, body=_cpu_body, graph_cls=_DeferredGraph) is True
    assert all(torch.equal(a, c) for a, c in zip(snap, b.tensors()))


# -- formb170 (6f9e1d294): SELFTEST bs=6 track=True hit an illegal memory access. The ReplaySSM ring is indexed
# by REQUEST ROW (7 rows = max_running 6 + pad, L=16), the mamba pool by SLOT (62 + pad); the mini-pool drew its row
# indices from [1, 2*bs+2) = [1, 14) against a 7-row ring. These tests hold the self-test's indices to the dimension each
# kernel actually addresses, on the live geometry.


def _formb170_bundle(dev="cpu"):
    L, slots, rows, ring, HV, V, K = 2, 63, 7, 16, 2, 4, 4
    steps, dim, km1 = 8, 4, 3
    base = torch.zeros(L, rows, dim, steps + km1 - 1, device=dev)
    inter_conv = base.as_strided((L, rows, steps, dim, km1), (base.stride(0), base.stride(1), 1, base.stride(2), 1))
    return cg.CommitBundle(
        replay=True,
        conv=torch.zeros(L, slots, dim, km1, device=dev),
        inter_conv=inter_conv,
        ssm=torch.zeros(L, slots, HV, V, K, device=dev),
        d=torch.randn(L, rows, HV, ring, V, device=dev),
        k=torch.randn(L, rows, 1, ring, K, device=dev),
        g=torch.randn(L, rows, HV, ring, device=dev),
        write_pos=torch.tensor([0, 3, 5, 1, 7, 2, 4], dtype=torch.int32, device=dev),
        cache_base=torch.tensor([0, 2, 9, 15, 4, 0, 11], dtype=torch.int32, device=dev),
        is_flush=torch.tensor([0, 1, 0, 1, 0, 0, 1], dtype=torch.int8, device=dev),
        max_cache_len=ring,
        max_spec_len=8,
        ple_pairs=(
            (torch.zeros(1, slots, 5, device=dev), torch.zeros(1, rows, steps, 5, device=dev)),
        ),
    )


def _addressing_body(b, state_idx, rows, last, track_idx, track_steps):
    """CPU emulation of what the device kernels ADDRESS (state slot -> dim 1 of conv/ssm/ple state; ring row -> dim 1
    of d/k/g + the cursor rows; batch position -> dim 1 of the intermediates; step -> dim 2), then a real write."""
    n_slots = min(b.conv.shape[1], b.ssm.shape[1], *(a.shape[1] for a, _ in b.ple_pairs))
    n_rows = min(b.d.shape[1], b.k.shape[1], b.g.shape[1], b.write_pos.shape[0], b.cache_base.shape[0],
                 b.is_flush.shape[0])
    n_batch = min(b.inter_conv.shape[1], *(c.shape[1] for _, c in b.ple_pairs))
    n_steps = min(b.inter_conv.shape[2], *(c.shape[2] for _, c in b.ple_pairs))
    bs = last.shape[0]
    assert bs <= n_batch, (bs, n_batch)
    for i in range(bs):
        s, r, st = int(state_idx[i]), int(rows[i]), int(last[i])
        assert 0 <= s < n_slots, ("slot", s, n_slots)
        assert 0 <= r < n_rows, ("ring row", r, n_rows)
        assert -1 <= st < n_steps, ("step", st, n_steps)
        if track_idx is not None:
            t = int(track_idx[i])
            assert -1 <= t < n_slots, ("track slot", t, n_slots)
            assert -1 <= int(track_steps[i]) < n_steps
        if st >= 0:
            b.conv[:, s] = b.inter_conv[:, i, st]
            b.ssm[:, s] += b.d[:, r].sum()
        b.write_pos[r] += st + 1


@pytest.mark.parametrize("bs", [1, 3, 4, 6])
@pytest.mark.parametrize("track", [False, True])
def test_selftest_indices_stay_inside_the_live_geometry(bs, track):
    b = _formb170_bundle()
    assert cg.selftest_bundle(b, bs=bs, has_track=track, body=_addressing_body, graph_cls=_DeferredGraph) is True


def test_selftest_refuses_before_any_launch_when_the_ring_is_too_small():
    b = _formb170_bundle()
    calls = []

    def body(*a):
        calls.append(1)
        return _addressing_body(*a)

    small = cg.CommitBundle(**{**b.__dict__, "d": b.d[:, :3], "k": b.k[:, :3], "g": b.g[:, :3],
                               "write_pos": b.write_pos[:3], "cache_base": b.cache_base[:3], "is_flush": b.is_flush[:3]})
    assert cg.selftest_bundle(small, bs=6, has_track=True, body=body, graph_cls=_DeferredGraph) is False
    assert calls == []  # refused on the host: nothing was launched


def test_check_bounds_raises_on_an_out_of_range_row():
    b = _formb170_bundle()
    si = torch.tensor([1, 2], dtype=torch.int32)
    rows = torch.tensor([1, 7], dtype=torch.int32)  # 7 == number of ring rows -> out of range
    last = torch.tensor([0, 1], dtype=torch.int64)
    with pytest.raises(IndexError):
        cg.check_bounds(b, si, rows, last, None, None)
    cg.check_bounds(b, si, torch.tensor([1, 6], dtype=torch.int32), last, None, None)
