# SPDX-License-Identifier: Apache-2.0
"""formhp-wfence-1102: a write op that snapshots GDN state (or new KV) is ordered after the forward that produced it, under the overlap scheduler.

The scheduler thread runs inside ``StreamContext(schedule_stream)``; its only ordering against the forward in flight is the WAR barrier, whose
default fast path waits on the forward's READ-done event, not on its state writes. The stash of chunk N (``get_next_batch_to_run`` ->
``cache_unfinished_req`` -> a publish / anchor backup -> ``HybridCacheController.start_writing``) runs while chunk N's forward is still queued on
``forward_stream``; MAMBA-SNAPSHOT-STAGE (N2) copied the state D2D on the CURRENT stream (= the schedule stream) and recorded ``start_event`` there,
so the snapshot / D2H could read the slot before N wrote it: the state of the chunk two steps earlier under N's key.

Now (no extra slots, enqueue-only host cost): such an op records an event on every fence stream (``_load_fence_streams``: forward / spill) at
issue -- chunk N+1 is not launched yet, so the event marks the end of chunk N -- the write stream waits on it and runs the stage copy itself, and
the fence streams wait on the stage-done event, so chunk N+1 cannot overwrite the state before its snapshot (N2's "after" direction kept).
An op without a state snapshot and without ``request_write_fence()`` is not fenced (eviction write-back drains stay free of a forward wait).

The streams are a recording double: every op lands on the current stream's timeline in issue order; the assertions read the ordering edges."""

from __future__ import annotations

import contextlib
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

from flliper.srt.mem_cache.hybrid_cache import hybrid_cache_controller as hcc  # noqa: E402
from flliper.srt.mem_cache.hicache_storage import PoolName, PoolTransfer  # noqa: E402


class _Stream:
    def __init__(self, name):
        self.name, self.ops = name, []

    def wait_event(self, ev):
        self.ops.append(("wait", ev))

    def wait_stream(self, other):
        self.ops.append(("wait_stream", other))

    def query(self):
        return True

    def synchronize(self):
        pass


class _DM:
    def __init__(self):
        self.cur = _Stream("schedule")
        dm = self

        class Event:
            def __init__(self, **kw):
                self.at = None

            def record(self, stream=None):
                s = stream if stream is not None else dm.cur
                self.at = (s, len(s.ops))
                s.ops.append(("record", self))

            def wait(self, stream=None):
                (stream if stream is not None else dm.cur).ops.append(("wait", self))

            def query(self):
                return True

            def synchronize(self):
                pass

        self.Event = Event

    def current_stream(self, device=None):
        return self.cur

    @contextlib.contextmanager
    def stream(self, s):
        prev, self.cur = self.cur, s
        try:
            yield
        finally:
            self.cur = prev


def _ctrl(monkeypatch, dm, fwd, state=True, fence_kv=False):
    monkeypatch.setattr(hcc, "device_module", dm)
    monkeypatch.setattr(hcc, "consume_gate", lambda *a, **k: True)
    monkeypatch.setattr(hcc.CacheOperation, "merge_ops", staticmethod(lambda ops: ops[0]))
    host_pool = types.SimpleNamespace(released=[])
    host_pool.snapshot_release = lambda tok, ev: host_pool.released.append((tok, ev))

    def snap(transfers):
        dm.cur.ops.append(("stage",))
        return transfers, [(host_pool, "tok")]

    def backup(*a, **k):
        dm.cur.ops.append(("d2h",))

    pool_host = types.SimpleNamespace(snapshot_mamba_transfers=snap, backup_from_device_indices=backup,
                                      backup_from_device_all_layer=backup, layout="layer_first")
    c = object.__new__(hcc.HybridCacheController)
    pts = [PoolTransfer(name=PoolName.MAMBA, device_indices=torch.tensor([3]), host_indices=torch.tensor([5]))] if state else []
    op = types.SimpleNamespace(host_indices=torch.tensor([7]), device_indices=torch.tensor([9]), pool_transfers=pts, node_ids=[1])
    c.write_queue = [op]
    c.ack_write_queue = []
    c.io_backend = "direct"
    c.mem_pool_host = pool_host
    c.mem_pool_device = object()
    c.write_stream = _Stream("write")
    c.load_fence_stream = fwd
    c._device_index_write_refusal = lambda op: ""
    c._dcp_kv_transfer_pairs = lambda h, d: (h, d)
    c.draft_tier_armed = lambda what: False
    c._record_transfer_indices_on_stream = lambda *a, **k: None
    if fence_kv:
        c.request_write_fence()
    return c


def _waited_after(stream, idx, on, after_pos):
    """True when ``stream`` has, before position ``idx``, a wait on an event recorded on ``on`` at or after ``after_pos``."""
    for kind, x in stream.ops[:idx]:
        if kind == "wait" and getattr(x, "at", None) is not None and x.at[0] is on and x.at[1] >= after_pos:
            return True
    return False


def _find(streams, op):
    for s in streams:
        for i, (kind, *_r) in enumerate(s.ops):
            if kind == op:
                return s, i
    raise AssertionError(f"{op} not issued")


def test_the_state_snapshot_waits_for_chunk_n_and_chunk_n_plus_1_waits_for_the_snapshot(monkeypatch):
    dm = _DM()
    fwd = _Stream("forward")
    fwd.ops.append(("chunk_N",))          # chunk N's forward is queued, not finished (the overlap scheduler's stash time)
    c = _ctrl(monkeypatch, dm, fwd, state=True)
    c.start_writing()
    s_stage, i_stage = _find([dm.cur, c.write_stream], "stage")
    assert _waited_after(s_stage, i_stage, fwd, 1), (s_stage.name, s_stage.ops)       # the snapshot is ordered after chunk N
    s_d2h, i_d2h = _find([dm.cur, c.write_stream], "d2h")
    assert s_d2h is c.write_stream and _waited_after(s_d2h, i_d2h, fwd, 1)
    # the forward stream waits for the snapshot before anything queued after this issue (chunk N+1)
    stage_done = [op[1] for op in fwd.ops if op[0] == "wait" and (x := op[1]) is not None and getattr(x, "at", None) and x.at[0] is s_stage and x.at[1] > i_stage]
    assert stage_done, fwd.ops


def test_new_kv_of_the_stashed_chunk_is_fenced_on_request_and_old_writes_are_not(monkeypatch):
    dm = _DM()
    fwd = _Stream("forward")
    fwd.ops.append(("chunk_N",))
    c = _ctrl(monkeypatch, dm, fwd, state=False, fence_kv=True)
    c.start_writing()
    s, i = _find([c.write_stream], "d2h")
    assert _waited_after(s, i, fwd, 1)
    # a plain write-back of an old node (no state snapshot, no request): no forward wait -- the eviction drain stays free
    dm2 = _DM()
    fwd2 = _Stream("forward")
    fwd2.ops.append(("chunk_N",))
    c2 = _ctrl(monkeypatch, dm2, fwd2, state=False, fence_kv=False)
    c2.start_writing()
    s2, i2 = _find([c2.write_stream], "d2h")
    assert not _waited_after(s2, i2, fwd2, 0)


def test_without_fence_streams_the_old_order_stays(monkeypatch):
    """No overlap scheduler (no fence stream registered): N2 as before -- the stage on the current stream, before start_event."""
    dm = _DM()
    c = _ctrl(monkeypatch, dm, None, state=True)
    c.start_writing()
    s, i = _find([dm.cur, c.write_stream], "stage")
    assert s is dm.cur
