# SPDX-License-Identifier: Apache-2.0
"""formhp-sc-syncs-1104 v2 (plan v8 S-c; s3a-review-1104 3b (c); review sc-hw1-1104): the HiCache controller's row check
takes its existing no-sync branch in Form B through FLLIPER_FORMHP_CACHE_NOSYNC.

* ``HiCacheController._refuse_unaddressable_kv_rows``: ``int(rows.max())`` / ``int(rows.min())`` is a blocking D2H on the
  current stream for every write()/load() with KV rows. Behind a write walk's MAMBA-SNAPSHOT-FENCE (the current stream waits
  for each write op's D2H) the second write of a walk waits for the first one's copy. The P/D branch checks the bound ON THE
  DEVICE and reads the answer later from pinned memory (``_923_defer_bound_check``) -- identity rows only; owner-ruled pools
  keep the exact host refusal before the commit. The deferred bound is pinned at its edge (rows == cap is a hit).
* ``HiCacheController.move_indices`` is NOT opened by the Form-B switch (review MUSS-2): device indices there move the load
  path's host reads onto the load stream behind the forward fence. Its group branch (P/D) stays bit-equal, and the write
  stream keeps the permuted MAMBA indices alive across the WRITE-FENCE stage (review MUSS-1).

Danger direction: wrong index pairs / an index tensor freed before the stream that reads it (KV or Mamba state copied from
another row). CPU only (a CPU tensor that answers ``is_cuda`` stands in for a device tensor)."""

from __future__ import annotations

import contextlib
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.managers import cache_controller as cc_mod  # noqa: E402
from flliper.srt.managers import pdflip_p_overlap as pov  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

#: the variable by its literal name (the behaviour tests stay meaningful on a tree without the switch: red, not an error)
SWITCH = "FLLIPER_FORMHP_CACHE_NOSYNC"
GROUP_VARS = (pov.P_NOSYNC_ENV, pov.D_CACHE_NOSYNC_ENV)


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    for k in GROUP_VARS:
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


class _AsCuda(torch.Tensor):
    """A CPU tensor that answers ``is_cuda`` like a device tensor and counts the host reads a device tensor
    would pay as a D2H: ``.cpu()``, ``.max()``, ``.min()``."""

    reads = {"cpu": 0, "max": 0, "min": 0}

    @property
    def is_cuda(self):  # noqa: D401 - property override
        return True

    def cpu(self, *a, **k):
        _AsCuda.reads["cpu"] += 1
        return super().cpu(*a, **k).as_subclass(torch.Tensor)

    def max(self, *a, **k):
        _AsCuda.reads["max"] += 1
        return super().max(*a, **k)

    def min(self, *a, **k):
        _AsCuda.reads["min"] += 1
        return super().min(*a, **k)


def _reset_reads():
    for k in _AsCuda.reads:
        _AsCuda.reads[k] = 0


# ------------------------------------------------------------------ switch
def test_switch_defaults_on_and_zero_turns_it_off(clean_env):
    assert pov.FORMHP_CACHE_NOSYNC_ENV == SWITCH
    assert pov.formhp_cache_nosync_on() is True
    clean_env.setenv(SWITCH, "0")
    assert pov.formhp_cache_nosync_on() is False
    clean_env.setenv(SWITCH, "1")
    assert pov.formhp_cache_nosync_on() is True


def test_the_group_switch_itself_is_unchanged(clean_env):
    # the hybrid mapping write and the #924D note read cache_path_nosync_on alone -- Form B leaves them as they were
    assert pov.cache_path_nosync_on() is False
    clean_env.setenv(pov.D_CACHE_NOSYNC_ENV, "1")
    assert pov.cache_path_nosync_on() is True


# ------------------------------------------------------------------ row check
def _ctl(cap=4096, owner_ctx=None):
    deferred = []
    c = types.SimpleNamespace(deferred=deferred)
    c._kv_device_row_capacity = lambda: cap
    c._dcp_owned_device_rows = lambda d: (None, d)
    c._dcp_owner_ctx = lambda: owner_ctx
    c._923_defer_bound_check = lambda rows, cap_, where: deferred.append((rows.as_subclass(torch.Tensor).tolist(), cap_, where))
    return c


def _check(c, rows):
    return cc_mod.HiCacheController._refuse_unaddressable_kv_rows(c, rows, "write")


def test_form_b_defers_the_bound_check_to_the_device(clean_env):
    c = _ctl()
    _reset_reads()
    rows = torch.tensor([5, 4095, 17], dtype=torch.int64).as_subclass(_AsCuda)
    assert _check(c, rows) is False
    assert c.deferred == [([5, 4095, 17], 4096, "write")]
    assert _AsCuda.reads["max"] == 0 and _AsCuda.reads["min"] == 0  # no D2H on the current stream


def test_switch_off_reads_and_refuses_on_the_host(clean_env):
    clean_env.setenv(SWITCH, "0")
    c = _ctl()
    _reset_reads()
    assert _check(c, torch.tensor([5, 17], dtype=torch.int64).as_subclass(_AsCuda)) is False
    assert _check(c, torch.tensor([5, 4096], dtype=torch.int64).as_subclass(_AsCuda)) is True
    assert c.deferred == []
    assert _AsCuda.reads["max"] == 2 and _AsCuda.reads["min"] == 2
    assert c._unaddressable_kv_rows_refused == 1


def test_owner_ruled_pool_keeps_the_exact_refusal_before_the_commit(clean_env):
    # danger direction: a COMPACT pool's global slot must be refused before anything commits, never deferred
    c = _ctl(owner_ctx=(3, 0, 2))
    assert _check(c, torch.tensor([5, 9000], dtype=torch.int64).as_subclass(_AsCuda)) is True
    assert c.deferred == []
    assert c._unaddressable_kv_rows_refused == 1


def test_host_rows_keep_the_host_check(clean_env):
    c = _ctl()
    assert _check(c, torch.tensor([1, 4096], dtype=torch.int64)) is True
    assert c.deferred == []


def test_empty_rows_are_no_question(clean_env):
    c = _ctl()
    assert _check(c, torch.empty((0,), dtype=torch.int64).as_subclass(_AsCuda)) is False
    assert c.deferred == []


# ------------------------------------------------------------------ the deferred bound itself (review R1)
class _Ev:
    def record(self, *a, **k):
        pass

    def query(self):
        return True

    def synchronize(self):
        pass


def _real_defer(monkeypatch):
    from flliper.srt import formhp_capture_gate as cg

    monkeypatch.setattr(cg, "pinned_empty", lambda size, dtype, what="": torch.empty(size, dtype=dtype))  # no CUDA host alloc
    monkeypatch.setattr(cc_mod, "device_module", types.SimpleNamespace(Event=_Ev))
    c = types.SimpleNamespace()
    c._923_drain_deferred = types.MethodType(cc_mod.HiCacheController._923_drain_deferred, c)
    return c


@pytest.mark.parametrize("rows,hit", [([0, 4095], False), ([0, 4096], True), ([-1, 5], True), ([4095], False)])
def test_the_deferred_check_stops_exactly_at_the_pool_bound(clean_env, monkeypatch, rows, hit):
    c = _real_defer(monkeypatch)
    cc_mod.HiCacheController._923_defer_bound_check(c, torch.tensor(rows, dtype=torch.int64), 4096, "write")
    if hit:
        with pytest.raises(RuntimeError, match="#923"):
            c._923_drain_deferred()
    else:
        assert c._923_drain_deferred() == 1


# ------------------------------------------------------------------ move_indices (v2: NOT opened by the Form-B switch)
def _move(host, dev, monkeypatch):
    c = types.SimpleNamespace(io_backend="direct", mem_pool_host=types.SimpleNamespace(layout="layer_first"))
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: self)  # no CUDA on the desk
    _reset_reads()
    h, d = cc_mod.HiCacheController.move_indices(c, host.clone(), dev.clone().as_subclass(_AsCuda))
    return h.as_subclass(torch.Tensor), d, dict(_AsCuda.reads)


def test_form_b_switch_leaves_move_indices_on_the_host_path(clean_env):
    # review sc-hw1-1104 MUSS-2: device indices here would move the load path's host reads (arena guard min/max, the S36 disk
    # split, transfer_kv_direct) onto the load stream behind the forward fence -- Form B keeps the .cpu()
    host = torch.tensor([7, 3, 5], dtype=torch.int64)
    dev = torch.tensor([70, 30, 50], dtype=torch.int64)
    h, d, r = _move(host, dev, clean_env)
    assert r["cpu"] == 1
    assert not isinstance(d, _AsCuda)
    assert h.tolist() == [3, 5, 7] and d.as_subclass(torch.Tensor).tolist() == [30, 50, 70]


def test_the_group_branch_still_permutes_bit_equal(clean_env):
    g = torch.Generator().manual_seed(1104)
    for n in (1, 2, 7, 64, 4096, 51520):
        host = torch.randperm(n * 3, generator=g)[:n].to(torch.int64)
        dev = torch.randperm(n * 5, generator=g)[:n].to(torch.int64)
        clean_env.delenv(pov.D_CACHE_NOSYNC_ENV, raising=False)
        h0, d0, r0 = _move(host, dev, clean_env)
        clean_env.setenv(pov.D_CACHE_NOSYNC_ENV, "1")
        h1, d1, r1 = _move(host, dev, clean_env)
        assert r0["cpu"] == 1 and r1["cpu"] == 0
        d0, d1 = d0.as_subclass(torch.Tensor), d1.as_subclass(torch.Tensor)
        assert torch.equal(h0, h1) and torch.equal(d0, d1), f"pairs differ at n={n}"
        assert dict(zip(h1.tolist(), d1.tolist())) == dict(zip(host.tolist(), dev.tolist()))


def test_host_device_indices_never_take_the_branch(clean_env):
    c = types.SimpleNamespace(io_backend="direct", mem_pool_host=types.SimpleNamespace(layout="layer_first"))
    h, d = cc_mod.HiCacheController.move_indices(c, torch.tensor([7, 3, 5]), torch.tensor([70, 30, 50]))
    assert h.tolist() == [3, 5, 7] and d.tolist() == [30, 50, 70]


# ------------------------------------------------------------------ stream lifetime of permuted indices (review MUSS-1)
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


class _Dev(torch.Tensor):
    """A CPU tensor that answers ``is_cuda`` and logs ``record_stream``."""

    recorded: list = []

    @property
    def is_cuda(self):  # noqa: D401
        return True

    def record_stream(self, stream):
        _Dev.recorded.append((id(self), stream.name))


def test_permuted_state_indices_read_by_the_write_stream_stage_are_kept_alive_on_it(clean_env):
    """Under the group branch of move_indices (D-CACHE-NOSYNC) a write op that does not go out on the card permutes the MAMBA
    transfer's device indices into a FRESH tensor on the schedule stream; the WRITE-FENCE stage reads it on the write stream after
    the forward-fence wait, then replaces the transfer list -- it must be record_stream-ed on the write stream before that
    (review repro test_rv_cache_nosync_stage_1104, Strom-Double of test_write_fence_overlap_1102)."""
    from flliper.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
    from flliper.srt.mem_cache.hybrid_cache import hybrid_cache_controller as hcc

    mp = clean_env
    mp.setenv(pov.D_CACHE_NOSYNC_ENV, "1")
    mp.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: self)
    dm = _DM()
    fwd = _Stream("forward")
    fwd.ops.append(("chunk_N",))
    mp.setattr(hcc, "device_module", dm)
    mp.setattr(hcc, "consume_gate", lambda *a, **k: True)
    mp.setattr(hcc.CacheOperation, "merge_ops", staticmethod(lambda ops: ops[0]))
    read_on = {}
    host_pool = types.SimpleNamespace(snapshot_release=lambda tok, ev: None)

    def snap(transfers):
        out = []
        for t in transfers:
            read_on[id(t.device_indices)] = dm.cur.name
            out.append(PoolTransfer(name=t.name, host_indices=t.host_indices,
                                    device_indices=torch.tensor([0], dtype=torch.int64).as_subclass(_Dev)))
        return out, [(host_pool, "tok")]

    pool_host = types.SimpleNamespace(snapshot_mamba_transfers=snap, backup_from_device_indices=lambda *a, **k: None,
                                      backup_from_device_all_layer=lambda *a, **k: None, layout="layer_first")
    c = object.__new__(hcc.HybridCacheController)
    pts = [PoolTransfer(name=PoolName.MAMBA, device_indices=torch.tensor([11, 3], dtype=torch.int64).as_subclass(_Dev),
                        host_indices=torch.tensor([9, 5], dtype=torch.int64))]
    op = types.SimpleNamespace(host_indices=torch.tensor([70, 50], dtype=torch.int64),
                               device_indices=torch.tensor([90, 30], dtype=torch.int64).as_subclass(_Dev),
                               pool_transfers=pts, node_ids=[1])
    c.write_queue = [op]
    c.ack_write_queue = []
    c.io_backend = "direct"
    c.mem_pool_host = pool_host
    c.mem_pool_device = object()
    c.write_stream = _Stream("write")
    c.load_fence_stream = fwd
    c._device_index_write_refusal = lambda op: "kv:staging_rows"
    c._dcp_kv_transfer_pairs = lambda h, d: (h, d)
    c.draft_tier_armed = lambda what: False
    _Dev.recorded = []
    c.start_writing()
    (rid, stream_name), = read_on.items()
    assert stream_name == "write", read_on
    assert rid != id(pts[0].device_indices), "the group branch did not permute"
    assert (rid, "write") in _Dev.recorded, f"permuted MAMBA indices read on the write stream, never record_stream-ed: {_Dev.recorded}"
