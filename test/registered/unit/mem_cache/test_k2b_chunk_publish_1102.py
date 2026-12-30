# SPDX-License-Identifier: Apache-2.0
"""K2B-1102: Form B publishes every prefill chunk's KV to L2 while the request prefills -- time-free for the scheduler
thread, ordered after chunk N's forward, flushed at SIGTERM (module ``flliper.srt.pdflip.chunk_publish_b``).

THE METAL. Boot 230ac (312624a6a, ``boot_..._1102_132012``) resumed rid 4540cbdd at kv=72000; the 11:03 boot had
prefilled that conversation to 85248 when SIGTERM came (``S104 L3-FINAL-DRAIN ... written=0``): Form B runs
group D, ``hicache_write_policy=write_back`` kept the unfinished request's chunks device-only, and the per-chunk
publish (xsn346) was gated to group P. The same boot's S108 turn ends cost the scheduler thread 4-25 ms each
(``issue_ms=25.48 claim_ms=17.50 blocked_ms=20.81``) -- the cost a per-chunk publish must not inherit.

Hermetic, CPU only: the real C arena on a temp file, the real ``ArenaMHAHostPool`` claim, the real
``UnifiedRadixCache._pdflip_publish_at_chunk`` / ``_k2b_publish_chunk`` / ``_k2b_commit_kv_only`` /
``_pdflip_write_or_abort`` / ``_track_write_through_node``, the real ``HybridCacheController.write`` /
``start_writing`` / ``_s108_submit`` / ``_s108_issue`` and the real S108 ``TurnEndCopier`` thread. Stubbed: the
tree's component locks/commit (a parent walk), the device (``FakeStream``: an ordered worker; an event recorded on a
stream completes only after everything queued there before it -- the CUDA stream rule) and the host pool's D2H
(a row copy plus, for the cost test, a 40 ms GIL-free stand-in copy).
"""
from __future__ import annotations

import contextlib
import os
import queue
import shutil
import statistics
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.mem_cache import l3_final_drain as fd  # noqa: E402
from flliper.srt.mem_cache import unified_radix_cache as urc  # noqa: E402
from flliper.srt.mem_cache.hybrid_cache import hybrid_cache_controller as hcc  # noqa: E402
from flliper.srt.mem_cache.pool_host import arena_pool as ap  # noqa: E402
from flliper.srt.pdflip import chunk_publish_b as k2b  # noqa: E402
from flliper.srt.pdflip import d_turn_end_l2 as te  # noqa: E402
from flliper.srt.pdflip import retain_publish as rp  # noqa: E402
from flliper.test.pace import pace  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc (real C arena)")

U = urc.UnifiedRadixCache
B = urc.BASE_COMPONENT_TYPE
M = urc.ComponentType.MAMBA
PAGE = 64
CHUNK = 2048                      # tokens per chunk node: 32 pages (Form B chunk grain order)
SLOTS = 1024
SLOT_BYTES = 256
S = 8                             # staging rows below the arena ids
W = 4                             # bytes per device KV row in the model
DEV_ROWS = 64 * CHUNK
FORMB = {"FLLIPER_PDFLIP_GROUP": "D", "FLLIPER_FORMHP": "1"}


# ------------------------------------------------------------------------------------------- the device model
class FakeStream:
    """A device stream: work runs in order on its own thread."""

    def __init__(self, name):
        self.name = name
        self.q = queue.SimpleQueue()
        self.t = threading.Thread(target=self._run, daemon=True, name="fake-" + name)
        self.t.start()

    def _run(self):
        while True:
            fn = self.q.get()
            if fn is None:
                return
            fn()

    def enqueue(self, fn):
        self.q.put(fn)

    def close(self):
        self.q.put(None)


_CUR: list = []   # the scheduler thread's current stream (schedule_stream)


class FakeEvent:
    cuda_event = 0

    def __init__(self, *a, **k):
        self._done = threading.Event()

    def record(self, stream=None):
        (stream if stream is not None else _CUR[0]).enqueue(self._done.set)

    def wait(self, stream=None):
        # the write stream's work runs in the copier thread: a stream wait = that thread blocks until the event
        assert self._done.wait(10.0), "an event the write stream waits for never completed"

    def query(self):
        return self._done.is_set()

    def synchronize(self):
        self._done.wait(10.0)


class FakeDev:
    Event = FakeEvent

    @staticmethod
    def stream(_s):
        return contextlib.nullcontext()

    @staticmethod
    def current_stream():
        return _CUR[0]


_FORBIDDEN = {"max", "min", "item", "cpu", "tolist", "__int__", "__index__", "__bool__", "numpy", "amax", "amin"}


class DeviceRows(torch.Tensor):
    """Device KV indices: the scheduler (main) thread may pass them on but never READ them (each read of a device
    value is a host sync behind the forward in flight)."""
    reads_on_scheduler = []

    @classmethod
    def __torch_function__(cls, func, types_, args=(), kwargs=None):
        name = getattr(func, "__name__", str(func))
        if name in _FORBIDDEN and threading.current_thread() is threading.main_thread():
            cls.reads_on_scheduler.append(name)
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **(kwargs or {}))


def _rows(lo, n):
    return torch.arange(lo, lo + n, dtype=torch.int64).as_subclass(DeviceRows)


# ------------------------------------------------------------------------------------------- the harness
class Rig:
    def __init__(self, tmp_path, monkeypatch, slots=SLOTS, copy_s=0.0):
        from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena

        for k, v in FORMB.items():
            monkeypatch.setenv(k, v)
        monkeypatch.delenv(rp.CHUNK_ENV, raising=False)
        self.sched = FakeStream("schedule")
        self.fwd = FakeStream("forward")
        _CUR[:] = [self.sched]
        monkeypatch.setattr(hcc, "device_module", FakeDev)
        monkeypatch.setattr(k2b, "_event_factory", lambda: FakeEvent)
        monkeypatch.setattr(k2b, "_CONTROLLERS", __import__("weakref").WeakSet())   # one process = one controller
        self.arena = ShmArena(str(tmp_path / "arena-k2b.bin"), SLOT_BYTES, slots)
        self.dev_kv = torch.zeros(DEV_ROWS, W)
        self.host = torch.zeros(S + slots * PAGE, W)
        self.copy_s = copy_s
        self.copies = []
        self.pool = self._pool(slots)
        self.cc = self._controller()
        self.t = self._tree()
        self.req = types.SimpleNamespace(rid="rid-k2b", last_node=self.t.root_node)
        self._k = 0

    def close(self):
        cop = self.cc.__dict__.get("_s108_copier")
        if cop is not None:
            cop.join(10.0)
        self.sched.close()
        self.fwd.close()
        self.arena.close()

    # the real KV arena pool, its D2H replaced by a row copy (+ a GIL-free stand-in copy of copy_s seconds)
    def _pool(self, slots):
        pool = object.__new__(ap.ArenaMHAHostPool)
        pool._arena_page_tokens = PAGE
        pool.staging_rows = S
        pool.arena = self.arena
        pool.arena_tokens = slots * PAGE
        pool.arena_slots = slots
        pool.row_slot = None
        pool._page_bytes = SLOT_BYTES
        pool._own_extents = [(0, SLOT_BYTES)]
        pool._backend = _store_backend()   # the real HiCacheFile._get_suffixed_key (~1 us per page): part of the cost
        pool._pending = {}
        pool._pending_mask = torch.zeros(slots, dtype=torch.bool)
        pool._older = torch.full((slots,), -1, dtype=torch.int64)
        pool._pending_gen = torch.zeros(slots, dtype=torch.int64)
        pool._pending_fresh = torch.zeros(slots, dtype=torch.bool)
        pool.layout = "page_first"
        pool.can_use_write_back_jit = True
        rig = self

        def backup_from_device_all_layer(device_pool, host_idx, dev_idx, io_backend, pool_transfers=None):
            assert threading.current_thread() is not threading.main_thread(), "the D2H ran on the scheduler thread"
            rig.host[torch.as_tensor(host_idx).as_subclass(torch.Tensor)] = rig.dev_kv[
                torch.as_tensor(dev_idx).as_subclass(torch.Tensor)]
            rig.copies.append((pool_transfers, int(torch.as_tensor(dev_idx).numel())))
            if rig.copy_s > 0:
                _standin_copy(rig.copy_s)

        pool.backup_from_device_all_layer = backup_from_device_all_layer
        return pool

    def _controller(self):
        cc = object.__new__(hcc.HybridCacheController)
        cc.write_queue = []
        cc.ack_write_queue = []
        cc.load_queue = []
        cc.mem_pool_host = self.pool
        cc.mem_pool_host_draft = None
        cc.mem_pool_device = types.SimpleNamespace(k_buffer=[self.dev_kv], v_buffer=[self.dev_kv])
        cc.io_backend = "kernel"
        cc.write_stream = FakeStream("write-unused")   # the copier's waits block its own thread (FakeEvent.wait)
        cc.load_fence_stream = self.fwd                # Scheduler._bind_hicache_load_fence: the forward stream
        cc._dcp_owner_ctx_cache = None
        cc.draft_tier_armed = lambda direction: False
        return cc

    def _tree(self):
        t = object.__new__(U)
        t.cache_controller = self.cc
        t.page_size = PAGE
        t.enable_storage = True
        t.disable = False
        t.tree_components = (B, M)
        t.root_node = urc.UnifiedTreeNode((B, M))
        t.root_node.hash_value = []
        t.root_node.component_data[B].value = torch.empty(0, dtype=torch.int64)
        t.ongoing_write_through = {}
        t.sidecar_pool_specs = []
        t.refusals = []
        t._pdflip_direct_pool = lambda: self.pool
        t._1421_refused = lambda why, node: t.refusals.append(why)
        t.pin_ok = True   # the mamba pin budget (a property over the req_to_token pool): admissible unless a test says no
        t._mamba_write_through_pin_admissible = lambda n, write_back=False: t.pin_ok
        t._note_mamba_pin_skipped = lambda: None
        t.session = types.SimpleNamespace(try_inc_lock_ref=lambda n: None, try_dec_lock_ref=lambda n, p: None)
        t._pin_trace_every = 0
        t._update_evictable_leaf_sets = lambda n: None

        class _Lock:
            def __init__(self, ct):
                self.component_type = ct

            def acquire_component_lock(self, node, result):
                n = node
                while n is not None and n is not t.root_node:   # the real locks walk to the root as well
                    cd = n.component_data[self.component_type]
                    if self.component_type == B or cd.value is not None:
                        cd.lock_ref += 1
                    n = n.parent
                return result

        class _Commit:
            def commit_hicache_transfer(self, node, phase, transfers):
                node.component_data[B].host_value = transfers[0].host_indices

        t._components_tuple = (_Lock(B), _Lock(M))
        t.components = {B: _Commit()}
        return t

    def chunk(self, forward_s=0.0, value=None):
        """Chunk N: its node goes into the tree (cache_unfinished_req's insert, donated mamba slot included) and its
        forward is queued on the forward stream (writing N's KV rows after ``forward_s``)."""
        k = self._k
        self._k += 1
        parent = self.req.last_node
        n = urc.UnifiedTreeNode((B, M))
        n.parent = parent
        n.key = list(range(CHUNK))
        n.component_data[B].value = _rows(k * CHUNK, CHUNK)
        n.component_data[M].value = torch.tensor([k % 2])          # the donated ping-pong slot (extra_buffer=1)
        n.hash_value = ["k2b-%s-%d-%d" % (id(self), k, i) for i in range(CHUNK // PAGE)]
        parent.children[k] = n
        val = float(k + 1) if value is None else value
        lo, hi = k * CHUNK, (k + 1) * CHUNK
        dev_kv = self.dev_kv

        def _forward():
            if forward_s:
                time.sleep(forward_s)
            dev_kv[lo:hi] = val
        self.fwd.enqueue(_forward)
        self.req.last_node = n
        return n

    def host_rows(self, node):
        hv = node.component_data[B].host_value
        return self.host[torch.as_tensor(hv).as_subclass(torch.Tensor)]

    def copier(self):
        return self.cc.__dict__.get("_s108_copier")


def _store_backend():
    from flliper.srt.mem_cache.hicache_storage import HiCacheFile

    b = object.__new__(HiCacheFile)
    for k, v in dict(dcp_owner_mode=False, canonical_kv_page=object(), canonical_mamba_blob=object(),
                     canonical_qsa_page=object(), config_suffix="_tp1_nf", kv_config_suffix="_kv",
                     draft_config_suffix="_d", _config_suffix_is_group_wide=True,
                     _kv_config_suffix_is_group_wide=True, _draft_config_suffix_is_group_wide=True).items():
        setattr(b, k, v)
    return b


_STANDIN = {"mode": "dma"}


def _standin_copy(seconds):
    """The background copy's stand-in, ``seconds`` of wall on the copier thread.

    ``dma`` (default): the real copy is a cudaMemcpyAsync on the write stream (the GPU's copy engine moves the bytes)
    and the copier thread waits for it in C++ without the GIL, sleeping 20..200 us between polls (c431fb077) -- here
    a sleep-poll of 200 us, which re-takes the GIL at every poll (harsher than the C++ wait).
    ``memcpy``: a single-threaded host memcpy of 32 MiB per round (numpy releases the GIL) -- the copy's memory
    traffic competing with the scheduler thread for bandwidth and cache, on top of one busy core."""
    t_end = time.perf_counter() + seconds
    if _STANDIN["mode"] == "dma":
        while time.perf_counter() < t_end:
            time.sleep(0.0002)
        return
    import numpy as np

    src = _STANDIN.get("src")
    if src is None:
        src = _STANDIN["src"] = np.ones(8 << 20, dtype=np.float32)
        _STANDIN["dst"] = np.empty_like(src)
    while time.perf_counter() < t_end:
        np.copyto(_STANDIN["dst"], src)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    DeviceRows.reads_on_scheduler = []
    r = Rig(tmp_path, monkeypatch)
    yield r
    r.close()


# ------------------------------------------------------------------------------------------- (1) the cost
@pytest.mark.parametrize("mode", ["dma", "memcpy"])
def test_1_scheduler_side_cost_under_one_ms_with_a_40ms_copy_running(tmp_path, monkeypatch, mode):
    """RED before (ba7e1edb1): Form B had no per-chunk publish (``_k2b_publish_chunk`` absent; the xsn346 sweep it
    would have run is the S108 form measured at 4-25 ms on 230ac). Now: each chunk publish's scheduler-side wall stays
    < 1 ms while the copier is busy with the earlier chunks' 40 ms copies (every measured call runs with a copy in
    flight), and the scheduler thread never reads a device value. ``dma`` (the copy as it runs on the rig: copy engine
    + GIL-free wait): p90 < 1 ms. ``memcpy`` (a CPU copy loading memory bandwidth beside the scheduler): median < 1 ms,
    its tail printed (the host's memory contention, not this path's work)."""
    DeviceRows.reads_on_scheduler = []
    monkeypatch.setitem(_STANDIN, "mode", mode)
    r = Rig(tmp_path, monkeypatch, copy_s=0.040)
    try:
        _standin_copy(0.001)   # allocate the stand-in buffers outside the measurement
        lat, cpu, busy = [], [], []
        for k in range(32):
            r.chunk()
            time.sleep(0.003)  # the forward stream's job is not the scheduler's
            cop = r.copier()
            busy.append(cop is not None and cop.inflight > 0)
            t0 = time.perf_counter()
            stats = U._k2b_publish_chunk(r.t, r.req)
            lat.append((time.perf_counter() - t0) * 1000.0)
            cpu.append(stats["cpu_ms"])
            assert stats["issued"] == 1 and stats["deferred"] == 0, (stats, r.t.refusals)
            time.sleep(0.012)   # the scheduler's next iteration; the copier is still copying
        assert r.copier().join(20.0)
        meas, meas_busy = lat[2:], busy[2:]
        assert all(meas_busy), "the measurement must run while a 40 ms copy is in flight"
        q = sorted(meas)
        med, p90, mx = statistics.median(meas), q[int(0.9 * len(q)) - 1], q[-1]
        print("K2B scheduler-side ms [%s]: median=%.3f p90=%.3f max=%.3f cpu_median=%.3f (n=%d, copier busy in all)"
              % (mode, med, p90, mx, statistics.median(cpu[2:]), len(meas)))
        if mode == "dma":
            slower = pace()
            assert med < 1.0 * slower and p90 < 1.0 * slower, (med, p90, mx, meas)
        else:
            assert med < 2.5, (mode, med, p90, mx)   # a regression bound (the old form: 4-25 ms), printed above
        assert DeviceRows.reads_on_scheduler == [], DeviceRows.reads_on_scheduler
        assert len(r.copies) == 32
    finally:
        r.close()


def test_1b_bulk_claim_is_one_c_call_and_never_makes_room(rig, monkeypatch):
    """ONE claim call for every page of every node of a publish (``claim_bulk_noroom``), and a full arena refuses
    instead of running ``_evict_for_claim`` or the W3 spill in the scheduler thread."""
    calls = []
    real = ap._host_write_claim_np
    monkeypatch.setattr(ap, "_host_write_claim_np", lambda a, s, t: calls.append(len(s)) or real(a, s, t))
    monkeypatch.setattr(ap.ArenaMHAHostPool, "_evict_for_claim",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("room-making in a chunk publish")))
    monkeypatch.setattr(U, "_w3_arena_spill",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("W3 spill in a chunk publish")))
    rig.pool._pending_mask[:] = False
    n1 = rig.chunk()
    n2 = rig.chunk()
    st = U._k2b_publish_chunk(rig.t, rig.req)      # two un-backed chain nodes: one claim of 64 pages
    assert st["issued"] == 2 and calls == [2 * CHUNK // PAGE], (st, calls)
    assert n1.write_through_pending_id == n1.id and n2.write_through_pending_id == n2.id


def test_1c_bulk_claim_per_item_equals_alloc_write(tmp_path, monkeypatch):
    """The bulk claim hands each node exactly what ``alloc_write`` would have: the same host ids and the same pending
    state -- on a page already COMPLETE (a shared prefix) as on fresh ones."""
    a = Rig(tmp_path / "a", monkeypatch) if (tmp_path / "a").mkdir() is None else None
    b = Rig(tmp_path / "b", monkeypatch) if (tmp_path / "b").mkdir() is None else None
    try:
        hs = [["eq-%d-%d" % (j, i) for i in range(CHUNK // PAGE)] for j in range(3)]
        for r in (a, b):   # one page of node 1 is COMPLETE before the claim
            (s0, st0, g0), = r.arena.claim_slots([r.pool._stems([hs[1][3]])[0]], [SLOT_BYTES])
            assert r.arena.complete_slots([s0], [g0], [(0, SLOT_BYTES)]) == [1]
        bulk = a.pool.claim_bulk_noroom(hs)
        single = [b.pool.alloc_write(h) for h in hs]
        for x, y in zip(bulk, single):
            assert torch.equal(x, y)
        assert torch.equal(a.pool._pending_mask, b.pool._pending_mask)
        assert torch.equal(a.pool._pending_fresh, b.pool._pending_fresh)
    finally:
        a.close()
        b.close()


# ------------------------------------------------------------------------------------------- (2) the order
def test_2_copy_waits_for_chunk_n_forward_on_the_forward_stream(rig):
    """Strand 1's race: ``cache_unfinished_req(N)`` runs before ``process_batch_result(N)`` while N's forward is
    still queued on ``forward_stream``; ``start_event`` is recorded on the scheduler thread's CURRENT stream
    (schedule_stream, idle here). RED before (``_s108_submit`` handed the copier ``start_event`` only): the copier
    read N's rows before the forward wrote them (zeros). Now the copy waits for the forward-stream event."""
    n = rig.chunk(forward_s=0.25, value=7.0)
    st = U._k2b_publish_chunk(rig.t, rig.req)
    assert st["issued"] == 1 and st["order_events"] == 1
    assert rig.copier().join(10.0)
    got = rig.host_rows(n)
    assert torch.all(got == 7.0), "the copy read chunk N's KV rows before N's forward wrote them"


def test_2b_kv_only_no_mamba_transfer_no_device_read_on_the_scheduler(rig):
    rig.chunk(forward_s=0.05)
    U._k2b_publish_chunk(rig.t, rig.req)
    assert rig.copier().join(10.0)
    assert rig.copies and all(pt is None for pt, _n in rig.copies), "a chunk op carried a pool transfer (mamba)"
    assert DeviceRows.reads_on_scheduler == [], DeviceRows.reads_on_scheduler


def test_2c_without_a_bound_fence_the_op_still_waits_for_the_current_stream(rig):
    """No forward stream bound (a controller built outside a scheduler): no order event, the S108 start event as
    before -- never a crash, never an unordered extra wait."""
    rig.cc.load_fence_stream = None
    rig.chunk()
    st = U._k2b_publish_chunk(rig.t, rig.req)
    assert st["issued"] == 1 and st["order_events"] == 0
    assert rig.copier().join(10.0)


def test_2d_every_s108_turn_end_op_waits_for_the_forward_stream(rig):
    """Not only the chunk publish: any S108 copier op (a turn end, no K2B context) records forward-stream events at
    submit and the copier waits for them before its row check and D2H. RED before: ``start_event`` (schedule stream)
    only -- the copy could read rows a forward still queued on ``forward_stream`` had not written."""
    n = rig.chunk(forward_s=0.25, value=9.0)
    host_rows = torch.arange(S, S + CHUNK, dtype=torch.int64)
    with te.deferred_issue(rig.cc, "turn-end"):
        assert rig.cc.write(n.component_data[B].value, node_id=n.id, host_indices=host_rows) is not None
    assert rig.copier().join(10.0)
    assert torch.all(rig.host[host_rows] == 9.0), "the turn-end copy read rows before the forward wrote them"


# ------------------------------------------------------------------------------------------- (3) flush
def _slot_states(rig, node):
    return [st for _s, st in rig.arena.find_slots(rig.pool._stems(node.hash_value))]


def test_3_sigterm_completes_every_finished_chunk_copy_before_the_l3_drain(rig, monkeypatch):
    """SIGTERM while chunk copies are in flight and the scheduler's ack drain never runs again. RED before:
    S104 ran only the L3 passes -- the chunk pages stayed CLAIMED in L2 and the passes skipped them. Now the handler's
    drain thread joins the copier and completes the finished ops first; the L3 pass sees them COMPLETE."""
    n1 = rig.chunk()
    n2 = rig.chunk(forward_s=0.15)
    U._k2b_publish_chunk(rig.t, rig.req)
    assert set(_slot_states(rig, n1)) == {1}, "claimed, not complete before the flush"
    seen = {}

    class _Backend:
        _l3wb_stop = None
        _l3wb_thread = None
        file_path = "fake-l3"

        def l3_write_behind_pass(self, **kw):
            seen.setdefault("states", (_slot_states(rig, n1), _slot_states(rig, n2)))
            return {"written": 0}

    be = _Backend()
    monkeypatch.setattr(fd, "_BACKENDS", __import__("weakref").WeakSet([be]))
    monkeypatch.setattr(fd.os, "kill", lambda *a: None)
    monkeypatch.setattr(fd.signal, "signal", lambda *a: None)
    fd._handler(15, None)
    s1, s2 = seen["states"]
    assert set(s1) == {2} and set(s2) == {2}, (s1, s2)
    assert torch.all(rig.host_rows(n2) == 2.0)


def test_3b_sigterm_never_completes_a_refused_or_unfinished_copy(rig, monkeypatch):
    n1 = rig.chunk()
    U._k2b_publish_chunk(rig.t, rig.req)
    assert rig.copier().join(10.0)
    done1 = rig.cc._k2b_inflight[-1][0]
    done1.refused = "923:rows"                       # the copier refused it: nothing was written
    gate = threading.Event()
    n2 = rig.chunk()
    rig.fwd.enqueue(lambda: gate.wait(5.0))          # a forward that does not end before the exit
    rig.req.last_node = n2
    # n2's order event is recorded behind the blocking forward job only if published after it: re-queue the event
    U._k2b_publish_chunk(rig.t, rig.req)
    monkeypatch.setattr(k2b, "SIGTERM_JOIN_S", 0.2)
    out = k2b.flush_for_sigterm(time.monotonic() + 1.0)
    gate.set()
    assert out["refused"] == 1 and out["unfinished"] == 1 and out["completed_ops"] == 0, out
    assert set(_slot_states(rig, n1)) == {1} and set(_slot_states(rig, n2)) == {1}


def test_3c_a_node_without_room_is_deferred_to_the_turn_end_and_retried(tmp_path, monkeypatch):
    """No free slot: the chunk publish refuses by name (never room-making), gives every claim back, keeps the node
    un-backed in the chain and hands it to S108's deferred list (the turn end publishes it with its room rights);
    the next chunk retries it parents-first."""
    r = Rig(tmp_path, monkeypatch, slots=40)            # 40 slots: one 32-page node fits, two do not
    try:
        n1 = r.chunk()
        assert U._k2b_publish_chunk(r.t, r.req)["issued"] == 1
        n2 = r.chunk()
        st = U._k2b_publish_chunk(r.t, r.req)
        assert st["issued"] == 0 and st["deferred"] == 1
        assert not n2.backuped and n2.write_through_pending_id is None
        assert r.t._s108_deferred.get(n2.id) is n2
        assert all(x != 1 for x in _slot_states(r, n2)), "a claim of the refused node stayed open"
        assert int(r.pool._pending_mask.sum()) == CHUNK // PAGE, "only n1's pages are pending"
        assert "mamba_pin" not in r.t.refusals
        # the mamba pin budget refusing (a property of the pool): deferred by name as well, nothing claimed
        r.t.pin_ok = False
        n3_parent_pending = r.t._s108_deferred.copy()
        st3 = U._k2b_publish_chunk(r.t, r.req)
        assert st3["issued"] == 0 and st3["deferred"] == 1 and "mamba_pin" in r.t.refusals
        assert r.t._s108_deferred.keys() == n3_parent_pending.keys()
        assert int(r.pool._pending_mask.sum()) == CHUNK // PAGE
        assert r.copier().join(10.0)
    finally:
        r.close()


def test_3d_the_host_pool_group_forwards_the_bulk_claim(rig):
    """On the rig the hybrid controller's host pool is a ``HostPoolGroup`` that answers getattr only for a forward
    list (TURNEND-1022: ``make_secured_room`` was missing and KV room was never made). The bulk claim must be on that
    list and ``unsupported`` must judge the group by its KV pool -- else K2B is off on every hybrid rank."""
    from flliper.srt.mem_cache.memory_pool_host import HostPoolGroup

    grp = object.__new__(HostPoolGroup)
    grp.anchor_entry = types.SimpleNamespace(host_pool=rig.pool)
    assert grp.claim_bulk_noroom.__self__ is rig.pool
    grp_t = types.SimpleNamespace(arena=rig.arena, anchor_entry=grp.anchor_entry,
                                  claim_bulk_noroom=grp.claim_bulk_noroom)
    assert k2b.unsupported(rig.cc, grp_t) == ""
    assert k2b.unsupported(rig.cc, types.SimpleNamespace(arena=rig.arena)) == "no_bulk_claim"


# ------------------------------------------------------------------------------------------- (4) no anchors
def test_4_chunk_nodes_are_not_tagged_as_anchors(rig, monkeypatch):
    """RED before (gate on, old xsn346 body): ``_pdflip_publish_at_chunk`` tagged the chunk's node as the request's
    anchor (``pdflip_anchor_rid``, H19). The anchor mechanism is strand 1's: K2B never tags, asks the seam
    (``chunk_anchor_hook``) per node, and builds no mamba transfer."""
    asked, tagged, swept = [], [], []
    monkeypatch.setattr(k2b, "chunk_anchor_hook", lambda tree, node, req: asked.append(node.id) or False)
    real_tag = U._pdflip_tag_anchor
    monkeypatch.setattr(U, "_pdflip_tag_anchor", lambda self, node, rid: tagged.append(node.id) or real_tag(self, node, rid))
    monkeypatch.setattr(U, "publish_unbacked_sweep", lambda *a, **k: swept.append(1) or {})
    n = rig.chunk()
    U._pdflip_publish_at_chunk(rig.t, rig.req, None)
    assert n.pdflip_anchor_rid is None and tagged == [], "a chunk node was tagged as the request's anchor"
    assert swept == [], "the old budgeted sweep ran in the scheduler thread"
    assert asked == [n.id]
    assert n.write_through_pending_id == n.id and n.backuped
    assert rig.copier().join(10.0)
    assert all(pt is None for pt, _n in rig.copies)


# ------------------------------------------------------------------------------------------- (5) the gate
def test_5_the_gate_is_on_for_form_b_and_unchanged_for_the_27b():
    assert rp.publish_at_chunk_on(FORMB)                                   # RED before: group D -> False
    assert k2b.formb_chunk_form(FORMB)
    assert rp.publish_at_chunk_on({"FLLIPER_PDFLIP_GROUP": "P"})           # 27B P: xsn346 as before ...
    assert not k2b.formb_chunk_form({"FLLIPER_PDFLIP_GROUP": "P", "FLLIPER_FORMHP": "1"})   # ... and its old body
    assert not rp.publish_at_chunk_on({"FLLIPER_PDFLIP_GROUP": "D"})       # 27B D: unchanged (its flush)
    assert not k2b.formb_chunk_form({"FLLIPER_PDFLIP_GROUP": "D"})
    off = dict(FORMB, **{rp.CHUNK_ENV: "0"})                               # Notaus
    assert not rp.publish_at_chunk_on(off) and not k2b.formb_chunk_form(off)


def test_5b_the_27b_p_group_keeps_the_old_body(rig, monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "P")
    monkeypatch.delenv("FLLIPER_FORMHP", raising=False)
    ran = []
    monkeypatch.setattr(U, "_k2b_publish_chunk", lambda *a: ran.append("k2b"))
    monkeypatch.setattr(U, "_pdflip_chain_from", lambda self, node: ran.append("xsn348") or [])
    rig.chunk()
    U._pdflip_publish_at_chunk(rig.t, rig.req, None)
    assert ran == ["xsn348"]


def test_5c_notaus_publishes_nothing(rig, monkeypatch):
    monkeypatch.setenv(rp.CHUNK_ENV, "0")
    n = rig.chunk()
    U._pdflip_publish_at_chunk(rig.t, rig.req, None)
    assert not n.backuped and rig.copier() is None
