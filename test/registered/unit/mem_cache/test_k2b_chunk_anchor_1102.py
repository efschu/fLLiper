# SPDX-License-Identifier: Apache-2.0
"""L3ANCHOR-1102: Form B chunk nodes on the 16k GRID carry a mamba anchor -- the tree's donated GDN slot D2H'd per layer
behind chunk N's forward, claimed from free arena room only, no extra VRAM slot, the scheduler thread only enqueues.

Builds on 26a8d4108 (savepath: per-chunk KV publish, S108 copier, forward-stream order events, ``chunk_anchor_hook`` seam
that answered False) and 46a753d9a / 4443c8c19 (the finite gate selects state blobs by stem kind; the D2H funnel
``backup_from_device_all_layer`` carries the device finite check -- unchanged here: the anchor rides that funnel).

Hermetic, CPU only, on the harness of ``test_k2b_chunk_publish_1102`` (real C arenas on temp files, the real
``_k2b_publish_chunk`` / ``_k2b_commit_kv_only`` / ``_k2b_anchor_claim``, the real ``HybridCacheController.write`` /
``_s108_submit`` / ``_s108_issue`` and the real S108 ``TurnEndCopier`` thread). Stubbed: the mamba component's commit and
the pool-transfer resolver, and the D2H itself (a row copy that reads the node's donated state slot).
"""
from __future__ import annotations

import os
import statistics
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_k2b_chunk_publish_1102 as base  # noqa: E402
from flliper.srt.mem_cache import l3_anchor_policy as ap  # noqa: E402
from flliper.srt.mem_cache.pool_host import arena_pool as arena_pool_mod  # noqa: E402
from flliper.srt.pdflip import chunk_publish_b as k2b  # noqa: E402
from flliper.test.pace import pace  # noqa: E402

pytestmark = pytest.mark.skipif(base.shutil.which("gcc") is None, reason="needs gcc (real C arena)")

U, B, M = base.U, base.B, base.M
CHUNK, PAGE = base.CHUNK, base.PAGE
SPACING = 4 * CHUNK          # 8192: an anchor on every 4th chunk (16384 with the production chunk grain is the same rule)
STATE_ROWS = 64


class ARig(base.Rig):
    """The base rig plus a mamba arena pool (real C arena claim), the node's donated state slot on the 'device'
    (written by chunk N's forward on the forward stream) and a D2H that reads it on the copier thread."""

    def __init__(self, tmp_path, monkeypatch, mamba_slots=64, copy_s=0.0):
        from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena

        monkeypatch.setenv(ap.SPACING_ENV, str(SPACING))
        super().__init__(tmp_path, monkeypatch, copy_s=copy_s)
        monkeypatch.setattr(k2b, "_TREES", __import__("weakref").WeakSet())   # one process = one tree
        self.marena = ShmArena(str(tmp_path / "arena-mamba.bin"), 512, mamba_slots)
        self.state_dev = torch.zeros(STATE_ROWS, 4)      # the device mamba pool rows (donated slots)
        self.state_host = torch.zeros(base.S + mamba_slots, 4)
        self.mp = self._mamba_pool(mamba_slots)
        self.aborted, self.state_copies, self.room = [], [], True
        t = self.t
        t._pdflip_mamba_pool = lambda: self.mp
        t._s108_anchor_deferred = {}
        t._pdflip_direct_mamba_rows = {}
        rig = self

        class _MambaComp:
            def build_hicache_transfers(self, node, phase, **kw):
                v = node.component_data[M].value
                return None if v is None else [urc_PoolTransfer(name=base.urc.PoolName.MAMBA, device_indices=v)]

            def commit_hicache_transfer(self, node, phase, transfers=()):
                node.component_data[M].host_value = transfers[0].host_indices.clone()

        t.components[M] = _MambaComp()
        t._anchor_l3_track = None
        self.tracked = []
        monkeypatch.setattr(U, "_anchor_l3_track", lambda tree, mp, mrows, node: rig.tracked.append(node.id))
        self.cc._resolve_pool_transfers_allocation = lambda extra, **kw: list(extra or ()) or None
        # the KV pool's D2H also reads the donated state slot when a MAMBA transfer rides the op
        kv_backup = self.pool.backup_from_device_all_layer

        def backup(device_pool, host_idx, dev_idx, io_backend, pool_transfers=None):
            kv_backup(device_pool, host_idx, dev_idx, io_backend, pool_transfers=pool_transfers)
            for x in pool_transfers or ():
                if x.name == base.urc.PoolName.MAMBA:
                    hi = torch.as_tensor(x.host_indices).as_subclass(torch.Tensor) - base.S
                    di = torch.as_tensor(x.device_indices).as_subclass(torch.Tensor)
                    rig.state_host[hi + base.S] = rig.state_dev[di]
                    rig.state_copies.append((int(hi[0]), int(di[0])))

        self.pool.backup_from_device_all_layer = backup

    def _mamba_pool(self, slots):
        pool = object.__new__(arena_pool_mod.ArenaMHAHostPool)
        pool._arena_page_tokens = 1
        pool.staging_rows = base.S
        pool.arena = self.marena
        pool.arena_tokens = slots
        pool.arena_slots = slots
        pool.row_slot = None
        pool._page_bytes = 512
        pool._own_extents = [(0, 512)]
        pool._backend = base._store_backend()
        pool._pending = {}
        pool._pending_mask = None   # as ArenaMambaPoolHost: one state per node, the dict path (not the vectorised KV claim)
        pool.layout = "page_first"
        rig = self
        real_alloc = arena_pool_mod.ArenaMHAHostPool.alloc_write
        pool.claims = []
        pool.alloc_write = lambda hashes: (pool.claims.append(list(hashes)), real_alloc(pool, hashes))[1]
        real_abort = arena_pool_mod.ArenaMHAHostPool.abort_write
        pool.abort_write = lambda rows: (rig.aborted.append(rows.clone()), real_abort(pool, rows))[1]
        real_probe = arena_pool_mod.ArenaMHAHostPool.claim_needs_room
        pool.claim_needs_room = lambda hashes: (not rig.room) or real_probe(pool, hashes)
        return pool

    def close(self):
        super().close()
        self.marena.close()

    def chunk(self, forward_s=0.0, value=None):
        """The base chunk, plus its donated state: slot ``k`` of the device state pool, written by N's forward."""
        k = self._k
        n = super().chunk(forward_s=forward_s, value=value)
        n.component_data[M].value = torch.tensor([k])
        val = float(k + 1) if value is None else value
        state_dev = self.state_dev

        def _state_write():
            if forward_s:
                time.sleep(forward_s)
            state_dev[k] = val + 100.0

        self.fwd.enqueue(_state_write)
        return n


urc_PoolTransfer = base.urc.PoolTransfer


@pytest.fixture(autouse=True)
def _clean_book():
    ap.BOOK.__init__()
    yield
    ap.BOOK.__init__()      # the process-wide lineage book must not leak into other tests' stores


@pytest.fixture
def arig(tmp_path, monkeypatch):
    base.DeviceRows.reads_on_scheduler = []
    r = ARig(tmp_path, monkeypatch)
    yield r
    r.close()


def _publish_chunks(r, n, forward_s=0.0):
    """n chunks, each published when it is stashed (the scheduler's cache_unfinished_req); returns the stats and nodes."""
    out, nodes = [], []
    for _ in range(n):
        nodes.append(r.chunk(forward_s=forward_s))
        out.append(U._k2b_publish_chunk(r.t, r.req))
    return out, nodes


# ------------------------------------------------------------------------------------------------- (1) the grid
def test_1_the_hook_answers_true_on_the_grid_only(arig):
    """RED before (26a8d4108): ``chunk_anchor_hook`` was ``return False`` -- no chunk node was ever an anchor. Now: the
    first chunk end >= spacing past the request's last anchor, then spacing past that one."""
    stats, nodes = _publish_chunks(arig, 12)
    assert arig.copier().join(10.0)
    depths = [CHUNK * (i + 1) for i in range(12)]
    anchored = [d for d, n in zip(depths, nodes) if n.component_data[M].host_value is not None]
    assert anchored == [SPACING, 2 * SPACING, 3 * SPACING], anchored
    assert sum(s.get("anchors", 0) for s in stats) == 3
    assert [s["issued"] for s in stats] == [1] * 12        # every chunk's KV went out regardless


def test_1b_a_resumed_request_counts_from_its_resume_anchor(arig):
    """The first chunk node of a request that resumed at depth m starts at m: the grid counts from there, not from 0."""
    arig.req.last_node = n0 = base.urc.UnifiedTreeNode((B, M))
    n0.parent, n0.key = arig.t.root_node, list(range(5 * CHUNK))
    n0.hash_value = ["x"]                                         # the resume anchor's node, 5 chunks deep, already backed
    n0.component_data[B].host_value = torch.tensor([0])
    n0.component_data[B].value = base._rows(0, 1)
    arig.t.root_node.children["r"] = n0
    arig._k = 5
    _, nodes = _publish_chunks(arig, 8)
    assert arig.copier().join(10.0)
    got = [(5 + i + 1) * CHUNK for i, n in enumerate(nodes) if n.component_data[M].host_value is not None]
    assert got == [(5 + 4) * CHUNK, (5 + 8) * CHUNK] and (5 + 4) * CHUNK - 5 * CHUNK == SPACING, got


def test_1c_spacing_zero_and_the_notaus_switch_issue_no_anchor(arig, monkeypatch):
    monkeypatch.setenv(ap.SPACING_ENV, "0")
    _, nodes = _publish_chunks(arig, 9)
    assert all(n.component_data[M].host_value is None for n in nodes)
    monkeypatch.setenv(ap.SPACING_ENV, str(SPACING))
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_ANCHOR", "0")
    r2 = arig
    r2.req.last_node = r2.t.root_node
    r2.req = types.SimpleNamespace(rid="rid-2", last_node=r2.t.root_node)
    _, nodes2 = _publish_chunks(r2, 9)
    assert all(n.component_data[M].host_value is None for n in nodes2)


# ------------------------------------------------------------------------------------ (2) the D2H at the chunk end
def test_2_the_state_copy_waits_for_chunk_n_forward_and_reads_the_nodes_own_donated_slot(arig):
    """The donated slot is written by chunk N's forward on ``forward_stream`` (here 0.25 s late); the anchor's D2H rides
    the same S108 op behind the order events. RED if the events were missing (see the mutant below); the transfer's
    device indices ARE the node's own donated slot (no snapshot slot, no staging copy = no extra VRAM)."""
    _publish_chunks(arig, 3)
    n4 = arig.chunk(forward_s=0.25)                          # the grid chunk, its forward late
    st = U._k2b_publish_chunk(arig.t, arig.req)
    assert st["anchors"] == 1 and st["order_events"] == 1, st
    assert arig.copier().join(10.0)
    mhv = n4.component_data[M].host_value
    assert mhv is not None
    slot = int(mhv[0]) - base.S
    assert torch.all(arig.state_host[base.S + slot] == 3 + 1 + 100.0), "the copy read the donated slot before N's forward wrote it"
    anchored = [x for x in arig.state_copies]
    assert anchored and anchored[-1][1] == 3, "the D2H did not read the node's own donated slot"
    # the transfer object that rode the op carries the node's own device value, by identity
    mam = [pt for pt, _n in arig.copies if pt and any(x.name == base.urc.PoolName.MAMBA for x in pt)]
    assert len(mam) == 1 and mam[0][0].device_indices is n4.component_data[M].value
    assert base.DeviceRows.reads_on_scheduler == []


def test_2b_mutant_without_the_order_events_the_state_copy_is_stale(arig, monkeypatch):
    """Sensitivity of 2: with the forward-stream events disabled the copier reads the slot before the slow forward
    wrote it -- the test above would fail, so it does measure the ordering."""
    _publish_chunks(arig, 3)
    monkeypatch.setattr(k2b, "record_order_events", lambda cc: ())
    n4 = arig.chunk(forward_s=0.25)
    # the S108 submit falls back to its own _write_fence_events: disable it too -- the op then has only start_event
    monkeypatch.setattr(type(arig.cc), "_write_fence_events", lambda self: ())
    st = U._k2b_publish_chunk(arig.t, arig.req)
    assert st["anchors"] == 1
    assert arig.copier().join(10.0)
    slot = int(n4.component_data[M].host_value[0]) - base.S
    assert not torch.all(arig.state_host[base.S + slot] == 3 + 1 + 100.0)


# ------------------------------------------------------------------------------------------ (3) no room, aborts
def test_3_no_free_arena_room_is_kv_only_named_and_retried_at_the_next_grid_chunk(arig):
    """Never room-making in the scheduler thread: the claim probe says no room -> the node goes KV-only, is named in
    ``_s108_anchor_deferred`` (the turn end's anchor-only path retries it), ``alloc_write`` was not called, the request's
    mark is given back, and the next chunk (still >= spacing past the last anchor) asks again."""
    arig.room = False
    stats, nodes = _publish_chunks(arig, 4)
    assert stats[3]["issued"] == 1 and stats[3].get("anchors", 0) == 0 and stats[3]["anchor_deferred"] == 1
    assert arig.t._s108_anchor_deferred.get(nodes[3].id) is nodes[3]
    assert arig.mp.claims == [], "an anchor claim ran without room"
    assert nodes[3].component_data[M].host_value is None
    arig.room = True
    n5 = arig.chunk()
    st = U._k2b_publish_chunk(arig.t, arig.req)
    assert st["anchors"] == 1, st                              # retried at the very next chunk end
    assert arig.copier().join(10.0)
    assert n5.component_data[M].host_value is not None and len(arig.mp.claims) == 1


def test_3b_a_refused_write_gives_the_anchor_rows_back_with_the_kv_claim(arig):
    _publish_chunks(arig, 3)
    n4 = arig.chunk()
    arig.cc.write = lambda *a, **k: None                      # the controller refuses the op
    st = U._k2b_publish_chunk(arig.t, arig.req)
    assert st["issued"] == 0 and st.get("anchors", 0) == 0
    assert len(arig.aborted) == 1 and arig.t._pdflip_direct_mamba_rows == {}, "the anchor's arena rows leaked"
    assert arig.mp._pending == {}
    assert n4.component_data[M].host_value is None
    # the request's mark was given back (no anchor yet: its start, 0): the node is retried next chunk
    assert getattr(arig.req, k2b.ANCHOR_LAST_ATTR) == 0


def test_3c_a_node_without_a_donated_state_is_kv_only_and_does_not_burn_the_grid_slot(arig):
    _publish_chunks(arig, 3)
    n4 = arig.chunk()
    n4.component_data[M].value = None                          # the mamba donation was declined: a tombstone node
    st = U._k2b_publish_chunk(arig.t, arig.req)
    assert st["issued"] == 1 and st.get("anchors", 0) == 0 and arig.mp.claims == []
    n5 = arig.chunk()
    assert U._k2b_publish_chunk(arig.t, arig.req)["anchors"] == 1
    assert arig.copier().join(10.0)
    assert n5.component_data[M].host_value is not None


def test_3d_a_chain_with_two_due_nodes_takes_one_anchor(arig):
    """Two un-backed chain nodes both past the grid in one publish (an earlier chunk deferred): one anchor, not two."""
    arig.room = True
    n1 = arig.chunk()
    arig.t._s108_deferred = {}
    # publish nothing for chunks 1..5 (simulate deferred), then publish once over the whole chain
    nodes = [n1] + [arig.chunk() for _ in range(5)]
    st = U._k2b_publish_chunk(arig.t, arig.req)
    assert st["nodes"] == 6 and st["issued"] == 6 and st["anchors"] == 1, st
    assert arig.copier().join(10.0)
    assert [n.component_data[M].host_value is not None for n in nodes].count(True) == 1


# ------------------------------------------------------------------------------- (4) the scheduler-side cost
def _measure_chunks(tmp_path, monkeypatch, spacing, n=32):
    monkeypatch.setenv(ap.SPACING_ENV, str(spacing))
    r = ARig(tmp_path, monkeypatch, mamba_slots=64, copy_s=0.040)
    monkeypatch.setenv(ap.SPACING_ENV, str(spacing))
    try:
        base._standin_copy(0.001)
        lat, cpu, anch, busy = [], [], 0, []
        for k in range(n):
            r.chunk()
            time.sleep(0.003)
            cop = r.copier()
            busy.append(cop is not None and cop.inflight > 0)
            t0 = time.perf_counter()
            st = U._k2b_publish_chunk(r.t, r.req)
            lat.append((time.perf_counter() - t0) * 1000.0)
            cpu.append(st["cpu_ms"])
            anch += st.get("anchors", 0)
            assert st["issued"] == 1, (k, st, r.t.refusals)
            time.sleep(0.012)
        assert r.copier().join(20.0)
        assert all(busy[2:]), "the measurement must run while a 40 ms copy is in flight"
        assert base.DeviceRows.reads_on_scheduler == []
        q = sorted(lat[2:])
        return (statistics.median(q), q[int(0.9 * len(q)) - 1], q[-1], anch, len(r.state_copies),
                statistics.median(cpu[2:]))
    finally:
        r.close()


def test_4_scheduler_side_cost_of_an_anchor_chunk_with_a_40ms_copy_running(tmp_path, monkeypatch):
    """The scheduler-side cost of a chunk publish (26a8d4108: < 1 ms, KV only) with an anchor on EVERY chunk (worst case:
    probe + a REAL C arena claim + the transfer build + the extra commit), the copier busy with the earlier 40 ms copies
    in every measured chunk, no device value read on the scheduler thread. The host is shared (other seats' load moves
    the WALL numbers 2-5x between runs), so the bound is on the scheduler thread's own CPU time (``thread_time``, what
    the publish costs the thread when it runs): median of the anchor chunks < 1 ms AND its excess over the same loop
    without anchors < 0.5 ms; wall median / p90 / max are printed. In production an anchor lands every ~16k tokens (every
    4th-5th chunk), the other chunks cost what they did."""
    base.DeviceRows.reads_on_scheduler = []
    offs, ons = [], []
    for i in range(3):   # best of three: a shared, loaded host inflates single runs 2-3x
        (tmp_path / ("off%d" % i)).mkdir()
        (tmp_path / ("on%d" % i)).mkdir()
        offs.append(_measure_chunks(tmp_path / ("off%d" % i), monkeypatch, 10 ** 9))
        ons.append(_measure_chunks(tmp_path / ("on%d" % i), monkeypatch, CHUNK))
    off = min(offs, key=lambda x: x[5])
    on = min(ons, key=lambda x: x[5])
    print("L3ANCHOR scheduler-side per chunk, KV only: cpu_median=%.3f ms | wall median=%.3f p90=%.3f max=%.3f || anchor on "
          "EVERY chunk: cpu_median=%.3f ms | wall median=%.3f p90=%.3f max=%.3f (best of 3 runs, n=30 each, copier busy in all; anchors=%d, "
          "state D2H ops=%d)" % (off[5], off[0], off[1], off[2], on[5], on[0], on[1], on[2], on[3], on[4]))
    assert off[3] == 0 and on[3] == 32 and on[4] == 32
    slower = pace()
    assert on[5] < 1.0 * slower, on
    assert on[5] - off[5] < 0.5 * slower, (off, on)


def test_5_no_snapshot_slot_no_staging_copy_in_the_chunk_anchor_path(arig, monkeypatch):
    """No extra VRAM: the anchor path never takes the N2 snapshot (``snapshot_mamba_transfers`` / ``snapshot_rows``,
    which allocate a staging buffer on the card) -- the donated slot itself is the D2H source."""
    called = []
    for name in ("snapshot_mamba_transfers", "snapshot_rows"):
        setattr(arig.pool, name, lambda *a, _n=name, **k: called.append(_n))
    _publish_chunks(arig, 8)
    assert arig.copier().join(10.0)
    assert called == []
    import inspect

    import ast
    import textwrap

    for fn in (U._k2b_anchor_claim, U._k2b_commit_kv_only):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {
            n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert not (names & {"snapshot_rows", "snapshot_mamba_transfers", "empty", "zeros", "index_select"}), fn.__name__


# ----------------------------------------------------------------------------- (6) review 50 (e): the gate
def test_6_a_tp_group_form_never_uses_the_chunk_anchor_path(arig, monkeypatch):
    """(e) the chunk anchor / stop anchor are Form B host-rank only (attention TP 1): with ``tp_world_size`` 2 the hook
    answers False, ``claim_needs_room`` / ``alloc_write`` of the mamba pool are never called, nothing is pinned."""
    assert k2b.chunk_anchor_form(arig.t) is True
    arig.t.tp_world_size = 2
    assert k2b.chunk_anchor_form(arig.t) is False
    probed = []
    real = arig.mp.claim_needs_room
    arig.mp.claim_needs_room = lambda h: probed.append(h) or real(h)
    stats, nodes = _publish_chunks(arig, 10)
    assert arig.copier().join(10.0)
    assert all(n.component_data[M].host_value is None for n in nodes)
    assert probed == [] and arig.mp.claims == [] and sum(s.get("anchors", 0) for s in stats) == 0
    assert all(s["issued"] == 1 for s in stats)           # the KV publish itself is unchanged
    assert U._k2b_stop_anchors(arig.t, time.monotonic() + 1.0)["candidates"] == 0
    # a non-Form-B environment (27B group P) is off as well
    arig.t.tp_world_size = 1
    assert k2b.chunk_anchor_form(arig.t, {"FLLIPER_PDFLIP_GROUP": "P", "FLLIPER_FORMHP": "1"}) is False
    assert k2b.chunk_anchor_form(arig.t, {"FLLIPER_PDFLIP_GROUP": "D"}) is False


# ------------------------------------------------------------------------- (7) hard protection follows the request
def test_7_the_newest_anchor_of_a_running_request_is_pinned_until_it_finishes(arig):
    _, nodes = _publish_chunks(arig, 9)
    assert arig.copier().join(10.0)
    a1, a2 = nodes[3], nodes[7]                              # the grid anchors at 4 and 8 chunks
    bk = ap.BOOK
    assert a1.component_data[M].host_value is not None and a2.component_data[M].host_value is not None
    assert bk.hard_protected(a2.hash_value[-1]) and not bk.hard_protected(a1.hash_value[-1])
    assert bk._recs[a2.hash_value[-1]].prev == a1.hash_value[-1]          # the lineage is the request's path
    U._l3anchor_release(arig.t, arig.req)                                 # cache_finished_req's first line
    assert not bk.hard_protected(a2.hash_value[-1]) and bk.protected(a2.hash_value[-1])   # a plain leaf now


def test_7b_the_resume_anchor_is_pinned_at_the_first_chunk(arig):
    """A request resumed from an L3 anchor at depth m: that anchor is its deepest until it makes a new one."""
    ap.BOOK.note("resume-h", 5 * CHUNK, None)
    arig.req.last_node = n0 = base.urc.UnifiedTreeNode((B, M))
    n0.parent, n0.key, n0.hash_value = arig.t.root_node, list(range(5 * CHUNK)), ["resume-h"]
    n0.component_data[B].host_value = torch.tensor([0])
    arig.t.root_node.children["r"] = n0
    arig._k = 5
    _publish_chunks(arig, 1)
    assert ap.BOOK.hard_protected("resume-h")


# ------------------------------------------------------------------------------- (8) the stop anchor
def test_8_a_stop_writes_one_anchor_at_the_current_chunk_end_of_every_request_in_prefill(arig, monkeypatch):
    """(c) SIGTERM during a prefill whose last chunk is not on the grid: the S104 pre-drain writes ONE anchor at that
    chunk end through the same copier funnel (order events, the D2H reads the donated slot after N's forward), completes
    the arena slot, and the L3 pass finds it COMPLETE -- a stop loses one chunk again, not up to 16k tokens. RED before
    (the pre-drain completed KV ops only): the chunk's anchor slot does not exist at the L3 pass."""
    from flliper.srt.mem_cache import l3_final_drain as fd

    _, nodes = _publish_chunks(arig, 5)                      # anchor at chunk 4; chunk 5 is KV only
    last = arig.chunk(forward_s=0.15)                        # chunk 6, its forward still running at the stop
    U._k2b_publish_chunk(arig.t, arig.req)
    assert last.component_data[M].host_value is None          # not on the grid: KV only
    stems = arig.mp._stems(last.hash_value[-1:])
    assert [st for _s, st in arig.marena.find_slots(stems)] == [0], "an anchor slot existed before the stop"
    seen = {}

    class _Backend:
        _l3wb_stop = None
        _l3wb_thread = None
        file_path = "fake-l3"

        def l3_write_behind_pass(self, **kw):
            seen.setdefault("st", [st for _s, st in arig.marena.find_slots(stems)])
            seen.setdefault("row", arig.state_host[base.S + int(arig.marena.find_slots(stems)[0][0])].clone())
            return {"written": 0}

    be = _Backend()
    monkeypatch.setattr(fd, "_BACKENDS", __import__("weakref").WeakSet([be]))
    monkeypatch.setattr(fd.os, "kill", lambda *a: None)
    monkeypatch.setattr(fd.signal, "signal", lambda *a: None)
    fd._handler(15, None)
    assert seen["st"] == [2], seen                              # COMPLETE when the L3 pass runs
    assert torch.all(seen["row"] == 6 + 100.0), "the stop anchor read the donated slot before chunk 6's forward wrote it"
    assert last.id not in arig.t._pdflip_direct_mamba_rows      # (the grid anchor's entry waits for its scheduler ack)
    assert last.hash_value[-1] in ap.BOOK                       # the lineage knows it


def test_8b_stop_anchor_skips_requests_without_a_donated_state_or_with_an_anchor_and_names_no_room(arig):
    _, nodes = _publish_chunks(arig, 4)                        # the 4th chunk IS the grid anchor
    out = U._k2b_stop_anchors(arig.t, time.monotonic() + 2.0)
    assert out["candidates"] == 0 and out["issued"] == 0       # its last node already carries an anchor
    n5 = arig.chunk()
    U._k2b_publish_chunk(arig.t, arig.req)
    arig.room = False
    out = U._k2b_stop_anchors(arig.t, time.monotonic() + 2.0)
    assert out["candidates"] == 1 and out["no_room"] == 1 and out["issued"] == 0
    arig.room = True
    n5.component_data[M].value = None                          # a tombstone: nothing to copy
    assert U._k2b_stop_anchors(arig.t, time.monotonic() + 2.0)["candidates"] == 0


def test_8c_a_finished_request_is_no_stop_anchor_candidate(arig):
    _publish_chunks(arig, 5)
    U._l3anchor_release(arig.t, arig.req)
    assert U._k2b_stop_anchors(arig.t, time.monotonic() + 2.0)["candidates"] == 0
