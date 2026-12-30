# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ACK-BY-WRITE (nemochonk-1224): an acknowledgement finishes what ITS write carried, and a state's slot only once it is filled.

THE METAL (24.12., the Qwen, 15d 66d275a49b): 208 192 tokens carried the state of 208 640, 208 768 that of 192 064 -- ends of the prompts of
short answers, 8 of 803 states. The chunk's K/V is acknowledged, its completion waits for the QSA index (66..473 ms); in that
time the turn end orders the copy of the same node's state; the late word about the K/V was looked up by node and taken for the state's own.
Its slot was COMPLETE with the last tenant's bytes, the copier found no open claim and left the copy out without a word.

Real here: the chunk publish, ``write_backup_anchor_only``, the acknowledgement poll and both drains of ``UnifiedRadixCache``, the
``HybridCacheController`` (write, S108 submit and issue, write_storage), the ``TurnEndCopier`` thread, ``HostPoolGroup``, both arena pools
over real C arenas, and the state's copy itself (CPU tensors as the card). Stubbed: the K/V rows' copy (it only takes its time), the tree's
locks, and the disk behind the index (a thread that answers after the metal's delay).

The first test runs on the code before the fix as well and shows the wrong bytes there."""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
import types
from array import array
from queue import Queue

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_arena_mamba_direct_1427 as mam  # noqa: E402
import test_k2b_chunk_publish_1102 as base  # noqa: E402
from flliper.srt.mem_cache import l3_anchor_policy as ap  # noqa: E402
from flliper.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer  # noqa: E402
from flliper.srt.mem_cache.memory_pool_host import HostPoolGroup, PoolEntry  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import CacheTransferPhase  # noqa: E402
from flliper.srt.pdflip import chunk_publish_b as k2b  # noqa: E402
from flliper.srt.pdflip import d_turn_end_l2 as te  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
pytestmark = pytest.mark.skipif(base.shutil.which("gcc") is None, reason="needs gcc (real C arena)")

U, B, M, urc = base.U, base.B, base.M, base.urc
WRONG_ROW, RIGHT_ROW = 1, 3      # rows of the 'card': the last tenant's state, the state of the prompt's end


class _Comp:
    """A tree component: locks counted, the transfers of its own rows."""

    def __init__(self, ct, name):
        self.component_type, self.name = ct, name

    def acquire_component_lock(self, node, result, lock_host=False):
        node.component_data[self.component_type].lock_ref += 1
        return result

    def release_component_lock(self, node, params=None, lock_host=False):
        node.component_data[self.component_type].lock_ref -= 1

    def build_hicache_transfers(self, node, phase, **kw):
        v = node.component_data[self.component_type].value
        if self.component_type != M or phase != CacheTransferPhase.BACKUP_HOST or v is None:
            return None
        return [PoolTransfer(name=PoolName.MAMBA, device_indices=v)]

    def commit_hicache_transfer(self, node, phase, transfers=()):
        node.component_data[self.component_type].host_value = transfers[0].host_indices.clone()


class SRig(base.Rig):
    """The chunk publish's rig with the state's real pool beside the K/V's, and the index write of the pair rule."""

    def __init__(self, tmp_path, monkeypatch, index_delay_s=0.0, slots=1):
        monkeypatch.setenv(ap.SPACING_ENV, "0")          # no grid anchor: the chunk's K/V goes out alone (``anchors=0 anchor_deferred=1``)
        super().__init__(tmp_path, monkeypatch)
        monkeypatch.setattr(k2b, "_TREES", __import__("weakref").WeakSet())
        self.index_delay_s = index_delay_s
        self.marena = ShmArena(str(tmp_path / "arena-state.bin"), mam.TOTAL, slots)
        self.mp = mam._pool(self.marena)
        self.card = mam._device_pool()
        kv = self.pool
        kv.page_size, kv.device, kv.size = base.PAGE, "cpu", base.S
        self.group = HostPoolGroup([
            PoolEntry(PoolName.KV, kv, self.cc.mem_pool_device, {0: 0}, is_primary_index_anchor=True),
            PoolEntry(PoolName.MAMBA, self.mp, self.card, {0: 0, 1: 1})])
        self.group.can_use_write_back_jit = True
        cc, t = self.cc, self.t
        cc.mem_pool_host = self.group
        cc.backup_queue, cc.ack_backup_queue, cc.prefetch_revoke_queue, cc.host_mem_release_queue = Queue(), Queue(), Queue(), Queue()
        cc.extra_host_mem_release_queues = {}
        cc.storage_backend = types.SimpleNamespace(registered_pools={
            PoolName.QSA_INDEXER: types.SimpleNamespace(arena_read=False), PoolName.MAMBA: types.SimpleNamespace(arena_read=True)})
        t._components_tuple = (_Comp(B, PoolName.KV), _Comp(M, PoolName.MAMBA))
        t.components = {c.component_type: c for c in t._components_tuple}
        t._pdflip_mamba_pool = lambda: self.mp
        t._pdflip_mamba_claim = lambda node, mp, h: mp.alloc_write([h])          # the room policy is not the matter here
        t._pdflip_direct_mamba_rows, t._pdflip_anchor_only_ids, t._pdflip_anchor_only_detached = {}, set(), set()
        t._pdflip_release_inner_anchor = lambda node, mp: False
        t.pdflip_node_depth = lambda node: sum(len(n.key) for n in self._path(node))
        t.ongoing_backup, t.staging_write_ring, t.host_lru_lists = {}, None, {M: types.SimpleNamespace(in_list=lambda n: False)}
        t.enable_storage_metrics, t.storage_metrics_collector, t.hicache_storage_pass_prefix_keys = False, None, False
        t._drain_depth_every, t.pp_rank = 0, 0
        t._record_store_event = lambda node, medium=None: None
        t._pdflip_cap_drain = lambda: 0
        t.inc_host_lock_ref = lambda node: types.SimpleNamespace(to_dec_params=lambda: None)
        t.dec_host_lock_ref = lambda node, params=None: None
        t.stored = []
        t.write_backup_storage = lambda node: t.stored.append(node.id)

        def _sidecars(phase, kv_xfer, comp_xfers):
            if phase != CacheTransferPhase.BACKUP_STORAGE:
                return []
            return [PoolTransfer(name=PoolName.QSA_INDEXER, keys=kv_xfer.keys, host_indices=kv_xfer.host_indices,
                                 indices_from_pool=PoolName.KV, hit_policy=PoolHitPolicy.ALL_PAGES)]

        t._build_sidecar_transfers = _sidecars
        self._stop = threading.Event()
        self._disk = threading.Thread(target=self._index_writer, daemon=True)
        self._disk.start()

    def _path(self, node):
        while node is not None and node is not self.t.root_node:
            yield node
            node = node.parent

    def _index_writer(self):
        """The backup thread: the index is stored ``index_delay_s`` after it was asked for."""
        while not self._stop.is_set():
            try:
                op = self.cc.backup_queue.get(timeout=0.01)
            except Exception:  # noqa: BLE001 -- queue.Empty
                continue
            time.sleep(self.index_delay_s)
            self.cc.ack_backup_queue.put(op)

    def close(self):
        self._stop.set()
        self._disk.join(5.0)
        super().close()
        self.marena.close()

    def chunk(self, row=RIGHT_ROW, **kw):
        n = super().chunk(**kw)
        n.key = RadixKey(array("q", range(self._k * 10_000, self._k * 10_000 + base.CHUNK)))
        n.component_data[M].value = torch.tensor([row])
        return n

    # -- what the scheduler does between two rounds --------------------------------------------------------------------------------
    def poll(self):
        U.writing_check(self.t)
        U._drain_storage_control_queues_impl(self.t, n_revoke=None, n_backup=None, n_release=None, extra_release_counts=None,
                                             log_metrics=False)

    def poll_until(self, cond, timeout=10.0):
        end = time.monotonic() + timeout
        while not cond() and time.monotonic() < end:
            self.poll()
            time.sleep(0.002)
        assert cond(), "the scheduler's polls never got there"

    def quiet(self):
        cop = self.copier()
        return ((cop is None or cop.inflight == 0) and not self.cc.ack_write_queue and not self.t.ongoing_backup
                and self.cc.backup_queue.empty() and self.cc.ack_backup_queue.empty())

    # -- the state's slot ------------------------------------------------------------------------------------------------------------
    def tenant(self, key="the-last-tenant", row=WRONG_ROW):
        """Another prefix's state sits in the arena's only slot; its owner is gone, the slot is free again."""
        rows = self.mp.alloc_write([key])
        self.mp.backup_from_device_all_layer(self.card, rows, torch.tensor([row]), "direct")
        assert self.mp.complete_write(rows) == 1
        slot = int(rows[0]) - mam.S
        got = mam._slot_bytes(self.marena, slot)
        self.mp.free(rows)
        self.marena.free_slots([slot])
        return got

    def of_card(self, tmp_path, row):
        """The blob a right copy of this row of the card makes."""
        a = ShmArena(str(tmp_path / ("ref-%d.bin" % row)), mam.TOTAL, 1)
        p = mam._pool(a)
        rows = p.alloc_write(["ref"])
        p.backup_from_device_all_layer(self.card, rows, torch.tensor([row]), "direct")
        got = mam._slot_bytes(a, int(rows[0]) - mam.S)
        a.close()
        return got

    def state_of(self, node):
        """(slot state, bytes) a reader of the shared cache finds under this node's key; state 2 = COMPLETE."""
        slot, state = self.marena.find_slots([node.hash_value[-1] + ".mamba.sfx"])[0]
        return state, mam._slot_bytes(self.marena, slot) if slot >= 0 else None


@pytest.fixture
def rig(tmp_path, monkeypatch):
    made = []

    def make(**kw):
        made.append(SRig(tmp_path, monkeypatch, **kw))
        return made[-1]

    ap.BOOK.__init__()
    yield make
    for r in made:
        r.close()
    ap.BOOK.__init__()


def _short_answer(r, delay):
    """The prompt's last chunk is published and acknowledged, its index is on the way; a short answer ends behind it."""
    end = r.chunk()
    assert U._k2b_publish_chunk(r.t, r.req)["issued"] == 1
    assert r.copier().join(10.0)
    U.writing_check(r.t)                                    # the K/V is acknowledged, its completion waits for the index
    assert end.write_through_pending_id is None and end.backuped and r.t.__dict__["_qsa_pair_deferred"]
    r.copy_s = delay + 0.25                                 # the turn end's own K/V goes first: the copier is busy when the index lands
    r.chunk(row=0)
    assert U._k2b_publish_chunk(r.t, r.req)["issued"] == 1
    with te.deferred_issue(r.cc, "turn-end"):
        assert U.write_backup_anchor_only(r.t, end) == 1
    return end


# ------------------------------------------------------------------------------------------------------------------------- the metal
@pytest.mark.parametrize("delay_ms", [66, 200, 473])
def test_the_state_of_a_short_answers_prompt_is_its_own(rig, tmp_path, delay_ms):
    """RED before the fix: the slot is COMPLETE under the prompt's key and holds the last tenant's state."""
    r = rig(index_delay_s=delay_ms / 1000.0)
    last = r.tenant()
    end = _short_answer(r, delay_ms / 1000.0)
    seen = []

    def _look():
        state, got = r.state_of(end)
        if state == 2:                                      # what any reader of the cache would take from now on
            seen.append(got)
        return r.quiet()

    r.poll_until(_look)
    r.poll()
    state, got = r.state_of(end)
    assert state == 2, "the state never became readable"
    right = r.of_card(tmp_path, RIGHT_ROW)
    assert right != last
    assert got != last and all(s != last for s in seen), "the prompt's key holds the LAST TENANT'S state"
    assert got == right and all(s == right for s in seen)
    assert end.component_data[M].host_value is not None


def test_the_kv_does_not_wait_for_the_state(rig):
    """The late completion still finishes the K/V at once, with the state's copy under way behind it."""
    r = rig(index_delay_s=0.05)
    end = _short_answer(r, 0.05)
    r.poll_until(lambda: not r.t.__dict__["_qsa_pair_deferred"].keys() - {None} or r.arena.find_slots(
        [r.pool._backend._get_suffixed_key(end.hash_value[0])])[0][1] == 2)
    assert all(st == 2 for _s, st in r.arena.find_slots([r.pool._backend._get_suffixed_key(h) for h in end.hash_value]))
    assert r.state_of(end)[0] != 2 and end.id in r.t._pdflip_anchor_only_ids, "the state was finished with the K/V"
    assert r.t._pdflip_direct_mamba_rows.get(end.id) is not None, "its slot was opened to the displacement"
    r.poll_until(r.quiet)


# ------------------------------------------------------------------------------------------------- the second line: the slot itself
def test_without_the_receipt_the_slot_refuses_and_the_state_is_dropped_not_wrong(rig, monkeypatch, caplog):
    """Whoever calls too early: the pool finishes no slot whose ordered copy was not made. Named with node and times, nothing raises."""
    from flliper.srt.mem_cache.pool_host import copy_order

    monkeypatch.setattr(copy_order, "REFUSED", {"copy": 0, "ack": 0})
    monkeypatch.setattr(U, "_write_receipt", lambda self, node: None)       # the mutant: by node, as before the fix
    r = rig(index_delay_s=0.066)
    last = r.tenant()
    with caplog.at_level(logging.INFO):
        end = _short_answer(r, 0.066)
        r.poll_until(r.quiet)
        r.poll()
    state, got = r.state_of(end)
    assert state != 2 or got != last, "the last tenant's state is readable under the prompt's key"
    assert end.component_data[M].host_value is None and end.component_data[M].value is not None, "the sweep must find the state un-backed"
    assert copy_order.REFUSED == {"copy": 1, "ack": 1}
    said = [m.getMessage() for m in caplog.records if m.levelno >= logging.ERROR]
    assert any("REFUSED at=ack" in s and "node=%d" % end.id in s and "copied=-" in s and "never made" in s for s in said), said
    assert any("REFUSED at=copy" in s and "node=%d" % end.id in s and "dropped=" in s for s in said), said
    assert any("DROPPED node=%s" % end.id in s for s in said), said
    assert U._pdflip_anchor_only_candidate(r.t, end), "nobody offers the state again"


def _order(r, key, node_id, row):
    rows = r.mp.alloc_write([key])
    x = PoolTransfer(name=PoolName.MAMBA, device_indices=torch.tensor([row]), host_indices=rows)
    r.cc._note_copy_orders([x], node_id)
    return x


def _copy(r, x):
    r.group.backup_from_device_all_layer(None, torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int64), "direct",
                                         pool_transfers=[x])


def test_a_late_copy_does_not_write_into_the_slots_next_owner(rig, tmp_path, caplog):
    """The slot is given back and claimed for another key while the first copy still waits in the copier's queue."""
    r = rig()
    a = _order(r, "a", 11, WRONG_ROW)
    r.mp.free(a.host_indices)
    b = _order(r, "b", 12, RIGHT_ROW)
    assert int(a.host_indices[0]) == int(b.host_indices[0]), "one slot, two owners"
    _copy(r, b)
    with caplog.at_level(logging.ERROR):
        _copy(r, a)                                         # late: before, it wrote a's state into b's slot
    said = [m.getMessage() for m in caplog.records]
    assert len(said) == 1 and "node=11" in said[0] and "node=12" in said[0] and "freed=" in said[0], said
    # the late acknowledgement finishes nothing of b's either
    assert r.mp.complete_write(a.host_indices, a.orders) == 0 and r.mp.take_refused_orders() == [0]
    assert r.mp.write_pending(b.host_indices), "a's acknowledgement took b's claim"
    assert r.mp.complete_write(b.host_indices, b.orders) == 1 and r.mp.take_refused_orders() == []
    assert mam._slot_bytes(r.marena, 0) == r.of_card(tmp_path, RIGHT_ROW)


def test_an_acknowledgement_without_the_copy_gives_the_claim_back(rig):
    r = rig()
    a = _order(r, "a", 11, RIGHT_ROW)
    assert r.mp.complete_write(a.host_indices, a.orders) == 0
    assert r.mp.take_refused_orders() == [0] and r.mp.take_refused_orders() == []
    assert not r.mp._pending and r.mp.alloc_write(["b"]) is not None, "the slot stayed claimed"


def test_a_slot_the_card_may_still_write_into_is_not_given_back(rig, tmp_path, monkeypatch):
    """pd-v100's question: the copier has asked and its copy is about to start; the slot is freed and claimed again for a page of the disk --
    the copy would land on top of it. The claim stays until the write's acknowledgement, whoever lets go of the rows."""
    r = rig()
    a = _order(r, "a", 11, WRONG_ROW)
    seen = []

    def between(pool, temporal, conv, slots, didx):          # the last thing before the copy: the scheduler thread lets go of the rows
        r.mp.free(a.host_indices)
        seen.append((r.mp.alloc_write(["b"]), r.mp.write_pending(a.host_indices)))
        return False

    from flliper.srt.mem_cache import state_finite

    monkeypatch.setattr(state_finite, "check_before_d2h", between)
    _copy(r, a)
    assert seen == [(None, True)], "the slot had a second owner while the card wrote into it"
    monkeypatch.undo()
    r.mp.orders_let_go(a.orders)                             # the acknowledgement: nobody holds the rows any more
    b = r.mp.alloc_write(["b"])
    assert b is not None and not r.mp.write_pending(torch.empty(0, dtype=torch.int64))
    assert r.marena.find_slots(["a.mamba.sfx"])[0][1] != 2


def test_the_tree_lets_go_of_a_state_while_its_copy_travels(rig):
    """The same through the tree: the rows go while the write is open; its acknowledgement gives the claim back, once."""
    r = rig()
    n = r.chunk()
    U._k2b_publish_chunk(r.t, r.req)
    r.poll_until(r.quiet)
    r.copy_s = 0.1
    r.chunk(row=0)
    U._k2b_publish_chunk(r.t, r.req)
    with te.deferred_issue(r.cc, "turn-end"):
        assert U.write_backup_anchor_only(r.t, n) == 1
    order, = r.t._write_receipts[n.id].orders
    r.poll_until(lambda: order.t_copy)
    r.mp.free(n.component_data[M].host_value)
    n.component_data[M].host_value = None
    assert r.mp._pending, "the slot went back in front of the acknowledgement"
    r.poll_until(r.quiet)
    r.poll()
    assert not r.mp._pending and order.end == "let_go" and r.state_of(n)[0] != 2


def test_a_state_found_in_its_slot_is_neither_copied_nor_refused(rig, caplog):
    """The claim finds the very key COMPLETE: no order, nothing to copy, the reference it took stays."""
    r = rig()
    a = _order(r, "a", 11, RIGHT_ROW)
    _copy(r, a)
    assert r.mp.complete_write(a.host_indices, a.orders) == 1
    again = _order(r, "a", 12, WRONG_ROW)                   # the same key: the row must not be written over
    assert again.orders == [None]
    before = mam._slot_bytes(r.marena, 0)
    with caplog.at_level(logging.WARNING):
        _copy(r, again)
        r.mp.complete_write(again.host_indices, again.orders)
    assert mam._slot_bytes(r.marena, 0) == before and r.mp.take_refused_orders() == []
    assert not [m for m in caplog.records if "ACK-BY-WRITE" in m.getMessage()]


def test_the_orders_ride_through_merge_and_index_move(rig):
    from flliper.srt.mem_cache.hybrid_cache.hybrid_cache_controller import CacheOperation

    r = rig(slots=3)
    e = torch.empty(0, dtype=torch.int64)
    a, b = _order(r, "a", 11, 1), _order(r, "b", 12, 2)
    plain = PoolTransfer(name=PoolName.MAMBA, device_indices=torch.tensor([0]), host_indices=torch.tensor([0]))
    op = CacheOperation.merge_ops([CacheOperation(e, e, 11, pool_transfers=[a]), CacheOperation(e, e, 7, pool_transfers=[plain]),
                                   CacheOperation(e, e, 12, pool_transfers=[b])])
    x, = op.pool_transfers
    assert x.orders == [a.orders[0], None, b.orders[0]] and len(x.orders) == x.host_indices.numel()
    r.cc.move_indices = lambda h, d: (h, d)
    assert r.cc.move_hybrid_indices(op)[2][0].orders == x.orders


# ----------------------------------------------------------------------------------------------------------- the tree's other writes
def _acked(r, node):
    r.poll_until(lambda: node.id not in r.t.ongoing_write_through)


def test_a_write_that_carries_both_finishes_both_behind_the_index(rig, tmp_path):
    """A grid anchor rides its chunk's K/V: one write, one receipt -- the state is finished with the late completion."""
    r = rig(index_delay_s=0.03)
    r.t._k2b_anchor_claim = None
    n = r.chunk()
    rows = r.mp.alloc_write([n.hash_value[-1]])
    xfer = PoolTransfer(name=PoolName.MAMBA, device_indices=n.component_data[M].value, host_indices=rows)
    kv = r.pool.alloc_write(n.hash_value)
    r.t._pdflip_direct_mamba_rows[n.id] = rows
    with te.deferred_issue(r.cc, "chunk"):
        assert r.cc.write(n.component_data[B].value, node_id=n.id, extra_pools=[xfer], host_indices=kv) is not None
    n.component_data[B].host_value, n.component_data[M].host_value = kv, rows
    U._track_write_through_node(r.t, n, None)
    got = r.t._write_receipts[n.id]
    assert (got.node_id, got.kv, got.state, len(got.orders)) == (n.id, True, True, 1)
    _acked(r, n)
    assert r.state_of(n)[0] != 2, "finished before the index"
    r.poll_until(r.quiet)
    assert r.state_of(n) == (2, r.of_card(tmp_path, RIGHT_ROW))
    assert r.t._pdflip_direct_mamba_rows == {} and r.t._write_receipts == {} and r.t.__dict__["_qsa_pair_receipt"] == {}


def test_a_split_while_the_state_travels_touches_only_the_part_that_holds_it(rig, tmp_path):
    r = rig()
    n = r.chunk()
    U._k2b_publish_chunk(r.t, r.req)
    r.poll_until(r.quiet)
    with te.deferred_issue(r.cc, "turn-end"):
        assert U.write_backup_anchor_only(r.t, n) == 1
    upper = urc.UnifiedTreeNode((B, M))
    upper.key, upper.hash_value, upper.parent = n.key, n.hash_value[:1], n.parent
    upper.component_data[B].host_value = n.component_data[B].host_value[:base.PAGE]
    U._replace_pending_write_through_node(r.t, n, [upper, n])
    before = r.cc.backup_queue.qsize(), len(r.t.stored)
    _acked(r, n)
    assert upper.write_through_pending_id is None and upper.component_data[M].host_value is None
    assert len(r.t.stored) == before[1], "the upper part was written to the store as if its K/V had travelled"
    assert r.state_of(n) == (2, r.of_card(tmp_path, RIGHT_ROW))
    r.poll_until(r.quiet)


def test_a_refused_detached_copy_leaves_no_mark_behind(rig):
    """K/V in the store only: the slot alone carries the state. The copier refuses it; the node's NEXT copy, whose host value the tree
    holds, must not be taken for a detached one (its reference would be handed back under the tree)."""
    r = rig()
    n = r.chunk()
    n.l3_present = True
    r.cc.write_queue.clear()
    real = r.group.backup_from_device_all_layer
    r.group.backup_from_device_all_layer = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("the pool refuses"))
    with te.deferred_issue(r.cc, "turn-end"):
        assert U.write_backup_anchor_only(r.t, n) == 1
    assert n.id in r.t._pdflip_anchor_only_detached
    _acked(r, n)
    assert n.id not in r.t._pdflip_anchor_only_detached and n.id not in r.t._pdflip_anchor_only_ids
    assert r.t.refusals[-1].startswith("s108_copy:") and not r.mp._pending
    r.group.backup_from_device_all_layer = real


def test_a_detached_copy_is_secured_and_its_reference_goes_back(rig):
    r = rig()
    n = r.chunk()
    n.l3_present = True
    with te.deferred_issue(r.cc, "turn-end"):
        assert U.write_backup_anchor_only(r.t, n) == 1
    _acked(r, n)
    assert r.state_of(n)[0] == 2 and getattr(n, "pdflip_anchor_secured", False)
    assert n.component_data[M].host_value is None and r.marena.slot_refs([0]) == [0]


def test_the_pool_through_its_own_constructor(tmp_path):
    """The objects a start builds: the real state pool of the card, the host pool made from it by its own ``__init__``, bound by
    ``ensure_bound`` -- one order, one copy, one acknowledgement, and a refused one."""
    import importlib.util

    from flliper.srt.mem_cache.hicache_migrate import MambaBlobSpec
    from flliper.srt.mem_cache.pool_host.arena_mamba_pool import ArenaMambaPoolHost

    spec = importlib.util.spec_from_file_location("_t_compact_ack", os.path.join(os.path.dirname(__file__), "..", "pdflip",
                                                                                 "test_pdflip_d_seat_compact_0930.py"))
    seat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(seat)
    _cache, req_pool, _alloc = seat._build()
    card = req_pool.mamba_pool
    conv, temporal = card.mamba_cache.conv[0], card.mamba_cache.temporal
    for i in range(temporal.shape[1]):
        temporal[:, i], conv[:, i] = float(i + 1), float(i + 1)
    pool = ArenaMambaPoolHost(card, 1.0, 0, pin_memory=False, device="cpu", layout="layer_first")
    heads, head_dim, width = (int(x) for x in temporal.shape[2:])
    ch, k = (int(x) for x in conv.shape[2:])
    blob = MambaBlobSpec(num_layers=int(temporal.shape[0]), num_heads=heads, head_dim=head_dim, state_size=width, conv_dim=ch, conv_width=k,
                         key_dim=16, value_dim=ch - 32, units=2, temporal_itemsize=temporal.dtype.itemsize, conv_itemsize=conv.dtype.itemsize)
    total = blob.temporal_bytes + blob.conv_bytes
    arena = ShmArena(str(tmp_path / "own.bin"), total, 2)
    back = mam._Backend(arena)
    back.canonical_mamba_blob = types.SimpleNamespace(total_bytes=total)
    pool._pdflip_parts = (blob, [1], 0, 0, int(temporal.shape[0]))
    assert pool.ensure_bound(back) and pool.arena is arena
    rows = pool.alloc_write(["h"])
    order, = pool.order_copy(rows, 7)
    assert pool.orders_of(rows) == [order] and (order.node, order.end, order.t_copy) == (7, "", 0.0)
    pool.backup_from_device_all_layer(card, rows, torch.tensor([3]), "direct", orders=[order])
    assert pool.complete_write(rows, [order]) == 1 and order.end == "finished" and "finished=" in repr(order)
    got = _loaded(pool, card, rows)
    assert torch.all(got == 4.0), "the slot does not hold row 3 of the card"
    early = pool.alloc_write(["i"])
    late, = pool.order_copy(early, 8)
    assert pool.complete_write(early, [late]) == 0 and pool.take_refused_orders() == [int(early[0]) - pool.staging_rows]
    pool.backup_from_device_all_layer(card, early, torch.tensor([5]), "direct", orders=[late])   # the copier comes afterwards: nothing is written
    assert arena.find_slots(["i.mamba.sfx"])[0][1] != 2


def _loaded(pool, card, rows):
    """The state read back into row 0 of the card, all layers."""
    for layer in range(int(pool.num_mamba_layers)):
        pool.load_to_device_per_layer(card, rows, torch.tensor([0]), layer, "direct")
    return torch.cat([card.mamba_cache.temporal[:, 0].float().reshape(-1), card.mamba_cache.conv[0][:, 0].float().reshape(-1)])
