"""P0B-F4 evict-nowait on EVERY caller (decode-luecke-writeback-1103.md F4; fertig-audit-hostblock-1103.md item 4).

Boot A 03.11. (D TP0): 156 blocking drains ``#1465 WRITE-BACK DRAIN own=1`` of ~120 ms (12.3 s), py-spy d1: ``synchronize <-
writing_check <- _s108_drain_own <- pdflip_save_anchor_before_tombstone (K15) <- mamba drive_eviction``. formhp-evictnowait-1102
(d88b6e40b) held only ``_evict_device_leaf``'s own write; the K15 anchor save and the walks without a UD-LAST list still joined. And its
FEATURE-EFFECT counted only holds (target 0, lower_is_better=False) -- OK in every boot.

THE FIX. A walk has a first pass in which a node whose OWN write is running is HELD, not joined; the last pass (only if the first ended
short of the request) joins as before. Form B solo host only.

DANGER DIRECTION (data loss / corruption): the GDN slot of an internal node may be freed (tombstone) only after its copy landed -- the order
the join guaranteed. The tests pin it on a model whose copy lands only at the join (or at an ack): a tombstone / device free of a node
whose copy has not landed is the failure (``copy_landed`` at the moment of the free). Mutants: hold ignored by the caller, no join in the
last pass, hold without the pending check, hold on a Form A group.
"""
from __future__ import annotations

import logging
import os
import re
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_detach as fd  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components import ComponentType  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.full_component import FullComponent  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.mamba_component import MambaComponent  # noqa: E402
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as URC  # noqa: E402
from flliper.srt.pdflip import ud_last as udl  # noqa: E402
from flliper.srt.mem_cache.unified_radix_cache import _OngoingWriteThrough  # noqa: E402


class _Ev:
    def __init__(self, done):
        self.done = done
        self.waited = 0

    def query(self):
        return self.done

    def synchronize(self):
        self.waited += 1
        self.done = True


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    fe.reset_for_tests()
    monkeypatch.delenv("FLLIPER_FORMHP_EVICT_NOWAIT", raising=False)
    monkeypatch.setattr(fd, "host_is_detached", lambda: True)
    yield
    fe.reset_for_tests()


# ------------------------------------------------------------------------------------ the K15 anchor save (real method)
def _k15_tree(pending=True, nw_open=True):
    """A stub tree for the REAL ``pdflip_save_anchor_before_tombstone``: the backup issues a write whose copy lands at the join."""
    t = types.SimpleNamespace()
    t.cache_controller = types.SimpleNamespace(write_policy="write_back")
    ev = _Ev(done=not pending)
    t.ev = ev
    t.calls = []
    t.ongoing_write_through = {}
    t.locks = []
    t.inc_lock_ref = lambda node: (t.locks.append(node.id), types.SimpleNamespace(to_dec_params=lambda: ("lp", node.id)))[1]
    t.cache_controller.ack_write_queue = [(None, ev, [7])] if pending else []
    t.nodes = []

    def _wb(node, write_back=False):
        t.calls.append("backup")
        if pending:   # write_backup(write_back=True): the write is tracked WITHOUT a lock
            t.ongoing_write_through[node.id] = _OngoingWriteThrough(node, None, [node])
        return 1

    def _wc(write_back=False, only=None):
        t.calls.append("join")
        ev.synchronize()
        for n in t.nodes:
            n.copy_landed = True
            n.component_data[ComponentType.MAMBA].host_value = object()
        t.ongoing_write_through.clear()

    t.write_backup = _wb
    t.write_backup_anchor_only = lambda node, kv_on_device=False: _wb(node)
    t.writing_check = _wc
    t._s108_own_pending = types.MethodType(URC._s108_own_pending, t)
    t._k15_nowait_hold = types.MethodType(URC._k15_nowait_hold, t)
    t._pdflip_mamba_pool = lambda: object()
    t.pdflip_node_depth = lambda node: node.depth
    t._pdflip_sweep_last_refusal = None
    if nw_open:
        setattr(t, udl.NW_ATTR, [])
    return t


def _anchor(nid=7, depth=73984):
    cd = types.SimpleNamespace(value=object(), host_value=None)
    return types.SimpleNamespace(id=nid, depth=depth, backuped=False, _pdflip_end_anchor=False, write_through_pending_id=None,
                                 copy_landed=False, component_data={"mamba": cd, ComponentType.MAMBA: cd})


def _save(t, node):
    t.nodes.append(node)
    return URC.pdflip_save_anchor_before_tombstone(t, node)


def test_k15_save_holds_the_node_instead_of_joining():
    t, n = _k15_tree(), _anchor()
    assert _save(t, n) is False
    assert t.calls == ["backup"], "no join: the scheduler thread does not wait for the anchor's own write"
    assert t.ev.waited == 0 and getattr(t, udl.NW_ATTR) == [n] and getattr(t, udl.NW_LAST) is n
    assert n.copy_landed is False and n.component_data[ComponentType.MAMBA].host_value is None


def test_k15_without_an_open_first_pass_joins_as_before():
    t, n = _k15_tree(nw_open=False), _anchor()
    assert _save(t, n) is True
    assert t.calls == ["backup", "join"] and t.ev.waited == 1


def test_k15_a_landed_write_is_not_held():
    t, n = _k15_tree(pending=False), _anchor()
    _save(t, n)   # nothing in flight: the old path (the join is a no-op), never a hold
    assert getattr(t, udl.NW_ATTR) == [] and "join" in t.calls


def test_k15_form_a_group_and_switch_off_join(monkeypatch):
    t, n = _k15_tree(), _anchor()
    monkeypatch.setattr(fd, "host_is_detached", lambda: False)   # a Form A group: a rank-local hold would part the trees
    assert _save(t, n) is True and t.calls == ["backup", "join"]
    monkeypatch.setattr(fd, "host_is_detached", lambda: True)
    monkeypatch.setenv("FLLIPER_FORMHP_EVICT_NOWAIT", "0")
    t, n = _k15_tree(), _anchor()
    assert _save(t, n) is True and t.calls == ["backup", "join"]


def test_k15_no_own_write_in_flight_is_never_held():
    t, n = _k15_tree(), _anchor()
    t.ongoing_write_through = {}
    assert URC._k15_nowait_hold(t, n) is False


# ------------------------------------------------------------------------------------ the mamba walk (real drive_eviction)
from flliper.srt.mem_cache.unified_radix_cache import _OngoingWriteThrough  # noqa: E402


class _Walk:
    """The real ``MambaComponent.drive_eviction`` over a stub LRU, with the REAL write model of the eviction (review B1): the eviction's
    writes are ``write_backup(node, write_back=True)`` -- ``host_value`` is committed at the ISSUE, NO write-through lock is taken
    (``ongoing_write_through[ack] = (node, None, [node])``), the node stays on the LRU. The copy lands only at the ack/join. A held node is
    locked by ``UnifiedRadixCache._nowait_pin`` (the REAL function, over this model's ``inc_lock_ref`` / ``dec_lock_ref``: a locked node
    leaves the LRU and the evictable-leaf set, the ack's ``dec_lock_ref`` puts it back). ``freed_early`` records a free (tombstone /
    demote) of a node whose copy has not landed; ``lock_count`` / ``double_release`` pin the lock accounting."""

    def __init__(self, nodes, pending_ids):
        self.order = list(nodes)
        self.nodes = {n.id: n for n in nodes}
        self.pending = set(pending_ids)
        self.events, self.freed_early, self.joins, self.evicted = [], [], [], []
        self.lock_count = {n.id: 0 for n in nodes}
        self.double_release = []
        self.evictable_leaves = []
        self.leaf_ids = set()      # nodes that are device leaves (back in the evictable set when unlocked)

        lru = types.SimpleNamespace(
            get_lru_no_lock=lambda: self.order[0] if self.order else None,
            get_prev_no_lock=lambda x: self.order[self.order.index(x) + 1] if self.order.index(x) + 1 < len(self.order) else None,
            in_list=lambda x: x is not None and x in self.order,
        )

        def _free(x, how):
            self.events.append((how, x.id))
            if not x.copy_landed:
                self.freed_early.append(x.id)
            self.evicted.append(x.id)
            x.component_data["mamba"].value = None
            if x in self.order:
                self.order.remove(x)
            if x in self.evictable_leaves:
                self.evictable_leaves.remove(x)

        def _evict(x, comp, target=None, tracker=None):
            _free(x, "tombstone")
            tracker["mamba"] += 1

        cache = types.SimpleNamespace(lru_lists={"mamba": lru}, evictable_device_leaves=self.evictable_leaves,
                                      _evict_component_and_detach_lru=_evict, _cascade_evict=lambda x, comp, tracker: None,
                                      ongoing_write_through={})
        cache._s108_own_pending = lambda ack: ack in cache.ongoing_write_through and ack in self.pending and not self.nodes[ack].copy_landed
        cache._s108_drain_own = lambda ack: self._ack(ack, joined=True)
        cache.pdflip_save_anchor_before_tombstone = self._save
        cache.inc_lock_ref = self._inc
        cache.dec_lock_ref = self._dec
        self.cache, self._free = cache, _free
        self.comp = types.SimpleNamespace(cache=cache, component_type="mamba")

    # the real lock model: a locked node is off the LRU and the evictable-leaf set
    def _inc(self, node):
        self.lock_count[node.id] += 1
        if node in self.order:
            self.order.remove(node)
        if node in self.evictable_leaves:
            self.evictable_leaves.remove(node)
        return types.SimpleNamespace(to_dec_params=lambda: ("lp", node.id))

    def _dec(self, node, params):
        if self.lock_count[node.id] <= 0:
            self.double_release.append(node.id)
            return
        self.lock_count[node.id] -= 1
        if self.lock_count[node.id] == 0 and node not in self.order and node.component_data["mamba"].value is not None:
            self.order.append(node)               # unlocked: back on the LRU
            if node.id in self.leaf_ids and node not in self.evictable_leaves:
                self.evictable_leaves.append(node)

    def issue_write(self, x, lock=False):
        """write_backup(write_back=True): host_value at the issue, the entry WITHOUT lock (lock=True: write_backup_anchor_only / write-through)."""
        lp = self._inc(x).to_dec_params() if lock else None
        self.cache.ongoing_write_through[x.id] = _OngoingWriteThrough(x, lp, [x])
        x.component_data["mamba"].host_value = object()

    def _ack(self, ack, joined=False):
        """The ack of the write (poll or join): the copy landed; ``_finish_write_through_ack``'s release of the entry's lock."""
        entry = self.cache.ongoing_write_through.pop(ack, None)
        if entry is None:
            return
        if joined:
            self.events.append(("join", ack))
            self.joins.append(ack)
        n = self.nodes[ack]
        n.copy_landed = True
        if entry.lock_params is not None:
            self._dec(entry.node, entry.lock_params)

    def poll_acks(self):
        for ack in list(self.cache.ongoing_write_through):
            self._ack(ack)

    # the K15 save of the real method's shape
    def _save(self, x):
        if x.id in self.pending:
            self.issue_write(x)
            if URC._k15_nowait_hold(self.cache, x):
                return False
            self._ack(x.id, joined=True)
            return True
        x.copy_landed = True
        x.component_data["mamba"].host_value = object()
        return True

    def run(self, request):
        tracker = {"mamba": 0}
        MambaComponent.drive_eviction(self.comp, types.SimpleNamespace(mamba_num=request), tracker)
        return tracker["mamba"]


def _mnode(nid):
    cd = types.SimpleNamespace(value=object(), host_value=None)
    return types.SimpleNamespace(id=nid, _pdflip_end_anchor=False, backuped=False, copy_landed=False,
                                 component_data={"mamba": cd, ComponentType.MAMBA: cd})


@pytest.fixture
def _patched_cache_class(monkeypatch):
    """The walk's helpers call ``UnifiedRadixCache._s108_own_pending`` / ``_s108_drain_own`` / ``inc_lock_ref`` on the cache object: the model's own."""
    monkeypatch.setattr(URC, "_s108_own_pending", staticmethod(lambda cache, ack: cache._s108_own_pending(ack)))
    monkeypatch.setattr(URC, "_s108_drain_own", staticmethod(lambda cache, ack: cache._s108_drain_own(ack)))


def test_the_walk_pays_from_other_nodes_and_never_waits_for_the_held_one(_patched_cache_class):
    a, b = _mnode(1), _mnode(2)
    w = _Walk([a, b], pending_ids={1})
    assert w.run(1) == 1
    assert w.evicted == [2] and w.joins == [], "node 2 paid; node 1's own write was not waited for"
    assert a.component_data["mamba"].value is not None, "the held node keeps its device state until its copy landed"
    assert w.lock_count[1] == 1, "held UNDER A LOCK (the write took none)"
    assert not w.freed_early


def test_the_last_pass_joins_before_it_frees_the_held_node(_patched_cache_class):
    """DATA-LOSS DIRECTION: the request needs both nodes. The held node is joined (the old blocking drain) and ONLY THEN tombstoned."""
    a, b = _mnode(1), _mnode(2)
    w = _Walk([a, b], pending_ids={1})
    assert w.run(2) == 2
    assert w.joins == [1] and sorted(w.evicted) == [1, 2]
    assert w.events.index(("join", 1)) < w.events.index(("tombstone", 1)), "copy first, free second"
    assert not w.freed_early, "no device state freed before its copy landed"
    assert w.lock_count[1] == 0 and not w.double_release, "the lock was released exactly once, at the ack"


def test_the_next_round_before_the_ack_does_not_free_the_held_node(_patched_cache_class):
    """/tmp/rv_p0b/f4_unlocked.py (review B1): round 1 holds node 1 (write issued, host_value set, no lock by the write); round 2 is the
    NEXT drive_eviction call before the ack -- the held node must not be tombstoned there (it was: freed_early [1])."""
    a, b, c = _mnode(1), _mnode(2), _mnode(3)
    w = _Walk([a, b, c], pending_ids={1})
    assert w.run(1) == 1
    assert w.run(1) == 1
    assert w.evicted == [2, 3] and not w.freed_early, w.events
    assert a.component_data["mamba"].value is not None
    w.poll_acks()   # the scheduler's ordinary ack poll: the copy landed, the lock goes
    assert a.copy_landed and w.lock_count[1] == 0 and not w.double_release
    assert a in w.order, "unlocked: back on the LRU, evictable now"
    assert w.run(1) == 1 and w.evicted[-1] == 1 and not w.freed_early


def test_a_held_leaf_is_not_met_again_by_the_restarted_walk(_patched_cache_class):
    """/tmp/rv_p0b/f4_leaf.py (review B1): leaf L's own backup (write_back=True, no lock) is still in flight, the real ``_evict_nowait_hold``
    holds it (pin), leaf M pays, the walk restarts at the LRU end and would meet L again in the SAME pass: a leaf that is ``backuped``
    goes straight to ``_evict_to_host`` -- it must be off the walk (locked), not freed (it was: freed_early [1])."""
    L, M = _mnode(1), _mnode(2)
    w = _Walk([L, M], pending_ids={1})
    w.evictable_leaves.extend([L, M])
    w.leaf_ids = {1, 2}
    cache = w.cache
    backuped = set()

    def evict_leaf(x, tracker):
        # the real _evict_device_leaf shape: not backuped -> write_backup(write_back=True): host_value, no lock -> own write pending ->
        # the REAL _evict_nowait_hold; backuped -> _evict_to_host at once (no pending check)
        if x.id not in backuped:
            backuped.add(x.id)
            if x.id in w.pending:
                w.issue_write(x)
                if URC._evict_nowait_hold(cache, x):
                    return
                w._ack(x.id, joined=True)
            else:
                x.copy_landed = True
        w._free(x, "demote")
        tracker["mamba"] += 1

    cache._evict_device_leaf = evict_leaf
    assert w.run(1) == 1
    assert w.evicted == [2], w.events
    assert not w.freed_early and w.joins == [] and w.lock_count[1] == 1, "L is held under its lock and was not met again"
    # the request needs L too: the walk's last pass joins first, frees second
    w2 = _Walk([_mnode(1), _mnode(2)], pending_ids={1})
    L2 = w2.nodes[1]
    w2.evictable_leaves.extend(w2.order)
    w2.leaf_ids = {1, 2}
    backuped2 = set()

    def evict_leaf2(x, tracker):
        if x.id not in backuped2:
            backuped2.add(x.id)
            if x.id in w2.pending:
                w2.issue_write(x)
                if URC._evict_nowait_hold(w2.cache, x):
                    return
                w2._ack(x.id, joined=True)
            else:
                x.copy_landed = True
        w2._free(x, "demote")
        tracker["mamba"] += 1

    w2.cache._evict_device_leaf = evict_leaf2
    assert w2.run(2) == 2
    assert w2.evicted == [2, 1] and not w2.freed_early
    assert w2.events.index(("join", 1)) < w2.events.index(("demote", 1)) and w2.lock_count[1] == 0 and not w2.double_release


def test_the_lock_is_taken_once_and_an_existing_lock_is_kept(_patched_cache_class):
    """One lock per held node: a write that already carries one (write_backup_anchor_only / write-through) is not locked again; holding the
    same node twice does not stack a second lock; every release comes from the ack, exactly once."""
    a = _mnode(1)
    w = _Walk([a], pending_ids={1})
    w.issue_write(a, lock=True)                      # an anchor-only write: locked by the write itself
    assert URC._nowait_pin(w.cache, a) and w.lock_count[1] == 1
    b = _mnode(2)
    w2 = _Walk([b], pending_ids={2})
    w2.issue_write(b)                                # a write_back write: no lock
    assert URC._nowait_pin(w2.cache, b) and URC._nowait_pin(w2.cache, b) and w2.lock_count[2] == 1
    w2.poll_acks()
    assert w2.lock_count[2] == 0 and not w2.double_release
    assert URC._nowait_pin(w2.cache, b) is False, "no entry (the ack came): nothing to pin, nothing held"


def test_a_failed_lock_means_no_hold_the_old_join(_patched_cache_class):
    a, b = _mnode(1), _mnode(2)
    w = _Walk([a, b], pending_ids={1})
    w.cache.inc_lock_ref = lambda node: (_ for _ in ()).throw(RuntimeError("lock refused"))
    assert w.run(1) == 1
    assert w.joins == [1] and w.evicted == [1], "no lock, no hold: joined as before, freed after the copy"
    assert not w.freed_early


def test_without_the_switch_the_walk_joins_inside_the_walk_as_before(monkeypatch, _patched_cache_class):
    monkeypatch.setenv("FLLIPER_FORMHP_EVICT_NOWAIT", "0")
    a, b = _mnode(1), _mnode(2)
    w = _Walk([a, b], pending_ids={1})
    assert w.run(1) == 1
    assert w.joins == [1] and w.evicted == [1], "the old order: the first node saved, joined, tombstoned"
    assert not w.freed_early


def test_form_a_group_walk_is_unchanged(monkeypatch, _patched_cache_class):
    monkeypatch.setattr(fd, "host_is_detached", lambda: False)
    a, b = _mnode(1), _mnode(2)
    w = _Walk([a, b], pending_ids={1})
    w.run(1)
    assert w.joins == [1] and w.evicted == [1]
    assert w.lock_count[1] == 0


def test_a_held_node_is_never_tombstoned_by_the_walk_even_if_it_stays_on_the_lru(_patched_cache_class):
    """The caller's own guard: the save said 'held' -- the node is not tombstoned in that pass although a (hypothetical) lock leaves it on the LRU."""
    a, b = _mnode(1), _mnode(2)
    w = _Walk([a, b], pending_ids={1})
    real_inc = w._inc

    def inc_keeps_on_lru(node):
        r = real_inc(node)
        w.order.insert(0, node)   # a lock that does NOT take the node off the LRU
        return r

    w.cache.inc_lock_ref = inc_keeps_on_lru
    assert w.run(1) == 1
    assert w.evicted == [2] and not w.freed_early


# ------------------------------------------------------------------------------------ the peel (real FullComponent._peel pass 2 / 3)
class _Leaf:
    """A device leaf (hashable: the evictable set holds it)."""

    def __init__(self, i):
        self.id, self.size, self.freed, self.copy_landed = i, 100, False, False
        self.parent = None


def _peel_setup(monkeypatch, leaf_ids, pending_ids, lock=True):
    """Leaves with a write in flight are LOCKED by it (off the evictable set) until the ack: ``hold_nowait`` leaves them so, only the
    join (the model's ``_s108_drain_own``) lands the copy and puts the leaf back."""
    from flliper.srt.pdflip import evict_fit

    monkeypatch.setattr(evict_fit, "fit", lambda cache, x, need: None)
    leaves = {i: _Leaf(i) for i in leaf_ids}
    log = []
    cache = types.SimpleNamespace(evictable_device_leaves=set(leaves.values()),
                                  eviction_strategy=types.SimpleNamespace(get_priority=lambda n: n.id),
                                  ongoing_write_through={})

    def _join(ack):
        log.append(("join", ack))
        x = leaves[ack]
        x.copy_landed = True
        cache.ongoing_write_through.pop(ack, None)
        cache.evictable_device_leaves.add(x)      # the ack unlocks it

    cache._s108_own_pending = lambda ack: ack in cache.ongoing_write_through
    cache._s108_drain_own = _join

    def _evict_leaf(x, tracker):
        if x.id in pending_ids and not x.copy_landed:
            cache.ongoing_write_through[x.id] = x            # the leaf's own backup was just issued: it is locked ...
            if lock:
                cache.evictable_device_leaves.discard(x)
            if udl.hold_nowait(cache, x):                    # ... and held, not waited for
                log.append(("hold", x.id))
                return
            _join(x.id)                                      # the old form: wait here, then go on
            cache.evictable_device_leaves.discard(x)
        if not x.copy_landed and x.id in pending_ids:
            log.append(("freed_early", x.id))
        cache.evictable_device_leaves.discard(x)
        x.freed = True
        tracker[ComponentType.FULL] += x.size
        log.append(("free", x.id))

    cache._evict_device_leaf = _evict_leaf
    comp = types.SimpleNamespace(cache=cache, component_type=ComponentType.FULL)
    comp._peel_heap = types.MethodType(FullComponent._peel_heap, comp)
    return comp, cache, leaves, log


def test_peel_a_held_leaf_is_not_waited_for_when_the_others_pay(monkeypatch, _patched_cache_class):
    comp, cache, leaves, log = _peel_setup(monkeypatch, [1, 2], pending_ids={1})
    tracker = {ComponentType.FULL: 0}
    FullComponent._peel(comp, 100, tracker)       # leaf 2 pays
    assert ("join", 1) not in log and ("hold", 1) in log and tracker[ComponentType.FULL] == 100


def test_peel_a_locked_held_leaf_stays_out_of_pass_2_as_before(monkeypatch, _patched_cache_class):
    """Real flow: the held leaf is locked by its own write (off the evictable set), so pass 2 / 3 cannot take it -- the peel ends short
    exactly as before F4 (the ack unlocks the leaf at the scheduler's ordinary poll). No wait, no free before the copy."""
    comp, cache, leaves, log = _peel_setup(monkeypatch, [1, 2], pending_ids={1})
    tracker = {ComponentType.FULL: 0}
    FullComponent._peel(comp, 200, tracker)
    assert ("join", 1) not in log and ("free", 1) not in log and tracker[ComponentType.FULL] == 100


def test_peel_pass_3_joins_a_still_pending_leaf_before_it_frees_it(monkeypatch, _patched_cache_class):
    """A held leaf that is evictable in pass 2 although its write still runs (a model without the lock): pass 2 holds it once more, pass
    3 -- only because the request is still unpaid -- joins it (the old blocking drain) and ONLY THEN frees it."""
    comp, cache, leaves, log = _peel_setup(monkeypatch, [1, 2], pending_ids={1}, lock=False)
    tracker = {ComponentType.FULL: 0}
    FullComponent._peel(comp, 200, tracker)
    assert log.index(("join", 1)) < log.index(("free", 1)) and ("freed_early", 1) not in log
    assert tracker[ComponentType.FULL] == 200


# ------------------------------------------------------------------------------------ the instrument
def test_feature_effect_counts_the_blocking_drains_and_says_harm():
    """The old line counted only holds (lower_is_better False): OK in every boot. Now: blocking own drains, target 0, HARM."""
    ev = _Ev(done=False)
    t = types.SimpleNamespace(ongoing_write_through={7: object()}, cache_controller=types.SimpleNamespace(ack_write_queue=[(None, ev, [7])]),
                              _s108_drain_only={7})
    t._s108_ack = lambda ack, finish: t.ongoing_write_through.pop(ack, None)
    orig = URC._s108_ack
    try:
        URC._s108_ack = lambda self, ack, finish: self.ongoing_write_through.pop(ack, None)
        URC.writing_check(t, write_back=True)
    finally:
        URC._s108_ack = orig
    assert ev.waited == 1
    fe._STATE["t0"] = fe._clock() - 1e6
    lines = [x for x in fe.tick() if "name=evict_nowait" in x]
    assert lines, "the line exists after a drain"
    f = dict(re.findall(r"(\w+)=(\S+)", lines[0]))
    assert f["verdict"] == "HARM" and f["drains"] == "1" and f["metric"] == "blocking_own_drains_per_window"
    assert f["target"] == "0.00"
    print("LIVE-LINE", lines[0][:420])


def test_feature_effect_holds_alone_are_ok_and_named():
    t, n = _k15_tree(), _anchor()
    assert _save(t, n) is False
    node = types.SimpleNamespace(id=7, component_data=[types.SimpleNamespace(value=torch.arange(8), host_value=None)] * (int(ComponentType.FULL) + 2))
    setattr(t, udl.HOLD_ATTR, [])
    assert URC._evict_nowait_hold(t, node) is True
    fe._STATE["t0"] = fe._clock() - 1e6
    lines = [x for x in fe.tick() if "name=evict_nowait" in x]
    f = dict(re.findall(r"(\w+)=(\S+)", lines[0]))
    assert f["verdict"] == "OK" and f["hold"] == "1" and f["hold_k15"] == "1" and f["drains"] == "0"
    print("LIVE-LINE", lines[0][:420])


def test_feature_effect_the_planned_fallback_drain_is_not_harm():
    """B4: the walk's last blocking pass is the planned liveness path -- counted as fallback, the verdict is HARM only for drains outside it."""
    ev = _Ev(done=False)
    t = types.SimpleNamespace(ongoing_write_through={7: object()}, cache_controller=types.SimpleNamespace(ack_write_queue=[(None, ev, [7])]),
                              _s108_drain_only={7}, _nw_fallback=True)
    orig = URC._s108_ack
    try:
        URC._s108_ack = lambda self, ack, finish: self.ongoing_write_through.pop(ack, None)
        URC.writing_check(t, write_back=True)
    finally:
        URC._s108_ack = orig
    assert ev.waited == 1
    fe._STATE["t0"] = fe._clock() - 1e6
    line = [x for x in fe.tick() if "name=evict_nowait" in x][0]
    f = dict(re.findall(r"(\w+)=(\S+)", line))
    assert f["verdict"] == "OK" and f["drains"] == "0" and f["fallback"] == "1"
    print("LIVE-LINE", line[:420])


def test_the_pin_on_a_real_tree_locks_the_leaf_and_the_ack_releases_it():
    """The REAL inc_lock_ref / dec_lock_ref and the real evictable-leaf set: a write_back write is tracked without a lock; the hold's pin locks the
    leaf (it leaves ``evictable_device_leaves``, so no later visit can demote it), the entry carries the params, and the ack's dec_lock_ref
    (what ``_finish_write_through_ack`` does) puts it back -- once."""
    from test_sweep_room_census_1023 import _chain_tree

    cache, chain = _chain_tree(3)
    leaf = chain[-1]
    full = leaf.component_data[ComponentType.FULL]
    assert leaf in cache.evictable_device_leaves and full.lock_ref == 0
    cache.ongoing_write_through[leaf.id] = _OngoingWriteThrough(leaf, None, [leaf])   # write_backup(write_back=True): no lock
    assert URC._nowait_pin(cache, leaf) is True
    assert full.lock_ref == 1 and leaf not in cache.evictable_device_leaves, "held = locked = not a device leaf"
    entry = cache.ongoing_write_through[leaf.id]
    assert entry.lock_params is not None
    assert URC._nowait_pin(cache, leaf) is True and full.lock_ref == 1, "no second lock"
    cache.dec_lock_ref(entry.node, entry.lock_params)       # the ack
    assert full.lock_ref == 0 and leaf in cache.evictable_device_leaves


def test_k15_a_finished_write_waiting_for_its_ack_is_joined_not_held():
    """The pending check is the event's ``query()``: a write that already finished (its ack not polled yet) is joined -- cheap, no hold, no lock."""
    t, n = _k15_tree(), _anchor()
    t.ev.done = True
    _save(t, n)
    assert "join" in t.calls and getattr(t, udl.NW_ATTR) == [] and t.locks == []
