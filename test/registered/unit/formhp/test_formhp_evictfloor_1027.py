# SPDX-License-Identifier: Apache-2.0
"""formhp-evictfloor-1027: formb112 (boot ..._e231a64488_1027_174557.D.log), TP0, rank death.

THE DEATH. ``PrefillOutOfPages``: asked 832 tokens, the pool received 0 while the tree reported 275712 evictable
(``EVICT-FRONTIER-CENSUS request=1408 delivered_before=0 delivered_after_repair=0 on_frontier=30272
behind_device_child=245440 leaves 23->23``). Every frontier leaf was a write_back device leaf whose backup the full KV
arena refused (``#1421 BACKUP-REFUSED`` n=77627: arena_claim / parent_unbacked), and none could be dropped
(``UD-REFUSED n=1395 why=not_local_pp_floor ... floor_local_pp=False``). The KV arena (pool=FULL, 5461 slots) was
held 5461/5461 by the tree's own references (``ARENA-REF-HOLDERS ... tree=5461 arena_pinned=5461``), rising monotonically
from 17:49 and never released: ``W3-ARENA SPILL`` 0 lines in the whole boot, ``EVICT-UNBACKED-DROP`` 0.

THE ROOT. Form B's host is a world of one after the detach (``#788 UNIFORM-FLOOR SCOPE: tp_cpu_group world=1 ...
pp_size=1 tp_size=3``) and the only rank with KV (``formhp_kv_elastic.host_process``): its tree is its own, exactly the
condition the rank-local eviction remedies were built for (UD / UD-LAST / L3-DROP / W3-HOST-LEAF / W3-KEEP-PAYABLE /
S109R: "tp group of one, the tree is this rank's alone"). The single-rank floor path marked that only for ``pp > 1``
(``mark_floor_scope(tree, pp_size > 1)``), so on Form B every one of them stayed off; and the W3 spill, the only path
that gives the tree's arena references back, stopped silently at the hybrid HostPoolGroup (no ``secure_rows_to_l3``;
``FLLIPER_PDFLIP_ENABLE_W3_SPILL_ANCHOR_POOL`` is set by no Form B boot).

THE FIX. (a) The single-rank floor path marks the floor rank-alone on the Form B host too
(``pp_slot_fidelity.rank_alone_floor``). (b) On that floor the W3 spill resolves the HostPoolGroup's anchor (arena)
pool (``_w3_anchor_spill_pool(pool, tree)``), so the arena references are given back (L3 copy first) and the
L3-DROP / UD path behind it can pay.
"""

import inspect
import os
import types
import unittest
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.pdflip import pp_slot_fidelity as SF  # noqa: E402

FULL = 0


def _env(**kv):
    return mock.patch.dict(os.environ, {k: str(v) for k, v in kv.items()})


def _formb_host(role="host"):
    """The Form B boot plan as ``formhp_prepare_process`` publishes it (only the role is read here)."""
    from flliper.srt import formhp_construct as C

    return mock.patch.object(C, "_PROCESS_BOOT", (object(), role))


class _Node:
    def __init__(self, nid, parent, tokens, backuped=False):
        self.id = nid
        self.parent = parent
        self.children = {}
        self.key = list(range(tokens))
        self.value = list(range(tokens))
        self.backuped = backuped
        self.evicted = False
        if parent is not None:
            parent.children[nid] = self


def _tree():
    """formb112's frontier shape: a backed head, an un-backed chain (arena_claim on its top, parent_unbacked below)
    and the frontier leaf node 162 (2432 tokens, depth 34304) whose backup the full arena refused. NO floor mark is
    set here: the scheduler's single-rank path sets it (``_mark``)."""
    from flliper.srt.mem_cache import unified_radix_cache as U

    class T:
        _evict_device_leaf = U.UnifiedRadixCache._evict_device_leaf
        _ud_drop_unbacked_leaf = U.UnifiedRadixCache._ud_drop_unbacked_leaf

    t = T()
    root = _Node("root", None, 0, backuped=True)
    t.root_node = root
    t.cache_controller = types.SimpleNamespace(write_policy="write_back")
    t.ongoing_write_through = {}
    t._components_tuple = (types.SimpleNamespace(component_type=FULL),)
    t.dropped, t.demoted = [], []

    def is_leaf(n):
        return n is not root and not n.evicted and not n.children

    t._is_device_leaf = is_leaf
    t.write_backup = lambda n, write_back=False, kv_only_if_mamba_refused=False: 0  # the KV arena is full
    t.writing_check = lambda write_back=False: None
    t._record_remove_event = lambda n, medium=None: None

    def evict_comp(n, comp, target=None, tracker=None):
        tracker[FULL] += len(n.value)

    t._evict_component_and_detach_lru = evict_comp

    def remove(n):
        n.parent.children.pop(n.id, None)
        t.dropped.append(n.id)

    t._remove_leaf_from_parent = remove

    def upd(n):
        if is_leaf(n):
            t.evictable_device_leaves.add(n)
        else:
            t.evictable_device_leaves.discard(n)

    t._update_evictable_leaf_sets = upd
    t._iteratively_delete_tombstone_leaf = lambda n, tracker: None

    def evict_to_host(n, tracker):
        tracker[FULL] += len(n.value)
        n.evicted = True
        t.demoted.append(n.id)
        upd(n.parent)

    t._evict_to_host = evict_to_host
    t.eviction_strategy = types.SimpleNamespace(get_priority=lambda n: 0)
    head = _Node(160, root, 29440, backuped=True)
    n161 = _Node(161, head, 2432)
    n162 = _Node(162, n161, 2432)
    t.evictable_device_leaves = {n162}
    return t, (head, n161, n162)


def _sched(tree, pp_size=1):
    return types.SimpleNamespace(tree_cache=tree, server_args=types.SimpleNamespace(pp_size=pp_size))


def _mark(sched):
    """What the scheduler's single-rank floor path writes (``_update_uniform_pool_budget``, world 1)."""
    SF.mark_floor_scope(sched.tree_cache, SF.rank_alone_floor(sched))


def _peel(t, request):
    from flliper.srt.mem_cache.unified_cache_components.full_component import FullComponent

    comp = types.SimpleNamespace(cache=t, component_type=FULL)
    tracker = {FULL: 0}
    FullComponent._peel(comp, request, tracker)
    return tracker[FULL]


class RankAloneFloor(unittest.TestCase):
    def test_formb_host_is_rank_alone(self):
        with _env(**{SF.ENV: 1}), _formb_host("host"):
            self.assertTrue(SF.rank_alone_floor(_sched(object(), pp_size=1)))

    def test_pp_stage_unchanged(self):
        with _env(**{SF.ENV: 1}):
            self.assertTrue(SF.rank_alone_floor(_sched(object(), pp_size=3)))

    def test_plain_single_rank_and_formb_peer_stay_off(self):
        with _env(**{SF.ENV: 1}):
            self.assertFalse(SF.rank_alone_floor(_sched(object(), pp_size=1)), "no Form B plan: as before")
            with _formb_host("peer"):
                self.assertFalse(SF.rank_alone_floor(_sched(object(), pp_size=1)), "a peer holds no tree")

    def test_scheduler_single_rank_path_marks_through_the_predicate(self):
        from flliper.srt.managers.scheduler import Scheduler

        src = inspect.getsource(Scheduler._update_uniform_pool_budget)
        i = src.index("torch.distributed.get_world_size(grp) <= 1")
        j = src.index("self._publish_uniform_host_floor(None)", i)
        self.assertIn("self._publish_rank_alone_evict_floor(", src[i:j])   # formhp-kvdecoderelief2-1101: one place for this publish and the one after a grow
        blk = inspect.getsource(Scheduler._publish_rank_alone_evict_floor)
        self.assertIn("_sf.mark_floor_scope(getattr(self, \"tree_cache\", None), _sf.rank_alone_floor(self))", blk)
        self.assertNotIn("_sf.mark_floor_scope(getattr(self, \"tree_cache\", None), _sf.pp_size_of(self) > 1)", blk)


class Formb112Peel(unittest.TestCase):
    def test_formb112_frontier_pays_on_the_formb_host(self):
        """RED before the fix: the mark stayed False, UD refused node 162 (not_local_pp_floor), 0 delivered."""
        with _env(**{SF.ENV: 1}), _formb_host("host"):
            t, _ = _tree()
            _mark(_sched(t))
            self.assertTrue(getattr(t, SF.FLOOR_LOCAL_PP_ATTR, False))
            with self.assertLogs(SF.logger, level="WARNING") as cap:
                got = _peel(t, 832)
        self.assertGreaterEqual(got, 832)
        self.assertEqual(t.dropped[0], 162)
        self.assertTrue(any("EVICT-UNBACKED-DROP node=162" in m for m in cap.output))

    def test_metal_formb112_old_mark_delivers_nothing(self):
        """The metal, line for line: the old single-rank mark (``pp_size > 1``) on the Form B host -> UD refused node 162
        with why=not_local_pp_floor and the peel delivered 0 (PrefillOutOfPages asked 832, received 0)."""
        from flliper.srt.mem_cache import unified_radix_cache as U

        with _env(**{SF.ENV: 1}), _formb_host("host"):
            t, _ = _tree()
            s = _sched(t)
            SF.mark_floor_scope(t, SF.pp_size_of(s) > 1)
            U._UD_REFUSED_LAST_T.clear()
            with self.assertLogs(U.logger, level="WARNING") as cap:
                got = _peel(t, 832)
        self.assertEqual(got, 0)
        self.assertEqual(t.dropped, [])
        self.assertTrue(any("UD-REFUSED" in m and "why=not_local_pp_floor node=162" in m for m in cap.output))

    def test_without_a_formb_plan_the_metal_shape_is_kept(self):
        """The formb112 metal on a tree that is NOT rank-alone: nothing dropped (the TP-replica guard stands)."""
        with _env(**{SF.ENV: 1}):
            t, _ = _tree()
            _mark(_sched(t))
            self.assertEqual(_peel(t, 832), 0)
            self.assertEqual(t.dropped, [])

    def test_switch_off_writes_no_mark(self):
        with _env(**{SF.ENV: 0}), _formb_host("host"):
            t, _ = _tree()
            _mark(_sched(t))
            self.assertFalse(getattr(t, SF.FLOOR_LOCAL_PP_ATTR, False))


class SpillPool(unittest.TestCase):
    """The arena references go back only through the W3 spill; on Form B's hybrid HostPoolGroup it stopped silently."""

    def _group(self):
        arena_pool = types.SimpleNamespace(secure_rows_to_l3=lambda hv: {}, arena=object())
        return types.SimpleNamespace(anchor_entry=types.SimpleNamespace(host_pool=arena_pool), arena=object()), \
            arena_pool

    def test_formb_host_resolves_the_anchor_pool(self):
        from flliper.srt.environ import envs
        from flliper.srt.mem_cache.unified_radix_cache import _w3_anchor_spill_pool

        group, arena_pool = self._group()
        with _env(**{SF.ENV: 1}), _formb_host("host"), envs.FLLIPER_PDFLIP_ENABLE_W3_SPILL_ANCHOR_POOL.override(False):
            t, _ = _tree()
            _mark(_sched(t))
            self.assertIs(_w3_anchor_spill_pool(group, t), arena_pool)

    def test_off_the_formb_host_the_switch_decides_as_before(self):
        from flliper.srt.environ import envs
        from flliper.srt.mem_cache.unified_radix_cache import _w3_anchor_spill_pool

        group, arena_pool = self._group()
        with _env(**{SF.ENV: 1}), envs.FLLIPER_PDFLIP_ENABLE_W3_SPILL_ANCHOR_POOL.override(False):
            t, _ = _tree()
            _mark(_sched(t))
            self.assertIsNone(_w3_anchor_spill_pool(group, t))
            self.assertIsNone(_w3_anchor_spill_pool(group))
        with envs.FLLIPER_PDFLIP_ENABLE_W3_SPILL_ANCHOR_POOL.override(True):
            self.assertIs(_w3_anchor_spill_pool(group), arena_pool)

    def test_a_formb_host_tree_without_the_mark_gets_no_pool(self):
        """The spill without the drop behind it is the h16n death (spilled nodes that cannot leave): both or neither."""
        from flliper.srt.environ import envs
        from flliper.srt.mem_cache.unified_radix_cache import _w3_anchor_spill_pool

        group, _ = self._group()
        with _env(**{SF.ENV: 1}), _formb_host("host"), envs.FLLIPER_PDFLIP_ENABLE_W3_SPILL_ANCHOR_POOL.override(False):
            t, _ = _tree()
            self.assertIsNone(_w3_anchor_spill_pool(group, t))

    def test_the_spill_passes_its_tree(self):
        from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        src = inspect.getsource(UnifiedRadixCache._w3_arena_spill)
        self.assertIn("_w3_anchor_spill_pool(pool, self)", src)


if __name__ == "__main__":
    unittest.main()
