"""EVICT-SPILL 1110 F2 + F1b-KEEP (boot 7xc3c, 2a-2d / 3): the host-only spill costs O(1) tensor operations
per call, not O(leaves).

METAL: at the saturated tree ``W3-HOST-LEAF SPILL candidates=772 incomplete=772 released_pages=0`` -- every call popped ALL pending
leaves and paid ``_eligible`` (``int(hv.min())``) and ``secure_rows_to_l3`` (as_tensor, mask, unique, header read, record read, ``request`` + wake)
per leaf: 0.3-0.4 s of scheduler CPU per call, 25-35 calls per big prefill pass, prep_ms 14-32 s.

THE MEASURE IS AN OPERATION COUNT, never a wall time: ``torch.unique`` / ``torch.Tensor.min`` / ``l3_secured.secured`` / ``l3_secured.request`` /
the per-leaf ``arena_ref_slots`` and ``secure_rows_to_l3_batch`` calls of ONE ``spill_host_only`` call at N = 100 / 1000 / 4000 host-only leaves
(half pending, a tenth unpairable) -- they must be the SAME numbers for every N. The pool is the real ``ArenaMHAHostPool`` batch / per-leaf code
on a fake header (the 540 scaffolding needs gcc and a real arena; the counts are the point).

MUTANTS (in-process, each turns the count test red): the per-leaf ``secure_rows_to_l3`` call per candidate (the old line 280), the epoch's dry
flag never set (F2d), a per-node ``hv.min()`` staging test (F2b).
"""
from __future__ import annotations

import logging
import os
import time
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.mem_cache import form_a_host_shadow as R12  # noqa: E402
from flliper.srt.mem_cache import l3_secured as l3s  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams  # noqa: E402
from flliper.srt.mem_cache.pool_host import arena_pool as AP  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType  # noqa: E402
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache, _W3SpillKeys  # noqa: E402
from flliper.srt.pdflip import host_only_spill as HOS  # noqa: E402
from flliper.srt.pdflip import pp_slot_fidelity as SF  # noqa: E402

from test_unified_radix_cache_unittest import CacheConfig, build_fixture  # noqa: E402
from test_s109_backup_wall_aux_leaves_1020 import _Node, _Tree  # noqa: E402

L3_ASYNC_REAL = True   # the asynchronous forms themselves (the record is read, nothing is written in the scheduler thread)
FULL = ComponentType.FULL
PAGES = 4              # pages (= rows, page_size 1) per host-only leaf
WANT = 64              # pages one spill call asks for -> 16 leaves released


# ------------------------------------------------------------------------------------------------------------------ the fakes
class _Backend:
    """A backend whose synchronous writer must never run in the scheduler thread (S109b)."""

    def arena_secure_to_disk(self, arena, cands, writer="claim_room"):
        raise AssertionError("S109b: no L3 write in the scheduler path")


class _Arena:
    """The KV arena's header and the write-behind's shared record (``_l3sec_pub``) -- what the batch form reads."""

    def __init__(self, n):
        self.slots = n
        self.path = None
        self.slot_bytes = 32768
        self.gens = np.arange(n, dtype=np.int64) + 1
        self.states = np.full(n, 2, dtype=np.int64)
        self.refs = np.zeros(n, dtype=np.int64)
        self._l3sec_pub = (np.full(n, -1, dtype=np.int64), np.zeros(n, dtype=np.uint64))

    def secure(self, slot):
        """What the write-behind records once the slot's L3 copy exists."""
        self._l3sec_pub[0][int(slot)] = self.gens[int(slot)]

    def slot_gens_np(self, slots):
        return self.gens[np.asarray(slots, dtype=np.int64)]

    def slot_states_np(self, slots):
        return self.states[np.asarray(slots, dtype=np.int64)]

    def slot_states(self, slots):
        return [int(self.states[int(s)]) for s in slots]

    def slot_refs(self, slots):
        return [int(self.refs[int(s)]) for s in slots]

    def slot_refs_np(self):
        return self.refs.copy()

    def slot_stem(self, s):
        return "s%d" % int(s)


class _Pool:
    """The production batch / per-leaf code of ``ArenaMHAHostPool`` on the fake arena."""

    staging_rows = 0
    secure_rows_to_l3 = AP.ArenaMHAHostPool.secure_rows_to_l3
    _secure_rows_to_l3_prod = AP.ArenaMHAHostPool._secure_rows_to_l3_prod
    secure_rows_to_l3_batch = AP.ArenaMHAHostPool.secure_rows_to_l3_batch
    promote_secured_slots = AP.ArenaMHAHostPool.promote_secured_slots

    def __init__(self, n_slots, staging_rows=0):
        self.arena = _Arena(n_slots)
        self.arena_slots = n_slots
        self.staging_rows = staging_rows
        self._backend = _Backend()
        self._pending_mask = None
        self._pending = None


class _StubTree(_Tree):
    """The s109 hand-built tree plus what F2c reads (the host-leaf set) and the real group-equal keys."""

    def __init__(self):
        super().__init__(None)
        self.evictable_host_leaves = set()

    def _w3_spill_keys(self, pool, nodes):
        return _W3SpillKeys(pool, nodes, group=True)

    def _evict_host_leaf(self, node, tracker):
        super()._evict_host_leaf(node, tracker)
        self.evictable_host_leaves.discard(node)


def _leaf(tree, i, pool):
    """Host-only leaf ``i``: PAGES rows from i*PAGES, a hash per page."""
    n = _Node(tree.root_node, PAGES, start=i * PAGES)
    tree.evictable_host_leaves.add(n)
    return n, list(range(i * PAGES, (i + 1) * PAGES))


def _world(n, unpairable_frac=10, pending_frac=2):
    """N host-only leaves: the first N/10 UNPAIRABLE (record: final), the next 4N/10 PENDING (no copy), the rest READY (copy recorded)."""
    pool = _Pool(n * PAGES + 8)
    tree = _StubTree()
    n_unp = n // unpairable_frac
    n_pend = n // pending_frac - n_unp
    leaves = []
    for i in range(n):
        node, slots = _leaf(tree, i, pool)
        leaves.append((node, slots))
        if i < n_unp:
            l3s.mark_unpairable(pool.arena, slots, pool.arena.gens[slots], final=True)
        elif i >= n_unp + n_pend:
            for s in slots:
                pool.arena.secure(s)
    return tree, pool, leaves, (n_unp, n_pend, n - n_unp - n_pend)


@pytest.fixture(autouse=True)
def _env():
    HOS._N["calls"] = 100          # an ordinary call: no census walk, no line (tests that read the line set it to 0)
    l3s.WAKE.clear()
    with mock.patch.object(R12, "role", return_value=None):
        yield


class _Counts(dict):
    pass


def _counted(monkeypatch, pool):
    """Operation counters on the calls the per-leaf form multiplied by the number of leaves."""
    c = _Counts(unique=0, min=0, secured=0, request=0, per_leaf=0, batch=0, mask=0)

    def wrap(obj, name, key):
        orig = getattr(obj, name)

        def counted(*a, **k):
            c[key] += 1
            return orig(*a, **k)

        monkeypatch.setattr(obj, name, counted)

    wrap(torch, "unique", "unique")
    wrap(l3s, "secured", "secured")
    wrap(l3s, "request", "request")
    wrap(l3s, "unpairable_mask", "mask")
    wrap(AP, "arena_ref_slots", "per_leaf")     # the per-leaf form's first line
    orig_min = torch.Tensor.min

    def cmin(self, *a, **k):
        c["min"] += 1
        return orig_min(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "min", cmin)
    orig_b = _Pool.secure_rows_to_l3_batch

    def cbatch(self, hl):
        c["batch"] += 1
        return orig_b(self, hl)

    monkeypatch.setattr(_Pool, "secure_rows_to_l3_batch", cbatch)
    return c


def _one_call(monkeypatch, n):
    tree, pool, leaves, (n_unp, n_pend, n_ready) = _world(n)
    c = _counted(monkeypatch, pool)
    t0 = time.perf_counter()
    res = HOS.spill_host_only(tree, pool, WANT, 1, set())
    dt = time.perf_counter() - t0
    return tree, pool, leaves, res, c, (n_unp, n_pend, n_ready), dt


def _assert_count_independent_of_n(runs):
    """THE test: the operation counts of one call are the same at every N (and are the small constants of the batch form)."""
    base = dict(runs[0][4])
    for tree, pool, leaves, res, c, cls, dt in runs:
        assert dict(c) == base, "operation counts grow with N: %r vs %r (N=%d)" % (dict(c), base, len(leaves))
    c = runs[0][4]
    assert c["batch"] == 1, "one batch call per spill call (cascaded parents ask alone, there are none here): %r" % dict(c)
    assert c["per_leaf"] == 0, "the per-leaf form (arena_ref_slots per candidate) must not run: %r" % dict(c)
    assert c["min"] == 0, "no torch min per candidate (F2b): %r" % dict(c)
    assert c["secured"] == 1 and c["mask"] <= 2 and c["request"] <= 1, dict(c)   # the mask: the batch's own read + request's filter
    assert c["unique"] <= 3, dict(c)


# ------------------------------------------------------------------------------------------------------------------ F2a-c
def test_operation_count_does_not_grow_with_the_number_of_leaves(monkeypatch):
    runs = []
    for n in (100, 1000, 4000):
        with monkeypatch.context() as m:
            runs.append(_one_call(m, n))
    _assert_count_independent_of_n(runs)
    for tree, pool, leaves, res, c, (n_unp, n_pend, n_ready), dt in runs:
        assert res["released"] == WANT, res
        assert res["ready"] == n_ready and res["pending"] == n_pend and res["unpairable"] == n_unp, res
        assert res["unpairable_pages"] == n_unp * PAGES
    # a soft wall-time check only (the walk over the leaves is O(N) Python by nature; the tensor work is not): 4000 leaves, well under a second
    assert runs[2][6] < 5.0, "4000 leaves took %.2f s" % runs[2][6]


def test_mutant_per_leaf_secure_call_is_red(monkeypatch):
    """The old line 280: ``pool.secure_rows_to_l3(cd.host_value)`` per candidate -- the batch answers per leaf (the pool without a batch form)."""
    runs = []
    for n in (100, 1000):
        with monkeypatch.context() as m:
            tree, pool, leaves, (n_unp, n_pend, n_ready) = _world(n)
            c = _counted(m, pool)
            # a pool with no batch form: every candidate goes through the per-leaf form at the pop, as before F2a
            m.setattr(_Pool, "secure_rows_to_l3_batch", None, raising=True)
            res = HOS.spill_host_only(tree, pool, WANT, 1, set())
            runs.append((tree, pool, leaves, res, c, (n_unp, n_pend, n_ready), 0.0))
    assert runs[1][4]["per_leaf"] > runs[0][4]["per_leaf"] >= 1, "the mutant's count must grow with N: %r / %r" % (dict(runs[0][4]), dict(runs[1][4]))
    with pytest.raises(AssertionError):
        _assert_count_independent_of_n(runs)


def test_mutant_a_staging_min_per_node_is_red(monkeypatch):
    """F2b: the staging test as ``int(hv.min())`` per node (the old ``_reason`` last line) -- ``Tensor.min`` grows with N."""
    runs = []
    for n in (100, 1000):
        with monkeypatch.context() as m:
            tree, pool, leaves, (n_unp, n_pend, n_ready) = _world(n)
            c = _counted(m, pool)

            def per_node(pool_, nodes):
                from flliper.srt.mem_cache.unified_radix_cache import BASE_COMPONENT_TYPE

                return {id(x) for x in nodes if int(x.component_data[BASE_COMPONENT_TYPE].host_value.min()) < 0}

            m.setattr(HOS, "_staging_flags", per_node)
            res = HOS.spill_host_only(tree, pool, WANT, 1, set())
            runs.append((tree, pool, leaves, res, c, (n_unp, n_pend, n_ready), 0.0))
    assert runs[1][4]["min"] > runs[0][4]["min"]
    with pytest.raises(AssertionError):
        _assert_count_independent_of_n(runs)


def test_the_batch_answers_are_the_per_leaf_answers():
    """Same bytes: for a mixed world the batch dicts equal the per-leaf form's (plus the unpairable split)."""
    tree, pool, leaves, (n_unp, n_pend, n_ready) = _world(40)
    hvs = [n.component_data[FULL].host_value for n, _s in leaves]
    batch = pool.secure_rows_to_l3_batch(hvs)
    for (node, slots), b, hv in zip(leaves, batch, hvs):
        one = pool.secure_rows_to_l3(hv)
        for k in ("pages", "on_disk", "written", "unpaired"):
            assert b[k] == one[k], (k, b, one)
        assert b["lost"] == one["lost"] and b["incomplete"] == one["incomplete"]
        assert b["pending_l3"] + b["unpairable"] == one["pending_l3"]
    # the per-leaf form asked for ALL pending slots (unpairable included): the batch asked for the non-final ones only
    asked = getattr(pool.arena, "_l3wb_urgent", set())
    final = {s for n_, sl in leaves[:n_unp] for s in sl}
    assert not (asked & final)


def test_pending_leaves_are_requested_once_and_final_ones_never(monkeypatch):
    tree, pool, leaves, res, c, (n_unp, n_pend, n_ready), dt = _one_call(monkeypatch, 100)
    urgent = pool.arena._l3wb_urgent
    pend_slots = {s for n_, sl in leaves[n_unp:n_unp + n_pend] for s in sl}
    final_slots = {s for n_, sl in leaves[:n_unp] for s in sl}
    assert urgent == pend_slots, "exactly the pending slots are queued"
    assert not (urgent & final_slots)
    # a second call: nothing new is queued, so the writer is not woken again
    l3s.WAKE.clear()
    HOS.spill_host_only(tree, pool, WANT, 1, set())
    assert not l3s.WAKE.is_set(), "the same pending set again must not wake the write-behind"


def test_f1b_keep_no_leaf_without_an_l3_copy_leaves_l2(caplog):
    """F1b-KEEP (decision): an UNPAIRABLE or PENDING leaf stays in L2, only copied leaves go; the unpairable ones are named."""
    HOS._N["calls"] = 0               # the first call prints its line
    tree = _StubTree()
    pool = _Pool(64)
    a, sa = _leaf(tree, 0, pool)      # all four pages secured
    b, sb = _leaf(tree, 1, pool)      # one page unpairable, three secured
    c_, sc = _leaf(tree, 2, pool)     # one page pending, three secured
    for s in sa + sb[1:] + sc[1:]:
        pool.arena.secure(s)
    l3s.mark_unpairable(pool.arena, [sb[0]], pool.arena.gens[[sb[0]]], final=True)
    with caplog.at_level(logging.INFO):
        res = HOS.spill_host_only(tree, pool, 64, 1, set())
    gone = [n for n in (a, b, c_) if n.component_data[FULL].host_value is None]
    assert gone == [a], "only the leaf whose pages ALL have their copy leaves L2"
    assert res["released"] == PAGES and res["unpairable"] == 1 and res["unpairable_pages"] == 1 and res["pending"] == 1
    assert pool.arena._l3wb_urgent == {sc[0]}, "the pending page is asked for, the final one never"
    assert any("unpairable=1/1" in m and "W3-HOST-LEAF SPILL" in m for m in caplog.messages), "the unpairable leaf is NAMED in the line"
    assert all(pool.arena._l3sec_pub[0][s] == pool.arena.gens[s] for s in sa), "what left had its copy (record)"


def test_staging_rows_are_not_candidates_and_cost_no_per_node_min(monkeypatch):
    tree = _StubTree()
    pool = _Pool(64, staging_rows=8)
    ok, so = _leaf(tree, 3, pool)         # rows 12..15: arena rows
    st, ss = _leaf(tree, 1, pool)         # rows 4..7: below staging_rows = 8
    for s in so:
        pool.arena.secure(s - 8 if s >= 8 else s)
    c = _counted(monkeypatch, pool)
    res = HOS.spill_host_only(tree, pool, 64, 1, set())
    assert st.component_data[FULL].host_value is not None, "a leaf on staging rows is no arena page: it stays"
    assert c["min"] == 0


# ------------------------------------------------------------------------------------------------------------------ F2c, F2d on the real tree
SPAN = 16


def _real_tree(n_leaves, pool_rows=100):
    """A real ``UnifiedRadixCache`` with ``n_leaves`` host-only leaves under shared prefixes (inserted so that nodes SPLIT), rows from 100."""
    cache, allocator, _ = build_fixture(CacheConfig(page_size=1, components=(FULL,)))
    for i in range(n_leaves):
        a = [1] + [10 + i] * (SPAN - 1)                                   # shared first token: the nodes split at token 1
        key = a + [500 + i] * SPAN
        cache.insert(InsertParams(key=RadixKey(key, None), value=allocator.alloc(len(key)).to(dtype=torch.int64)))
    nodes = [n for n in cache._collect_all_nodes() if n is not cache.root_node]
    row = pool_rows
    for n in sorted(nodes, key=lambda x: -len(x.key)):                    # leaves first
        if n.children:
            continue
        n.component_data[FULL].host_value = torch.arange(row, row + len(n.key), dtype=torch.int64)
        n.hash_value = ["h%d-%d" % (n.id, j) for j in range(len(n.key))]
        row += len(n.key)
        cache._evict_to_host(n)
    setattr(cache, SF.FLOOR_LOCAL_PP_ATTR, True)
    return cache, row


def _walk_host_leaves(cache):
    return {n for n in cache._collect_all_nodes() if cache._is_host_leaf(n)}


def test_f2c_the_host_leaf_set_is_the_walk_over_splits_and_cascades():
    cache, rows = _real_tree(6)
    assert cache.evictable_host_leaves == _walk_host_leaves(cache) and len(cache.evictable_host_leaves) == 6
    pool = _Pool(rows + 8)
    for s in range(rows):
        pool.arena.secure(s)
    # cascades: leaves go, their parents become host-leaf candidates only when they are host-only themselves (here: device) -> set stays equal
    with mock.patch.object(HOS, "_N", {"calls": 100}):    # no census line: the leaf-set walk is what runs
        res = HOS.spill_host_only(cache, pool, 64, 1, set())
    assert res["leaves"] >= 1
    assert cache.evictable_host_leaves == _walk_host_leaves(cache)


def test_f2c_candidates_are_the_leaf_set_not_a_tree_walk(monkeypatch):
    cache, rows = _real_tree(6)
    pool = _Pool(rows + 8)
    walks = {"n": 0}
    orig = UnifiedRadixCache._collect_all_nodes

    def counted(self):
        walks["n"] += 1
        return orig(self)

    monkeypatch.setattr(UnifiedRadixCache, "_collect_all_nodes", counted)
    with mock.patch.object(HOS, "_N", {"calls": 100}):    # call 101: neither among the first 8 nor a multiple of 64
        HOS.spill_host_only(cache, pool, 64, 1, set())
    assert walks["n"] == 0, "the spill must not walk the whole tree on an ordinary call (F2c)"
    with mock.patch.object(HOS, "_N", {"calls": 63}):     # call 64: the census line
        HOS.spill_host_only(cache, pool, 64, 1, set())
    assert walks["n"] == 1, "the full walk (refusal census) runs for the lines that print it"


def _claims_in_one_evict(cache, pool, n_claims, never_dry=False):
    """``n_claims`` W3 spill claims inside ONE ``evict()`` (the peel), with the spill memo off (a real peel changes the tree between claims)."""
    from flliper.srt.pdflip import spill_memo

    calls = {"hos": 0, "device_walks": 0}
    orig_hos = HOS.spill_host_only

    def hos(*a, **k):
        calls["hos"] += 1
        return orig_hos(*a, **k)

    results = []

    def drive(self_comp, params, tracker):
        if never_dry and cache.__dict__.get("_w3_spill_epoch") is not None:
            class _NeverDry(dict):
                def __setitem__(self, k, v):
                    if k != "dry":
                        super().__setitem__(k, v)

            cache._w3_spill_epoch = _NeverDry(cache._w3_spill_epoch)
        for _ in range(n_claims):
            results.append(cache._w3_arena_spill(pool, SPAN))

    cache.W3_SPILL_EMPTY_BACKOFF_S = 0.0          # the 0.5 s clock must not hide the epoch (the epoch has no clock)
    comp_types = {type(c) for c in cache._components_tuple}
    with mock.patch.object(HOS, "spill_host_only", hos), \
            mock.patch.object(spill_memo, "unchanged", lambda *a, **k: False), \
            _patch_drive(comp_types, drive):
        cache.evict(EvictParams(num_tokens=SPAN))
    return calls, results


class _patch_drive:
    def __init__(self, types_, fn):
        self._ps = [mock.patch.object(t, "drive_eviction", fn) for t in types_]

    def __enter__(self):
        for p in self._ps:
            p.start()

    def __exit__(self, *a):
        for p in self._ps:
            p.stop()


def test_f2d_one_walk_per_eviction_not_one_per_claim():
    cache, rows = _real_tree(8)
    pool = _Pool(rows + 8)                      # nothing is on L3: every leaf is pending -> ready == 0 -> the walk is dry
    calls, results = _claims_in_one_evict(cache, pool, 50)
    assert results == [0] * 50
    assert calls["hos"] == 1, "exactly ONE host-only walk for 50 claims of one eviction: %r" % calls
    assert cache._w3_spill_epoch_skips_total == 49, "the other 49 are epoch skips"
    assert cache.__dict__.get("_w3_spill_epoch") is None, "the epoch ends with the outermost evict()"


def test_f2d_the_next_eviction_asks_again():
    """The epoch is a field inside ONE call, not a state between RUNs: a copy the write-behind made since is found by the next eviction."""
    cache, rows = _real_tree(8)
    pool = _Pool(rows + 8)
    calls, _ = _claims_in_one_evict(cache, pool, 5)
    assert calls["hos"] == 1
    for s in range(rows):
        pool.arena.secure(s)                    # the write-behind's pass
    calls, results = _claims_in_one_evict(cache, pool, 5)
    assert calls["hos"] >= 1 and results[0] > 0, "the next eviction walks again and releases what has its copy now: %r %r" % (calls, results)


def test_f2d_a_walk_that_found_a_ready_leaf_is_not_dry():
    """Danger direction: the epoch must not cut off a release the same eviction could still make (ready > 0 -> not dry)."""
    cache, rows = _real_tree(8)
    pool = _Pool(rows + 8)
    for s in range(rows):
        pool.arena.secure(s)
    calls, results = _claims_in_one_evict(cache, pool, 3)
    assert results[0] > 0 and calls["hos"] >= 2, "while leaves release, later claims of the same eviction walk too: %r %r" % (calls, results)


def test_mutant_the_epoch_dry_flag_never_set_is_red():
    """Drop the dry return (F2d): the walks grow with the number of claims -- the count test of F2d goes red."""
    cache, rows = _real_tree(8)
    pool = _Pool(rows + 8)
    calls, results = _claims_in_one_evict(cache, pool, 50, never_dry=True)
    assert calls["hos"] == 50, "mutant: without the dry flag every claim walks (%r)" % calls
    with pytest.raises(AssertionError):
        assert calls["hos"] == 1


# ------------------------------------------------------------------------------------------------------------------ review A2 / A3
def test_a2_a_production_pool_that_falls_back_to_the_per_leaf_form_says_so_once(monkeypatch, caplog):
    monkeypatch.setattr(AP.ArenaMHAHostPool, "_batch_fallback_warned", False, raising=False)
    pool = _Pool(64)
    pool.secure_rows_to_l3 = lambda hv: {"pages": 0, "on_disk": 0, "written": 0, "lost": 0}      # replaced on the instance: the seam
    with caplog.at_level(logging.WARNING):
        pool.secure_rows_to_l3_batch([torch.arange(4, dtype=torch.int64)])
        pool.secure_rows_to_l3_batch([torch.arange(4, dtype=torch.int64)])
    n = sum("fell back to the per-leaf form" in m for m in caplog.messages)
    assert n == 1, "exactly one warning per process: %r" % caplog.messages


def test_a3_hl_missing_counts_candidates_the_leaf_set_lacks_in_a_census_call():
    cache, rows = _real_tree(6)
    pool = _Pool(rows + 8)
    HOS._N["calls"] = 0                                         # call 1: the full census
    res = HOS.spill_host_only(cache, pool, 0, 1, set())
    assert res["hl_missing"] == 0
    victim = next(iter(cache.evictable_host_leaves))
    cache.evictable_host_leaves.discard(victim)                 # the set lags behind the tree
    HOS._N["calls"] = 0
    res = HOS.spill_host_only(cache, pool, 0, 1, set())
    assert res["hl_missing"] == 1, "a lagging leaf set must be NAMED, not silent (F2c risk)"
    HOS._N["calls"] = 100                                       # an ordinary call: not measured
    assert HOS.spill_host_only(cache, pool, 0, 1, set())["hl_missing"] == -1
