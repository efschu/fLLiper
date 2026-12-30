"""EVICT-SPILL 1110 A4 (review follow-up of F2a/F2b): the DEVICE round of ``UnifiedRadixCache._w3_arena_spill`` (and its aux stage) asks the L3
record ONCE per call -- one ``secure_rows_to_l3_batch`` over all candidates, the staging-row test as one tensor op -- instead of a
``secure_rows_to_l3`` and an ``int(hv.min())`` per device node (the same defect class as the host-only round, urc ~9485-9574 before).

Measured by OPERATION COUNT over N = 100 / 400 / 1000 device nodes that hold a host copy (a tenth UNPAIRABLE, 4/10 pending, the rest copied);
the counts of one spill call are the same for every N. The UNPAIRABLE nodes are counted apart and never asked again; pending ones are
requested once; only copied nodes give their host copy up (F1b-keep: no release without an L3 copy).

MUTANTS: the per-node call at the pop (``batch_secure_fn`` -> None) and the per-node staging ``min`` -- both turn the count test red.
"""
from __future__ import annotations

import os
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.mem_cache import form_a_host_shadow as R12  # noqa: E402
from flliper.srt.mem_cache import l3_secured as l3s  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import InsertParams  # noqa: E402
from flliper.srt.mem_cache.pool_host import arena_pool as AP  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType  # noqa: E402
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache  # noqa: E402
from flliper.srt.pdflip import host_only_spill as HOS  # noqa: E402

from test_host_only_spill_scaling_1110 import _Pool, _counted  # noqa: E402
from test_unified_radix_cache_unittest import CacheConfig, build_fixture  # noqa: E402

L3_ASYNC_REAL = True   # the production batch / record forms (the conftest seam would replace them)
FULL = ComponentType.FULL
PAGES = 4
STG = 8                # staging rows: arena row = host id - 8
WANT = 64


def _world(n):
    """N device-resident nodes with a host copy (rows STG + i*PAGES ...), plus one node on STAGING rows (never a candidate)."""
    cache, allocator, _ = build_fixture(CacheConfig(page_size=1, components=(FULL,), kv_size=16384, max_context_len=16384))
    for i in range(n + 1):
        key = [100 + i] * PAGES
        cache.insert(InsertParams(key=RadixKey(key, None), value=allocator.alloc(PAGES).to(dtype=torch.int64)))
    nodes = sorted((x for x in cache._collect_all_nodes() if x is not cache.root_node), key=lambda x: x.id)
    pool = _Pool(n * PAGES + 8, staging_rows=STG)
    n_unp, n_pend = n // 10, n // 2 - n // 10
    staged = nodes[-1]
    staged.component_data[FULL].host_value = torch.arange(0, PAGES, dtype=torch.int64)       # below staging_rows
    for i, node in enumerate(nodes[:-1]):
        slots = list(range(i * PAGES, (i + 1) * PAGES))
        node.component_data[FULL].host_value = torch.tensor([STG + s for s in slots], dtype=torch.int64)
        node.hash_value = ["h%d-%d" % (node.id, j) for j in range(PAGES)]
        if i < n_unp:
            l3s.mark_unpairable(pool.arena, slots, pool.arena.gens[slots], final=True)
        elif i >= n_unp + n_pend:
            for s in slots:
                pool.arena.secure(s)
    return cache, pool, nodes, (n_unp, n_pend, n - n_unp - n_pend), staged


class _Rel:
    """Records which nodes' host copies the round gave up (the real release needs the whole HiCache machinery)."""

    def __init__(self):
        self.nodes = []

    def rec(self, node):
        self.nodes.append(node)
        return 0, int(node.component_data[FULL].host_value.numel())


def _spill(cache, pool):
    rel = _Rel()
    with mock.patch.object(R12, "role", return_value=None), \
            mock.patch.object(UnifiedRadixCache, "_evict_component_and_detach_lru",
                              lambda self, node, comp, target=None, tracker=None: rel.rec(node)):
        cache.W3_SPILL_EMPTY_BACKOFF_S = 0.0
        got = cache._w3_arena_spill(pool, WANT)
    return got, rel


def _run(monkeypatch, n):
    cache, pool, nodes, cls, staged = _world(n)
    with monkeypatch.context() as m:
        c = _counted(m, pool)
        got, rel = _spill(cache, pool)
    return cache, pool, nodes, cls, staged, got, rel, c


def test_the_device_round_counts_the_same_operations_at_every_n(monkeypatch):
    runs = [_run(monkeypatch, n) for n in (100, 400, 1000)]
    base = dict(runs[0][-1])
    for r in runs:
        assert dict(r[-1]) == base, "operation counts grow with N: %r vs %r (N=%d)" % (dict(r[-1]), base, len(r[2]))
    c = runs[0][-1]
    assert c["batch"] == 1 and c["secured"] == 1 and c["request"] <= 1 and c["min"] == 0, dict(c)
    assert c["unique"] <= 24, dict(c)    # keys + batch + the released nodes' slots_of (constant: WANT/PAGES nodes) -- equal for every N, above
    for cache, pool, nodes, (n_unp, n_pend, n_ready), staged, got, rel, _c in runs:
        assert got == WANT, got
        assert len(rel.nodes) == WANT // PAGES


def test_only_copied_nodes_give_up_their_host_copy_and_the_rest_is_asked_once(monkeypatch):
    cache, pool, nodes, (n_unp, n_pend, n_ready), staged, got, rel, c = _run(monkeypatch, 100)
    final_slots = {s for i in range(n_unp) for s in range(i * PAGES, (i + 1) * PAGES)}
    pend_slots = {s for i in range(n_unp, n_unp + n_pend) for s in range(i * PAGES, (i + 1) * PAGES)}
    ready_ids = {nd.id for nd in nodes[n_unp + n_pend:-1]}
    assert rel.nodes and all(nd.id in ready_ids for nd in rel.nodes), "a node without its L3 copy gave up its host copy (F1b-keep)"
    assert staged not in rel.nodes
    urgent = pool.arena._l3wb_urgent
    assert urgent == pend_slots and not (urgent & final_slots), "pending slots asked once, unpairable ones never"
    assert all(nd.component_data[FULL].host_value is not None for nd in nodes[:n_unp + n_pend])


def test_a_second_call_does_not_wake_the_write_behind_again(monkeypatch):
    cache, pool, nodes, cls, staged, got, rel, c = _run(monkeypatch, 100)
    l3s.WAKE.clear()
    _spill(cache, pool)
    assert not l3s.WAKE.is_set(), "the same pending set again must not wake the writer"


def test_the_spill_line_names_the_unpairable_nodes_and_the_batch(monkeypatch, caplog):
    import logging

    cache, pool, nodes, (n_unp, *_r), staged = _world(50)
    cache._w3_spill_n = 0
    with caplog.at_level(logging.INFO):
        _spill(cache, pool)
    assert any("W3-ARENA SPILL" in m and ("unpairable_nodes=%d" % n_unp) in m and "batch_ms=" in m for m in caplog.messages), caplog.messages


def test_a_pool_with_a_replaced_per_leaf_form_keeps_the_per_node_call(monkeypatch):
    """The unit seams (spies on ``secure_rows_to_l3``) see exactly the calls they saw before: per node at the pop, until ``want``."""
    cache, pool, nodes, cls, staged = _world(40)
    seen = []
    real = pool.secure_rows_to_l3

    def spy(hv):
        seen.append(int(hv.min()))
        return real(hv)

    pool.secure_rows_to_l3 = spy
    _spill(cache, pool)
    assert seen, "the replaced per-node form is called"
    assert pool.__dict__.get("_batch_used") is None


def test_aux_round_batches_the_kv_pages(monkeypatch):
    """The aux stage (device nodes whose only host-only aux state is the mamba anchor): one batch call for all candidates, the anchor helper per
    node as before; only copied nodes release, unpairable ones stay and are not asked again."""
    from flliper.srt.pdflip import forma_l3_subtree as FLS

    cache, pool, nodes, (n_unp, n_pend, n_ready), staged = _world(60)
    real = nodes[n_unp + n_pend:-1][:8] + nodes[:3]                     # 8 copied, 3 unpairable
    class _N:     # hashable (the round keeps ``id(node)`` sets)
        def __init__(self, **kw):
            self.__dict__.update(kw)

    aux = [_N(
        id=nd.id, hash_value=nd.hash_value,
        component_data={FULL: types.SimpleNamespace(host_value=nd.component_data[FULL].host_value),
                        ComponentType.MAMBA: types.SimpleNamespace(host_value=torch.zeros(1, dtype=torch.int64))}) for nd in real]
    rel = _Rel()
    fake = types.SimpleNamespace(
        components={FULL: object(), ComponentType.MAMBA: object()},
        evictable_host_leaves=set(),
        _w3_spill_keys=lambda p, ns: UnifiedRadixCache._w3_spill_keys(cache, p, ns),
        _evict_component_and_detach_lru=lambda node, base, target=None, tracker=None: rel.rec(node),
        pdflip_node_depth=lambda n: 0)
    calls = {"batch": 0}
    orig_b = _Pool.secure_rows_to_l3_batch

    def cb(self, hl):
        calls["batch"] += 1
        return orig_b(self, hl)

    monkeypatch.setattr(_Pool, "secure_rows_to_l3_batch", cb)
    with mock.patch.object(FLS, "_secure_child_anchors", lambda *a, **k: None), mock.patch.object(R12, "record_state", lambda *a, **k: None):
        out = UnifiedRadixCache._s109c_aux_device_round(fake, pool, aux, 64, None, 1)
    assert calls["batch"] == 1, "one batch call for all aux candidates"
    copied = {nd.id for nd in real[:8]}
    assert out["spilled"] == 8 and {nd.id for nd in rel.nodes} == copied, (out["spilled"], len(rel.nodes))
    assert out["pending"] == 3, "the three unpairable nodes stay (counted pending, kept in L2)"


# ------------------------------------------------------------------------------------------------------------------ mutants
def test_mutant_per_node_secure_call_is_red(monkeypatch):
    runs = []
    for n in (100, 400):
        with mock.patch.object(AP, "batch_secure_fn", lambda pool: None):
            runs.append(_run(monkeypatch, n))
    assert runs[1][-1]["secured"] > runs[0][-1]["secured"] or runs[1][-1]["unique"] > runs[0][-1]["unique"], \
        "the mutant's counts must grow with N: %r / %r" % (dict(runs[0][-1]), dict(runs[1][-1]))
    with pytest.raises(AssertionError):
        assert dict(runs[0][-1]) == dict(runs[1][-1])


def test_mutant_staging_min_per_node_is_red(monkeypatch):
    def per_node(pool, nodes):
        return {id(x) for x in nodes if int(x.component_data[FULL].host_value.min()) < STG}

    runs = []
    for n in (100, 400):
        with mock.patch.object(HOS, "_staging_flags", per_node):
            runs.append(_run(monkeypatch, n))
    assert runs[1][-1]["min"] > runs[0][-1]["min"] > 0
