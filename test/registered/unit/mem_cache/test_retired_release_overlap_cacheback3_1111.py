"""formhp-cacheback3-1111 INSTRUMENT: RETIRED-RELEASE-OVERLAP -- before drain_retired_prefetch gives a retired prefetch's rows back, the pages that a live
tree node / another running prefetch also holds are COUNTED and the caller named. Log only: nothing is forbidden, no row is touched.
(hf6a: '#939 RETIRED PREFETCH REAPED req=0249265d 152896 row(s)' + 'ARENA-QUEUE-REFS refused=1024'; 1024 of node 1103's pages lost their slot.)
Real hybrid UnifiedRadixCache (CPU); the arena page is 4 rows, staging 5 rows."""
from __future__ import annotations

import importlib.util
import logging
import os
from array import array
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

from flliper.srt.mem_cache.base_prefix_cache import InsertParams  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType  # noqa: E402
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as URC  # noqa: E402

_B = os.path.join(os.path.dirname(__file__), "_hybrid_tree_builder.py")
_spec = importlib.util.spec_from_file_location("_t_build_overlap_cb3", _B)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
FULL = ComponentType.FULL
P, S, CH = 4, 5, 64


def _tree():
    cache, pool, kalloc = T._build()
    toks = list(range(1000, 1000 + 3 * CH))
    for k in range(1, 4):
        slot = pool.mamba_allocator.alloc(1)
        cache.insert(InsertParams(key=RadixKey(array("q", toks[:k * CH])), value=kalloc.alloc(k * CH), mamba_value=slot.reshape(1)))
    nodes, n = [], cache.root_node
    while n.children:
        n = list(n.children.values())[0]
        nodes.append(n)
    for i, x in enumerate(nodes):     # node i holds the arena rows of pages [i*16, (i+1)*16)
        cd = x.component_data[FULL]
        cd.host_value = torch.arange(i * CH, (i + 1) * CH) + S
    cache.cache_controller = SimpleNamespace(mem_pool_host=SimpleNamespace(_arena_page_tokens=P, staging_rows=S))
    cache.ongoing_prefetch = {}
    return cache, nodes


def _rows(pages):
    return torch.cat([torch.arange(p * P, p * P + P) for p in pages]) + S


class _Lines:
    def __enter__(self):
        self.msgs = []
        outer = self

        class H(logging.Handler):
            def emit(self, r):
                outer.msgs.append(r.getMessage())

        self.h = H(level=logging.INFO)
        self.lg = logging.getLogger("flliper.srt.mem_cache.unified_radix_cache")
        self.prev = self.lg.level
        self.lg.setLevel(logging.INFO)
        self.lg.addHandler(self.h)
        return self.msgs

    def __exit__(self, *a):
        self.lg.removeHandler(self.h)
        self.lg.setLevel(self.prev)


def test_pages_held_by_a_live_node_are_counted_and_the_caller_named():
    cache, nodes = _tree()
    local = SimpleNamespace(host_indices=_rows(list(range(14, 20))))     # pages 14,15 are node 0's, 16..19 node 1's
    with _Lines() as m:
        URC._retired_release_overlap_note(cache, local, "0249265d")
    line = [x for x in m if "RETIRED-RELEASE-OVERLAP" in x]
    assert line and "caller=drain_retired_prefetch" in line[0] and "req=0249265d" in line[0]
    assert "pages=6" in line[0] and "overlap_tree_pages=6" in line[0]


def test_pages_nobody_holds_count_zero_and_the_rows_are_untouched():
    cache, nodes = _tree()
    rows = _rows([100, 101, 102])
    before = rows.clone()
    with _Lines() as m:
        URC._retired_release_overlap_note(cache, SimpleNamespace(host_indices=rows), "r")
    assert any("overlap_tree_pages=0" in x and "overlap_other_prefetch_pages=0" in x for x in m)
    assert torch.equal(rows, before)


def test_pages_of_another_running_prefetch_are_counted():
    cache, nodes = _tree()
    other = SimpleNamespace()
    cache.ongoing_prefetch = {"other": (nodes[0], None, _rows([200, 201, 202]), other, None, {})}
    with _Lines() as m:
        URC._retired_release_overlap_note(cache, SimpleNamespace(host_indices=_rows([201, 202, 203])), "r")
    assert any("overlap_other_prefetch_pages=2" in x and "overlap_tree_pages=0" in x for x in m)


def test_unpaged_pool_or_empty_rows_say_nothing_and_never_raise():
    cache, nodes = _tree()
    cache.cache_controller = SimpleNamespace(mem_pool_host=SimpleNamespace(_arena_page_tokens=1, staging_rows=0))
    with _Lines() as m:
        URC._retired_release_overlap_note(cache, SimpleNamespace(host_indices=_rows([1])), "r")
        URC._retired_release_overlap_note(cache, SimpleNamespace(host_indices=None), "r")
    assert not [x for x in m if "RETIRED-RELEASE-OVERLAP" in x]


def test_mutant_without_the_tree_walk_counts_nothing(monkeypatch):
    """MUTANT: an instrument that does not look at the tree reports 0 for held pages (the first test is red)."""
    cache, nodes = _tree()
    cache.root_node.children = {}      # the walk finds no live node
    with _Lines() as m:
        URC._retired_release_overlap_note(cache, SimpleNamespace(host_indices=_rows([14, 15])), "r")
    assert any("overlap_tree_pages=0" in x for x in m)
