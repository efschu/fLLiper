# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1223 (CPU only): the pool is the full 1 Mi context although the boot backs only some index rows, and old cheap conversations leave the
prefix cache before the cap grows. nacht25: asked 1 048 576, built 879 522, no refusal."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import contextlib
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

import test_formhp_k48_kvindex_1221 as KX
from flliper.srt import formhp_kv_index_vmm as KI

CELL, DIM = 12 * 132, 128


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    KI.reset_for_tests()
    monkeypatch.setattr(KI, "wanted", lambda: True)
    monkeypatch.delenv("FLLIPER_FORMHP_KVINDEX_BOOT_ROWS", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_KVINDEX_CAP", raising=False)
    yield
    KI.reset_for_tests()


def test_the_pool_is_the_users_context_not_what_the_boot_can_back():
    assert KI.pool_tokens(1048576, 879522, CELL, DIM) == 1048576 and KI._STATE["boot_rows"] == 262144


@pytest.mark.parametrize("kw", [dict(user_limit=None), dict(user_limit=500000), dict(cell_bytes=12 * (132 + 544)), dict(cell_bytes=0), dict(index_dim=None),
                                dict(is_draft=True), dict(profiled=100000)])
def test_the_profiled_size_stands_everywhere_else(kw):
    a = dict(user_limit=1048576, profiled=879522, cell_bytes=CELL, index_dim=DIM)
    a.update(kw)
    assert KI.pool_tokens(**a) == a["profiled"] and KI._STATE["boot_rows"] == 0


@pytest.mark.parametrize("env", ["FLLIPER_FORMHP_KVINDEX_BOOT_ROWS", "FLLIPER_FORMHP_KVINDEX_CAP"])
def test_the_switches_restore_the_cut_pool(monkeypatch, env):
    monkeypatch.setenv(env, "0")
    assert KI.pool_tokens(1048576, 879522, CELL, DIM) == 879522


def test_the_boot_backs_the_first_rows_and_the_first_tick_withholds_the_rest(monkeypatch):
    """MUTANT (no cap before the first grow): a slot above the backed rows would be handed out and its key written to the replacement page."""
    KI._STATE["boot_rows"] = 80
    vf, bufs = KX._alloc(monkeypatch, layers=2, rows=404, width=4, chunk=16)
    a = KX._inline(KI.arena())
    assert tuple(bufs[0].shape) == (404, 4) and a.mapped == a.wanted == 80 and vf.backed == 80 * 4 * 2
    assert KI.idle_mib_for_lend() == pytest.approx((404 - 80) * 8 / KX.MIB)                 # the lend may use the rest from the start
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_AIR_TOKENS", "40")
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_EVAL_TICKS", "1")
    monkeypatch.setattr(KI, "slots_needed", lambda r: int(r.rows))
    alloc = KX._Alloc(n=100, page=4)
    s = KX._Sched(alloc, peer_offer=10 ** 9)
    c = KI.KvIndexCtl()
    c.tick(s)
    assert c.cap == 19 and int(alloc.free_pages.max()) == 19                                  # page 19 = rows 76..79, the last backed ones
    s.waiting_queue = [types.SimpleNamespace(rows=200)]
    for _ in range(3):
        c.tick(s)
    assert c.cap >= 50 and a.mapped >= (c.cap + 1) * 4 and int(alloc.free_pages.max()) == c.cap


# --- old cheap conversations first ------------------------------------------------------------------------------------------------------------
class _Node:
    def __init__(self, n, t, parent=None):
        self.key, self.last_access_time, self.parent = list(range(n)), t, parent


class _Tree:
    def __init__(self, leaves):
        self.evictable_device_leaves, self.only, self.gone = set(leaves), None, []

    @contextlib.contextmanager
    def peel_only(self, leaves):
        self.only = list(leaves)
        yield
        self.only = None

    def evict(self, params):
        n = 0
        for x in self.only:
            if n < params.num_tokens:
                n += len(x.key)
                self.gone.append(x)
                self.evictable_device_leaves.discard(x)
        return types.SimpleNamespace(num_tokens_evicted=n)


def _ctl(monkeypatch, keep=2, path=100):
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_STALE_KEEP", str(keep))
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_STALE_PATH", str(path))
    return KI.KvIndexCtl()


def test_the_oldest_cheap_leaves_go_the_long_prompt_and_the_newest_stay(monkeypatch):
    root = _Node(30, 0)
    long_, a, b, c, d = _Node(5000, 1), _Node(40, 2, root), _Node(50, 3), _Node(60, 4), _Node(60, 5)
    deep = _Node(10, 1.5, _Node(5000, 1))                         # a short tail on a long path: giving it up costs the long path's anchor
    t = _Tree([long_, a, b, c, d, deep])
    k = _ctl(monkeypatch)
    assert k.stale_first(types.SimpleNamespace(tree_cache=t), 80) is True and t.gone == [a, b]
    assert k.stale_first(types.SimpleNamespace(tree_cache=t), 80) is False and t.gone == [a, b]  # nothing cheap and old is left: the cap grows


@pytest.mark.parametrize("tree", [None, types.SimpleNamespace(evictable_device_leaves={1})])
def test_without_a_tree_that_can_be_asked_the_cap_grows(monkeypatch, tree):
    assert _ctl(monkeypatch).stale_first(types.SimpleNamespace(tree_cache=tree), 10) is False


def test_the_tick_evicts_instead_of_growing_and_grows_when_it_cannot(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_AIR_TOKENS", "40")
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_EVAL_TICKS", "1")
    k = _ctl(monkeypatch)
    k.cap, k.host_capped = 60, True
    monkeypatch.setattr(KI, "_engage", lambda alloc, pages, page: None)
    s = KX._Sched(KX._Alloc(n=1000, page=4, live=range(1, 58)), peer_offer=10 ** 9)
    s.tree_cache = _Tree([_Node(50, i) for i in range(4)])
    assert k.tick(s) is None and k.cap == 60 and len(s.tree_cache.gone) == 1
    s.tree_cache = _Tree([])
    assert k.tick(s) == "grow" and k.cap == 67


def test_the_real_tree_peels_only_the_named_leaves():
    from flliper.srt.mem_cache.unified_cache_components.full_component import FullComponent

    a, b = _Node(4, 2), _Node(4, 1)
    seen = []
    cache = types.SimpleNamespace(evictable_device_leaves={a, b}, _peel_only=[a])
    comp = types.SimpleNamespace(cache=cache, component_type="full")
    real = FullComponent._peel_heap
    try:
        FullComponent._peel_heap = lambda self, leaves, request, tracker: seen.append(list(leaves))
        FullComponent._peel(comp, 4, {"full": 0})
    finally:
        FullComponent._peel_heap = real
    assert seen == [[a]]                                          # b is the older one: the plain walk would have taken it
