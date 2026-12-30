# SPDX-License-Identifier: Apache-2.0
"""formhp-kvfree-1112 (review of V2/V3, A1; at most THREE anchors per path): an anchor restored from the store is an anchor for the per-path cap.

V3 lets an anchored store-backed leaf drop only after its anchor was copied (K15 / S25). The next turn restores it: KV from L3, the anchor blob by ``pdflip_anchor_only_read``
(host attach) or S90b's device attach. The cap's HOLDER set is the flag ``_pdflip_anchored``, set only by the insert; the read hung a value on the node and no flag -- for the
cap the restored end node did not exist (never counted, never taken: a fourth state per path). Real UnifiedRadixCache + the real ``_pdflip_cap_path_states_d`` (the ankerlimit
harness: real rounds, real per-path cap), a stub pool and a stub store (the harness of test_anchor_l3_resume_1101), the REAL ``_pdflip_aor_read_attach``.
"""
import os
import sys
import types
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_ankerlimit_1110 as AL  # noqa: E402
from flliper.srt.mem_cache.hicache_storage import PoolName  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType  # noqa: E402


class _Pool:
    def alloc_read(self, n):
        return torch.tensor([100], dtype=torch.int64)

    def is_placeholder(self, i):
        return False

    def free(self, idx):
        pass


class _Store:
    def __init__(self, held):
        self.held = set(held)

    def batch_get_v2(self, transfers):
        t = transfers[0]
        ok = t.keys[0] in self.held
        if ok:
            t.host_indices[0] = 2
        return {PoolName.MAMBA: [ok]}


@pytest.fixture
def world(monkeypatch):
    AL._d_env(monkeypatch)
    monkeypatch.setattr(AL.urc, "_PDFLIP_END_ANCHOR", False)
    return AL._fixture()


def _states(cache):
    return sorted(d for d, n in AL._nodes(cache) if getattr(n, "_pdflip_anchored", False))


def _lose_and_restore(fx, prompt, depth):
    """the shape after V3's save + drop + the next turn's L3 restore, on the real node at ``depth``: no state and no cap flags on it (a re-created node has none), its KV host-backed;
    then the REAL anchor-only read attaches the blob."""
    cache = fx.cache
    n = AL._node_at(cache, depth, prompt=prompt[:depth])
    cd = n.component_data[ComponentType.MAMBA]
    mc = cache.components[ComponentType.MAMBA]
    from flliper.srt.mem_cache.unified_cache_components.tree_component import EvictLayer

    cache._evict_component_and_detach_lru(n, mc, target=EvictLayer.ALL, tracker=None)
    for flag in ("_pdflip_anchored", "_pdflip_end_anchor", "_pdflip_round_anchor", "_pdflip_final_anchor", "_pdflip_capped"):
        if hasattr(n, flag):
            setattr(n, flag, False)
    assert cd.value is None and cd.host_value is None
    full = n.component_data[ComponentType.FULL]
    full.host_value = torch.arange(len(n.key), dtype=torch.int64)          # the KV of the node is on the host / in the store (the AUX-HOST law)
    mc._mamba_pool_host = _Pool()
    cache.host_lru_lists.setdefault(ComponentType.MAMBA, types.SimpleNamespace(in_list=lambda x: False, insert_mru=lambda x: None))
    req = types.SimpleNamespace(rid="r", key_match_depth=depth, state_anchor_depth=0, full_untruncated_fill_ids=array("q", prompt[:depth]), extra_key=None)
    n.hash_value = ["hv%d_%d" % (n.id, i) for i in range(max(1, len(n.key) // 2))]      # the harness tree has no storage: the page hashes of the node, as the store keys them
    store = _Store({n.hash_value[-1]})
    got = cache._pdflip_aor_read_attach(req, _Pool(), store, depth, 0, "test")
    return n, got


def test_the_restored_end_node_is_a_holder_for_the_cap_and_the_real_cap_keeps_at_most_three(world):
    fx = world
    prompt = list(range(700, 700 + 61))
    for k, end in enumerate((9, 17, 25, 33, 41, 49, 57)):
        AL._round(fx, f"r{k}", prompt, end)
    before = _states(fx.cache)
    assert len(before) <= 3, before
    n, got = _lose_and_restore(fx, prompt, 56)
    assert got == 56 and n.component_data[ComponentType.MAMBA].host_value is not None, "the real read attached the blob at the old leaf end"
    assert getattr(n, "_pdflip_anchored", False), "A1: the restored anchor is a HOLDER (before the fix the read set no flag: invisible to the cap)"
    tail = AL._node_at(fx.cache, 57, prompt=prompt[:57])
    fx.cache._pdflip_cap_path_states(tail)                       # the REAL per-path cap runs after the restore
    after = _states(fx.cache)
    assert len(after) <= 3, f"at most three states per path after a restore: {after}"


def test_without_the_fix_the_restored_anchor_is_invisible_to_the_cap_mutant(world, monkeypatch):
    """MUTANT: the restore marks nothing (the old read) -> the node holds a state the cap never counts."""
    from flliper.srt.mem_cache import unified_radix_cache as U

    monkeypatch.setattr(U.UnifiedRadixCache, "_aor_note_restored", staticmethod(lambda self, node: None))
    fx = world
    prompt = list(range(700, 700 + 61))
    for k, end in enumerate((9, 17, 25, 33, 41, 49, 57)):
        AL._round(fx, f"r{k}", prompt, end)
    n, got = _lose_and_restore(fx, prompt, 56)
    assert got == 56 and n.component_data[ComponentType.MAMBA].host_value is not None
    assert not getattr(n, "_pdflip_anchored", False), "the mutant leaves the restored state out of the holder set (a state on the path the cap cannot see)"


def test_the_cap_takes_a_restored_anchor_that_is_over_the_rule_and_the_flag_comes_back_after_a_take(world):
    fx = world
    prompt = list(range(700, 700 + 61))
    for k, end in enumerate((9, 17, 25, 33, 41, 49, 57)):
        AL._round(fx, f"r{k}", prompt, end)
    n, _ = _lose_and_restore(fx, prompt, 56)
    n._pdflip_capped = True                                        # the cap had taken this anchor once
    fx.cache.components[ComponentType.MAMBA]._pdflip_note_anchored(n)
    assert n._pdflip_anchored and not n._pdflip_capped, "an anchor read back is an anchor again: the flag returns, the cap's mark goes"
