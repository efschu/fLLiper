# SPDX-License-Identifier: Apache-2.0
"""formhp-statecache-1029 (review Q1 MUSS-3, mutant M1): the REAL allocation sites hand an active GDN state a VRAM id
(``alloc_hot``) and a snapshot a host-RAM id, once the allocator carries the FORMHP-STATECACHE hot limit. CPU only: the
pools and trees of the existing hermetic suites, driven through their production entry points."""

from __future__ import annotations

from array import array

import torch

from flliper.srt.managers.schedule_batch import Req
from flliper.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from flliper.srt.mem_cache.radix_cache import RadixKey
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
from flliper.srt.sampling.sampling_params import SamplingParams
from test_mamba_slot_starvation import _build_tree, _make_req
from test_unified_radix_cache_unittest import CacheConfig, build_fixture

HOT = 3


def _req(rid, tokens):
    return Req(rid=rid, origin_input_text="", origin_input_ids=array("q", tokens),
               sampling_params=SamplingParams(temperature=0, max_new_tokens=1))


def test_hybrid_pool_alloc_gives_the_active_state_a_vram_id_and_the_ping_pong_host_ram_ids():
    # memory_pool.HybridReqToTokenPool.alloc (the admission): the active state hot, the ping-pong track buffers cold
    _tree, allocator, pool = _build_tree(mamba_size=16, enable_mamba_extra_buffer=True)
    pool.mamba_allocator.set_hot_limit(HOT)
    reqs = [_make_req(pool, allocator, list(range(100 * i, 100 * i + 8)), rid=f"r{i}") for i in range(3)]
    for req in reqs:
        assert 1 <= int(req.mamba_pool_idx) <= HOT
        pp = [int(x) for x in req.mamba_ping_pong_track_buffer.tolist() if int(x) >= 0]
        assert pp and all(x > HOT for x in pp)


def test_mamba_radix_cache_cow_target_is_a_vram_id():
    # mamba_radix_cache.MambaRadixCache match_prefix(cow_mamba=True): the COW target is the request's active state
    tree, allocator, pool = _build_tree(mamba_size=16)
    pool.mamba_allocator.set_hot_limit(HOT)
    tokens = list(range(900, 908))
    src = pool.mamba_allocator.alloc(1)  # a checkpoint: host-RAM id
    assert int(src) > HOT
    tree.insert(InsertParams(key=RadixKey(array("q", tokens)), value=allocator.alloc(len(tokens)), mamba_value=src))
    req = _req("cow", tokens)
    tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens)), req=req, cow_mamba=True))
    assert req.mamba_pool_idx is not None and 1 <= int(req.mamba_pool_idx) <= HOT


def test_unified_tree_mamba_component_cow_target_is_a_vram_id():
    # unified_cache_components.MambaComponent (the Form B tree, UnifiedRadixCache): the COW target is hot
    cfg = CacheConfig(components=(ComponentType.FULL, ComponentType.MAMBA))
    cache, allocator, pool = build_fixture(cfg)
    pool.mamba_allocator.set_hot_limit(HOT)
    tokens = list(range(1, 9))
    src = pool.mamba_allocator.alloc(1)
    assert int(src) > HOT
    cache.insert(InsertParams(key=RadixKey(array("q", tokens)), value=allocator.alloc(len(tokens)),
                              mamba_value=src.reshape(1)))
    req = _req(7, [])
    pool.alloc([req])  # the row; its own active state comes from the admission draw
    held = int(req.mamba_pool_idx)
    assert 1 <= held <= HOT
    pool.mamba_allocator.free(req.mamba_pool_idx.reshape(1))
    req.mamba_pool_idx = None
    m = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens)), cow_mamba=True, req=req))
    assert len(m.device_indices) == len(tokens)
    assert req.mamba_pool_idx is not None and 1 <= int(req.mamba_pool_idx) <= HOT
    assert torch.equal(pool.mamba_pool.mamba_cache.conv[0][:, req.mamba_pool_idx],
                       pool.mamba_pool.mamba_cache.conv[0][:, int(src)])
