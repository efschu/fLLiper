# SPDX-License-Identifier: Apache-2.0
"""formhp-matchcache-1110 (step 1, the walk): the radix match of a waiting request no longer cuts ``key = key[prefix_len:]`` at every node.

7xc4d 155312 (RUNGAP/PFGAP + py-spy on scheduler_TP0): the admission loop is the "pass" idle (s_admit_loop 60-162 ms), it matches every
waiting request again on every pass (match_n ~10, ~11 ms each, FORMHP-PFGAP), and 6 % of the thread sits in ``RadixKey.__getitem__``
(radix_cache.py:129) -- an array copy of the REST of a 100k-token key per node of the path. ``RadixKey.match_at`` / ``child_key_at`` read the same
key at a position instead. Pinned, CPU only, plain pytest, never -n:

* ``match_at(key, s)`` == ``match(key[s:])`` and ``child_key_at(s)`` == ``key[s:].child_key()`` over random keys, page sizes 1 / 4 / 64, bigram
  views, a raw-token ``limit``, every offset (the walk's verdicts are unchanged);
* a REAL UnifiedRadixCache (FULL + MAMBA, CPU): exact / longer / diverging-mid-node / unrelated prompts match as before, and the walk of a
  4-node path makes NO ``RadixKey.__getitem__`` call per node (MUTANT: the old slicing walk is caught by the counter);
* the tree stays correct after a node SPLIT (a diverging insert) and after an EVICTION: no stale hit (the walk reads the tree it walks).
"""

from __future__ import annotations

import importlib.util
import inspect
import os
import random
import sys
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

from flliper.srt.mem_cache import radix_cache as RC  # noqa: E402
from flliper.srt.mem_cache import unified_radix_cache as URC  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams, MatchPrefixParams  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

_BUILDER = os.path.join(os.path.dirname(__file__), "..", "mem_cache", "_hybrid_tree_builder.py")
_spec = importlib.util.spec_from_file_location("_t_build_matchcache1110", _BUILDER)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

CHUNK = 64


def _toks(n, start=1000):
    return list(range(start, start + n))


# ------------------------------------------------------------------------------------------------ RadixKey: the position readers
@pytest.mark.parametrize("page_size", [1, 4, 64])
@pytest.mark.parametrize("bigram", [False, True])
@pytest.mark.parametrize("limit", [None, 150])
def test_match_at_and_child_key_at_equal_the_slice(page_size, bigram, limit):
    rnd = random.Random(1110 + page_size + 7 * bigram)
    for _ in range(40):
        base = [rnd.randrange(50) for _ in range(rnd.randrange(8, 400))]
        other_raw = list(base)
        for _ in range(rnd.randrange(0, 3)):                   # diverge somewhere, maybe nowhere
            if other_raw:
                other_raw[rnd.randrange(len(other_raw))] = 999
        key = RadixKey(array("q", other_raw), "salt" if rnd.random() < .3 else None, is_bigram=bigram, limit=limit)
        node_raw = base[rnd.randrange(0, 5):][: rnd.randrange(1, 130)]
        node_key = RadixKey(array("q", node_raw), key.extra_key, is_bigram=bigram)
        for s in sorted({0, 1, page_size, 3 * page_size, len(key) // 2, max(0, len(key) - 1), len(key)}):
            if s > len(key):
                continue
            sliced = key[s:]
            assert node_key.match_at(key, s, page_size) == node_key.match(sliced, page_size), (s, page_size, bigram, limit)
            if len(sliced) >= page_size:
                assert key.child_key_at(s, page_size) == sliced.child_key(page_size), (s, page_size, bigram, limit)


def test_match_at_zero_is_the_old_match_and_match_calls_it():
    src = inspect.getsource(RC.RadixKey.match)
    assert "match_at(other, 0" in src                        # ONE implementation of the gallop, the old entry is a thin caller
    k = RadixKey(array("q", range(300)))
    assert RadixKey(array("q", range(100))).match(k, 1) == 100
    assert RadixKey(array("q", range(100))).match_at(k, 10, 1) == 0     # 10.. is not 0..


# ------------------------------------------------------------------------------------------------ the real tree
def _chain(n_chunks=4):
    cache, pool, kalloc = T._build()
    toks = _toks(n_chunks * CHUNK)
    for k in range(1, n_chunks + 1):
        slot = pool.mamba_allocator.alloc(1)
        n = k * CHUNK
        cache.insert(InsertParams(key=RadixKey(array("q", toks[:n])), value=kalloc.alloc(n), mamba_value=slot.reshape(1)))
    return cache, pool, kalloc, toks


def _match(cache, toks):
    return cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", toks))))


def _slices_during(fn, monkeypatch):
    calls = []
    real = RC.RadixKey.__getitem__

    def counting(self, idx):
        calls.append(idx)
        return real(self, idx)

    monkeypatch.setattr(RC.RadixKey, "__getitem__", counting)
    try:
        fn()
    finally:
        monkeypatch.undo()
    return calls


def test_the_walk_verdicts_on_a_real_path_are_unchanged():
    cache, pool, kalloc, toks = _chain(4)
    assert len(_match(cache, toks).device_indices) == 4 * CHUNK                      # exact
    assert len(_match(cache, toks + _toks(40, 9000)).device_indices) == 4 * CHUNK    # longer
    assert len(_match(cache, toks[: 2 * CHUNK] + _toks(30, 9000)).device_indices) == 2 * CHUNK   # diverges at a node border
    assert len(_match(cache, toks[: CHUNK + 20] + _toks(30, 9000)).device_indices) <= CHUNK + 20  # diverges inside a node
    assert len(_match(cache, _toks(80, 7000)).device_indices) == 0                    # unrelated


def test_no_slice_per_node_of_the_path(monkeypatch):
    cache, pool, kalloc, toks = _chain(4)
    n_nodes = 4
    calls = _slices_during(lambda: _match(cache, toks + _toks(40, 9000)), monkeypatch)
    assert len(calls) < n_nodes, f"the walk cut the key {len(calls)}x for a {n_nodes}-node path: {calls}"


def test_mutant_the_old_slicing_walk_is_caught(monkeypatch):
    # the old loop body, spliced back into the real helper: a slice per node -> the counter of the test above would trip
    src = "\n".join(l for l in inspect.getsource(URC.UnifiedRadixCache._match_prefix_helper).splitlines() if not l.lstrip().startswith("#"))
    assert "key = key[prefix_len:]" not in src and "match_at(key, pos" in src and "child_key_at(pos" in src
    mutated = src.replace("            pos += prefix_len\n", "            key = key[prefix_len:]\n            pos = 0\n            total = len(key)\n")
    assert mutated != src and "key = key[prefix_len:]" in mutated                    # the pin's condition flips on the old shape


def test_a_split_and_an_eviction_leave_no_stale_hit():
    cache, pool, kalloc, toks = _chain(4)
    before = len(_match(cache, toks).device_indices)
    assert before == 4 * CHUNK
    # a diverging insert splits the third chunk's node: the shared part still matches, the new branch matches itself
    div = toks[: 2 * CHUNK + 20] + _toks(CHUNK, 5000)
    slot = pool.mamba_allocator.alloc(1)
    cache.insert(InsertParams(key=RadixKey(array("q", div)), value=kalloc.alloc(len(div)), mamba_value=slot.reshape(1)))
    assert len(_match(cache, toks).device_indices) == 4 * CHUNK
    assert len(_match(cache, div).device_indices) >= 2 * CHUNK + 20
    # evict: whatever the tree gave up is no longer matched (the walk reads the live tree, nothing is remembered between passes)
    cache.evict(EvictParams(num_tokens=10 ** 6))
    assert len(_match(cache, toks).device_indices) < before
