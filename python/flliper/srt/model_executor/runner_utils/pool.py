# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""CUDA graph memory pool shared across the prefill and decode graph
backends. The two phases never replay concurrently, so sharing one pool
reserves only the larger phase's capture footprint.

PER LANE, not per process (slice C). Graphs that share a memory pool
share the buffers their intermediate allocations live in: replaying two such
graphs AT THE SAME TIME lets one graph's activations overwrite the other's.
That is exactly what the multi-group runtime does once its lanes stop taking
turns, so the pool is keyed by the lane in scope -- ``None`` for the serving
group, 0..N for the lanes. Each key reserves its own capture footprint; that
extra VRAM is the price of concurrency and is a named post in the lane's
ledger, not a leak.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, List, Optional

from flliper.srt.runtime_context import current_lane_id, get_resources


def get_global_graph_memory_pool() -> Optional[Any]:
    return get_resources().graph_memory_pool.get(current_lane_id())


def set_global_graph_memory_pool(val: Any) -> None:
    get_resources().graph_memory_pool[current_lane_id()] = val


# -- burned pools (formhp-unwind2-1105, SOLL b, oom-230ce review (b) residual 1) --------------------
# A capture that FAILED and was unwound by parallel_state._unwind_failed_capture_routes drops its
# device route (_cuda_endAllocateToPool) but leaves its route in the PINNED-HOST allocator: torch
# 2.14 exposes no Python API for that one (only _cuda_endAllocateToPool / _cuda_releasePool, both
# device-side), and the host allocator then refuses the NEXT capture_begin on that pool id -- the
# exact failure formhp_commit_graph's _TorchGraph documents, which is why _recover RETIRES its pool
# instead of reusing the id. The unwind reports every pool it dropped a route on (and, for an early
# capture_begin failure that registered no route at all, its candidate pools) to
# retire_global_graph_memory_pool(); a burned id is never handed out again: the lane entry is
# cleared so get_or_create makes a fresh handle, and a backend that cached the burned one re-consults
# through is_retired_graph_memory_pool. Clearing the entry retires the ID, not the memory: graphs
# still living in a burned pool keep it alive (same direction as _TorchGraph._recover, which drops
# the anchor but never the live graphs). Bound: one entry per distinct burned id, FIFO at 128 -- an
# endless failing-capture loop must not grow a module-level registry without limit, and a process
# that burned 128 pools is long since running eager.
_RETIRED_MAX = 128
_retired_pool_keys: "OrderedDict[Any, None]" = OrderedDict()


def _pool_key(pool: Any) -> Any:
    pid = getattr(pool, "id", pool)  # a torch.cuda.MemPool carries its id; a graph_pool_handle() is the id
    try:
        return tuple(pid)
    except TypeError:
        return pid


def retire_global_graph_memory_pool(pool: Any) -> List[Any]:
    """Burn one pool id after a failed capture was unwound off it (parallel_state's unwind is the
    only caller). Every lane entry carrying the id is cleared -- the next
    get_or_create_global_graph_memory_pool for that lane hands out a fresh handle. Returns the lane
    keys that were cleared (empty when the id was not any lane's current entry, e.g. a private pool);
    the id is burned either way."""
    key = _pool_key(pool)
    if key not in _retired_pool_keys:
        _retired_pool_keys[key] = None
        while len(_retired_pool_keys) > _RETIRED_MAX:
            _retired_pool_keys.popitem(last=False)
    pools = get_resources().graph_memory_pool
    cleared: List[Any] = []
    for lane in list(pools):
        p = pools.get(lane)
        if p is not None and _pool_key(p) == key:
            pools[lane] = None
            cleared.append(lane)
    return cleared


def is_retired_graph_memory_pool(pool: Any) -> bool:
    """True when this handle was burned by a failed capture. Cheap on the default path: the registry
    is empty unless an unwind actually retired something."""
    return pool is not None and _pool_key(pool) in _retired_pool_keys


def get_or_create_global_graph_memory_pool(device_module: Any) -> Any:
    """Return this lane's graph memory pool, creating it on first use so
    later backends of the SAME lane reuse the same handle. A handle retired
    after a failed capture (see retire_global_graph_memory_pool) is never
    returned; a fresh one replaces it in the store."""
    pools = get_resources().graph_memory_pool
    key = current_lane_id()
    pool = pools.get(key)
    if pool is not None and is_retired_graph_memory_pool(pool):
        pools[key] = None
        pool = None
    if pool is None:
        pool = device_module.graph_pool_handle()
        pools[key] = pool
    return pool
