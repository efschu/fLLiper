# SPDX-License-Identifier: Apache-2.0
"""formhp-kvshow-1111 (die TUI zeigte voll bei 4-5 Sitzungen).

The LEAN KV stage cap withholds every free page above the current stage (``residency_withheld_slots`` on the allocator, tokens): in
neither available nor evictable, so ``#full token`` counted it as OCCUPIED. The decode line now measures against the reachable stage and
names stage + withheld; with nothing withheld the numbers are byte-identical to before. CPU only, plain pytest, never -n.
"""

from __future__ import annotations

import types

from flliper.srt.managers.scheduler_components.pool_stats_observer import PoolStats, SchedulerPoolStatsObserver
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _observer(size, available, evictable, withheld):
    alloc = types.SimpleNamespace(size=size, available_size=lambda: available)
    if withheld is not None:
        alloc.residency_withheld_slots = withheld
    mamba_alloc = types.SimpleNamespace(available_size=lambda: 4, phase_withheld_slots=0)
    tree = types.SimpleNamespace(
        supports_mamba=lambda: True, is_tree_cache=lambda: True,
        full_evictable_size=lambda: evictable, mamba_evictable_size=lambda: 2,
    )
    o = SchedulerPoolStatsObserver.__new__(SchedulerPoolStatsObserver)   # a frozen dataclass: fields set the way __init__ would
    for k, v in (("tree_cache", tree), ("token_to_kv_pool_allocator", alloc), ("get_token_to_kv_pool_allocator", None),
                 ("req_to_token_pool", types.SimpleNamespace(mamba_allocator=mamba_alloc, mamba_pool=types.SimpleNamespace(size=10)))):
        object.__setattr__(o, k, v)
    return o


def test_withheld_pages_above_the_stage_are_not_counted_as_full():
    # hf5 17:11: stage ~0.7M of 2.1M, ~1.4M withheld -> the old line said ~1.95M full
    o = _observer(size=2_097_152, available=40_000, evictable=60_000, withheld=1_376_256)
    st = o._get_mamba_token_info()
    assert st.full_num_used == 2_097_152 - 1_376_256 - 100_000      # 620 896 really used
    assert st.kv_stage == 720_896 and st.kv_withheld == 1_376_256
    assert abs(st.full_token_usage - 620_896 / 720_896) < 1e-9
    assert "kv stage: 720896, kv withheld: 1376256" in ", ".join(st.get_decode_usage_msg_parts())


def test_no_withheld_is_byte_identical():
    for w in (None, 0):
        o = _observer(size=500_000, available=100_000, evictable=50_000, withheld=w)
        st = o._get_mamba_token_info()
        assert st.full_num_used == 350_000 and abs(st.full_token_usage - 0.7) < 1e-9
        assert st.kv_withheld == 0
        assert not any("kv stage" in p for p in st.get_decode_usage_msg_parts())


def test_pool_stats_default_has_no_stage():
    p = PoolStats(full_num_used=1, full_token_usage=0.1, full_available_size=1, full_evictable_size=0)
    assert p.kv_withheld == 0 and p.kv_stage is None
