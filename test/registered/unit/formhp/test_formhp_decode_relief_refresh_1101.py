# SPDX-License-Identifier: Apache-2.0
"""formhp-kvdecoderelief2-1101: after the decode path's relief grew the elastic KV, the pool headroom is RE-READ before the second check.

formb230n: "FORMHP-KV-DECODE-RELIEF short=... -> grown before any retract; still short=True" and the retract ran anyway:
``uniform_min_avail()`` is the snapshot ``_update_uniform_pool_budget`` publishes ONCE per iteration, so the growth the relief had just made was
invisible to the check right after it. Pinned (CPU, a stub scheduler): a relief that paid lowers the flag when the live allocator now holds the
demand (no retract); a relief that paid too little keeps it; a relief that paid nothing, or raised, leaves the flag; on a group (reduce group
> 1) or under session offload the published value is NOT re-read by one rank (a one-rank re-read would split the ranks) -- the flag stays.
"""

from __future__ import annotations

import types

import pytest

from flliper.srt.managers.scheduler import Scheduler
from flliper.srt.mem_cache import common as C
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class _Alloc:
    def __init__(self, n):
        self.n = n

    def available_size(self):
        return self.n


def _stub(avail_snapshot, avail_live, *, offload=None, group=None):
    s = types.SimpleNamespace()
    s._uniform_min_avail = avail_snapshot
    s.token_to_kv_pool_allocator = _Alloc(avail_live)
    s.kv_session_offload = offload
    s.tp_cpu_group = group
    s.tree_cache = types.SimpleNamespace()
    s.server_args = types.SimpleNamespace(pp_size=2)        # rank_alone_floor(): True (pp > 1; on the Form B host the plan says so)
    s.published = []
    for name in ("uniform_min_avail", "_refresh_uniform_min_avail_local", "_formhp_decode_relief", "_publish_rank_alone_evict_floor",
                 "_publish_uniform_evict_floor"):
        setattr(s, name, types.MethodType(getattr(Scheduler, name), s))
    return s


@pytest.fixture
def providers(monkeypatch):
    reg = []
    monkeypatch.setattr(C, "_extend_relief_providers", reg)
    return reg


def test_a_relief_that_paid_is_seen_by_the_second_check_no_retract(providers):
    s = _stub(avail_snapshot=10, avail_live=10)
    asked = []

    def relief(n):
        asked.append(n)
        s.token_to_kv_pool_allocator.n = 8192          # the grow made room; the iteration's snapshot still says 10
        return 8182

    providers.append(relief)
    assert s._formhp_decode_relief(num_tokens_next=64, kv_full_retract_flag=True) is False
    assert asked == [54] and s.uniform_min_avail() == 8192 and s.tree_cache.uniform_avail_floor == 8192


def test_a_relief_that_paid_too_little_keeps_the_flag(providers):
    s = _stub(10, 10)

    def relief(n):
        s.token_to_kv_pool_allocator.n = 40
        return 30

    providers.append(relief)
    assert s._formhp_decode_relief(64, True) is True and s.uniform_min_avail() == 40


def test_no_relief_or_a_raising_provider_leaves_the_flag(providers):
    s = _stub(10, 10)
    assert s._formhp_decode_relief(64, True) is True            # no provider registered
    providers.append(lambda n: 0)
    assert s._formhp_decode_relief(64, True) is True            # nothing freed
    providers[:] = [lambda n: (_ for _ in ()).throw(RuntimeError("boom"))]
    assert s._formhp_decode_relief(64, True) is True            # _attempt_extend_relief swallows the provider's failure
    assert s.uniform_min_avail() == 10 and not hasattr(s.tree_cache, "uniform_avail_floor")


def test_no_shortfall_asks_nobody(providers):
    s = _stub(100, 100)
    providers.append(lambda n: pytest.fail("asked without a shortfall"))
    assert s._formhp_decode_relief(64, True) is True


def test_a_group_or_session_offload_never_re_reads_by_one_rank(providers, monkeypatch):
    import torch.distributed as dist

    monkeypatch.setattr(dist, "get_world_size", lambda g=None: 2)
    s = _stub(10, 10, group=object())

    def relief(n):
        s.token_to_kv_pool_allocator.n = 8192
        return 8182

    providers.append(relief)
    assert s._formhp_decode_relief(64, True) is True            # the group's reduce decides next iteration
    assert s.uniform_min_avail() == 10 and not hasattr(s.tree_cache, "uniform_avail_floor")
    s2 = _stub(10, 10, offload=object())
    s2.token_to_kv_pool_allocator.n = 8192
    assert s2._refresh_uniform_min_avail_local() is False and s2.uniform_min_avail() == 10


def test_the_refresh_leaves_the_floor_scope_mark_on_the_rank_alone_value(providers):
    """Review of the first diff: ``_publish_uniform_evict_floor`` first marks the scope False; the iteration's own world-1 publish then sets
    ``rank_alone_floor`` (True on the Form B host / pp > 1). A refresh that left the False made ``formhp_host_alone()`` False for the rest of
    the iteration (UD-REFUSED not_local_pp_floor, the W3 spill keeping the arena references: formb112 died of that)."""
    from flliper.srt.pdflip import pp_slot_fidelity as sf

    s = _stub(10, 10)
    sf.mark_floor_scope(s.tree_cache, True)                    # the iteration's own publish had set it
    assert s.tree_cache.pdflip_sf_floor_local_pp is True

    def relief(n):
        s.token_to_kv_pool_allocator.n = 8192
        return 8182

    providers.append(relief)
    assert s._formhp_decode_relief(64, True) is False
    assert s.tree_cache.pdflip_sf_floor_local_pp is True       # still the rank-alone mark after a relief that paid
    assert s.tree_cache.uniform_avail_floor == 8192
