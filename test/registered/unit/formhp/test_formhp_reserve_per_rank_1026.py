"""The user reserve list is per TP rank: "512,0,0" holds back 512 MiB on rank 0 only.

formb24c: the scalar collapse to the largest entry charged both 3080 peers the host card's OOM step and the
boot refused ("per-rank budget leaves no GPU memory for the KV cache ... gapped corridor holdback 0.50 GiB").
"""

from types import SimpleNamespace

import pytest

from flliper.srt.model_executor.model_runner_kv_cache_mixin import ModelRunnerKVCacheMixin

_hold = ModelRunnerKVCacheMixin._gapped_corridor_holdback


def _runner(raw, tp_rank, tp_size=3):
    parts = [int(p) for p in str(raw).split(",")]
    sa = SimpleNamespace(pp_size=1, rank_user_reserve_mib=raw, user_reserve_mib_scalar=lambda: max(parts))
    return SimpleNamespace(server_args=sa, tp_size=tp_size, tp_rank=tp_rank)


@pytest.mark.parametrize("rank,want_gib", [(0, 0.5), (1, None), (2, None)])
def test_list_holds_back_this_ranks_entry(rank, want_gib):
    rest, post = _hold(_runner("512,0,0", rank), 4.0)
    if want_gib is None:
        assert post is None and rest == 4.0
    else:
        assert post == ("gapped corridor holdback", want_gib) and rest == pytest.approx(4.0 - want_gib)


def test_scalar_still_applies_to_every_rank():
    for rank in range(3):
        rest, post = _hold(_runner("256", rank), 4.0)
        assert post == ("gapped corridor holdback", 0.25)


def test_list_of_other_length_falls_back_to_the_largest_entry():
    rest, post = _hold(_runner("512,0", 1, tp_size=3), 4.0)
    assert post == ("gapped corridor holdback", 0.5)


_pool_reserve = ModelRunnerKVCacheMixin._formhp_user_reserve_mib


@pytest.mark.parametrize("rank,want", [(0, 768), (1, 0), (2, 0)])
def test_form_b_pool_budget_reads_this_ranks_entry_of_the_string_list(rank, want):
    # formb31: "768,0,0" went through int(), the except returned 0 on every rank (FORMHP-POOL-BUDGET ... reserve 0 MiB)
    r = SimpleNamespace(server_args=SimpleNamespace(rank_user_reserve_mib="768,0,0"), _rank_vector_index=lambda: rank)
    assert _pool_reserve(r) == want


def test_form_b_pool_budget_scalar_reserve():
    r = SimpleNamespace(server_args=SimpleNamespace(rank_user_reserve_mib="512"), _rank_vector_index=lambda: 2)
    assert _pool_reserve(r) == 512


def test_form_b_pool_budget_reserve_is_not_held_back_twice():
    # formhp-hostslots-1026, formb69: "FORMHP-POOL-BUDGET ... reserve 512 MiB" AND "gapped corridor holdback=0.500" -- the
    # pool budget already deducted the reserve, the holdback took it again (KV boot stage -0.5 GiB, 2x reserve kept free)
    r = _runner("512,0,0", 0)
    r._formhp_reserve_in_pool_budget = True
    assert _hold(r, 4.0) == (4.0, None)
    assert _hold(_runner("512,0,0", 0), 4.0)[1] == ("gapped corridor holdback", 0.5)  # other paths keep the holdback
