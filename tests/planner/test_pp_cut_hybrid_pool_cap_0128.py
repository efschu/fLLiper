"""The planner must know the same KV cap as the server.

fnFL2w60: the server allocated 269952 tokens on all three P-ranks
(`_hybrid_kv_token_cap`, #79), the PP cut priced 937950. The planner
reserved slot for the 3,5-fold and refused each higher
expert residency (W40) -- with 8,5-10,5 GB free VRAM per card.
"""
import types

import pytest

from flliper.srt.server_args import ServerArgs


def _sa(**kw):
    sa = ServerArgs.__new__(ServerArgs)
    sa.max_running_requests = kw.get("running", 1)
    sa.max_mamba_cache_size = kw.get("mamba", None)
    sa.context_length = kw.get("ctx", 262144)
    sa.model_config = kw.get("model_config", types.SimpleNamespace(mambaish_config=object()))
    sa.disable_radix_cache = kw.get("disable_radix", True)
    sa.speculative_num_draft_tokens = kw.get("draft", None)
    sa.speculative_algorithm = kw.get("spec", None)
    return sa


def test_dense_model_gets_no_cap():
    """Pure attention pools may legitimately exceed running x ctx --
    they carry the prefix/radix cache."""
    sa = _sa(model_config=types.SimpleNamespace(mambaish_config=None))
    assert sa._pp_cut_hybrid_pool_cap() is None
    assert _sa(model_config=None)._pp_cut_hybrid_pool_cap() is None


def test_hybrid_caps_at_running_times_context():
    cap = _sa(running=1, ctx=262144)._pp_cut_hybrid_pool_cap()
    assert cap is not None
    # the w60 value: 262144 + extra, once
    assert 262144 <= cap < 262144 * 2, cap


def test_cap_never_falls_below_server_cap():
    """THE TRAP: the server takes max(running, mamba_cache // ratio). Without
    the max() term the planner plans too little pool, the server allocates
    more -- that ends in an OOM instead of a refusal."""
    from flliper.srt.mem_cache.mamba_pool_floor import mamba_slots_per_running_req

    sa = _sa(running=1, mamba=64)
    ratio = max(int(mamba_slots_per_running_req(sa)), 1)
    expected_conc = max(1, 64 // ratio)
    without = _sa(running=1, mamba=None)._pp_cut_hybrid_pool_cap()
    mit = sa._pp_cut_hybrid_pool_cap()
    # STRICT: the mamba term must raise the cap by exactly this factor.
    # A `min(concurrency, 1)` at that spot lets `mit == ohne` and would be
    # a planner cap BELOW that of the server -> OOM instead of refusal.
    assert mit == without * expected_conc, (
        f"mamba-Term has no effect: mit={mit} ohne={without} conc={expected_conc}"
    )
    assert expected_conc > 1, "the probe measures nothing -- ratio chosen too large"


def test_without_concurrency_or_context_no_cap():
    assert _sa(running=0, mamba=None)._pp_cut_hybrid_pool_cap() is None
    assert _sa(running=1, ctx=0)._pp_cut_hybrid_pool_cap() is None


def test_caller_takes_smaller_value():
    import inspect

    src = inspect.getsource(ServerArgs._handle_pp_solve_cut)
    code = "\n".join(z for z in src.split("\n") if not z.lstrip().startswith("#"))
    assert "_pp_cut_hybrid_pool_cap()" in code
    assert "_hyb < pool_tokens" in code, (
        "the cap may only LOWER the pool, never raise"
    )
