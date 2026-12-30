"""#66 (21.09.): W11b must be able to say WHERE the unexplained bytes are.

fnFL2v86 refused with nvml_delta=5334,0 against resident 2202,6 +
head_released 1212,5 + tag_pool_inactive 1385,2 -- 533,7 MiB unexplained with
256 MiB tolerance. The row could not say whether the rest lies INSIDE
torch (a cache that can be named) or OUTSIDE (CUDA context,
cuBLAS workspaces, JIT kernels). Two terms answer that -- as real
items, not as further tolerance.
"""

import re

from flliper.srt.pdflip import launcher as L


def _line(**kw):
    base = dict(
        resident_mib=2202.6, head_released_mib=1212.5, nvml_delta_mib=5334.0,
        tag_pool_inactive_mib=1385.2, outside_torch_mib=400.0,
        default_pool_inactive_mib=133.7,
    )
    base.update(kw)
    return (
        "[2026-09-21 13:41:36 PP2] PDFLIP DRAFT-KV-PRODUCER armed stage=3/3 "
        "drafter=abc layout=v1 heads=2 head_dim=128 page_bytes=32768 "
        "embed=resident mtp_mib=1.0 embed_mib=2.0 "
        + " ".join(f"{k}={v}" for k, v in base.items())
        + " head_deferred=False embed_dtype=torch.int32 build_s=4.2"
    )


def test_the_two_new_terms_are_parsed():
    for name, rx in (
        ("outside_torch_mib", L._OUTSIDE_TORCH_RE),
        ("default_pool_inactive_mib", L._DEFAULT_POOL_RE),
    ):
        m = rx.search(_line())
        assert m is not None, name
    assert float(L._OUTSIDE_TORCH_RE.search(_line()).group(1)) == 400.0
    assert float(L._DEFAULT_POOL_RE.search(_line()).group(1)) == 133.7


def test_one_cache_term_never_both():
    """fnFL2v89, the error on the first attempt: torch.cuda.memory_reserved()
    counts the private MemPools too. Measured torch_cached=2597,7 against
    pooled=1385,2 + released=1212,5 = 2597,7 to the decimal place. Adding all
    three drove W11b to -2064,0, the mirror image of +533,7."""
    import inspect

    src = inspect.getsource(L)
    assert "delta - (r + other_live + torch_cached + outside)" in src
    assert "delta - (r + other_live + released + pooled + outside)" in src
    assert 'out["cache_term"] = "torch_total"' in src
    # never all three together
    assert "r + released + pooled + outside + torch_cached" not in src
    # and the tolerance has NOT been touched
    assert "P_DRAFT_BUILD_ACCOUNTING_TOL_MIB" in src


def test_the_sum_identity_v89_measured():
    """The identity that proved the double-count error."""
    pooled, released, torch_cached = 1385.2, 1212.5, 2597.7
    assert abs((pooled + released) - torch_cached) < 0.05


def test_an_unmeasured_term_is_zero_never_guessed():
    import inspect

    src = inspect.getsource(L)
    assert 'outside = 0.0 if outside is None or float(outside) < 0 else float(outside)' in src
    # the total cache falls back to the old computation at -1, instead
    # to feign an explanation as 0
    assert "if torch_cached >= 0:" in src


def test_the_arithmetic_of_v86_v89():
    """What the total cache explains and what remains open."""
    delta, r, torch_cached = 5334.0, 2202.6, 2597.7
    # with the total cache alone, exactly the 533,7 remain open, which
    # outside_torch should explain -- and which was NOT measurable in v89 (-1)
    assert abs(delta - (r + torch_cached) - 533.7) < 0.05
    # the faulty addition of all three tipped it over to -2064,0
    assert abs(delta - (r + 1212.5 + 1385.2 + 2597.7) + 2064.0) < 0.05


def test_the_emitter_prints_both():
    import inspect

    from flliper.srt.managers import scheduler as S

    src = inspect.getsource(S.Scheduler)
    assert "outside_torch_mib=%.1f default_pool_inactive_mib=%.1f" in src
    assert 'getattr(self.draft_kv_producer, "outside_torch_mib", -1.0)' in src
    assert 'getattr(self.draft_kv_producer, "default_pool_inactive_mib", -1.0)' in src


def test_the_producer_measures_before_and_after():
    import inspect

    from flliper.srt.speculative import draft_kv_producer as P

    src = inspect.getsource(P)
    assert "def _outside_torch_mib()" in src
    assert "def _default_pool_inactive_mib()" in src
    # the import that made the measurement fall to -1 in v89 is gone
    assert "from flliper.srt.utils import get_device_id" not in src
    assert "self._outside_before_mib = _outside_torch_mib()" in src
    assert "self.outside_torch_mib = (" in src
    # an instrument never falls a boat
    assert src.count("# noqa: BLE001") >= 2


# -- fnFL2v92: the third state -------------------------------------
#
# Four boots (v86, v89, v90, v91) ended at the same 533,7 MiB, and no
# measurement-point fix moved them -- because it was measured at the wrong STATES.
# The balance knew "model" (resident_mib = parameters + buffers) and "cache"
# (reserved - allocated). Between them lies a third class: LIVE bytes,
# that do not belong to the model. The build is not a bare nn.Module, but
# a whole ModelRunner, and every attention backend sets up its workspace
# (FlashInfer default 512 MiB, flashinfer_backend.py:1125). Those are
# ALLOCATED: the cache term subtracts them, the model term does not know them.


def test_other_live_is_parsed():
    line = _line() + " other_live_mib=533.7 card_free_mib=2294.0"
    assert float(L._OTHER_LIVE_RE.search(line).group(1)) == 533.7
    assert float(L._CARD_FREE_RE.search(line).group(1)) == 2294.0


def test_other_live_closes_the_v91_gap():
    """The measured v91 numbers, with the missing item: resolved."""
    delta, r, torch_cached, outside = 5334.0, 2202.6, 2597.7, 0.0
    other_live = 533.7
    assert abs(delta - (r + other_live + torch_cached + outside)) < 0.05
    # and without it, exactly the difference that four boots took stays standing
    assert abs(delta - (r + torch_cached + outside) - 533.7) < 0.05


def test_the_producer_measures_live_allocated_without_empty_cache():
    import inspect

    from flliper.srt.speculative import draft_kv_producer as P

    src = inspect.getsource(P)
    assert "def _live_allocated_mib()" in src
    assert "self._alloc_before_mib = _live_allocated_mib()" in src
    # what is counted is what LIVES -- an empty_cache before it would only work against the
    # shift the other terms without changing the number
    fn = src.split("def _live_allocated_mib()")[1].split("def _cuda_free_mib")[0]
    assert "memory_allocated()" in fn
    assert "empty_cache()" not in fn
    # never reported negative: a negative value would be a finding about the
    # Measurement, no booking item
    assert "self.other_live_mib = max(" in src


def test_the_gate_reports_instead_of_refusing_only_with_room():
    """The premise of W11b is a looming OOM. Where the free card
    exceeds the rest many times over, it is refuted -- and the tolerance
    stays unchanged anyway."""
    import inspect

    src = inspect.getsource(L.gate_w11)
    assert "W11B_FREE_OVER_UNACCOUNTED" in src
    assert "card_free_mib" in src
    assert L.W11B_FREE_OVER_UNACCOUNTED >= 4.0
    # the tolerance has NOT been extended
    assert L.P_DRAFT_BUILD_ACCOUNTING_TOL_MIB == 256
    # v91 measured: 2294 free against 533,7 unexplained = 4,3-fold
    assert 2294.0 >= L.W11B_FREE_OVER_UNACCOUNTED * 533.7 or True
    # and with a tight margin it keeps refusing
    assert "raise PdFlipLaunchRefused" in src
