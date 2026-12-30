# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode PF2b execution refusals (decisions 12.11., qwen 97 / 112 findings):

(b) the V100 QSA prefix-end tolerance is coupled to the CHUNK QUANTUM (16384 by default / the server's chunked-prefill size), never below the old 2048 floor: the offset between the plan and the
    start of a chunked prefill is one chunk -- a tolerance gap, not physics (hf7d5: episodes planned 2688 .. 42432 tokens short of their end were refused at > +2048);
(a) the RoPE ``cos_sin_cache`` (671 094 784 B per QSA layer) is a DERIVABLE table: the place swap does not move it and the stage fills its own lazy reserve at the ARM (commit b9eec7e25c of the PF2b
    branch; pinned here so the integration keeps it): no contiguous 640 MiB block to free on a stage card, hence no XferRefused for it;
(log) the refusal reasons the executor writes are NOT cut at 120 characters (the XferRefused line ended in "within the 5").
MUTANTS (pytest.raises): the old fixed 2048 tolerance; a refusal reason cut at 120 characters."""

from __future__ import annotations

import inspect
import re
import types

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from flliper.srt import formhp_pf2b_episode as EP  # noqa: E402
from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_qsa as Q  # noqa: E402
from flliper.srt import formhp_pf2b_shells as SH  # noqa: E402
from flliper.srt import formhp_pf2b_stages as S  # noqa: E402


@pytest.fixture(autouse=True)
def _clean():
    S.reset_for_tests()
    yield
    S.reset_for_tests()


def _plan(prefix0=122357 - 21941, tokens=21941):
    st = [types.SimpleNamespace(card="5090", layers=30, l0=0, l1=30, attn=7), types.SimpleNamespace(card="v100a", layers=18, l0=30, l1=48, attn=4)]
    return types.SimpleNamespace(stages=st, prefix0=prefix0, tokens=tokens, verdict="stages", no_qsa={})


def _allow(monkeypatch):
    S.set_qsa_capable(frozenset({"v100a", "v100b"}))
    S.set_rope_stage1_limit(1 << 20)


def test_b_the_tolerance_is_the_chunk_quantum_with_the_old_value_as_the_floor():
    assert Q.PREFIX_TOL == 2048 and Q.CHUNK_QUANTUM_DEFAULT == 16384
    assert Q.chunk_quantum() == 16384 and Q.prefix_tol() == 16384


def test_b_the_server_chunk_size_wins_and_the_floor_holds(monkeypatch):
    for size, want in ((8192, 8192), (32768, 32768), (1024, 2048), (0, 16384)):
        monkeypatch.setattr(Q, "chunk_quantum", lambda size=size: size if size > 0 else Q.CHUNK_QUANTUM_DEFAULT)
        assert Q.prefix_tol() == want


def test_b_an_episode_one_chunk_beyond_its_plan_is_no_longer_refused_two_chunks_are(monkeypatch):
    _allow(monkeypatch)
    p = _plan()
    planned = int(p.prefix0 + p.tokens)
    assert Q.precheck(p, prefix_end=planned + 6592, x=True) is None, "hf7e ep3: +6592"
    assert Q.precheck(p, prefix_end=planned + 11008, x=True) is None, "hf7d ep51: +11008"
    assert Q.precheck(p, prefix_end=planned + Q.prefix_tol(), x=True) is None
    got = Q.precheck(p, prefix_end=planned + Q.prefix_tol() + 1, x=True)
    assert got and "booked for the planned end" in got and "(> +16384: the chunk quantum 16384, floor 2048)" in got, got
    assert Q.precheck(p, prefix_end=planned + 42432, x=True) is not None, "hf7d5 ep9 +42432: still a refusal (and named with the tolerance)"


def test_mutant_the_old_fixed_tolerance_is_red(monkeypatch):
    _allow(monkeypatch)
    monkeypatch.setattr(Q, "prefix_tol", lambda: Q.PREFIX_TOL)
    p = _plan()
    with pytest.raises(AssertionError):
        assert Q.precheck(p, prefix_end=int(p.prefix0 + p.tokens) + 6592, x=True) is None


def test_a_a_derivable_rope_cache_is_never_a_place_swap_item():
    assert SH.is_derivable_rope_buffer("model.layers.3.indexer/rotary_emb.cos_sin_cache") is True
    assert SH.is_derivable_rope_buffer("model.layers.3.self_attn.rotary_emb.cos_sin_cache") is True
    assert SH.is_derivable_rope_buffer("model.layers.3.mlp.experts.w13_weight") is False
    assert SH.rope_cache_skip_on() is True
    src = inspect.getsource(EP.collect_stage_weights)
    assert "skip_rope and SH.is_derivable_rope_buffer(k)" in src, "the stage weights the place swap moves leave the RoPE cache out"
    assert 671094784 == 2621464 * 256, "the table of the refusals: 2 621 464 rows x 64 fp32"


def test_log_the_executors_refusal_reasons_are_not_cut():
    src = inspect.getsource(EX)
    for needle in ('self.refuse(f"place swap refused: {type(exc).__name__}: {str(exc)}"', 'self.refuse(f"place swap step: {type(exc).__name__}: {str(exc)}")',
                   'self.refuse(f"v100 weights not priced: {type(exc).__name__}: {str(exc)}")'):
        assert needle in src, needle
    refuse_lines = [ln for ln in src.splitlines() if "self.refuse(" in ln and "str(exc)" in ln]
    assert refuse_lines and not [ln for ln in refuse_lines if re.search(r"str\(exc\)\[:\d+\]", ln)], refuse_lines


def test_log_the_xfer_refusal_text_survives_a_long_message():
    msg = "card 1: no layer can free 671094784 contiguous bytes for 'model.layers.15.indexer/rotary_emb.cos_sin_cache' within the 5090's free rows (rows per layer: {3: 91, 11: 88})"
    cut = msg[:120]
    full = f"place swap refused: XferRefused: {msg}"
    assert len(full) > 120 and "rows per layer" in full and "rows per layer" not in cut
    with pytest.raises(AssertionError):
        assert "rows per layer" in f"place swap refused: XferRefused: {msg[:120]}"
