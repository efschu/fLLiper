# SPDX-License-Identifier: Apache-2.0
"""The first answer with a temperature does not wait for a self-test: a DFlash2 server that records no rounds at its start proves them there. On the 27B it took 2.7 s of that answer, on every card at once."""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.speculative import dflash_worker_v2 as W
from flliper.srt.speculative import formhp_sampler_parity as sp
from flliper.srt.speculative import formhp_selector_accept as sa
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

BLOCK, VOCAB, K = 8, 4096, 8


@pytest.fixture
def world(monkeypatch):
    """A worker that is about to get its graphs; ``ran`` = the self-tests that have run."""
    ran = []
    monkeypatch.delenv("FLLIPER_FORMHP", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_GRAPH", "0")
    monkeypatch.setenv("FLLIPER_DFLASH_Q_GUARD", "0")
    sa.reset_for_tests()
    monkeypatch.setattr(sa, "selftest", lambda device, vocab, **kw: ran.append(("accept", vocab)) or (False, "not asked here"))
    monkeypatch.setattr(sp, "ensure_selftest", lambda device: ran.append(("target",)) or True)
    monkeypatch.setattr(W.DFlashWorkerV2, "_solo_is_shadow", False)
    w = W.DFlashWorkerV2.__new__(W.DFlashWorkerV2)
    model = types.SimpleNamespace(vocab_size=VOCAB)
    for name, value in (("selector", object()), ("device", torch.device("cpu")), ("tp_rank", 0), ("_target_worker", types.SimpleNamespace(model_runner=types.SimpleNamespace(model_config=model))),
                        ("draft_kv_only", False), ("_draft_probs_buf", None), ("_q_guard_stats", None), ("_q_guard_rounds", 0), ("_q_guard_last", None)):
        object.__setattr__(w, name, value)
    yield w, ran
    sa.reset_for_tests()


class _Stop(Exception):
    pass


def _start(w, monkeypatch):
    """``init_cuda_graphs`` up to the first thing it does for the draft's graphs."""
    def stop(self):
        raise _Stop

    monkeypatch.setattr(W.DFlashWorkerV2, "_install_draft_pad_sink", stop)
    try:
        w.init_cuda_graphs()
    except _Stop:
        return "graphs"
    return "none"


def _drawn_round(w):
    si = types.SimpleNamespace(temperatures=torch.ones(1, 1), top_ks=torch.full((1,), 20, dtype=torch.int32), top_ps=torch.ones(1), min_ps=torch.zeros(1), is_all_greedy=False, need_top_k_sampling=True,
                               need_top_p_sampling=False, need_min_p_sampling=False)
    w._selector_sampling_accept(candidates=torch.zeros((1, BLOCK), dtype=torch.int64), next_token_logits=torch.randn(BLOCK, VOCAB),
                                candidate_ids=torch.arange(K).repeat(1, BLOCK - 1, 1), q_rows=torch.full((1, BLOCK - 1, K), 1.0 / K), sampling_info=si,
                                draft_input=types.SimpleNamespace(max_top_k=20, uniform_top_k_value=20))


def test_the_first_drawn_answer_finds_them_done(world, monkeypatch):
    w, ran = world
    assert _start(w, monkeypatch) == "graphs"
    assert ran == [("target",), ("accept", VOCAB)], "the start proves nothing: the first answer with a temperature stands still for it"
    n = ran.count(("accept", VOCAB))
    monkeypatch.setattr(W, "accept_sampling", lambda **kw: (torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int64), None))
    _drawn_round(w)
    assert ran.count(("accept", VOCAB)) == n, "the vocabulary proven at the start is not the rounds'"


@pytest.mark.parametrize("why", ["no candidates to draw from", "rounds recorded at the start", "another card drafts", "only the draft's K/V"])
def test_who_has_nothing_to_prove_here(world, monkeypatch, why):
    w, ran = world
    if why == "no candidates to draw from":
        object.__setattr__(w, "selector", None)
    elif why == "rounds recorded at the start":
        monkeypatch.setenv("FLLIPER_FORMHP", "1")
    elif why == "another card drafts":
        monkeypatch.setattr(W.DFlashWorkerV2, "_solo_is_shadow", True)
    else:
        object.__setattr__(w, "draft_kv_only", True)
        object.__setattr__(w, "_draft_worker", types.SimpleNamespace(init_cuda_graphs=lambda **kw: None))
    _start(w, monkeypatch)
    assert ran == []


def test_a_self_test_that_cannot_run_does_not_stop_the_start(world, monkeypatch, caplog):
    w, ran = world

    def broken(device, vocab):
        raise RuntimeError("no room")

    monkeypatch.setattr(sa, "ensure_selftest", broken)
    assert _start(w, monkeypatch) == "graphs" and "did not run at the start: RuntimeError: no room" in caplog.text
