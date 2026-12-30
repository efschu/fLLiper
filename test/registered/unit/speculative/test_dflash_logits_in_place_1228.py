# SPDX-License-Identifier: Apache-2.0
"""Rounds that draw their tokens (a temperature above 0) keep a bounded amount of a card's memory, however many there are.

A server over several cards gathers the logits of such a round behind the verify graph: a new tensor every time. The graph of the accept held the ones it was captured over, and their address was part of its key, so a
later round's lay elsewhere and got a key, a graph and 8 MiB of their own. On three cards some 190 such rounds took the last 500 MiB of the smallest one, and the next small request of the scheduler ended the group.

Here: the worker's own method and the real book of graphs (its keys, what it holds, its warm-up, its cap) over many rounds with 1, 2, 3, 4 answers and back; what is held is counted. Then what the pool of the K/V books
for it, against what the worker makes."""
from __future__ import annotations

import ast
import inspect
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.model_executor import pool_configurator as pc
from flliper.srt.speculative import dflash_worker_v2 as W
from flliper.srt.speculative import formhp_segment_graph as sg
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=25, suite="base-a-test-cpu")

BLOCK, VOCAB, SEATS, K = 8, 16384, 6, 8
SIZES = [1, 2, 3, 4, 3, 2, 1, 4, 1, 2]


class _Graph:
    def capture(self, fn):
        fn()

    def replay(self):
        pass


class _Book(sg.SegmentGraph):
    """The real book; what the graphs compute is not what is asked here."""

    def __init__(self, **kw):
        super().__init__("selacc", switch_env="FLLIPER_FORMHP_SELACC_GRAPH", graph_cls=_Graph, require_cuda=False, **kw)

    def run(self, **kw):
        bs = kw["key_extra"][0]
        out = lambda *_a: (torch.zeros(bs, dtype=torch.int32), torch.zeros(bs, dtype=torch.int64))  # noqa: E731
        got = super().run(**{**kw, "body": out, "eager": out, "mutable": [], "zero_check": None})
        return out() if got is None else got

    def graphs(self):
        return sum(e.graph is not None for e in self._ents.values())

    def held(self):
        """Bytes of every tensor the book keeps alive."""
        seen = {}
        for e in self._ents.values():
            for t in [*e.refs, *(e.statics or ()), *(x for h in e.holder for x in h)]:
                if t is not None:
                    seen[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        return sum(seen.values())


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_GRAPH", "1")
    monkeypatch.setenv("FLLIPER_DFLASH_Q_GUARD", "0")
    monkeypatch.setattr(W, "_sampler_parity_ensure", lambda device: None)
    from flliper.srt.speculative import formhp_selector_accept as sa

    monkeypatch.setattr(sa, "ensure_selftest", lambda device, vocab: None)
    w = W.DFlashWorkerV2.__new__(W.DFlashWorkerV2)
    for name, value in (("_draft_probs_buf", None), ("_q_guard_stats", None), ("_q_guard_rounds", 0), ("_q_guard_last", None), ("tp_rank", 0), ("_selacc_seg", _Book(max_keys=116)),
                        ("_verify_logits_buf", None), ("_verify_logits_anew", True), ("server_args", types.SimpleNamespace(max_running_requests=2, max_running_requests_ceiling=SEATS))):
        object.__setattr__(w, name, value)
    return w


def _round(w, bs, logits=None, top_k=20):
    """One round of ``bs`` answers whose logits have just been gathered: a tensor of their own, gone with the round."""
    logits = torch.full((bs * BLOCK, VOCAB), float(bs)) if logits is None else logits
    si = types.SimpleNamespace(temperatures=torch.ones(bs, 1), top_ks=torch.full((bs,), top_k, dtype=torch.int32), top_ps=torch.full((bs,), 0.95), min_ps=torch.zeros(bs), is_all_greedy=False,
                               need_top_k_sampling=True, need_top_p_sampling=True, need_min_p_sampling=False)
    a, b = w._selector_sampling_accept(candidates=torch.zeros((bs, BLOCK), dtype=torch.int64), next_token_logits=logits, candidate_ids=torch.zeros((bs, BLOCK - 1, K), dtype=torch.int64),
                                       q_rows=torch.zeros((bs, BLOCK - 1, K)), sampling_info=si, draft_input=types.SimpleNamespace(max_top_k=top_k, uniform_top_k_value=top_k))
    assert a.shape == b.shape == (bs,)


def test_many_rounds_with_every_number_of_answers_hold_no_more_than_the_first_ones(worker):
    w, book, seen = worker, worker._selacc_seg, []
    for n in range(600):
        for _ in range(1 + n % 3):                                               # (an answer's rounds come in a row, more or fewer of them)
            _round(w, SIZES[n % len(SIZES)])
        if n % 100 == 99:
            seen.append((book.graphs(), len(book._ents), book.held()))
    assert seen[0] == seen[-1], f"it grows: graphs, keys and bytes held after every hundredth: {seen}"
    assert seen[-1][0] == seen[-1][1] == len(set(SIZES)) and book.evicted == 0, "one graph for each number of answers"
    rows = SEATS * BLOCK * VOCAB * 4
    assert book.held() < rows + SEATS * (BLOCK - 1) * VOCAB * 4 + (1 << 20), "the logits of all seats once, the draft's probabilities, crumbs"
    assert book.counts["graph"] > 1000 and book.counts["warmup"] == 2 * len(set(SIZES))


def test_the_accept_reads_the_rounds_own_logits(worker):
    w, book, read = worker, worker._selacc_seg, []
    run = book.run
    book.run = lambda **kw: read.append(kw["pinned"][0].clone()) or run(**kw)
    want = []
    for bs in (2, 1, 4, 2, 6):
        want.append(torch.randn(bs * BLOCK, VOCAB))
        _round(w, bs, logits=want[-1].clone())
    assert all(torch.equal(a, b) for a, b in zip(read, want)) and len(read) == len(want)


def test_logits_that_have_a_place_already_are_not_copied(worker):
    """The other servers: the verify graph leaves the whole vocabulary, at one address."""
    w, book, at = worker, worker._selacc_seg, []
    object.__setattr__(w, "_verify_logits_anew", False)
    run = book.run
    book.run = lambda **kw: at.append(kw["pinned"][0].data_ptr()) or run(**kw)
    out = torch.zeros(2 * BLOCK, VOCAB)
    for _ in range(5):
        _round(w, 2, logits=out)
    assert set(at) == {out.data_ptr()} and w._verify_logits_buf is None and book.graphs() == 1


def test_every_way_that_gathers_says_so(worker):
    w = worker
    object.__setattr__(w, "_verify_logits_anew", False)
    vlp = types.SimpleNamespace(finish_local_verify_logits=lambda logits, head: logits * 2)
    assert torch.equal(w._gather_verify_logits(vlp, torch.ones(2, 3), None), torch.full((2, 3), 2.0)) and w._verify_logits_anew is True
    calls = [n for n in ast.walk(ast.parse(inspect.getsource(W))) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "finish_local_verify_logits"]
    assert len(calls) == 1, "nobody gathers beside _gather_verify_logits"


# ---- what the pool books for it --------------------------------------------------------------------------------------------------------------------------------------------------------
def _mr(tp_size=3, **sa):
    return types.SimpleNamespace(is_draft_worker=False, spec_algorithm=types.SimpleNamespace(is_dflash_family=lambda: True), tp_rank=2, tp_size=tp_size, model_config=types.SimpleNamespace(vocab_size=VOCAB),
                                 server_args=types.SimpleNamespace(**{**dict(speculative_draft_window_size=2048, speculative_num_draft_tokens=BLOCK, max_running_requests=2, max_running_requests_ceiling=SEATS), **sa}))


@pytest.fixture
def shared(monkeypatch):
    from flliper.srt.layers import logits_processor as lp

    monkeypatch.setenv(lp.VERIFY_LOCAL_VOCAB_ENV, "1")
    monkeypatch.setenv("FLLIPER_DFLASH_WINDOW_POOL", "1")
    monkeypatch.delenv("FLLIPER_FORMHP", raising=False)


def test_the_pool_books_what_the_worker_makes_and_what_its_graphs_work_in(worker, shared):
    for bs in (1, 4):
        _round(worker, bs)
    made = worker._draft_probs_buf.untyped_storage().nbytes() + worker._verify_logits_buf.untyped_storage().nbytes()
    matrix = SEATS * BLOCK * VOCAB * 4
    assert pc.drawn_accept_bytes(_mr()) == made + pc.DRAWN_ACCEPT_COPIES * matrix
    from flliper.srt import formhp_chunk_fit as cf

    assert pc.DRAWN_ACCEPT_COPIES == cf.VERIFY_PROB_COPIES


def test_it_comes_off_the_pool_once(shared, monkeypatch):
    mr = _mr()
    cell, reserve = pc.apply_window_pool_draft_charge(mr, 32768, 43008)
    draft = pc.window_pool_draft_rows(mr.server_args, 2048) * (43008 - 32768)
    assert cell == 32768 and reserve == draft + pc.drawn_accept_bytes(mr) and reserve > draft
    assert pc.accept_seats(types.SimpleNamespace(max_running_requests=2, max_running_requests_ceiling=None)) == 2


@pytest.mark.parametrize("why", ["one card has the head", "gathered inside the graph", "a plan books it"])
def test_nobody_else_pays(shared, monkeypatch, why):
    from flliper.srt.layers import logits_processor as lp

    mr = _mr(tp_size=1 if why == "one card has the head" else 3)
    if why == "gathered inside the graph":
        monkeypatch.setenv(lp.VERIFY_LOCAL_VOCAB_ENV, "0")
    if why == "a plan books it":
        monkeypatch.setenv("FLLIPER_FORMHP", "1")
    assert pc.drawn_accept_bytes(mr) == 0
