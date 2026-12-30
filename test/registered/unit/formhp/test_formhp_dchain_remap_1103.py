# SPDX-License-Identifier: Apache-2.0
"""formhp-dchain-remap-1103: WHY the DRAFT-CHAIN boot self-test still failed in 8 of 12 boots since 02.11. (230au
"candidate lattice differs in rows [0]", 02c0974cf FAIL / PASS), and the fix.

Cause (logs + code, see the report): in every FAIL boot the differing row is request B whose LAST prefill chunk ran right before the
test, over the same cached prefix as a running request A (``#cached-token`` equal). Under overlap scheduling the result of that chunk
is processed after the next decode round (round N, the first with B) was launched -- after its chained draft. That result's
``cache_unfinished_req`` inserts B's prompt; the tree already holds the same tokens (A's), so ``_insert_helper`` frees B's fresh slots
and ``req_to_token_pool.write`` rewrites B's row to A's slots. Round N+1's old-path draft rebuilds B's window from the rewritten row and
reads A's draft KV (same tokens, other bytes); the chained block read B's own copy. FORMHOP-DRAFT-CHAIN-DIFF of every FAIL: "window slots
moved in rows [b]; hole entries per row unchanged; window K bytes changed in rows [b]; mapper reclaim 0 -> 0; forward counter +1".

Fix:
  * gate 5 (``remap``): every row's ``cache_protected_len`` at the launch must be unchanged at the consume (every rewrite of the
    protected range moves it) -- the chained block is dropped, the round drafts the old way, so the chain stays bit-identical to the
    old path in armed mode too; Notaus FLLIPER_FORMHP_CHAIN_REMAP_GATE=0;
  * the self-test holds its inputs fixed: the target slots of every row's window are snapshotted before the chained draft and read
    again before the old draft; a moved window defers the test (never passes it), within FLLIPER_FORMHP_DRAFT_CHAIN_SELFTEST_TRIES;
  * a failure confined to draft-cold rows (cold mark or hole entries in the window) is retried in a later round within the same
    budget; a warm row / a block-prep difference / a spent budget keeps the chain off.

Red on 490810f91: ``test_dedup_rewrite_between_the_two_drafts_*`` (no gate 5: the self-test compares the rewritten row and turns the
chain off for the process), the retry / defer tests (no budget), the C++ tail token (no ``prot``).
"""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

import test_formhp_devdraft_b3_1028 as b3
from flliper.srt.speculative import dflash_draft_chain as dc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

B, W = b3.B, b3.W


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (dc.ENV, dc.DIAG_ENV, dc.FINISH_GATE_ENV, getattr(dc, "REMAP_GATE_ENV", "_x"), getattr(dc, "TRIES_ENV", "_y")):
        monkeypatch.delenv(k, raising=False)


class _Req(b3._Req):
    def __init__(self, idx, prot):
        super().__init__(idx)
        self.cache_protected_len = prot


class _WinDraft(b3._Draft):
    """The b3 stub draft plus what the real draft also reads: the window. Its result depends on the TARGET slots of ``[len - W, len)``
    (the compact rebuild maps them into draft-slot space; another slot = another copy of the draft KV = other bytes). ``noise`` adds a
    per-row offset to the OLD-path draft only (a row whose old draft reads moved bytes)."""

    def __init__(self, w):
        super().__init__(w)
        self.noise = {}

    def __call__(self, batch, draft_input, ready, bs, block_ids, prefix_lens, positions, vloc, vloc_2d, draft_tokens, nsamp,
                 chain=False):
        super().__call__(batch, draft_input, ready, bs, block_ids, prefix_lens, positions, vloc, vloc_2d, draft_tokens, nsamp, chain)
        r2t = self.w.model_runner.req_to_token_pool.req_to_token
        lens = prefix_lens.reshape(-1)[:bs].to(torch.int64)
        rows = batch.req_pool_indices[:bs].to(torch.int64)
        cols = (lens - W).clamp(min=0).view(-1, 1) + torch.arange(W).view(1, -1)
        term = (r2t[rows.view(-1, 1), cols].to(torch.int64).sum(dim=1) % 13).view(-1, 1)
        if not chain:
            for r, v in self.noise.items():
                term[r] += v
        draft_tokens[:, 1:].add_(term)
        self.w._draft_sampler.candidate_out[:bs].add_(term.unsqueeze(-1))
        return True


def _prep(w, rnd, bonus, seq):
    a = list(b3._prep_round(w, rnd, bonus, seq))
    a[5] = torch.tensor(seq, dtype=torch.int64)  # the real call site hands round N+1's prefix_lens (FutureMap new_seq_lens)
    return tuple(a)


def _rewrite_like_cache_unfinished_req(w, req, lo, hi, prot):
    """unified_radix_cache.cache_unfinished_req after the dedup: the row's [cache_protected_len, len(new_indices)) now holds the tree's
    slots (another request's copy of the same tokens), cache_protected_len moves to len(new_indices)."""
    r2t = w.model_runner.req_to_token_pool.req_to_token
    r2t[req.req_pool_idx, lo:hi] += 50000
    req.cache_protected_len = prot


def _round_n(monkeypatch, *, armed=False):
    w = b3._worker(monkeypatch)
    if armed:
        w._draft_chain.mode = "armed"
    draft = _WinDraft(w)
    reqs = [_Req(2, 40), _Req(4, 48)]  # row 1 = request B: its last prefill chunk [48, 50) is not yet processed
    rnd = b3._Round(reqs, [40, 50], [64, 74], b3._di())
    w._fwd_seq += 1
    nd = b3._end_of_round(w, draft, rnd, bonus=[11, 12], new_seq=[43, 58])
    return w, draft, reqs, nd


# ---------------------------------------------------------------------------------------------------------------------------------
# the boot's sequence: chained draft (end of round N) -> B's last-chunk result (dedup rewrite of its window) -> round N+1
# ---------------------------------------------------------------------------------------------------------------------------------
def test_dedup_rewrite_between_the_two_drafts_drops_the_block_and_takes_no_test(monkeypatch, caplog):
    w, draft, reqs, nd = _round_n(monkeypatch)
    _rewrite_like_cache_unfinished_req(w, reqs[1], 48, 58, prot=58)
    w._fwd_seq += 1
    args = _prep(w, b3._Round(reqs, [43, 58], [64, 74], nd), [11, 12], [43, 58])
    with caplog.at_level(logging.INFO):
        assert w._draft_chain_consume(draft, args) is True
    st = w._draft_chain
    assert "self-test FAILED" not in caplog.text and st.mode == "selftest"   # 490810f91: FAILED + OFF for the process
    assert st.drop["remap"] == 1 and draft.calls == [True, False]
    # the next round has fixed inputs: the test runs and passes, the chain is armed
    nd2 = b3._end_of_round(w, draft, b3._Round(reqs, [43, 58], [64, 74], nd), bonus=[13, 14], new_seq=[47, 60])
    w._fwd_seq += 1
    with caplog.at_level(logging.INFO):
        w._draft_chain_consume(draft, _prep(w, b3._Round(reqs, [47, 60], [72, 82], nd2), [13, 14], [47, 60]))
    assert st.mode == "armed" and "self-test PASSED" in caplog.text


def test_dedup_rewrite_in_armed_mode_redrafts_bit_identical_to_the_old_path(monkeypatch):
    w, draft, reqs, nd = _round_n(monkeypatch, armed=True)
    chained = w._draft_block_tokens_buf[:2].clone()
    _rewrite_like_cache_unfinished_req(w, reqs[1], 48, 58, prot=58)
    w._fwd_seq += 1
    args = _prep(w, b3._Round(reqs, [43, 58], [64, 74], nd), [11, 12], [43, 58])
    old = list(args)
    old[9] = args[9].clone()
    draft(*old)                                                                             # the old path's block on the rewritten row
    want = old[9]
    assert not torch.equal(chained[1], want[1])                                            # the stale chained block differs
    assert w._draft_chain_consume(draft, args) is True
    assert w._draft_chain.drop["remap"] == 1 and w._draft_chain.hit == 0
    assert torch.equal(args[9], want)                                                      # the round's block IS the old path's


def test_gate5_verdicts_and_switch(monkeypatch):
    reqs = [_Req(3, 10), _Req(5, 20)]
    slots = torch.tensor([3, 5])
    tok = dc.ChainToken(fwd_seq=10, bs=2, rows=dc.batch_rows(reqs), future_slots=slots, prot=dc.batch_prot(reqs))
    di = types.SimpleNamespace(formhp_chain_mark=tok, future_indices=slots)
    kw = dict(draft_input=di, bs=2, fwd_seq=11, early_draft=True)
    assert dc.gate_consume(tok, reqs=reqs, **kw) is None
    reqs[1].cache_protected_len = 21
    assert dc.gate_consume(tok, reqs=reqs, **kw) == "remap"
    assert "remap" in dc.DROP_REASONS and "remap:0" in dc.DraftChainState().stats_line()
    monkeypatch.setenv(dc.REMAP_GATE_ENV, "0")
    assert dc.batch_prot(reqs) is None
    tok_off = dc.ChainToken(fwd_seq=10, bs=2, rows=dc.batch_rows(reqs), future_slots=slots, prot=dc.batch_prot(reqs))
    di.formhp_chain_mark = tok_off
    assert dc.gate_consume(tok_off, reqs=reqs, **kw) is None


def test_cxx_tail_chain_token_carries_gate5(monkeypatch):
    from flliper.srt.speculative import formhp_cxx_tail as ct

    st = dc.DraftChainState(mode="armed")
    w = types.SimpleNamespace(_draft_chain=st, _fwd_seq=7, _selector_sample=None)
    reqs = [_Req(1, 33)]
    c = types.SimpleNamespace(bs=1, batch=types.SimpleNamespace(reqs=reqs, req_pool_indices=torch.tensor([1])))
    nd = types.SimpleNamespace()
    ct.CxxTail._chain_token(types.SimpleNamespace(w=w), c, nd)
    assert st.pending is nd.formhp_chain_mark and st.pending.prot == (33,)


# ---------------------------------------------------------------------------------------------------------------------------------
# fixed inputs: a window that moved without gate 5 seeing it defers the test (never passes it), within the budget
# ---------------------------------------------------------------------------------------------------------------------------------
def test_moved_window_unseen_by_gate5_defers_then_turns_off(monkeypatch, caplog):
    monkeypatch.setenv(dc.TRIES_ENV, "1")
    w, draft, reqs, nd = _round_n(monkeypatch)
    w._draft_chain = dc.DraftChainState.from_env()
    nd = b3._end_of_round(w, draft, b3._Round(reqs, [40, 50], [64, 74], b3._di()), bonus=[11, 12], new_seq=[43, 58])
    _rewrite_like_cache_unfinished_req(w, reqs[1], 48, 58, prot=48)  # slots moved, cache_protected_len did not
    w._fwd_seq += 1
    with caplog.at_level(logging.INFO):
        w._draft_chain_consume(draft, _prep(w, b3._Round(reqs, [43, 58], [64, 74], nd), [11, 12], [43, 58]))
    st = w._draft_chain
    assert st.mode == "selftest" and st.retries == 1 and "FAILED" not in caplog.text
    assert "window target slots of rows [1] moved" in caplog.text
    nd2 = b3._end_of_round(w, draft, b3._Round(reqs, [43, 58], [64, 74], nd), bonus=[13, 14], new_seq=[47, 60])
    _rewrite_like_cache_unfinished_req(w, reqs[1], 50, 60, prot=48)
    w._fwd_seq += 1
    with caplog.at_level(logging.INFO):
        w._draft_chain_consume(draft, _prep(w, b3._Round(reqs, [47, 60], [72, 82], nd2), [13, 14], [47, 60]))
    assert st.mode == "off" and "no fixed-input round" in caplog.text


# ---------------------------------------------------------------------------------------------------------------------------------
# a failure on draft-cold rows only is retried; a warm row still turns the chain off at once
# ---------------------------------------------------------------------------------------------------------------------------------
def _with_draft_window(w, hole_rows):
    """A draft req_to_token in draft-slot space: 0 = the hole slot. ``hole_rows`` = pool indices whose window holds holes."""
    r2t = torch.ones(b3.POOL, b3.WIDTH, dtype=torch.int32)
    for i in hole_rows:
        r2t[i, : W // 2] = 0
    w.draft_model_runner = types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(req_to_token=r2t))


def test_failure_on_a_hole_row_only_is_retried_then_passes(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_CHAIN_COLD_ARM", "0")  # formhp-cxxnopy-1105: the old retry path, pinned under the switch
    w, draft, reqs, nd = _round_n(monkeypatch)
    _with_draft_window(w, hole_rows=[4])  # request B (pool 4) is draft-cold by evidence, unmarked (device hit on A's cold prefix)
    draft.noise = {1: 1}
    w._fwd_seq += 1
    with caplog.at_level(logging.INFO):
        w._draft_chain_consume(draft, _prep(w, b3._Round(reqs, [43, 58], [64, 74], nd), [11, 12], [43, 58]))
    st = w._draft_chain
    assert st.mode == "selftest" and st.retries == 1 and "self-test retry 1/3" in caplog.text
    draft.noise = {}
    nd2 = b3._end_of_round(w, draft, b3._Round(reqs, [43, 58], [64, 74], nd), bonus=[13, 14], new_seq=[47, 60])
    w._fwd_seq += 1
    with caplog.at_level(logging.INFO):
        w._draft_chain_consume(draft, _prep(w, b3._Round(reqs, [47, 60], [72, 82], nd2), [13, 14], [47, 60]))
    assert st.mode == "armed" and "self-test PASSED" in caplog.text


def test_cxxnopy_a_failure_on_hole_rows_only_arms_the_chain_at_once(monkeypatch, caplog):
    """formhp-cxxnopy-1105 (default): block prep equal, every differing row draft-cold by evidence -> acceptance, never bytes: armed now."""
    w, draft, reqs, nd = _round_n(monkeypatch)
    _with_draft_window(w, hole_rows=[4])
    draft.noise = {1: 1}
    w._fwd_seq += 1
    with caplog.at_level(logging.INFO):
        w._draft_chain_consume(draft, _prep(w, b3._Round(reqs, [43, 58], [64, 74], nd), [11, 12], [43, 58]))
    st = w._draft_chain
    assert st.mode == "armed" and st.retries == 0 and "PASSED on the warm part" in caplog.text


def test_failure_on_a_warm_row_is_not_retried(monkeypatch, caplog):
    w, draft, reqs, nd = _round_n(monkeypatch)
    _with_draft_window(w, hole_rows=[4])
    draft.noise = {0: 1}  # row 0 has no holes and no cold mark: a chain defect
    w._fwd_seq += 1
    with caplog.at_level(logging.INFO):
        w._draft_chain_consume(draft, _prep(w, b3._Round(reqs, [43, 58], [64, 74], nd), [11, 12], [43, 58]))
    assert w._draft_chain.mode == "off" and w._draft_chain.retries == 0 and "on warm rows [0]" in caplog.text


def test_retry_budget_is_bounded(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_CHAIN_COLD_ARM", "0")  # formhp-cxxnopy-1105: the old retry path, pinned under the switch
    monkeypatch.setenv(dc.TRIES_ENV, "0")
    w, draft, reqs, nd = _round_n(monkeypatch)
    w._draft_chain = dc.DraftChainState.from_env()
    nd = b3._end_of_round(w, draft, b3._Round(reqs, [40, 50], [64, 74], b3._di()), bonus=[11, 12], new_seq=[43, 58])
    _with_draft_window(w, hole_rows=[4])
    draft.noise = {1: 1}
    w._fwd_seq += 1
    with caplog.at_level(logging.INFO):
        w._draft_chain_consume(draft, _prep(w, b3._Round(reqs, [43, 58], [64, 74], nd), [11, 12], [43, 58]))
    assert w._draft_chain.mode == "off"


def test_a_persistent_hole_row_failure_ends_off_after_the_budget(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_CHAIN_COLD_ARM", "0")  # formhp-cxxnopy-1105: the old retry path, pinned under the switch
    w, draft, reqs, nd = _round_n(monkeypatch)
    _with_draft_window(w, hole_rows=[4])
    draft.noise = {1: 1}  # the chain really differs on the cold row, every round
    st = w._draft_chain
    rounds = 0
    seq, nxt = [43, 58], [64, 74]
    while st.mode == "selftest":
        w._fwd_seq += 1
        w._draft_chain_consume(draft, _prep(w, b3._Round(reqs, seq, nxt, nd), [11, 12], seq))
        rounds += 1
        nd = b3._end_of_round(w, draft, b3._Round(reqs, seq, nxt, nd), bonus=[11, 12], new_seq=[seq[0] + 2, seq[1] + 2])
        seq, nxt = [seq[0] + 2, seq[1] + 2], [nxt[0] + 2, nxt[1] + 2]
        assert rounds <= 10
    assert st.mode == "off" and rounds == st.tries + 1 and st.retries == st.tries


def test_failure_classification_pure():
    blk = torch.arange(16).view(2, 8)
    cand = torch.arange(2 * 7 * 4).view(2, 7, 4)
    snap = dc.snapshot(blk, torch.tensor([False, False]), cand)
    p = b3._prep()
    c1 = cand.clone()
    c1[1, 3, 2] += 1
    assert dc.failure_rows(snap, blk.clone(), c1, prep_then=p, prep_now=p) == (True, [1])
    p2 = list(b3._prep())
    p2[1] = p2[1].clone()
    p2[1][0, 0] += 1
    assert dc.failure_rows(snap, blk.clone(), c1, prep_then=p, prep_now=tuple(p2))[0] is False
    assert dc.failure_retryable(True, [1], [1]) and not dc.failure_retryable(True, [0, 1], [1])
    assert not dc.failure_retryable(False, [1], [1]) and not dc.failure_retryable(True, [], [1])
    assert dc.moved_rows(None, torch.zeros(2, 3)) is None
    assert dc.moved_rows(torch.zeros(2, 3), torch.tensor([[0, 0, 0], [0, 1, 0]])) == [1]
