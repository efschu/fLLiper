# SPDX-License-Identifier: Apache-2.0
"""formhp-devdraft-b3-1028: FORMHP-DRAFT-CHAIN -- the DFLASH draft of round N+1 at the end of round N (Basalt port b3).

CPU only. The Triton block prep the chain launches is the existing ``_prepare_dflash_draft_block`` kernel, run here for real under
``TRITON_INTERPRET=1`` (no new kernel in this change). Red on 162200e79 (no dflash_draft_chain module, reserve B + L, no
``formhp_chain_mark`` on DFlashDraftInputV2, no ``x_chain`` mark, no chain hooks in the worker).

Pinned:
  * reserve: Form B + DFLASH + overlap + switch on -> B + L + L (24 for B = 8), every other configuration unchanged;
  * gate 1 (KV reserve): an allocation simulation with the overlap commit lag -- whenever the launch gate passes, the verify slots
    the chain reads at the end of round N are the slots round N+1 reads after its own prepare; with the old reserve (2B) the gate
    refuses exactly the rounds whose slots are not yet allocated; with 3B it never refuses;
  * gate 2 (len >= W): whenever the launch gate passes, the window W the chained plan uses is the exact compact length of N+1;
  * gate 3 (batch unchanged): bs, request objects, row order, req_pool_idx, the worker's forward counter;
  * gate 4 (FutureMap mark): the relayed spec_info carries the token, its future_indices are round N's slots; filter_batch and
    merge_batch drop the mark;
  * self-test compare (prep, greedy-row block, candidate lattice) and its verdicts;
  * a stub worker: launch at round end -> consume in the next round (self-test PASSED, then hit without a second draft, bitwise the
    block the old path drafts), drops by reason, the periodic line, errors -> old path;
  * instruments: dstep ``x_chain`` mark + suspension, the hostgap split suspension; the wiring in forward_batch_generation.
"""

import inspect
import logging
import os
import random
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

from flliper.srt import formhp_dstep as ds
from flliper.srt.managers import pdflip_d_hostgap as hg
from flliper.srt.mem_cache import common as mc
from flliper.srt.speculative import dflash_draft_chain as dc
from flliper.srt.speculative import dflash_worker_v2 as dw
from flliper.srt.speculative.dflash_info_v2 import DFlashDraftInputV2


# ---------------------------------------------------------------------------------------------------------------------------------
# switch + reserve
# ---------------------------------------------------------------------------------------------------------------------------------
def test_switch_default_on(monkeypatch):
    monkeypatch.delenv(dc.ENV, raising=False)
    assert dc.switch_on()
    for v in ("0", "false", "no", "off", "OFF"):
        monkeypatch.setenv(dc.ENV, v)
        assert not dc.switch_on()
    monkeypatch.setenv(dc.ENV, "1")
    assert dc.switch_on()


def _sa(algo="DFLASH", overlap=True, k=8):
    return types.SimpleNamespace(
        speculative_algorithm=algo,
        disable_overlap_schedule=not overlap,
        max_speculative_num_draft_tokens=k,
        speculative_num_draft_tokens=k,
        speculative_num_steps=1,
        speculative_eagle_topk=None,
        page_size=1,
    )


def test_reserve_is_three_blocks_on_formb_dflash_only(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.delenv(dc.ENV, raising=False)
    assert mc.get_alloc_reserve_per_decode(_sa(), alloc_len=8) == 24
    monkeypatch.setenv(dc.ENV, "0")
    assert mc.get_alloc_reserve_per_decode(_sa(), alloc_len=8) == 16
    monkeypatch.setenv(dc.ENV, "1")
    monkeypatch.setenv("FLLIPER_FORMHP", "0")
    assert mc.get_alloc_reserve_per_decode(_sa(), alloc_len=8) == 16
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    assert mc.get_alloc_reserve_per_decode(_sa(algo="EAGLE"), alloc_len=8) == 16
    assert mc.get_alloc_reserve_per_decode(_sa(overlap=False), alloc_len=8) == 8  # no lag, no chain (needs the deferred read)


def test_req_to_token_row_holds_the_extra_reserve(monkeypatch):
    """assign_req_to_token_pool has no row-bound mask: the row must be as much wider as the reserve grew."""
    sa = _sa()
    sa.page_size, sa.speculative_eagle_topk = 64, 1
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.delenv(dc.ENV, raising=False)
    assert mc.get_draft_chain_row_extra(sa) == 8
    # formhp-r2tbound-1028: the row holds the whole page-rounded watermark, reserve (incl. the chain's term) + page - 1
    assert mc.get_req_to_token_extra_context_len(sa) == 8 + 8 + 8 + 63
    monkeypatch.setenv(dc.ENV, "0")
    assert mc.get_draft_chain_row_extra(sa) == 0
    assert mc.get_req_to_token_extra_context_len(sa) == 8 + 8 + 63
    from flliper.srt.model_executor import model_runner_kv_cache_mixin as mix

    assert inspect.getsource(mix).count("get_req_to_token_row_headroom(self.server_args, page_size=self.page_size)") == 2


# ---------------------------------------------------------------------------------------------------------------------------------
# gate 1: KV reserve -- an allocation simulation of one request under the overlap commit lag
# ---------------------------------------------------------------------------------------------------------------------------------
def _alloc_sim(reserve, *, B=8, page=1, W=16, rounds=600, seed=0, gate=dc.gate_launch):
    """prepare(N) knows seq_{N-1} (results through N-2), allocates [cur, ceil(seq_{N-1} + reserve)); verify N commits 1..B; the
    chain reads req_to_token[seq_{N+1}, +B) at the end of N; round N+1 reads the same positions after ITS prepare. Returns
    (launched, refused_kv, mismatched_launched, mismatched_refused)."""
    rng = random.Random(seed)
    row = {}  # pos -> slot id; absent = unallocated (the kernel would read whatever stands there)
    next_slot = [1]
    cur = 0
    seq_prev, seq = W, W + 4  # a request already past the window, one in-flight verify (lag 4 <= B) behind the host
    launched = refused = bad_launched = bad_refused = 0

    def prepare(committed):
        nonlocal cur
        nxt = max(cur, (committed + reserve + page - 1) // page * page)
        for p in range(cur, nxt):
            row[p] = next_slot[0]
            next_slot[0] += 1
        cur = nxt
        return nxt

    nxt = prepare(seq_prev)
    for _ in range(rounds):
        commit = rng.randint(1, B)
        seq_next = seq + commit
        why = gate(
            seq_lens_exact=torch.tensor([seq]),
            nxt_kv_lens=torch.tensor([nxt]),
            bs=1,
            block=B,
            window=W,
        )
        chained = [row.get(p, 0) for p in range(seq_next, seq_next + B)]
        seq_prev, seq = seq, seq_next
        nxt = prepare(seq_prev)  # prepare(N+1)
        unchained = [row.get(p, 0) for p in range(seq, seq + B)]
        assert all(s > 0 for s in unchained), "the old reserve must cover the verify itself"
        if why is None:
            launched += 1
            bad_launched += chained != unchained
        elif why == "kv_reserve":
            refused += 1
            bad_refused += chained != unchained
    return launched, refused, bad_launched, bad_refused


@pytest.mark.parametrize("page", [1, 64])
def test_gate1_chained_slots_are_round_n1_slots_whenever_the_gate_passes(page):
    for seed in range(4):
        launched, refused, bad_launched, bad_refused = _alloc_sim(16, page=page, seed=seed)
        assert bad_launched == 0
    # the old reserve (2B) leaves N+1's block unallocated at the end of N in some rounds; the gate refuses exactly those
    launched, refused, bad_launched, bad_refused = _alloc_sim(16, page=1, seed=1)
    assert refused > 0 and bad_refused > 0 and bad_launched == 0


@pytest.mark.parametrize("page", [1, 64])
def test_gate1_reserve_3b_never_refuses(page):
    for seed in range(4):
        launched, refused, bad_launched, _ = _alloc_sim(24, page=page, seed=seed)
        assert refused == 0 and bad_launched == 0 and launched == 600


# ---------------------------------------------------------------------------------------------------------------------------------
# gate 2: every row >= the window
# ---------------------------------------------------------------------------------------------------------------------------------
def test_gate2_window_is_the_exact_compact_length_whenever_the_gate_passes():
    rng = random.Random(7)
    W, B = 16, 8
    passed = refused = 0
    for _ in range(2000):
        seqs = [rng.randint(W - 10, W + 10) for _ in range(3)]
        commits = [rng.randint(1, B) for _ in range(3)]
        why = dc.gate_launch(
            seq_lens_exact=torch.tensor(seqs), nxt_kv_lens=torch.tensor([s + 3 * B for s in seqs]), bs=3, block=B, window=W
        )
        exact = [min(s + c, W) for s, c in zip(seqs, commits)]  # page 1: min(len_{N+1}, W)
        if why is None:
            passed += 1
            assert exact == [W, W, W]
        else:
            assert why == "short"
            refused += 1
    assert passed > 0 and refused > 0


def test_gate_launch_verdicts():
    t = torch.tensor
    assert dc.gate_launch(seq_lens_exact=t([20, 30]), nxt_kv_lens=t([36, 46]), bs=2, block=8, window=16) is None
    assert dc.gate_launch(seq_lens_exact=t([15, 30]), nxt_kv_lens=t([99, 99]), bs=2, block=8, window=16) == "short"
    assert dc.gate_launch(seq_lens_exact=t([20, 30]), nxt_kv_lens=t([36, 45]), bs=2, block=8, window=16) == "kv_reserve"
    assert dc.gate_launch(seq_lens_exact=None, nxt_kv_lens=t([36]), bs=1, block=8, window=16) == "deferred"
    assert dc.gate_launch(seq_lens_exact=t([20]), nxt_kv_lens=None, bs=1, block=8, window=16) == "deferred"
    assert dc.gate_launch(seq_lens_exact=t([20, 30]), nxt_kv_lens=t([36]), bs=2, block=8, window=16) == "deferred"


# ---------------------------------------------------------------------------------------------------------------------------------
# gates 3 + 4: consume
# ---------------------------------------------------------------------------------------------------------------------------------
class _Req:
    def __init__(self, idx):
        self.req_pool_idx = idx


def _consume_case():
    reqs = [_Req(3), _Req(5)]
    slots = torch.tensor([3, 5])
    tok = dc.ChainToken(fwd_seq=10, bs=2, rows=dc.batch_rows(reqs), future_slots=slots)
    di = types.SimpleNamespace(formhp_chain_mark=tok, future_indices=slots)
    return reqs, tok, di


def test_consume_takes_an_unchanged_batch():
    reqs, tok, di = _consume_case()
    assert dc.gate_consume(tok, draft_input=di, reqs=reqs, bs=2, fwd_seq=11, early_draft=True) is None


def test_gate3_batch_changes_drop():
    reqs, tok, di = _consume_case()
    kw = dict(draft_input=di, bs=2, fwd_seq=11, early_draft=True)
    assert dc.gate_consume(tok, reqs=[reqs[1], reqs[0]], **kw) == "batch"  # reordered rows
    assert dc.gate_consume(tok, reqs=[reqs[0], _Req(5)], **kw) == "batch"  # another request in the same pool slot
    reqs[1].req_pool_idx = 6
    assert dc.gate_consume(tok, reqs=reqs, **kw) == "batch"  # same request object, moved row
    reqs[1].req_pool_idx = 5
    assert dc.gate_consume(tok, reqs=reqs + [_Req(7)], draft_input=di, bs=3, fwd_seq=11, early_draft=True) == "batch"
    assert dc.gate_consume(tok, reqs=reqs[:1], draft_input=di, bs=1, fwd_seq=11, early_draft=True) == "batch"


def test_gate3_another_forward_in_between_drops():
    reqs, tok, di = _consume_case()
    assert dc.gate_consume(tok, draft_input=di, reqs=reqs, bs=2, fwd_seq=12, early_draft=True) == "fwd"
    assert dc.gate_consume(tok, draft_input=di, reqs=reqs, bs=2, fwd_seq=10, early_draft=True) == "fwd"


def test_gate4_mark_missing_or_foreign_drops():
    reqs, tok, di = _consume_case()
    di.formhp_chain_mark = None
    assert dc.gate_consume(tok, draft_input=di, reqs=reqs, bs=2, fwd_seq=11, early_draft=True) == "mark"
    di.formhp_chain_mark = dc.ChainToken(fwd_seq=10, bs=2, rows=tok.rows, future_slots=tok.future_slots)
    assert dc.gate_consume(tok, draft_input=di, reqs=reqs, bs=2, fwd_seq=11, early_draft=True) == "mark"


def test_gate4_future_slots_replaced_drops():
    reqs, tok, di = _consume_case()
    di.future_indices = tok.future_slots.clone()  # same values, but not the slots round N relayed into
    assert dc.gate_consume(tok, draft_input=di, reqs=reqs, bs=2, fwd_seq=11, early_draft=True) == "slots"


def test_gate2_at_consume_and_no_token():
    reqs, tok, di = _consume_case()
    assert dc.gate_consume(tok, draft_input=di, reqs=reqs, bs=2, fwd_seq=11, early_draft=False) == "short"
    assert dc.gate_consume(None, draft_input=di, reqs=reqs, bs=2, fwd_seq=11, early_draft=True) == "none"


def _di(bs=2):
    return DFlashDraftInputV2(
        topk_p=torch.zeros(bs, 1),
        topk_index=torch.zeros(bs, 1, dtype=torch.int64),
        bonus_tokens=torch.zeros(bs, dtype=torch.int64),
        new_seq_lens=torch.zeros(bs, dtype=torch.int64),
        hidden_states=torch.zeros(bs, 4),
    )


def test_gate4_filter_and_merge_drop_the_mark():
    tok = object()
    a = _di()
    a.future_indices = torch.tensor([3, 5])
    a.nxt_kv_lens_cpu = torch.tensor([40, 50])
    a.formhp_chain_mark = tok
    slots = a.future_indices
    a.filter_batch(torch.tensor([0]), new_indices_cpu=[0])
    assert a.formhp_chain_mark is None and a.future_indices is not slots
    b = _di()
    b.future_indices = torch.tensor([3, 5])
    b.formhp_chain_mark = tok
    c = _di()
    c.future_indices = torch.tensor([7])
    b.merge_batch(c)
    assert b.formhp_chain_mark is None
    assert _di().formhp_chain_mark is None


# ---------------------------------------------------------------------------------------------------------------------------------
# self-test compare
# ---------------------------------------------------------------------------------------------------------------------------------
def _prep(seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randint(0, 999, (2, 8), generator=g) for _ in range(3))


def test_compare_bitwise_verdicts():
    blk = torch.arange(16).view(2, 8)
    cand = torch.arange(2 * 7 * 4).view(2, 7, 4)
    greedy = torch.tensor([True, False])
    snap = dc.snapshot(blk, greedy, cand)
    ok, detail = dc.compare(snap, blk.clone(), cand.clone(), prep_then=_prep(), prep_now=_prep())
    assert ok, detail
    sampled = blk.clone()
    sampled[1, 3] += 1  # a sampled row draws fresh uniforms: its tokens may differ
    assert dc.compare(snap, sampled, cand.clone(), prep_then=_prep(), prep_now=_prep())[0]
    greedy_bad = blk.clone()
    greedy_bad[0, 5] += 1
    ok, detail = dc.compare(snap, greedy_bad, cand.clone(), prep_then=_prep(), prep_now=_prep())
    assert not ok and "greedy rows [0]" in detail
    cand_bad = cand.clone()
    cand_bad[1, 0, 0] += 1
    ok, detail = dc.compare(snap, blk.clone(), cand_bad, prep_then=_prep(), prep_now=_prep())
    assert not ok and "candidate lattice differs in rows [1]" in detail
    p2 = list(_prep())
    p2[2] = p2[2].clone()
    p2[2][1, 7] += 1
    ok, detail = dc.compare(snap, blk.clone(), cand.clone(), prep_then=_prep(), prep_now=tuple(p2))
    assert not ok and "verify_slots differs in rows [1]" in detail
    assert not dc.compare(snap, blk.clone(), cand.clone(), prep_then=None, prep_now=_prep())[0]
    assert not dc.compare(snap, blk.clone(), None, prep_then=_prep(), prep_now=_prep())[0]


# ---------------------------------------------------------------------------------------------------------------------------------
# instruments
# ---------------------------------------------------------------------------------------------------------------------------------
def test_dstep_x_chain_mark_and_suspension(monkeypatch):
    m = ds.MARKS
    assert m.index("x_end") < m.index("x_chain") < m.index("s_rest")
    got = []
    monkeypatch.setattr(ds, "_ACTIVE", types.SimpleNamespace(mark=got.append))
    with ds.suspended():
        ds.mark("d_build")
        with ds.suspended():
            ds.mark("d_fwd")
        ds.mark("d_sel")
    ds.mark("x_chain")
    assert got == ["x_chain"]


def test_hostgap_split_suspension(monkeypatch):
    got = []
    monkeypatch.setattr(hg, "_METER", types.SimpleNamespace(_split={}, mark=got.append))
    monkeypatch.setattr(hg, "_METER_RESOLVED", True)
    with hg.split_suspended():
        hg.split_mark("lens")
    hg.split_mark("fb")
    assert got == ["fb"]


def test_forward_wiring_in_round_order():
    src = inspect.getsource(dw.DFlashWorkerV2.forward_batch_generation)
    order = [
        "self._bump_fwd_seq()",  # formhp-dchain-cause-1102: the counter is bumped under a lock (was: self._fwd_seq = ... + 1)
        "_dstep.begin(",
        "def _host_draft(",
        "                chain\n                or (\n",
        "if _dgap is not None and not chain:",
        "return _early_draft",
        "_early_draft = self._draft_chain_consume(",
        '"v_prep"',
        '_dstep.mark("x_end")',
        "self._draft_chain_launch(",
        '_dstep.mark("x_chain")',
        "_dstep.end()",
    ]
    pos = [src.index(k) for k in order]
    assert pos == sorted(pos), list(zip(order, pos))
    # the round's early-draft guard and the consume gate 2 (_early_draft_eligible) are the same conditions
    import re

    def _conds(text):
        text = re.sub(r"#[^\n]*", "", text)
        a = text.index("self._early_draft\n")
        b = text.index("draft_input.nxt_kv_lens_cpu", a)
        return re.sub(r"\s+", "", text[a:b])

    body = src[src.index("_early_draft = bool(\n                chain"):]
    assert _conds(body) == _conds(inspect.getsource(dw.DFlashWorkerV2._early_draft_eligible))
    launch = inspect.getsource(dw.DFlashWorkerV2._draft_chain_launch)
    assert "_dstep.suspended()" in launch and "_split_suspended()" in launch
    assert "new_seq_lens.to(torch.int64)" in launch and "bonus.to(torch.int64)" in launch


# ---------------------------------------------------------------------------------------------------------------------------------
# stub worker: launch at round end -> consume in the next round
# ---------------------------------------------------------------------------------------------------------------------------------
B, W, POOL, WIDTH = 8, 16, 8, 256


def _r2t():
    r = torch.zeros(POOL, WIDTH, dtype=torch.int32)
    for i in range(POOL):
        r[i] = torch.arange(WIDTH, dtype=torch.int32) + 1000 * (i + 1)
    return r


class _Draft:
    """A deterministic draft: the proposed tokens are a function of exactly what the real draft reads (bonus, positions, verify
    slots, the draft-KV state) -- and the candidate lattice too. ``kv`` stands for the draft pool a foreign forward would move."""

    def __init__(self, w):
        self.w = w
        self.calls = []
        self.kv = 0

    def __call__(self, batch, draft_input, ready, bs, block_ids, prefix_lens, positions, vloc, vloc_2d, draft_tokens, nsamp,
                 chain=False):
        self.calls.append(chain)
        assert nsamp == bs * (B - 1)
        pos = positions.view(bs, B)
        nxt = (block_ids[:, :1] * 31 + pos[:, 1:] * 7 + vloc_2d[:, 1:].to(torch.int64) + self.kv) % 997
        draft_tokens[:, 1:].copy_(nxt)
        self.w._draft_sampler.candidate_out[:bs].copy_(nxt.unsqueeze(-1).expand(bs, B - 1, 4) + torch.arange(4))
        self.w._selector_sample = ("sel", bs)
        return True


def _worker(monkeypatch, bs=2, every=0):
    monkeypatch.setattr(dw, "get_tp_group", lambda: types.SimpleNamespace(world_size=1))
    monkeypatch.setattr(dw, "_compact_page", lambda w: 1)
    w = dw.DFlashWorkerV2.__new__(dw.DFlashWorkerV2)
    w._spec_solo_active = False
    w._spec_solo_is_host = True
    w.block_size = B
    w.draft_window_size = W
    w.use_compact_draft_cache = True
    w._early_draft = True
    w._use_triton_prepare_block = True
    w._mask_token_id = 77
    w._selector_sample = None
    w.model_runner = types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(req_to_token=_r2t()))
    w._draft_block_ids_buf = torch.zeros(8, B, dtype=torch.int64)
    w._draft_block_positions_buf = torch.zeros(8, B, dtype=torch.int64)
    w._draft_verify_out_cache_loc_buf = torch.zeros(8, B, dtype=torch.int64)
    w._draft_block_tokens_buf = torch.zeros(8, B, dtype=torch.int64)
    w._ensure_draft_block_buffers = lambda n: None
    w._draft_sampler = types.SimpleNamespace(candidate_out=torch.zeros(8, B - 1, 4, dtype=torch.int64))
    w._draft_chain = dc.DraftChainState(every=every)
    w._fwd_seq = 0
    w._early_draft_eligible = lambda ready, n, di: True
    return w


class _Round:
    """One decode round's host state as the scheduler hands it: reqs, the FutureMap slots, the relayed spec_info."""

    def __init__(self, reqs, seq, nxt, spec_info):
        self.batch = types.SimpleNamespace(
            reqs=reqs,
            req_pool_indices=torch.tensor([r.req_pool_idx for r in reqs], dtype=torch.int64),
            seq_lens_cpu=torch.tensor(seq),
            sampling_info=None,
        )
        self.draft_input = spec_info
        self.draft_input.nxt_kv_lens_cpu = torch.tensor(nxt)


def _prep_round(w, rnd, bonus, seq):
    """Round N+1's own block prep (the code before the draft section), from the FutureMap's int64 values."""
    bs = len(seq)
    block_ids = w._draft_block_ids_buf[:bs]
    pos = w._draft_block_positions_buf[:bs]
    vloc = w._draft_verify_out_cache_loc_buf[:bs]
    dw._prepare_dflash_draft_block_unchecked(
        bonus_tokens=torch.tensor(bonus, dtype=torch.int64),
        prefix_lens=torch.tensor(seq, dtype=torch.int64),
        req_pool_indices=rnd.batch.req_pool_indices,
        req_to_token=w.model_runner.req_to_token_pool.req_to_token,
        block_ids_out=block_ids,
        positions_out=pos,
        cache_loc_out=vloc,
        mask_token_id=77,
    )
    dt = w._draft_block_tokens_buf[:bs]
    dt[:, 0].copy_(block_ids[:, 0])
    return (rnd.batch, rnd.draft_input, (lambda: None), bs, block_ids, None, pos.reshape(-1), vloc.reshape(-1), vloc, dt,
            bs * (B - 1))


def _end_of_round(w, draft, rnd, bonus, new_seq):
    nd = _di(len(bonus))
    w._draft_chain_launch(
        draft,
        batch=rnd.batch,
        draft_input=rnd.draft_input,
        next_draft_input=nd,
        seq_lens_cpu_ready=lambda: None,
        bonus=torch.tensor(bonus, dtype=torch.int32),  # the accept's own dtype; the chain casts like the FutureMap
        new_seq_lens=torch.tensor(new_seq, dtype=torch.int32),
        bs=len(bonus),
    )
    nd.future_indices = rnd.batch.req_pool_indices  # Scheduler.run_batch: spec_info.future_indices = future_indices
    return nd


def _old_block(w, draft, args):
    """What the old path drafts for this round, on copies of the buffers."""
    w2 = types.SimpleNamespace(_draft_sampler=types.SimpleNamespace(candidate_out=w._draft_sampler.candidate_out.clone()),
                               _selector_sample=None)
    d2 = _Draft(w2)
    d2.kv = draft.kv
    a = list(args)
    a[9] = a[9].clone()
    d2(*a)
    return a[9], w2._draft_sampler.candidate_out[: args[3]].clone()


def test_stub_worker_selftest_then_hits_bitwise(monkeypatch, caplog):
    w = _worker(monkeypatch)
    draft = _Draft(w)
    reqs = [_Req(2), _Req(4)]
    rnd = _Round(reqs, [40, 50], [64, 74], _di())
    # round N
    w._fwd_seq += 1
    nd = _end_of_round(w, draft, rnd, bonus=[11, 12], new_seq=[43, 58])
    st = w._draft_chain
    assert draft.calls == [True] and st.launched == 1 and st.pending is nd.formhp_chain_mark
    tok = st.pending
    assert tok.rows == dc.batch_rows(reqs) and tok.future_slots is rnd.batch.req_pool_indices and tok.prep is not None
    # round N+1: self-test (drafts again the old way, compares)
    rnd1 = _Round(reqs, [43, 58], [64, 74], nd)
    w._fwd_seq += 1
    args = _prep_round(w, rnd1, [11, 12], [43, 58])
    with caplog.at_level(logging.INFO):
        assert w._draft_chain_consume(draft, args) is True
    assert draft.calls == [True, False] and st.mode == "armed"
    assert "FORMHP-DRAFT-CHAIN self-test PASSED" in caplog.text
    # end of N+1 -> round N+2: a hit, no second draft, the old path's block bit for bit
    nd2 = _end_of_round(w, draft, rnd1, bonus=[13, 14], new_seq=[47, 60])
    chained = w._draft_block_tokens_buf[:2].clone()
    rnd2 = _Round(reqs, [47, 60], [72, 82], nd2)
    w._fwd_seq += 1
    args = _prep_round(w, rnd2, [13, 14], [47, 60])
    want_blk, want_cand = _old_block(w, draft, args)
    w._selector_sample = None
    assert w._draft_chain_consume(draft, args) is True
    assert draft.calls == [True, False, True]  # nothing drafted in round N+2 itself
    assert torch.equal(args[9], want_blk) and torch.equal(chained, want_blk)
    assert torch.equal(w._draft_sampler.candidate_out[:2], want_cand)
    assert w._selector_sample == ("sel", 2) and st.hit == 1


def test_stub_worker_drops_redraft_and_count(monkeypatch, caplog):
    # §16: the "short" skip below is the path WITHOUT length data (FLLIPER_FORMHP_DRAFT_LEN_DATA=0); with it (default on) a row shorter
    # than the draft window is drafted early and chained -- test_formhp_cxxrun_s16_1105 covers that side
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFT_LEN_DATA", "0")
    w = _worker(monkeypatch, every=4)
    w._draft_chain.mode = "armed"
    draft = _Draft(w)
    reqs = [_Req(2), _Req(4)]
    rnd = _Round(reqs, [40, 50], [64, 74], _di())
    w._fwd_seq += 1
    nd = _end_of_round(w, draft, rnd, bonus=[11, 12], new_seq=[43, 58])
    # a prefill forward of this worker in between: the draft-KV state moved -> drop, redraft with the moved state
    w._fwd_seq += 1
    draft.kv = 5
    w._fwd_seq += 1
    args = _prep_round(w, _Round(reqs, [43, 58], [64, 74], nd), [11, 12], [43, 58])
    want_blk, _ = _old_block(w, draft, args)
    assert w._draft_chain_consume(draft, args) is True
    assert draft.calls == [True, False] and torch.equal(args[9], want_blk)
    st = w._draft_chain
    assert st.drop["fwd"] == 1 and st.hit == 0
    # a filtered batch (the spec_info lost its mark) -> drop
    rnd2 = _Round(reqs, [43, 58], [64, 74], _di())
    nd = _end_of_round(w, draft, rnd2, bonus=[11, 12], new_seq=[45, 59])
    w._fwd_seq += 1
    nd.filter_batch(torch.tensor([0, 1]), new_indices_cpu=[0, 1])
    w._draft_chain_consume(draft, _prep_round(w, _Round(reqs, [45, 59], [64, 74], nd), [11, 12], [45, 59]))
    assert st.drop["mark"] == 1
    # nothing launched (a short row) -> no_chain; the periodic line at 4 decisions
    rnd3 = _Round(reqs, [10, 59], [64, 74], _di())
    nd = _end_of_round(w, draft, rnd3, bonus=[11, 12], new_seq=[12, 60])
    assert st.skip["short"] == 1 and nd.formhp_chain_mark is None
    w._fwd_seq += 1
    with caplog.at_level(logging.INFO):
        w._draft_chain_consume(draft, _prep_round(w, _Round(reqs, [12, 60], [64, 74], nd), [11, 12], [12, 60]))
        w._fwd_seq += 1
        w._draft_chain_consume(draft, _prep_round(w, _Round(reqs, [12, 60], [64, 74], _di()), [11, 12], [12, 60]))
    assert st.decisions == 4
    line = [r.getMessage() for r in caplog.records if "FORMHP-DRAFT-CHAIN stats" in r.getMessage()]
    assert line and "drop_by=batch:0,fwd:1,mark:1" in line[0] and "no_chain=2" in line[0] and "short:1" in line[0]


def test_stub_worker_kv_reserve_and_struct_skip(monkeypatch, caplog):
    w = _worker(monkeypatch)
    draft = _Draft(w)
    reqs = [_Req(2)]
    nd = _end_of_round(w, draft, _Round(reqs, [40], [55], _di(1)), bonus=[1], new_seq=[44])  # 55 < 40 + 16
    assert w._draft_chain.skip["kv_reserve"] == 1 and draft.calls == [] and nd.formhp_chain_mark is None
    monkeypatch.setattr(dw, "get_tp_group", lambda: types.SimpleNamespace(world_size=3))
    with caplog.at_level(logging.INFO):
        _end_of_round(w, draft, _Round(reqs, [40], [64], _di(1)), bonus=[1], new_seq=[44])
        _end_of_round(w, draft, _Round(reqs, [40], [64], _di(1)), bonus=[1], new_seq=[44])
    assert w._draft_chain.skip["struct"] == 2 and draft.calls == []
    assert sum("TP world > 1" in r.getMessage() for r in caplog.records) == 1  # logged once


def test_stub_worker_selftest_failed_and_error_keep_old_path(monkeypatch, caplog):
    w = _worker(monkeypatch)
    draft = _Draft(w)
    reqs = [_Req(2), _Req(4)]
    rnd = _Round(reqs, [40, 50], [64, 74], _di())
    w._fwd_seq += 1
    nd = _end_of_round(w, draft, rnd, bonus=[11, 12], new_seq=[43, 58])
    draft.kv = 1  # the old path sees a different draft state than the chain did (what the gates exist for)
    w._fwd_seq += 1
    with caplog.at_level(logging.INFO):
        w._draft_chain_consume(draft, _prep_round(w, _Round(reqs, [43, 58], [64, 74], nd), [11, 12], [43, 58]))
    assert w._draft_chain.mode == "off" and "self-test FAILED" in caplog.text
    assert w._draft_chain.pending is None
    # off: no launch, every consume drafts
    nd = _end_of_round(w, draft, rnd, bonus=[11, 12], new_seq=[43, 58])
    assert nd.formhp_chain_mark is None
    # an error inside the chained draft -> off, logged
    w2 = _worker(monkeypatch)

    def boom(*a, **k):
        raise RuntimeError("draft graph exploded")

    with caplog.at_level(logging.INFO):
        nd = _end_of_round(w2, boom, _Round(reqs, [40, 50], [64, 74], _di()), bonus=[11, 12], new_seq=[43, 58])
    assert w2._draft_chain.mode == "off" and nd.formhp_chain_mark is None and w2._draft_chain.skip["error"] == 1


def test_stub_worker_selftest_catches_a_wrong_verify_slot(monkeypatch, caplog):
    """The prep compare sees gate 1's failure mode: N+1's prepare wrote the block's slots only after the chain read them."""
    w = _worker(monkeypatch)
    draft = _Draft(w)
    reqs = [_Req(2), _Req(4)]
    w._fwd_seq += 1
    nd = _end_of_round(w, draft, _Round(reqs, [40, 50], [64, 74], _di()), bonus=[11, 12], new_seq=[43, 58])
    w.model_runner.req_to_token_pool.req_to_token[4, 60] = 5  # a slot (re)written after the chain read it
    w._fwd_seq += 1
    with caplog.at_level(logging.INFO):
        w._draft_chain_consume(draft, _prep_round(w, _Round(reqs, [43, 58], [64, 74], nd), [11, 12], [43, 58]))
    assert w._draft_chain.mode == "off" and "verify_slots differs in rows [1]" in caplog.text


def test_state_from_env(monkeypatch):
    monkeypatch.setenv(dc.ENV, "0")
    assert dc.DraftChainState.from_env() is None
    monkeypatch.setenv(dc.ENV, "1")
    monkeypatch.setenv(dc.EVERY_ENV, "16")
    st = dc.DraftChainState.from_env()
    assert st is not None and st.mode == "selftest" and st.every == 16
    monkeypatch.delenv(dc.EVERY_ENV)
    assert dc.DraftChainState.from_env().every == dc.DEFAULT_EVERY


# ---------------------------------------------------------------------------------------------------------------------------------
# formhp-dchain-cold-1101: draft-cold rows are not comparable (formb230p)
# ---------------------------------------------------------------------------------------------------------------------------------
def test_compare_skips_the_named_rows_of_the_block_and_the_lattice_only():
    blk = torch.arange(16).view(2, 8)
    cand = torch.arange(2 * 7 * 4).view(2, 7, 4)
    greedy = torch.tensor([True, True])
    snap = dc.snapshot(blk, greedy, cand)
    cand_bad = cand.clone()
    cand_bad[1, 2, 1] += 1                                   # the boot's picture: "candidate lattice differs in rows [1]"
    blk_bad = blk.clone()
    blk_bad[1, 4] += 1
    assert not dc.compare(snap, blk.clone(), cand_bad, prep_then=_prep(), prep_now=_prep())[0]
    ok, detail = dc.compare(snap, blk_bad, cand_bad, prep_then=_prep(), prep_now=_prep(), skip_rows=[1])
    assert ok and "draft-cold rows [1] not compared" in detail
    cand_bad0 = cand.clone()
    cand_bad0[0, 0, 0] += 1                                  # a WARM row that differs still fails
    ok, detail = dc.compare(snap, blk.clone(), cand_bad0, prep_then=_prep(), prep_now=_prep(), skip_rows=[1])
    assert not ok and "candidate lattice differs in rows [0]" in detail
    p2 = list(_prep())
    p2[2] = p2[2].clone()
    p2[2][1, 7] += 1                                         # the block prep is host-derived: compared for EVERY row, cold or not
    assert not dc.compare(snap, blk.clone(), cand.clone(), prep_then=_prep(), prep_now=tuple(p2), skip_rows=[1])[0]


def _cold_round(monkeypatch, cold_rows, noisy_rows):
    from flliper.srt.managers.phase_flip_draft_bootstrap import COLD_ARMED_ATTR

    w = _worker(monkeypatch)
    draft = _Draft(w)
    base_call = draft.__call__

    def noisy(*a, **k):
        r = base_call(*a, **k)
        if len(draft.calls) >= 2 and not draft.calls[-1]:    # the OLD-path redraft reads a cold row's moved window rows
            for i in noisy_rows:
                w._draft_sampler.candidate_out[i] += 1
        return r

    noisy.calls = draft.calls
    reqs = [_Req(2), _Req(4)]
    for i in cold_rows:
        setattr(reqs[i], COLD_ARMED_ATTR, True)
    w._fwd_seq += 1
    nd = _end_of_round(w, noisy, _Round(reqs, [40, 50], [64, 74], _di()), bonus=[11, 12], new_seq=[43, 58])
    w._fwd_seq += 1
    args = _prep_round(w, _Round(reqs, [43, 58], [64, 74], nd), [11, 12], [43, 58])
    return w, noisy, args


def test_a_mixed_round_compares_the_warm_row_and_names_the_cold_one(monkeypatch, caplog):
    w, draft, args = _cold_round(monkeypatch, cold_rows=[1], noisy_rows=[1])
    with caplog.at_level(logging.INFO):
        w._draft_chain_consume(draft, args)
    assert w._draft_chain.mode == "armed" and "self-test PASSED" in caplog.text and "draft-cold rows [1] not compared" in caplog.text


def test_a_warm_row_that_differs_still_fails_the_self_test(monkeypatch, caplog):
    w, draft, args = _cold_round(monkeypatch, cold_rows=[1], noisy_rows=[0])
    with caplog.at_level(logging.INFO):
        w._draft_chain_consume(draft, args)
    assert w._draft_chain.mode == "off" and "candidate lattice differs in rows [0]" in caplog.text


def test_cxxnopy_a_round_of_only_cold_rows_is_tested_on_the_block_prep_and_arms(monkeypatch, caplog):
    """formhp-cxxnopy-1105 (230cx chain_not_armed for the whole boot): a round of only draft-cold rows takes the test -- the block prep of
    every row compared, the lattice of the cold rows not comparable (acceptance only) -- and the chain is armed."""
    w, draft, args = _cold_round(monkeypatch, cold_rows=[0, 1], noisy_rows=[0, 1])
    st = w._draft_chain
    with caplog.at_level(logging.INFO):
        assert w._draft_chain_consume(draft, args) is True    # this round's block is the old path's
    assert st.mode == "armed" and "every row draft-cold" in caplog.text and "deferred" not in caplog.text
    assert draft.calls == [True, False]


def test_cxxnopy_only_cold_rows_with_a_wrong_block_prep_still_fail(monkeypatch, caplog):
    w, draft, args = _cold_round(monkeypatch, cold_rows=[0, 1], noisy_rows=[])
    args[4][1, 0] += 1  # the host-derived anchor of row 1 differs: compared for every row, cold or not
    with caplog.at_level(logging.INFO):
        w._draft_chain_consume(draft, args)
    assert w._draft_chain.mode == "off" and "block_ids differs" in caplog.text


def test_a_round_of_only_cold_rows_takes_no_test_and_waits_for_a_warm_one(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_CHAIN_COLD_ARM", "0")  # the old deferral, pinned under the switch
    w, draft, args = _cold_round(monkeypatch, cold_rows=[0, 1], noisy_rows=[0, 1])
    st = w._draft_chain
    with caplog.at_level(logging.INFO):
        assert w._draft_chain_consume(draft, args) is True    # the old path drafted this round
    assert st.mode == "selftest" and "self-test deferred" in caplog.text and "FAILED" not in caplog.text
    assert draft.calls == [True, False]                       # the chained draft, then the old-path draft: nothing compared
