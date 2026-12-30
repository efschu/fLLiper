"""FORMHP-PENALTY: repetition, frequency and presence penalty, min_new_tokens and logit_bias counted on the card, exactly as plain decoding counts them.

A request with a penalty ran in Python; that way counted one token a round, whatever the round had accepted. The rule here is SGLang's (PRs 52035 / 52054, Apache-2.0) and
Basalt's (penalty_rows, MIT): a row of a verify window counts the answer so far and the drafts in front of it. Real classes: the penalizers of the plain way, eagle_sample, the MTP's tail stage,
SamplingBatchInfo, the boot plan. Every docstring names the MUTANT that turns the test red."""
from __future__ import annotations

import dataclasses
import os
import shutil
import subprocess
import types
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")

from flliper import jit_kernel as jk  # noqa: E402
from flliper.jit_kernel import row_penalties as K  # noqa: E402
from flliper.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from flliper.srt.sampling import sampling_batch_info as SBI  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.srt.speculative import eagle_utils as eu  # noqa: E402
from flliper.srt.speculative import formhp_cxx_tail as ct  # noqa: E402
from flliper.srt.speculative import formhp_mtp_cxx_tail as mt  # noqa: E402
from flliper.srt.speculative import formhp_penalties as pen  # noqa: E402
from flliper.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
HERE = os.path.dirname(os.path.abspath(__file__))
V, W, EOS = 64, 4, 2
#: every kind alone, all together, none
KINDS = [{"repetition_penalty": 1.3}, {"frequency_penalty": 0.6}, {"presence_penalty": -0.8}, {"min_new_tokens": 9}, {"logit_bias": {"5": 4.0, "7": -3.0}},
         {"repetition_penalty": 0.8, "frequency_penalty": -0.3, "presence_penalty": 0.9, "min_new_tokens": 6, "logit_bias": {str(EOS): 2.5}}, {}]


def _req(seat, rid="r", prompt=(9, 8, 7), out=(), **sp):
    p = SamplingParams(max_new_tokens=64, **sp)
    p.logit_bias = p.logit_bias if p.logit_bias and any(p.logit_bias.values()) else None
    return types.SimpleNamespace(rid=f"{rid}{seat}", req_pool_idx=seat, sampling_params=p, output_ids=list(out), origin_input_ids=list(prompt), kv_committed_len=len(prompt), extend_batch_idx=1,
                                 eos_token_ids={EOS}, custom_logit_processor=None, return_logprob=False, return_hidden_states=False, grammar=None, spec_verify_ct=0,
                                 tokenizer=types.SimpleNamespace(additional_stop_token_ids=None, eos_token_id=EOS))


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "1")
    monkeypatch.setitem(pen._ACTIVE, "pool", None)
    return pen.install(12, V, "cpu")


class Batch(types.SimpleNamespace):
    """(The penalizers hold their batch by a weak reference.)"""


def _batch(reqs):
    """A decode batch with the sampling info the scheduler makes, as its forward gets it."""
    b = Batch(reqs=reqs, device="cpu", forward_mode=ForwardMode.DECODE, spec_algorithm=SpeculativeAlgorithm.EAGLE, seq_lens=torch.tensor([r.kv_committed_len for r in reqs]),
              req_pool_indices=torch.tensor([r.req_pool_idx for r in reqs]))
    args = types.SimpleNamespace(enable_deterministic_inference=False, enable_custom_logit_processor=False)
    with patch.object(SBI, "get_server_args", lambda: args), patch.object(SBI, "is_pin_memory_available", lambda _d: False):
        b.sched_info = SBI.SamplingBatchInfo.from_schedule_batch(b, V)
    b.sampling_info = b.sched_info.copy_for_forward(dense_penalties=not pen.counts(b))
    return b


# ------------------------------------------------------------------------------------------------- the reference: plain decoding, one token a step, with the penalizers of the plain way
def _table(seed):
    """A model as a table: the logits behind every token."""
    return torch.randn(V, V, generator=torch.Generator().manual_seed(seed)) * 4.0


def _plain(sp, table, first, steps):
    """The answer of a request that decodes one token a step: BatchedPenalizerOrchestrator, fed the token before every step, then the bias."""
    from flliper.srt.sampling import penaltylib as pl

    b = Batch(reqs=[_req(0, **sp)], device="cpu")
    orch = pl.BatchedPenalizerOrchestrator(vocab_size=V, batch=b, penalizers={pl.BatchedFrequencyPenalizer, pl.BatchedMinNewTokensPenalizer, pl.BatchedPresencePenalizer, pl.BatchedRepetitionPenalizer})
    out = [first]
    while len(out) < steps:
        lg = table[out[-1]][None].clone()
        orch.cumulate_output_tokens(torch.tensor([out[-1]]))
        add = torch.zeros_like(lg)
        orch.accumulate_additive_penalties(add)
        lg.add_(add)
        rep = orch.accumulate_scaling_penalties()
        if rep is not None:
            lg = torch.where(lg < 0, lg * rep, lg / rep)
        for t, v in (b.reqs[0].sampling_params.logit_bias or {}).items():
            lg[0, int(t)] += v
        out.append(int(lg.argmax()))
    return out


def _spec_round(batch, tables, anchors, drafts):
    """One verify round through the real eagle_sample: logits of every row from the table, the window = anchor + drafts."""
    n = len(batch.reqs)
    window = torch.tensor([[a, *d] for a, d in zip(anchors, drafts)])
    lg = torch.stack([tables[b][window[b]] for b in range(n)]).reshape(n * W, V).clone()
    chain = lambda f: torch.tensor([[f(j) for j in range(W)]] * n)  # noqa: E731
    vi = types.SimpleNamespace(draft_token=window.reshape(-1), draft_token_num=W, max_tree_depth=W, tree_topk=1, grammar=None, retrieve_index=torch.arange(n * W).reshape(n, W),
                               retrieve_next_token=chain(lambda j: int(j + 1) if j + 1 < W else -1), retrieve_next_sibling=chain(lambda j: -1))
    for b in range(n):       # the tree's tables hold the draft token of the next node
        vi.retrieve_next_token[b, :-1] = window[b, 1:]
        vi.retrieve_next_token[b, -1] = -1
    pen.begin_round(batch, vi.draft_token)
    taken, decided = [], []

    def accept(predicts, accept_index, accept_token_num, candidates, target_predict, **_k):
        """verify_tree_greedy_func for a chain, on the host."""
        for b in range(n):
            k = 0
            while k < W - 1 and int(candidates[b, k + 1]) == int(target_predict[b, k]):
                k += 1
            accept_token_num[b] = k
            accept_index[b, : k + 1] = torch.arange(b * W, b * W + k + 1, dtype=torch.int32)
            predicts[b * W: b * W + k + 1] = target_predict[b, : k + 1].to(torch.int32)
        return predicts, accept_index, accept_token_num

    batch.sampling_info.is_all_greedy = True
    tp = types.SimpleNamespace(world_size=1)
    with patch.object(eu, "verify_tree_greedy_func", accept), patch("flliper.srt.distributed.get_tp_group", lambda: tp), patch("flliper.srt.layers.dp_attention.is_dp_attention_enabled", lambda: False), \
            patch("flliper.srt.runtime_context.get_server_args", lambda: types.SimpleNamespace(speculative_use_rejection_sampling=False, determinism_logits_dump_dir=None)):
        predict, accept_lens, _ = eu.eagle_sample(vi, batch, types.SimpleNamespace(next_token_logits=lg), None)
    for b in range(n):
        k = int(accept_lens[b])
        taken.append(k)
        decided.append([int(t) for t in predict[b * W: b * W + k]])
    return taken, decided


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_speculative_answer_is_the_plain_one_whatever_is_drafted(pool, seed):
    """Seven requests with other penalties in one batch, drafts that are right, half right, wrong: the answer of each is token for token the one of a request that decodes alone, one token a step. MUTANT: a
    row does not count the drafts in front of it; the accept counts one token a round; a request's first token is not counted; the bias is applied in front of the penalties."""
    g = torch.Generator().manual_seed(seed)
    reqs = [_req(s, **sp) for s, sp in zip((3, 0, 5, 1, 4, 2, 6), KINDS)]
    tables = [_table(100 * seed + s) for s in range(7)]
    want = [_plain(sp, tables[i], first=int(torch.randint(3, V, (), generator=g)), steps=60) for i, sp in enumerate(KINDS)]
    got = [[w[0]] for w in want]
    batch, deep = _batch(reqs), 0
    while min(len(x) for x in got) < 45:
        drafts = []
        for b in range(7):
            d = [(want[b] + [0] * 8)[len(got[b]) + j] if len(got[b]) + j < 60 else 0 for j in range(W - 1)]
            cut = int(torch.randint(0, W + 1, (), generator=g))
            drafts.append([t if j < cut else int(torch.randint(0, V, (), generator=g)) for j, t in enumerate(d)])
        for r, x in zip(reqs, got):
            r.output_ids = x[:-1]                     # what the host knows lags behind the card
        taken, decided = _spec_round(batch, tables, [x[-1] for x in got], drafts)
        deep += sum(t == W for t in taken)
        for x, d in zip(got, decided):
            x.extend(d)
        batch.sampling_info = batch.sched_info.copy_for_forward(dense_penalties=not pen.counts(batch))
    assert deep > 10
    for x, w in zip(got, want):
        assert x[:45] == w[:45]


@pytest.mark.parametrize("sp", KINDS, ids=["repetition", "frequency", "presence", "min_new_tokens", "bias", "all", "none"])
@pytest.mark.parametrize("pauses", [(7,), (4, 5, 20)])
def test_an_answer_that_was_retracted_goes_on_as_if_nothing_had_been(pool, sp, pauses):
    """Its request leaves the card in the middle, and its prompt is read again with all it has said: that pass draws a token with the host's penalties (sampling/penaltylib/counted), the rounds behind it with the
    card's. MUTANT: the pass counts the last token of every round alone; the seat is taken for written; the token the pass drew is not counted."""
    table, g = _table(41), torch.Generator().manual_seed(5)
    want, r, pauses = _plain(sp, table, first=9, steps=60), _req(3, **sp), list(pauses)
    r.retraction_count, got, batch = 0, [9], _batch([r])
    while len(got) < 40:
        if pauses and len(got) >= pauses[0]:
            pauses.pop(0)
            r.output_ids, r.kv_committed_len, r.retraction_count, r.extend_batch_idx = list(got), len(r.origin_input_ids) + len(got), r.retraction_count + 1, 0
            batch.forward_mode = ForwardMode.EXTEND
            args = types.SimpleNamespace(enable_deterministic_inference=False, enable_custom_logit_processor=False)
            with patch.object(SBI, "get_server_args", lambda: args), patch.object(SBI, "is_pin_memory_available", lambda _d: False):
                batch.sched_info = SBI.SamplingBatchInfo.from_schedule_batch(batch, V)
            si, lg = batch.sched_info.copy_for_forward(dense_penalties=not pen.counts(batch)), table[got[-1]][None].clone()
            lg += 0 if si.acc_additive_penalties is None else si.acc_additive_penalties
            if si.acc_scaling_penalties is not None:
                lg = torch.where(lg < 0, lg * si.acc_scaling_penalties, lg / si.acc_scaling_penalties)
            got.append(int((lg + (0 if si.logit_bias is None else si.logit_bias)).argmax()))
            batch.forward_mode = ForwardMode.DECODE
        batch.sampling_info = batch.sched_info.copy_for_forward(dense_penalties=not pen.counts(batch))
        d, cut = (want + [0] * 8)[len(got): len(got) + W - 1], int(torch.randint(0, W + 1, (), generator=g))
        _taken, decided = _spec_round(batch, [table], [got[-1]], [[t if j < cut else int(torch.randint(0, V, (), generator=g)) for j, t in enumerate(d)]])
        got.extend(decided[0])
    assert not pauses and got[:40] == want[:40]


@pytest.mark.parametrize("own", [False, True], ids=["whole head", "a list of its own"])
def test_a_drafter_that_knows_the_model_and_the_penalties_is_never_refused(pool, monkeypatch, own):
    """The model drafts for itself through the worker's own chain (EagleDraftWorker.draft_forward) and its pick behind the accept: with the penalties in both, every draft of every round is the target's next
    token -- without them most rounds stop early. MUTANT: the chain does not count its own drafts; the head's column passes for the token; the first draft does not know the penalties."""
    from flliper.srt.speculative import eagle_worker_v2 as ew

    g = torch.Generator().manual_seed(4)
    reqs = [_req(s, **sp) for s, sp in zip((3, 0, 5, 1, 4, 2, 6), KINDS)]
    tables = [_table(900 + s) for s in range(7)]
    want = [_plain(sp, tables[i], first=int(torch.randint(3, V, (), generator=g)), steps=60) for i, sp in enumerate(KINDS)]
    ids = torch.randperm(V, generator=g) if own else None                                     # the head's columns in another order than the vocabulary

    def head(rows):
        return rows if ids is None else rows[:, ids]

    class Runner:
        model_config = types.SimpleNamespace(hf_config=types.SimpleNamespace(architectures=["-"]))
        canary_manager = None

        def forward(self, fb):
            return types.SimpleNamespace(logits_output=types.SimpleNamespace(next_token_logits=head(torch.stack([tables[b][int(t)] for b, t in enumerate(fb.input_ids)]).clone()), hidden_states=None))

    w = ew.EagleDraftWorker.__new__(ew.EagleDraftWorker)
    for k, v in dict(hot_token_id=ids, topk=1, speculative_num_steps=W - 1, server_args=types.SimpleNamespace(speculative_use_rejection_sampling=False), index_share_for_mtp_iteration=False, draft_runner=Runner(),
                     draft_attn_backend=types.SimpleNamespace(attn_backends=[None] * W), survival_probe=None, mtp_rule=None, _spec_solo_active=True, _topk1_parents_prealloc=torch.zeros(8, W), _topk1_score_indices_prealloc=torch.zeros(8, W),
                     speculative_num_draft_tokens=W).items():
        monkeypatch.setattr(ew.EagleDraftWorker, k, v, raising=False)
    monkeypatch.setattr(ew, "_broadcast_draft_picks", lambda *a, **k: None)
    refused = {}
    for knows in (True, False):
        for s in range(12):
            pool.owner[s] = None
        got, stops = [[x[0]] for x in want], 0
        batch = _batch(reqs)
        first = None
        while min(len(x) for x in got) < 40:
            anchors = torch.tensor([x[-1] for x in got])
            rp = pen.begin_round(batch, anchors)
            if first is None:                                                                 # (the prompt pass's draft: whatever it is)
                first = torch.tensor([[want[b][len(got[b])]] for b in range(7)]) if ids is None else torch.stack([(ids == want[b][len(got[b])]).nonzero()[0] for b in range(7)])
            fb = types.SimpleNamespace(spec_info=types.SimpleNamespace(topk_p=torch.ones(7, 1), topk_index=first, hidden_states=torch.zeros(7, 1)), out_cache_loc=torch.zeros(7 * (W - 1), dtype=torch.int64), batch_size=7,
                                       sampling_info=None, req_pool_indices=batch.req_pool_indices, positions=torch.zeros(7), draft_penalties=rp if knows else None)
            drafts = w.draft_forward(fb)[2]
            taken, decided = _spec_round(batch, tables, anchors.tolist(), drafts[:, : W - 1].tolist())
            stops += sum(t < W for t in taken)
            for x, d in zip(got, decided):
                x.extend(d)
            row = head(torch.stack([tables[b][got[b][-1]] for b in range(7)]).clone())
            first = (batch.sampling_info.penalties.propose(row, None, batch.req_pool_indices, ids) if knows else row).argmax(-1, keepdim=True)
        refused[knows] = stops
        for x, y in zip(got, want):
            assert x[:40] == y[:40]                                                           # the answer is the same whatever the drafter knows
    assert refused[True] == 0 and refused[False] >= 5, refused


def test_the_dflash_draft_gives_the_plain_answer_too(pool):
    """The same with the DFlash's own accept (eight rows, -1 behind what was taken): the penalties in front of it, the count behind it. MUTANT: the tokens behind the accepted ones are counted."""
    from flliper.srt.speculative.dflash_utils import compute_dflash_correct_drafts_and_bonus
    from flliper.srt.speculative.dflash_worker_v2 import _commit_accept

    B8, g = 8, torch.Generator().manual_seed(8)
    reqs = [_req(s, **sp) for s, sp in zip((3, 0, 5, 1, 4, 2, 6), KINDS)]
    tables = [_table(700 + s) for s in range(7)]
    want = [_plain(sp, tables[i], first=3 + i, steps=80) for i, sp in enumerate(KINDS)]
    got = [[w[0]] for w in want]
    batch = _batch(reqs)
    while min(len(x) for x in got) < 50:
        block = torch.tensor([[x[-1]] + [(w + [0] * 9)[len(x) + j] if len(x) + j < 80 and j < int(torch.randint(0, 9, (), generator=g)) else int(torch.randint(0, V, (), generator=g)) for j in range(B8 - 1)]
                              for x, w in zip(got, want)])
        rp = pen.begin_round(batch, block)
        lg = torch.stack([tables[b][block[b]] for b in range(7)]).reshape(7 * B8, V).clone()
        rp.apply(lg, block, batch.req_pool_indices)
        accept, bonus = compute_dflash_correct_drafts_and_bonus(candidates=block, target_predict=lg.argmax(-1).view(7, B8))
        out, commit = _commit_accept(block, accept, bonus)
        rp.commit(out, commit, batch.req_pool_indices)
        for x, o, k in zip(got, out.tolist(), commit.tolist()):
            x.extend(o[:k])
    for x, w in zip(got, want):
        assert x[:50] == w[:50]


def test_the_dflash_round_asks_applies_and_counts_in_that_order():
    """The worker's own round (too much of a server to run here): the seats before anything reads the logits, the penalties in the tail before its accept, the count behind it, a greedy round with penalties
    takes no short way around the logits. MUTANT: the penalties are applied outside the tail: a recorded round would replay without them."""
    import inspect

    from flliper.srt.speculative import dflash_worker_v2 as dw

    src = inspect.getsource(dw)
    assert src.count("_penalties_mod.begin_round(") == src.count("_pen.apply(") == src.count("_pen.commit(") == 1
    src = src[src.index("_pen = _penalties_mod.begin_round(batch, draft_tokens)"):]
    at = [src.index(x) for x in ("_pen = _penalties_mod.begin_round(batch, draft_tokens)", "vocab_target_predict = None\n        _vlp", "def _round_tail(prefix_lens", "_pen.apply(logits_output.next_token_logits, draft_tokens",
                                 "accept_len, bonus = self._selector_sampling_accept(", "_ak.after_accept(out_tokens)", "_pen.commit(out_tokens, commit_lens", "new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype)\n                self._update")]
    assert at == sorted(at)
    si = types.SimpleNamespace(is_all_greedy=True, penalties=None)
    assert dw._verify_plain_greedy(si) and dw._verify_adjust_noop(si)
    si.penalties = object()
    assert not dw._verify_plain_greedy(si) and dw._verify_adjust_noop(si)          # a whole-round run is fine: the tail holds them


def test_the_hosts_way_of_before_is_not_the_plain_answer(pool, monkeypatch):
    """The reference bites: with the switch off the same rounds count one token a round and one penalty for the whole window -- a frequency penalty comes out weaker. (No mutant: the reason for all this.)"""
    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "0")
    sp, table = {"frequency_penalty": 1.5}, _table(5)
    want = _plain(sp, table, 9, 60)
    r = _req(0, **sp)
    b = _batch([r])
    assert not pen.counts(b)
    got = [9]
    while len(got) < 40:
        b.sched_info.penalizer_orchestrator.cumulate_output_tokens(torch.tensor([got[-1]]))
        b.sampling_info = b.sched_info.copy_for_forward(dense_penalties=not pen.counts(b))
        assert b.sampling_info.acc_additive_penalties is not None
        _t, d = _spec_round(b, [table], [got[-1]], [(want + [0] * 8)[len(got): len(got) + 3]])
        got.extend(d[0])
    assert got[:40] != want[:40]


# ------------------------------------------------------------------------------------------------------------------------------------ the seats
def test_a_seat_is_written_when_its_request_is_new_and_only_then(pool):
    """A new request in a used seat starts from its own first token; one that comes back behind another prompt pass counts everything it had said. MUTANT: the seat keeps what the request before it left;
    the request that came back is taken for the one that sat there; every round writes every seat."""
    a = _req(3, frequency_penalty=0.5, logit_bias={"5": 1.0})
    b = _batch([a])
    pen.begin_round(b, torch.tensor([11, 1, 1, 1]))
    assert pool.counts[3].nonzero().reshape(-1).tolist() == [11] and int(pool.lens[3]) == 1 and float(pool.bias[3, 5]) == 1.0
    b.sampling_info.penalties.commit(torch.tensor([20, 20, 21, 0], dtype=torch.int32), torch.tensor([3], dtype=torch.int32), b.req_pool_indices)
    assert (int(pool.counts[3, 20]), int(pool.counts[3, 21]), int(pool.counts[3, 0]), int(pool.lens[3])) == (2, 1, 0, 4)
    pen.begin_round(b, torch.tensor([21, 1, 1, 1]))
    assert pool.entered == 1 and int(pool.lens[3]) == 4
    a.output_ids, a.kv_committed_len, a.retraction_count = [11, 20, 20, 21], len(a.origin_input_ids) + 4, 1       # retracted (its count of prompt passes begins anew), read back in: the pass drew 30
    pen.begin_round(b, torch.tensor([30, 1, 1, 1]))
    assert {t: int(pool.counts[3, t]) for t in (11, 20, 21, 30)} == {11: 1, 20: 2, 21: 1, 30: 1} and int(pool.lens[3]) == 5
    c = _req(3, rid="other", presence_penalty=0.5)
    pen.begin_round(_batch([c]), torch.tensor([40, 1, 1, 1]))
    assert pool.counts[3].nonzero().reshape(-1).tolist() == [40] and float(pool.frequency[3]) == 0.0 and float(pool.bias[3].abs().sum()) == 0.0 and pool.biased.tolist() == [0] * 12
    # the pass's own token may be known to the host already: it is still counted once
    d = _req(4, presence_penalty=0.5, out=[33])
    pen.begin_round(_batch([d]), torch.tensor([33, 1, 1, 1]))
    assert int(pool.counts[4, 33]) == 1 and int(pool.lens[4]) == 1


def test_nothing_happens_for_a_batch_without_a_penalty(pool):
    """Neutral values are none, a least length that is reached is none: no seat is written, no kernel starts, the round keeps its key. MUTANT: a reached min_new_tokens still counts; the penalties hang on
    every batch."""
    r = [_req(0), _req(1, repetition_penalty=1.0, frequency_penalty=0.0, min_new_tokens=3, out=[4, 5, 6]), _req(2, logit_bias={"4": 0.0})]
    b = _batch(r)
    assert pen.begin_round(b, torch.zeros(12, dtype=torch.int64)) is None and b.sampling_info.penalties is None and pool.entered == 0
    assert b.sampling_info.logit_bias is None and b.sampling_info.acc_additive_penalties is None
    r[1].output_ids = [4, 5]
    rp = pen.begin_round(b, torch.zeros(12, dtype=torch.int64))
    assert rp.names() == "min_new_tokens" and pool.entered == 3


def test_more_stop_tokens_than_the_table_is_wide(pool):
    """MUTANT: the table is not made wider: the tokens behind its edge may end the answer."""
    r = _req(1, min_new_tokens=5, stop_token_ids=list(range(10, 60)))
    b = _batch([r])
    rp = pen.begin_round(b, torch.tensor([3, 3, 3, 3]))
    lg = torch.ones(4, V)
    rp.apply(lg, torch.tensor([3, 3, 3, 3]), b.req_pool_indices)
    assert torch.isinf(lg).sum(1).tolist() == [51] * 4


# ----------------------------------------------------------------------------------------------------------------------------------- the kernel
@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    if shutil.which("g++") is None:
        pytest.skip("no g++")
    exe = str(tmp_path_factory.mktemp("rowpen") / "sim")
    subprocess.run(["g++", "-std=c++20", "-O2", "-fno-strict-aliasing", "-w", "-I", os.path.join(os.path.dirname(os.path.abspath(jk.__file__)), "csrc", "sampling"), "-o", exe,
                    os.path.join(HERE, "cuda_block_sim", "row_penalties_sim.cpp")], check=True, timeout=300)
    return exe


def _raw(t):
    return t.contiguous().view(torch.uint8).numpy().tobytes() if t.dtype == torch.bfloat16 else t.contiguous().numpy().tobytes()


@pytest.mark.parametrize("bf16", [False, True], ids=["fp32", "bf16"])
@pytest.mark.parametrize("n,rows,vocab,biased", [(1, 4, 2048, 0), (1, 4, 2048, 1), (7, 4, 1056, 0), (7, 4, 1056, 3), (3, 8, 1024, 1), (2, 1, 520, 2)])
def test_the_kernels_do_what_the_rule_says(sim, tmp_path, n, rows, vocab, biased, bf16):
    """Both kernels thread by thread on the host against apply_plain and a count by hand; every array ends at a guard page. MUTANT: the kernel counts the window's token 0 once more, or not the last one; a
    stop token stays blocked one row too long; repeated accepted tokens count once; a request without a penalty is touched; a bias is added that the seat does not have; a drafter's row does not count the drafts
    in front of it, or takes a column for its token. ``biased``: every so many seats."""
    g = torch.Generator().manual_seed(31 * n + rows + vocab)
    seats = 9
    p = pen.Pool(seats, vocab, "cpu")
    hist = torch.randint(0, vocab, (seats, 200), generator=g)
    for s in range(seats):
        p.counts[s] = torch.bincount(hist[s], minlength=vocab)
    p.lens.fill_(200)
    at = torch.randperm(seats, generator=g)[:n]
    for i, s in enumerate(at.tolist()):
        fr, pr, re, le = ((0.4, 0.0, 1.0, 0), (0.0, -0.7, 1.4, 201 + rows // 2), (0.0, 0.0, 1.0, 0), (-0.2, 0.3, 0.7, 500), (0.0, 0.0, 1.0, 202), (0.9, 0.9, 1.1, 0), (0.0, 0.0, 1.05, 200))[i]
        p.frequency[s], p.presence[s], p.repetition[s], p.least[s] = fr, pr, re, le
        p.stops[s, :3] = torch.tensor([int(hist[s, 3]), 1, vocab - 1])
        p.bias[s, hist[s, 9]], p.bias[s, 2] = 3.5, -1.25                                # what stands in the row of a seat without a bias is not read
        p.biased[s] = int(biased > 0 and i % biased == 0)
    window = torch.randint(0, vocab, (n, rows), generator=g)
    if rows > 2:
        window[:, 1], window[:, rows - 1] = window[:, 2], window[:, 2]
    dtype = torch.bfloat16 if bf16 else torch.float32
    ld = vocab + 16
    lg = (torch.randn(n * rows, ld, generator=g) * 5).to(dtype)
    want = lg[:, :vocab].clone()
    pen.apply_plain(want, window, at, p)
    tokens = torch.randint(0, vocab, (n, rows), generator=g)
    tokens[:, -1] = tokens[:, 0]
    taken = torch.randint(1, rows + 1, (n,), generator=g)
    taken[0] = rows
    small = window.dtype if n % 2 else torch.int32
    # a drafter's rows on the same seats: a list of columns, most of them not scored, up to three drafts since the last accept -- or the whole vocabulary
    k = min(rows, 4) - 1
    cols = vocab if n == 2 else 3 * vocab // 4 + 1
    front = list(dict.fromkeys([1, 2, int(hist[int(at[0]), 9]), vocab - 1]))                # stop tokens, one with a bias
    ids = torch.tensor(front + [t for t in torch.randperm(vocab, generator=g).tolist() if t not in front])[:cols] if cols < vocab else torch.arange(vocab)
    own = torch.where(torch.rand(n, cols, generator=g) < (0.1 if n > 1 else 1.0), torch.randn(n, cols, generator=g) * 5, float("-inf")).to(dtype)
    own[:, :4] = torch.randn(n, 4, generator=g).to(dtype)
    drafts = ids[torch.randint(0, cols, (n, max(k, 1)), generator=g)]
    if k > 1:
        drafts[:, 1] = drafts[:, 0]
    own_ld = cols + 5
    own_mem = torch.zeros(n, own_ld, dtype=dtype)
    own_mem[:, :cols] = own
    own_want = own.clone()
    pen.draft_plain(own_want, None if cols == vocab else ids, drafts if k else None, at, p)
    meta = torch.tensor([n, rows, vocab, ld, int(bf16), p.stops.shape[1], int(small == torch.int64), k, cols, own_ld])
    for name, t in dict(meta=meta, logits=lg, window=window.to(small), seats=at, counts=p.counts, lens=p.lens, frequency=p.frequency, presence=p.presence, repetition=p.repetition, least=p.least,
                        stops=p.stops, bias=p.bias, biased=p.biased, ids=ids.to(small), drafts=drafts, draft_logits=own_mem, tokens=tokens.to(small), taken=taken.to(torch.int32)).items():
        (tmp_path / name).write_bytes(_raw(t))
    r = subprocess.run([sim, str(tmp_path)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    got = torch.frombuffer(bytearray((tmp_path / "logits_out").read_bytes()), dtype=dtype).reshape(n * rows, ld)
    assert torch.equal(got[:, vocab:], lg[:, vocab:])                                    # nothing behind the vocabulary is written
    g_, w_ = got[:, :vocab].float(), want.float()
    assert torch.equal(torch.isinf(g_), torch.isinf(w_)) and bool(torch.isinf(w_).any()) == bool((p.least[at] > 200).any())
    fin = ~torch.isinf(w_)
    assert float(((g_ - w_).abs() / w_.abs().clamp_min(1.0))[fin].max()) <= (1e-6 if not bf16 else 2.0 ** -8)
    own_got = torch.frombuffer(bytearray((tmp_path / "draft_out").read_bytes()), dtype=dtype).reshape(n, own_ld)
    assert not own_got[:, cols:].any() and torch.equal(torch.isinf(own_got[:, :cols]), torch.isinf(own_want)) and torch.equal(own_got[:, :cols].argmax(-1), own_want.argmax(-1))
    fin = ~torch.isinf(own_want)
    assert float(((own_got[:, :cols].float() - own_want.float()).abs() / own_want.float().abs().clamp_min(1.0))[fin].max()) <= (1e-6 if not bf16 else 2.0 ** -8)
    c = p.counts.clone()
    for i, s in enumerate(at.tolist()):
        for j in range(int(taken[i])):
            c[s, tokens[i, j]] += 1
        p.lens[s] += taken[i]
    assert torch.equal(torch.frombuffer(bytearray((tmp_path / "counts_out").read_bytes()), dtype=torch.int32).reshape(seats, vocab), c)
    assert torch.equal(torch.frombuffer(bytearray((tmp_path / "lens_out").read_bytes()), dtype=torch.int32), p.lens)


# ----------------------------------------------------------------------------------------------------------------------------- the recorded round
def _ctx(batch, draft_token):
    n = len(batch.reqs)
    batch.has_grammar = batch.return_logprob = batch.return_hidden_states = False
    batch.mamba_track_indices = None
    lo = types.SimpleNamespace(next_token_logits=torch.zeros(W * n, V), hidden_states=torch.zeros(W * n, 8))
    vi = types.SimpleNamespace(draft_token_num=W, draft_token=draft_token, grammar=None)
    return mt.MtpRoundCtx.of(batch, types.SimpleNamespace(verify_input=vi, bs=n, logits_output=lo, vocab_mask=None, wl_worker=False, can_run_cuda_graph=True), None, 0.0)


@pytest.fixture
def tail(monkeypatch):
    ct.reset_defect_for_tests()
    t = mt.MtpCxxTail(types.SimpleNamespace(speculative_num_draft_tokens=W, speculative_num_steps=W - 1, topk=1))
    t._static_why = ""
    monkeypatch.setattr(t, "_grammar_gate", lambda *a: "")
    return t


def test_a_round_with_penalties_has_a_key_of_its_own_and_a_round_without_keeps_its(pool, tail, monkeypatch):
    """MUTANT: the penalty is no part of the key: a recording without the kernel serves the round. The round without any reads the key it had before this change, letter for letter."""
    monkeypatch.setattr(pen.RoundPenalties, "unfit", lambda self, lg, w: "")
    tok = torch.arange(8)
    keys = []
    for sp in ({}, {"presence_penalty": 0.5}, {"logit_bias": {"4": 1.0}}):
        b = _batch([_req(0), _req(1, **sp)])
        b.sampling_info.is_all_greedy = True
        pen.begin_round(b, tok)
        keys.append(tail._key(_ctx(b, tok))[0])
    assert keys[0] == (2, False, 0, False, None, "mtp/w4") and [k[5] for k in keys] == ["mtp/w4", "mtp/w4/pen", "mtp/w4/pen"]
    assert ct._key_str(keys[1]).startswith("mtp/w4/pen/bs2/")


def test_what_the_card_cannot_take_goes_to_python_by_name(pool, tail, monkeypatch):
    """The host's own count (the switch off) is refused as before; so is a shape the kernels do not take, by name. MUTANT: the dense tables of the host pass for recordable."""
    tok = torch.arange(4)
    b = _batch([_req(0, presence_penalty=0.5)])
    pen.begin_round(b, tok)
    b.sampling_info.is_all_greedy = True
    assert tail._key(_ctx(b, tok)) == (None, "penalty_device")                # no card here
    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "0")
    b = _batch([_req(0, presence_penalty=0.5)])
    b.sampling_info.is_all_greedy = True
    assert pen.begin_round(b, tok) is None and b.sampling_info.acc_additive_penalties is not None
    assert tail._key(_ctx(b, tok)) == (None, "penalty")


def test_the_recordings_check_puts_the_counts_back_and_compares_them(pool, tail, monkeypatch):
    """The engine runs the round a second time: what the first run counted has to be gone, and what the second counts is compared. The recording holds the tables' addresses. MUTANT: the counts are left out of
    the state that is put back, or of the comparison, or of the addresses."""
    monkeypatch.setattr(tail, "_sync", lambda: None)
    monkeypatch.setattr(tail, "_kv_views", lambda rows: [torch.zeros(1)])
    monkeypatch.setattr(tail, "_hybrid", lambda: False)
    tok = torch.arange(8)
    b = _batch([_req(5, presence_penalty=0.5), _req(2)])
    pen.begin_round(b, tok)
    c = _ctx(b, tok)
    ndi = types.SimpleNamespace(bonus_tokens=torch.zeros(2), topk_index=torch.zeros(2), topk_p=torch.zeros(2), hidden_states=torch.zeros(2, 8))
    outs = (torch.zeros(8, dtype=torch.int32), torch.ones(2, dtype=torch.int32), torch.ones(2), ndi)
    assert [v.data_ptr() for v in tail._penalty_views(c)] == [t.data_ptr() for s in (5, 2) for t in (pool.counts[s], pool.lens[s: s + 1])]
    monkeypatch.setattr(tail, "_shadow_state_views", lambda c: [torch.zeros(1)])
    monkeypatch.setattr(tail, "_statics_for", lambda e, c: [])
    monkeypatch.setattr(ct, "_sync", lambda: None)
    put = []
    monkeypatch.setattr(ct, "host_take", lambda views: put.append([v.data_ptr() for v in views]) or [v.clone() for v in views])
    monkeypatch.setattr(tail, "_probe_rows", lambda c, g: ([], [], []))        # nothing to compare: the check ends behind the Python run, which is all this asks
    e = ct.Entry((2, False, 0, False, None, "mtp/w4/pen"))
    tail._selftest(e, c, lambda *a: types.SimpleNamespace(next_token_ids=outs[0], accept_lens=outs[1], new_seq_lens=outs[2], next_draft_input=ndi))
    assert put and pool.counts[5].data_ptr() in put[0] and pool.lens[2: 3].data_ptr() in put[0], (put, e.dead)
    before = tail._probe(c, outs, [0], [])
    b.sampling_info.penalties.commit(torch.tensor([9] * 8, dtype=torch.int32), torch.tensor([1, 2], dtype=torch.int32), b.req_pool_indices)
    assert "state checksum differs in 4 of 5 tensors" in tail._diff(before, tail._probe(c, outs, [0], []))
    try:
        fp = tail._fingerprint(c)
    except Exception as exc:  # noqa: BLE001 -- the stand-in worker ends somewhere behind the penalties
        pytest.fail(f"fingerprint: {exc}")
    assert {t.data_ptr() for _n, t in pool.tables()} <= set(fp)


def _dflash(monkeypatch):
    """The DFlash's tail stage on a worker that names only what its key, its address check and its probe read."""
    from flliper.srt.speculative import dflash_worker_v2 as dw

    monkeypatch.setattr(dw, "_rt_mamba_interval", lambda b: 256)
    monkeypatch.setattr(ct, "_hybrid_linear", lambda b: None)
    table = types.SimpleNamespace(req_to_token=torch.zeros(4))
    w = types.SimpleNamespace(_draft_block_tokens_buf=torch.zeros(8, 8), _accept_tail_mode=True, _draft_chain=types.SimpleNamespace(mode="armed"), _solo_pool_mapper=types.SimpleNamespace(sync_free=True), model_runner=types.SimpleNamespace(req_to_token_pool=table),
                              draft_model_runner=types.SimpleNamespace(req_to_token_pool=table), target_worker=types.SimpleNamespace(model_runner=types.SimpleNamespace(attn_backend=None)))
    t = ct.CxxTail(w)
    monkeypatch.setattr(t, "_ctx_hidden_attr", lambda: "hidden_states")
    return t


def test_the_dflash_stage_has_the_same_key_the_same_state_and_the_same_addresses(pool, monkeypatch):
    """MUTANT: the round with a penalty takes the plain recording; the address check does not know the tables (a table made wider would be read where it was); the check behind the engine's run does not
    compare the counts."""
    monkeypatch.setattr(pen.RoundPenalties, "unfit", lambda self, lg, w: "")
    t, keys, fps = _dflash(monkeypatch), [], []
    for sp in ({}, {"frequency_penalty": 0.5}):
        b = _batch([_req(0), _req(1, **sp)])
        b.has_grammar = b.return_logprob = b.return_hidden_states = False
        b.mamba_track_indices, b.sampling_info.is_all_greedy = torch.zeros(2), True
        tok = torch.arange(16).view(2, 8)
        pen.begin_round(b, tok)
        c = ct.RoundCtx(batch=b, bs=2, prefix_lens=None, seq_lens_pre_verify=None, on_publish=None, draft_input=None, logits_output=types.SimpleNamespace(next_token_logits=torch.zeros(16, V), hidden_states=None),
                        sampling_info=b.sampling_info, vocab_target_predict=None, grammar_vocab_mask=None, ak_widths=None, seq_lens_cpu_ready=object(), draft_tokens=tok)
        keys.append(t._key(c))
        fps.append(t._fingerprint(c))
    assert keys == [((2, True, 256, False, None), ""), ((2, True, 256, False, None, "pen"), "")] and ct._key_str(keys[1][0]).startswith("pen/bs2/")
    assert {x.data_ptr() for _n, x in pool.tables()} <= set(fps[1]) and len(fps[1]) == len(fps[0]) + len(pool.tables())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: types.SimpleNamespace(synchronize=lambda: None))
    outs = (torch.zeros(16), torch.ones(2), torch.ones(2), types.SimpleNamespace(bonus_tokens=torch.zeros(2)))
    before = t._probe(c, outs, [], [])
    b.sampling_info.penalties.commit(torch.tensor([[9] * 8] * 2), torch.tensor([1, 2], dtype=torch.int32), b.req_pool_indices)
    assert "state checksum differs in 4 of 4 tensors" in t._diff(before, t._probe(c, outs, [], []))


def test_a_run_of_whole_rounds_takes_the_recordings_that_count(pool, monkeypatch):
    """A run writes no seat: it starts for a batch with a penalty only when every seat of it is written -- also the one of a request without a penalty, whose seat may hold what the one before it left -- and
    then on the recordings that count. MUTANT: it takes the plain recording of the batch size; it asks only the requests with a penalty for their seats."""
    import test_formhp_cxxrun_s56_lead_narrow_1106 as s56

    st, tail_, dff = s56._run(monkeypatch)
    for (bs, *rest), e in list(tail_.entries.items()):
        tail_.entries[(bs, *rest, "pen")] = types.SimpleNamespace(state="armed", lead={"i0": 0}, program=object(), outs=object())
    old = _batch([_req(1, repetition_penalty=1.2)])
    pen.begin_round(old, torch.zeros(8, dtype=torch.int64))
    a, b = _req(0, rid="a", frequency_penalty=0.5), _req(1, rid="b")          # b sits where the one with the repetition penalty sat
    batch = _batch([a, b])
    batch.sampling_info.is_all_greedy, batch.spec_info = True, None
    assert "penalty_seat" in st._lead_keys(batch, tail_, dff, 2)
    pool.owner[0] = pool._key(a)
    assert "penalty_seat" in st._lead_keys(batch, tail_, dff, 2)
    pool.owner[0] = None
    pen.begin_round(batch, torch.zeros((2, 8), dtype=torch.int64))
    assert st._lead_keys(batch, tail_, dff, 2)[1] == (2, True, 256, True, None, "pen")
    plain = _batch([_req(2), _req(1, rid="b")])
    plain.sampling_info.is_all_greedy, plain.spec_info = True, None
    assert st._lead_keys(plain, tail_, dff, 2)[1] == (2, True, 256, True, None) and pen.run_tag(plain) == ""


def test_the_draft_graphs_with_penalties_are_their_own_and_go_out_of_use_when_a_table_moves(pool, monkeypatch, caplog):
    """The runner's keys and its choice, with the real methods. MUTANT: both chains have one key (the later capture replaces the plain chain); a graph reads a table that lies elsewhere now; the plain round
    takes the graph with penalties."""
    from flliper.srt.speculative import eagle_draft_cuda_graph_runner as dg

    r = dg.EAGLEDraftCudaGraphRunner.__new__(dg.EAGLEDraftCudaGraphRunner)
    plain, own = r._make_graph_key(3), r._make_graph_key(3, variant_label=dg.PEN)
    assert plain != own and plain == dg.ShapeKey(size=3) and r._make_graph_key(3, variant_label="lora") == plain
    rp = pen.for_graph(3)
    fb = types.SimpleNamespace(draft_penalties=rp)
    assert not r._pen_graph_ready(fb)                                       # nothing captured
    r._pen_tables = [t.data_ptr() for _n, t in pool.tables()]
    assert r._pen_graph_ready(fb) and not r._pen_graph_ready(types.SimpleNamespace(draft_penalties=None))
    q = _batch([_req(1, min_new_tokens=5, stop_token_ids=list(range(10, 60)))])
    pen.begin_round(q, torch.tensor([3]))                                   # more stop tokens than the table is wide: it lies elsewhere now
    assert not r._pen_graph_ready(fb) and "has moved" in caplog.text and not r._pen_graph_ready(fb)
    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY_DRAFT", "0")
    assert pen.for_graph(3) is None


def test_the_boots_own_check_runs_through_on_the_host():
    """The self-test is what decides at the boot whether the kernels serve: here without a card (rule against rule), so that nothing in it fails for a name. (No mutant: the card's is the check.)"""
    ok, why = pen.selftest(pen.Pool(9, 2048, "cpu"))
    assert ok, why


# ------------------------------------------------------------------------------------------------------------------------------- the boot
def test_the_tables_are_booked_as_big_as_they_are(monkeypatch):
    """The plan's post against the tables that are made, for both models' vocabularies; the ledger knows when they come. MUTANT: the biases are not booked; the post is missing from the runtime lump."""
    from flliper.srt import formhp_plan as fp
    from flliper.srt import formhp_vram_ledger as vl

    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "1")
    monkeypatch.setattr(fp, "plan_seats", lambda: 8)
    for vocab, prof in ((131072, {"vocab_size": 131072}), (248320, {})):
        monkeypatch.setattr(fp, "_MODEL_PROFILE", prof)
        real = 9 * (2 * 4 * vocab + 4 * 6 + 8 * pen.STOPS)
        assert pen.Pool(9, 128, "cpu").bytes() == 9 * (2 * 4 * 128 + 4 * 6 + 8 * pen.STOPS)
        assert real / 2 ** 20 <= fp.penalty_tables_mib() < real / 2 ** 20 + 1 and fp.host_post_pool_items_mib()[fp.PENALTY_ITEM] == fp.penalty_tables_mib()
    assert vl._RUNTIME_ITEM_PHASE[fp.PENALTY_ITEM] == "pools"
    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "0")
    assert fp.penalty_tables_mib() == 0 and fp.PENALTY_ITEM not in fp.host_post_pool_items_mib()


def test_it_is_on_unless_somebody_turns_it_off(monkeypatch):
    """Whoever sends a penalty gets it. MUTANT: off by default, in the module or in the list of the switches; the boot does not record these rounds."""
    from flliper.srt import formhp_cxxwarm as cw
    from flliper.srt import formhp_plan as fp
    from flliper.srt.environ import envs

    for k in ("FLLIPER_FORMHP_PENALTY", "FLLIPER_FORMHP_CXXWARM_PENALTY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setitem(pen._ACTIVE, "pool", None)
    assert pen.switch_on() and envs.FLLIPER_FORMHP_PENALTY.get() is True and cw.penalty_warm() and fp.penalty_tables_mib() > 0
    assert pen.install(12, V, "cpu") is pen.active() is not None


@pytest.mark.parametrize("mine, theirs", [(True, True), (True, False), (False, True)])
def test_ranks_that_draw_the_same_tokens_count_all_of_them_or_none(monkeypatch, caplog, mine, theirs):
    """A round with a penalty gathers its logits: a rank that knows of none would not take part, and the group stands. MUTANT: each rank for itself; the rank that cannot count does not vote."""
    monkeypatch.setitem(pen._ACTIVE, "pool", None)
    votes = []
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda t, op=None, group=None: (votes.append((int(t.item()), group)), t.fill_(min(int(t.item()), int(theirs)))))
    if not mine:                                                       # (a card without its kernels)
        class NoKernels(pen.Pool):
            def __init__(self, *a):
                super().__init__(*a)
                self.counts = types.SimpleNamespace(is_cuda=True, device=self.counts.device)
        monkeypatch.setattr(pen, "Pool", NoKernels)
        monkeypatch.setattr(K, "load", lambda: (_ for _ in ()).throw(RuntimeError("no compiler")))
    got = pen.install(3, V, "cpu", group=types.SimpleNamespace(world_size=3, cpu_group="theirs"))
    assert votes == [(int(mine), "theirs")] and (got is not None) == (mine and theirs) and pen.active() is got
    assert ("OFF" in caplog.text) == (got is None)


@pytest.mark.parametrize("solo, rank, says", [(True, 1, True), (True, 0, False), (False, 0, False)])
def test_a_draft_on_another_rank_than_the_one_that_decides_is_named(monkeypatch, caplog, solo, rank, says):
    """A whole draft can lie on any rank of a group; the group takes rank 0's decision. MUTANT: the log says ON, and no penalty has an effect."""
    from flliper.srt.speculative import dflash_worker_v2 as DW

    class Enough(Exception):
        pass

    class Worker:
        _solo_is_shadow, _spec_solo_active, _spec_solo_rank = False, solo, rank
        target_worker = types.SimpleNamespace(model_runner=types.SimpleNamespace(model_config=types.SimpleNamespace(vocab_size=V)))
        asked = 0

        @property
        def draft_kv_only(self):                                       # (asked in front of the tables, and by whatever comes behind them)
            self.asked += 1
            if self.asked > 1:
                raise Enough
            return False

    monkeypatch.setitem(pen._ACTIVE, "pool", None)
    monkeypatch.setattr(DW, "get_tp_group", lambda: types.SimpleNamespace(world_size=1))
    with caplog.at_level("INFO"), pytest.raises(Enough):
        DW.DFlashWorkerV2.alloc_memory_pool(Worker(), req_to_token_pool=types.SimpleNamespace(req_to_token=torch.zeros(3, 4, dtype=torch.int32)))
    assert "FORMHP-PENALTY ON" in caplog.text and ("a penalty has no effect in the rounds of this drafter" in caplog.text) is says


def test_switched_off_everything_is_as_it_was(monkeypatch, caplog):
    """A boot with the switch at 0 makes no tables, books none, warms and records no such round, the scheduler hands the rounds what it handed them, and a DFlash2's round has the key it had."""
    from flliper.srt import formhp_cxxwarm as cw
    from flliper.srt import formhp_plan as fp
    from flliper.srt.environ import envs

    monkeypatch.delenv("FLLIPER_FORMHP_CXXWARM_PENALTY", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "0")
    monkeypatch.setitem(pen._ACTIVE, "pool", "somebody's")
    assert not pen.switch_on() and envs.FLLIPER_FORMHP_PENALTY.get() is False
    with caplog.at_level("INFO", logger=pen.logger.name):
        assert pen.install(12, V, "cpu", without="as before") is None and pen._ACTIVE["pool"] is None
    assert "FORMHP-PENALTY OFF" in caplog.text and "as before" in caplog.text
    assert fp.penalty_tables_mib() == 0 and not cw.penalty_warm() and not [p for p in cw.plan(2, 2048, 8, 8192) if p.name.startswith("penalty")]
    b = _batch([_req(0), _req(1, presence_penalty=0.5)])
    assert not pen.counts(b) and pen.run_tag(b) == "" and pen.begin_round(b, torch.arange(8)) is None and getattr(b.sampling_info, "penalties", None) is None
    assert b.sampling_info.acc_additive_penalties is not None                                          # (what the MTP's rounds read; the DFlash2's do not)
    assert ct.CxxTail._penalty_tag(types.SimpleNamespace(sampling_info=b.sampling_info, logits_output=None, draft_tokens=None)) == ("", "")


def _lead(monkeypatch, drawn):
    """The search for the recordings of a changed batch, with the plain keys and those with a penalty for two requests; ``drawn``: the FutureMap's last tokens (None: none seen yet)."""
    from flliper.srt.speculative import formhp_df_run as dfr

    st = dfr.DfRun.__new__(dfr.DfRun)
    st.w, st.counts, st._said = types.SimpleNamespace(_draft_chain=types.SimpleNamespace(mode="armed")), {}, set()
    st.ak_fn = lambda: types.SimpleNamespace(_masked_on=True)
    entry = lambda: types.SimpleNamespace(state="armed", lead={"i0": 0}, program=object(), outs=object())  # noqa: E731
    keys = [(2, True, 256, True, None), (2, True, 256, True, None, "pen")]
    tail = types.SimpleNamespace(entries={k: entry() for k in keys}, last_fm=None if drawn is None else types.SimpleNamespace(output_tokens_buf=drawn))
    return lambda b: st._lead_keys(b, tail, types.SimpleNamespace(entries={(2, "p"): types.SimpleNamespace(state="pass")}), 2)


def test_a_run_starts_on_a_changed_batch_and_writes_the_new_requests_seats_itself(pool, monkeypatch):
    """Without a round in Python. MUTANT: the plain recording serves a batch with a penalty; the seat of a request that goes on is written again (its count belongs to the rounds under way); the new
    request's first token is not counted; a bias keeps the batch out of the RUN although the card holds it."""
    drawn = torch.arange(100, 100 + pool.seats, dtype=torch.int64) % V
    lead = _lead(monkeypatch, drawn)
    goes_on, comes = _req(3, presence_penalty=0.5), _req(5, frequency_penalty=0.3, logit_bias={"4": 1.5})
    pool.sync([goes_on], torch.tensor([7]))
    pool.counts[3, 9] += 4                                                                             # what the rounds have accepted since
    b = _batch([goes_on, comes])
    b.sampling_info.is_all_greedy = True
    got = lead(b)
    assert not isinstance(got, str) and got[1] == (2, True, 256, True, None, "pen"), got
    assert pool.counts[3, 9] == 4 and pool.counts[3, 7] == 1 and int(pool.counts[3].sum()) == 5
    assert pool.counts[5, int(drawn[5])] == 1 and int(pool.counts[5].sum()) == 1 and int(pool.lens[5]) == 1 and float(pool.bias[5, 4]) == 1.5
    plain = _batch([_req(6), _req(7)])
    plain.sampling_info.is_all_greedy = True
    assert lead(plain)[1] == (2, True, 256, True, None)
    late = _batch([_req(8), _req(9, presence_penalty=0.5)])
    late.sampling_info.is_all_greedy = True
    assert _lead(monkeypatch, None)(late).startswith("penalty_seat")                                   # nobody knows yet what it drew: one round in Python writes it


def test_the_boot_records_these_rounds_and_asks_for_them(monkeypatch):
    """MUTANT: a key with a penalty passes for the plain one of its batch size; a boot without it is called ready."""
    from flliper.srt import formhp_cxxwarm as cw

    for k in ("FLLIPER_FORMHP_PENALTY", "FLLIPER_FORMHP_CXXWARM_PENALTY", "FLLIPER_FORMHP_CXXLOOP_MTP_SAMPLING"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "1")
    names = [p.name for p in cw.plan_mtp(2, 4, 4096, penalty=True)]
    assert [n for n in names if n.startswith("penalty")] == ["penalty-bs1", "penalty-bs2"] and names.index("penalty-bs1") > names.index("sampling-bs1")
    assert [n for n in names if not n.startswith("penalty")] == [p.name for p in cw.plan_mtp(2, 4, 4096)]
    sp = cw.payload({p.name: p for p in cw.plan_mtp(2, 4, 4096, penalty=True)}["penalty-bs2"], 32000)["sampling_params"]
    assert len(sp) == 2 and all(pen.kinds(types.SimpleNamespace(sampling_params=SamplingParams(**s), output_ids=[])) == pen.REPETITION | pen.FREQUENCY for s in sp)
    keys = {f"mtp/w4{p}/bs{b}/track=True/interval=0{s}": "armed" for b in (1, 2) for p, s in (("", ""), ("", "/sampling=target"), ("/pen", "/sampling=target"))}
    st = {"tail": dict(keys), "sampling_key": True, "penalty_key": True, "engine_rounds": 5}
    assert cw.mtp_missing(st, 2) == [] and cw.verdict_mtp(st, 2) == []
    st["tail"]["mtp/w4/pen/bs2/track=True/interval=0/sampling=target"] = "warm"
    assert cw.mtp_missing(st, 2) == [(2, "penalty")] and any("no armed penalty key" in by for _k, by in cw.verdict_mtp(st, 2))
    del st["tail"]["mtp/w4/bs1/track=True/interval=0/sampling=target"]
    assert cw.mtp_missing(st, 2) == [(1, True), (2, "penalty")]
    st["penalty_key"] = False
    assert cw.mtp_missing(st, 2) == [(1, True)]


def test_the_dflash_boot_records_them_too(pool, monkeypatch):
    """The DFlash's plan, what it misses, its catch-up and its status, with the real functions. MUTANT: a key with a penalty passes for the plain sampling key of its batch size; the catch-up of a plain key
    sends requests with penalties, or that of a penalty key sends plain ones; the catch-up drops the requests' parameters; the status does not ask for it."""
    from flliper.srt import formhp_cxxwarm as cw

    for k in ("FLLIPER_FORMHP_PENALTY", "FLLIPER_FORMHP_CXXWARM_PENALTY", "FLLIPER_FORMHP_AK_MASKED_FORM", "FLLIPER_FORMHP_SELACC_FAMILY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "1")
    cw.set_warm_ladder(None)
    base = cw.plan(2, 2048, 8, 8192)
    names = [p.name for p in base]
    assert [n for n in names if n.startswith("penalty")] == ["penalty-bs1", "penalty-bs2"] and names.index("default-bs1") < names.index("penalty-bs1") < names.index("greedy-bs2")
    pens = {p.name: p for p in base if p.name.startswith("penalty")}
    assert pens["penalty-bs2"].max_new < {p.name: p for p in base}["default-bs2"].max_new and len(cw.payload(pens["penalty-bs2"], 32000)["sampling_params"]) == 2
    plain = {f"bs{b}/track=True/interval=256/narrow{s}": "armed" for b in (1, 2) for s in ("", "/sampling=selacc")}
    with_pen = {f"pen/bs{b}/track=True/interval=256/narrow/sampling=selacc": "armed" for b in (1, 2)}
    assert cw.missing_families({"tail": {**plain, **with_pen}, "penalty_key": True}, 2) == []
    assert cw.missing_families({"tail": plain, "penalty_key": True}, 2) == [("tail", f"pen/bs{b}/track=True/interval=256/narrow/sampling=selacc") for b in (1, 2)]
    assert cw.missing_families({"tail": plain}, 2) == []
    del plain["bs2/track=True/interval=256/narrow/sampling=selacc"]
    miss = cw.missing_families({"tail": {**plain, **with_pen}, "penalty_key": True}, 2)
    assert miss == [("tail", "bs2/track=True/interval=256/narrow/sampling=selacc")]
    assert [p.name for p in cw.catchup_phases(base, miss, 1)] == ["catchup1-greedy-bs2", "catchup1-default-bs2"]
    warm = cw.warm_keys({"tail": {**with_pen, "pen/bs1/track=True/interval=256/narrow/sampling=selacc": "warm"}})
    got = cw.catchup_phases(base, warm, 1)
    assert [p.name for p in got] == ["catchup1-penalty-bs1"] and got[0].per_req == pens["penalty-bs1"].per_req
    monkeypatch.setenv("FLLIPER_FORMHP_CXXWARM_PENALTY", "0")
    assert not [p for p in cw.plan(2, 2048, 8, 8192) if p.name.startswith("penalty")]
    monkeypatch.delenv("FLLIPER_FORMHP_CXXWARM_PENALTY")
    entry = lambda key: (key, types.SimpleNamespace(state="armed"))  # noqa: E731
    stage = types.SimpleNamespace(entries=dict([entry((1, True, 256, True, ("selacc",))), entry((2, True, 256, True, ("selacc",), "pen"))]), engine_rounds=5, python_rounds=2)
    st = cw.status(types.SimpleNamespace(_cxx_tail_stage=stage))
    assert st["penalty_key"] is True and st["tail_bs_armed"] == [1] and "pen/bs2/track=True/interval=256/narrow/sampling=selacc" in st["tail"]
    monkeypatch.setitem(pen._ACTIVE, "pool", None)
    assert cw.status(types.SimpleNamespace(_cxx_tail_stage=stage))["penalty_key"] is False


def test_the_schedulers_recorder_gives_a_late_penalty_key_its_phase_again(pool, monkeypatch):
    """The recorder's catch-up votes over the ranks in fixed slots: the key with a penalty has one of its own. MUTANT: it is counted as the plain key of its batch size."""
    from flliper.srt import formhp_cxxrec as rec
    from flliper.srt import formhp_cxxwarm as cw

    cw.set_warm_ladder(None)
    rec.reset_for_tests()
    try:
        R_ = rec._REC
        R_.max_bs, R_.pad_checked, R_.seg_checked, R_.attempt, R_.cw_phases, R_.phases, R_.dims = 2, True, True, 0, cw.plan(2, 2048, 8, 8192), [], (2048, 8, 8192)
        tail_ = {f"{p}bs{b}/track=True/interval=256/narrow{s}": "armed" for b in (1, 2) for p, s in (("", ""), ("", "/sampling=selacc"), ("pen/", "/sampling=selacc"))}
        tail_["pen/bs2/track=True/interval=256/narrow/sampling=selacc"] = "warm"
        hooks = types.SimpleNamespace(cxx_status=lambda s: {"tail": tail_, "penalty_key": True}, agree_flags=lambda s, f: list(f), agree=lambda s, ok: ok)
        rec._catchup_or_done(types.SimpleNamespace(), hooks)
        assert [p.name for p in R_.phases] == ["catchup1-penalty-bs2"] and len(R_.phases[0].per_req) == 2
    finally:
        rec.reset_for_tests()


def test_the_boot_sends_requests_with_penalties_and_gives_a_late_key_its_rounds_again(monkeypatch):
    """The warm run over the wire: a phase of such requests behind each batch size's plain ones, a second one for a key that is not armed yet. MUTANT: the phase is planned without the stage counting on the
    card; the second one brings no penalty."""
    import test_formhp_nemochonk_decode_1219 as nd

    from flliper.srt import formhp_cxxwarm as cw

    for k, v in (("FLLIPER_FORMHP", "1"), ("FLLIPER_FORMHP_DRAFTER", "mtp")):
        monkeypatch.setenv(k, v)

    class Server(nd._Server):
        counting, late, sent = True, {2}, None

        def post(self, js, timeout=None):
            super().post(js, timeout)
            self.sent = {**(self.sent or {}), self.posts[-1]: js["sampling_params"]}

        def status(self):
            st = super().status()
            st.update(sampling_key=True, penalty_key=self.counting)
            for name in self.posts:
                fam, _, rest = name.partition("-bs")
                k = int(rest.split("-")[0]) if rest else 0
                if fam == "sampling":
                    st["tail"][f"mtp/w4/bs{k}/track=True/interval=0/sampling=target"] = "armed"
                elif fam == "penalty":
                    st["tail"][f"mtp/w4/pen/bs{k}/track=True/interval=0/sampling=target"] = "warm" if k in self.late and "again" not in rest and f"penalty-bs{k}-again1" not in self.posts else "armed"
            return st

    try:
        s = Server()
        assert cw.run_mtp(nd.M, s.post, s.status, vocab=262144) is True
        assert s.posts == ["prewarm", "grow", "greedy-bs1", "sampling-bs1", "penalty-bs1", "greedy-bs2", "sampling-bs2", "penalty-bs2", "penalty-bs2-again1", "smoke"]
        for name in ("penalty-bs1", "penalty-bs2", "penalty-bs2-again1"):
            sps = s.sent[name] if isinstance(s.sent[name], list) else [s.sent[name]]
            assert len(sps) == int(name[len("penalty-bs")]) and all(pen.kinds(types.SimpleNamespace(sampling_params=SamplingParams(**sp), output_ids=[])) for sp in sps)
        s = Server()
        s.counting = False
        assert cw.run_mtp(nd.M, s.post, s.status, vocab=262144) is True and not [p for p in s.posts if p.startswith("penalty")]
    finally:
        cw._WARMING.clear()


def test_the_schedulers_forward_builds_no_tables_for_what_the_card_counts(pool):
    """The scheduler's own copy for a forward: a decode batch leaves the host's [requests, vocabulary] tables out, a prompt pass (it draws the first token) keeps them. MUTANT: the scheduler does not ask."""
    from flliper.srt.managers.scheduler import Scheduler

    src = _batch([_req(0, frequency_penalty=0.5)])

    @dataclasses.dataclass
    class B:
        reqs: object
        sampling_info: object
        spec_algorithm: object
        forward_mode: object

    for mode, dense in ((ForwardMode.DECODE, False), (ForwardMode.EXTEND, True)):
        b = B(src.reqs, src.sched_info, src.spec_algorithm, mode)
        with Scheduler._forward_isolation(types.SimpleNamespace(), b, overlap=False):
            assert b.sampling_info is not src.sched_info and (b.sampling_info.acc_additive_penalties is not None) == dense
        assert b.sampling_info is src.sched_info


def test_a_server_without_a_number_of_requests_makes_no_tables(monkeypatch, caplog):
    """It keeps 2,048 seats and more. MUTANT: gigabytes for tables nobody has asked for; what is not made is booked."""
    monkeypatch.setitem(pen._ACTIVE, "pool", None)
    monkeypatch.setattr(pen, "Pool", lambda *a: pytest.fail("made"))
    assert pen.install(2049, pen.VOCAB_QWEN, "cpu", without="as before") is None and pen.active() is None and pen.booking_mib(2049, pen.VOCAB_QWEN) == 0
    assert "--max-running-requests" in caplog.text and "as before" in caplog.text
    assert 0 < pen.booking_mib(33, pen.VOCAB_QWEN) == pen.tables_mib(33, pen.VOCAB_QWEN) <= pen.MOST_MIB


def test_a_rank_outside_form_b_books_the_tables_it_makes(monkeypatch):
    """The 27B: its ranks size their K/V pool themselves, in front of the drafter's pools. MUTANT: the post is missing; the producers of group P book it, which make none; Form B books it twice."""
    from flliper.srt.model_executor import model_runner_kv_cache_mixin as kv
    from flliper.srt.planner.pp_cut import PhasePoolModel

    monkeypatch.delenv("FLLIPER_FORMHP", raising=False)

    def rank(kind=SpeculativeAlgorithm.DFLASH, requests=6, topk=None, **kw):
        return types.SimpleNamespace(server_args=types.SimpleNamespace(max_running_requests=requests, dp_size=1, speculative_eagle_topk=topk), spec_algorithm=kind, model_config=types.SimpleNamespace(vocab_size=151936),
                                     **{"is_draft_worker": False, "is_draft_kv_only_producer": False, **kw})

    post = kv._penalty_tables_post_mib
    real = pen.Pool(7, 64, "cpu").bytes() / 7 - 8 * 64 + 8 * 151936                                      # a seat's bytes at that vocabulary
    assert post(rank()) == pen.tables_mib(7, 151936) == -(-7 * real // 2 ** 20) == 9
    assert post(rank(SpeculativeAlgorithm.EAGLE, topk=1)) == 9
    for none in (rank(is_draft_worker=True), rank(is_draft_kv_only_producer=True), rank(requests=None), rank(SpeculativeAlgorithm.NONE), rank(SpeculativeAlgorithm.DSPARK), rank(SpeculativeAlgorithm.EAGLE, topk=4)):
        assert post(none) == 0.0
    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "0")
    assert post(rank()) == 0.0
    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "1")
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    assert post(rank()) == 0.0
    import inspect

    src = inspect.getsource(kv)
    at = src.index('budget_posts.append(("penalty tables", _pen_gb))')
    assert "rest_memory -= _pen_gb" in src[at - 120: at] and "penalty tables" in dict(PhasePoolModel.RUNTIME_BUDGET_POSTS)


@pytest.mark.parametrize("asks", [False, True])
def test_every_rank_gathers_the_logits_of_a_round_with_a_penalty(monkeypatch, asks):
    """Also one that has no tables: a shadow beside a solo drafter leaves in front of them, and its group would wait for it. MUTANT: a rank decides by its own tables."""
    from flliper.srt.speculative import dflash_worker_v2 as dw

    monkeypatch.delenv("FLLIPER_FORMHP_PENALTY", raising=False)
    monkeypatch.setitem(pen._ACTIVE, "pool", None)
    b = types.SimpleNamespace(reqs=[_req(0), _req(1, **({"presence_penalty": 0.5} if asks else {}))], has_grammar=False, return_logprob=False)
    head, lp = types.SimpleNamespace(shard_indices=types.SimpleNamespace(num_added_elements=0)), types.SimpleNamespace(final_logit_softcapping=None)
    ask = lambda: dw.DFlashWorkerV2._verify_vocab_argmax_eligible(types.SimpleNamespace(), b, types.SimpleNamespace(is_all_greedy=True), head, lp)  # noqa: E731
    assert ask() is not asks
    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "0")
    assert ask() is True                                                                          # (nobody counts: as before)


def test_a_round_with_a_penalty_is_not_padded(pool):
    """Above eight seats a round is padded to the next recorded batch size, with rows that are no request: the penalties count by the seats of those that are. MUTANT: it is padded all the same."""
    from flliper.srt.speculative import formhp_roundpad as rp

    drafts = types.SimpleNamespace(bonus_tokens=torch.zeros(2, dtype=torch.int64))
    for sp, plain in (({}, True), ({"presence_penalty": 0.5}, False), ({"logit_bias": {"5": 1.0}}, False), ({"repetition_penalty": 1.0, "logit_bias": {}}, True)):
        assert rp.plain_batch(_batch([_req(0), _req(1, **sp)]), drafts) == ((True, "") if plain else (False, "sampling-penalties")), sp


@pytest.mark.parametrize("card", [True, False])
def test_the_host_does_not_count_beside_the_card(pool, monkeypatch, card):
    """In front of every round of the MTP it brought a token of each request to the card for its own tables. MUTANT: it still does where the card counts; it no longer does where the card does not."""
    class There(Exception):
        """(behind the count, where the round's memory begins)"""

    class Alloc:
        @property
        def page_size(self):
            raise There

    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", str(int(card)))
    b, told = _batch([_req(0, presence_penalty=0.5), _req(1)]), []
    b.sampling_info, b.batch_size, b.maybe_evict_swa, b.token_to_kv_pool_allocator = b.sched_info, lambda: 2, lambda: None, Alloc()
    b.cumulate_penalty_output_tokens = lambda: told.append(1)
    with pytest.raises(There):
        eu.eagle_prepare_for_decode(b)
    assert told == ([] if card else [1])


def test_the_switch_off_and_a_tree_of_drafts_keep_the_hosts_count(pool, monkeypatch):
    """MUTANT: the scheduler leaves out the host's tables although nobody counts on the card."""
    b = _batch([_req(0, frequency_penalty=0.5)])
    assert pen.counts(b) and b.sampling_info.acc_additive_penalties is None
    b.forward_mode = ForwardMode.EXTEND
    assert not pen.counts(b)
    b.forward_mode = ForwardMode.DECODE
    monkeypatch.setitem(pen._ACTIVE, "pool", None)          # no pool: a tree of drafts, a rank without logits, a failed self-test
    assert not pen.counts(b) and b.sched_info.copy_for_forward(dense_penalties=not pen.counts(b)).acc_additive_penalties is not None
    assert "penalties" in {f.name for f in dataclasses.fields(SBI.SamplingBatchInfo)} and K.ROWS_MAX >= 8
