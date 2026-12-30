# SPDX-License-Identifier: Apache-2.0
"""qwen-1225: a constrained batch keeps the scheduler's overlap with the DFlash drafter, too (speculative/spec_grammar_overlap; the design is SGLang #31488's).

The world of test_spec_grammar_overlap_1222 -- the scheduler's real rule and barrier, the real result path, real requests and xgrammar automata -- with this drafter's own half of the verify in it:
``DFlashWorkerV2._grammar_draft`` in front of the launch and ``_grammar_masks`` behind it. Every question that file asks the MTP's worker is asked this one: the same answers token for token and mask for mask with
the overlap and without, two grammars in one batch, thinking first, late arrivals, a client that leaves, a round the card gave up, the switch turned at any moment; and its two mutants are seen here as well.
And the end of such a round -- accept, commit, the next draft -- keeps its recording in the C++ stage (formhp_cxx_tail.dflash_grammar_gate): the masks are on the logits before it starts.

Needs xgrammar. SKIPPED BY NAME without it -- a skipped run is NOT a green one.
"""
from __future__ import annotations

import importlib.util
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
pytest.importorskip("xgrammar", reason="NOT RUN: needs xgrammar")
_spec = importlib.util.spec_from_file_location("_go1222", os.path.join(os.path.dirname(__file__), "test_spec_grammar_overlap_1222.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
compiler, go, su = T.compiler, T.go, T.su

from flliper.srt.speculative import dflash_worker_v2 as dw  # noqa: E402
from flliper.srt.speculative.dflash_info import DFlashVerifyInput  # noqa: E402
from flliper.srt.speculative.dflash_utils import apply_dflash_verify_logits_adjustments  # noqa: E402

BLOCK = 9                                                                        # the DFlash2 of the Qwen: an anchor and eight drafts


def _other(path):
    """Another test file as a module: its helpers, not its tests."""
    full = os.path.join(os.path.dirname(__file__), "..", path)
    spec = importlib.util.spec_from_file_location("_other_" + os.path.basename(path)[:-3], full)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class DWorld(T.World):
    def __init__(self, monkeypatch, on, width=4, seed=0, barrier=True, ahead=None):
        super().__init__(monkeypatch, on, width=width, seed=seed, barrier=barrier, ahead=ahead)
        world, wired = self, self.w.grammar_barrier
        real_mask = T.REAL_MASK
        monkeypatch.setattr(su, "generate_token_bitmask", lambda *a: (world.log.append(("masks", world.n)), real_mask(*a))[1])
        real_chain = T.REAL_CHAIN

        class Chain(real_chain):
            def __init__(self, tokens, ahead_):
                world.log.append(("tree", world.n, ahead_))
                super().__init__(tokens, ahead_ if ahead is None else ahead)

        monkeypatch.setattr(go, "DraftChain", lambda tokens, ahead: Chain(tokens, ahead))
        w = dw.DFlashWorkerV2.__new__(dw.DFlashWorkerV2)

        def _verify_forward(batch):
            """The three steps of a round around its launch, in the order of ``DFlashWorkerV2`` (:func:`test_the_round_takes_these_steps_in_this_order`)."""
            bs = len(batch.reqs)
            tokens = batch.spec_info.draft_token.view(bs, world.W)
            vi = DFlashVerifyInput(draft_token=tokens.reshape(-1), positions=torch.zeros(bs * world.W, dtype=torch.int64), draft_token_num=world.W)
            draft = w._grammar_draft(batch, tokens)
            world.log.append(("verify", world.n))
            x = batch.spec_info.fb.logits()
            mask = w._grammar_masks(batch, vi, draft, "cpu")
            assert (vi.grammar is not None) == (mask is not None) and (mask is None or batch.sampling_info.vocab_mask is None)
            return types.SimpleNamespace(logits_output=types.SimpleNamespace(next_token_logits=x), vocab_mask=mask)

        w._verify_forward = _verify_forward
        self.w = self.sched.model_worker = w
        assert go.wire(w, wired)


T.REAL_MASK, T.REAL_CHAIN = su.generate_token_bitmask, go.DraftChain


@pytest.fixture(autouse=True)
def this_drafter(monkeypatch):
    monkeypatch.setattr(T, "World", DWorld)


# ---- every question of that file ------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("width", [1, 2, 4, BLOCK])
@pytest.mark.parametrize("seed", range(6))
def test_token_for_token_and_mask_for_mask_with_and_without_the_overlap(monkeypatch, compiler, seed, width):
    T.test_token_for_token_and_mask_for_mask_with_and_without_the_overlap(monkeypatch, compiler, seed, width)


@pytest.mark.parametrize("name", ["test_most_answers_end_by_their_grammar_and_some_inside_an_accepted_run", "test_thinking_first_then_the_grammar",
                                  "test_on_the_previous_result_is_waited_for_behind_the_launch_off_before_it", "test_the_switch_may_change_at_any_moment", "test_a_prefills_first_token_is_taken_once",
                                  "test_a_chunk_still_in_flight_is_left_to_the_processing", "test_a_batch_without_a_grammar_is_not_waited_for", "test_a_round_the_card_gave_up_enters_no_automaton",
                                  "test_a_round_computed_with_another_expert_table_enters_no_automaton", "test_mutant_without_the_barrier_the_masks_are_a_round_old", "test_mutant_tokens_taken_twice"])
def test_the_same_question(monkeypatch, compiler, name):
    getattr(T, name)(monkeypatch, compiler)


@pytest.mark.parametrize("seed", range(4))
def test_a_client_that_leaves_in_the_middle_of_its_grammar(monkeypatch, compiler, seed):
    T.test_a_client_that_leaves_in_the_middle_of_its_grammar(monkeypatch, compiler, seed)


@pytest.mark.parametrize("width", [2, 4])
def test_a_constrained_request_joins_a_running_free_one_and_ends_before_it(monkeypatch, compiler, width):
    T.test_a_constrained_request_joins_a_running_free_one_and_ends_before_it(monkeypatch, compiler, width)


@pytest.mark.parametrize("what", ["retracted", "finished"])
def test_a_request_that_left_is_not_advanced(monkeypatch, compiler, what):
    T.test_a_request_that_left_is_not_advanced(monkeypatch, compiler, what)


# ---- this drafter's own ---------------------------------------------------------------------------------------------------------------------------------------------
def test_the_scheduler_s_rule_knows_this_worker(monkeypatch):
    monkeypatch.setenv(go.ENV, "1")
    batch = types.SimpleNamespace(spec_algorithm=T.SpeculativeAlgorithm.from_string("DFLASH"), has_grammar=True, forward_mode=T.ForwardMode.DECODE)
    w = dw.DFlashWorkerV2.__new__(dw.DFlashWorkerV2)
    s = types.SimpleNamespace(require_mlp_sync=False, result_queue=T.deque([1]), _formhp_solo=False, chunked_req=None, model_worker=w)
    rule = lambda: bool(T.Scheduler.is_disable_overlap_for_batch(s, batch, batch))  # noqa: E731
    assert rule() is True and w._grammar_draft(batch, torch.zeros((1, 3), dtype=torch.int64)).ahead is False, "nobody wired it: the previous result first, as before"
    assert go.wire(w, lambda: 0) is True and rule() is False and w._grammar_draft(batch, torch.zeros((1, 3), dtype=torch.int64)).ahead is True
    assert dw.DFlashWorkerV2.grammar_barrier is None, "the hook is this worker's alone"
    monkeypatch.setenv(go.ENV, "0")
    assert rule() is True


def test_a_batch_without_a_grammar_asks_for_nothing(monkeypatch):
    w = dw.DFlashWorkerV2.__new__(dw.DFlashWorkerV2)
    w.grammar_barrier = lambda: 1 / 0
    batch = types.SimpleNamespace(has_grammar=False)
    draft = w._grammar_draft(batch, None)
    assert draft is None and w._grammar_masks(batch, None, draft, "cpu") is None


def test_the_draft_tokens_are_copied_before_the_card_goes_on():
    """The block's buffer is written again by the next round: what the masks are built on is what this round verified."""
    t = torch.arange(6).view(2, 3)
    for ahead in (False, True):
        c = T.REAL_CHAIN(t.clone(), ahead)
        assert torch.equal(c.tensors()[0], t) and c.ahead is ahead


@pytest.mark.parametrize("overlap", [True, False], ids=["overlap", "no overlap"])
@pytest.mark.parametrize("name", ["none", "presence", "all of them"])
def test_a_penalty_beside_the_grammar(monkeypatch, name, overlap):
    """The first round in which the two meet ahead of the card. The rounds of this drafter do not count penalties (FORMHP-PENALTY-RUN): each gets the sampling state without its penalizers, with the overlap and
    without, so the previous round's tokens are missed by nobody -- and the masks hold, whatever penalty the request asked for."""
    P, G = _other("formhp/test_v100_penalty_run_1224.py"), _other("spec/test_dflash_logprobs_grammar_33459_30096.py")
    monkeypatch.setattr(P.PB.sbi, "get_server_args", lambda: types.SimpleNamespace(enable_deterministic_inference=False, enable_custom_logit_processor=False))
    monkeypatch.setenv(go.ENV, "1" if overlap else "0")
    b = P.batch({}, dict(P.PENALTIES, none={})[name])
    b.has_grammar, b.reqs[0].grammar, b.reqs[1].grammar = True, None, G._SeqGrammar()
    w, asked = dw.DFlashWorkerV2.__new__(dw.DFlashWorkerV2), []
    assert go.wire(w, lambda: asked.append(1) or 0)
    logits = torch.randn(2 * P.BLOCK, P.VOCAB, generator=torch.Generator().manual_seed(5))
    before, tokens = logits.clone(), torch.tensor([[1, 2, 3, 4], [3, 5, 7, 8]])
    with T.Scheduler._forward_isolation(types.SimpleNamespace(record_batch_in_overlap=lambda _b: None), b, overlap=overlap):
        vi = DFlashVerifyInput(draft_token=tokens.reshape(-1), positions=torch.zeros(8, dtype=torch.int64), draft_token_num=P.BLOCK)
        draft = w._grammar_draft(b, tokens)
        mask = w._grammar_masks(b, vi, draft, "cpu")
        apply_dflash_verify_logits_adjustments(next_token_logits=logits, sampling_info=b.sampling_info, draft_token_num=P.BLOCK)
        vi.grammar.apply_vocab_mask(logits=logits, vocab_mask=mask)
    assert draft.ahead is overlap and asked == [1]
    free = torch.isfinite(logits)
    assert torch.equal(logits[free], before[free]) and bool(free[:4].all()) and bool(free[7].all()), "a free request, and the rows behind the first draft the grammar refuses"
    assert [free[i].nonzero().flatten().tolist() for i in (4, 5, 6)] == [[5], [7], [9]]


def test_the_round_takes_these_steps_in_this_order():
    import inspect

    src = inspect.getsource(dw.DFlashWorkerV2)
    at = [src.index(x) for x in ("grammar_draft = self._grammar_draft(batch, draft_tokens)", "target_out = self.target_worker.forward_batch_generation(\n                batch=None,\n                forward_batch=verify_forward_batch",
                                 "self._grammar_masks(\n", "apply_dflash_verify_logits_adjustments(\n                next_token_logits=logits_output.next_token_logits", "verify_input.grammar.apply_vocab_mask(")]
    assert at == sorted(at) and "draft_tokens.cpu()" not in src


# ---- the recorded end of the round (formhp_cxx_tail) -----------------------------------------------------------------------------------------------------------------------
def _stage(monkeypatch, mask, has_grammar=True, sampled=False, ready=lambda: None):
    from flliper.srt.speculative import formhp_cxx_tail as ct
    from flliper.srt.speculative import formhp_round_rng as rrng

    monkeypatch.setattr(rrng, "active", lambda dev: object())
    t = ct.CxxTail.__new__(ct.CxxTail)
    t.w = types.SimpleNamespace(_solo_is_shadow=False, _selector_sample=("cand", "q") if sampled else None, _solo_pool_mapper=types.SimpleNamespace(sync_free=True),
                                _draft_sampler=types.SimpleNamespace(rng=object()))
    t.w.__dict__.update(_accept_tail_mode=True, _draft_chain=types.SimpleNamespace(mode="armed"), _selacc_seg=types.SimpleNamespace(on=True))
    si = types.SimpleNamespace(is_all_greedy=not sampled, need_top_k_sampling=True, need_top_p_sampling=False, need_min_p_sampling=False)
    c = ct.RoundCtx(batch=types.SimpleNamespace(has_grammar=has_grammar, return_logprob=False, return_hidden_states=False, mamba_track_indices=None, seq_lens=torch.zeros(2)), bs=2,
                    prefix_lens=None, seq_lens_pre_verify=None, on_publish=None, draft_input=types.SimpleNamespace(max_top_k=20, uniform_top_k_value=None),
                    logits_output=types.SimpleNamespace(next_token_logits=torch.zeros(2 * BLOCK, 100)), sampling_info=si, vocab_target_predict=None, grammar_vocab_mask=mask, ak_widths=None,
                    seq_lens_cpu_ready=ready)
    return ct, t, c


ONES = torch.full((2 * BLOCK, 4), -1, dtype=torch.int32)


@pytest.mark.parametrize("sampled", [False, True], ids=["greedy", "sampled"])
def test_a_constrained_round_has_the_key_of_a_free_one(monkeypatch, sampled):
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_GRAMMAR", raising=False)
    _ct, t, free = _stage(monkeypatch, None, has_grammar=False, sampled=sampled)
    key, why = t._key(free)
    assert why == "" and key[0] == 2
    for mask in (ONES, None):                                                    # (None: a grammar that refuses nothing in this round)
        _ct, t, c = _stage(monkeypatch, mask, sampled=sampled)
        assert t._key(c) == (key, "")
        monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_GRAMMAR", "0")                 # the switch, at runtime
        assert t._key(c) == (None, "grammar")
        monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_GRAMMAR")
    _ct, t, c = _stage(monkeypatch, ONES, sampled=sampled, ready=None)
    assert t._key(c) == (None, "deferred"), "a round that waited in front of its launch has no lengths to defer: Python, as before"


@pytest.mark.parametrize("mask", [ONES[1:], ONES.long(), ONES[0], ONES[:, :, None], ONES.to("meta"), [1, 2]], ids=["a row short", "another type", "one row", "a dimension more", "on another card", "no tensor"])
def test_masks_that_are_not_these_logits_keep_the_round_in_python(monkeypatch, mask):
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_GRAMMAR", raising=False)
    _ct, t, c = _stage(monkeypatch, mask)
    assert t._key(c) == (None, "grammar_mask")


@pytest.mark.parametrize("masked", [True, False])
def test_a_recorded_round_with_masks_is_counted(monkeypatch, caplog, masked):
    """That file's armed round, the real one but for its engine; the stage counts it and says so in its line."""
    from flliper.srt.speculative import formhp_cxx_tail as ct

    R, seen, real_ctx = _other("formhp/test_formhp_cxxloop_1029.py"), [], ct.RoundCtx

    class Seen(ct.CxxTail):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen.append(self)

    monkeypatch.setattr(ct, "CxxTail", Seen)
    monkeypatch.setattr(ct, "RoundCtx", lambda **k: real_ctx(**dict(k, grammar_vocab_mask=ONES if masked else None)))
    R.test_armed_round_does_the_stretchs_host_bookkeeping(monkeypatch)
    t = seen[0]
    assert (t.engine_rounds, t.dflash_mask_rounds) == (1, int(masked))
    t.engine = None
    with caplog.at_level("INFO"):
        t.line()
    assert any(f"dflash_mask_rounds={int(masked)} (" in m for m in caplog.messages)
