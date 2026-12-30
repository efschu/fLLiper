# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222: a constrained drafted batch keeps the scheduler's overlap (speculative/spec_grammar_overlap; the design is SGLang #31488's).

The question is one of ORDER: the masks of round R+1 must see R's tokens although R's result has not been processed yet. So everything that has an order is the real code:
the scheduler's rule and its barrier, the worker's verify half, the result path with real requests, the batch copy in the queue, real xgrammar automata (bare and behind the
reasoner wrapper). Stand-ins: the model (a fixed function of a request's history, so two runs can be compared token by token), its drafts (often wrong, often against the
grammar) and the card's accept (greedy under the mask, a chain).

* overlap on == off, token for token and mask for mask: drafts of width 1 / 2 / 4, two grammars in one batch, a grammar beside a free request, thinking first, requests that
  come later, a grammar that ends inside an accepted run, a client that leaves in the middle of a grammar;
* on, the previous result is waited for BEHIND the launch of the verify; off, before it, as it was;
* one by one: a prefill's first token, a chunk still in flight, a retracted / a finished request, a result asked twice, a round the card gave up;
* mutants: no barrier, tokens taken twice -- both are seen by the comparison.

Needs xgrammar. SKIPPED BY NAME without it -- a skipped run is NOT a green one.
"""
from __future__ import annotations

import contextlib
import json
import os
import types
import zlib
from array import array
from collections import deque
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

xgr = pytest.importorskip("xgrammar", reason="NOT RUN: needs xgrammar")

from flliper.srt import formhp_graph_window as gw  # noqa: E402
from flliper.srt import formhp_pf2b_switches as sw  # noqa: E402
from flliper.srt import formhp_round_accept as ra  # noqa: E402
from flliper.srt.constrained import xgrammar_backend as xb  # noqa: E402
from flliper.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject  # noqa: E402
from flliper.srt.constrained.xgrammar_backend import XGrammarGrammar  # noqa: E402
from flliper.srt.managers.schedule_batch import FINISH_ABORT, Req, ScheduleBatch  # noqa: E402
from flliper.srt.managers.scheduler import Scheduler  # noqa: E402
from flliper.srt.managers.scheduler_components import batch_result_processor as brp  # noqa: E402
from flliper.srt.managers.utils import GenerationBatchResult  # noqa: E402
from flliper.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from flliper.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from flliper.srt.speculative import eagle_worker_v2 as ew  # noqa: E402
from flliper.srt.speculative import spec_grammar_overlap as go  # noqa: E402
from flliper.srt.speculative import spec_utils as su  # noqa: E402
from flliper.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

EOS = 0
VOCAB = [b"<eos>"] + [bytes([c]) for c in range(32, 127)] + [b'{"', b'":', b'"}', b"true", b"false", b'": "', b"12", b"345", b"red", b"green"] + [b"", b""]
V = len(VOCAB)
THINK_END, THINK_START = V - 1, V - 2
WORDS = (V + 31) // 32
A = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "boolean"}}, "required": ["a", "b"], "additionalProperties": False}
B = {"type": "object", "properties": {"kind": {"enum": ["red", "green", "blue"]}, "n": {"type": "integer"}}, "required": ["kind", "n"], "additionalProperties": False}
WISH = {"A": '{"a": 12, "b": true}', "B": '{"kind": "green", "n": 7}', None: "a free answer that goes on and on and on and on and on and on and on"}
WISH = {k: [1 + ord(c) - 32 for c in v] for k, v in WISH.items()}
THINKS = [1 + ord(c) - 32 for c in "hm, so"] + [THINK_END]                        # what a thinking request wants to say first


@pytest.fixture(scope="module")
def compiler():
    return xgr.GrammarCompiler(tokenizer_info=xgr.TokenizerInfo(VOCAB, vocab_type=xgr.VocabType.RAW, vocab_size=V, stop_token_ids=[EOS], add_prefix_space=False))


def _automaton(compiler, name):
    ctx = compiler.compile_json_schema(json.dumps({"A": A, "B": B}[name]))
    return XGrammarGrammar(xgr.GrammarMatcher(ctx, max_rollback_tokens=200), V, ctx, None, key_string=name)


def _text(ids):
    return b"".join(VOCAB[t] for t in ids if t not in (EOS, THINK_END, THINK_START)).decode()


def _allows(row, t):
    return bool((int(row[t // 32]) >> (t % 32)) & 1)


class Model:
    """The target and its drafter: fixed functions of (seed, request, history)."""

    def __init__(self, seed):
        self.seed = seed

    def _rng(self, what, rid, hist):
        return np.random.default_rng(zlib.crc32(repr((self.seed, what, rid, tuple(hist))).encode()))

    def logits(self, rid, want, hist):
        rng = self._rng("t", rid, hist)
        x = rng.random(V)
        wish, at = (THINKS if rid.startswith("think") else []) + WISH[want], len(hist)
        if at < len(wish) and (rng.random() < 0.6 or wish[at] == THINK_END):
            x[wish[at]] += 1.0
        return torch.from_numpy(x.astype(np.float32))

    def draft(self, rid, want, hist):
        rng = self._rng("d", rid, hist)
        return int(self.logits(rid, want, hist).argmax()) if rng.random() < 0.75 else int(rng.integers(0, V))


class Ev:
    def __init__(self, world, n):
        self.world, self.n, self.waited = world, n, 0

    def synchronize(self):
        if not self.waited:
            self.world.log.append(("result", self.n))
        self.waited += 1


class World:
    def __init__(self, monkeypatch, on, width=4, seed=0, barrier=True, ahead=None):
        monkeypatch.setenv(go.ENV, "1" if on else "0")
        monkeypatch.setenv("FLLIPER_GRAMMAR_LIBRARY_WALK_CHECK", "-1")
        su._grammar_walk_reset()
        self.W, self.model, self.log, self.n = width, Model(seed), [], 0
        self.dev, self.masks, self.cached, self.streamed = {}, {}, [], []
        world = self

        # -- the worker: its real verify half
        w = ew.EAGLEWorkerV2.__new__(ew.EAGLEWorkerV2)
        w.device, w.speculative_num_steps, w.plan_stream_ctx, w.plan_stream, w.req_to_token_pool = "cpu", width - 1, contextlib.nullcontext(), None, None

        def forward_batch_generation(batch=None, forward_batch=None, is_verify=False):
            world.log.append(("verify", world.n))
            return types.SimpleNamespace(logits_output=types.SimpleNamespace(next_token_logits=forward_batch.logits()))

        w._target_worker = types.SimpleNamespace(model_runner=types.SimpleNamespace(model=None, req_to_token_pool=None), forward_batch_generation=forward_batch_generation)
        for name, f in dict(record_stream_for_v2_verify=lambda *a: None, begin_ple_verify_stage=lambda *a: None, record_stream_each=lambda *a: None,
                            _stage_sync_eager_verify=lambda *a, **k: False, eagle_prepare_for_verify=lambda vi, pool, batch, tw, **k: (vi.fb, False),
                            _module_sync_window=lambda *a, **k: contextlib.nullcontext(), maybe_detect_nan=lambda *a: None, maybe_detect_inf=lambda *a: None,
                            _stage_sync=lambda *a, **k: None).items():
            monkeypatch.setattr(ew, name, f)
        real_mask = su.generate_token_bitmask
        monkeypatch.setattr(ew, "generate_token_bitmask", lambda *a: (world.log.append(("masks", world.n)), real_mask(*a))[1])
        real_tree, force = go.DraftTree, ahead

        class Tree(real_tree):
            def __init__(self, vi, ahead):
                world.log.append(("tree", world.n, ahead))
                super().__init__(vi, ahead if force is None else force)

        monkeypatch.setattr(go, "DraftTree", Tree)
        self.w = w

        # -- the result path: the real processor, its side tables stood in for
        monkeypatch.setattr(brp, "release_kv_cache", lambda req, tree, is_insert=True: world.cached.append((req.rid, list(req.output_ids), is_insert)))
        monkeypatch.setattr(brp, "maybe_cache_unfinished_req", lambda *a, **k: None)
        monkeypatch.setattr(brp, "get_server_args", lambda: types.SimpleNamespace(enable_mamba_extra_buffer_lazy=lambda: False))
        monkeypatch.setattr(brp._pdflip_prefill_clock, "note_prefill_finished", lambda *a, **k: None)
        monkeypatch.setattr(brp._formhp_reprefill, "note_prefill_end", lambda *a, **k: None)

        class P(brp.SchedulerBatchResultProcessor):
            def _is_weightless_worker(self): return False
            def _is_form_a_worker(self): return False
            def _maybe_update_reasoning_tokens(self, *a, **k): return None
            def _mamba_prefix_cache_update(self, *a, **k): return None
            def _maybe_collect_routed_experts(self, *a, **k): return None
            def _maybe_collect_indexer_topk(self, *a, **k): return None
            def _maybe_collect_customized_info(self, *a, **k): return None
            def _validate_pp_skip_output_comm(self, *a, **k): return None

        rep = types.SimpleNamespace(num_generated_tokens=0, gen_tokens_total=0, forward_ct_decode=0, report_decode_stats=lambda *a, **k: None,
                                    update_spec_metrics=lambda *a, **k: None, report_prefill_stats=lambda *a, **k: None)
        self.proc = P(is_generation=True, disaggregation_mode=brp.DisaggregationMode.NULL, enable_overlap=True, enable_overlap_mlx=False,
                      server_args=types.SimpleNamespace(disaggregation_decode_enable_offload_kvcache=False, enable_metrics=False, enable_hisparse=False),
                      model_config=types.SimpleNamespace(is_encoder_decoder=False), token_to_kv_pool_allocator=mock.MagicMock(), tree_cache=object(),
                      hisparse_coordinator=None, req_to_token_pool=mock.MagicMock(), decode_offload_manager=None, metrics_collector=mock.MagicMock(), metrics_reporter=rep,
                      draft_worker=None, model_worker=types.SimpleNamespace(on_verify_complete_cpu=lambda *a, **k: None), logprob_result_processor=mock.MagicMock(),
                      output_streamer=types.SimpleNamespace(stream_output=lambda reqs, *a, **k: world.streamed.append([r.rid for r in reqs])),
                      abort_request=lambda *a, **k: None, kv_session_offload=None)

        # -- the scheduler: its real rule and its real barrier over its queue
        self.sched = types.SimpleNamespace(require_mlp_sync=False, result_queue=deque(), model_worker=w, batch_result_processor=self.proc, _formhp_solo=False, chunked_req=None)
        assert go.wire(w, (lambda: Scheduler._advance_pending_grammar(self.sched)) if barrier is True else barrier)

    # -- requests ---------------------------------------------------------------------------------------------------------------------------------------
    def request(self, compiler, rid, want, think=False, limit=70):
        sp = SamplingParams(max_new_tokens=limit, temperature=0)
        sp.normalize(None)
        req = Req(rid=rid, origin_input_text="", origin_input_ids=array("q", [5, 6, 7]), sampling_params=sp, vocab_size=V, eos_token_ids={EOS})
        req.tokenizer, req.want = None, want
        if want is not None:
            g = _automaton(compiler, want)
            if think:
                g = ReasonerGrammarObject(g, THINK_END, allocate_vocab_mask_fn=xb.XGrammarGrammarBackend.allocate_vocab_mask)
                g.maybe_init_reasoning(True)
            req.grammar = g
        return req

    # -- the two forwards -------------------------------------------------------------------------------------------------------------------------------
    def _batch(self, reqs, mode):
        return ScheduleBatch(reqs=list(reqs), forward_mode=mode, spec_algorithm=SpeculativeAlgorithm.EAGLE, return_logprob=False, device="cpu", enable_overlap=True,
                             has_grammar=any(r.grammar for r in reqs), seq_lens=torch.zeros(len(reqs), dtype=torch.int64),
                             sampling_info=types.SimpleNamespace(vocab_size=V, vocab_mask=None))

    def _done(self, tokens, accept=None, stride=None):
        n = self.n
        self.n += 1
        return GenerationBatchResult(next_token_ids=torch.tensor(tokens), copy_done=Ev(self, n), can_run_cuda_graph=False, speculative_num_draft_tokens=stride,
                                     accept_lens=torch.tensor(accept) if accept is not None else None, extend_input_len_per_req=[3] * len(tokens),
                                     extend_logprob_start_len_per_req=[0] * len(tokens))

    def prefill(self, batch):
        first = []
        for r in batch.reqs:
            x = self.model.logits(r.rid, r.want, [])
            if r.grammar is not None:
                row = torch.full((1, WORDS), -1, dtype=torch.int32)
                r.grammar.fill_vocab_mask(row, 0)
                x = torch.where(torch.tensor([_allows(row[0], t) for t in range(V)]), x, torch.tensor(-1e9))
            first.append(int(x.argmax()))
            self.dev[r.rid] = [first[-1]]
        self.log.append(("prefill", self.n))
        return self._done(first)

    def decode(self, batch):
        W, bs = self.W, len(batch.reqs)
        rows = []
        for r in batch.reqs:
            hist, row = list(self.dev[r.rid]), [self.dev[r.rid][-1]]
            for _ in range(W - 1):
                t = self.model.draft(r.rid, r.want, hist)
                row.append(t)
                hist.append(t)
            rows.append(row)

        def logits():
            return torch.stack([self.model.logits(r.rid, r.want, self.dev[r.rid] + rows[i][1:j + 1]) for i, r in enumerate(batch.reqs) for j in range(W)])

        batch.spec_info = types.SimpleNamespace(retrieve_next_token=torch.tensor([[*range(1, W), -1]] * bs), retrieve_next_sibling=torch.full((bs, W), -1),
                                                draft_token=torch.tensor(rows).reshape(-1), grammar=None, fb=types.SimpleNamespace(logits=logits))
        f = self.w._verify_forward(batch)
        x = f.logits_output.next_token_logits
        if f.vocab_mask is not None:
            x = torch.where(torch.tensor([[_allows(m, t) for t in range(V)] for m in f.vocab_mask]), x, torch.tensor(-1e9))
        assert (f.vocab_mask is not None) == any(r.grammar for r in batch.reqs)
        pred, flat, acc = x.argmax(-1).view(bs, W).tolist(), [], []
        for i, r in enumerate(batch.reqs):
            a = 0
            while a < W - 1 and rows[i][a + 1] == pred[i][a]:
                a += 1
            if f.vocab_mask is not None:
                m = f.vocab_mask[i * W:(i + 1) * W].clone()
                self.masks[(r.rid, len(self.dev[r.rid]))] = m
                assert r.grammar is not None or bool((m == -1).all())            # a free request beside a constrained one stays free
            self.dev[r.rid] = self.dev[r.rid] + pred[i][:a + 1]
            flat += pred[i][:a + 1] + [0] * (W - a - 1)
            acc.append(a + 1)
        return self._done(flat, acc, W)

    # -- the overlap loop's order (Scheduler.event_loop_overlap) ------------------------------------------------------------------------------------------
    def serve(self, arrivals, events=None, most=400):
        """``arrivals``: {iteration: [requests]}; ``events``: {iteration: fn}. -> iterations."""
        q, last, running = self.sched.result_queue, None, []

        def pop():
            b, r = q.popleft()
            (self.proc.process_batch_result_prefill if b.forward_mode.is_extend() else self.proc.process_batch_result_decode)(b, r)
            self.log.append(("processed", r.copy_done.n))

        for it in range(most):
            if events and it in events:
                events[it]()
            new = arrivals.get(it) or []
            alive = [r for r in running if not r.finished()]
            batch = self._batch(new, ForwardMode.EXTEND) if new else (self._batch(alive, ForwardMode.DECODE) if alive else None)
            running = alive + new
            sync = Scheduler.is_disable_overlap_for_batch(self.sched, batch, last)
            if sync and q:
                pop()
                if batch is not None and not new:                               # drop_finished_before_launch
                    alive = [r for r in batch.reqs if not r.finished()]
                    batch = self._batch(alive, ForwardMode.DECODE) if alive else None
            if batch is not None:
                q.append((batch.copy(), self.prefill(batch) if new else self.decode(batch)))
            if last is not None and not sync and len(q) > (1 if batch is not None else 0):
                pop()
            last = batch
            if batch is None and not q and not any(k > it for k in arrivals):
                return it
        raise AssertionError("the loop did not end")


def _run(monkeypatch, compiler, on, plan, seed=0, width=4, events=None, **kw):
    """``plan``: [(rid, grammar, iteration, think)]. -> (world, {rid: request})."""
    w = World(monkeypatch, on, width=width, seed=seed, **kw)
    reqs, arrivals = {}, {}
    for rid, want, it, think in plan:
        reqs[rid] = w.request(compiler, rid, want, think=think)
        arrivals.setdefault(it, []).append(reqs[rid])
    w.serve(arrivals, {k: (lambda f=f: f(reqs)) for k, f in (events or {}).items()})
    return w, reqs


def _same(off, on, reqs_off, reqs_on, but=()):
    for rid in reqs_off:
        a, b = reqs_off[rid], reqs_on[rid]
        assert a.finished() and b.finished()
        if rid in but:
            n = min(len(a.output_ids), len(b.output_ids))
            assert list(a.output_ids)[:n] == list(b.output_ids)[:n]
            continue
        assert list(a.output_ids) == list(b.output_ids), rid
        assert type(a.finished_reason) is type(b.finished_reason) and a.finished_len == b.finished_len
    common = [k for k in off.masks if k in on.masks]
    assert common and all(torch.equal(off.masks[k], on.masks[k]) for k in common)
    if not but:
        assert set(off.masks) <= set(on.masks)                                   # every constrained round of the one has its twin in the other


MIX = [("a", "A", 0, False), ("b", "B", 0, False), ("f", None, 0, False), ("late", "A", 5, False), ("later", "B", 9, False)]


@pytest.mark.parametrize("width", [1, 2, 4])
@pytest.mark.parametrize("seed", range(8))
def test_token_for_token_and_mask_for_mask_with_and_without_the_overlap(monkeypatch, compiler, seed, width):
    off, ro = _run(monkeypatch, compiler, False, MIX, seed=seed, width=width)
    on, rn = _run(monkeypatch, compiler, True, MIX, seed=seed, width=width)
    _same(off, on, ro, rn)
    for rid, r in rn.items():
        if r.want and type(r.finished_reason).__name__ == "FINISH_MATCHED_TOKEN":
            doc = json.loads(_text(r.output_ids))
            assert set(doc) == ({"a", "b"} if r.want == "A" else {"kind", "n"}), rid
    assert su.grammar_walk_stats()["unequal"] == 0 and su.grammar_walk_stats()["library"] > 0
    assert sorted(x[:2] for x in off.cached) == sorted(x[:2] for x in on.cached)     # the same rows go into the cache


def test_most_answers_end_by_their_grammar_and_some_inside_an_accepted_run(monkeypatch, compiler):
    """The comparison above must not be one of runs that only ever hit the length limit."""
    ended = inside = 0
    for seed in range(12):
        w, r = _run(monkeypatch, compiler, True, MIX, seed=seed)
        for rid in ("a", "b", "late", "later"):
            ended += type(r[rid].finished_reason).__name__ == "FINISH_MATCHED_TOKEN"
            inside += len(w.dev[rid]) > len(r[rid].output_ids)                       # the card went on behind the end: those tokens were dropped
    assert ended >= 24 and inside >= 6, (ended, inside)


def test_thinking_first_then_the_grammar(monkeypatch, compiler):
    """The operation's own case: the reasoner wrapper counts the think block's tokens (the Python walk), then hands over to the automaton (the library's walk)."""
    plan, ended = [("think", "A", 0, True), ("b", "B", 2, False), ("think2", "B", 4, True)], 0
    for seed in range(6):
        off, ro = _run(monkeypatch, compiler, False, plan, seed=seed)
        on, rn = _run(monkeypatch, compiler, True, plan, seed=seed)
        _same(off, on, ro, rn)
        for rid in ("think", "think2"):
            out = list(rn[rid].output_ids)
            assert out[len(THINKS) - 1] == THINK_END and rn[rid].grammar._is_generation()
            if type(rn[rid].finished_reason).__name__ == "FINISH_MATCHED_TOKEN":
                ended += 1
                assert set(json.loads(_text(out[len(THINKS):]))) == ({"a", "b"} if rid == "think" else {"kind", "n"})
    assert ended >= 6


@pytest.mark.parametrize("seed", range(4))
def test_a_client_that_leaves_in_the_middle_of_its_grammar(monkeypatch, compiler, seed):
    gone = {6: lambda reqs: setattr(reqs["a"], "to_finish", FINISH_ABORT("the client is gone"))}
    off, ro = _run(monkeypatch, compiler, False, MIX, seed=seed, events=gone)
    on, rn = _run(monkeypatch, compiler, True, MIX, seed=seed, events=gone)
    assert type(rn["a"].finished_reason).__name__ in ("FINISH_ABORT", "FINISH_MATCHED_TOKEN")
    _same(off, on, ro, rn, but=("a",))


@pytest.mark.parametrize("width", [2, 4])
def test_a_constrained_request_joins_a_running_free_one_and_ends_before_it(monkeypatch, compiler, width):
    """The batch changes twice under way. Before the join and after the leave the batch is free: no draft copies, no masks, no barrier -- and the free answer is
    the one it would have been alone, whoever sat beside it."""
    joined = 0
    for seed in range(16):
        alone, ra_ = _run(monkeypatch, compiler, True, [("f", None, 0, False)], seed=seed, width=width)
        plan = [("f", None, 0, False), ("s", "A", 6, False)]
        off, ro = _run(monkeypatch, compiler, False, plan, seed=seed, width=width)
        on, rn = _run(monkeypatch, compiler, True, plan, seed=seed, width=width)
        assert list(rn["f"].output_ids) == list(ro["f"].output_ids) == list(ra_["f"].output_ids)
        assert type(rn["f"].finished_reason) is type(ra_["f"].finished_reason) and rn["f"].finished_len == ra_["f"].finished_len
        assert list(rn["s"].output_ids) == list(ro["s"].output_ids)
        log = on.log
        verify = [e[1] for e in log if e[0] == "verify"]
        masked = [e[1] for e in log if e[0] == "masks"]
        if not masked or masked[-1] + 2 > verify[-1]:
            continue                                                             # the free one ended first (or with it) in this seed
        joined += 1
        start = log.index(("prefill", next(e[1] for e in log[1:] if e[0] == "prefill")))
        assert not any(e[0] in ("tree", "masks") for e in log[:start])           # free before the join
        assert masked == list(range(masked[0], masked[-1] + 1))                  # constrained from the join to the leave, without a gap
        assert not any(e[0] in ("tree", "masks") for e in log[log.index(("masks", masked[-1])) + 1:])      # free after it
        free = [n for n in verify if n > masked[-1] + 1]                         # ... and still ahead of the card: launched before the round before it was processed
        assert free and all(log.index(("verify", n)) < log.index(("processed", n - 1)) for n in free)
        assert log.index(("processed", masked[-1])) > log.index(("verify", masked[-1] + 1))                # the leaver's last result came after the next launch: dropped, not lost
        assert on.sched.result_queue == deque() and rn["s"].grammar.finished is True
    assert joined >= 4, joined


def _rounds(log):
    """{round: the order of what happened between its draft copies and its masks}."""
    out, cur = {}, None
    for e in log:
        if e[0] == "tree":
            cur = out.setdefault(e[1], [e[0] + (" ahead" if e[2] else "")])
        elif cur is not None:
            cur.append(e[0])
            if e[0] == "masks":
                cur = None
    return out


def test_on_the_previous_result_is_waited_for_behind_the_launch_off_before_it(monkeypatch, compiler):
    on, _ = _run(monkeypatch, compiler, True, [("a", "A", 0, False)], seed=3)
    r = _rounds(on.log)
    assert len(r) > 5 and all(v == ["tree ahead", "verify", "result", "masks"] for v in r.values()), r
    off, _ = _run(monkeypatch, compiler, False, [("a", "A", 0, False)], seed=3)
    r = _rounds(off.log)
    assert len(r) > 5 and all(v == ["tree", "verify", "masks"] for v in r.values()), r
    i = off.log.index
    assert all(i(("processed", n - 1)) < i(("verify", n)) for n in r) and any(on.log.index(("processed", n - 1)) > on.log.index(("verify", n)) for n in _rounds(on.log))


def test_a_worker_that_does_not_ask_for_the_barrier_keeps_giving_the_overlap_up(monkeypatch):
    monkeypatch.setenv(go.ENV, "1")
    batch = types.SimpleNamespace(spec_algorithm=SpeculativeAlgorithm.EAGLE, has_grammar=True, forward_mode=ForwardMode.DECODE)
    s = types.SimpleNamespace(require_mlp_sync=False, result_queue=deque([1]), _formhp_solo=False, chunked_req=None, model_worker=types.SimpleNamespace())
    rule = lambda: bool(Scheduler.is_disable_overlap_for_batch(s, batch, batch))  # noqa: E731
    assert go.wire(s.model_worker, lambda: 0) is False and rule() is True            # no hook in the worker
    s.model_worker = ew.EAGLEWorkerV2.__new__(ew.EAGLEWorkerV2)
    assert rule() is True                                                            # a worker nobody wired
    assert go.wire(s.model_worker, lambda: 0) is True and rule() is False
    monkeypatch.setenv(go.ENV, "0")
    assert rule() is True                                                            # the switch, at runtime
    batch.has_grammar = False
    assert rule() is False
    assert go.ENV in sw.NAMES
    monkeypatch.delenv(go.ENV)
    assert go.on() is True                                                           # on by default


def test_the_switch_may_change_at_any_moment(monkeypatch, compiler):
    off, ro = _run(monkeypatch, compiler, False, MIX, seed=5)
    flips = {k: (lambda reqs, v=v: monkeypatch.setenv(go.ENV, v)) for k, v in zip(range(2, 60, 3), "0101010101010101010")}
    on, rn = _run(monkeypatch, compiler, True, MIX, seed=5, events=flips)
    _same(off, on, ro, rn)
    # ... also between the scheduler's look and the worker's: the overlap taken, the switch off when the verify asks
    on, rn = _run(monkeypatch, compiler, True, MIX, seed=5, ahead=False)
    assert all(v == ["tree ahead", "verify", "result", "masks"] for v in _rounds(on.log).values())
    _same(off, on, ro, rn)


# ---- one by one ------------------------------------------------------------------------------------------------------------------------------------------
def _queued(world, batch, result):
    world.sched.result_queue.append((batch.copy(), result))
    return world.sched.result_queue[-1][1]


def test_a_prefills_first_token_is_taken_once(monkeypatch, compiler):
    w = World(monkeypatch, True)
    a, f = w.request(compiler, "a", "A"), w.request(compiler, "f", None)
    b = w._batch([a, f], ForwardMode.EXTEND)
    r = _queued(w, b, w.prefill(b))
    assert w.w.grammar_barrier() == 1 and a.grammar.accepted_tokens == [int(r.next_token_ids[0])] and r.grammar_retained_tokens[1] is None
    assert w.w.grammar_barrier() == 0 and len(a.grammar.accepted_tokens) == 1        # asked twice
    w.proc.process_batch_result_prefill(*w.sched.result_queue.popleft())
    assert len(a.grammar.accepted_tokens) == 1 and list(a.output_ids) == a.grammar.accepted_tokens and a.grammar.finished is False


def test_a_chunk_still_in_flight_is_left_to_the_processing(monkeypatch, compiler):
    """Two passes of one prompt in the queue: the middle chunk's token is a placeholder, the last one's is real -- and is not lost."""
    w = World(monkeypatch, True)
    a = w.request(compiler, "a", "A")
    a.inflight_middle_chunks = 1
    b = w._batch([a], ForwardMode.EXTEND)
    _queued(w, b, w._done([0]))
    first = 1 + ord("{") - 32
    _queued(w, b, w._done([first]))
    assert w.w.grammar_barrier() == 0 and a.grammar.accepted_tokens == []
    for _ in range(2):
        w.proc.process_batch_result_prefill(*w.sched.result_queue.popleft())
    assert a.grammar.accepted_tokens == [first] and list(a.output_ids) == [first]


@pytest.mark.parametrize("what", ["retracted", "finished"])
def test_a_request_that_left_is_not_advanced(monkeypatch, compiler, what):
    w = World(monkeypatch, True)
    a = w.request(compiler, "a", "A")
    b = w._batch([a], ForwardMode.DECODE)
    r = _queued(w, b, w._done([1 + ord("{") - 32, 0, 0, 0], [1], 4))
    if what == "retracted":
        a.is_retracted = True
    else:
        a.finished_reason = FINISH_ABORT("gone")
    assert w.w.grammar_barrier() == 0 and a.grammar.accepted_tokens == [] and r.grammar_retained_tokens == [None]
    w.proc.process_batch_result_decode(*w.sched.result_queue.popleft())
    assert a.grammar.accepted_tokens == [] and list(a.output_ids) == []


def test_a_batch_without_a_grammar_is_not_waited_for(monkeypatch, compiler):
    w = World(monkeypatch, True)
    f = w.request(compiler, "f", None)
    b = w._batch([f], ForwardMode.DECODE)
    _queued(w, b, w._done([5, 0, 0, 0], [1], 4))
    assert w.w.grammar_barrier() == 0 and ("result", 0) not in w.log


def test_a_round_the_card_gave_up_enters_no_automaton(monkeypatch, compiler):
    w = World(monkeypatch, True)
    a = w.request(compiler, "a", "A")
    b = w._batch([a], ForwardMode.DECODE)
    _queued(w, b, w._done([1 + ord("{") - 32, 0, 0, 0], [1], 4))

    def give_up():
        raise gw.FormhpGraphWindowAborted("the card gave the round up")

    class Graph:
        accept_round = staticmethod(give_up)

    g = Graph()
    ra.install(g)
    try:
        with pytest.raises(gw.FormhpGraphWindowAborted):
            w.w.grammar_barrier()
        assert a.grammar.accepted_tokens == []
    finally:
        ra.install(None)


def test_a_round_computed_with_another_expert_table_enters_no_automaton(monkeypatch, compiler):
    """formhp_table_gate stands in front of the result's processing -- the barrier reads the tokens before that."""
    from flliper.srt import formhp_table_gate as tg

    class Wrong(RuntimeError):
        pass

    def require_round(end):
        raise Wrong(end)

    w = World(monkeypatch, True)
    a = w.request(compiler, "a", "A")
    b = w._batch([a], ForwardMode.DECODE)
    r = _queued(w, b, w._done([1 + ord("{") - 32, 0, 0, 0], [1], 4))
    tg.install(types.SimpleNamespace(_round_ack=1, expected_fp=b"x", require_round=require_round), lambda: 7)
    try:
        tg.launched(r)
        with pytest.raises(Wrong):
            w.w.grammar_barrier()
        assert a.grammar.accepted_tokens == []
    finally:
        tg.reset_for_tests()


def test_the_mask_goes_up_from_pinned_memory_under_the_capture_gate(monkeypatch):
    plain = xb._allocate_token_bitmask(V, 3)
    assert plain.shape == (3, WORDS) and plain.dtype == torch.int32 and bool((plain == -1).all())
    seen = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(xb, "_gated_pin", lambda ctor, *a, what, **k: (seen.append(what), ctor(*a, **k))[1])
    pinned = xb.XGrammarGrammarBackend.allocate_vocab_mask(V, 3, "cpu")
    assert seen == ["xgrammar_backend.mask"] and torch.equal(pinned, plain)


# ---- mutants ---------------------------------------------------------------------------------------------------------------------------------------------
def test_mutant_without_the_barrier_the_masks_are_a_round_old(monkeypatch, compiler):
    off, ro = _run(monkeypatch, compiler, False, MIX, seed=1)
    try:
        on, rn = _run(monkeypatch, compiler, True, MIX, seed=1, barrier=lambda: 0)
        different = any(list(ro[k].output_ids) != list(rn[k].output_ids) for k in ("a", "b", "late", "later"))
    except AssertionError:
        different = True
    assert different


def test_mutant_tokens_taken_twice(monkeypatch, compiler):
    off, ro = _run(monkeypatch, compiler, False, MIX, seed=1)
    monkeypatch.setattr(brp.SchedulerBatchResultProcessor, "_grammar_kept", staticmethod(lambda result, i: None))
    on, rn = _run(monkeypatch, compiler, True, MIX, seed=1)
    assert any(list(ro[k].output_ids) != list(rn[k].output_ids) for k in ("a", "b", "late", "later"))
