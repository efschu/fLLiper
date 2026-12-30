# SPDX-License-Identifier: Apache-2.0
"""Constrained output token by token (flliper/srt/formhp_grammar_now): where the host rank samples for the others and no speculative worker runs.

Real are the scheduler's loop (``Scheduler.event_loop_overlap``), the worker's forward (``TpModelWorker.forward_batch_generation``), the automaton that lets the thinking pass (``ReasonerGrammarObject``) and the
rounds of DeepSeek-V4.1. A small planner stands in for the scheduler's; its "card" draws what the mask at the moment of the launch lets through and nothing else."""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "pdflip")]
import test_deepseek_v41_ahead_1227 as TA  # noqa: E402  (DeepSeek-V4.1's rounds on a played card)
import test_pdflip_skip_result_now_1001 as SK  # noqa: E402  (the stub scheduler around the real loop)

from flliper.srt import formhp_grammar_now as GN  # noqa: E402
from flliper.srt import rank_role  # noqa: E402
from flliper.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

toy, first_of_equals, torch_forms = TA.toy, TA.first_of_equals, TA.torch_forms                          # (fixtures; the last two for every test)
NS, END, STOP = types.SimpleNamespace, 9, 99
ARGS = NS(rank_role=["host", "worker"], speculative_algorithm=None, weightless_kv_fastlane=False, disable_overlap_schedule=False, enable_pdmux=False, pp_size=1, disaggregation_mode="null")


@pytest.fixture(autouse=True)
def _host_samples(monkeypatch):
    monkeypatch.setattr(rank_role, "_INSTALLED_PLAN", NS(host_rank=0, is_worker=lambda rank: False))
    monkeypatch.setattr(rank_role, "_INSTALLED_RANK", 0)


class Schema:
    """An automaton that wants exactly ``want`` and refuses anything else, as xgrammar does."""

    def __init__(self, want):
        self.want, self.at, self.finished = list(want), 0, False

    def lets(self):
        return self.want[self.at]

    def accept_token(self, token):
        if self.is_terminated() or token != self.want[self.at]:
            raise ValueError(f"token {token} at {self.at} of {self.want}")
        self.at += 1

    def is_terminated(self):
        return self.at == len(self.want)


class Req:
    def __init__(self, rid, prompt, text, grammar=None, thinks=(), most=100):
        self.rid, self.prompt, self.text, self.thinks, self.most, self.to_finish, self.finished_reason = rid, prompt, list(text), list(thinks), most, None, None
        self.grammar, self.inner = grammar, grammar
        if thinks:
            self.grammar = ReasonerGrammarObject(grammar, think_end_id=END)
            self.grammar.maybe_init_reasoning(True)
        self.out, self.drawn, self.read, self.why, self.inflight_middle_chunks = [], 0, 0, None, 0
        self.sampling_params = NS(json_schema="{}" if grammar is not None else None)

    def draws(self):
        """What the card draws in this pass: the model's own text or thoughts, which it has whether or not the host does; and, behind the thoughts, what the mask lets through that is laid now."""
        at, self.drawn = self.drawn, self.drawn + 1
        if self.grammar is None:
            return self.text[at] if at < len(self.text) else STOP
        return self.thinks[at] if at < len(self.thinks) else self.inner.lets()


class Batch(SK._Batch):
    def __init__(self, tag, mode, reqs, chunked=None):
        super().__init__(tag, mode)
        self.reqs, self.chunked_req, self.has_grammar = reqs, chunked, any(r.grammar is not None for r in reqs)
        self.spec_algorithm, self.sampling_info = NS(is_none=lambda: True), NS(grammars=[r.grammar for r in reqs] if self.has_grammar else None)

    def copy(self):
        return Batch(self.tag, self.forward_mode.name, self.reqs, self.chunked_req)


class Loop:
    """One request after the other, as the server for DeepSeek-V4.1 runs (``--max-running-requests 1``): prompts in pieces of ``chunk``, then decode steps until the request is over."""

    def __init__(self, monkeypatch, *reqs, chunk=10):
        from flliper.srt.managers import scheduler as sch

        self.queue, self.ev, self.chunk, self.run, self.now, self.n = list(reqs), [], chunk, None, [], 0
        real = sch.Scheduler.event_loop_overlap

        def loop(s):
            self.s = s
            s.chunked_req, s.require_mlp_sync, s.server_args, s.waiting_queue = None, False, ARGS, []
            s.get_next_batch_to_run, s.run_batch, s.process_batch_result = self.plan, self.launch, self.result
            real(s)

        monkeypatch.setattr(sch.Scheduler, "event_loop_overlap", loop)
        SK._drive(monkeypatch, [])

    def plan(self, running_batch=None, last_batch=None):
        s = self.s
        if self.run is not None and self.run.why:
            self.run = None
        if self.run is None and self.queue:
            self.run = self.queue.pop(0)
        r, s.chunked_req = self.run, None
        if r is None:
            s.gracefully_exit = True
            return NS(running_batch=None, batch_to_run=None)
        self.n += 1
        if r.read < r.prompt:
            r.read = min(r.prompt, r.read + self.chunk)
            if r.read < r.prompt:
                s.chunked_req, r.inflight_middle_chunks = r, r.inflight_middle_chunks + 1
            return NS(running_batch=None, batch_to_run=Batch(f"P{self.n}({r.rid})", "EXTEND", [r], s.chunked_req))
        return NS(running_batch=None, batch_to_run=Batch(f"D{self.n}({r.rid})", "DECODE", [r]))

    def launch(self, b):
        r, = b.reqs
        assert r.why is None, "a step for a request that is over"
        middle, had = b.chunked_req is r, b.has_grammar
        GN.before_pass(self.s, b)                                                        # (as run_batch does)
        assert GN.samples_now(b) == b.has_grammar == had, "a token it hangs on is still under way"
        self.ev.append(f"run:{b.tag}")
        return NS(delay_sample_func=None, token=None if middle else r.draws())

    def result(self, b, got):
        self.ev.append(f"result:{b.tag}")
        r, = b.reqs
        if got.token is None:
            r.inflight_middle_chunks -= 1
            return
        if r.why:
            return
        r.out.append(got.token)
        r.why = r.to_finish or ("length" if len(r.out) >= r.most else "stop" if got.token == STOP else None)
        if r.grammar is not None:
            r.grammar.accept_token(got.token)                                        # raises where the mask was not the one behind the token before
            r.why = r.why or ("schema" if r.grammar.is_terminated() else None)
        if getattr(r, "leaves_at", None) == len(r.out):
            r.to_finish = "abort"


def orders(ev, rid):
    return [e for e in ev if f"({rid})" in e]


def test_every_token_is_asked_of_the_automaton_behind_the_token_before_it(monkeypatch):
    """A long prompt in pieces, thinking, the schema, its own end; then a request without a grammar in the overlap it always had. RED before: the second token is drawn by the mask of the first."""
    a = Req("a", 25, "", Schema([1, 2, 3, 4]), thinks=[5, 6, END])
    b = Req("b", 8, [7, 7, 7])
    lo = Loop(monkeypatch, a, b)
    assert a.out == [5, 6, END, 1, 2, 3, 4] and a.why == "schema" and b.out == [7, 7, 7, STOP]
    ev = orders(lo.ev, "a")
    assert ev[:4] == ["run:P1(a)", "run:P2(a)", "result:P1(a)", "run:P3(a)"], "the pieces of a prompt go one behind the other, as ever"
    steps = ev[ev.index("run:P3(a)"):]
    assert [e for e in steps if e.startswith("run")] == [e.replace("result", "run") for e in steps if e.startswith("result") and "P2" not in e]
    assert all(e.startswith("result") for e in steps[steps.index("run:D4(a)") + 1::2]), "one step, its result, the next step"
    own = orders(lo.ev, "b")
    assert own[1].startswith("run"), "without a grammar the next step is launched beside the last one's result"


@pytest.mark.parametrize("end", ["schema", "length", "abort", "inside the thinking"])
def test_however_it_ends_nobody_computes_for_it_any_more(monkeypatch, end):
    """(``Loop.launch`` refuses a step for a request that is over.)"""
    r = Req("a", 5, "", Schema([1, 2, 3, 4, 5]), thinks=[5, END], most={"length": 4, "inside the thinking": 1}.get(end, 100))
    if end == "abort":
        r.leaves_at = 3
    after = Req("c", 5, "", Schema([4, 3]))
    Loop(monkeypatch, r, after)
    assert r.out == {"schema": [5, END, 1, 2, 3, 4, 5], "length": [5, END, 1, 2], "abort": [5, END, 1, 2], "inside the thinking": [5]}[end]
    assert after.out == [4, 3] and after.why == "schema", "the next request's automaton is its own"


def test_who_waits_gets_nothing_of_it(monkeypatch):
    a, b, c = Req("a", 5, "", Schema([1, 2])), Req("b", 25, [8, 8]), Req("c", 5, "", Schema([3]))
    Loop(monkeypatch, a, b, c)
    assert (a.out, b.out, c.out) == ([1, 2], [8, 8, STOP], [3])


def test_other_servers_are_left_alone(monkeypatch):
    r, plain = Req("a", 5, "", Schema([1])), Req("b", 5, [1])
    s, step = NS(server_args=ARGS, result_queue=[]), Batch("D", "DECODE", [r])
    assert GN.applies(step) and GN.at_once(s, step) and not GN.applies(Batch("D", "DECODE", [plain])) and not GN.applies(None)
    step.spec_algorithm, s.server_args = NS(is_none=lambda: False), NS(**{**vars(ARGS), "speculative_algorithm": "NEXTN"})
    GN.before_pass(s, step)
    assert not GN.at_once(s, step) and not GN.samples_now(step) and step.has_grammar, "a speculative worker has a way of its own"
    step, s.server_args = Batch("D", "DECODE", [r]), NS(**{**vars(ARGS), "rank_role": None})
    monkeypatch.setattr(rank_role, "_INSTALLED_PLAN", None)
    GN.before_pass(s, step)
    assert not GN.at_once(s, step) and not GN.samples_now(step) and step.has_grammar and r.to_finish is None, "every rank samples for itself: the delayed sample, as before"


@pytest.mark.parametrize("queue,middle,goes_on,fine", [
    ([], 0, False, True), (["D"], 0, False, False),                                      # behind everything; beside the token before it
    (["P"], 1, False, True), (["P", "P"], 2, False, True),                               # the last piece of a prompt beside those in its middle
    (["P", "P"], 1, False, False),                                                       # ... a step beside the last piece: its token is missing, whoever's result is there
    (["P"], 2, True, True), ([], 1, True, True)])                                        # a piece in the middle, which is counted itself
def test_a_token_still_under_way_is_seen(queue, middle, goes_on, fine):
    """The mask would be the wrong one: its request ends with an error, the one beside it goes on, the pass is computed without a grammar."""
    r, other = Req("a", 25, "", Schema([1])), Req("b", 5, [1])
    r.inflight_middle_chunks = middle
    mode = {"D": "DECODE", "P": "EXTEND"}
    s = NS(server_args=ARGS, chunked_req=r if goes_on else None, result_queue=[(Batch("o", "DECODE", [other]), None)] + [(Batch(q, mode[q], [r]), None) for q in queue])
    step = Batch("X", "EXTEND" if goes_on else "DECODE", [r, other])
    setattr(step, GN.NOW, True)                                                          # (what the pass before was told does not count)
    GN.before_pass(s, step)
    assert GN.samples_now(step) == step.has_grammar == (step.sampling_info.grammars is not None) == fine
    assert (r.to_finish is None) == (r.grammar is not None) == fine and other.to_finish is None


# ---------------------------------------------------------------------------------------------------------------------- the worker
def worker(monkeypatch, batch, grammars, prefill_only=False):
    from flliper.srt.managers import tp_worker as W

    sent, drawn = [], []
    fb = NS(apply_deprecated_skip_attn_backend_init=lambda x: None, sampling_info=NS(grammars=grammars), is_prefill_only=prefill_only, seq_lens=torch.tensor([3]), input_ids=torch.tensor([1]), return_logprob=False)
    monkeypatch.setattr(W.ForwardBatch, "init_new", staticmethod(lambda b, runner: fb))
    monkeypatch.setattr(W, "broadcast_pyobj", lambda data, *a, **k: sent.append(data))
    from flliper.srt import formhp_graph_window as GW
    from flliper.srt.pdflip import extend_trim

    monkeypatch.setattr(GW, "late_switch", lambda *a: None), monkeypatch.setattr(extend_trim, "before_extend", lambda *a: None)
    runner = NS(forward=lambda f, pp_proxy_tensors=None: NS(logits_output=NS(next_token_logits=torch.zeros(1, 4)), can_run_graph=False, expert_distribution_metrics=None, routed_experts_output=None,
                                                            indexer_topk_output=None), sample=lambda lo, f: drawn.append(f.sampling_info.grammars) or torch.tensor([7]))
    me = NS(model_runner=runner, is_dllm=lambda: False, pp_group=NS(is_last_rank=True), enable_overlap=True, enable_spec=False, set_hicache_consumer=lambda i: None, tp_size=1, pp_rank=0, tp_rank=0,
            world_group=NS(cpu_group=None, ranks=[0]), server_args=NS(weightless_kv_head_rank=0))
    batch.hicache_consumer_index = 0
    return W.TpModelWorker.forward_batch_generation(me, batch), sent, drawn


@pytest.mark.parametrize("prefill_only", [False, True])
def test_the_worker_samples_in_the_forward_and_tells_the_other_ranks(monkeypatch, prefill_only):
    """RED before: sampled, but without the grammar. A request of no tokens (the common beginning of several answers) draws one too: its automaton takes no dummy."""
    r = Req("a", 5, "", Schema([1]))
    b = Batch("D", "DECODE", [r])
    GN.before_pass(NS(server_args=ARGS, result_queue=[]), b)
    got, sent, drawn = worker(monkeypatch, b, [r.grammar], prefill_only)
    assert got.delay_sample_func is None and got.next_token_ids.tolist() == [7] and sent == [[7]] and drawn == [[r.grammar]], "... by its grammar"


# ------------------------------------------------------------------------------------------------------------------- DeepSeek-V4.1
@TA.played
def test_one_token_a_round_under_a_grammar_and_the_drafts_are_back_behind_it(toy):
    """The same answer as without one; the drafter reads on, so that the next request, or the same text gone on with, has its proposals at once."""
    x = TA.Served(toy, 6, 0.9, filed=True)
    s, ids = x.s, TA.text_of(37, 6)
    x.answer(ids, 40)
    st, token = x.prompt(ids)
    s._states[0], judge = st, TA.Judge(x, ids + [token])
    size = []
    for i in range(39):
        info = NS(grammars=[object()]) if i < 15 else NS(grammars=None)
        fb = NS(req_pool_indices=torch.tensor([0]), positions=torch.tensor([37 + i]), input_ids=torch.tensor([token]), sampling_info=info)
        have = s.decode_answer(fb)
        if have is None:
            s.before_decode_replay(fb)
            size.append((i, len(s._round[1])))
            have = s._round_step(s.decode_graph_rung_for(fb), None)
            x.card.passed.clear()
        token = int(have.next_token_logits.argmax())
        judge.says(token)
    under, behind = [n for i, n in size if i < 15], [n for i, n in size if i >= 15]
    assert under == [1] * 15 and max(behind) > 1 and sum(behind) / len(behind) > 2.0


def test_a_request_with_a_grammar_is_never_computed_ahead():
    from flliper.srt import formhp_rounds_ahead as RA

    s = NS(grammars=None, vocab_mask=None)
    assert RA.not_plain(NS(reqs=[NS(grammar=object())], sampling_info=s, has_grammar=True)) == "grammar", "from its first step on, in its thinking too"


# ------------------------------------------------------------------------------------------------------------------- its tool calls
def test_a_forced_call_is_json_and_a_free_one_is_the_model_s_own():
    """V3.2's tag names around a JSON body, which the format inherited: this model does not write them and its parser does not read them."""
    from flliper.srt.entrypoints.openai.protocol import Function, Tool
    from flliper.srt.function_call.function_call_parser import FunctionCallParser

    f = dict(name="get_weather", description="", parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]})
    free, strict = (Tool(type="function", function=Function(**f, strict=x)) for x in (False, True))
    p = FunctionCallParser([strict], "deepseekv41")
    assert p.get_structure_constraint("auto") is None and FunctionCallParser([free], "deepseekv41").get_structure_constraint("auto") is None
    for t in (free, strict):
        kind, schema = FunctionCallParser([t], "deepseekv41").get_structure_constraint("required")
        assert kind == "json_schema" and schema["type"] == "array"
    assert not p.detector.supports_structural_tag()
    assert FunctionCallParser([strict], "deepseekv4").detector.supports_structural_tag(), "V4 keeps its own"
