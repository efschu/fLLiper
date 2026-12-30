# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ROUNDS-AHEAD in the REAL event loop over the real result functions, the real streamer and the real abort (the harness of test_formhp_first_token_at_once_1224): a model that launches its
rounds one behind the other (scripted here, models/deepseek_v41_ahead there) hands out every token once and in order, and wherever somebody else gets the card -- a prompt's pass, the server at rest --
no round of it is on the card any more.
* the answer ends by its length, its end token, a stop word, the asker's going away, with a round ahead or without;
* a second question behind it, and one the scheduler has to sample itself in between;
* every request's rounds read its own strength of the server's projection;
* Mutant: a loop that never looks whether the request is over."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import contextlib
import os
import sys
import types
from array import array

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pdflip"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_formhp_first_token_at_once_1224 import Loop
from test_formhp_output_first_1223 import PROMPT

from flliper.srt import formhp_rounds_ahead as RA
from flliper.srt import projection as prj
from flliper.srt.environ import envs
from flliper.srt.managers import scheduler as sch
from flliper.srt.managers.overlap_utils import FutureMap, resolve_forward_inputs
from flliper.srt.managers.scheduler_components.batch_result_processor import SchedulerBatchResultProcessor as Real
from flliper.srt.model_executor.forward_batch_info import ForwardMode
from flliper.srt.speculative.spec_info import SpeculativeAlgorithm

SIZES = (3, 1, 2, 5, 1, 1, 4, 2)                       # tokens that stand, round after round


class Card:
    """The model's half: rounds of :data:`SIZES` tokens over a script; one more is out as soon as the first token of the last is asked for, unless the answer ends with it."""

    def __init__(self, x):
        self.x, self.busy, self.end, self.hooks, self.rounds, self.asked, self.landed, self.look = x, False, None, None, 0, [], 0, lambda r: None

    def begin(self, st, hooks):
        assert not self.busy
        self.st, self.hooks, self.base, self.n, self.i = st, hooks, None, 0, 0

    def token(self, at, token):
        prompt, first, rest = self.x.talks[self.hooks.req.rid]
        whole = [first] + [t for r in rest for t in r]
        k = at - len(prompt)
        assert whole[k] == token, (k, token)           # the token of this step, as it was said
        self.asked.append((self.hooks.req.rid, k)), self.look(self.hooks.req)
        if self.base is None or k == self.base + self.n:
            self.base, self.n, self.i = k, SIZES[self.i % len(SIZES)], self.i + 1
            self.busy, self.rounds, self.end = False, self.rounds + 1, self.rounds + 1      # the round is over: its tokens are named
            said = whole[k + 1: k + 1 + self.n]
            self.busy = not self.hooks.ends(said, at + self.n)
        return whole[k + 1]

    def land(self, hold=False):                        # (hold: the next tokens may be kept over a prompt. This one computes them again)
        self.landed += self.busy
        self.busy = False

    def take_back(self):
        """Somebody else computes the next tokens: nothing was held back here."""


class Talk(Loop):
    def __init__(self, monkeypatch, talks, sampled=(), **opts):
        self.still = 0
        super().__init__(monkeypatch, True, True, talks, **opts)
        s, self.sampled = self.s, sampled
        self.card = Card(self)
        model = types.SimpleNamespace(rounds_ahead=self.card, _round=None, _states={}, fixed=types.SimpleNamespace(ctx=100000))
        s.tp_worker = types.SimpleNamespace(model_runner=types.SimpleNamespace(model=model, decode_cuda_graph_runner=None, war_fastpath_read_done_event=None))
        s.forward_stream_ctx, s.future_map = contextlib.nullcontext(), FutureMap(torch.device("cpu"), SpeculativeAlgorithm.NONE, types.SimpleNamespace(req_to_token=torch.zeros((64, 8), dtype=torch.int32)))
        s.__dict__.update({RA.HELD: None, RA.NONE: None})
        s.on_idle = self._rest
        self.model, self.scheduled = model, 0

    def _plan(self, running_batch=None, last_batch=None):
        p = super()._plan(running_batch=running_batch, last_batch=last_batch)
        if self.s.gracefully_exit and self.still < 2:                              # the server stays up behind the last answer
            self.still, self.s.gracefully_exit = self.still + 1, False
        return p

    def _rest(self):
        assert not self.card.busy, "at rest with a round on the card"
        self.events.append("rest")

    def _run(self, b):
        if not b.forward_mode.is_decode():
            b.sampling_info, r = None, b.reqs[0]
            assert RA.step(self.s, b) is None and not self.card.busy, "a prompt's pass with a round on the card"
            self.model._states[int(r.req_pool_idx or 0)] = object()
            out = super()._run(b)
            self.model._states[int(r.req_pool_idx)] = object()
            self.s.future_map.output_tokens_buf[int(r.req_pool_idx)] = int(out.next_token_ids[0])
            return out
        r, b.forward_mode = b.reqs[0], ForwardMode.DECODE
        b.seq_lens_cpu, b.return_logprob, b.input_ids = torch.tensor([len(r.origin_input_ids) + len(r.output_ids)]), False, None
        info = types.SimpleNamespace(grammars=None, vocab_mask=None, has_custom_logit_processor=False, logit_bias=object() if r.rid in self.sampled else None, penalizer_orchestrator=None,
                                     acc_additive_penalties=None, acc_scaling_penalties=None, sampling_seed=None)
        b.sampling_info = info
        out = RA.step(self.s, b)
        if out is None:
            self.scheduled += 1
            assert r.rid in self.sampled and not self.card.busy
            return super()._run(b)
        assert out.next_token_ids.shape == (1,) and out.copy_done is None and RA.at_once(out)
        self.events.append(f"run:{b.tag}")
        end = len(r.origin_input_ids) + len(r.output_ids)
        self.w._write(r, end, r.mamba_last_track_seqlen)
        return out

    def _result(self, b, res):
        if not RA.at_once(res):
            return super()._result(b, res)
        self.events.append(f"process:{b.tag}")
        r, proc = b.reqs[0], self.w.proc
        r.full_untruncated_fill_ids = array("q", list(r.origin_input_ids) + list(r.output_ids) + res.next_token_ids.tolist())
        with pytest.MonkeyPatch.context() as mp:                                   # (the harness has a short cut there for its own results)
            mp.setattr(type(proc), "_normalize_decode_outputs", Real._normalize_decode_outputs)
            proc.process_batch_result_decode(b, res)


def talk(first, n, prompt=PROMPT):
    return (prompt, first, [[first + 1 + i] for i in range(n)])


ENDS = {"length": (dict(new=9), 9), "length, one": (dict(new=2), 2), "end token": (dict(eos=9006), 7), "stop token": (dict(stop_ids=[9004]), 5), "stop word": (dict(stop="fg"), 7), "stop word at a round's end": (dict(stop="de"), 5)}


@pytest.mark.parametrize("why", list(ENDS))
def test_every_token_once_and_the_card_at_rest_behind_it(monkeypatch, why):
    opts, n = ENDS[why]
    x = Talk(monkeypatch, {"a": talk(9000, 40)}, **opts).go()
    assert x.tokens("a") == [9000 + i for i in range(n)] and x.ends("a").count(True) == 1 and x.ends("a")[-1] is True and x.reqs["a"].req_pool_idx is None
    p, u = [e[8:] for e in x.events if e.startswith("process:")], [e[4:] for e in x.events if e.startswith("run:")]
    assert p == u and len(u) == n, (p, u)                                          # a step a token, none for an answer that is over
    for e in u:
        assert x.events.index(f"process:{e}") < next((i for i, v in enumerate(x.events) if v == "recv" and i > x.events.index(f"run:{e}")), 10 ** 9)      # taken over in its own iteration
    assert x.card.asked == [("a", i) for i in range(n - 1)] and not x.card.busy
    assert x.card.landed == (1 if "word" in why else 0) and "rest" in x.events     # only what ids and counts do not tell runs one round too many
    assert x.w.all_back()


def test_the_asker_leaves(monkeypatch):
    x = Talk(monkeypatch, {"a": talk(9000, 40)}, leaves_at="a").go()
    r = x.reqs["a"]
    assert r.finished() and r.finished_reason.to_json()["type"] == "abort" and x.ends("a").count(True) == 1 and not x.card.busy and x.w.all_back()
    got = x.tokens("a")
    assert got == [9000 + i for i in range(len(got))] and 1 <= len(got) <= 3


def in_turn(x):
    """A server for one request at a time: the next one comes when the last is over."""
    waiting, plan = list(x.waiting), x.s.get_next_batch_to_run
    x.waiting[:] = waiting[:1]

    def one_by_one(running_batch=None, last_batch=None):
        if not x.waiting and all(r.finished() for r in waiting[: len(x.turn)]) and len(x.turn) < len(waiting):
            x.waiting.append(waiting[len(x.turn)])
        return plan(running_batch=running_batch, last_batch=last_batch)

    x.s.get_next_batch_to_run = one_by_one
    return x


def test_every_request_s_rounds_read_its_own_strength(monkeypatch):
    """The recorded rounds read the strength from a buffer (flliper.srt.projection): it is the request's own from its first round on, and it changes while no round is on the card."""
    want = {"a": 1.0, "b": 0.0, "c": 0.25, "d": 0.25}
    x = in_turn(Talk(monkeypatch, {r: talk(9000 + 100 * i, 40, [500 * (i + 1) + k for k in range(20 + i)]) for i, r in enumerate(want)}))
    prj.reset_for_tests()
    rt = prj._RT[0] = prj.Runtime(types.SimpleNamespace(layers=[]), {}, "cpu")
    try:
        seen, write = [], rt.write_seats

        def writes(scales):
            assert rt.holds(scales) or not x.card.busy, "a strength written under a round"
            write(scales)

        rt.write_seats, x.card.look = writes, lambda r: seen.append((r.rid, float(rt.seats[0])))
        for r, s in want.items():
            x.reqs[r].projection_scale, x.reqs[r].sampling_params.max_new_tokens = s, 9
        x.go()
    finally:
        prj.reset_for_tests()
    assert seen == [(r, s) for r, s in want.items() for _ in range(8)] and rt.counts["seat_writes"] == 3 and all(len(x.tokens(r)) == 9 for r in want)


def test_one_behind_the_other_and_one_the_scheduler_samples(monkeypatch):
    other = [500 + i for i in range(33)]
    for sampled in ((), ("b",), ("a",), ("a", "c")):
        with pytest.MonkeyPatch.context() as mp:
            RA.COUNT.clear()
            x = Talk(mp, {"a": talk(9000, 40), "b": talk(9100, 90, other), "c": talk(9200, 80, other[:20])}, sampled=sampled, stop="hij")
            for r in ("b", "c"):
                x.reqs[r].sampling_params.max_new_tokens = 12
            in_turn(x).go()
            assert x.tokens("a") == [9000 + i for i in range(10)] and all(x.tokens(r) == [f + i for i in range(12)] for r, f in (("b", 9100), ("c", 9200))), sampled
            assert not x.card.busy and x.w.all_back() and {r for r, _k in x.card.asked} == {"a", "b", "c"} - set(sampled) and bool(x.scheduled) == bool(sampled)
            assert RA.COUNT == {k: v for k, v in (("ahead", 3 - len(sampled)), ("logit processor or bias", len(sampled))) if v}


def test_switched_off_the_scheduler_does_it_all(monkeypatch):
    monkeypatch.setenv(RA.ENV, "0")
    x = Talk(monkeypatch, {"a": talk(9000, 40)}, sampled=("a",), new=10).go()
    assert x.tokens("a") == [9000 + i for i in range(10)] and not x.card.asked


class WholeCard(Card):
    """... that hands over all tokens of a round at once, to every conversation that decodes."""

    def begin(self, states, hooks):
        assert not self.busy and isinstance(states, list) and len(states) == len(hooks.reqs)
        self.states, self.hooks, self.i = states, hooks, 0

    def only(self, states, hooks):
        self.kept = getattr(self, "kept", 0) + 1
        self.states, self.hooks = states, hooks

    def round(self, asked):
        out, on = [], False
        assert len(asked) == len(self.hooks.reqs)
        self.row_by_row()
        for i, (r, (at, token)) in enumerate(zip(self.hooks.reqs, asked)):
            prompt, first, rest = self.x.talks[r.rid]
            whole = [first] + [t for q in rest for t in q]
            k = at - len(prompt)
            assert whole[k] == token, (r.rid, k, token)
            n = SIZES[(self.rounds + i) % len(SIZES)]
            out.append(whole[k + 1: k + 1 + n])
            self.asked.append((r.rid, k)), self.look(r)
            on |= not self.hooks.ends(out[-1], at + n, i)
        self.rounds, self.end, self.busy = self.rounds + 1, self.rounds + 1, on
        return out


    def row_by_row(self):
        """In front of a launch: whose each row is."""


class WholeTalk(Talk):
    """The lists of slots are in host RAM (mem_cache/host_lists): a step takes a round, for every request."""

    def __init__(self, monkeypatch, talks, **opts):
        super().__init__(monkeypatch, talks, **opts)
        self.card, self.more = WholeCard(self), []
        self.model.rounds_ahead, self.model.rounds_over = self.card, lambda: None
        self.s.tree_cache = self.w.cache                                            # (a round is as wide as there are slots: formhp_rounds_ahead.Decode._slots)
        monkeypatch.setattr(RA.host_lists, "here", lambda pool: True)
        monkeypatch.setattr(RA.host_lists, "more", lambda batch, counts: self.more.append((batch, counts)))

    def _run(self, b):
        if not b.forward_mode.is_decode():
            return super()._run(b)
        b.forward_mode, b.return_logprob, b.input_ids = ForwardMode.DECODE, False, None
        b.seq_lens_cpu = torch.tensor([len(r.origin_input_ids) + len(r.output_ids) for r in b.reqs])
        b.sampling_info = types.SimpleNamespace(grammars=None, vocab_mask=None, has_custom_logit_processor=False, logit_bias=object() if any(r.rid in self.sampled for r in b.reqs) else None,
                                                penalizer_orchestrator=None, acc_additive_penalties=None, acc_scaling_penalties=None, sampling_seed=None)
        out = RA.step(self.s, b)
        self.events.append(f"run:{b.tag}")
        if out is None:                                                             # the scheduler's own sampling: one token each
            self.scheduled += 1
            b.prefill_input_ids_cpu, b.enable_overlap, b.req_pool_indices = None, True, torch.tensor([int(r.req_pool_idx) for r in b.reqs])
            resolve_forward_inputs(b, self.s.future_map)
            assert b.input_ids.tolist() == [r.output_ids[-1] for r in b.reqs], "it would go on from another token"
            assert not self.card.busy
            tokens = []
            for r in b.reqs:
                prompt, first, rest = self.talks[r.rid]
                tokens.append([([first] + [t for q in rest for t in q])[len(r.output_ids)]])
            logits = types.SimpleNamespace(customized_info=None, hidden_states=None)
            out = types.SimpleNamespace(delay_sample_func=None, copy_done=None, routed_experts_output=None, indexer_topk_output=None, logits_output=logits, can_run_cuda_graph=False,
                                        next_token_ids=torch.tensor([t[0] for t in tokens]), num_correct_drafts=0, num_block_accept_tokens=None, num_cap_tokens=None, speculative_num_draft_tokens=None)
            out.__dict__[RA.AT_ONCE] = True                                         # (as a batch with a grammar: formhp_grammar_now)
            self.s.future_map.stash_bonus_tokens(b.req_pool_indices, out.next_token_ids)      # (as every step the scheduler samples)
        else:
            tokens = RA.tokens_of(out)
            assert self.more[-1][1] == [len(t) - 1 for t in tokens] and out.next_token_ids.tolist() == [t[-1] for t in tokens] and out.num_correct_drafts == sum(self.more[-1][1])
        for r, t in zip(b.reqs, tokens):
            self.turn[r.rid] += 1                                                   # (who comes later comes behind some of these)
            self.w._write(r, len(r.origin_input_ids) + len(r.output_ids) + len(t) - 1, r.mamba_last_track_seqlen)
        self.now = tokens
        return out

    def _result(self, b, res):
        if not b.forward_mode.is_decode():
            return super()._result(b, res)
        self.events.append(f"process:{b.tag}")
        for r, t in zip(b.reqs, self.now):
            r.full_untruncated_fill_ids = array("q", list(r.origin_input_ids) + list(r.output_ids) + list(t))
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(type(self.w.proc), "_normalize_decode_outputs", Real._normalize_decode_outputs)
            self.w.proc.process_batch_result_decode(b, res)


@pytest.mark.parametrize("why", list(ENDS))
def test_a_round_a_step(monkeypatch, why):
    """All tokens of a round at once: the same answer in fewer steps, and nothing of what the round computed behind its end."""
    opts, n = ENDS[why]
    x = WholeTalk(monkeypatch, {"a": talk(9000, 40)}, **opts).go()
    assert x.tokens("a") == [9000 + i for i in range(n)] and x.ends("a").count(True) == 1 and x.ends("a")[-1] is True and x.reqs["a"].req_pool_idx is None
    assert len(x.card.asked) < n - 1 or n <= 3
    assert not x.card.busy and "rest" in x.events and x.w.all_back()


def test_several_decode_together_and_leave_one_by_one(monkeypatch):
    others = [[500 * i + k for k in range(20 + i)] for i in (1, 2)]
    x = WholeTalk(monkeypatch, {"a": talk(9000, 40), "b": talk(9100, 90, others[0]), "c": talk(9200, 80, others[1])}, new=10)
    for r, n in (("b", 25), ("c", 17)):
        x.reqs[r].sampling_params.max_new_tokens = n
    x.go()
    for r, first, n in (("a", 9000, 10), ("b", 9100, 25), ("c", 9200, 17)):
        assert x.tokens(r) == [first + i for i in range(n)] and x.ends(r).count(True) == 1, r
    assert x.card.kept == 2 and x.card.landed == 0 and not x.card.busy and x.w.all_back()          # (who leaves takes no round of the others with him)


def test_every_row_has_the_strength_of_its_own_request(monkeypatch):
    """Requests of both names of the server in one round: what its rows read is written in front of its launch, row by row, and by nobody else while the round is on the card."""
    x = WholeTalk(monkeypatch, {"a": talk(9000, 60), "b": talk(9100, 90, [500 + i for i in range(33)])}, new=20)
    x.reqs["a"].projection_scale, x.reqs["b"].projection_scale = 0.0, 1.0
    x.reqs["b"].sampling_params.max_new_tokens = 30
    prj.reset_for_tests()
    rt = prj._RT[0] = prj.Runtime(types.SimpleNamespace(layers=[]), {}, "cpu")
    seen, stood = [], []

    def rows():
        if stood:
            assert rt.seats[: len(stood[-1])].tolist() == stood[-1], "written over since the last launch"
        whose = [0, 0, 0, 1, 1] if len(x.card.hooks.reqs) == 2 else [0] * 4
        x.card.hooks.rows(whose)
        stood.append([x.card.hooks.reqs[i].projection_scale for i in whose])
        assert rt.seats[: len(whose)].tolist() == stood[-1]
        seen.append(len(x.card.hooks.reqs))

    x.card.row_by_row = rows
    try:
        x.go()
    finally:
        prj.reset_for_tests()
    assert {1, 2} == set(seen) and [0.0] * 3 + [1.0] * 2 in stood and stood[-1] == [1.0] * 4 and len(x.tokens("a")) == 20 and len(x.tokens("b")) == 30


def test_one_with_a_grammar_among_them(monkeypatch):
    """While it decodes the scheduler samples for all of them; behind it their rounds go ahead again."""
    other = [500 + i for i in range(33)]
    x = WholeTalk(monkeypatch, {"a": talk(9000, 60), "b": talk(9100, 90, other)}, sampled=("b",), new=30)
    x.reqs["b"].sampling_params.max_new_tokens = 7
    x.go()
    assert x.tokens("a") == [9000 + i for i in range(30)] and x.tokens("b") == [9100 + i for i in range(7)]
    assert x.scheduled == 6 and {r for r, _k in x.card.asked} == {"a"} and not x.card.busy and x.w.all_back()


def test_one_with_a_grammar_comes_while_another_decodes(monkeypatch):
    """The other's rounds have run ahead so far: the scheduler goes on from the last of their tokens, not from the one it sampled itself last, behind the prompt."""
    x = WholeTalk(monkeypatch, {"a": talk(9000, 60), "b": talk(9100, 90, [500 + i for i in range(33)])}, sampled=("b",), new=30, later=("b",))
    x.reqs["b"].sampling_params.max_new_tokens = 7
    x.go()
    assert x.tokens("a") == [9000 + i for i in range(30)] and x.tokens("b") == [9100 + i for i in range(7)]
    assert x.scheduled == 6 and [k for r, k in x.card.asked if r == "a"][0] == 0 and not x.card.busy


def test_mutant_rounds_that_leave_no_token_behind(monkeypatch):
    monkeypatch.setattr(RA.Decode, "_leave_tokens", lambda self: None)
    with pytest.raises(AssertionError, match="it would go on from another token"):
        test_one_with_a_grammar_comes_while_another_decodes(monkeypatch)


def test_whole_rounds_switched_off(monkeypatch):
    """A request alone gets its tokens one a step then; the switch is read for the next request."""
    monkeypatch.setenv(RA.ENV_WHOLE, "0")
    assert not RA.whole_on()
    x = Talk(monkeypatch, {"a": talk(9000, 40)}, new=9)
    monkeypatch.setattr(RA.host_lists, "here", lambda pool: True)
    x.go()
    assert x.tokens("a") == [9000 + i for i in range(9)] and len(x.card.asked) == 8


def test_mutant_a_loop_that_never_looks_whether_the_request_is_over(monkeypatch):
    src = open(sch.__file__, encoding="utf-8").read()
    a = src.index("    def event_loop_overlap(self):")
    body = src[a:src.index("    def is_disable_overlap_for_batch(", a)]
    line = "            _formhp_rounds_ahead.behind(self, batch)"
    assert body.count(line) == 1
    x = Talk(monkeypatch, {"a": talk(9000, 40)}, stop="fg")
    ns = dict(vars(sch))
    exec("class M:\n" + body.replace(line, "            pass"), ns)
    with envs.FLLIPER_ENABLE_STRICT_MEM_CHECK_DURING_BUSY.override(0):
        with pytest.raises(AssertionError, match="at rest with a round on the card"):
            ns["M"].event_loop_overlap(x.s)
