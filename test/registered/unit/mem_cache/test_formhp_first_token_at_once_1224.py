# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (FORMHP-FIRST-TOKEN-AT-ONCE beside FORMHP-OUTPUT-FIRST): both change when a result's tokens leave -- the loop takes the pass's result in front of the next planning, the result
function speaks in front of its booking. The REAL event loop over the real result functions, the real tree with the operation's settings, the real streamer and the real abort; only what a pass computes is scripted
and the planner is the merge alone. All four settings of the two switches must hand out the same: every token once, in order, the same end, every row back.
* the answer ends with its first token: by its length, its end token, a stop token, a stop word;
* the asker goes away the moment the first token is there; the asker of another session does;
* a stop word that begins with the first token and ends in the next round: held back, then cut;
* a second session writes beside it: its rounds keep their overlap and their order.
Mutant: a loop that forgets the result was taken."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import itertools
import os
import sys
import types
from array import array
from collections import deque

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pdflip"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_pdflip_skip_result_now_1001 as SK
from test_formb_repeat_prompt_resume_1221 import _states
from test_formhp_output_first_1223 import PROMPT, World

from flliper.srt import formhp_prefill_first as PFF
from flliper.srt.disaggregation.utils import DisaggregationMode
from flliper.srt.environ import envs
from flliper.srt.managers import scheduler as sch
from flliper.srt.managers.io_struct import AbortReq
from flliper.srt.speculative.spec_info import SpeculativeAlgorithm

NONE = SpeculativeAlgorithm.NONE
BOTH = list(itertools.product((True, False), (True, False)))
TOO_MANY = 6666                                                                    # what a round computes for a request that is over already: nobody may see it


class Letters:
    """9000 = "a", 9001 = "b" ..: what the stop words are looked up in."""
    eos_token_id, additional_stop_token_ids = 4, None

    def decode(self, ids, **k): return "".join(chr(97 + int(i) - 9000) if 9000 <= int(i) < 9026 else "?" for i in ids)
    def encode(self, s, **k): return [9000 + ord(c) - 97 for c in s]


class Batch(SK._Batch):
    def __init__(self, tag, mode, reqs, chunked_req=None):
        super().__init__(tag, mode)
        self.reqs, self.chunked_req, self.return_logprob, self.spec_algorithm, self.has_grammar, self.extend_num_tokens = list(reqs), chunked_req, False, NONE, False, 300
        self.decoding_reqs = self.prefill_stats = self.dp_cooperation_info = None

    def batch_size(self): return len(self.reqs)
    def is_empty(self): return not self.reqs

    def copy(self):
        return Batch(self.tag, self.forward_mode.name, self.reqs, self.chunked_req)


class Loop:
    """``talks``: rid -> (prompt, first token, rounds). ``mutate(s)`` may spoil the scheduler."""

    def __init__(self, monkeypatch, at_once, output_first, talks, **opts):
        self.w, self.talks, self.opts = World(monkeypatch, output_first), talks, opts
        monkeypatch.setenv(PFF.FTA_ENV, "1" if at_once else "0")
        for name in ("_h58_span", "_stage_sync", "_pdflip_resume_first_token_note", "_pdflip_wake_cohort_note", "_pdflip_decode_first_note"):
            monkeypatch.setattr(sch, name, lambda *a, **k: None)
        monkeypatch.setattr(sch.index_race_guard, "poll", lambda *a, **k: None)
        real = PFF.first_token_at_once

        def rule(s, batch, result):                                                # the loop's other Form B hooks stay out of the stub: the solo mark only for the rule
            s._formhp_solo = True
            try:
                return real(s, batch, result)
            finally:
                s._formhp_solo = False

        monkeypatch.setattr(PFF, "first_token_at_once", rule)
        self.events, self.inbox, self.running, self.rows, self.turn, self.n = [], [], [], {}, {}, itertools.count(1)
        self.reqs = {rid: self._req(rid, t[0]) for rid, t in talks.items()}
        self.waiting = [self.reqs[r] for r in talks if r not in opts.get("later", ())]
        self.w.on_send = self._sent
        s = self.s = SK._Stub(gracefully_exit=False, _engine_paused=False, idle_sleeper=None, enable_unified_memory=False, _pending_spill_batch=None, is_generation=True, last_batch=None, running_batch=None,
                              cur_batch_for_debug=None, _formhp_solo=False, scheduler_status_logger=None, chunked_req=None, waiting_queue=[], ps=types.SimpleNamespace(pp_size=1), kv_session_offload=None,
                              disaggregation_mode=DisaggregationMode.NULL, _pp_admission_guard=None, _pdflip_prefill_oom_ledger=None, _pdflip_intake_watch=None, anchor_tails=(), enable_hicache_storage=False,
                              grammar_manager=types.SimpleNamespace(abort_requests=lambda r: None), require_mlp_sync=False)
        s.request_receiver = types.SimpleNamespace(recv_requests=self._recv)
        s.process_input_requests = self._input
        s.get_next_batch_to_run = self._plan
        s.is_disable_overlap_for_batch = lambda batch, last_batch=None: False
        s.run_batch, s.process_batch_result = self._run, self._result
        s.on_idle = lambda: None

    def _req(self, rid, prompt):
        r = self.w.ask(rid, prompt, new=self.opts.get("new", 64))
        o = self.opts
        if rid == "a":
            r.sampling_params.ignore_eos = not (o.get("eos") or o.get("stop_ids"))
            r.eos_token_ids = {o["eos"]} if o.get("eos") else None
            if o.get("stop_ids"): r.sampling_params.stop_token_ids = set(o["stop_ids"])
            if o.get("stop"):
                r.tokenizer = Letters()
                r.sampling_params.stop_strs = [o["stop"]]
                r.sampling_params.normalize(r.tokenizer)
        else:
            r.sampling_params.max_new_tokens = 64
        return r

    # ---- what the scheduler asks
    def _sent(self, o):
        for rid, ids in zip(o.rids, o.output_ids or []):
            self.events.append(f"out:{rid}")
            if rid == self.opts.get("leaves_at") and ids and not any(a == "abort" for a in self.inbox):
                self.inbox.append(AbortReq(rid=self.opts.get("who", rid)))
                self.opts["leaves_at"] = None

    def _recv(self):
        self.events.append("recv")
        got, self.inbox[:] = list(self.inbox), []
        return got

    def _input(self, reqs):
        for m in reqs:
            self.events.append(f"abort:{m.rid}")
            sch.Scheduler._abort_request_now(self.s, m)

    def _plan(self, running_batch=None, last_batch=None):
        """The merge of get_next_batch_to_run (its filter: nobody who is over, not the prompt that goes on) and nothing else."""
        if last_batch is not None and last_batch.forward_mode.is_extend():
            self.running += [r for r in last_batch.reqs if not r.finished() and r is not last_batch.chunked_req]
        self.running = [r for r in self.running if not r.finished()]
        for rid in self.opts.get("later", ()):
            if len(self.turn) and rid not in self.turn and self.reqs[rid] not in self.waiting and sum(self.turn.values()) >= 2:
                self.waiting.append(self.reqs[rid])
        rb = types.SimpleNamespace(reqs=list(self.running))
        if self.waiting:
            r = self.waiting.pop(0)
            return types.SimpleNamespace(running_batch=rb, batch_to_run=Batch(f"p:{r.rid}", "EXTEND", [r]))
        if self.running:
            return types.SimpleNamespace(running_batch=rb, batch_to_run=Batch(f"d{next(self.n)}", "DECODE", self.running))
        self.s.gracefully_exit = not self.inbox and all(r.finished() for r in self.reqs.values())
        return types.SimpleNamespace(running_batch=rb, batch_to_run=None)

    def _run(self, b):
        """What the card would do: the rows of the pass, and its tokens."""
        self.events.append(f"run:{b.tag}")
        toks = []
        for r in b.reqs:
            prompt, first, rounds = self.talks[r.rid]
            k = self.turn[r.rid] = self.turn.get(r.rid, -1) + 1
            t = [first] if k == 0 else list(rounds[k - 1]) if k <= len(rounds) else [TOO_MANY]
            end = self.rows[r.rid] = len(prompt) if k == 0 else self.rows[r.rid] + len(t)
            self.w._write(r, end, r.mamba_last_track_seqlen if k else end - 3)
            toks.append(t)
        logits = types.SimpleNamespace(customized_info=None, hidden_states=None)
        ext = b.forward_mode.is_extend()
        return types.SimpleNamespace(delay_sample_func=None, copy_done=None, routed_experts_output=None, indexer_topk_output=None, logits_output=logits, can_run_cuda_graph=False,
                                     next_token_ids=torch.tensor([t[0] for t in toks]) if ext else toks, extend_input_len_per_req=None, extend_logprob_start_len_per_req=None, num_correct_drafts=0,
                                     speculative_num_draft_tokens=None, num_block_accept_tokens=None, num_cap_tokens=None)

    def _result(self, b, res):
        self.events.append(f"process:{b.tag}")
        if b.forward_mode.is_extend():
            return self.w.proc.process_batch_result_prefill(b, res)
        for r, t in zip(b.reqs, res.next_token_ids):
            if not r.finished():
                r.full_untruncated_fill_ids = array("q", list(r.origin_input_ids) + list(r.output_ids) + list(t))
        self.w.proc.process_batch_result_decode(b, res)

    def go(self):
        with envs.FLLIPER_ENABLE_STRICT_MEM_CHECK_DURING_BUSY.override(0):
            sch.Scheduler.event_loop_overlap(self.s)
        return self

    # ---- what came out
    def tokens(self, rid):
        return [t for m in self.w.sent for r, ids in zip(m.rids, m.ids) if r == rid for t in ids]

    def ends(self, rid):
        return [d for m in self.w.sent for r, d in zip(m.rids, m.done) if r == rid]


A = (PROMPT, 9000, [[9001, 9002, 9003], [9004, 9005, 9006, 9007], [9008, 9009]])
B = ([300 + i for i in range(30)], 9100, [[9101], [9102, 9103], [9104], [9105, 9106, 9107], [9108], [9109], [9110], [9111]])
ENDS_AT_ONCE = {"length": dict(new=1), "end token": dict(eos=9000), "stop token": dict(stop_ids=[9000]), "stop word": dict(stop="a")}


@pytest.mark.parametrize("at_once,output_first", BOTH)
@pytest.mark.parametrize("why", list(ENDS_AT_ONCE))
def test_the_answer_ends_with_its_first_token(monkeypatch, why, at_once, output_first):
    x = Loop(monkeypatch, at_once, output_first, {"a": A}, **ENDS_AT_ONCE[why]).go()
    r = x.reqs["a"]
    assert x.tokens("a") == [9000] and x.ends("a") == [True] and r.finished() and r.req_pool_idx is None
    assert (x.events.index("process:p:a") < [i for i, e in enumerate(x.events) if e == "recv"][1]) == at_once, x.events      # before the next iteration / behind it
    assert ("run:d1" in x.events) == (not at_once), x.events                       # taken at once nobody computes a round for an answer that is over
    assert x.w.all_back()


@pytest.mark.parametrize("at_once,output_first", BOTH)
def test_the_whole_answer_once_and_in_order(monkeypatch, at_once, output_first):
    x = Loop(monkeypatch, at_once, output_first, {"a": A}, new=10).go()
    assert x.tokens("a") == [9000 + i for i in range(10)] and x.ends("a").count(True) == 1 and x.ends("a")[-1] is True
    p = [e for e in x.events if e.startswith("process:")]
    assert p == ["process:p:a", "process:d1", "process:d2", "process:d3", "process:d4"], p                                 # each result once, in launch order (d4: launched before the end was known)
    assert x.events.index("run:d2") < x.events.index("process:d1"), x.events      # the rounds keep their overlap
    assert (x.events.index("out:a") < x.events.index("run:d1")) == at_once
    assert len(_states(x.w.cache)) >= 1 and x.w.all_back()


@pytest.mark.parametrize("at_once,output_first", BOTH)
def test_the_asker_leaves_the_moment_the_first_token_is_there(monkeypatch, at_once, output_first):
    x = Loop(monkeypatch, at_once, output_first, {"a": A}, leaves_at="a").go()
    r = x.reqs["a"]
    assert x.events.count("abort:a") == 1 and r.finished() and r.finished_reason.to_json()["type"] == "abort"
    got = x.tokens("a")
    assert got == [9000 + i for i in range(len(got))] and 1 <= len(got) <= 4, got   # the first token, at most the round that was under way: nothing twice, nothing out of order
    assert x.ends("a").count(True) == 1 and r.req_pool_idx is None and x.w.all_back()


@pytest.mark.parametrize("at_once,output_first", BOTH)
def test_a_stop_word_from_the_first_token_into_the_next_round(monkeypatch, at_once, output_first):
    x = Loop(monkeypatch, at_once, output_first, {"a": A}, stop="abc").go()
    r = x.reqs["a"]
    assert r.finished() and r.finished_reason.to_json()["matched"] == "abc" and x.ends("a").count(True) == 1
    assert x.tokens("a") == [9000, 9001, 9002] and x.w.all_back()                  # cut behind the word, handed out once


@pytest.mark.parametrize("at_once,output_first", BOTH)
@pytest.mark.parametrize("why", ["goes on", "ends at once", "leaves", "the other one leaves"])
def test_beside_a_session_that_writes(monkeypatch, why, at_once, output_first):
    o = {"ends at once": dict(new=1), "leaves": dict(leaves_at="a", new=10), "the other one leaves": dict(leaves_at="a", who="b", new=10)}.get(why, dict(new=10))
    x = Loop(monkeypatch, at_once, output_first, {"b": B, "a": A}, later=("a",), **o)
    x.reqs["b"].sampling_params.max_new_tokens = 12
    x.go()
    b, a = x.tokens("b"), x.tokens("a")
    assert b == [9100 + i for i in range(len(b))] and (len(b) < 12 if why == "the other one leaves" else len(b) == 12), b
    assert a == [9000 + i for i in range(len(a))] and (1 <= len(a) <= 4 if why == "leaves" else len(a) == (1 if why == "ends at once" else 10)), a
    assert x.ends("a").count(True) == 1 and x.ends("b").count(True) == 1
    p, u = [e[8:] for e in x.events if e.startswith("process:")], [e[4:] for e in x.events if e.startswith("run:")]
    assert p == u, (p, u)                                                          # every result once, in launch order -- the older round's before the pass's
    assert x.w.all_back()


def test_all_four_hand_out_the_same(monkeypatch):
    for o in ({"new": 10}, dict(stop="abc"), dict(new=1), dict(leaves_at="a")):
        seen = set()
        for at_once, output_first in BOTH:
            with pytest.MonkeyPatch.context() as mp:
                x = Loop(mp, at_once, output_first, {"a": A}, **dict(o)).go()
                seen.add((tuple(x.tokens("a")), str(x.reqs["a"].finished_reason.to_json()), tuple(_states(x.w.cache))))
        assert len(seen) == 1, (o, seen)


def test_mutant_a_loop_that_forgets_the_result_was_taken(monkeypatch):
    """The mark ``last_result_done`` gone: the next iteration looks for a result that is not there any more."""
    src = open(sch.__file__, encoding="utf-8").read()
    a = src.index("    def event_loop_overlap(self):")
    body = src[a:src.index("    def is_disable_overlap_for_batch(", a)]
    line = "            while last_result_done and self.result_queue:  # FIFO up to this batch\n                pop_and_process()\n"
    assert body.count(line) == 1
    x = Loop(monkeypatch, True, True, {"a": A}, new=10)
    ns = dict(vars(sch))                                                           # (behind the World: with its stand-ins)
    exec("class M:\n" + body.replace(line, line + "            last_result_done = False\n"), ns)
    with envs.FLLIPER_ENABLE_STRICT_MEM_CHECK_DURING_BUSY.override(0), pytest.raises(IndexError):
        ns["M"].event_loop_overlap(x.s)
