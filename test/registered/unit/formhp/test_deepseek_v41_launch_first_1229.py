# SPDX-License-Identifier: Apache-2.0
"""A round that is over when the host is through with its own work is followed by the next one at once (models/deepseek_v41_ahead.Ahead.round), and the scheduler gets the tokens of both in one step:

  * every token is the one it has always been, with one conversation and with several, and no step brings more than two rounds;
  * an answer ends where it ends when its tokens come one by one: with its length, a stop token, a stop string, or because it was given up; whoever has ended is in no further round;
  * the exchange is looked at while a round runs and never when it is over: then the tick behind the next launch switches, and nothing at all goes out between two launches;
  * with the switch at 0 it is as before."""

from __future__ import annotations

import contextlib
import os
import sys
import types
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

import test_deepseek_v41_ahead_1227 as AH
import test_deepseek_v41_together_1228 as TO
from test_deepseek_v41_ahead_1227 import _nobody_owes_the_next_test_a_row, text_of, toy  # noqa: F401
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: F401

from flliper.srt import formhp_graph_window as GW
from flliper.srt import formhp_rounds_ahead as RA
from flliper.srt import runtime_context
from flliper.srt.managers import schedule_batch as SB
from flliper.srt.mem_cache import host_lists
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from flliper.srt.mem_cache.base_prefix_cache import InsertParams
from flliper.srt.mem_cache.cache_init_params import CacheInitParams
from flliper.srt.mem_cache.common import PrefillOutOfPages, alloc_paged_token_slots_decode
from flliper.srt.mem_cache.memory_pool import ReqToTokenPool
from flliper.srt.mem_cache.radix_cache import RadixCache, RadixKey
from flliper.srt.models import deepseek_v41_ahead as A
from flliper.srt.models import deepseek_v41_keep as KEEP
from flliper.srt.models.deepseek_v41_step import Fixed
from flliper.srt.sampling.sampling_params import SamplingParams
from flliper.srt.server_args import ServerArgs
from flliper.srt.speculative.spec_info import SpeculativeAlgorithm

played = AH.played


class Sched:
    """Requests as the scheduler has them, and the hooks of formhp_rounds_ahead.Decode that say when an answer ends."""

    def __init__(self, x, limits, stop_ids=(), strings=(), tokenizer=None):
        self.x, self.reqs = x, []
        for k, n in enumerate(limits):
            sp = SamplingParams(max_new_tokens=n, stop_token_ids=list(stop_ids) or None, stop=list(strings) or None)
            sp.normalize(tokenizer)
            r = SB.Req(f"r{k}", None, array("q", [1]), sp, eos_token_ids=set(), vocab_size=AH.VOCAB)
            r.tokenizer = tokenizer
            self.reqs.append(r)
        self.d = object.__new__(RA.Decode)
        self.d.reqs, self.d.stops, self.d.ctx = self.reqs, [RA.stops(r) for r in self.reqs], AH.CTX

    def ends(self, tokens, at, i=0):
        return self.d.ends(tokens, at, i)

    def takes(self, got):
        """One step's tokens: cut as Decode.step does it, taken over as the result processor does."""
        cut = self.d._cut(got)
        for r, tokens in zip(self.reqs, cut):
            r.output_ids.extend(tokens)
            r.update_finish_state(len(tokens))
        return cut


def _play(x, sched, first, prompt, most=200):
    """One conversation through :meth:`Ahead.round` with a scheduler's requests; -> tokens a step."""
    r, steps = sched.reqs[0], []
    x.ends = sched.ends
    r.output_ids.append(first)
    r.update_finish_state(1)
    while not r.finished() and len(steps) < most:
        got = x.ahead.round([(prompt + len(r.output_ids) - 1, int(r.output_ids[-1]))])
        steps.append(sched.takes(got)[0])
    return steps


def _one(toy, monkeypatch, seed, right=0.9, late=None):
    """A conversation whose rounds are over when the host is through with its work behind their launch: all of them, or every ``late``-th. -> it, and the rounds the exchange was looked at."""
    x, looks = AH.Served(toy, seed, right), []
    launch, x.n = x.launch, 0

    def launched(rung, *a):
        x.n += 1
        got = launch(rung, *a)
        if late is None or x.n % late == 0:
            assert x.card.run()
        return got

    x.launch, x.late = launched, lambda left: looks.append(x.n)
    return x, looks


@played
@pytest.mark.parametrize("late", [None, 2, 3])
def test_the_tokens_are_the_ones_they_were(toy, monkeypatch, late):
    said = []
    for on in ("1", "0"):
        monkeypatch.setenv(A.ENV_FIRST, on)
        x, looks = _one(toy, monkeypatch, 3, late=late)
        ids = text_of(23, 3)
        x.answer(ids, 100)
        st, first = x.prompt(ids)
        x.ahead.begin(st, x)
        sched = Sched(x, [90])
        steps = _play(x, sched, first, len(ids))
        said.append(list(sched.reqs[0].output_ids))
        judge = AH.Judge(x, ids)
        for t in said[-1]:
            judge.says(t)
        assert len(said[-1]) == 90 and sched.reqs[0].finished()
        if on == "1":
            assert x.ahead.firsts >= (12 if late is None else 3) and x.ahead.unseen >= x.ahead.firsts
            assert max(len(s) for s in steps) <= 2 * AH.WIDE
            assert late is not None or not looks                                     # every round was over: nobody looked in front of a launch
        else:
            assert x.ahead.firsts == x.ahead.unseen == 0 and len(looks) >= x.s.stats["rounds"]
        x.ahead.land()
        assert not x.card.todo
    assert said[0] == said[1]


@played
def test_no_more_than_two_rounds_a_step(toy, monkeypatch):
    x, _looks = _one(toy, monkeypatch, 5, right=1.0)
    ids = text_of(12, 5)
    x.answer(ids, 120)
    st, first = x.prompt(ids)
    x.ahead.begin(st, x)
    sched, taken = Sched(x, [110]), []
    take = x.ahead._take
    monkeypatch.setattr(x.ahead, "_take", lambda: (taken.append(1), take())[1])
    r = sched.reqs[0]
    x.ends = sched.ends
    r.output_ids.append(first)
    while not r.finished():
        taken.clear()
        sched.takes(x.ahead.round([(len(ids) + len(r.output_ids) - 1, int(r.output_ids[-1]))]))
        assert len(taken) <= A.Ahead.IN_A_ROW                                        # (the round that was out, and one more)


class Letters:
    """A tokenizer of one letter a token."""

    eos_token_id, additional_stop_token_ids = None, None

    def decode(self, ids, **_kw):
        return "".join(chr(0x4E00 + int(t)) for t in ids)

    def encode(self, text, **_kw):
        return [ord(c) - 0x4E00 for c in text]


@played
@pytest.mark.parametrize("how", ["length", "token", "string", "given up"])
def test_an_answer_ends_where_it_ends_token_by_token(toy, monkeypatch, how):
    """At every place of a stretch that covers first and second rounds, first and last tokens of them."""
    ids = text_of(19, 7)
    probe, _ = _one(toy, monkeypatch, 7, right=0.95)
    want = probe.answer(ids, 60)
    seconds = 0
    for place in range(3, 30, int(os.environ.get("PLACES", 5))):
        x, _looks = _one(toy, monkeypatch, 7, right=0.95)
        x.answer(ids, 60)
        st, first = x.prompt(ids)
        assert first == want[0]
        x.ahead.begin(st, x)
        text = Letters()
        if how == "length":
            sched, end = Sched(x, [place]), place
        elif how == "token":
            stop = want[place]
            sched, end = Sched(x, [50], stop_ids=[stop]), want.index(stop) + 1
        elif how == "string":
            pair = want[place: place + 2]
            sched = Sched(x, [50], strings=[text.decode(pair)], tokenizer=text)
            end = next(i for i in range(len(want)) if want[i: i + 2] == pair) + 2
        else:
            sched, end = Sched(x, [50]), None
        if how == "given up":
            r, n = sched.reqs[0], 0
            x.ends = sched.ends
            r.output_ids.append(first)
            while len(r.output_ids) < place:
                sched.takes(x.ahead.round([(len(ids) + len(r.output_ids) - 1, int(r.output_ids[-1]))]))
            r.to_finish = SB.FINISH_ABORT("given up")
            before, had = x.n, len(r.output_ids)
            out = x.ahead.out
            sched.takes(x.ahead.round([(len(ids) + had - 1, int(r.output_ids[-1]))]))
            assert r.finished() and x.n == before and x.ahead.out is None            # nothing was launched for it any more
            assert len(r.output_ids) - had == len(out.said)                          # .. and it has the one round that was out
            seconds += x.ahead.firsts
        else:
            steps = _play(x, sched, first, len(ids))
            r = sched.reqs[0]
            got = list(r.output_ids_through_stop)
            assert r.finished() and got == want[:end], (place, end, len(got))
            assert how == "string" or x.ahead.out is None, "a round behind an answer that is over"
            seconds += x.ahead.firsts
            assert steps or end == 1                                                 # (the prompt's own token may be the one)
        x.ahead.land()
    assert seconds > 5


@played
@pytest.mark.parametrize("who,right", [((0, 2), 0.9), ((3, 1), 0.7), ((2, 0, 3, 1), 0.85)])
def test_several_conversations(toy, monkeypatch, who, right):
    """Every token judged by the sequence form; one that ends in the first of two rounds is in no second one."""
    x = TO.Several(toy, len(who), right, False, open_=who)
    launch, looks, n = x.launch, [], [0]

    def launched(rung, *a):
        n[0] += 1
        got = launch(rung, *a)
        if n[0] % 3:
            assert x.card.run()
        return got

    x.launch, x.late = launched, lambda left: looks.append(n[0])
    for k in who:
        x.comes(k, text_of(9 + 13 * k, k))
    parts = []
    go = x.ahead._launch
    monkeypatch.setattr(x.ahead, "_launch", lambda w, *a: (parts.append([t.st.talk for t in w]), go(w, *a))[1])
    limit = {k: 30 + 4 * i for i, k in enumerate(who)}
    ends = {}

    def over(tokens, at, i=0):
        k = x.who[i]
        if len(x.said[k]) - 1 + len(tokens) >= limit[k]:
            ends.setdefault(k, len(parts))
            return True
        return False

    x.ends = over
    on, first = list(who), True
    while on:
        x.decode(on, first)
        first = False
        on = [k for k in on if len(x.said[k]) - 1 < limit[k]]
    assert x.ahead.firsts >= 3 and x.ahead.unseen >= x.ahead.firsts and looks
    for k, at in ends.items():
        assert all(k not in p for p in parts[at:]), (k, at, parts)                   # nobody computes a token behind his end
    x.ahead.land()
    for k in who:
        assert 0 <= len(x.said[k]) - 1 - limit[k] < AH.WIDE, (k, limit[k], len(x.said[k]))      # the round he ended in, and none behind it


@played
def test_nothing_goes_out_between_two_launches(toy, monkeypatch):
    """The order of the host's work: behind a launch the exchange's tick, which may send a switch for the next round; then the next launch. A look, which may send one as well, stands in front of a launch only while the round before
    still runs: its record names the round that is launched next, and that one has not begun."""
    x, _ = _one(toy, monkeypatch, 11, right=0.9, late=2)
    log, launch = [], x.launch
    x.launch = lambda *a: (log.append("launch"), launch(*a), log.append("tick"))[1]
    there = A.Ahead._there
    x.late = lambda left: log.append("look at a round that runs" if not there(x.ahead.now.named) else "look at one that is over")
    ids = text_of(23, 3)
    x.answer(ids, 100)
    st, first = x.prompt(ids)
    x.ahead.begin(st, x)
    _play(x, Sched(x, [80]), first, len(ids))
    assert "look at one that is over" not in log and log.count("look at a round that runs") > 5
    for a, b in zip(log, log[1:]):
        assert (a, b) in {("launch", "tick"), ("tick", "launch"), ("tick", "look at a round that runs"), ("look at a round that runs", "launch")}, (a, b)


@played
def test_a_pool_that_is_nearly_empty_gets_one_round_a_step(toy, monkeypatch):
    x, _looks = _one(toy, monkeypatch, 5, right=1.0)
    ids = text_of(12, 5)
    x.answer(ids, 60)
    st, first = x.prompt(ids)
    x.ahead.begin(st, x)
    room = [True]
    x.another = lambda: room[0]
    sched = Sched(x, [50])
    r = sched.reqs[0]
    x.ends = sched.ends
    r.output_ids.append(first)
    while not r.finished():
        room[0], before = len(r.output_ids) > 25, x.ahead.firsts
        sched.takes(x.ahead.round([(len(ids) + len(r.output_ids) - 1, int(r.output_ids[-1]))]))
        assert room[0] or x.ahead.firsts == before
    assert x.ahead.firsts > 1


@pytest.mark.parametrize("n", [1, 2, 4])
@pytest.mark.parametrize("kept", [0, 48])
def test_where_two_rounds_may_come_their_slots_are_had(monkeypatch, n, kept):
    """The runtime's own pool, nearly empty, with ``n`` requests and ``kept`` tokens in the tree that would give them up: whenever a second round is allowed, the slots of the most it can bring are given out; where they are not enough
    the allocation raises, and the answer is one round."""
    wide, page = 16, 2
    monkeypatch.setattr(runtime_context._CONTEXT, "_server_args", ServerArgs(model_path="dummy", page_size=page))
    yes, no = 0, 0
    for size in range(kept + 2 * n + 2, kept + n * (2 * wide + 12), 2):
        pool, alloc = ReqToTokenPool(n + 1, 256, "cpu", False), PagedTokenToKVPoolAllocator(size, page, torch.float32, "cpu", None, False)
        tree = RadixCache(CacheInitParams(disable=False, req_to_token_pool=pool, token_to_kv_pool_allocator=alloc, page_size=page))
        if kept:
            tree.insert(InsertParams(key=RadixKey(list(range(kept)), None), value=alloc.alloc(kept).to(torch.int64)))
            assert tree.evictable_size() == kept
        reqs = [types.SimpleNamespace(req_pool_idx=k, decode_batch_idx=0, kv_committed_len=2, kv_allocated_len=2) for k in range(n)]
        for k in range(n):
            pool.req_to_token[k, :2] = alloc.alloc(2).to(torch.int32)
        lens = torch.full((n,), 2, dtype=torch.int64)
        batch = types.SimpleNamespace(reqs=reqs, req_to_token_pool=pool, tree_cache=tree, seq_lens=lens, seq_lens_cpu=lens.clone(), orig_seq_lens=lens.clone(), seq_lens_sum=2 * n, device="cpu")
        d = object.__new__(RA.Decode)
        d.sched, d.reqs = types.SimpleNamespace(tree_cache=tree), reqs
        d.runner = types.SimpleNamespace(model=types.SimpleNamespace(fixed=types.SimpleNamespace(wide=wide)))
        most = [2 * wide - 1] * n                                                    # (the first token of a step has its slot already)
        if d.another():
            yes += 1
            host_lists.more(batch, most)
            assert batch.seq_lens_cpu.tolist() == [2 + 2 * wide - 1] * n
            slots = torch.cat([pool.req_to_token[k, : 2 + 2 * wide - 1] for k in range(n)]).tolist()
            assert len(set(slots)) == len(slots) and 0 not in slots
        else:
            no += 1
            if kept == 0 and size == 2 * n + 2:                                      # (what would have become of it)
                with pytest.raises(PrefillOutOfPages):
                    host_lists.more(batch, most)
    assert yes and (no or kept)


class Told:
    """Rounds of a model that knows the answers: it goes on from the token it is asked for, as wide as the hooks allow."""

    def __init__(self, answers, first):
        self.answers, self.first, self.hooks, self.widths, self.end = answers, first, None, [], None

    def round(self, asked):
        got = []
        for a, (at, token) in zip(self.on, asked):
            k = at - self.first
            assert a[k] == token, "it goes on from another token than the scheduler has"
            most = self.hooks.most()
            n = 16 if most is None else most
            self.widths.append(n)
            got.append(a[k + 1: k + 1 + n])
        if self.hooks.another():
            got = [g + a[at - self.first + 1 + len(g): at - self.first + 1 + len(g) + 16] for g, a, (at, _t) in zip(got, self.on, asked)]
        return got


@pytest.mark.parametrize("n", [1, 2, 4])
@pytest.mark.parametrize("stolen", [False, True])
def test_a_pool_that_runs_out_never_ends_a_decode(monkeypatch, n, stolen):
    """The runtime's own pool from nearly empty to plenty, ``n`` requests of 60 tokens each: a step's rounds become narrower down to one token each, then the scheduler pauses a request, as it does for every other model. Nothing raises,
    and every token anybody gets is his answer's. ``stolen``: between a launch and the step that takes its tokens over a prompt takes most of what is left."""
    page, most, prompt = 2, 60, 6
    monkeypatch.setattr(runtime_context._CONTEXT, "_server_args", ServerArgs(model_path="dummy", page_size=page))
    monkeypatch.setattr(RA._projection, "before_batch", lambda batch: None)
    paused_somewhere, narrow, wide_, whole = 0, 0, 0, 0
    for size in range(n * (prompt + 2) + 2, n * (prompt + most) + 80, 6):
        pool, alloc = ReqToTokenPool(n + 1, 256, "cpu", False), PagedTokenToKVPoolAllocator(size, page, torch.float32, "cpu", None, False)
        tree = RadixCache(CacheInitParams(disable=False, req_to_token_pool=pool, token_to_kv_pool_allocator=alloc, page_size=page))
        answers = [torch.randint(1, 100, (most + 40,), generator=torch.Generator().manual_seed(7 * size + k)).tolist() for k in range(n)]
        reqs = []
        for k in range(n):
            sp = SamplingParams(max_new_tokens=most)
            sp.normalize(None)
            r = SB.Req(f"r{k}", None, array("q", range(1, prompt + 1)), sp, eos_token_ids=set(), vocab_size=1000)
            r.req_pool_idx, r.kv_committed_len, r.kv_allocated_len = k, prompt, prompt
            r.output_ids.append(answers[k][0])
            pool.req_to_token[k, :prompt] = alloc.alloc(prompt).to(torch.int32)
            reqs.append(r)
        lens = torch.full((n,), prompt, dtype=torch.int64)
        batch = types.SimpleNamespace(reqs=list(reqs), req_to_token_pool=pool, tree_cache=tree, seq_lens=lens, seq_lens_cpu=lens.clone(), orig_seq_lens=lens.clone(), seq_lens_sum=None, device=torch.device("cpu"),
                                      token_to_kv_pool_allocator=alloc, spec_algorithm=SpeculativeAlgorithm.NONE)
        told = Told(answers, prompt)
        d = object.__new__(RA.Decode)
        d.sched = types.SimpleNamespace(tree_cache=tree, forward_stream_ctx=contextlib.nullcontext())
        d.runner = types.SimpleNamespace(model=types.SimpleNamespace(fixed=types.SimpleNamespace(wide=16)))
        d.ahead, d.whole, d.by_row, d.at, d.said, d.ctx = told, True, False, None, None, 10000
        d._result = lambda batch, got: got
        told.hooks, held = d, None
        for _step in range(2000):
            if not batch.reqs:
                break
            if stolen and held is None and _step == 2:
                left = alloc.available_size()
                held = alloc.alloc(max(0, left - 6) // page * page) if left > 6 else None
            need = SB.ScheduleBatch.new_tokens_required_next_decode(batch)            # the scheduler's own look, one token each
            if alloc.available_size() < need:
                k = len(batch.reqs) - 1
                r = batch.reqs.pop()
                have = int(batch.seq_lens_cpu[k])
                alloc.free(pool.req_to_token[r.req_pool_idx, :have].to(torch.int64))
                keep = slice(0, k)
                batch.seq_lens, batch.seq_lens_cpu, batch.orig_seq_lens = batch.seq_lens[keep], batch.seq_lens_cpu[keep], batch.orig_seq_lens[keep]
                paused_somewhere += 1
                continue
            host_lists.decode(batch, alloc_paged_token_slots_decode)
            for r in batch.reqs:
                r.kv_committed_len, r.kv_allocated_len = r.kv_committed_len + 1, r.kv_allocated_len + 1
            batch.seq_lens, batch.seq_lens_cpu, batch.orig_seq_lens = batch.seq_lens + 1, batch.seq_lens_cpu + 1, batch.orig_seq_lens + 1
            d.reqs, d.stops = list(batch.reqs), [RA.stops(r) for r in batch.reqs]
            told.on = [answers[r.req_pool_idx] for r in batch.reqs]
            got = d.step(batch)
            assert all(len(t) >= 1 for t in got)
            for r, t in zip(batch.reqs, got):
                r.output_ids.extend(t)
                assert list(r.output_ids) == answers[r.req_pool_idx][: len(r.output_ids)]
            assert batch.seq_lens_cpu.tolist() == [prompt + len(r.output_ids) - 1 for r in batch.reqs]
            slots = torch.cat([pool.req_to_token[r.req_pool_idx, : prompt + len(r.output_ids) - 1] for r in batch.reqs]).tolist()
            assert len(set(slots)) == len(slots) and 0 not in slots
            done = [k for k, r in enumerate(batch.reqs) if len(r.output_ids) >= most]
            for k in reversed(done):
                r = batch.reqs.pop(k)
                alloc.free(pool.req_to_token[r.req_pool_idx, : int(batch.seq_lens_cpu[k])].to(torch.int64))
                keep = [j for j in range(len(batch.seq_lens_cpu)) if j != k]
                batch.seq_lens, batch.seq_lens_cpu, batch.orig_seq_lens = batch.seq_lens[keep], batch.seq_lens_cpu[keep], batch.orig_seq_lens[keep]
                whole += 1
        else:
            raise AssertionError("it never ends")
        narrow, wide_ = narrow + any(w < 16 for w in told.widths), wide_ + any(w == 16 for w in told.widths)
    assert paused_somewhere and narrow and wide_ and whole, (paused_somewhere, narrow, wide_, whole)


@played
@pytest.mark.parametrize("who", [(0,), (0, 2), (2, 0, 3, 1)])
def test_a_round_is_no_wider_than_there_are_slots(toy, who):
    """``most`` changes from launch to launch: no conversation has more tokens in a round, and what is said is the same."""
    x = TO.Several(toy, len(who), 0.95, False, open_=who)
    allowed, launched, go = [], [], x.ahead._launch
    x.most = lambda owed: allowed.append([None, 1, 3, 2, 1][len(allowed) % 5]) or allowed[-1]
    x.ahead._launch = lambda w, counts, *a: (launched.append((allowed[-1], list(counts))), go(w, counts, *a))[1]
    for k in who:
        x.comes(k, text_of(9 + 13 * k, k))
    first = True
    while min(len(x.said[k]) for k in who) < 30:
        x.decode(list(who), first)
        first = False
    x.ahead.land()
    assert all(m is None or max(c) <= m for m, c in launched) and any(m is None and max(c) > 1 for m, c in launched)


class Heard:
    """What deepseek_v41_repeat.Texts is told: the tokens that stand, from the place each decode goes on at."""

    def __init__(self, x):
        self.x, self.text = x, {}

    def begin(self, talk, *_a):
        pass

    def goes_on(self, talk, at):
        said = self.text.setdefault(talk, (at, []))
        assert 0 <= at - said[0] <= len(said[1]), "a text that goes on behind its end"
        del said[1][at - said[0]:]

    def stood(self, talk, at, tokens):
        self.goes_on(talk, at)
        self.text[talk][1].extend(tokens)

    def look(self, talk, known, most):
        return []

    def choose(self, talk, known, ids, sure, most, worth):
        return ids, sure, len(ids), 0

    def heard(self, *_a):
        pass

    def over(self, talk):
        pass


def _to_a_step_of_two(toy, who, seed):
    """The same few steps every time, every round over when the host is through with its work: the last of them brought two rounds. -> the conversations, that step's tokens, how many of them are the first round's."""
    x = TO.Several(toy, seed, 0.9, False, open_=who)
    launch, x.conversation = x.launch, lambda i: ()
    for p in x.s.paces:
        p.took = lambda n, ms: None                                                  # (how wide a round is follows from the times of the last ones: these are nobody's)
    x.launch = lambda rung, *a: (launch(rung, *a), x.card.run())[0]
    x.ahead.texts = Heard(x)
    for k in who:
        x.comes(k, text_of(7 + 5 * k + seed, 40 + k), 40)
    x.who = list(who)
    x.ahead.begin([x.states[k] for k in who], x)
    for _step in range(6):
        before = x.ahead.firsts
        got = x.ahead.round(_asks(x, who))
        first = {id(p.who): len(p.said) for p in x.ahead.brought[0].parts}
        ones = [first.get(id(w), 0) for w in x.ahead.who]
        if x.ahead.firsts > before and _step and all(len(g) > n > 0 for g, n in zip(got, ones)):
            return x, got, ones
        _said(x, who, got)
    raise AssertionError("no step of two rounds for all of them")


def _asks(x, who):
    return [(x.said[k][0] + len(x.said[k]) - 2, x.said[k][-1]) for k in who]


def _said(x, who, got):
    for k, tokens in zip(who, got):
        for t in tokens:
            x.judges[k].says(t)
        x.said[k] += tokens


@played
@pytest.mark.parametrize("who", [(0,), (0, 2), (2, 0, 3, 1)])
@pytest.mark.parametrize("seed", range(int(os.environ.get("SEEDS", 1))))
def test_a_step_of_two_rounds_cut_at_every_place(toy, caplog, who, seed):
    """The scheduler takes over none, some or all of the tokens of a step that brought two rounds, every conversation another number of them: the model goes on from there. Every token behind is the sequence form's, the texts are what was
    said, and what stands in the buffers at the end is what a prompt's piece can go on from."""
    _x, got, ones = _to_a_step_of_two(toy, who, seed)
    whole, seen = [len(g) for g in got], [set() for _ in who]
    for cut in range(max(whole) + 1):
        x, again, _ones = _to_a_step_of_two(toy, who, seed)
        assert again == got
        taken = [(cut + 3 * i) % (n + 1) for i, n in enumerate(whole)]
        inside = [n < one for n, one in zip(taken, ones)]
        for s_, n in zip(seen, taken):
            s_.add(n)
        _said(x, who, [g[:n] for g, n in zip(got, taken)])
        caplog.clear()
        back = x.ahead.back
        with caplog.at_level("WARNING", A.__name__):
            for _more in range(4):
                _said(x, who, x.ahead.round(_asks(x, who)))
        assert x.ahead.back - back == sum(inside) == caplog.text.count("inside the first of them"), (taken, ones)
        x.ahead.land()
        for k in who:
            at, tokens = x.ahead.texts.text[k]
            said = x.said[k][1:]
            assert at == x.said[k][0] and tokens == said[: len(tokens)] and len(tokens) == len(said) - 1, k
            assert x.states[k].pos == x.said[k][0] + len(said) - 1
        if len(who) == 1:                                                            # (the state itself: as test_the_state_left_behind_is_the_sequence_forms)
            ids = text_of(7 + 5 * who[0] + seed, 40 + who[0])
            text, st = ids + x.said[who[0]][1:] + text_of(12, 6), x.states[who[0]]
            n, ref = st.pos, AH.D.V41State.new(x.text.cfg)
            x.s.fixed.leave()
            x.text.rows(torch.tensor(text[:n]), ref, x.emb[text[:n]])
            a, b = (x.text.rows(torch.tensor(text[n: n + 12]), z, x.emb[text[n: n + 12]]) for z in (ref, st))
            assert torch.equal(ref.ngram, st.ngram) and float((a - b).norm() / a.norm()) < 5e-2, taken
    assert all(s_ == set(range(n + 1)) for s_, n in zip(seen, whole)) or len(set(whole)) > 1
    assert seen[whole.index(max(whole))] == set(range(max(whole) + 1))


@played
def test_what_had_no_slot_is_computed_again(toy, monkeypatch):
    """The scheduler has taken over fewer tokens than the rounds said, again and again: the model goes on behind the last one it has."""
    x, _looks = _one(toy, monkeypatch, 3, late=2)
    ids = text_of(23, 3)
    x.answer(ids, 100)
    st, first = x.prompt(ids)
    x.ahead.begin(st, x)
    x.ends = lambda tokens, at, i=0: at >= AH.CTX
    said, judge, cut = [first], AH.Judge(x, ids + [first]), 0
    for k in range(60):
        got = x.ahead.round([(len(ids) + len(said) - 1, said[-1])])[0]
        if k % 4 == 1 and len(got) > 1:
            got, cut = got[: 1 + k % (len(got) - 1)], cut + 1
        for t in got:
            judge.says(t)
        said += got
    x.ahead.land()
    assert cut > (5 if A.first_on() else 3) and x.ahead.dropped >= cut          # (one round a step brings fewer steps with something to cut)


@pytest.mark.parametrize("wide", [6, 8, 16])
def test_the_end_of_an_answer_keeps_its_places_behind_two_rounds_too_many(toy, wide):
    """A stop string ends an answer with the first token of a step's first round: that round, the step's second and the one behind it have been launched. The rings still have the rows of every place the next question may go on from."""
    text = toy[0]
    window, at = text.cfg.window, 200
    keeper = types.SimpleNamespace(cfg=text.cfg)
    for spare, places in ((KEEP.SPARE, range(at - KEEP.BACK, at + 2)), (0, (at,))):          # (nobody keeps conversations: the place the decode goes on at, and no other)
        fx = Fixed(text, 512, wide=wide, spare=spare)
        fx._stands[0].since = 0
        for k in range(3):
            fx.come([(0, at + k * wide, wide)])
        assert all(KEEP.Keeper._reaches(keeper, p, fx.low(0)) for p in places), (at, fx.low(0), window)
        assert all(int(t.shape[0]) >= 3 * wide + 1 for held in fx.open.values() for t in held) and fx.open


@pytest.mark.parametrize("looked", [True, False])
def test_the_tick_switches_where_nobody_has_looked(monkeypatch, looked):
    """formhp_graph_window.after_replay: the tick leaves the switches to the look in front of the next launch, as long as there are looks. It runs behind the launch and before anything of the next one."""
    seen, W = [], GW.FormhpGraphRuntime
    monkeypatch.setattr(GW, "tick_beside", lambda: True)
    monkeypatch.setattr(GW, "heat_ring_on", lambda: False)
    monkeypatch.setitem(GW.LATE, "t", None if looked else 12.5), monkeypatch.setitem(GW.LATE, "tick", False)
    cursor = types.SimpleNamespace(round=7, advance_round=lambda: setattr(cursor, "round", cursor.round + 1))
    rt = types.SimpleNamespace(_cursor=cursor, lanes=None, after_layer0=None, hostclock=None)
    me = types.SimpleNamespace(clock=None, rt=rt, rounds_replayed=0, stats=types.SimpleNamespace(snapshot_async=lambda: None), _wl=None, _record_replay_done=lambda: None, _release_grant=lambda: None,
                               _heat_midrun=lambda: None, consume_pending=lambda: None, _after_launch_scan=lambda: seen.append(("scan", GW.LATE["tick"])),
                               _round_start=lambda defer_grant: seen.append(("tick", cursor.round, GW.LATE["tick"])))
    monkeypatch.setattr(W, "_after_prompt", lambda self: None), monkeypatch.setattr(W, "_seat_rows_tick", lambda self: None)
    W.after_replay(me, posted=lambda: seen.append("posted"))
    assert seen == ["posted", ("tick", 8, looked), ("scan", False)]                  # (round 7 is launched: what goes out here is the next one's)
    assert GW.LATE["t"] == GW.TICKED["t"] and me._ticked == 8


def test_the_switch(monkeypatch):
    monkeypatch.delenv(A.ENV_FIRST, raising=False)
    assert A.first_on()
    for v in ("0", "off", "false"):
        monkeypatch.setenv(A.ENV_FIRST, v)
        assert not A.first_on()
