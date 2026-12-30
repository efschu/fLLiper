# SPDX-License-Identifier: Apache-2.0
"""DS41 PREFIX: a prompt goes on where its conversation is known (models/deepseek_v41_keep, mem_cache/state_radix_cache), on the small random model of the ahead test: the real model code reads the
prompts, the real rounds one behind the other decode, the real tree and allocator stand beside them, a real request goes through. Every token of every answer is judged by the sequence form that read
the same text from its first token on."""
import contextlib
import dataclasses
import functools
import logging
import random
import types
from array import array

import numpy as np
import pytest
import torch
from test_deepseek_v41_ahead_1227 import CTX, DEV, NOISE, Judge, Oracle, Served, make_toy, text_of
from test_deepseek_v41_step_1227 import HD, VOCAB, first_of_equals, torch_forms  # noqa: F401

import test_deepseek_v41_ahead_1227 as AH
from flliper.srt import runtime_context
from flliper.srt.managers import schedule_batch as SB
from flliper.srt.formhp_talks_ram import NoRoom
from flliper.srt.mem_cache import state_radix_cache as SR
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from flliper.srt.mem_cache.base_prefix_cache import EvictParams
from flliper.srt.mem_cache.cache_init_params import CacheInitParams
from flliper.srt.mem_cache.memory_pool import ReqToTokenPool
from flliper.srt.model_executor.forward_batch_info import ForwardMode
from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_keep as KEEP
from flliper.srt.models.deepseek_v41_step import Fixed
from flliper.srt.sampling.sampling_params import SamplingParams
from flliper.srt.server_args import ServerArgs

THINK, ENDTHINK, EOS = 3, 4, 2
ARGS = functools.lru_cache(None)(lambda: ServerArgs(model_path="dummy", page_size=2))


class Rows(Oracle):
    """... that keeps rows of what it has read, as the drafter does."""

    def __init__(self, right, seed, ring):
        super().__init__(right, seed)
        self.window = torch.zeros((3, ring, HD))

    def read(self, tapped, pos, talk=None):
        for i, w in enumerate(self.window):
            w.index_copy_(0, pos % w.shape[0], D.quant_e4m3(torch.nan_to_num(tapped[:, i * HD: (i + 1) * HD])))


class Chat(Served):
    """The model with what it keeps, the runtime's tree, and requests one after the other. ``strength``: what a request's own strength of the projection does to every block."""

    def __init__(self, toy, mp, seed=0, right=0.8, hot=False, filed=False, rows_mib=1.0, anchors=48, pool=4096, seats=2):
        text = toy[0]
        mp.setattr(text, "back", KEEP.BACK), mp.setattr(D, "MIN_ROWS", 8)
        self.strength = 0.0
        mp.setattr(text, "projected", lambda l, y, kind="attn": y * (1.0 + self.strength), raising=False)
        mp.setattr(AH, "Fixed", functools.partial(Fixed, spare=KEEP.SPARE)), mp.setattr(AH, "Oracle", functools.partial(Rows, ring=text.cfg.window + 18 + KEEP.BACK))
        mp.setattr(runtime_context._CONTEXT, "_server_args", ARGS())
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        super().__init__(toy, seed, right, hot, filed=filed)
        s = self.s
        s.lm_head, s.logits_processor, s._prompt_pass, s._bench = None, (lambda ids, x, head, fb: x), (lambda fb, n: contextlib.nullcontext()), None
        s.keeper = self.keeper = KEEP.Keeper(s, rows_mib, anchors)
        self.pool, self.alloc = ReqToTokenPool(seats, CTX + 64, "cpu", False), PagedTokenToKVPoolAllocator(pool, 2, torch.float32, "cpu", None, False)
        ctx = types.SimpleNamespace(tp_worker=types.SimpleNamespace(model_runner=types.SimpleNamespace(model=s)), disable_radix_cache=False,
                                    params=CacheInitParams(disable=False, req_to_token_pool=self.pool, token_to_kv_pool_allocator=self.alloc, page_size=2))
        self.tree = SR.cache_for(ctx)
        assert type(self.tree) is SR.StateRadixCache and self.keeper.tree is self.tree
        self.asked, self.passes, self.holes = 0, [], False

    def _slots(self, req, a, e):
        """Places in the token pool for the positions from ``a`` to ``e``, whole pages of them."""
        row = self.pool.req_to_token[req.req_pool_idx]
        if a % 2 and a < e:
            row[a] = row[a - 1] + 1
            a += 1
        if a < e:
            need = (e - a + 1) // 2 * 2
            if self.alloc.available_size() < need:
                self.tree.evict(EvictParams(num_tokens=need - self.alloc.available_size()))
            got = self.alloc.alloc(need)
            row[a: a + need] = got

    def _read(self, req, first, n, whole):
        ids = torch.tensor(req.full_untruncated_fill_ids[first: first + n])
        fb = types.SimpleNamespace(contains_mm_inputs=None, forward_mode=ForwardMode.EXTEND, req_pool_indices=torch.tensor([req.req_pool_idx]), extend_seq_lens=torch.tensor([n]),
                                   orig_seq_lens=torch.tensor([whole]), return_logprob=req.return_logprob, is_prefill_only=False, reqs=[req])
        self.passes.append((first, n))
        return self.s.forward(ids, torch.arange(first, first + n), fb)

    def _step(self, req, at, token):
        """A token by a round the scheduler launches (a grammar, a penalty): the model's decode forward, the scheduler's own sampling."""
        fb = types.SimpleNamespace(contains_mm_inputs=None, forward_mode=ForwardMode.DECODE, req_pool_indices=torch.tensor([req.req_pool_idx]), positions=torch.tensor([at]),
                                   input_ids=torch.tensor([token]), reqs=[req])
        rounds = self.s.fixed.number
        row = self.s.forward(fb.input_ids, fb.positions, fb).next_token_logits[0]
        if self.s.fixed.number > rounds:
            self.s._draft()                                                                     # (recorded, the drafter follows every round: after_decode_replay)
        return int(row.argmax())

    def ask(self, ids, n, pieces=(), key=None, strength=0.0, leaves=None, logprob=False, judged=True, admitted=None, scheduled=False):
        """One request: the prompt in ``pieces`` and a rest, ``n`` tokens said. ``leaves`` = it is given up behind so many pieces; ``scheduled``: the scheduler launches its rounds, and one more than it needs
        (it sees the end of an answer a step late). -> (cached, what was said)"""
        self.asked, self.strength = self.asked + 1, strength
        req = self.req = SB.Req(f"r{self.asked}", None, array("q", ids), SamplingParams(max_new_tokens=n), extra_key=key, return_logprob=logprob)
        req.logprob_start_len = -1                                                              # (of the answer alone, as the entry points say it)
        req.init_next_round_input(self.tree)
        cached = len(req.prefix_indices)
        self.tree.inc_lock_ref(req.last_node)
        if admitted is not None:
            admitted(self)
        req.req_pool_idx = self.pool.alloc([req])[0]
        self.pool.req_to_token[req.req_pool_idx, :cached] = req.prefix_indices.int()
        at, cuts = cached, [*pieces]
        while at < len(ids):
            e = min(len(ids), at + (cuts.pop(0) if cuts else len(ids)))
            self._slots(req, at, e)
            req.set_extend_range(at, e)
            req.kv_committed_len = e
            x = self._read(req, at, e - at, len(ids))
            at = e
            if leaves is not None and len(self.passes) and len(pieces) - len(cuts) >= leaves:
                break
            if e < len(ids):
                self.tree.cache_unfinished_req(req, chunked=True)
        said, judge = [], Fresh(self, list(ids)) if judged and at == len(ids) else None
        if judge is not None:
            judge.like(self.keeper.st)
        if at == len(ids) and leaves is None:
            row = x[-1:] @ self.w.get("head")
            said = [int((row + NOISE[len(ids) - 1] if self.hot else row).argmax())]
            req.output_ids.append(said[0])
            if n > 1:
                self.tree.cache_unfinished_req(req)
                if not scheduled:
                    self.ahead.begin(self.s._states[req.req_pool_idx], self)
                for i in range(n - 1):
                    p = len(ids) + i
                    self._slots(req, p, p + 1)
                    req.kv_committed_len = p + 1
                    said.append(self._step(req, p, said[-1]) if scheduled else self.ahead.token(p, said[-1]))
                    req.output_ids.append(said[-1])
                    self.card.idle()
                if scheduled:
                    self._step(req, len(ids) + n - 1, said[-1])
        self.tree.cache_finished_req(req)
        self.pool.free(req)
        self.ahead.land()
        if judge is not None:
            for t in said:
                judge.says(t)
        self.sound()
        return cached, said

    def give_up(self, req):
        """The scheduler lets go of a request one of whose passes has failed: by its own count all of that pass's tokens were computed."""
        self.tree.cache_finished_req(req), self.pool.free(req)

    def sound(self):
        """Nothing is lost or given away twice; whoever is in the tree has its rows somewhere (``holes``: or is read again)."""
        k = self.keeper
        while k._land(True, True):
            k._send(np.zeros(0, np.int32), True)                                                # (a turn of the scheduler)
        self.tree._give_back()
        held = int(self.tree.total_size())
        assert self.alloc.available_size() + held == self.alloc.size, (self.alloc.available_size(), held)
        assert np.flatnonzero(k.home.store._used).tolist() == sorted(k.place[k.place >= 0].tolist()) and k.home.store.n <= k.places
        stack, seen = [(c, 0) for c in self.tree.root_node.children.values()], set()
        while stack:
            node, start = stack.pop()
            pages = self.tree.pages(node.value)
            assert not seen & set(pages.tolist())
            seen |= set(pages.tolist())
            places = np.arange(start // 2, start // 2 + len(pages))
            on_card = np.zeros(len(pages), bool)
            inside = places < k.n_card
            on_card[inside] = k.card[places[inside]] == pages[inside]
            assert self.holes or (on_card | (k._where(pages) >= 0)).all()
            for off, a in getattr(node, "marks", ()):
                assert a.dead or start + off in a.sums and a.marks > 0
            stack += [(c, start + len(node.key)) for c in node.children.values()]
        assert len(k.held) <= k.most

    def learn(self, ids, n):
        """The drafter knows the answer to this prompt."""
        return self.answer(ids, n)


def like(a, b):
    """The rows of ``a`` are those of ``b``. Two rows of different tokens are 1.4 apart. The same tokens computed in other company -- by rounds, in pieces -- have a value now and then whose rounding
    falls the other way: nothing at all or 0.2 in the tables, 0.7 where one of this small model's six experts gives way to another behind it (with no prefix in it just as with one)."""
    d = (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-9)
    return not len(b) or float(d.max()) < 1.2 and float(d.median()) < 0.1


class Fresh(Judge):
    """The sequence form that has read the prompt from its first token on."""

    def like(self, st):
        """``st`` stands where a fresh read stands: every row in front of it, every block's window, the drafter's."""
        c, n, want = self.x.text.cfg, self.st.pos, self.st
        assert st.pos == n and st.ngram.tolist() == want.ngram.tolist()
        for s in c.kv_sources:
            m = n // c.ratios[s]
            assert not m or like(D.unpack_rows(st.rows[s][:m]), D.unpack_rows(want.rows[s][:m])), s
            assert not m or like(st.keys[s][:m].float(), want.keys[s][:m].float()), s
            assert (st.open[s] is None) == (want.open[s] is None)
            for a, b in zip(st.open[s] or (), want.open[s] or ()):
                assert like(a, b)
        k = min(n, c.window - 1)
        for l in range(c.layers):
            assert int(st.window[l].shape[0]) >= k and like(st.window[l][-k:], want.window[l][-k:]), l
        d = self.x.s.drafter
        k = min(n, c.window)
        tapped = torch.cat([want.tapped[l] for l in d.targets], -1)[-k:]
        for i, w in enumerate(d.window):
            assert like(w[torch.arange(n - k, n) % w.shape[0]], D.quant_e4m3(tapped[:, i * HD: (i + 1) * HD])), i



@pytest.fixture(scope="module")
def toy():
    return make_toy((1, 3))                                                                     # (as in the checkpoint: no Engram rows from the last source on, where a prompt's first tokens are spared)


@pytest.fixture
def chat(toy, monkeypatch):
    if DEV != "cpu":
        pytest.skip("the card is played on the CPU")
    return lambda **kw: Chat(toy, monkeypatch, **kw)


# ---- the ways a conversation goes on ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n,filed", [(41, False), (42, True), (64, False), (128, False), (7, False), (90, True)])
def test_the_thinking_falls_out_of_the_next_prompt(chat, n, filed):
    """Without tools a prompt ends in <think>, and the next one has </think> there: it shares all but the last token, wherever that lies in a group."""
    x = chat(filed=filed)
    ids = text_of(n - 1, n) + [THINK]
    x.learn(ids, 30)
    cached, said = x.ask(ids, 30)
    assert cached == 0
    for turn in range(3):
        nxt = ids[:-1] + [ENDTHINK] + said[-9:] + text_of(6 + turn, turn) + [THINK]
        x.learn(nxt, 20)
        cached, said = x.ask(nxt, 20)
        assert cached == (len(ids) - 1) // 2 * 2, (turn, cached)
        assert x.passes[-1] == (cached, len(nxt) - cached)
        ids = nxt


@pytest.mark.parametrize("n,m", [(41, 24), (42, 25), (64, 32), (17, 60), (5, 2), (30, 1)])
def test_with_tools_the_whole_answer_stays(chat, n, m):
    x = chat(right=0.95)
    ids = text_of(n, n)
    x.learn(ids, m)
    _c, said = x.ask(ids, m)
    for turn in range(3):
        before, ids = len(ids) + len(said) - 1, ids + said + text_of(5 + turn, turn)            # (the last token said was never computed)
        x.learn(ids, m)
        cached, said = x.ask(ids, m)
        assert cached == before // 2 * 2, (turn, cached, before)


@pytest.mark.parametrize("n", [1, 2, 3, 63, 64, 65, 128, 192, 100])
def test_a_prompt_that_is_known_whole(chat, n):
    """Its last token is computed all the same, and the drafter gets what it needs: the same answer from the same rows."""
    x = chat()
    ids = text_of(n, 100 + n)
    x.learn(ids, 12)
    first = x.ask(ids, 12)
    for again in range(3):
        cached, said = x.ask(ids, 12)
        assert cached == (n - 1) // 2 * 2 and x.passes[-1] == (cached, n - cached) and n - cached in (1, 2)
        assert said == first[1] or n > 64                                                       # (what the prompt has left is looked at by Fresh.like, the drafter's rows as well)


def test_the_conversation_parts_in_the_middle(chat, monkeypatch):
    """An earlier message is written anew: the prompt goes on from the last place in front of it, and between two pieces only if the upper blocks get the tokens they need."""
    monkeypatch.setattr(KEEP, "APART", 24)
    x, need = chat(), 1 + KEEP.BACK + 4 * 15
    ids = text_of(200, 1)
    x.ask(ids, 5, pieces=(30, 30, 30, 30))
    places, got = [p for e in (30, 60, 90, 120) for p in range(e, e - KEEP.BACK - 1, -2)], set()
    for part, rest in ((100, 120), (100, 60), (100, 58), (61, 150), (61, 68), (59, 120), (59, 60), (59, 35), (59, 34), (95, 40), (31, 40), (29, 200), (21, 200), (89, 100), (199, 20), (193, 9)):
        want = max((p for p in places if p <= part and part + rest - p >= need), default=0)
        want = want if part < 192 else 198 if part == 199 else 192                              # (the prompt's end serves its last eight tokens, however short the rest)
        new = ids[:part] + [(ids[part] + 1) % VOCAB] + text_of(rest - 1, 7 * part + rest)
        cached, _said = x.ask(new, 4)
        assert cached == want, (part, rest, cached, want)
        got.add(cached)
    assert {0, 28, 58, 60, 88, 90, 192, 198} <= got, got


def test_a_place_in_the_middle_of_a_group(chat):
    """Prompts and answers of every length, prompts that part at every place: no match ends inside a group of two."""
    x, rng = chat(right=0.9), random.Random(4)
    whole = text_of(150, 9)
    for turn in range(24):
        n, m = rng.randrange(3, 120), rng.randrange(1, 12)
        ids = whole[:n] + [ENDTHINK] * rng.randrange(2) + text_of(rng.randrange(1, 9), turn)
        x.learn(ids, m)
        cached, said = x.ask(ids, m, pieces=[rng.randrange(1, 50) for _ in range(rng.randrange(3))])
        assert cached % 2 == 0 and cached < len(ids)
        if rng.random() < 0.5:
            whole = ids + said + whole[len(ids) + len(said):]


@pytest.mark.parametrize("chunk", [1000, 50, 24])
def test_through_the_runtime_s_own_admission(chat, monkeypatch, chunk):
    """... its batch and its release: PrefillAdder, ScheduleBatch, maybe_cache_unfinished_req, release_kv_cache, for a conversation of five questions and another one in between."""
    from flliper.srt.managers.schedule_policy import AddReqResult, PrefillAdder
    from flliper.srt.mem_cache.common import maybe_cache_unfinished_req, release_kv_cache
    from flliper.srt.speculative.spec_info import SpeculativeAlgorithm

    monkeypatch.setattr(KEEP, "APART", 24)
    x = chat(right=0.9)
    config = types.SimpleNamespace(vocab_size=VOCAB, is_encoder_decoder=False, is_multimodal=False, hf_config=None)

    def serve(ids, n):
        x.asked += 1
        req = SB.Req(f"s{x.asked}", None, array("q", ids), SamplingParams(max_new_tokens=n), eos_token_ids={EOS}, vocab_size=VOCAB)
        req.logprob_start_len, chunked, cached, pieces = -1, None, None, []
        while cached is None or chunked is not None:
            if chunked is not None:                                                             # (Scheduler.stash_chunked_request)
                maybe_cache_unfinished_req(chunked, x.tree, chunked=True)
            adder = PrefillAdder(page_size=2, tree_cache=x.tree, token_to_kv_pool_allocator=x.alloc, running_batch=None, new_token_ratio=1.0, rem_input_tokens=10 ** 6, rem_chunk_tokens=chunk,
                                 num_mixed_decode_tokens=0)
            if chunked is None:
                req.init_next_round_input(x.tree)
                cached = len(req.prefix_indices)
                assert adder.add_one_req(req, truncation_align_size=None) in (AddReqResult.CONTINUE, AddReqResult.OTHER)
                chunked = adder.new_chunked_req
            else:
                chunked.init_next_round_input()
                chunked = adder.add_chunked_req(chunked)
            assert adder.can_run_list == [req]
            if chunked is not None:
                chunked.inflight_middle_chunks += 1
            b = SB.ScheduleBatch.init_new([req], x.pool, x.alloc, x.tree, config, False, SpeculativeAlgorithm.NONE, chunked_req=chunked)
            b.prepare_for_extend()
            first, end = int(req.extend_range.start), int(req.extend_range.end)
            pieces.append(end - first)
            row = x._read(req, first, end - first, len(ids))[-1:] @ x.w.get("head")
            if chunked is not None:
                chunked.inflight_middle_chunks -= 1
        assert req.cached_tokens == cached and sum(pieces) == len(ids) - cached and max(pieces) <= chunk and all(p % 2 == 0 for p in pieces[:-1])
        said = [int(row.argmax())]
        req.output_ids.append(said[0])
        maybe_cache_unfinished_req(req, x.tree)
        x.ahead.begin(x.s._states[req.req_pool_idx], x)
        b.output_ids = torch.tensor(said)
        for i in range(n - 1):
            b.prepare_for_decode()
            assert req.kv_committed_len == len(ids) + i + 1
            said.append(x.ahead.token(len(ids) + i, said[-1]))
            req.output_ids.append(said[-1])
            b.output_ids = torch.tensor(said[-1:])
        release_kv_cache(req, x.tree)
        x.ahead.land()
        judge = Fresh(x, list(ids))
        for t in said:
            judge.says(t)
        x.sound()
        return cached, said

    ids, other = text_of(131, 1), text_of(90, 2)
    x.learn(ids, 12)
    cached, said = serve(ids, 12)
    assert cached == 0
    for turn in range(4):
        before, ids = (len(ids) + 11) // 2 * 2, ids + said + text_of(7 + turn, turn)
        if turn == 2:
            assert serve(other, 5)[0] == 0
        x.learn(ids, 12)
        cached, said = serve(ids, 12)
        assert cached == before, turn
    assert serve(other, 5)[0] == 88
    assert not x.tree.evictable_leaves - set(x.tree.evictable_leaves) and x.tree.protected_size() == 0


def test_rounds_the_scheduler_launches(chat):
    """... leave the same behind, with a step too many at the end and between requests that go the other way."""
    x = chat(right=0.95)
    ids = text_of(51, 6)
    for turn in range(6):
        x.learn(ids, 22)
        cached, said = x.ask(ids, 22, scheduled=turn % 3 < 2)
        assert cached == (0 if not turn else before // 2 * 2), turn
        before, ids = len(ids) + 21, ids + said + text_of(3 + turn, turn)


# ---- given up, failed ------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n,gone", [(40, 1), (40, 2), (41, 9), (64, 30)])
def test_the_asker_leaves_in_the_middle_of_an_answer(chat, n, gone):
    """A round is ahead on the card then, and what it writes is nobody's."""
    for seed in range(3):
        x = chat(seed=seed, right=0.97)
        ids = text_of(n, 5)
        answer = x.learn(ids, 60)
        _c, said = x.ask(ids, gone)
        assert said == answer[:gone]
        nxt = ids + said + text_of(9, 3)
        x.learn(nxt, 25)
        cached, _said = x.ask(nxt, 25)
        assert cached == (n + gone - 1) // 2 * 2 if gone > 2 else cached >= (n - KEEP.BACK)


@pytest.mark.parametrize("pieces,leaves", [((60, 60), 1), ((60, 60), 2), ((100, 20), 2), ((7,), 1)])
def test_the_asker_leaves_in_the_middle_of_a_prompt(chat, monkeypatch, pieces, leaves):
    monkeypatch.setattr(KEEP, "APART", 16)
    x = chat()
    one, two = text_of(80, 1), text_of(200, 2)
    x.ask(one, 9)
    assert x.ask(two, 5, pieces=pieces, leaves=leaves) == (0, [])
    want = {(60, 1): 60, (60, 2): 120, (100, 2): 100, (7, 1): 0}[pieces[0], leaves]             # (the second piece of 20 tokens was too short for a place of its own)
    cached, _said = x.ask(two, 9)
    assert cached == want                                                                       # what it had read is not read again
    assert x.ask(one, 9)[0] == 78


def test_the_asker_leaves_before_the_first_pass(chat):
    """The conversation on the card stays there."""
    x = chat()
    ids = text_of(80, 1)
    x.ask(ids, 9)
    req = SB.Req("gone", None, array("q", text_of(50, 2)), SamplingParams(max_new_tokens=4))
    req.init_next_round_input(x.tree)
    x.tree.inc_lock_ref(req.last_node)
    req.req_pool_idx = x.pool.alloc([req])[0]
    x.tree.cache_finished_req(req), x.pool.free(req)
    x.sound()
    stands = not x.keeper.closed
    assert x.keeper.n_card == 44 and x.ask(ids, 9)[0] == 78 and x.keeper.count["loaded"] == (0 if stands else 39)


def broken(x, at_block, times=1):
    """The ``at_block``-th block's experts fail so many times."""
    real, left = x.text.experts, [times]

    def experts(l, *a):
        if l == at_block and left[0]:
            left[0] -= 1
            raise MemoryError("the pass does not fit")
        return real(l, *a)

    return experts


@pytest.mark.parametrize("block,piece", [(0, 60), (3, 60), (5, 110), (7, 110)])
def test_a_pass_that_fails_has_computed_nothing(chat, monkeypatch, block, piece):
    """The blocks it came through had its rows in their windows: computed once more, the piece would have read them twice."""
    x = chat()
    ids = text_of(140, 3)
    x.ask(text_of(50, 1), 6)
    forward, seen = x._read, []

    def read(req, first, n, whole):
        if first == piece and not seen:
            seen.append(first)
            with monkeypatch.context() as mp:
                mp.setattr(x.text, "experts", broken(x, block))
                with pytest.raises(MemoryError):
                    forward(req, first, n, whole)
        return forward(req, first, n, whole)

    x._read = read
    cached, said = x.ask(ids, 20, pieces=(60, 50))
    assert seen == [piece] and cached == 0 and len(said) == 20
    # ... and one that is not tried again: the conversation is what it was in front of it
    x._read = forward
    more = ids + said + text_of(70, 4)
    with monkeypatch.context() as mp:
        mp.setattr(x.text, "experts", broken(x, block))
        with pytest.raises(MemoryError):
            x.ask(more, 5)
    x.give_up(x.req)
    assert x.keeper.n == x.keeper.last == 158 and x.keeper.n_card == 79
    cached, _said = x.ask(more, 9)
    assert cached == 158


class Torn(list):
    """The tables on the card: a copy that fails has copied three of them."""

    def __iter__(self):
        for i, t in enumerate(super().__iter__()):
            if i == 3:
                self.step("the rows")
            yield t


class Fault:
    """The ``left``-th step of the next beginning fails, or the first one of the name ``only``: a run of rows half copied, a page looked up, a block's rows packed or unpacked,
    the books, the new state, its line."""

    def __init__(self, x, mp, kind):
        self.kind, self.left, self.only, self.on, self.at = kind, 0, None, False, None
        k, f, step, begin = x.keeper, x.s.fixed, self.step, x.keeper.begin
        k.home.tables = Torn(k.home.tables)
        k.home.tables.step = step

        def counted(owner, name):
            real = getattr(owner, name)
            mp.setattr(owner, name, lambda *a, **kw: (step(name), real(*a, **kw))[1])

        for owner, names in ((k.home.store, ("take",)), (torch, ("arange", "stack")), (k, ("_where", "stands", "_stand", "_say")), (x.tree, ("anchor", "pages")), (f, ("state",))):
            for name in names:
                counted(owner, name)
        mp.setattr(KEEP, "FORMS", {n: (lambda t, there=there: (step("pack"), there(t))[1], lambda t, back=back: (step("unpack"), back(t))[1]) for n, (there, back) in KEEP.FORMS.items()})

        def armed(req, first):
            self.on = True
            try:
                return begin(req, first)
            finally:
                self.on = False

        k.begin = armed

    def step(self, what):
        if self.on and (self.left or self.only == what):
            self.left = max(0, self.left - 1)
            if not self.left:
                self.at, self.only = what, None
                raise self.kind("no room for it")


@pytest.mark.parametrize("then,kind", [("the same request again", RuntimeError), ("the other conversation first", RuntimeError), ("this one first", RuntimeError),
                                       ("the same request again", torch.OutOfMemoryError)])
def test_a_beginning_that_breaks_off(chat, monkeypatch, then, kind):
    """One conversation stands on the card, the other one comes back from host RAM, and its beginning fails, at every step there is: whoever asks next, the same request included, is answered from its own
    rows and its own windows. What is only kept for later costs no request: where the card has no room for that copy it is not kept."""
    monkeypatch.setattr(KEEP, "BLOCKS", 3)
    x = chat(right=0.95, seats=1)
    x.keeper.expects = lambda req, pages: None                                                  # (the beginning brings all of the rows itself)
    x.holes, one, two, forward = True, text_of(33, 1), text_of(30, 2), x._read
    fault, failed, spared = Fault(x, monkeypatch, kind), [], []

    def again(req, first, n, whole):
        try:
            return forward(req, first, n, whole)
        except kind:
            failed.append(fault.at)
            return forward(req, first, n, whole)

    def once(at, only=None):
        """-> there is no such step any more. (Every time the same lengths, so that step ``at`` is the one behind step ``at`` - 1.)"""
        fault.left = 0
        a, b = one + text_of(6, at), two + text_of(5, 500 + at)
        b += x.ask(b, 4, judged=False)[1] + text_of(4, at)
        a += x.ask(a, 4, judged=False)[1] + text_of(3, at)
        fault.left, fault.only, fault.at, n = at * (only is None), only, None, len(failed)
        x._read = again if then == "the same request again" else forward
        try:
            assert x.ask(b, 3)[0] == 38
        except kind:
            failed.append(fault.at)
            x.give_up(x.req)
        x._read = forward
        if fault.left:
            return True
        if len(failed) == n:
            spared.append(fault.at)
        for talk in (b, a) if then == "this one first" else (a, b):
            x.ask(talk, 3)
        return False

    at = next(at for at in range(1, 400) if once(at))
    early = getattr(x, "turns", False)                                                          # (the scheduler has had a turn: the end of the answer is in host RAM, nothing of it is left to the beginning)
    assert at > (15 if early else 30) and len(failed) + len(spared) == at - 1, (at, len(failed), len(spared))
    for n, step in enumerate(("the rows", "stands")):                                           # (the tree looks up a page more now and then, and a step is passed over)
        assert not once(400 + n, step) and failed[-1] == step
    assert {"the rows", "unpack", "stands", "state", "_stand", "_say", "anchor", "pages", "_where"} <= set(failed), set(failed)
    if early:
        assert "pack" not in failed and not spared and x.keeper.count["refused"] == 0
    elif kind is RuntimeError:
        assert {"pack", "arange"} <= set(failed) and not spared
    else:
        assert {"pack", "arange"} <= set(spared) and x.keeper.count["refused"] == len(spared)


@pytest.mark.parametrize("why,older", [("no room", True), ("no room", False), ("half of a copy", False), ("no copy at all", False)])
def test_rows_that_cannot_be_kept_stay_on_the_card(chat, why, older):
    """An answer is over and host RAM has no room, or the copy fails: what was used longest ago goes for it, if there is anything; else the conversation stays where it is, and its next question goes on there."""
    x = chat(right=0.95)
    k, first, ids = x.keeper, text_of(60, 1), text_of(90, 2)
    if older:
        x.ask(first, 9)
    take, out, left = k.home.store.take, k.home.out, [1]

    def fails(real, *a):
        if left[0]:
            left[0] -= 1
            if why == "half of a copy":
                real(a[0][:20], a[1][:20])
            raise NoRoom("no host page") if why == "no room" else RuntimeError("the copy broke off")
        return real(*a)

    if why == "no room":
        k.home.store.take = lambda n: fails(take, n)
    else:
        k.home.out = lambda *a: fails(out, *a)
    _c, said = x.ask(ids, 9)
    assert left == [0] and k.count["refused"] == (not older) and (k.may_close or k.closed) == older and (k.home.store.n > 49 if older else k.home.store.n == 0)
    ids = ids + said + text_of(5, 3)
    assert x.ask(ids, 9)[0] == 98 and k.home.store.n > 49 and (k.may_close or k.closed)                       # (the next time there was room)
    assert x.ask(first, 9)[0] < (60 if older else 1) and x.ask(ids, 9)[0] > 98


@pytest.mark.parametrize("step", ["stands", "state", "unpack", "_say"])
def test_the_same_request_again_behind_its_own_answer(chat, monkeypatch, step):
    """The state the last answer has left stands at the very place the next question goes on from, and in the same slot; its windows are those of the prompt before that answer. Nobody goes on in it."""
    x = chat(right=0.95, seats=1)
    x.holes, forward, fault = True, x._read, Fault(x, monkeypatch, RuntimeError)

    def again(req, first, n, whole):
        try:
            return forward(req, first, n, whole)
        except RuntimeError:
            return forward(req, first, n, whole)

    for n in range(2, 12):
        ids = text_of(30, n)
        said, fault.only, fault.at = x.ask(ids, n, judged=False)[1], step, None
        x._read = again
        assert x.ask(ids + said + text_of(5, n), 3)[0] == (29 + n) // 2 * 2 and fault.at == step
        x._read = forward


def test_a_place_the_card_has_no_room_to_copy(chat, monkeypatch):
    """The end of a prompt is not kept then; the answer is said all the same, and the next question goes on from an earlier place, or from the beginning."""
    x, real, left = chat(), KEEP.freeze, [1]

    def freeze(blocks, at=None):
        if left[0]:
            left[0] -= 1
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 4.00 MiB")
        return real(blocks, at)

    monkeypatch.setattr(KEEP, "freeze", freeze)
    ids = text_of(61, 1)
    assert x.ask(ids, 1)[0] == 0 and x.keeper.count["refused"] == 1 and not x.keeper.held
    assert x.ask(ids, 1)[0] == 0 and x.ask(ids, 1)[0] == 60


# ---- several conversations -------------------------------------------------------------------------------------------------------------------------
def test_two_conversations_in_turn(chat):
    x = chat(right=0.9)
    talks = {"a": text_of(90, 1), "b": text_of(61, 2), "c": text_of(130, 3)}
    known = {}
    for turn in range(9):
        k = "abcbacbba"[turn]
        x.learn(talks[k], 14)
        cached, said = x.ask(talks[k], 14)
        assert cached == known.get(k, 0), (turn, k)
        known[k] = (len(talks[k]) + 13) // 2 * 2
        talks[k] = talks[k] + said + text_of(4, turn)
    assert x.keeper.count["saved"] > 100 and x.keeper.count["loaded"] > 100
    assert [x.keeper.count[k] for k in ("bf16", "fp32", "unlike")] == [0, 0, 0]


def test_a_conversation_alone_is_kept_behind_every_answer_and_brought_back_never(chat):
    """Its rows go to host RAM when an answer is over, each once; where nobody has taken its place they still stand there."""
    x = chat()
    ids = text_of(100, 1)
    for turn in range(5):
        _c, said = x.ask(ids, 10)
        assert x.keeper.count["saved"] == x.keeper.home.store.n == (len(ids) + 9) // 2 and x.keeper.may_close
        ids = ids + said + text_of(3, turn)
    assert x.keeper.count["loaded"] == 0 and x.keeper.nbytes()[1] == x.keeper.count["saved"] * x.keeper.width


def waits(x, ids):
    """A prompt the scheduler has seen and not begun."""
    req = SB.Req("waits", None, array("q", ids), SamplingParams(max_new_tokens=3))
    req.logprob_start_len = -1
    req.init_next_round_input(x.tree)
    return req


def test_rows_come_while_the_prompt_waits(chat):
    """As soon as the tree has found its place, in front of the pass; the beginning finds them there. Not twice, not over a conversation that is not kept, and somebody else may be read first."""
    x = chat(right=0.95)
    k, a, b, seen = x.keeper, text_of(90, 1), text_of(70, 2), []
    a += x.ask(a, 9)[1] + text_of(3, 1)
    b += x.ask(b, 9)[1] + text_of(3, 2)
    came = lambda x: seen.append((k.count["ahead"], int((k.card[:49] == k.tree.pages(x.req.prefix_indices)).sum())))  # noqa: E731
    assert x.ask(a, 9, admitted=came)[0] == 98 and seen == [(49, 0)] or seen == [(0, 0)]        # (in the books once somebody looks)
    assert k.count["ahead"] == k.count["loaded"] == 49
    req = waits(x, b)
    req.init_next_round_input(x.tree)
    k._land(True)
    assert k.count["ahead"] == 49 + 39 and k.may_close
    assert x.ask(a, 9)[0] == 100                                                                # (whoever is read first is right all the same)
    n, whole, k._to_save = k.count["ahead"], k._to_save, lambda pages: np.array([1])
    waits(x, b)
    k._to_save = whole
    assert k.count["ahead"] == n and k.job is None and x.ask(b, 9)[0] == 78


def test_the_rows_that_come_back_are_the_ones_that_went(chat):
    x = chat()
    a, b = text_of(150, 1), text_of(170, 2)
    x.ask(a, 5)
    f, c = x.s.fixed, x.text.cfg
    want = [t[: 154 // c.ratios[s]].view(torch.uint8).clone() for s in c.kv_sources for t in (f.rows[s], f.keys[s])]
    x.ask(b, 5)
    assert x.ask(a + [EOS], 1)[0] == 150
    got = [t[: 150 // c.ratios[s]].view(torch.uint8) for s in c.kv_sources for t in (f.rows[s], f.keys[s])]
    assert all(torch.equal(g, w[: len(g)]) for g, w in zip(got, want))


@pytest.mark.parametrize("what", ["out", "into", "_stand", "forget"])
def test_mutants(chat, what):
    """Without one of these the answers are wrong, or somebody notices."""
    x = chat(right=1.0, pool=400 if what == "forget" else 4096)
    if what == "out":
        real = x.keeper.home.out
        x.keeper.home.out = lambda at, to, behind=(): (real(at, to, behind), [r.__setitem__(to, 0) for r in x.keeper.home.store.rows])[0]
    elif what == "_stand":
        real = x.keeper._stand
        x.keeper._stand = lambda st, a, first: (real(st, a, first), [w.zero_() for w in st.window])[0]
    elif what == "into":
        x.keeper.home.into = lambda at, to, behind=(): 0.0
    else:
        x.keeper.forget = lambda pages: None
    talks = [text_of(100 + 11 * i, i) for i in range(4)]
    with pytest.raises(AssertionError):
        for turn, i in enumerate((0, 1, 2, 3, 1, 3, 2, 3, 0, 2, 3, 1) if what == "forget" else (0, 1, 0, 2, 0, 3, 3, 1, 2, 0, 1, 3)):
            _c, said = x.ask(talks[i], 12)
            talks[i] = talks[i] + said + text_of(3, turn)


def test_normal_and_abliterated_share_nothing(chat):
    """The strength of the projection is in every row: the tree keeps the two apart by the key the tokenizer gives them, and each goes on in its own rows."""
    x = chat()
    ids = text_of(80, 1)
    by = {}
    for turn, (key, s) in enumerate([(None, 0.0), ("proj:1", 0.25), (None, 0.0), ("proj:1", 0.25), ("proj:1", 0.25), (None, 0.0)]):
        cached, said = x.ask(ids, 16, key=key, strength=s)
        assert cached == (78 if key in by else 0) and by.setdefault(key, said) == said, turn
    assert by[None] != by["proj:1"]


# ---- how much is kept ------------------------------------------------------------------------------------------------------------------------------
def test_the_room_for_rows_is_kept_to(chat):
    """The conversation used longest ago goes first; one longer than all of the room keeps its beginning."""
    bytes_a_page = chat().keeper.width
    x = chat(rows_mib=100 * bytes_a_page / 2**20)
    assert x.keeper.places == 100
    talks = [text_of(90, i) for i in range(4)]
    for t in talks:
        x.ask(t, 3)
    assert x.keeper.home.store.n <= 100
    got = [x.ask(t, 3)[0] for t in talks]
    assert got[0] == 0 and x.keeper.home.store.n <= 100
    assert x.ask(talks[3], 3)[0] == 88
    long = text_of(290, 9)
    x.ask(long, 3, pieces=(100, 100))
    x.ask(talks[0], 3)
    assert x.keeper.home.store.n <= 100
    x.ask(long, 3), x.ask(talks[1], 3)
    nothing = chat(rows_mib=0)
    assert [nothing.ask(t, 3)[0] for t in (talks[0], talks[0], talks[1], talks[0])] == [0, 88, 0, 0]          # only what stands on the card


def test_the_anchor_used_longest_ago_goes_first(chat):
    x = chat(anchors=4)
    talks = [text_of(60, i) for i in range(3)]
    for t in talks:
        x.ask(t, 9)                                                                             # two each: the prompt's end, the answer's
    assert len(x.keeper.held) == 4
    assert [x.ask(t, 9)[0] for t in (talks[2], talks[1])] == [58, 58] and x.ask(talks[0], 9)[0] == 0


def test_one_conversation_has_so_many_anchors_and_an_old_one_goes_with_its_own(chat, monkeypatch):
    """A conversation of many short turns keeps the anchors used last; where all of them together are too many the conversation used longest ago goes, its rows and all."""
    monkeypatch.setattr(KEEP, "OWN", 5)
    x = chat(anchors=8, right=0.95)
    k, old, ids = x.keeper, text_of(60, 1), text_of(40, 2)
    assert x.ask(old, 9)[0] == 0 and len(k.held) == 2
    for turn in range(9):
        ids = ids + x.ask(ids, 4)[1] + text_of(3, turn)
        assert len(k.held) <= 7
    assert len(k.held) == 7 and x.ask(ids, 4)[0] > 90 and x.ask(old, 9)[0] == 58                # five of its own, two of the other one
    n = k.home.store.n
    monkeypatch.setattr(KEEP, "OWN", 100), monkeypatch.setattr(k, "most", 7)
    x.ask(text_of(50, 3), 4), x.ask(old, 9)
    assert len(k.held) <= 7 and k.home.store.n < n + 27 and x.ask(ids[:-3], 4, judged=False)[0] < len(ids) - 5


# ---- what is handed on, and what comes back ----------------------------------------------------------------------------------------------------------
def turn(x):
    """The scheduler's, behind an answer, until nothing is on its way."""
    for _ in range(4):
        x.keeper.tick(types.SimpleNamespace(waiting_queue=[], running_batch=None))


class Disk:
    """Somebody behind the store who keeps what he is told of."""

    def __init__(self, x):
        self.k, self.rows, self.anchors = x.keeper, {}, []
        x.keeper.on_rows, x.keeper.on_anchor = self.took, lambda *a: self.anchors.append(a)

    def took(self, pages, places):
        self.rows.update({int(p): [r[at].copy() for r in self.k.home.store.rows] for p, at in zip(pages, places)})

    def back(self, x, whole=lambda b: b):
        """The longest one into another server. -> whether it is there"""
        a, ids, key, pages = max(self.anchors, key=lambda s: s[0].at)
        n = len(pages) * 2
        places = x.keeper.lend(len(pages))
        for i, p in enumerate(pages):
            for r, b in zip(x.keeper.home.store.rows, self.rows[int(p)]):
                r[places[i]] = whole(b)
        new = KEEP.Anchor(a.at, a.low, a.whole, dict(a.sums))
        new.form, new.rows, new.drafts_form, new.drafts = a.form, a.rows, a.drafts_form, a.drafts
        return x.keeper.bring(ids[:n], key, places, new)


def test_the_end_of_an_answer_follows_its_rows_into_host_ram(chat):
    """Behind the answer, not in front of the next prompt; whoever is told has the tokens, the pages and tensors nobody writes again."""
    x = chat(right=0.95)
    disk, k, ids = Disk(x), x.keeper, text_of(90, 1)
    _c, said = x.ask(ids, 9, key="proj:1", strength=0.25)
    assert k.end is not None and [s[0].at for s in disk.anchors] == [90] and disk.rows
    turn(x)
    assert k.end is None and k.job is None and k.count["refused"] == 0
    (first, *_), (a, tokens, key, pages) = disk.anchors
    assert first.whole and a.at == 98 and a.rows is not None and a.drafts is not None and tokens.tolist() == (ids + said)[:98] and key == "proj:1"
    assert len(pages) == 49 == len(disk.rows) and set(pages.tolist()) == set(disk.rows)
    kept = a.rows.clone(), a.drafts.clone()
    assert x.ask(ids + said + text_of(5, 2), 9, key="proj:1", strength=0.25)[0] == 98
    turn(x)
    assert torch.equal(a.rows, kept[0]) and torch.equal(a.drafts, kept[1]) and disk.anchors[-1][0].at > 98


def test_the_end_is_the_same_whoever_copies_it(chat):
    """Out of the rings by way of the host, and by the card in front of the next prompt: one bit pattern."""
    got = []
    for early in (True, False):
        x = chat(right=0.95)
        disk = Disk(x)
        x.ask(text_of(90, 1), 9)
        if early:
            turn(x)
        x.ask(text_of(20, 2), 1)
        got.append(next(a for a, *_ in disk.anchors if a.at == 98))
    a, b = got
    assert (a.form, a.drafts_form, a.low, a.sums) == (b.form, b.drafts_form, b.low, b.sums) and torch.equal(a.rows, b.rows) and torch.equal(a.drafts, b.drafts)


@pytest.mark.parametrize("when", ["in front of it", "in the middle", "behind it"])
def test_a_question_does_not_wait_for_the_end_of_the_answer_before(chat, monkeypatch, when):
    """It comes while the host packs: that is given up, and the end is copied in front of its first block as ever."""
    x = chat(right=0.95)
    disk, k, ids, left = Disk(x), x.keeper, text_of(90, 1), []
    _c, said = x.ask(ids, 9)
    k._land(True, True)
    k.worker, freeze, seen = types.SimpleNamespace(run=left.append), KEEP.freeze, []
    k.tick(types.SimpleNamespace(waiting_queue=[], running_batch=None))
    assert len(left) == 1 and k.job.anchor is k.end
    job, run = k.job, left.pop()
    if when == "in the middle":
        monkeypatch.setattr(KEEP, "freeze", lambda blocks, at=None, stop=lambda: False: (seen.append(stop()), setattr(job, "stop", True), freeze(blocks, at, stop))[2])
    elif when == "in front of it":
        job.stop = True
    run()
    monkeypatch.setattr(KEEP, "freeze", freeze)
    k.worker = None
    assert job.saved.ended() and (job.error is None) == (when == "behind it") and (when == "behind it" or isinstance(job.error, KEEP.Stopped))
    assert x.ask(ids + said + text_of(5, 2), 9)[0] == 98 and k.end is not None and k.count["refused"] == 0
    assert sum(s[0].at == 98 for s in disk.anchors) == 1                                        # (told once, whoever has copied it)


def test_a_conversation_comes_back_from_the_disk(chat):
    """Into a server that knows nothing, into one that knows its beginning, and into one that knows all of it: its next question goes on at the end of its answer, judged token by token."""
    x = chat(right=0.95)
    disk, ids = Disk(x), text_of(90, 1)
    _c, said = x.ask(ids, 9)
    turn(x)
    more = ids + said + text_of(5, 2)
    for knows in ([], [ids[:60] + text_of(20, 7)], [ids], [ids, ids + said + text_of(2, 9)]):
        y = chat(right=0.95)
        for t in knows:
            y.ask(t, 3, judged=False)
        if knows:
            y.ask(text_of(30, 8), 3)
        n, free = y.keeper.home.store.n, y.alloc.available_size()
        assert disk.back(y)
        y.sound()
        assert y.keeper.home.store.n - n == (free - y.alloc.available_size()) // 2 <= 49
        assert y.ask(more, 9)[0] == 98


def test_only_the_rows_that_are_missing_come_back(chat):
    """The beginning is here, as somebody else has computed it: it needs no places. It has gone by the time the rest is there: nothing is entered."""
    x = chat(right=0.95)
    disk, ids = Disk(x), text_of(90, 1)
    _c, said = x.ask(ids, 9)
    turn(x)
    a, tokens, key, pages = max(disk.anchors, key=lambda s: s[0].at)
    for gone in (False, True):
        y = chat(right=0.95)
        y.ask(ids[:60], 3, judged=False)
        known = y.keeper.there(y.tree._path(array("q", tokens.tolist()), key)[0])
        assert known == 30
        places = y.keeper.lend(len(pages) - known)
        for i, p in enumerate(pages[known:]):
            for r, b in zip(y.keeper.home.store.rows, disk.rows[int(p)]):
                r[places[i]] = b
        new = KEEP.Anchor(a.at, a.low, a.whole, dict(a.sums))
        new.form, new.rows, new.drafts_form, new.drafts = a.form, a.rows, a.drafts_form, a.drafts
        n = y.keeper.home.store.n - len(places)
        if gone:
            while y.tree.drop_oldest():
                n = 0
        assert y.keeper.bring(tokens, key, places, new, known) == (not gone)
        assert y.keeper.home.store.n == (0 if gone else n + len(places))
        y.sound()
        assert y.ask(ids + said + text_of(5, 2), 9)[0] == (0 if gone else 98)


def test_a_conversation_that_comes_back_wrong_is_noticed(chat):
    """MUTANT: other bytes than those that were written. And tokens nobody asked for do no harm."""
    x = chat(right=0.95)
    disk, ids = Disk(x), text_of(90, 1)
    _c, said = x.ask(ids, 9)
    turn(x)
    y = chat(right=0.95)
    assert disk.back(y, lambda b: b ^ 85)
    with pytest.raises(AssertionError):
        y.ask(ids + said + text_of(5, 2), 9)
    z = chat(right=0.95)
    assert disk.back(z) and z.ask(text_of(70, 5), 9)[0] == 0


def test_what_does_not_fit_leaves_nothing_behind(chat):
    x = chat(right=0.95)
    disk, ids = Disk(x), text_of(90, 1)
    x.ask(ids, 9)
    turn(x)
    y = chat(right=0.95, pool=60)                                                               # the token pool is too small for it
    assert not disk.back(y)
    y.sound()
    assert y.keeper.home.store.n == 0
    y = chat(right=0.95, rows_mib=40 * x.keeper.width / 2**20)
    assert y.keeper.lend(49) is None and y.keeper.lend(41) is None and len(got := y.keeper.lend(40)) == 40 and y.keeper.home.store.n == 40
    y.keeper.unlend(got)
    y.ask(text_of(50, 3), 3)
    turn(y)
    y.ask(text_of(20, 4), 3)
    assert y.keeper.lend(20) is not None                                                        # (the conversation used longest ago has gone for them)
    a, tokens, key, pages = max(disk.anchors, key=lambda s: s[0].at)
    for bad in (tokens[:97], tokens[:50]):
        y = chat(right=0.95)
        assert not y.keeper.bring(bad, key, y.keeper.lend(49), a) and y.keeper.home.store.n == 0


def test_a_hook_that_fails_costs_nobody_his_answer(chat, caplog):
    x = chat(right=0.95)
    x.keeper.on_rows = x.keeper.on_anchor = lambda *a: 1 / 0
    ids = text_of(90, 1)
    _c, said = x.ask(ids, 9)
    turn(x)
    assert x.ask(ids + said, 5)[0] == 98 and "could not be handed on" in caplog.text


def test_the_pool_of_tokens_runs_out(chat):
    """The runtime gives away pages of the tree: their rows are forgotten, on the card and in RAM."""
    x, rng = chat(pool=420, right=0.95), random.Random(8)
    talks = [text_of(50 + 10 * i, i) for i in range(5)]
    hits = 0
    for turn in range(40):
        i = rng.randrange(5)
        n = rng.randrange(1, 12)
        cached, said = x.ask(talks[i], n)
        hits += cached > 0
        talks[i] = (talks[i] + said + text_of(3, turn))[:280]
    assert hits > 5


def test_reset(chat):
    x = chat()
    a = text_of(70, 1)
    x.ask(a, 9), x.ask(text_of(50, 2), 9)
    x.tree.reset(), x.alloc.clear()
    assert not x.keeper.held and x.keeper.nbytes() == (0, 0)
    assert x.ask(a, 9)[0] == 0 and x.ask(a, 9)[0] == 68


# ---- nothing is taken that is not right ------------------------------------------------------------------------------------------------------------
def test_an_anchor_of_other_tokens_is_not_used(chat, caplog):
    x = chat()
    ids = text_of(75, 1)
    x.ask(ids, 9)
    for a in x.keeper.held:
        a.sums = {p: s ^ 1 for p, s in a.sums.items()}
    caplog.set_level(logging.INFO, logger=KEEP.__name__)
    cached, said = x.ask(ids, 9)
    assert cached == 0 and len(said) == 9 and x.keeper.count["unlike"] >= 1
    line = [r.getMessage() for r in caplog.records if "DS41 prefix rid=" in r.getMessage()][-1]
    assert "cached 0, read 75, from the beginning: 74 tokens are known, but the anchor at" in line and "belongs to other tokens" in line


def test_the_model_has_computed_other_tokens_than_the_runtime_says(chat):
    """... or fewer: the tree is told only what the model's own record says, no anchor is given to the rest."""
    x = chat()
    ids = text_of(75, 1)
    real = x.keeper.before
    x.keeper.before = lambda st, tokens: real(st, np.array([t if st.pos + i != 40 else (int(t) + 1) % VOCAB for i, t in enumerate(tokens)]))
    real_sound, x.sound = x.sound, lambda: None
    x.ask(ids, 9)
    assert x.keeper.n_card == 20 and not x.keeper.held
    x.keeper.before, x.sound = real, real_sound
    assert x.ask(ids, 9)[0] == 0 and x.ask(ids, 9)[0] == 74


def test_rows_that_are_gone(chat):
    x = chat()
    a, b = text_of(100, 1), text_of(100, 2)
    x.ask(a, 9), x.ask(b, 9)
    path = SR.RadixCache.match_prefix(x.tree, SR.MatchPrefixParams(key=SR.RadixKey(array("q", a)))).device_indices
    x.keeper.forget(x.tree.pages(path)[30:33])                                                  # (three pages of the first one, behind its middle)
    real_sound, x.sound = x.sound, lambda: None
    assert x.ask(a, 9)[0] == 0
    x.sound = real_sound
    assert x.ask(a, 9)[0] == 98 and x.ask(b, 9)[0] == 98


def test_rows_that_are_nowhere_are_not_read(chat):
    x = chat()
    x.ask(text_of(40, 1), 3)
    with pytest.raises(RuntimeError, match="are nowhere"):
        x.keeper._load(np.array([3, 1999], np.int32))


def test_log_probabilities_of_a_prompt(chat, monkeypatch):
    """Every row behind the place is read: between two pieces the upper blocks have no rows for the first of them."""
    monkeypatch.setattr(KEEP, "APART", 24)
    x = chat()
    ids = text_of(200, 1)
    x.ask(ids, 5, pieces=(60, 60))
    new = ids[:130] + text_of(100, 3)
    assert x.ask(new, 3, logprob=True)[0] == 0                                                  # (cached: none of the two places in front of the 130 tokens has the upper blocks' rows)
    new = ids[:130] + text_of(100, 4)
    assert x.ask(new, 3)[0] == 120
    assert x.ask(new, 3, logprob=True)[0] == 228                                                # (its end has all of them)


def test_log_probabilities_of_every_token_of_a_prompt(chat):
    """Asked for from the first token on, the pass brings the row of every token, through all blocks -- not of the last ones alone, as every other prompt's upper blocks do -- and they are the sequence form's."""
    x, rows = chat(), []
    ids = text_of(200, 7)
    x.s.logits_processor = lambda tokens, r, head, fb: (rows.append((tokens.tolist(), r.clone())), r)[1]
    x.ask(ids, 1)
    assert len(rows[0][1]) == 200 and torch.equal(rows[0][1][0], rows[0][1][-1])                # (nobody has asked: one row stands for all of them)
    del rows[:]
    y = chat()
    y.s.logits_processor = x.s.logits_processor
    assert y.ask(ids, 1, logprob=True)[0] == 0
    (tokens, got), = rows[:1]
    want = y.text.rows(torch.tensor(ids), D.V41State.new(y.text.cfg), y.emb[ids])
    assert tokens == ids and got.shape == want.shape
    head = y.w.get("head")
    p, q = torch.log_softmax((got @ head).float(), -1), torch.log_softmax((want @ head).float(), -1)
    at = torch.tensor(ids[1:])[:, None]
    assert float((p[:-1].gather(1, at) - q[:-1].gather(1, at)).abs().median()) < 0.02 and float((p.argmax(-1) == q.argmax(-1)).float().mean()) > 0.95


def test_the_line_of_a_prompt(chat, caplog):
    caplog.set_level(logging.INFO, logger=KEEP.__name__)
    x = chat()
    ids = text_of(75, 1)
    lines = lambda: [r.getMessage() for r in caplog.records if "DS41 prefix rid=" in r.getMessage()]  # noqa: E731
    x.ask(ids, 30)
    assert "rid=r1: prompt 75, cached 0, read 75, from the beginning: nothing is kept" in lines()[-1]
    x.ask(ids[:-1] + [(ids[-1] + 1) % VOCAB] + text_of(19, 2), 9)
    assert "rid=r2: prompt 94, cached 74, read 20, taken up at 74 by the anchor at 75 (the end of an answer or a prompt)" in lines()[-1]
    x.ask([(ids[0] + 1) % VOCAB] + ids, 9)
    assert "rid=r3: prompt 76, cached 0, read 76, from the beginning: no conversation kept begins with these tokens" in lines()[-1]
    x.ask(ids[:40] + text_of(20, 5), 9)
    assert "cached 0, read 60, from the beginning: 40 tokens are known, no place to go on from in front of their end" in lines()[-1]
    assert len(lines()) == 4 and "so far 1 of 4 prompts taken up, 74 of 305 tokens" in lines()[-1]


def test_on_the_card_or_not_the_same_bytes(toy, monkeypatch):
    """The copies themselves, on a card where there is one: the tables' pages to the host and back, an anchor out of the rings and into a new state and the drafter's."""
    text, g = toy[0], torch.Generator(device=DEV).manual_seed(3)
    monkeypatch.setattr(text, "back", KEEP.BACK)
    f, c = Fixed(text, 512, wide=6, spare=KEEP.SPARE), text.cfg
    noise = lambda *shape: D.quant_e4m3(torch.randn(shape, generator=g, device=DEV) * 3)  # noqa: E731
    d = types.SimpleNamespace(window=torch.zeros((3, c.window + 20, 512), device=DEV))
    k = KEEP.Keeper(types.SimpleNamespace(text=text, fixed=f, drafter=d, _round=None, read_prompt=lambda st, at: None), 1.0, 8)
    at = {}
    k.tree = types.SimpleNamespace(pages=lambda v: np.asarray(v, np.int32)[::2] // 2, drop_oldest=lambda but=None: False, anchor=lambda ids, key, first: at["anchor"])
    bytes_ = [t.view(torch.uint8) for s in c.kv_sources for t in (f.rows[s], f.keys[s])]
    one, two = [types.SimpleNamespace(rid=r, origin_input_ids=text_of(300, i), prefix_indices=None, extra_key=None) for i, r in enumerate("ab")]
    st = k.begin(one, 0)
    for t in (*bytes_, ):
        t.copy_(torch.randint(0, 256, t.shape, dtype=torch.uint8, generator=g, device=DEV))
    st.window, st.pos = [noise(c.window + 7, 32) for _ in range(c.layers)], 300
    k.heard(0, one.origin_input_ids)
    f.enter(st)
    ring = d.window.shape[1]
    d.window.copy_(noise(3, ring, 512))
    k.last = 280
    k.stands(np.arange(500, 650, dtype=np.int32))
    a, = k.anchors(300, True)
    at["anchor"], a.marks = a, 1
    assert a.at == 300 and a.rows is None and sorted(a.sums) == [292, 294, 296, 298, 300]
    want, drafts = [t[: 300 // (2 if t.shape[0] < 400 else 1)].clone() for t in bytes_], d.window[:, torch.arange(300 - 23, 296, device=DEV) % ring].clone()
    k.begin(two, 0)
    assert a.form == a.drafts_form == "fp8" and a.rows.shape == (c.layers, c.window + 7, 33) and a.drafts.shape == (3, c.window + 7, 528) and k.count["saved"] == 150
    for t in (*bytes_, d.window, f.window):
        t.zero_()
    one.prefix_indices = np.arange(1000, 1296)
    back = k.begin(one, 296)
    assert back.pos == 296 and all(torch.equal(w, v[:-4]) for w, v in zip(back.window, st.window)) and k.count["loaded"] == 148
    for t, w in zip(bytes_, want):
        m = 296 // (2 if t.shape[0] < 400 else 1)
        assert torch.equal(t[:m], w[:m]) and not t[m:].any()
    assert torch.equal(d.window[:, torch.arange(300 - 23, 296, device=DEV) % ring], drafts)


# ---- the rows of an anchor -------------------------------------------------------------------------------------------------------------------------
def test_an_anchor_comes_back_bit_for_bit():
    g = torch.Generator().manual_seed(1)
    x = D.quant_e4m3((torch.randn((200, 512), generator=g) * torch.exp2(torch.randint(-30, 20, (200, 1), generator=g).float())).to(DEV))
    x[3] = 0.0
    x[4, 5] = -0.0
    x[5] = D.quant_e4m3(torch.full((512,), 448.0, device=DEV) * 0.9)
    p = KEEP.pack_e4m3(x)
    assert p.shape == (200, 528) and torch.equal(KEEP.unpack_e4m3(p).view(torch.int32), x.view(torch.int32))
    form, got = KEEP.freeze([x[:100], x[100:]])
    x = x.cpu()
    assert form == "fp8" and got.shape == (2, 100, 528) and torch.equal(torch.cat([KEEP.FORMS[form][1](r) for r in got]), x)
    wide = (torch.randn((50, 512), generator=g)).to(torch.bfloat16).float()                     # rows of another making
    form, got = KEEP.freeze([x[:50], wide])
    assert form == "bf16" and torch.equal(KEEP.FORMS[form][1](got[1]), wide)
    odd = torch.randn((50, 512), generator=g)
    form, got = KEEP.freeze([x[:50], odd])
    assert form == "fp32" and torch.equal(KEEP.FORMS[form][1](got[1]), odd)


def test_an_anchor_in_another_form_serves_as_well(chat, monkeypatch):
    real = D.quant_e4m3
    monkeypatch.setattr(D, "quant_e4m3", lambda x, block=32: real(x, block) * 1.25)             # (up to seven bits a value)
    x = chat()
    ids = text_of(75, 1)
    x.ask(ids, 30)
    assert x.ask(ids + text_of(5, 1), 9)[0] == 74 and x.keeper.count["bf16"] >= 2 and x.keeper.count["fp8"] == 0


# ---- the start -------------------------------------------------------------------------------------------------------------------------------------
def test_who_keeps_what(monkeypatch):
    from flliper.srt.mem_cache.chunk_cache import ChunkCache

    made = []
    monkeypatch.setattr(SR, "StateRadixCache", lambda params, keeper: made.append(keeper) or "tree")
    M = AH.M
    ctx = lambda model, off=False: types.SimpleNamespace(tp_worker=types.SimpleNamespace(model_runner=types.SimpleNamespace(model=model)), disable_radix_cache=off,  # noqa: E731
                                                         params=CacheInitParams(disable=False, req_to_token_pool=None, token_to_kv_pool_allocator=None, page_size=2))
    host, peer = object.__new__(M), object.__new__(M)
    host.__dict__.update(host=True, keeper="k"), peer.__dict__.update(host=False)
    assert SR.cache_for(ctx(host)) == "tree" and made == ["k"]
    assert type(SR.cache_for(ctx(peer))) is ChunkCache and SR.cache_for(ctx(host, off=True)) is None and SR.cache_for(ctx(types.SimpleNamespace())) is None
    host.__dict__.update(keeper=None)
    assert type(SR.cache_for(ctx(host))) is ChunkCache


def test_the_pages_are_whole_groups(chat):
    from flliper.srt.arg_groups.overrides import _deepseek_v41_overrides as says

    hf = types.SimpleNamespace(compress_ratios=[0, 0, 2, 2, 1], kv_source_layer_ids=[2, 4])
    args = lambda **kw: types.SimpleNamespace(**{"disable_radix_cache": False, "page_size": 1, **kw})  # noqa: E731
    assert says(args(), hf) == says(args(page_size=64), hf) == says(args(page_size=None), hf) == {"page_size": 2}
    assert says(args(page_size=2), hf) == {} and says(args(disable_radix_cache=True), hf) == {}
    x = chat()
    with pytest.raises(ValueError, match="--page-size 2"):
        SR.StateRadixCache(dataclasses.replace(x.tree_params, page_size=1) if hasattr(x, "tree_params") else CacheInitParams(
            disable=False, req_to_token_pool=x.pool, token_to_kv_pool_allocator=x.alloc, page_size=1), x.keeper)
