# SPDX-License-Identifier: Apache-2.0
"""Several DeepSeek-V4.1 conversations at once: each has a place on the card, its rows go to host RAM and come back beside the rounds of the others (models/deepseek_v41_keep), and a prompt stays in the queue until its place is
ready (formhp_places). A small scheduler turns: one prompt a pass, everybody who runs in one round. Memory is played (test_deepseek_v41_tables_1228: what nobody has is 0xFF, and who writes there is found), the card is played
(test_deepseek_v41_ahead_1227), and every token of every answer is judged by the sequence form that read the same text alone."""
import contextlib
import functools
import random
import threading
import time
import types
from array import array

import numpy as np
import pytest
import torch

import test_deepseek_v41_ahead_1227 as AH
import test_deepseek_v41_keep_1227 as KT
import test_deepseek_v41_together_1228 as TO
from test_deepseek_v41_ahead_1227 import DEV, _nobody_owes_the_next_test_a_row, text_of  # noqa: F401
from test_deepseek_v41_keep_1227 import toy  # noqa: F401
from test_deepseek_v41_step_1227 import HD, first_of_equals, torch_forms  # noqa: F401
from test_deepseek_v41_tables_1228 import FEW, Wrote, world  # noqa: F401

from flliper.srt import formhp_hostkv, formhp_places, runtime_context
from flliper.srt import formhp_kv_index_vmm as KI
from flliper.srt.managers import schedule_batch as SB
from flliper.srt.mem_cache import state_radix_cache as SR
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from flliper.srt.mem_cache.cache_init_params import CacheInitParams
from flliper.srt.mem_cache.memory_pool import ReqToTokenPool
from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_keep as KEEP
from flliper.srt.models import deepseek_v41_tables as TB
from flliper.srt.models.deepseek_v41_step import Fixed, standing_rows
from flliper.srt.sampling.sampling_params import SamplingParams

TALKS, CTX = 3, 320


class Drafts(TO.Oracles):
    """The answers' proposals by their places, and windows of raw rows as the drafter keeps them, one after another conversation's."""

    def __init__(self, right, seed):
        super().__init__(right, seed)
        self._all = None

    @property
    def window(self):
        return self._all[self.talk]

    def read(self, tapped, pos, talk=None):
        whose = torch.full_like(pos, self.talk) if talk is None else talk
        for i in range(3):
            self._all[whose, i, pos % self._all.shape[2]] = D.quant_e4m3(torch.nan_to_num(tapped[:, i * HD: (i + 1) * HD]))


class Behind:
    """An event behind all the played card has been given so far."""

    def __init__(self, card):
        self.card, self.last = card, card.todo[-1] if card.todo else None

    done = property(lambda self: all(job is not self.last for job in self.card.todo))

    def query(self):
        return self.done

    def synchronize(self):
        if threading.current_thread() is threading.main_thread():
            return self.card._until(self)
        while not self.done:                                     # (the keeper's thread: whoever waits for the played card is the one who turns it; at a gate the host will open it only waits)
            with torch.no_grad():
                on = self.card.run(1)
            if not on:
                time.sleep(0.0005)


class Batch:
    """What pausing asks of the runtime's batch of answers (ScheduleBatch.release_req, filter_batch)."""

    def __init__(self, x):
        self.x, self.reqs = x, []

    def release_req(self, i, left, server_args, retain=False):
        assert retain and left == len(self.reqs) - 1
        self.x._leaves(self.reqs[i])
        self.reqs[i].reset_for_retract()

    def filter_batch(self, keep_indices):
        self.reqs = [self.reqs[i] for i in keep_indices]


class Many(TO.Several):
    """The server with :data:`TALKS` places, what it keeps, the runtime's tree and its scheduler in small."""

    _slots, _read, sound_of_one = KT.Chat._slots, KT.Chat._read, KT.Chat.sound
    kept, lent, over = None, 0, {}

    def __init__(self, toy, mp, world, seed=0, right=0.9, talks=TALKS, pool=8192, rows_mib=4.0):
        text = toy[0]
        mp.setattr(text, "back", KEEP.BACK), mp.setattr(D, "MIN_ROWS", 8), mp.setattr(TO, "TALKS", talks), mp.setattr(TO, "CTX", CTX)
        mp.setattr(text, "projected", lambda l, y, kind="attn": y, raising=False)
        mp.setattr(runtime_context._CONTEXT, "_server_args", KT.ARGS()), mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

        def fixed(t, _ctx, wide):
            also = TB.rings(t, wide, KEEP.SPARE, 3)
            fx = Fixed(t, CTX, wide=wide, most=TO.ROWS, spare=KEEP.SPARE, tables=functools.partial(world.build, talks=talks, also=also))
            self.buffer = TB.buffers(fx, talks, also)
            fx.share(talks, self.buffer)
            return fx

        mp.setattr(AH, "Fixed", fixed), mp.setattr(AH, "Oracle", Drafts)
        AH.Served.__init__(self, toy, seed, right, False)
        self.whose, self.judges, self.said, self.states, self.ended, self.who = None, {}, {}, {}, set(), []
        s, self.t = self.s, self.s.fixed.tables
        s.drafter._all = self.buffer("drafts").view(talks, 3, -1, HD)
        assert s.drafter._all.shape[2] == standing_rows(text.cfg.window, s.fixed.wide, text.back, KEEP.SPARE)[2]
        s.lm_head, s.logits_processor, s._prompt_pass, s._bench = None, (lambda ids, x, head, fb: x), (lambda fb, n: contextlib.nullcontext()), None
        s.keeper = self.keeper = KEEP.Keeper(s, rows_mib)
        self.pool, self.alloc = ReqToTokenPool(talks + 1, CTX + 64, "cpu", False), PagedTokenToKVPoolAllocator(pool, 2, torch.float32, "cpu", None, False)
        self.tree = SR.cache_for(types.SimpleNamespace(tp_worker=types.SimpleNamespace(model_runner=types.SimpleNamespace(model=s)), disable_radix_cache=False,
                                                       params=CacheInitParams(disable=False, req_to_token_pool=self.pool, token_to_kv_pool_allocator=self.alloc, page_size=2)))
        KI.install(self.t, self.keeper)
        self.keeper.stream = types.SimpleNamespace(record_event=lambda: Behind(self.card))          # (a copy comes behind everything the card has been given: a round of the place's last conversation may still be on its way)
        self.sched = types.SimpleNamespace(waiting_queue=[], running_batch=Batch(self), chunked_req=None, server_args=None, max_queued_requests=1,
                                           tp_worker=types.SimpleNamespace(model_runner=types.SimpleNamespace(model=s)))
        self.sched._add_request_to_queue = self._queued
        self.passes, self.holes, self.first, self.no, self.at_once, self.log = [], False, True, 0, talks, []

    def ends(self, tokens, at, i=0):
        """With these its answer is over: no round is sent ahead for it."""
        r = self.sched.running_batch.reqs[i]
        return at >= CTX or len(r.output_ids) + len(tokens) >= r.sampling_params.max_new_tokens

    # -- the scheduler
    def asks(self, ids, n, key=None):
        self.no += 1
        r = SB.Req(f"r{self.no}", None, array("q", ids), SamplingParams(max_new_tokens=n), extra_key=key)
        r.logprob_start_len = -1
        self.sched.waiting_queue.append(r)
        return r

    def _queued(self, r, is_retracted):
        assert is_retracted and self.sched.max_queued_requests is None, "a full queue would have turned an answer away"
        self.sched.waiting_queue.append(r)

    def has(self, pages, booked=None):
        """The card has so many pages for conversations, and says so. ``booked``: the bytes of them the plan has."""
        self.t.vf.most, self.t.booked = pages, self.t.booked if booked is None else booked
        self.t.driver = lambda: (pages - self.lent - int((self.t.vf.ref > 0).sum())) * self.t.vf.G
        self.t._from_driver = lambda spans: len({p for r in self.t.vf._pages(spans) for p in r if not self.t.vf.ref[p]}) * self.t.vf.G

    def keeps(self, pages, lent=0):
        """The owner of the card keeps so many of its pages free for others; experts could give ``lent``."""
        self.kept, self.lent = pages, lent
        self.t.kept, self.t.lent = lambda: (self.kept or 0) * self.t.vf.G, lambda: self.lent * self.t.vf.G

    def turn(self):
        """-> what it did: a prompt's pass, a round, nothing"""
        q, runs = self.sched.waiting_queue, self.sched.running_batch.reqs
        self.keeper.tick(self.sched)
        if q and len(runs) < self.at_once and not formhp_places.waits(self.sched):
            self._admitted(q.pop(0))
            did = "prompt"
        elif runs:
            did = "pause and round" if formhp_places.pause(self.sched, self.sched.running_batch) else "round"
            if self.sched.running_batch.reqs:
                self._round()
        else:
            did = "nothing"
        self.log.append(did)
        self.sound()
        return did

    def until(self, done, most=400):
        for _ in range(most):
            if done():
                return self
            self.turn()
        raise AssertionError("it never ends")

    def answers(self):
        return self.until(lambda: not self.sched.waiting_queue and not self.sched.running_batch.reqs)

    def _admitted(self, r):
        ids = list(r.origin_input_ids) + list(r.output_ids)
        r.init_next_round_input(self.tree)
        r.cached = len(r.prefix_indices)
        self.tree.inc_lock_ref(r.last_node)
        r.req_pool_idx = self.pool.alloc([r])[0]
        self.pool.req_to_token[r.req_pool_idx, : r.cached] = r.prefix_indices.int()
        self._slots(r, r.cached, len(ids))
        r.set_extend_range(r.cached, len(ids))
        r.kv_committed_len = len(ids)
        x = self._read(r, r.cached, len(ids) - r.cached, len(ids))
        token = int((x[-1:] @ self.w.get("head")).argmax())
        r.output_ids.append(token)
        r.talk = self.keeper.of(r).talk
        assert self.s._states[r.req_pool_idx].talk == r.talk and all(o.talk != r.talk for o in self.sched.running_batch.reqs)
        j = KT.Fresh(self, ids)
        j.like(self.s._states[r.req_pool_idx])                   # (every row, key and window, and the drafter's: as after a fresh read)
        j.says(token)
        r.is_retracted = False
        self.answer(ids, r.sampling_params.max_new_tokens + 8)
        self.oracle.of[r.talk], self.states[r.talk], self.said[r.talk], self.judges[r.talk] = self.oracle.answer, self.s._states[r.req_pool_idx], [len(ids), token], j
        self.tree.cache_unfinished_req(r)
        self.sched.running_batch.reqs.append(r)
        self.first = True
        if len(r.output_ids) >= r.sampling_params.max_new_tokens:
            self._over(r)

    def _round(self):
        runs = self.sched.running_batch.reqs
        got = self.decode([r.talk for r in runs], self.first)
        self.first = False
        for r, tokens in list(zip(runs, got)):
            p = len(r.origin_input_ids) + len(r.output_ids)
            tokens = tokens[: r.sampling_params.max_new_tokens - len(r.output_ids)]
            self._slots(r, p - 1, p - 1 + len(tokens))
            r.output_ids.extend(tokens)
            r.kv_committed_len = p - 1 + len(tokens)
            if len(r.output_ids) >= r.sampling_params.max_new_tokens or r.to_finish is not None:
                self._over(r)

    def _over(self, r):
        self.sched.running_batch.reqs.remove(r)
        self._leaves(r)

    def _leaves(self, r):
        self.tree.cache_finished_req(r), self.pool.free(r)
        assert self.states.pop(r.talk).gone
        if not any(o is not r for o in self.sched.running_batch.reqs):
            self.ahead.land()

    def sound(self):
        k = self.keeper
        self.tree._give_back()
        with self.t._lock:                                       # (memory may be coming or going beside this)
            self.t.vf.sound()
        assert self.t.late == 0 and k.now.talk < k.talks
        if self.kept is not None:
            assert int((self.t.vf.ref > 0).sum()) + self.lent <= self.t.vf.most - self.kept, "what the owner of the card keeps free is taken"
        used = np.flatnonzero(k.home.store._used)
        jobs = [s.job.to for s in k.seats if s.job is not None and not s.job.back and s.job.to is not None]
        assert sorted([*k.place[k.place >= 0].tolist(), *(int(p) for to in jobs for p in to)]) == used.tolist()
        # A closed place has no memory, but for whoever asked for it. If he stands back in front of a round (Keeper.pauses), what came for him goes with the next turn, or behind the copy that is under way: until then the place is
        # down to be closed. MUTANT (nobody notes that it is to be closed; or no turn looks at that): memory nobody gives back
        over = [s for s in k.seats if s.closed and self.t.upto[s.talk] is not None and s.asker is None]
        self.over = {s.talk: self.over.get(s.talk, 0) + (s.job is None) for s in over}
        assert all(s.may_close for s in over) and all(n < 50 for n in self.over.values()), (self.over, [s.may_close for s in over])
        for s in k.seats:
            assert s.runs() or s.closed or s.req is None or s.left
            if s.closed or s.job is not None:
                continue
            at = np.flatnonzero((s.card[: s.n_card] >= 0) & s.same[: s.n_card])
            to = k.place[s.card[at]]
            at, to = torch.from_numpy(at[to >= 0]), to[to >= 0]
            here, there = torch.cat([t[at] for t in k.homes[s.talk].tables], 1).numpy(), np.concatenate([r[to] for r in k.home.store.rows], 1)
            assert (here == there).all(), ("rows on the card and in host RAM", s.talk, at[torch.from_numpy((here != there).any(1))].tolist(), s.n, len(self.card.todo))


@pytest.fixture
def many(toy, monkeypatch, world):  # noqa: F811
    if DEV != "cpu":
        pytest.skip("the card is played on the CPU")
    monkeypatch.setattr(TB, "PLACES", 4)
    return lambda **kw: Many(toy, monkeypatch, world, **kw)


# ---- together --------------------------------------------------------------------------------------------------------------------------------------------------
def test_three_at_once_and_their_next_questions(many):
    """Every answer is the one its conversation gets alone; every next question goes on at the end of the answer before, whichever place it gets."""
    x = many()
    talks = [text_of(70 + 30 * i, i) for i in range(3)]
    for turn in range(3):
        known = [0 if not turn else (len(t) - 5) // 2 * 2 for t in talks]
        asked = [x.asks(t, 9 + 4 * i) for i, t in enumerate(talks)]
        x.answers()
        assert [r.cached for r in asked] == known, turn
        talks = [t + list(r.output_ids) + text_of(4, 10 * turn + i) for i, (t, r) in enumerate(zip(talks, asked))]
    assert x.log.count("round") < 40 and max(len(x.keeper.seats), 0) == 3
    for _ in range(4):
        x.turn()
    assert all(s.closed and s.end is None for s in x.keeper.seats) and x.t.vf.committed_bytes() == 0 and x.keeper.count["refused"] == 0


def test_one_alone_has_the_memory_of_one(many):
    x = many()
    r = x.asks(text_of(90, 1), 12)
    x.until(lambda: r.output_ids)
    assert [t is not None for t in x.t.upto] == [True, False, False] and x.t.vf.committed_bytes() <= x.t.bytes_of(x.t.covers(103)) + 64 * 40
    x.answers()


def test_a_fourth_waits_for_a_place_and_takes_the_one_that_rested_longest(many):
    x = many()
    a, b, c, d = (x.asks(text_of(40 + 10 * i, i), n) for i, n in enumerate((30, 8, 40, 9)))
    x.until(lambda: len(b.output_ids) >= 8)
    assert d in x.sched.waiting_queue and x.sched.running_batch.reqs == [a, c]
    x.until(lambda: d.output_ids)
    assert d.talk == b.talk and len(a.output_ids) < 30
    x.answers()


def test_a_conversation_goes_back_where_it_still_stands(many):
    x = many()
    a = x.asks(text_of(120, 1), 60)
    b, c = x.asks(text_of(50, 2), 5), x.asks(text_of(60, 3), 5)
    x.until(lambda: len(c.output_ids) == 5 and len(b.output_ids) == 5)
    again = x.asks(list(b.origin_input_ids) + list(b.output_ids) + text_of(3, 4), 5)
    x.until(lambda: again.output_ids)
    assert again.talk == b.talk and again.cached == 54 and a in x.sched.running_batch.reqs
    x.answers()


@pytest.mark.parametrize("leaves", [True, False], ids=["its place has gone back", "it still stands there"])
def test_who_is_alone_has_the_first_place(many, monkeypatch, leaves):
    """Its conversation was in the second one, beside somebody else's: its rows come over, from host RAM or on the card, and its end out of the other place's rings."""
    if not leaves:
        monkeypatch.setenv(KEEP.ENV_LEAVES, "0")
    x = many()
    a, b = x.asks(text_of(120, 1), 20), x.asks(text_of(50, 2), 30)
    x.answers()
    assert (a.talk, b.talk) == (0, 1)
    for _ in range(4 if leaves else 0):
        x.turn()
    assert x.keeper.seats[1].closed == leaves
    again = x.asks(list(b.origin_input_ids) + list(b.output_ids) + text_of(3, 4), 9)
    x.answers()
    assert again.talk == 0 and again.cached == 78
    assert x.keeper.count["loaded"] + x.keeper.count["beside"] >= 39


def test_what_many_begin_with_is_copied_on_the_card(many):
    """The same beginning in three places at once: the second one takes it from the first one's, which is still being answered and is in nobody's host RAM."""
    x = many()
    begin = text_of(100, 1)
    a = x.asks(begin + text_of(20, 2), 40)
    x.until(lambda: len(a.output_ids) > 3)
    b = x.asks(begin + text_of(20, 3), 8)
    # (it can go on only where an anchor stands: the end of a prompt that ended there)
    x.answers()
    first = x.asks(begin, 1)
    x.answers()
    c, d = x.asks(begin + text_of(9, 4), 30), x.asks(begin + text_of(11, 5), 6)
    x.answers()
    assert first.cached == 0 or first.cached >= 98
    assert c.cached >= 98 and d.cached >= 98 and x.keeper.count["beside"] + x.keeper.count["loaded"] > 0
    begin, had = text_of(100, 6), x.keeper.count["beside"]
    e = x.asks(begin, 40)
    x.until(lambda: len(e.output_ids) > 3)
    f = x.asks(begin + text_of(9, 7), 6)
    x.until(lambda: f.output_ids)
    assert e in x.sched.running_batch.reqs and f.cached >= 98 and x.keeper.count["beside"] - had == f.cached // 2
    x.answers()


# ---- nobody holds up who computes --------------------------------------------------------------------------------------------------------------------------------
def test_who_waits_holds_up_nobody(many):
    """The copies hang: the others get their tokens turn by turn, and the prompt is read when its rows are there."""
    x, left = many(), []
    talk = text_of(80, 1)
    a = x.asks(talk, 9)
    x.answers()
    for _ in range(4):
        x.turn()
    x.keeper.worker = types.SimpleNamespace(run=left.append)
    b = x.asks(text_of(50, 2), 60)
    x.until(lambda: len(b.output_ids) > 3)
    c = x.asks(talk + list(a.output_ids) + text_of(3, 3), 5)
    for _ in range(6):
        assert x.turn() == "round" and c in x.sched.waiting_queue
    assert left and len(b.output_ids) > 9
    while left:
        left.pop(0)()
    x.until(lambda: c.output_ids, 4)
    assert c.cached == 88 and b in x.sched.running_batch.reqs
    x.keeper.worker = None
    x.answers()


def test_memory_that_does_not_come_holds_up_nobody(many):
    x = many()
    b = x.asks(text_of(66, 2), 60)
    x.until(lambda: len(b.output_ids) > 1)
    x.t.vf.most = int((x.t.vf.ref > 0).sum()) + 8
    c = x.asks(text_of(200, 3), 5)
    for _ in range(3):
        assert x.turn() == "round" and c in x.sched.waiting_queue
    x.t.vf.most = None                                           # (experts have made room)
    x.until(lambda: c.output_ids, 6)
    x.answers()


def test_a_job_nobody_has_begun_is_done_by_who_cannot_wait(many):
    """Nobody else computes: the place is taken at once, and rows of its last conversation that still hang are saved in front of the first block. Nothing is lost."""
    x, left = many(talks=2), []
    x.keeper.worker = types.SimpleNamespace(run=left.append)
    a = x.asks(text_of(80, 1), 9)
    x.answers()
    b = x.asks(text_of(60, 2), 9)
    x.answers()
    c, d = x.asks(text_of(70, 3), 9), x.asks(text_of(75, 4), 9)
    x.answers()
    assert {c.talk, d.talk} == {0, 1} and x.keeper.count["saved"] >= 44 + 34
    for job in left:
        job()                                                    # (the thread comes late: everything was done, or is wanted by nobody any more)
    x.keeper.worker = None
    again = x.asks(list(a.origin_input_ids) + list(a.output_ids) + text_of(3, 5), 5)
    x.answers()
    assert again.cached == 88 and b.output_ids


# ---- places come and go ------------------------------------------------------------------------------------------------------------------------------------------
def test_a_place_goes_when_its_rows_and_its_rings_are_kept(many):
    x = many()
    a, b = x.asks(text_of(90, 1), 6), x.asks(text_of(40, 2), 60)
    x.until(lambda: len(a.output_ids) == 6)
    seat = x.keeper.seats[a.talk]
    assert seat.left and not seat.closed and seat.end is not None
    for _ in range(4):
        assert x.turn() == "round"
    assert seat.closed and seat.end is None and x.t.upto[a.talk] is None and x.t.upto[b.talk] is not None
    end = next(h for h in x.keeper.held if h.at == 94)
    assert end.rows is not None and end.drafts is not None
    x.answers()


def test_a_place_stays_while_its_rings_are_read_though_nobody_wants_the_end_any_more(many):
    """The end of the answer is on its way out of the rings when its anchor goes for somebody else's. The copy still reads them: their memory goes behind it, not under it."""
    x, left = many(), []
    a, b = x.asks(text_of(90, 1), 6), x.asks(text_of(40, 2), 60)
    x.until(lambda: len(a.output_ids) == 6)
    k, seat = x.keeper, x.keeper.seats[a.talk]
    k.worker = types.SimpleNamespace(run=left.append)
    x.turn()
    assert len(left) == 1 and seat.job.anchor is seat.end is not None and seat.may_close
    k.drop(seat.end)
    for _ in range(3):
        assert x.turn() == "round"
        assert not seat.closed and x.t.upto[a.talk] is not None and seat.job is not None
    left.pop()()
    x.turn(), x.turn()
    assert seat.closed and seat.job is None and x.t.upto[a.talk] is None and x.t.upto[b.talk] is not None and k.count["refused"] == 0
    k.worker = None
    again = x.asks(list(a.origin_input_ids) + list(a.output_ids) + text_of(3, 4), 5)
    x.answers()
    assert 80 <= again.cached < 94                               # (its rows are kept, and it goes on from an earlier anchor)


def test_a_copy_that_fails_gives_the_place_back_all_the_same(many):
    x = many()
    ids = text_of(90, 1)
    a, b = x.asks(ids, 6), x.asks(text_of(40, 2), 60)
    x.until(lambda: a.output_ids and b.output_ids)
    way = x.keeper.homes[a.talk]
    out, way.out = way.out, lambda *k: (_ for _ in ()).throw(RuntimeError("the copy broke off"))
    x.until(lambda: len(a.output_ids) == 6)
    for _ in range(4):
        x.turn()
    assert x.keeper.seats[a.talk].closed and x.keeper.count["refused"] == 1 and x.t.upto[a.talk] is None
    way.out = out
    again = x.asks(ids + list(a.output_ids), 5)
    x.answers()
    assert again.cached == 0


def test_a_conversation_host_ram_has_no_room_for_gives_its_place_back(many):
    """Ten pages of it are kept, and nothing older could go for the others."""
    x = many(rows_mib=1.0)
    x.keeper.places = x.keeper.home.store.n + 10
    a = x.asks(text_of(90, 1), 6)
    x.answers()
    assert x.keeper.seats[a.talk].left
    for _ in range(4):
        x.turn()
    assert x.keeper.seats[a.talk].closed and x.t.vf.committed_bytes() == 0 and x.keeper.home.store.n <= 10
    again = x.asks(list(a.origin_input_ids) + list(a.output_ids), 5)
    x.answers()
    assert again.cached <= 20


def test_who_leaves_the_queue_leaves_his_place(many):
    x = many(talks=2)
    a, b = x.asks(text_of(50, 1), 60), x.asks(text_of(200, 2), 5)
    x.until(lambda: a.output_ids)
    x.t.vf.most = int((x.t.vf.ref > 0).sum())
    x.turn()
    assert any(s.asker is b for s in x.keeper.seats)
    x.sched.waiting_queue.remove(b)
    x.t.vf.most = None
    x.turn(), x.turn()
    assert all(s.asker is None for s in x.keeper.seats) and [t is not None for t in x.t.upto] == [k == a.talk for k in range(2)]          # (what had come for him has gone)
    c = x.asks(text_of(60, 3), 5)
    x.answers()
    assert c.talk != a.talk and len(c.output_ids) == 5


@pytest.mark.parametrize("had", [False, True], ids=["a place that never had a conversation", "one that had"])
@pytest.mark.parametrize("why", ["their memory comes too late", "the thread is at another job"])
def test_what_came_for_somebody_who_went_away_does_not_stand_there_for_ever(many, monkeypatch, had, why):
    """Rows come from host RAM into a place, for a prompt that waits. It goes away, the place gives its memory back, and what stood there is gone. The same conversation asks again and gets this place, and its rows do not come ahead
    of it once more: its beginning brings them. (Judged as every prompt here is: each row, key and window is held against those of a fresh read.)"""
    x, left = many(talks=2, right=0.2), []
    if had:
        two = [x.asks(text_of(40 + i, 7 + i), 3) for i in range(2)]
        x.answers()
        assert {r.talk for r in two} == {0, 1}
    old = x.asks(text_of(110, 1), 5)
    x.answers()
    for _ in range(4):
        x.turn()
    x.at_once, s = 1, x.keeper.seats[1]                             # (nobody else is let in for now)
    runs = x.asks(text_of(50, 1), 40)
    x.until(lambda: runs.output_ids)
    ids = list(old.origin_input_ids) + list(old.output_ids) + text_of(3, 4)
    gone = x.asks(ids, 5)
    x.until(lambda: s.asker is gone and s.job is None and s.n_card == 57, 9)
    x.sched.waiting_queue.remove(gone)
    x.until(lambda: s.closed and x.t.upto[1] is None and x.t.closed(1), 9)
    assert s.left is had and (s.card[:57] >= 0).all()            # (experts may have been in there or not: who comes back asks)
    if why == "the thread is at another job":
        x.keeper.worker = types.SimpleNamespace(run=left.append)
    else:
        monkeypatch.setattr(KEEP, "PATIENCE", 0.0)
        x.t.vf.most = int((x.t.vf.ref > 0).sum())
    asks, came = x.asks(ids, 5), x.keeper.count["loaded"]
    x.until(lambda: s.asker is asks, 3)
    if left:
        x.until(lambda: not x.sched.running_batch.reqs)          # (he is alone, and read at once)
        assert s.job is not None and not s.job.saved.ended()
    else:
        x.until(lambda: s.job is None, 9)
        x.t.vf.most = None
    x.at_once = 2
    x.until(lambda: asks.output_ids)
    assert asks.talk == 1 and asks.cached == 114 and (x.keeper.count["loaded"] - came, x.keeper.count["beside"]) == (32, 25)          # (the text of the one who runs is the beginning of this one: copied on the card)
    x.keeper.worker = None
    x.answers()


def test_rows_that_wait_for_memory_do_not_hold_a_place_nobody_waits_for(many, monkeypatch):
    """The card has no room, and the thread that brings a prompt's rows waits for it. The prompt goes away: the thread stops waiting, and the place is given back at once. MUTANT (it goes on waiting): the place, and a round
    that is short of memory (Keeper._hurry), wait as long as the thread does."""
    x = many(talks=2, right=0.2)
    old = x.asks(text_of(110, 1), 5)
    x.answers()
    for _ in range(4):
        x.turn()
    x.at_once, s = 1, x.keeper.seats[1]
    runs = x.asks(text_of(50, 1), 40)
    x.until(lambda: runs.output_ids)
    monkeypatch.setattr(KEEP, "PATIENCE", 60.0)
    x.keeper.worker, x.t.vf.most = formhp_hostkv.HostKvWorker(), int((x.t.vf.ref > 0).sum())
    gone = x.asks(list(old.origin_input_ids) + list(old.output_ids) + text_of(3, 4), 5)
    x.until(lambda: s.asker is gone and s.job is not None, 9)
    job, t0 = s.job, time.perf_counter()
    try:
        x.sched.waiting_queue.remove(gone)
        x.turn()
        while not job.saved.ended() and time.perf_counter() - t0 < 20.0:
            time.sleep(0.001)
        assert job.saved.ended() and isinstance(job.error, KEEP.NoRoom)
    finally:
        job.stop = True
    x.until(lambda: s.job is None and x.t.upto[1] is None and s.asker is None, 9)
    x.t.vf.most, x.at_once = None, 2
    again = x.asks(list(old.origin_input_ids) + list(old.output_ids) + text_of(3, 4), 5)
    x.answers()
    assert again.cached == 114 and len(again.output_ids) == 5 and len(runs.output_ids) == 40


def test_a_place_is_nobodys_once_the_first_rows_of_another_one_have_been_copied_there(many):
    """The beginning of a prompt is copied from the place beside, and then the copy of the rest out of host RAM fails. Should the server go on, whoever was in this place before does not find these rows for his own."""
    x, left = many(talks=2, right=0.5), []
    kept = x.asks(text_of(110, 1), 5)
    x.answers()
    for _ in range(4):
        x.turn()
    x.keeper.worker = types.SimpleNamespace(run=left.append)     # (its thread is at something else: nothing is fetched ahead of a prompt)
    before, beside = x.asks(text_of(80, 9), 5), x.asks(text_of(50, 1), 5)
    x.answers()
    assert (before.talk, beside.talk) == (0, 1) and x.keeper.seats[0].job is not None
    asks, near = x.asks(list(kept.origin_input_ids) + list(kept.output_ids) + text_of(3, 4), 5), x.keeper.near[0]

    def fails(*_a):
        del near.into
        raise RuntimeError("the copy out of host RAM")

    near.into = fails
    with pytest.raises(RuntimeError, match="the copy out of host RAM"):
        x.answers()
    assert x.keeper.count["beside"] == 25 and asks not in x.sched.waiting_queue
    x.tree.cache_finished_req(asks), x.pool.free(asks)           # (the request ends, and the server goes on)
    again = x.asks(list(before.origin_input_ids) + list(before.output_ids) + text_of(3, 5), 5)
    x.answers()                                                  # (each row is held against those of a fresh read)
    assert again.talk == 0 and again.cached == 84
    x.keeper.worker = None


@pytest.mark.parametrize("waits", [True, False], ids=["as it is", "MUTANT: no copy waits for the card"])
def test_a_round_still_under_way_writes_in_front_of_the_rows_that_come(many, monkeypatch, waits):
    """An answer is over, and the round that was sent ahead of its end is still on its way: it writes a few rows behind that end. They are nobody's, unless somebody else's rows are there by then."""
    x = many(talks=2)
    monkeypatch.setattr(x.card, "idle", lambda: None)            # (the card does what somebody waits for, and nothing else)
    monkeypatch.setattr(x, "ends", lambda *a, **k: False)
    if not waits:
        monkeypatch.setattr(type(x.keeper.home), "_comes_behind", lambda self, events: None)
    begin = text_of(60, 9)
    old = x.asks(begin + text_of(50, 1), 5)
    x.answers()
    for _ in range(4):
        x.turn()
    a, b = x.asks(begin + text_of(10, 2), 7), x.asks(text_of(50, 3), 40)
    c = x.asks(list(old.origin_input_ids) + list(old.output_ids) + text_of(3, 4), 5)
    x.until(lambda: len(a.output_ids) >= 7)
    if not waits:
        with pytest.raises(AssertionError):
            x.until(lambda: c.output_ids)
        return
    x.until(lambda: c.output_ids)
    assert c.talk == a.talk and c.cached == 114 and b in x.sched.running_batch.reqs
    x.card.run()
    x.sound()
    x.answers()


@pytest.mark.parametrize("seed", range(6))
def test_whoever_comes_and_goes(many, seed):
    """Conversations of every length ask again and again, more of them than there are places, some with a beginning they share; host RAM is short in half of the cases."""
    rng = random.Random(seed)
    x = many(seed=seed, talks=rng.choice((2, 3, 4)), right=rng.choice((0.6, 0.95)), rows_mib=(4.0, 0.05)[seed % 2])
    x.holes = True
    begin = text_of(40, 99)
    talks = [(begin if i % 2 else []) + text_of(rng.randrange(10, 60), 100 + i) for i in range(5)]
    open_, hits = {}, 0
    for step in range(260):
        for i, r in list(open_.items()):
            if len(r.output_ids) >= r.sampling_params.max_new_tokens:
                hits += r.cached > 0
                talks[i] = (talks[i] + list(r.output_ids) + text_of(rng.randrange(1, 6), step))
                if len(talks[i]) > 230:
                    talks[i] = talks[i][: rng.randrange(20, 90)]
                del open_[i]
        if len(open_) < 5 and rng.random() < 0.25:
            i = rng.choice([i for i in range(5) if i not in open_])
            open_[i] = x.asks(talks[i], rng.randrange(1, 25))
        x.turn()
    x.answers()
    assert hits >= (6 if seed % 2 == 0 else 1), hits
    for _ in range(5):
        x.turn()
    assert x.t.vf.committed_bytes() == 0 and all(s.job is None and s.asker is None for s in x.keeper.seats)


# ---- the card is full ------------------------------------------------------------------------------------------------------------------------------------------
def room_for(x, talks, chunks):
    """The card has the rings of so many conversations and so many chunks of tokens for all of them together (one alone needs ten for the longest there is); the plan has one conversation at full length."""
    t, g = x.t, x.t.vf.G
    chunk = (t.bytes_of(2 * FEW) - t.bytes_of(FEW)) // g
    x.has(talks * (t.bytes_of(0) // g + 10) + chunks * chunk, t.bytes_of(CTX))


def alone(many, asked):
    """What each of them is answered with nobody beside it, and all the memory there is."""
    x, out = many(talks=4), []
    for ids, n in asked:
        r = x.asks(ids, n)
        x.answers()
        out.append(list(r.output_ids))
    return out


@pytest.mark.parametrize("pauses", [True, False], ids=["as it is", "MUTANT: nobody waits for anybody"])
def test_four_answers_outgrow_the_card(many, monkeypatch, caplog, pauses):
    """Together they need far more than there is. Every one of them ends, with the tokens it has alone; whoever began last waits, and is the first to go on."""
    asked = [(text_of(30 + 7 * i, 20 + i), 90 - 8 * i) for i in range(4)]
    want = alone(many, asked)
    if not pauses:
        monkeypatch.setattr(KEEP.Keeper, "pauses", lambda self, reqs: [])
    x = many(talks=4)
    room_for(x, 4, 15)
    rs = [x.asks(ids, n) for ids, n in asked]
    if not pauses:                                               # (the last resort: they are cut short, nothing breaks off)
        x.until(lambda: not x.sched.waiting_queue and not x.sched.running_batch.reqs, 3000)
        assert [list(r.output_ids) for r in rs] != want and all(w[: len(r.output_ids)] == list(r.output_ids) for r, w in zip(rs, want)) and "ENDS rid=" in caplog.text
        return
    paused, first = [], None
    for _ in range(3000):
        if not x.sched.waiting_queue and not x.sched.running_batch.reqs:
            break
        before = list(x.sched.running_batch.reqs)
        if x.turn() == "pause and round":
            r = x.sched.waiting_queue[0]
            assert r is max(before, key=lambda o: o._places_born) and r._places_paused and r not in x.sched.running_batch.reqs
            paused.append(r)
    assert [list(r.output_ids) for r in rs] == want
    assert paused and x.keeper.count["paused"] == len(paused) and rs[0] not in paused and x.t.late == 0
    assert caplog.text.count("FORMHP-PLACES PAUSE rid=") == caplog.text.count("FORMHP-PLACES GOES ON rid=") == len(paused)
    for _ in range(5):
        x.turn()
    assert x.t.vf.committed_bytes() == 0 and all(s.job is None and s.asker is None for s in x.keeper.seats)


def test_who_waits_goes_on_before_any_new_prompt_and_leaves_nothing_when_he_goes(many):
    x = many(talks=3)
    room_for(x, 3, 11)
    a, b, c = (x.asks(text_of(40, 30 + i), 90) for i in range(3))
    x.until(lambda: any(getattr(r, "_places_paused", False) for r in (a, b, c)), 2000)
    r = x.sched.waiting_queue[0]
    new = x.asks(text_of(20, 40), 5)
    said = list(r.output_ids)
    x.until(lambda: new.output_ids, 3000)
    assert len(r.output_ids) > len(said) and r.output_ids[: len(said)] == array("q", said) and not r._places_paused
    x.until(lambda: any(getattr(o, "_places_paused", False) for o in (a, b, c)) or not x.sched.running_batch.reqs, 3000)
    for o in [o for o in x.sched.waiting_queue]:                 # (its client has hung up)
        x.sched.waiting_queue.remove(o)
    x.answers()
    for _ in range(5):
        x.turn()
    assert x.t.vf.committed_bytes() == 0 and all(s.job is None and s.asker is None for s in x.keeper.seats)
    while x.tree.drop_oldest():
        pass
    assert x.keeper.home.store.n == 0


# ---- what the owner of the card keeps free ----------------------------------------------------------------------------------------------------------------------
def test_nothing_is_taken_of_what_is_kept_whoever_waits_and_grows(many):
    """The same three answers that outgrow the card, with a part of it kept: they wait for one another as if it was not there (the harness looks behind every turn), and end with the tokens they have alone."""
    asked = [(text_of(40, 30 + i), 90) for i in range(3)]
    want = alone(many, asked)
    x = many(talks=3)
    room_for(x, 3, 19)
    x.keeps(8 * 50)                                              # (eight chunks)
    rs = [x.asks(ids, n) for ids, n in asked]
    x.until(lambda: not x.sched.waiting_queue and not x.sched.running_batch.reqs, 3000)
    assert [list(r.output_ids) for r in rs] == want and x.keeper.count["paused"] >= 1 and all(r.to_finish is None for r in rs)


def test_an_answer_that_is_alone_ends_in_front_of_what_is_kept(many, caplog):
    """The experts who should make room do not go. Nothing breaks off: he ends with what he has said, and the next one is served."""
    x = many(talks=2)
    room_for(x, 2, 9)
    r = x.asks(text_of(40, 1), 200)
    x.until(lambda: r.output_ids)
    x.keeps(x.t.vf.most - int((x.t.vf.ref > 0).sum()) - 60)      # (one chunk is left)
    x.until(lambda: not x.sched.running_batch.reqs, 300)
    assert 60 < len(r.origin_input_ids) + len(r.output_ids) <= 128 and r.to_finish.to_json() == {"type": "length", "length": pytest.approx(len(r.output_ids), abs=12)}
    assert "ENDS rid=" in caplog.text and "kept free for other programs" in caplog.text
    x.kept = None
    again = x.asks(text_of(30, 2), 5)
    x.answers()
    assert len(again.output_ids) == 5


@pytest.mark.parametrize("beside", [True, False], ids=["somebody is served", "nobody is"])
def test_a_prompt_that_would_need_what_is_kept(many, monkeypatch, caplog, beside):
    """Beside another answer it waits, for as long as that takes. Alone it waits for the experts, who are told to go; then it is refused, and hears how much is missing and what helps."""
    clock, went, sent = [100.0], [], []
    monkeypatch.setattr(formhp_places, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr("flliper.srt.formhp_vram_rest.user_reserve_mib", lambda: 700.0)
    x = many(talks=2)
    room_for(x, 2, 12)
    x.sched.ipc_channels = types.SimpleNamespace(send_to_tokenizer=types.SimpleNamespace(send_output=lambda out, req: sent.append((out, req))))
    x.t.experts_go = went.append
    if beside:
        a = x.asks(text_of(40, 1), 40)
        x.until(lambda: a.output_ids)
    x.keeps(x.t.vf.most - int((x.t.vf.ref > 0).sum()) - 60)      # (enough for one chunk more, and for nobody's rings)
    b = x.asks(text_of(100, 2), 5)
    for _ in range(12):
        clock[0] += 0.7
        x.turn()
        if beside and a in x.sched.running_batch.reqs:
            assert b in x.sched.waiting_queue and not sent and not went
    if beside:
        x.until(lambda: a not in x.sched.running_batch.reqs)
        for _ in range(4):
            x.turn()                                             # (what a had is enough for him)
        x.until(lambda: len(b.output_ids) == 5, 100)
        assert not sent
        return
    (out, req), = sent
    assert req is b and out.rid == b.rid and out.finished_reason["status_code"] == 503 and b not in x.sched.waiting_queue and len(went) == 1 and went[0] > 0
    assert "does not fit on the main card" in out.finished_reason["message"] and "RESERVE_MIB=699 instead of 700" in out.finished_reason["message"] and "REFUSED rid=" in caplog.text
    for _ in range(3):
        x.turn()
    assert x.t.vf.committed_bytes() == 0                         # (what had come for him has gone)


def test_experts_that_are_told_to_go_make_room_for_a_prompt(many, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(formhp_places, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    x = many(talks=2)
    room_for(x, 2, 9)
    x.keeps(100, lent=x.t.vf.most - 100 - int((x.t.vf.ref > 0).sum()) - 20)
    x.t.experts_go = lambda n: setattr(x, "lent", 0)
    b = x.asks(text_of(100, 2), 5)
    for _ in range(3):
        x.turn()
        assert b in x.sched.waiting_queue
        clock[0] += 0.6
    x.until(lambda: len(b.output_ids) == 5, 30)


def test_a_prompt_waits_for_the_room_of_the_pass_that_reads_it(many, monkeypatch):
    """There is memory for its conversation, and none for the pass. The other answer goes on; alone nobody is asked."""
    x, need = many(talks=2), [1 << 40]
    room_for(x, 2, 9)
    monkeypatch.setattr(formhp_places, "pass_bytes", lambda sched, req, now=False: (need[0], sched is x.sched or pytest.fail("who else?"))[0])
    a = x.asks(text_of(40, 1), 60)
    x.until(lambda: a.output_ids, 3)                             # (nobody computes: it is read at once)
    b = x.asks(text_of(40, 2), 5)
    for _ in range(12):
        assert x.turn() == "round" and b in x.sched.waiting_queue
    need[0] = 0
    x.until(lambda: b.output_ids, 12)
    assert a in x.sched.running_batch.reqs
    x.answers()


def test_who_has_just_been_given_up_does_not_wait(many):
    """Memory is short, and the client of the one who would wait hangs up in that very turn: nobody waits, he ends with the next round, and the others go on in what he had."""
    x = many(talks=3)
    room_for(x, 3, 11)
    rs = [x.asks(text_of(40, 30 + i), 90) for i in range(3)]
    pauses, real = [], x.keeper.pauses

    def gives_up(reqs):
        out = real(reqs)
        if out and not pauses:
            pauses.append(out[0])
            out[0].to_finish = "his client has hung up"
            out = real(reqs)
        return out

    x.keeper.pauses = gives_up
    x.until(lambda: pauses, 2000)
    r = pauses[0]
    assert not hasattr(r, "_places_paused") and r not in x.sched.running_batch.reqs and not x.sched.waiting_queue and x.keeper.count["paused"] == 0          # (that round was his last)
    x.until(lambda: all(len(o.output_ids) >= 90 for o in rs if o is not r), 2000)
    assert x.t.late == 0


@pytest.mark.parametrize("held", [True, False], ids=["as it is", "MUTANT: nobody holds them"])
def test_the_rows_of_an_answer_that_waits_stay_in_host_ram(many, monkeypatch, held):
    """Everything else that can go goes for the room there, his last place to go on from as well: he reads a token or two when it is his turn, not all of it again."""
    asked = [(text_of(40, 30 + i), 90) for i in range(3)]
    want = alone(many, asked)
    x = many(talks=3)
    k = x.keeper
    if not held:
        monkeypatch.setattr(KEEP.Keeper, "paused", property(lambda self: [], lambda self, _v: None), raising=False)
    room_for(x, 3, 11)
    rs = [x.asks(ids, n) for ids, n in asked]
    x.until(lambda: any(getattr(r, "_places_paused", False) for r in rs), 2000)
    r = x.sched.waiting_queue[0]
    n = (len(r.origin_input_ids) + len(r.output_ids) - 1) // 2
    x.until(lambda: k.there(x.tree.known(r)) >= n and k.held and list(k.held)[-1].rows is not None, 50)
    while k._drop(True):
        pass
    k.most, most = 1, k.most
    k.trim()
    k.most = most
    assert (k.there(x.tree.known(r)) >= n) == held
    x.until(lambda: not r._places_paused, 3000)
    assert (r.cached >= 2 * n - 2) == held
    x.answers()
    assert [list(o.output_ids) for o in rs] == want
    x.turn()
    while x.tree.drop_oldest():
        pass
    assert k.home.store.n == 0 and not k.paused


def test_a_prompt_that_waits_gives_its_memory_back_before_an_answer_waits(many):
    """Its memory has come, its rows hang: the answer that needs the next chunk gets it from there, and nobody pauses."""
    x, left = many(talks=2), []
    old = x.asks(text_of(100, 1), 3)
    x.answers()
    for _ in range(4):
        x.turn()
    a = x.asks(text_of(40, 2), 90)
    x.until(lambda: a.output_ids)
    x.keeper.worker = types.SimpleNamespace(run=left.append)
    c = x.asks(list(old.origin_input_ids) + list(old.output_ids) + text_of(3, 3), 5)
    x.turn()
    seat = next(s for s in x.keeper.seats if s.asker is c)
    assert x.t.there(seat.talk) >= 104 and left
    x.has(int((x.t.vf.ref > 0).sum()))                            # (and that is all the card has)
    x.until(lambda: len(a.output_ids) == 90, 400)
    assert x.keeper.count["paused"] == 0 and x.t.late == 0
    x.t.vf.most, x.t.driver = None, lambda: None
    x.keeper.worker = None
    x.answers()
    assert c.cached == 102


# ---- mutants ---------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("what", ["one place for all", "the place goes in front of the copy", "the rows of another place"])
def test_mutants(many, monkeypatch, what):
    x = many()
    k = x.keeper
    if what == "one place for all":
        monkeypatch.setattr(KEEP.Keeper, "talk_of", lambda self, req: 0)
    elif what == "the place goes in front of the copy":
        real = KEEP.Keeper._send
        monkeypatch.setattr(KEEP.Keeper, "_send", lambda self, pages, stays=False: (self.fixed.tables.close(self.talk) if self.left else None, real(self, pages, stays))[1])
    else:
        k.homes[1].tables, k.near[1].tables = k.homes[0].tables, k.near[0].tables
    talks = [text_of(70 + 20 * i, i) for i in range(3)]
    with pytest.raises((AssertionError, RuntimeError, Wrote)):
        for turn in range(4):
            asked = [x.asks(t, 9) for t in talks]
            x.answers()
            talks = [t + list(r.output_ids) + text_of(3, 10 * turn + i) for i, (t, r) in enumerate(zip(talks, asked))]


@pytest.mark.parametrize("waits", [False, True], ids=["as it comes", "whoever came last waits in the middle of his answer"])
def test_with_threads_of_their_own(many, monkeypatch, waits):
    monkeypatch.setattr(formhp_hostkv, "HostKvWorker", functools.partial(formhp_hostkv.HostKvWorker.func, inline=False))
    x = many()
    run, turns = x.card.run, threading.RLock()

    def one_at_a_time(n=None):
        with turns:
            return run(n)

    x.card.run = one_at_a_time
    x.keeper.worker = formhp_hostkv.HostKvWorker()
    came, admitted = [], x._admitted

    def noted(r):
        had, waited = len(r.origin_input_ids) + len(r.output_ids), bool(getattr(r, formhp_places.PAUSED, False))
        admitted(r)
        came.append((r, had, waited, r.cached))

    x._admitted = noted
    if waits:                                                    # (whether the card has room for all of them is a matter of time here: once a turn there is none for the last)
        real, told = x.keeper.pauses, set()

        def pauses(reqs):
            out = real(reqs)
            if not out and len(reqs) > 1 and turn not in told and all(r.output_ids for r in reqs):
                told.add(turn)
                out = [max(reqs, key=lambda r: r._places_born)]
            return out

        x.keeper.pauses = pauses
    talks = [text_of(60 + 20 * i, i) for i in range(4)]
    for turn in range(4):
        asked = [x.asks(t, 7 + 3 * i) for i, t in enumerate(talks)]
        x.until(lambda: not x.sched.waiting_queue and not x.sched.running_batch.reqs, 20000)
        for r in asked:
            (had, waited, known), *again = [c[1:] for c in came if c[0] is r]
            assert not waited and (known > 0) == (turn > 0) and known < had, (turn, r.rid, had, known)
            # (who had to wait is let in once more each time, and knows of itself what it had then at the most)
            assert len(again) == getattr(r, formhp_places.TIMES, 0) and all(w and k < h for h, w, k in again), (turn, r.rid, again)
        talks = [t + list(r.output_ids) + text_of(3, 10 * turn + i) for i, (t, r) in enumerate(zip(talks, asked))]
    assert not waits or x.keeper.count["paused"] >= 4
