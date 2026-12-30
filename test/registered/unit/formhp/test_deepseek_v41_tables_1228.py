# SPDX-License-Identifier: Apache-2.0
"""The compressed rows and keys of a DeepSeek-V4.1 conversation have as much memory as it has tokens (models/deepseek_v41_tables on formhp_talks). The reservation is played: pages of 64 bytes, counted as the real ledger counts them, 0xFF
behind every address without memory, and somebody who looks whether anybody has written there. Behind every answer the scheduler has its turn, and the conversation's place goes back. On it run the suites of the prefix cache and of the wide pieces as they are: every token of every answer is judged by the
sequence form that read the same text from its first token on, and a number out of a page that is not there is none."""
import functools
import math
import os
import re
import subprocess
import sys
import time
import types

import numpy as np
import pytest
import torch

import test_deepseek_v41_keep_1227 as KT
from test_deepseek_v41_ahead_1227 import CTX, DEV, make_toy, text_of
from test_deepseek_v41_keep_1227 import (  # noqa: F401
    test_a_beginning_that_breaks_off,
    test_a_conversation_comes_back_from_the_disk,
    test_a_pass_that_fails_has_computed_nothing,
    test_a_place_in_the_middle_of_a_group,
    test_a_place_the_card_has_no_room_to_copy,
    test_a_prompt_that_is_known_whole,
    test_log_probabilities_of_a_prompt,
    test_reset,
    test_rounds_the_scheduler_launches,
    test_rows_come_while_the_prompt_waits,
    test_rows_that_cannot_be_kept_stay_on_the_card,
    test_rows_that_are_gone,
    test_the_asker_leaves_before_the_first_pass,
    test_the_asker_leaves_in_the_middle_of_a_prompt,
    test_the_asker_leaves_in_the_middle_of_an_answer,
    test_the_conversation_parts_in_the_middle,
    test_the_end_of_an_answer_follows_its_rows_into_host_ram,
    test_the_room_for_rows_is_kept_to,
    test_the_rows_that_come_back_are_the_ones_that_went,
    test_the_same_request_again_behind_its_own_answer,
    test_the_thinking_falls_out_of_the_next_prompt,
    test_through_the_runtime_s_own_admission,
    test_two_conversations_in_turn,
    test_with_tools_the_whole_answer_stays,
    toy,
)
from test_deepseek_v41_pd_1228 import (  # noqa: F401
    test_a_conversation_goes_on,
    test_memory_that_is_refused_behind_a_piece_leaves_the_state_as_it_was,
    test_the_blocks_above_fail_and_the_pass_is_run_again,
    test_the_client_goes_while_the_middle_is_ahead,
    test_the_middle_and_the_end,
    test_the_whole_prompt,
    wide,
)
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: F401
from test_formhp_talks_1228 import shapes

from flliper.srt import formhp_hostkv
from flliper.srt import formhp_kv_index_vmm as KI
from flliper.srt import formhp_lend_vmm as LV
from flliper.srt import formhp_talks as TK
from flliper.srt.model_executor.forward_batch_info import ForwardMode
from flliper.srt.models import deepseek_v41_keep as KEEP
from flliper.srt.models import deepseek_v41_tables as TB
from flliper.srt.models.deepseek_v41_server import RUNG
from flliper.srt.models.deepseek_v41_step import Fixed

#: tokens a chunk: rows enough for every pick and every candidate of the small model, as 32 768 are for the checkpoint
FEW = 32


class Wrote(BaseException):
    """Somebody has written where there is no memory. (No Exception: whoever handles a refused chunk does not handle this.)"""


class Played:
    """formhp_arena_vmm.VmmFields: ``most`` = pages the card has (None = any)."""

    G = granule = 64

    def __init__(self, size, most=None):
        n = -(-size // self.G)
        self.buf, self.ref, self.most, self.dev, self.said = torch.full((n * self.G,), 0xFF, dtype=torch.uint8), np.zeros(n, int), most, None, []

    def tensor(self, field, off, shape, dtype, fill=0):
        return self.buf[off: off + math.prod(shape) * torch.empty((), dtype=dtype).element_size()].view(dtype).view(tuple(shape))

    def _pages(self, spans):
        return [range(lo // self.G, -(-hi // self.G)) for _f, lo, hi in spans]

    def sound(self):
        gone = torch.from_numpy(self.ref == 0).repeat_interleave(self.G)
        if not bool((self.buf[gone] == 0xFF).all()):
            raise Wrote("written where there is no memory")

    def claim_many(self, spans):
        self.sound()
        new = {p for r in self._pages(spans) for p in r if not self.ref[p]}
        if self.most is not None and int((self.ref > 0).sum()) + len(new) > self.most:
            raise RuntimeError("cuMemCreate: CUDA_ERROR_OUT_OF_MEMORY")
        for p in new:
            self.buf[p * self.G: (p + 1) * self.G] = 0
        for r in self._pages(spans):
            self.ref[r.start: r.stop] += 1
        self.said.append(("laid", len(new)))

    def release_many(self, spans, fence=None):
        self.sound()
        for r in self._pages(spans):
            assert (self.ref[r.start: r.stop] > 0).all(), "given back twice"
            self.ref[r.start: r.stop] -= 1
        self.buf[torch.from_numpy(self.ref == 0).repeat_interleave(self.G)] = 0xFF
        self.said.append(("back", len(spans)))

    def committed_bytes(self):
        return int((self.ref > 0).sum()) * self.G

    def close(self):
        self.closed = True


@pytest.fixture
def world(monkeypatch):
    """Every reservation that is opened is a played one; the page thread's jobs run at once."""
    made = types.SimpleNamespace(fields=[], most=None)

    def opened(dev, sizes, log=print, **kw):
        made.fields.append(Played(sizes[TK.FIELD], made.most))
        return made.fields[-1], "registered"

    KI.reset_for_tests()
    monkeypatch.setattr(KI, "wanted", lambda: True)
    monkeypatch.setattr(TB, "CHUNK", FEW)
    monkeypatch.setattr(formhp_hostkv, "HostKvWorker", functools.partial(formhp_hostkv.HostKvWorker, inline=True))
    made.build = functools.partial(TB.build, open_fields=opened)
    yield made
    KI.reset_for_tests()


@pytest.fixture
def chat(toy, monkeypatch, world):  # noqa: F811
    """The suites' own fixture, its conversations in tables that grow."""
    if DEV != "cpu":
        pytest.skip("the card is played on the CPU")
    monkeypatch.setattr(KT, "Fixed", functools.partial(KT.Fixed, tables=world.build))

    class Grown(KT.Chat):
        def __init__(self, *a, turns=True, **kw):
            super().__init__(*a, **kw)
            self.turns = turns
            KI.install(self.s.fixed.tables, self.keeper)

        def turn(self, *waiting):
            assert KI._STATE["ctl"] is self.keeper and KI.arena() is self.s.fixed.tables
            self.keeper.tick(types.SimpleNamespace(waiting_queue=list(waiting), running_batch=None))

        def ask(self, ids, n, **kw):
            """``turns``: the scheduler has one in front of the prompt, which waits, and one behind the answer."""
            if self.turns:
                self.turn(types.SimpleNamespace(origin_input_ids=ids))
            got = super().ask(ids, n, **kw)
            if self.turns:
                self.turn()
            return got

        def sound(self):
            super().sound()
            t = self.s.fixed.tables
            t.vf.sound()
            assert t.late == 0 and (self.keeper.closed or t.there(0) >= min(t.most, self.keeper.n))

    return lambda **kw: Grown(toy, monkeypatch, **kw)


# ---- 1: the row of groups that are not finished ------------------------------------------------------------------------------------------------------------
def test_an_open_group_writes_where_there_is_memory(chat, monkeypatch):
    """The last row of a table is written in nearly every round, however short the conversation is. MUTANT: without memory of its own the write is seen where nobody may write."""
    x = chat(turns=False)
    f = x.s.fixed
    x.ask(text_of(21, 1), 12)
    for s in (1, 3):
        assert int(f.rows[s][-1].view(torch.uint8).ne(0).sum()) and f.tables.upto[0] < 2 * f.rows[s].shape[0]
    monkeypatch.setattr(TK.Talks, "_last_rows", lambda self, talk: [])
    y = chat()
    with pytest.raises(Wrote):
        y.ask(text_of(21, 1), 12)


# ---- 2: the whole prompt first -----------------------------------------------------------------------------------------------------------------------------
def test_there_is_memory_for_all_of_a_prompt_before_its_first_piece(wide, monkeypatch):  # noqa: F811
    """Wide pieces write ahead of the runtime's pass. MUTANT: memory for the pass alone."""
    had = []
    x = wide()
    run = x.s.middle.run
    monkeypatch.setattr(x.s.middle, "run", lambda ids, st, *a, **k: (had.append((st.pos, x.s.fixed.tables.upto[0])), run(ids, st, *a, **k))[1])
    ids = text_of(300, 9)
    x.ask(ids, 3, pieces=(40, 40))
    assert had and had[0][0] == 0 and all(upto >= 300 for _at, upto in had)
    monkeypatch.setattr(TK.Talks, "covers", lambda self, n: min(self.most, -(-int(n) // self.chunk) * self.chunk))                # (nor a chunk ahead)
    monkeypatch.setattr(KEEP, "length", lambda req: 0)
    y = wide()
    monkeypatch.setattr(y.s, "_state_for", lambda slot, first, req, keeper, end: type(y.s)._state_for(y.s, slot, first, req, keeper, first + 40), raising=False)
    with pytest.raises(Wrote):
        y.ask(ids, 3, pieces=(40, 40))


# ---- 3: it goes back behind the copy, and when no round is on its way ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("mutant", [False, True], ids=["behind the copy", "MUTANT: in front of it"])
def test_what_goes_back_has_been_saved(chat, monkeypatch, mutant):
    """A long conversation, whose rows nobody has saved behind its answer, a short one, the long one again: its rows come back from host RAM bit for bit."""
    x = chat(turns=False)
    x.keeper.leave = lambda seat: None
    f, c = x.s.fixed, x.text.cfg
    a, b = text_of(250, 1), text_of(20, 2)
    _n, said = x.ask(a, 6)
    want = [t[: 254 // c.ratios[s]].view(torch.uint8).clone() for s in c.kv_sources for t in (f.rows[s], f.keys[s])]
    assert f.tables.upto[0] >= 256
    if mutant:
        monkeypatch.setattr(f, "reach", lambda n: (f.tables.shrink(0, n), f.tables.open(0, n)))
    x.ask(b, 6, judged=False)
    assert f.tables.upto[0] == 2 * FEW and f.tables.given >= 6
    if not mutant:
        assert x.ask(a + said, 4)[0] == 254
    else:
        x.ask(a + said, 4, judged=False)
    same = all(torch.equal(t[: 254 // c.ratios[s]].view(torch.uint8), w) for (s, t), w in zip([(s, t) for s in c.kv_sources for t in (f.rows[s], f.keys[s])], want))
    assert same != mutant


@pytest.mark.parametrize("wide", [False, True], ids=["as the rounds' times have it", "six tokens in every round"])
def test_nothing_goes_back_while_a_round_is_on_its_way(chat, monkeypatch, wide):
    """What the last conversation had stands until its last round is over; then the next one has what its own rounds reach and no more. How far that is the rounds' widths say, and these the time they take: one of six tokens that
    begins at the last position but one asks for the third chunk, one of five does not."""
    x = chat(right=0.97, turns=False)
    t, ahead, seen, ends = x.s.fixed.tables, x.ahead, [], []
    shrink, grow = t.shrink, t.grow
    monkeypatch.setattr(t, "shrink", lambda talk, n, *a: (seen.append((ahead.now, ahead.out, x.s._round, x.s.fixed.owner)), ends.clear(), shrink(talk, n, *a)))
    monkeypatch.setattr(t, "grow", lambda talk, end: (ends.append(end), grow(talk, end)))
    if wide:
        monkeypatch.setattr(x.s, "_tokens_of", lambda sure: 1 + len(sure))
    ids = text_of(200, 4)
    _c, said = x.ask(ids, 40)
    assert t.upto[0] >= 240 and len(seen) == 1                   # one beginning
    x.ask(ids + said + text_of(5, 5), 20)
    x.ask(text_of(9, 6), 20)
    assert len(seen) == 3 and all(who == (None,) * 4 for who in seen)
    assert 2 * FEW <= t.upto[0] <= t.want[0] == t.covers(max(ends)) <= 3 * FEW and max(ends) >= 28, (t.upto[0], t.want[0], ends)
    if wide:
        assert max(ends) > FEW                                   # (the third chunk was asked for)


# ---- the place of a conversation that has its answer -----------------------------------------------------------------------------------------------------------
def rows_of(x, n):
    f, c = x.s.fixed, x.text.cfg
    return [t[: n // c.ratios[s]].view(torch.uint8).clone() for s in c.kv_sources for t in (f.rows[s], f.keys[s])]


def test_the_place_is_free_as_soon_as_its_rows_are_kept(chat):
    """One conversation alone: behind its answer nothing of the tables has memory; its next question brings all of its rows back while it waits, and they are the ones that left."""
    x = chat(right=0.95, turns=False)
    t, k, ids = x.s.fixed.tables, x.keeper, text_of(150, 1)
    _c, said = x.ask(ids, 9)
    want = rows_of(x, 158)
    assert t.there(0) >= 158 and k.may_close
    x.turn(types.SimpleNamespace(origin_input_ids=[1] * 40))     # somebody waits: he takes the place as it is
    assert t.there(0) >= 158 and k.may_close
    x.turn()
    assert t.upto[0] is None and t.vf.committed_bytes() == 0 and t.idle_bytes() == t.booked and k.closed and bool((t.vf.buf == 0xFF).all())
    x.turn()                                                     # (once)
    ids = ids + said + text_of(4, 2)
    here = []
    x.turn(types.SimpleNamespace(origin_input_ids=ids))
    assert x.ask(ids, 5, admitted=lambda _x: (k._land(True), here.append((k.count["ahead"], all(torch.equal(a, b) for a, b in zip(rows_of(x, 158), want))))))[0] == 158
    assert here == [(79, True)] and k.count["loaded"] == 79 and k.count["saved"] == k.home.store.n == (len(ids) + 4) // 2


def test_the_switch_leaves_the_place_as_it_was(chat, monkeypatch):
    monkeypatch.setenv(KEEP.ENV_LEAVES, "0")
    x = chat(right=0.95)
    k, ids = x.keeper, text_of(90, 1)
    _c, said = x.ask(ids, 9)
    assert k.may_close and not k.closed and x.s.fixed.tables.there(0) >= 98 and x.ask(ids + said, 9)[0] == 98 and k.count["loaded"] == 0
    monkeypatch.setenv(KEEP.ENV_LEAVES, "1")
    x.turn()
    assert k.closed


def test_a_round_that_is_recorded_has_rows_to_write_to(chat, monkeypatch):
    """The runs in front of a recording, while the conversation answered last has given its place back: they stood at its last position."""
    from flliper.srt.model_executor.runner_utils import capture_mode

    x = chat(right=0.95)
    s, ids = x.s, text_of(90, 1)
    _c, said = x.ask(ids, 9)
    monkeypatch.setattr(capture_mode, "get_is_capture_mode", lambda: True)
    monkeypatch.setattr(s, "_round_step", lambda rung, fb: seen.append((s.fixed.tables.there(0), s.round_pos.tolist())))
    seen, s._rung = [], 0
    s.round_pos.fill_(95)
    s.forward(None, None, types.SimpleNamespace(forward_mode=ForwardMode.DECODE))
    assert seen == [(2 * FEW, [0] * len(s.round_pos))]
    s.round_pos.fill_(3)
    s.forward(None, None, types.SimpleNamespace(forward_mode=ForwardMode.DECODE))
    assert seen[1] == (2 * FEW, [3] * len(s.round_pos))


def test_a_copy_that_fails_keeps_the_place(chat):
    """With one place on the card the next question goes on where the conversation stands, and by then its rows are kept."""
    x = chat(right=0.95)
    k, ids = x.keeper, text_of(90, 1)
    out, k.home.out = k.home.out, lambda *a: (_ for _ in ()).throw(RuntimeError("the copy broke off"))
    _c, said = x.ask(ids, 9)
    assert not k.closed and x.s.fixed.tables.there(0) >= 98 and k.count["refused"] == 1
    k.home.out = out
    assert x.ask(ids + said, 5)[0] == 98 and k.closed


def test_a_round_nobody_waits_for_is_over_before_the_place_goes(chat):
    """The fence the place goes back behind: the passes' stream, and the drafter behind every round that is still known."""
    x = chat(right=0.97, turns=False)
    seen, k, t = [], x.keeper, x.s.fixed.tables
    x.ask(text_of(40, 1), 9)
    told = types.SimpleNamespace(synchronize=lambda: seen.append("told"))
    k.stream = types.SimpleNamespace(record_event=lambda: types.SimpleNamespace(synchronize=lambda: seen.append("stream")))
    x.s.rounds_ahead = types.SimpleNamespace(now=types.SimpleNamespace(told=told), out=types.SimpleNamespace(told=None))
    back, t.vf.release_many = t.vf.release_many, lambda *a, **kw: (seen.append("back"), back(*a, **kw))
    x.turn()
    assert seen == ["stream", "told", "stream", "told", "back"]                                  # (the end of the answer is copied behind both, too)


class Standing(Played):
    """Pages that change their owner (formhp_talks_pages): what an expert has not taken meanwhile stands there again as it was left. It is the reservation and its ``pages`` in one."""

    hold, doubt = frozenset(), False

    def __init__(self, size, most=None):
        super().__init__(size, most)
        self.g, self.left, self.taken, self.made, self.now = self.G, {}, set(), np.zeros(len(self.ref), int), 0
        self.age = [0] * 8                                           # (whose pages an expert gets first: one entry a conversation)

    def release_many(self, spans, fence=None):
        was = {p: self.buf[p * self.G: (p + 1) * self.G].clone() for r in self._pages(spans) for p in r}
        super().release_many(spans)
        self.left.update({p: b for p, b in was.items() if not self.ref[p]})

    def claim_many(self, spans):
        new = {p for r in self._pages(spans) for p in r if not self.ref[p]}
        super().claim_many(spans)
        for p in new:
            if p in self.left and p not in self.taken and not self.doubt:
                self.buf[p * self.G: (p + 1) * self.G] = self.left[p]
            else:
                self.now += 1
                self.made[p] = self.now
            self.left.pop(p, None), self.taken.discard(p)

    def last(self, pages):
        return max(int(self.made[p]) for p in pages)

    def free_bytes(self, held=False):
        return 0

    def line(self):
        return ""


@pytest.fixture
def standing(chat, world, monkeypatch):
    def opened(dev, sizes, log=print, **kw):
        world.fields.append(Standing(sizes[TK.FIELD], world.most))
        return world.fields[-1], "registered"

    monkeypatch.setattr(KT, "Fixed", functools.partial(KT.Fixed.func, tables=functools.partial(TB.build, open_fields=opened)))
    monkeypatch.setattr(TK.Talks, "share", lambda self, rows, fields: setattr(self, "pages", self.vf))
    monkeypatch.setattr(LV, "arena", lambda: types.SimpleNamespace(vf="the experts' rows"))
    return chat


def test_a_conversation_alone_finds_its_rows_as_it_left_them(standing):
    """Its place goes back behind every answer, and nobody has come in: nothing is copied, and some rows are held against host RAM each time."""
    x = standing(right=0.95)
    k, ids = x.keeper, text_of(150, 1)
    for turn in range(4):
        cached, said = x.ask(ids, 9)
        assert k.closed and x.s.fixed.tables.upto[0] is None and cached == (0 if not turn else (len(ids) - 5) // 2 * 2)
        ids = ids + said + text_of(4, turn)
    assert k.count["loaded"] == 0 and k.watch.looked == 3 and k.watch.rows > 100 and k.watch.wrong == 0


def test_only_what_an_expert_has_taken_comes_back_from_host_ram(standing):
    x = standing(right=0.95)
    t, k, ids = x.s.fixed.tables, x.keeper, text_of(150, 1)
    _c, said = x.ask(ids, 9)
    (_f, lo, hi), *_ = t._spans(0, 2 * FEW, 3 * FEW)             # a page of the third chunk
    t.vf.taken.add(lo // t.vf.G + 1)
    assert (lo // t.vf.G + 2) * t.vf.G <= hi
    assert x.ask(ids + said + text_of(4, 1), 9)[0] == 158
    assert FEW // 2 <= k.count["loaded"] <= 3 * FEW // 2 and k.watch.wrong == 0          # (a page may lie in two chunks)


def test_the_watch_sees_a_row_that_is_not_the_one_that_left(standing, caplog):
    """MUTANT of the owner's change: a page somebody has written into and nobody has counted."""
    x = standing(right=0.95)
    t, k, ids = x.s.fixed.tables, x.keeper, text_of(150, 1)
    _c, said = x.ask(ids, 9)
    for p in t.vf.left:
        t.vf.left[p] = t.vf.left[p] ^ 1
    x.sound = lambda: None
    x.ask(ids + said + text_of(4, 1), 9, judged=False)
    assert k.watch.wrong == 1 and t.vf.doubt and "are not the ones that were saved" in caplog.text


@pytest.mark.parametrize("as_before", [False, True], ids=["its own rows alone", "MUTANT: whatever stands there"])
def test_the_beginning_another_conversation_has_kept_is_no_fault(standing, caplog, as_before):
    """Every conversation begins with the same two tokens. Their page is in host RAM as the first of them has computed it; the next one, which has no place to go on from, computes it anew in passes of another width, and on a
    card some of its values round the other way (here: the kept one is changed by a step). Both are right: the watch looks at what went from this place or came to it, and says how much it passes over."""
    x = standing(right=0.95)
    k, begin = x.keeper, text_of(2, 7)
    x.ask(begin + text_of(30, 1), 5)
    first = int(k.place[k.card[0]])
    for r in k.home.store.rows:
        r[first] ^= 1
    ids = begin + text_of(148, 2)
    cached, said = x.ask(ids, 9)
    assert cached == 0 and k.closed and int(k.place[k.card[0]]) == first and k.count["saved"] == k.home.store.n
    if as_before:
        k.same[:] = True
    assert x.ask(ids + said + text_of(4, 1), 9)[0] == 158 and k.count["loaded"] == 0
    assert (k.watch.looked, k.watch.wrong, k.watch.passed) == ((1, 1, 0) if as_before else (1, 0, 1)) and x.s.fixed.tables.vf.doubt == as_before
    assert bool(re.search(r"WATCH: 1 of \d+ rows .* place 0: ", caplog.text)) == as_before


@pytest.mark.parametrize("page", [0, 40, 78], ids=["the first page", "one in the middle", "the last page"])
def test_one_byte_that_is_not_the_one_that_left_is_found(standing, monkeypatch, caplog, page):
    """In any page of the conversation's own, the first two tokens' included, whose rows went to host RAM from here; the line names the page, the table and the bytes."""
    x = standing(right=0.95)
    t, k, ids = x.s.fixed.tables, x.keeper, text_of(150, 1)
    monkeypatch.setattr(k.watch, "SAMPLE", 1000, raising=False), monkeypatch.setattr(type(k.watch), "SAMPLE", 1000)
    _c, said = x.ask(ids, 9)
    (_f, lo, _hi), *_ = t._spans(0, 0, 2 * FEW)
    at = lo + page * k.home.tables[0].shape[1] + 3
    t.vf.left[at // t.vf.G][at % t.vf.G] ^= 1
    x.sound = lambda: None
    x.ask(ids + said + text_of(4, 1), 9, judged=False)
    assert k.watch.wrong == 1 and k.watch.passed == 0 and t.vf.doubt and "1 of 79 rows" in caplog.text
    assert f"place {page}: ('rows', 1) 1 of" in caplog.text


def test_rows_from_host_ram_are_looked_at_as_well(standing, caplog):
    """What came back once and stands there the next time is this place's own: the same bytes on both sides."""
    x = standing(right=0.95)
    t, k, ids = x.s.fixed.tables, x.keeper, text_of(150, 1)
    _c, said = x.ask(ids, 9)
    t.vf.taken.update(t.vf.left)                                 # experts have had all of it
    ids = ids + said + text_of(4, 1)
    _c, said = x.ask(ids, 9)
    assert k.count["loaded"] == 79 and k.watch.looked == 0
    x.ask(ids + said + text_of(4, 2), 9)
    assert k.watch.looked == 1 and k.watch.wrong == k.watch.passed == 0
    with caplog.at_level("INFO"):
        x.ask(text_of(9, 5), 1)
    assert "watched 1 conversations" in caplog.text and "wrong 0" in caplog.text                 # (a watch that is silent says that it has looked)


def test_with_threads_of_their_own(chat, monkeypatch):
    """The copies, the memory that comes and the memory that goes, each on its thread; the scheduler turns while they run."""
    monkeypatch.setattr(formhp_hostkv, "HostKvWorker", functools.partial(formhp_hostkv.HostKvWorker.func, inline=False))
    x = chat(right=0.95)
    x.keeper.worker = formhp_hostkv.HostKvWorker()
    talks = [text_of(100 + 30 * i, i) for i in range(3)]
    for turn, i in enumerate((0, 1, 0, 0, 2, 1, 2, 0)):
        _c, said = x.ask(talks[i], 9)
        for _ in range(turn % 3 * 4):
            x.turn()
            time.sleep(0.002)
        talks[i] = talks[i] + said + text_of(3, turn)
    assert x.keeper.count["ahead"] and x.keeper.count["refused"] == 0


# ---- 4: the width of a round -------------------------------------------------------------------------------------------------------------------------------
TRAP = r"""
import ctypes, mmap, os, sys
os.environ["TRITON_INTERPRET"] = "1"
import torch
from flliper.srt.models import deepseek_v41_index as I
kind, sees = sys.argv[1], int(sys.argv[2])
P, D = mmap.PAGESIZE, 128
libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype, libc.mmap.argtypes = ctypes.c_void_p, (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long)
libc.mprotect.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
there, n = 8 * P // D, 32 * P // D                                              # rows with memory / rows of the width the round was recorded for
at = libc.mmap(None, 32 * P, 3, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
keys = torch.frombuffer((ctypes.c_uint8 * (32 * P)).from_address(at), dtype=torch.uint8).view(torch.float8_e5m2).view(n, D)
g = torch.Generator().manual_seed(1)
keys[:there] = (torch.randint(-3, 4, (there, D), generator=g).float() / 2).to(torch.float8_e5m2)
assert libc.mprotect(ctypes.c_void_p(at + 8 * P), 24 * P, 0) == 0               # a page whose memory is being laid: nobody may touch it
q, w, seen = torch.randint(-3, 4, (3, 2, D), generator=g).half(), torch.rand((3, 2), generator=g), torch.tensor([sees - 5, sees, sees - 40])
if kind == "every":
    got, want = I.scored(q, w, keys, seen)[:, :there], I.scored_torch(q.float(), w, keys[:there], seen)
else:
    blocks = torch.stack([torch.cat([torch.arange(20), torch.arange(there // 8, there // 8 + 12)])] * 3).int()          # twelve of them lie behind the memory
    got, want = I.scored_among(q, w, keys, seen, blocks, 8)[:, :160], I.scored_torch(q.float(), w, keys[:160], seen)
assert torch.equal(torch.isinf(got), torch.isinf(want)) and float((got - want).nan_to_num(0, 0, 0).abs().max()) < 1e-3
print("right")
"""


@pytest.mark.parametrize("kind", ["every", "among"])
@pytest.mark.parametrize("sees,ends", [(200, 0), (320, -11)], ids=["what the tokens see", "TRAP: rows without memory"])
def test_a_round_loads_no_row_its_tokens_do_not_see(kind, sees, ends):
    """The two launches of a search, over a table whose rows from 256 on may not be touched. The second case shows that the trap shuts: a token that sees 320 rows ends the process."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TRITON_INTERPRET="1")
    r = subprocess.run([sys.executable, "-c", TRAP, kind, str(sees)], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == ends and ("right" in r.stdout) == (ends == 0), (r.returncode, r.stderr[-1500:])


def test_a_width_beyond_the_memory_answers_alike(chat):
    """The same rounds with every width there is recorded for the whole context: what lies behind the conversation is 0xFF and no number, and nothing of it reaches an answer."""
    x = chat(right=0.95, turns=False)
    x.s.decode_graph_rungs = lambda: tuple(CTX * RUNG + n for n in (1, 2, 3, 4, 6))
    for n in (3, 13, 40):                                        # (three tokens see fewer rows than a pick has places)
        ids = text_of(n, n)
        x.learn(ids, 25)
        x.ask(ids, 25)
    t = x.s.fixed.tables
    assert t.upto[0] < CTX and torch.isnan(x.s.fixed.keys[4][t.upto[0] + 2: -6].float()).all()


# ---- 5: a conversation grows in the middle of an answer -------------------------------------------------------------------------------------------------------
def test_an_answer_grows_over_several_chunks_and_no_round_waits(chat):
    x = chat(right=0.97, turns=False)
    t, ids = x.s.fixed.tables, text_of(20, 3)
    x.learn(ids, 200)
    _c, said = x.ask(ids, 200)
    assert len(said) == 200 and t.late == 0 and t.upto[0] >= 256 and t.laid >= 8


@pytest.mark.parametrize("scheduled", [False, True], ids=["rounds sent ahead", "rounds of the scheduler"])
def test_no_round_goes_out_unannounced(chat, monkeypatch, scheduled):
    """Two launch rounds, the scheduler's decode and the one that sends the next round ahead of it. MUTANT: a round that only takes its number, as the second one did."""
    x = chat(right=0.97, turns=False)
    x.ask(text_of(20, 3), 120, scheduled=scheduled)
    assert x.s.fixed.tables.there(0) >= 140

    def come(self, parts):
        self.number += 1
        for _talk, at, n in parts:
            self.top = max(self.top, at + n - 1)
        return self.number

    monkeypatch.setattr(Fixed, "come", come)
    with pytest.raises(Wrote):
        chat(right=0.97).ask(text_of(20, 3), 120, scheduled=scheduled)


def test_a_prompt_the_card_has_no_room_for_leaves_the_conversation_before_it_whole(chat, world):
    """The refusal is an ordinary one, out of memory: the runtime gives back what is lent and runs the pass again."""
    x = chat(turns=False)
    t = x.s.fixed.tables
    ids = text_of(60, 1)
    _c, said = x.ask(ids, 5)
    t.vf.most = int((t.vf.ref > 0).sum())
    try:
        x.ask(text_of(250, 2), 5)
        raise AssertionError("there was room")
    except torch.OutOfMemoryError as exc:
        assert "CUDA out of memory" in str(exc)
    x.give_up(x.req)
    assert x.ask(ids + said, 5)[0] == 64
    t.vf.most = None
    assert x.ask(text_of(250, 2), 5)[0] == 0


@pytest.mark.parametrize("what,why", [("switch", "FLLIPER_DS41_KV_GROWS=0"), ("search", "FLLIPER_DS41_SEARCH=0"), ("lend", "not lent"), ("driver", "attr vmm=0"), ("room", "OUT_OF_MEMORY")])
def test_whole_tables_where_nothing_can_grow(world, monkeypatch, caplog, what, why):
    if what == "switch":
        monkeypatch.setenv(TB.ENV, "0")
    elif what == "search":
        monkeypatch.setenv("FLLIPER_DS41_SEARCH", "0")
    elif what == "lend":
        monkeypatch.setattr(KI, "wanted", lambda: False)
    world.most = 1 if what == "room" else None
    build = functools.partial(TB.build, open_fields=lambda *a, **k: (None, "attr vmm=0")) if what == "driver" else world.build
    with caplog.at_level("WARNING"):
        got = build(torch.device("cpu"), shapes({1: 2, 4: 1}, 256, 6, 18, 32), 262)
    assert got is None and why in caplog.text and "whole from the start on" in caplog.text and KI.arena() is None
    assert all(getattr(f, "closed", False) for f in world.fields)


def test_without_the_tables_everything_is_as_it_was():
    f = KT.Fixed(make_toy((1, 3))[0], CTX, wide=6)
    assert f.tables is None and all(int(t.view(torch.uint8).sum()) == 0 for d in (f.rows, f.keys) for t in d.values())
    f.reach(10), f.fits(3)
    assert f.comes(5, 3) == 1 and f.top == 7
