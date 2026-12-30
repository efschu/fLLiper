# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (FORMHP-ROUND-END): the end of a conversation's round is remembered also where its answer left no state -- one comes back to exactly there.

A decode tracks its GDN state every 256 tokens. An answer that crosses no such mark ("ok", a number, a tool call) finishes without a state of its own; the finished insert anchors nothing, and the cap run behind it used to return
before it had marked the round's end (``_pdflip_round_anchor``). The prompt-end state then stood there as any chunk's and the next question's cap run took it. Start 15d (66d275a49b), 24.12.2026: "PATH-CAP-TAKE node=656
depth=207872 ... end=0 round=0 final=0"; 14 s later 31 931 tokens were computed a second time. rueckkehr.py on the same boot: 6.57 s for 47 new tokens behind the text.

The REAL UnifiedRadixCache with the operation's tree settings (EAGLE bigram keys, extra-buffer track, group D of Form B), driven as the scheduler drives a round (test_formb_repeat_prompt_resume_1221._Op). ``track=None`` = the answer
crossed no mark. MUTANT = the switch at 0: today's tree loses the state."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import pytest

from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

from test_formb_repeat_prompt_resume_1221 import _Op, _states
from test_mamba_anchor_interval_path_cap_0924 import _nodes

GAP = 6                                                                                     # (_d_env's anchor gap; 4096 in operation)


class Talk:
    """One conversation: every question hangs on the last answer; every prompt is read in one piece whose state is tracked at ``len - 2`` (a page's floor below its end)."""

    def __init__(self, op, name, text):
        self.op, self.name, self.ids, self.n = op, name, list(text), 0

    def ask(self, question, answer, track=None, ids=None):
        """-> tokens resumed from the tree. ``ids`` = ask behind this older prefix instead of behind the whole conversation (a return)."""
        prompt = list(self.ids if ids is None else ids) + list(question)
        self.n += 1
        r = self.op.req(f"{self.name}{self.n}", prompt)
        hit = len(r.prefix_indices)
        at = len(prompt) - 2
        if at > hit:
            self.op.chunk(r, len(prompt), at)
        self.op.finish(r, prompt, answer, track=track)
        self.op.pool.free(r)                                                                # (release_kv_cache: the request's row goes back)
        if ids is None:
            self.ids = prompt + list(answer)
        self.last_prompt = prompt
        return hit


def talk(op, k, length=30):
    return Talk(op, f"t{k}-", range(1000 * (k + 1), 1000 * (k + 1) + length))


def held(op):
    return [n for _d, n in _nodes(op.cache) if n.component_data[ComponentType.MAMBA].value is not None]


def q(*v):
    return [50000 + x for x in v]


@pytest.fixture(params=[False, True], ids=["formb_no_end_mark", "end_mark_armed"])
def op(monkeypatch, request):
    return _Op(monkeypatch, request.param)


def test_the_text_is_asked_again_behind_a_short_answer(op):
    t = talk(op, 0)
    assert t.ask(q(1), [7]) == 0
    text_end = len(t.last_prompt) - 2                                                       # where the text's own state lies
    behind = list(t.ids)
    assert t.ask(q(2, 3, 4), [8]) >= text_end                                               # the next question goes on at the end
    assert t.ask(q(5, 6, 7), [9], ids=behind) == text_end                                    # .. and a different one behind the text finds the same state


def test_and_after_five_more_questions(op):
    t = talk(op, 0)
    t.ask(q(1), [7])
    text_end, behind = len(t.last_prompt) - 2, list(t.ids)
    for k in range(5):
        end = len(t.last_prompt) - 2
        assert t.ask(q(10 + k), [20 + k]) >= end                                            # every question goes on where the last prompt ended
        assert len(held(op)) <= 3                                                           # the rule's own number: the newest, its backup, the end node
    assert len(t.ids) - text_end > GAP
    hit = t.ask(q(99), [9], ids=behind)
    assert hit == text_end or len(t.ids) - text_end > 2 * GAP                                # the backup slides on only when a younger end stands the gap behind the newest


def test_mutant_the_switch_at_0_loses_the_text_as_before(op, monkeypatch):
    monkeypatch.setenv(UnifiedRadixCache.ROUND_END_ENV, "0")
    t = talk(op, 0)
    t.ask(q(1), [7])
    text_end, behind = len(t.last_prompt) - 2, list(t.ids)
    t.ask(q(2, 3, 4), [8])
    assert t.ask(q(5, 6, 7), [9], ids=behind) < text_end


def test_a_chunk_state_in_the_middle_of_the_text_goes_before_the_end(op):
    """The end state is not the first to go while a shallower one of the same conversation still lies there."""
    text = list(range(1000, 1040))
    r = op.req("long", text)
    for end, track in ((12, 10), (25, 22), (40, 38)):
        op.chunk(r, end, track)
    op.finish(r, text, [7], track=None)
    assert _states(op.cache) == [38]                                                        # the finishing run takes the chunks, the end stays
    n = held(op)[0]
    assert n._pdflip_round_anchor and n._pdflip_final_anchor and not getattr(n, "_pdflip_capped", False)


def test_an_answer_that_left_its_own_state_is_kept_as_before(op):
    t = talk(op, 0)
    t.ask(q(1), [7, 8, 9, 10, 11, 12], track=len(t.ids) + 1 + 5)                            # a long answer: tracked behind the prompt
    assert _states(op.cache) == [len(t.last_prompt) - 2, len(t.last_prompt) + 5]             # the prompt's end and the answer's


def test_eight_conversations_in_turn_each_finds_its_own_end(monkeypatch):
    op = _Op(monkeypatch, False)
    ts = [talk(op, k, length=20) for k in range(8)]
    for t in ts:
        t.ask(q(1), [7])
    marks = [(len(t.last_prompt) - 2, list(t.ids)) for t in ts]
    for rnd in range(3):
        for t in ts:
            end = len(t.last_prompt) - 2
            assert t.ask(q(2 + rnd), [8 + rnd]) >= end
    for t, (end, behind) in zip(ts, marks):
        assert t.ask(q(77), [9], ids=behind) == end
    assert len(held(op)) <= 8 * 3


def test_nothing_is_marked_where_the_round_holds_no_state(monkeypatch):
    op = _Op(monkeypatch, False)
    prompt = list(range(700, 705))
    r = op.req("tiny", prompt)                                                              # read and answered in one step, never tracked
    op.finish(r, prompt, [1, 2], track=None)
    assert _states(op.cache) == [] and op.cache._pdflip_round_end_node(op.cache.root_node) is None


def test_other_groups_are_left_alone(op, monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "P")
    monkeypatch.setenv("FLLIPER_PDFLIP_MAMBA_MAX_STATES_PER_PATH", "2")
    t = talk(op, 0)
    t.ask(q(1), [7])
    n = held(op)[0]
    assert op.cache._pdflip_round_end_node(n) is None and not getattr(n, "_pdflip_round_anchor", False)
