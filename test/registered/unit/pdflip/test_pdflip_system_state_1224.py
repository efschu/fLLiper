# SPDX-License-Identifier: Apache-2.0
"""SYSTEM STATE (qwen-1224): a prompt that starts from nothing leaves ONE recurrent state inside its system message, where the next conversation goes on.

The case: every new conversation of a client has a system message of about 7 360 tokens and changes something inside it. The second one parted at 5 632, the third at 6 272, the fourth at
5 376. A state stood behind the system message, none inside: the second and the fourth computed all of their 7 450 and 7 641 tokens (TTFT 1 615 and 1 684 ms); the third went on at 5 632.

Real are the plan of a step (``note_step``), the hybrid tree with its insert and its matcher; the forward is what the older benches of this family do: the values it would write, and its marks."""
from __future__ import annotations

import importlib.util
import logging
import pathlib
import sys
import types
from array import array

import pytest

pytest.importorskip("torch")

from flliper.srt.mem_cache.base_prefix_cache import MatchPrefixParams  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
HERE = pathlib.Path(__file__).resolve().parent


def _load(name, file):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / file)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


RC32 = _load("_rc32_for_system_state", "test_nf_rc32_forkanchor_branch_1022.py")
TA0, group_d = RC32.TA0, RC32.group_d
IM, IM_END, NL, USER, GEN = TA0.IM, TA0.IM_END, TA0.NL, TA0.USER, TA0.GEN
SYSTEM, CALL, END = 8948, 91, 92
VALUES = {"turn": 1.5, "close": 2.5, "branch": 1.75, "system": 3.25}


class Tokenizer:
    words = {"system": [SYSTEM], "<tool_call>": [CALL], "</tool_call>": [END]}

    def encode(self, word, add_special_tokens=False):
        return self.words[word]


@pytest.fixture
def d(group_d):
    from flliper.srt.pdflip import turn_anchor as ta

    RC32._as_worker(group_d, False)
    group_d.setenv("FLLIPER_FORMHP", "1")                                      # the server's form: with it the cap of states per conversation (two and the round's own)
    group_d.setenv("FLLIPER_PDFLIP_MAMBA_MIN_ANCHOR_GAP", "8")
    group_d.delenv("FLLIPER_PDFLIP_MAMBA_MAX_STATES_PER_PATH", raising=False)
    group_d.delenv(ta.SYSTEM_ENV, raising=False)
    group_d.setattr(ta, "_SYSTEM", {"role": None, "call": None, "end": None})
    group_d.setattr(ta, "SYSTEM_MIN", 64)
    group_d.setattr(TA0, "FLA_CHUNK_SIZE", 2)                                  # the grid of the tree's branching points: the small world parts at 78, 88 and 70
    group_d.setattr(ta, "_COUNTS", {})
    ta.set_system_ids(Tokenizer())
    return group_d


def prompt(parts_at, own, question=6000, tools_at=None, length=100):
    """A conversation: the system message (the client's text, everybody's up to ``parts_at``, then this one's own), a question, the generation prompt."""
    text = list(range(3000, 3000 + length))
    if tools_at is not None:
        text[tools_at - 5:tools_at - 3] = [CALL, END]
    ids = [IM, SYSTEM, NL] + text
    ids = ids[:parts_at] + list(range(own, own + len(ids) - parts_at)) + [IM_END, NL]
    return ids + [IM, USER, NL] + list(range(question, question + 12)) + [IM_END, NL] + GEN


def talk(fx, ids, answered=False):
    """One conversation's first pass, whole: the match, the plans of its step, what the forward leaves, the insert (``answered``: behind its answer; as the server does it: with the pass's result).
    -> (where it went on, kinds and places of the states it laid)."""
    from flliper.srt.pdflip import turn_anchor as ta

    n, req = len(ids), TA0._req(fx, ids)
    start, b = len(req.prefix_indices), fx.cache.match_prefix(MatchPrefixParams(key=TA0._key(fx, ids))).mamba_branching_seqlen
    req.mamba_branching_seqlen = b
    TA0._write_kv(fx, req, n)
    if b is not None and start < b < n - 1:
        setattr(req, ta.BRANCH_POS_ATTR, b)
    desc = ta.note_step(batch=types.SimpleNamespace(reqs=[req], req_to_token_pool=fx.pool), desc=None, req=req, row=0, prefix=start, end=n, track_mask=True, main_track=n - 1, chunk=1, page=1, tok=IM)
    laid = {}
    for attr, kind in ta._ATTR_KIND.items():
        p = getattr(req, attr, None)
        if p is not None and p[1] is not None:
            TA0._state(fx, p[1], VALUES[kind])
            laid[kind] = p[0]
    if desc is not None:
        desc.done.update(("gdn",))
    TA0._state(fx, req.mamba_pool_idx, TA0.S_END)
    if not answered:
        req.kv_committed_len = req.kv_allocated_len = n
        req.fill_len = n
        fx.cache.cache_unfinished_req(req)
        assert not ta.has_pending(req), "the states are in the tree with the pass's result"
    RC32._finish(fx, req, n)
    return start, laid


#: where the second, third and fourth conversation parted from those before, in small
PARTED = (78, 88, 70)


def conversations(fx, **kw):
    out = [talk(fx, prompt(103, 0, question=6000, **kw))]
    for k, at in enumerate(PARTED):
        out.append(talk(fx, prompt(at, 20000 + 1000 * k, question=6100 + 100 * k, **kw)))
    return out


def test_the_insert_behind_the_answer_takes_it_too(d):
    fx = TA0._fixture(False)
    talk(fx, prompt(103, 0), answered=True)
    assert TA0._claim(fx, prompt(60, 50000)) == (52, pytest.approx(VALUES["system"]))


def test_a_piece_with_nothing_else_to_lay_brings_it_into_the_tree(d):
    """A long prompt's first piece ends before its last message: the state inside the system message is the only one its step lays."""
    from flliper.srt.pdflip import turn_anchor as ta

    fx, ids = TA0._fixture(False), prompt(103, 0)
    req = TA0._req(fx, ids)
    TA0._write_kv(fx, req, 90)
    desc = ta.note_step(batch=types.SimpleNamespace(reqs=[req], req_to_token_pool=fx.pool), desc=None, req=req, row=0, prefix=0, end=90, track_mask=True, main_track=89, chunk=1, page=1, tok=IM)
    assert [a for a in ta._ATTR_KIND if getattr(req, a, None) is not None] == [ta.SYSTEM_PENDING_ATTR]
    TA0._state(fx, getattr(req, ta.SYSTEM_PENDING_ATTR)[1], VALUES["system"])
    desc.done.update(("gdn",))
    TA0._state(fx, req.mamba_pool_idx, TA0.S_END)
    req.kv_committed_len = req.kv_allocated_len = req.fill_len = 90
    fx.cache.cache_unfinished_req(req, chunked=True)
    assert TA0._claim(fx, prompt(60, 50000)) == (52, pytest.approx(VALUES["system"]))


def test_a_place_another_track_writes_is_written_once(d):
    from flliper.srt.pdflip import turn_anchor as ta

    ids, slots = prompt(103, 0, tools_at=101), TA0._Alloc([21, 22, 23, 24])
    req = _bare(ids)
    batch = types.SimpleNamespace(reqs=[req], req_to_token_pool=types.SimpleNamespace(mamba_allocator=slots))
    ta.note_step(batch=batch, desc=None, req=req, row=0, prefix=0, end=len(ids), track_mask=True, main_track=len(ids) // 8 * 8, chunk=8, page=8, tok=IM)
    assert ta.req_system_pos(req, IM, 8) == 96 == getattr(req, ta.CLOSE_PENDING_ATTR)[0] and getattr(req, ta.SYSTEM_PENDING_ATTR, None) is None


def test_every_later_conversation_goes_on_inside_the_system_message(d, caplog):
    caplog.set_level(logging.INFO)
    fx = TA0._fixture(False)
    talks = conversations(fx)
    assert [start for start, _ in talks] == [0, 52, 78, 52], "half of 105, and the third where the second parted"
    assert talks[0][1]["system"] == 52 and not any("system" in laid for _, laid in talks[1:]), "ONE state, laid by the first"
    assert [laid.get("branch") for _, laid in talks] == [None, 78, 88, 70], "where one parts it still leaves a state, as before"
    depth, state = TA0._claim(fx, prompt(60, 50000, question=6900))
    assert (depth, state) == (52, pytest.approx(VALUES["system"])), "the state that was written there, no other"
    said = [m for m in caplog.messages if "SYSTEM-STATE TRACK" in m]
    assert len(said) == 1 and "at=52 system_end=105 tools_end=- prompt=" in said[0]
    assert sum("D-FORK-ANCHOR SET" in m and "kind=system at=52 state=taken" in m for m in caplog.messages) == 1


def test_RED_without_it_whoever_parts_earlier_starts_from_nothing(d):
    """Four conversations: the second and the fourth computed everything."""
    d.setenv("FLLIPER_FORMB_SYSTEM_STATE", "0")
    talks = conversations(TA0._fixture(False))
    assert [start for start, _ in talks] == [0, 0, 78, 0] and not any("system" in laid for _, laid in talks)


def test_with_a_tool_list_the_state_lies_behind_it(d):
    talks = conversations(TA0._fixture(False), tools_at=64)
    assert talks[0][1]["system"] == 64 and [start for start, _ in talks] == [0, 64, 78, 64]


def test_it_stays_while_the_first_conversation_goes_on(d):
    """The cap of states per conversation takes the oldest ones that are no fork: this one is a fork before the second conversation comes."""
    fx = TA0._fixture(False)
    ids = prompt(103, 0)
    talk(fx, ids)
    for k in range(3):
        ids = ids + list(range(30000 + 100 * k, 30000 + 100 * k + 10)) + [IM_END, NL, IM, USER, NL] + list(range(40000 + 100 * k, 40000 + 100 * k + 5)) + [IM_END, NL] + GEN
        assert talk(fx, ids)[0] > 100
    assert TA0._claim(fx, prompt(60, 50000))[0] == 52


@pytest.mark.parametrize("ids, want", [
    ([IM, SYSTEM, NL] + [7] * 97 + [IM, USER], 50),                                              # half-way
    ([IM, SYSTEM, NL] + [7] * 30 + [CALL, END] + [7] * 65 + [IM, USER], 35),                     # behind the tool list
    ([IM, SYSTEM, NL] + [7] * 10 + [CALL, END] + [7] * 85 + [IM, USER], 50),                     # a tool list below a quarter
    ([IM, SYSTEM, NL] + [7] * 20 + [CALL, 7, END] + [7] * 10 + [CALL, END] + [7] * 62 + [IM, USER], 38),   # the format's example first: no neighbours
    ([IM, SYSTEM, NL] + [7] * 97 + [IM, USER] + [7] * 9 + [CALL, END], 50),                      # the pair in the question
    ([IM, SYSTEM, NL] + [7] * 40 + [IM, USER], 0),                                               # a short system message
    ([IM, USER, NL] + [7] * 97 + [IM, 5], 0),                                                    # no system message: the question's own text
    ([IM, SYSTEM, NL] + [7] * 97, 0),                                                            # nothing behind it
    ([], 0), (None, 0),
])
def test_where_it_lies(d, ids, want):
    from flliper.srt.pdflip import turn_anchor as ta

    got = ta.system_state_pos(array("q", ids) if ids is not None else None, IM, 1)
    assert got == want
    assert ta.system_state_pos(array("q", ids) if ids is not None else None, IM, 16) == want // 16 * 16


def test_what_the_tokenizer_does_not_know(d):
    from flliper.srt.pdflip import turn_anchor as ta

    ids = array("q", [IM, SYSTEM, NL] + [7] * 40 + [CALL, END] + [7] * 55 + [IM, USER])
    assert ta.system_state_pos(ids, IM, 1) == 45
    d.setattr(Tokenizer, "words", {"system": [SYSTEM], "<tool_call>": [1, 2, 3], "</tool_call>": [END]})
    ta.set_system_ids(Tokenizer())
    assert ta.system_state_pos(ids, IM, 1) == 50, "no single token for the pair: half-way"
    ta.set_system_ids(object())
    assert ta.system_state_pos(ids, IM, 1) == 0 and ta.system_state_pos(ids, None, 1) == 0


def _bare(ids, prefix=0, **kw):
    return types.SimpleNamespace(**{"rid": "r", "origin_input_ids": array("q", ids), "output_ids": [], "prefix_indices": range(prefix), "mamba_branching_seqlen": None, "cache_protected_len": prefix, **kw})


def test_only_a_prompt_that_starts_from_nothing(d):
    from flliper.srt.pdflip import turn_anchor as ta

    ids = prompt(103, 0)
    assert ta.req_system_pos(_bare(ids), IM, 1) == 52
    assert ta.req_system_pos(_bare(ids, prefix=10), IM, 1) == 0, "it goes on from a state"
    assert ta.req_system_pos(_bare(ids, mamba_branching_seqlen=78), IM, 1) == 0, "the tree knows its beginning: the branch track lays the state there"
    assert ta.req_system_pos(_bare(ids, output_ids=[5]), IM, 1) == 0
    twin = _bare(ids, mamba_branching_seqlen=100, _d_twin_branch=100)
    assert ta.req_system_pos(twin, IM, 1) == 52, "a place planned for a waiting twin is no beginning the tree knows"
    late = _bare(ids)
    assert ta.req_system_pos(late, IM, 1) == 52
    late.prefix_indices = range(40)
    assert ta.req_system_pos(late, IM, 1) == 52, "a prompt read in pieces: judged at its first"


def test_a_long_prompt_lays_it_in_the_piece_that_runs_through_it(d):
    from flliper.srt.pdflip import turn_anchor as ta

    ids, slots = prompt(103, 0), TA0._Alloc([21, 22, 23, 24])
    req = _bare(ids)
    batch = types.SimpleNamespace(reqs=[req], req_to_token_pool=types.SimpleNamespace(mamba_allocator=slots))
    step = lambda a, b: ta.note_step(batch=batch, desc=None, req=req, row=0, prefix=a, end=b, track_mask=True, main_track=b - 1, chunk=1, page=1, tok=IM)  # noqa: E731
    assert step(0, 40) is None and getattr(req, ta.SYSTEM_PENDING_ATTR, None) is None
    req.prefix_indices = range(40)
    desc = step(40, 90)
    assert getattr(req, ta.SYSTEM_PENDING_ATTR)[0] == 52 and desc is not None and len(desc) == 1 and ta.has_pending(req)
    slot, back = int(getattr(req, ta.SYSTEM_PENDING_ATTR)[1]), []
    slots.free = lambda t: back.append(int(t))
    step(90, len(ids))                                                                                       # never consumed: its slot goes back, nothing new
    assert getattr(req, ta.SYSTEM_PENDING_ATTR, None) is None and back == [slot]


def test_pf2b_ends_a_pass_there_as_at_every_mark_of_the_ids(d):
    from flliper.srt.pdflip import turn_anchor as ta

    marks = ta.static_marks(_bare(prompt(103, 0)), IM, 1)
    assert 52 in marks and marks == sorted(marks)
    d.setenv("FLLIPER_FORMB_SYSTEM_STATE", "0")
    assert 52 not in ta.static_marks(_bare(prompt(103, 0)), IM, 1)


def test_group_p_has_its_own_grid(d):
    from flliper.srt.pdflip import turn_anchor as ta

    d.setenv("FLLIPER_PDFLIP_GROUP", "P")
    assert 52 not in ta.static_marks(_bare(prompt(103, 0)), IM, 1)


def test_the_pair_of_twins_leaves_it_too(d):
    """Two at once with one beginning: the first one's step lays the state of the shared end for the second (d_twin_pass) AND the one inside the system message."""
    import flliper.srt.runtime_context as rc
    from flliper.srt.managers.schedule_batch import Range
    from flliper.srt.pdflip import d_twin_pass as tw
    from flliper.srt.pdflip import turn_anchor as ta

    d.setenv(tw.ENV_BRANCH_MIN, "8")
    d.setattr(rc, "get_server_args", lambda: types.SimpleNamespace(page_size=1, mamba_cache_chunk_size=1, mamba_checkpoint_interval=None, enable_mamba_extra_buffer=lambda: True))
    a, b = _bare(prompt(103, 0, question=6000)), _bare(prompt(103, 0, question=7000))
    for x in (a, b):
        x.full_untruncated_fill_ids, x.extra_key = x.origin_input_ids, None
    a.extend_range = Range(0, len(a.origin_input_ids))
    assert tw.waits(b, 0, [a]) and a.mamba_branching_seqlen == a._d_twin_branch == 107                       # (108 tokens in common: the key of a state there would hold the 109th, where they differ)
    assert ta.req_system_pos(a, IM, 1) == 52
