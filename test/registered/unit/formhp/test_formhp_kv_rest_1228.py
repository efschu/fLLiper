# SPDX-License-Identifier: Apache-2.0
"""FORMHP-KV-REST (formhp_kv_rest): while nobody asks, the K/V of one conversation keeps its place, that of all others leaves as soon as it is kept elsewhere. No clock. CPU only: the real stage machine, the real tick, the walk
that empties the pages above a line, the gate of the idle state; the tree, the experts' rows and the allocator are the lean stage's fakes (a token is a page; the stages are 1000, 2000, 4000, 7000).

What the clocks were there for stays true without them: short questions one behind the other, of one conversation or of two in turns, do not move the stage up and down."""
from __future__ import annotations

import importlib.util
import os
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_kv_down as kd
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_kv_rest as R
from flliper.srt import formhp_scheduler_hooks as hooks
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_spec = importlib.util.spec_from_file_location("_kvrest_lev", Path(__file__).with_name("test_formhp_lean_evict_1111.py"))
LEV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LEV)
_reset = LEV._reset                                         # (the machines' state, and FORMHP-KVSTREAM as running)
PIECE = 500


@pytest.fixture(autouse=True)
def _rule(monkeypatch, _reset):
    monkeypatch.delenv(R.ENV)                               # (their fixture has set the clocks)
    monkeypatch.delenv(ke.LEAN_IDLE_AFTER_ENV, raising=False)
    monkeypatch.setattr(ke, "_lean_host_short", lambda now: None)
    R.reset_for_tests()


class Server:
    """``runs(name=tokens, ...)`` then ``rounds``; ``rest()``: nobody asks until the loop is quiet. A conversation's K/V: pieces of 500 tokens, the pages it was given."""

    def __init__(self, monkeypatch, per_slice=2 * PIECE):
        self.w, _t, _caps, self.alloc, self.tree, self.s = LEV._setup(monkeypatch)
        monkeypatch.setattr(ke, "shrink_hold_s", lambda: 30.0)                  # (what the clock says where one is still asked)
        self.now = {"t": 5000.0}
        monkeypatch.setattr(ke, "_lean_clock", lambda: self.now["t"])
        self.w.ex.clock = lambda: self.now["t"]
        self.s.idle_sleeper = types.SimpleNamespace(_settled=False, work_seq=1)
        self.s.running_batch.reqs, self.nodes = [], {}
        self.looked = 0
        real = kd._demote                                                       # (a slice is so many tokens and not so many ms of this machine)
        monkeypatch.setattr(kd, "_demote", lambda tree, above, **k: real(tree, above, **{**k, "budget_ms": None, "stop_tokens": per_slice}))
        real_longest = R.longest

        def longest(tree):
            self.looked += 1
            return real_longest(tree)

        monkeypatch.setattr(R, "longest", longest)
        self.tree.evictable_size = lambda: sum(len(n.component_data[0].value) for n in self.tree._all() if not n.evicted and not n.component_data[0].lock_ref)
        self.tree.protected_size = lambda: sum(len(n.component_data[0].value) for n in self.tree._all() if not n.evicted and n.component_data[0].lock_ref)

    def lies(self, name, pages, **kw):
        parent = self.nodes[name][-1] if self.nodes.get(name) else None
        for i in range(0, len(pages), PIECE):
            parent = self.tree.add(f"{name}{len(self.nodes.get(name, ()))}", pages[i: i + PIECE], parent, t=self.now["t"], **kw)
            self.nodes.setdefault(name, []).append(parent)

    def on_card(self, name):
        return sum(len(n.component_data[0].value) for n in self.nodes[name] if not n.evicted)

    def _locks(self, names):
        for name, nodes in self.nodes.items():
            for n in nodes:
                n.component_data[0].lock_ref = int(name in names)
        self.tree.refresh()

    def runs(self, **tokens):
        self.s.idle_sleeper._settled, self.s.idle_sleeper.work_seq = False, self.s.idle_sleeper.work_seq + 1
        self.s.running_batch.reqs = [types.SimpleNamespace(rid=k, origin_input_ids=[0] * n, output_ids=[]) for k, n in tokens.items()]
        self._locks(set(tokens))
        return self

    def rounds(self, n=1):
        for _ in range(n):
            ke.scheduler_tick(self.s)
            ke.lean_evict_step(self.s)
            self.now["t"] += 0.06
        return self

    def rest(self, seconds=0.0, most=400):
        """-> how many turns the loop had before it was quiet."""
        self.s.running_batch.reqs = []
        self._locks(set())
        self.s.idle_sleeper._settled = True
        self.s.idle_sleeper.work_seq += 1
        for turn in range(most):
            ke.scheduler_tick(self.s)
            if hooks.round_tick_pending(self.s) is None:
                break
            ke.lean_evict_step(self.s, idle=True)
            self.now["t"] += 0.06
        self.now["t"] += seconds
        return turn

    @property
    def stage(self):
        return self.w.ex.tokens

    @property
    def moves(self):
        return self.w.ex.counters["grow"], self.w.ex.counters["shrink"]


def test_one_conversation_finds_its_place_behind_any_pause_and_nothing_moves(monkeypatch):
    v = Server(monkeypatch)
    v.lies("a", range(1, 6501))
    was, n = v.moves, 6500
    for pause in (0.0, 0.3, 29.0, 31.0, 601.0, 86400.0):
        assert v.rest(pause) == 0, "a quiet server: no work, nobody kept awake"
        assert v.stage == 7000 and v.on_card("a") == 6500 and v.s._formhp_mem_sched.pending is None
        n += 20                                                 # a short question more
        v.runs(a=n).rounds(3)
    assert v.moves == was and v.tree.evicted_ids == []


def test_what_the_others_have_leaves_at_once_and_only_when_it_is_kept_elsewhere(monkeypatch):
    v = Server(monkeypatch)
    v.lies("a", range(1, 3501))
    v.lies("b", range(3501, 6001))
    v.lies("c", range(6001, 6501), l2=False)                    # its copy in host RAM is still being made
    v.runs(a=3500, b=2500, c=500).rounds(2)
    assert v.stage == 7000
    v.rest(most=40)
    assert v.stage == 7000 and v.on_card("c") == 500, "nothing goes that is kept nowhere else"
    v.nodes["c"][0].component_data[0].host_value = "host"
    t = v.now["t"]
    v.rest()
    assert v.stage == 4000 and v.on_card("a") == 3500 and v.on_card("c") == 0 and v.on_card("b") <= 500
    assert v.now["t"] - t < 3.0, "as soon as it is kept, and not after a time"
    v.runs(a=3520).rounds(3)
    assert v.stage == 4000 and v.on_card("a") == 3500


def test_the_first_one_ends_first_and_the_second_comes_down_with_the_end_of_its_answer(monkeypatch):
    v = Server(monkeypatch)
    v.lies("a", range(1, 3001))
    v.lies("b", range(3001, 6501))
    v.runs(a=3000, b=3500).rounds(2)
    v.runs(b=3500).rounds(5)
    assert v.stage == 7000 and v.on_card("b") == 3500, "he runs there: nobody takes a page from him"
    v.rest()
    assert v.stage == 4000 and v.tree.evicted_ids and all(i.startswith("b") for i in v.tree.evicted_ids), "his end, which lay above the place of one conversation"
    assert all(not n.evicted or n.backuped for n in v.nodes["b"])
    was = v.moves
    v.runs(b=3520).rounds(3)
    v.rest(700.0)
    assert v.stage == 4000 and v.moves == was, "he comes back into the place of one"


def test_the_place_is_that_of_the_whole_conversation_also_when_its_end_has_left(monkeypatch):
    v = Server(monkeypatch)
    v.lies("a", range(1, 501))
    v.lies("b", range(4001, 6101))
    v.runs(a=500, b=2100).rounds(2)
    v.rest()
    assert v.on_card("b") == 0 and v.stage == 4000, "its 2100 tokens lay above 4000 and are in host RAM; it needs that stage when it comes back"


def test_what_only_the_disk_has_of_the_one_conversation_is_not_thrown_out(monkeypatch):
    v = Server(monkeypatch)
    v.lies("a", range(1, 3001))
    v.lies("b", range(3001, 6501), l2=False, l3=True)
    v.runs(a=3000, b=3500).rounds(2)
    assert v.rest() < 5 and v.stage == 7000 and v.on_card("b") == 3500 and v.on_card("a") == 3000, "the stage waits for him, the loop is quiet"
    v.runs(c=400).rounds(12)                                    # somebody else: what rests has no claim beside him
    assert v.stage == 1000 and v.on_card("b") == 0


@pytest.mark.parametrize("rounds,moves", [(3, 0), (60, 1)], ids=["a_short_question_between", "a_long_answer_between"])
def test_two_in_turns_the_stage_moves_at_most_once_a_turn_and_never_for_a_short_question(monkeypatch, rounds, moves):
    v = Server(monkeypatch, per_slice=PIECE)
    v.lies("b", range(1, 401))
    v.lies("a", range(401, 6901))
    pages = [n.component_data[0].value for n in v.nodes["a"]]
    v.runs(a=6500).rounds(2)
    grows, shrinks = v.moves
    for _ in range(4):
        v.rest(2.0)
        v.runs(b=400).rounds(rounds)
        if moves:
            assert v.stage == 1000 and v.on_card("a") <= 1000, "a long answer beside nobody: all of it is his"
        else:
            assert v.stage == 7000 and v.on_card("a") >= 6500 - 3 * PIECE
        v.runs(a=6500).rounds(2)
        assert v.stage == 7000 and ke._LEAN_EVICT["target"] is None
        for n, own in zip(v.nodes["a"], pages):                 # (what had left is read back from host RAM)
            n.component_data[0].value = own
            v.alloc.live.update(own.tolist())
        v._locks({"a"})
    assert v.moves[0] - grows == 4 * moves, "up once a turn, with the question that needs it"
    assert v.moves[1] - shrinks == 4 * moves * 3, "down a step at a time, as the pages above it leave (7000, 4000, 2000, 1000)"


def test_whoever_comes_is_asked_for_his_own_need_at_once(monkeypatch):
    v = Server(monkeypatch)
    v.lies("a", range(1, 6501))
    v.runs(a=6500).rounds(1)
    v.rest(5.0)
    ms = v.s._formhp_mem_sched
    v.runs(b=400)
    ke.scheduler_tick(v.s)
    assert ms.pending == 0 and ke._LEAN_EVICT["target"]["limit_slot"] == 1001, "in his first turn, not behind so many rounds"


def test_a_question_that_is_not_counted_yet_leaves_the_place_as_it_is(monkeypatch):
    """Its K/V is being read back (the census leaves it out), or its pass is out and it is in no list."""
    v = Server(monkeypatch)
    v.lies("a", range(1, 6501))
    v.runs(a=6500).rounds(1)
    v.rest(5.0)
    v.s.waiting_queue = [types.SimpleNamespace(rid="q", origin_input_ids=[0] * 6600, output_ids=[], prefetch_deferred=sorted(ke.HELD_DEFER_MARKS)[0])]
    ke.scheduler_tick(v.s)
    assert v.stage == 7000 and v.s._formhp_mem_sched.pending is None and R.tokens_of(v.s._formhp_mem_sched) == 6500
    v.s.waiting_queue = []
    v.runs(b=400).rounds(1)
    v.s.last_batch, v.s.running_batch.reqs = types.SimpleNamespace(reqs=v.s.running_batch.reqs), []
    ke.scheduler_tick(v.s)
    assert v.s._formhp_mem_sched.pending == 0 and R._of(v.s._formhp_mem_sched) is None, "he is between two lists: no rest"


def test_the_rest_begins_when_the_last_result_is_taken_and_is_decided_in_that_turn(monkeypatch):
    v = Server(monkeypatch)
    v.lies("a", range(1, 901))
    v.runs(b=6500).rounds(1)                                    # (cut off by its client: none of its K/V is kept)
    v.s.last_batch, v.s.running_batch.reqs = types.SimpleNamespace(reqs=v.s.running_batch.reqs), []
    ke.scheduler_tick(v.s)
    assert v.stage == 7000 and v.s._formhp_mem_sched.pending is None, "his last pass is out"
    v.s.last_batch = None
    ke.scheduler_tick(v.s)
    assert v.stage == 1000


def test_a_host_short_of_ram_takes_the_place_as_before(monkeypatch):
    v = Server(monkeypatch)
    v.lies("a", range(1, 6501))
    v.runs(a=6500).rounds(1)
    assert v.rest(5.0) == 0 and hooks.round_tick_pending(v.s) is None
    short = {"v": "the host has 100 MiB available"}
    monkeypatch.setattr(ke, "_lean_host_short", lambda now: short["v"])
    assert hooks.round_tick_pending(v.s) == "kv_rest_host_short", "the quiet loop looks"
    v.rest()
    assert v.stage == 1000 and v.on_card("a") <= 1000


def test_nothing_on_the_card_any_more_holds_nothing(monkeypatch):
    v = Server(monkeypatch)
    v.lies("a", range(1, 6501))
    v.runs(a=6500).rounds(1)
    v.rest(5.0)
    v.tree.root_node.children.clear()                           # the cache was flushed
    v.alloc.live.clear()
    v.tree.refresh()
    v.rest()
    assert v.stage == 1000


def test_a_rest_is_measured_once_and_again_only_when_the_card_holds_something_else(monkeypatch):
    v = Server(monkeypatch)
    v.lies("a", range(1, 6501))
    v.runs(a=6500).rounds(1)
    v.rest()
    n = v.looked
    for _ in range(50):
        ke.scheduler_tick(v.s)
    assert v.looked == n
    v.lies("a", range(6501, 6601))
    ke.scheduler_tick(v.s)
    assert v.looked == n + 1 and R.tokens_of(v.s._formhp_mem_sched) == 6600


def test_the_passes_room_goes_back_with_the_last_prompt_and_not_ten_seconds_behind_it(monkeypatch):
    v = Server(monkeypatch)
    v.runs(a=500).rounds(2)
    v.rest()
    ex = v.w.ex
    chain, haus = {"open": True}, {"v": None}
    monkeypatch.setattr(ke, "_chain_open", lambda: chain["open"])
    monkeypatch.setitem(__import__("sys").modules, "flliper.srt.formhp_vram_haus", types.SimpleNamespace(get=lambda card=0: haus["v"]))
    ex.set_transient(400)
    with pytest.raises(ke.ElasticRefused, match="room kept"):
        ex.set_transient(0)                                     # prompts are still being read, and nobody else says what goes
    haus["v"] = object()
    ex.set_transient(200)                                       # the household does
    haus["v"], chain["open"] = None, False
    ex.set_transient(0)
    assert ex.transient == 0
    monkeypatch.setenv(R.ENV, "0")
    ex.set_transient(400)
    with pytest.raises(ke.ElasticRefused, match="held within the last 10 s"):
        ex.set_transient(0)


def test_whose_pages_lie_on_top_keeps_the_stage_while_he_runs_and_comes_down_behind_it(monkeypatch):
    v = Server(monkeypatch)
    v.lies("a", range(1, 6501))
    v.lies("b", range(6501, 6901))
    v.runs(a=6500).rounds(2)
    v.rest(5.0)
    v.runs(b=400).rounds(30)
    assert v.stage == 7000 and v.on_card("a") <= 1000 and v.on_card("b") == 400, "nobody moves the pages of who runs"
    v.rest()
    assert v.stage == 1000 and v.on_card("b") == 0
