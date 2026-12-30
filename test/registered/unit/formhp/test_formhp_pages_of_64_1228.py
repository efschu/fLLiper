# SPDX-License-Identifier: Apache-2.0
"""The K/V stage with 64 tokens a page, as Qwen3.8-Flash-Next has them. CPU only.

The tests of the stage, its floor, the cap and the walks over the cache had one token a page: there a count of pages is a count of tokens, and what holds one against the other is right. One line stood at a 64th of its place for weeks
that way. ``Server64`` is the same small world with real pages: the real paged allocator with its cap, the real highest page in use, the real stage machine and tick, the real walk; the tree and the experts' rows are the stage
tests' stand-ins. Whoever adds a line, a floor or a room to the K/V stage can run it here.

Random conversations come, go, rest and come back. What holds at every step: nobody lies above the stage, nobody is given a page above it, nothing is taken from the card that lies inside the stage that is wanted, and an idle
server ends at the smallest stage that holds its longest conversation."""
from __future__ import annotations

import importlib.util
import os
import random
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_kv_down as kd
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_kv_rest as R
from flliper.srt import formhp_kvstream as ks
from flliper.srt import formhp_kvstream_stage as kss
from flliper.srt import formhp_round_side as rs
from flliper.srt import formhp_scheduler_hooks as hooks
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from flliper.srt.pdflip import d_seat_vram as V
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_p64_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KV = _sibling("test_formhp_kv_elastic_1026")
KD = _sibling("test_formhp_kvdown_1028")
KD._Node.__lt__ = lambda a, b: a.last_access_time < b.last_access_time          # (as the real tree's nodes)
PAGE, PIECE = 64, 4 * 64
STAGES = tuple(PAGE * p for p in (16, 32, 64, 112))


class Tree(KD._Tree):
    """The stand-in for the radix tree, its pages in the real allocator."""

    def __init__(self, server):
        super().__init__(types.SimpleNamespace(live=set()))
        self.server = server

    def _free(self, n, tracker):
        slots = n.component_data[0].value
        self.server.looks_at(n)
        super()._free(n, tracker)
        self.server.alloc.free(slots)

    def evictable_size(self):
        return sum(len(n.component_data[0].value) for n in self._all() if not n.evicted and not n.component_data[0].lock_ref)

    def protected_size(self):
        return sum(len(n.component_data[0].value) for n in self._all() if not n.evicted and n.component_data[0].lock_ref)


class Server64:
    """Conversations by name: ``asks(name, tokens)`` = it runs with so many tokens (what is on the card is found again, the rest is read), ``ends(name)``, ``rounds(n)``, ``rests()``."""

    def __init__(self, monkeypatch, rest=True):
        for e in (kss.LEAN_ENV, kss.ENV, "FLLIPER_FORMHP_KV_LEAN_EVICT", "FLLIPER_FORMHP_KV_LEAN_EVICT_MS", ke.LEAN_IDLE_AFTER_ENV, R.ENV):
            monkeypatch.delenv(e, raising=False)
        monkeypatch.setenv(R.ENV, "1" if rest else "0")
        monkeypatch.setenv("FLLIPER_FORMHP_KV_HOST_STAGED", "0")
        for m in (kss, rs, R):
            m.reset_for_tests()
        ke.set_boot_tokens(None), ke.install(None), ke._lean_evict_reset()
        monkeypatch.setattr(ks, "_PLAN", object())                              # FORMHP-KVSTREAM runs: the lean stage
        monkeypatch.setattr(ke, "_lean_host_short", lambda now: None)
        monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: STAGES)
        self.now = 1000.0
        monkeypatch.setattr(ke, "_lean_clock", lambda: self.now)
        w = self.w = KV._world()
        w.ex.boot_tokens = w.ex.tokens = STAGES[0]
        w.ex.clock = lambda: self.now
        ke.install(w.ex)
        self.alloc = PagedTokenToKVPoolAllocator(STAGES[-1], page_size=PAGE, dtype=torch.bfloat16, device="cpu", kvcache=None, need_sort=True)
        self.tree, self.s = Tree(self), KV._sched()
        s = self.s
        s.page_size, s.token_to_kv_pool_allocator, s.tree_cache, s._formhp_solo = PAGE, self.alloc, self.tree, True
        s.idle_sleeper = types.SimpleNamespace(_settled=False, work_seq=1)
        real = kd._demote                                                       # (a slice is so many tokens, not so many ms of this machine)
        monkeypatch.setattr(kd, "_demote", lambda tree, above, **k: real(tree, above, **{**k, "budget_ms": None, "stop_tokens": 2 * PIECE}))
        self.said, self.runs = {}, {}                                           # name -> its nodes; who runs -> tokens
        self.left = 0
        ke.scheduler_tick(s)
        V._engage_kv_cap(self.alloc, w.ex.tokens, PAGE)

    # -- what has to hold
    @property
    def stage(self):
        return self.w.ex.tokens

    def looks_at(self, node):
        """The walk takes ``node`` off the card: it, or one it hangs on, reaches above the stage that is wanted."""
        ms = self.s._formhp_mem_sched
        want = ms.stage_tokens[ms.pending if ms.pending is not None else ms.stage] // PAGE
        n, top = node, 0
        while n is not None and n.component_data[0].value is not None and n is not self.tree.root_node:
            top, n = max(top, int(n.component_data[0].value.max()) // PAGE), n.parent
        assert top > want, f"{node.id} lies in pages up to {top}, the stage that is wanted holds {want}"
        self.left += len(node.component_data[0].value)

    def holds(self):
        assert V.max_live_page(self.alloc) * PAGE <= self.stage, "somebody lies above the stage"
        free = torch.cat([self.alloc.free_pages, self.alloc.release_pages])
        assert free.numel() == 0 or int(free.max()) * PAGE <= self.stage, "a page above the stage can be handed out"
        on_card = sum(len(n.component_data[0].value) for n in self.tree._all() if not n.evicted)
        assert on_card + self.alloc.available_size() + int(getattr(self.alloc, "residency_withheld_slots", 0)) == STAGES[-1]

    # -- conversations
    def on_card(self, name):
        return sum(len(n.component_data[0].value) for n in self.said.get(name, ()) if not n.evicted)

    def _locks(self):
        for name, nodes in self.said.items():
            for n in nodes:
                n.component_data[0].lock_ref = int(name in self.runs)
        self.tree.refresh()

    def asks(self, name, tokens):
        tokens = -(-tokens // PIECE) * PIECE
        nodes = self.said.setdefault(name, [])
        self.s.waiting_queue = [types.SimpleNamespace(rid=name, origin_input_ids=[0] * tokens, output_ids=[])]
        self.s.idle_sleeper._settled, self.s.idle_sleeper.work_seq = False, self.s.idle_sleeper.work_seq + 1
        ke.scheduler_tick(self.s)
        missing = [n for n in nodes if n.evicted]
        need = PIECE * (len(missing) + max(0, tokens // PIECE - len(nodes)))
        for _ in range(200):                                                    # (the admission's own eviction: the coldest leaf first)
            if self.alloc.available_size() >= need:
                break
            self.runs[name] = tokens
            self._locks()
            leaf = min((n for n in self.tree.evictable_device_leaves), key=lambda n: n.last_access_time, default=None)
            if leaf is None:
                break
            looks, self.looks_at = self.looks_at, lambda n: None
            self.tree._evict_device_leaf(leaf, {0: 0, 2: 0})
            self.looks_at = looks
        assert self.alloc.available_size() >= need, "the stage was grown for him"
        for n in missing:
            n.component_data[0].value = self.alloc.alloc(PIECE).to(torch.int64)
        while len(nodes) * PIECE < tokens:
            nodes.append(self.tree.add(f"{name}{len(nodes)}", self.alloc.alloc(PIECE).to(torch.int64), nodes[-1] if nodes else None, t=self.now))
            nodes[-1].component_data[0].value = nodes[-1].component_data[0].value.to(torch.int64)
        for n in nodes:
            n.last_access_time = self.now
        self.runs[name], self.s.waiting_queue = tokens, []
        self._batch()

    def ends(self, name):
        del self.runs[name]
        self._batch()

    def _batch(self):
        self.s.running_batch.reqs = [types.SimpleNamespace(rid=k, origin_input_ids=[0] * n, output_ids=[]) for k, n in self.runs.items()]
        self._locks()

    def rounds(self, n=1):
        for _ in range(n):
            ke.scheduler_tick(self.s)
            ke.lean_evict_step(self.s)
            self.now += 0.06
            self.holds()

    def rests(self, most=600):
        assert not self.runs
        self.s.idle_sleeper._settled, self.s.idle_sleeper.work_seq = True, self.s.idle_sleeper.work_seq + 1
        for _ in range(most):
            ke.scheduler_tick(self.s)
            if hooks.round_tick_pending(self.s) is None:
                return
            ke.lean_evict_step(self.s, idle=True)
            self.now += 0.06
            self.holds()
        raise AssertionError("the server does not come to rest")


def smallest(tokens, air=0):
    return next(t for t in STAGES if t >= tokens + air)


def test_what_lies_inside_the_stage_stays_while_somebody_else_runs(monkeypatch):
    """The line of the walk stood at the count of the pages: 16 for a stage of 1024 tokens."""
    v = Server64(monkeypatch)
    for name, n in (("other", 256), ("small", 512), ("long", 5000)):
        v.asks(name, n), v.rounds(2), v.ends(name)
    v.rests()
    assert v.stage == STAGES[-1] and v.on_card("small") == 512
    v.asks("other", 256), v.rounds(60)
    assert v.stage == STAGES[0] and v.on_card("small") == 512 and v.on_card("other") == 256
    assert v.on_card("long") == STAGES[0] - 512 - 256, "as much of it as the small stage has room for beside the two"
    v.ends("other")


def test_an_idle_server_ends_at_the_stage_of_its_longest_conversation(monkeypatch):
    v = Server64(monkeypatch)
    for name, n in (("a", 1500), ("b", 1500), ("c", 700)):
        v.asks(name, n)
    v.rounds(2)
    assert v.stage == smallest(1536 + 1536 + 768)
    for name in "abc":
        v.ends(name)
    v.rests()
    assert v.stage == smallest(1536) and max(v.on_card("a"), v.on_card("b")) <= 1536


def test_all_of_the_one_conversation_can_leave_and_its_place_stays_until_the_cache_is_empty(monkeypatch):
    v = Server64(monkeypatch)
    v.asks("first", 3000), v.asks("second", 1500), v.rounds(2)
    v.tree.root_node.children.pop("first0"), v.alloc.free(torch.cat([n.component_data[0].value for n in v.said.pop("first")]))     # (cut off by his client: nothing of him is kept)
    v.ends("first"), v.ends("second")
    v.rests()
    assert v.on_card("second") == 0 and v.stage == smallest(1536), "all of him lay above, and is in host RAM: he comes back into this stage"
    v.asks("third", 4000), v.rounds(1), v.ends("third")
    v.rounds(1)                                                                 # his rest has begun, the stage is on its way down to him
    for name in ("second", "third"):
        for n in v.said.pop(name):
            if not n.evicted:
                v.alloc.free(n.component_data[0].value)
    v.tree.root_node.children.clear(), v.tree.refresh()                         # the cache is flushed
    v.rests()
    assert v.stage == STAGES[0]


@pytest.mark.parametrize("rest", [True, False], ids=["one_keeps_its_place", "with_the_clocks"])
@pytest.mark.parametrize("seed", range(20))
def test_any_conversations(monkeypatch, seed, rest):
    r = random.Random(seed)
    v = Server64(monkeypatch, rest)
    for _ in range(60):
        x = r.random()
        if x < 0.40 and len(v.runs) < 3:
            name = r.choice([n for n in "abcdef" if n not in v.runs])
            room = STAGES[-1] - sum(v.runs.values()) - 2 * PIECE
            least = PIECE * len(v.said.get(name, ()))
            if max(least, PIECE) <= room:
                v.asks(name, r.randint(max(least, PIECE), min(room, max(least, r.choice([600, 2500, 6000])))))
        elif x < 0.70 and v.runs:
            v.ends(r.choice(sorted(v.runs)))
        elif x < 0.95:
            v.rounds(r.choice([1, 3, 40]))
        else:
            v.now += r.choice([1.0, 35.0, 700.0])
        if rest and not v.runs and r.random() < 0.5:
            v.rests()
    while v.runs:
        v.ends(sorted(v.runs)[0])
        v.rounds(1)
    if rest:
        v.rests()
        longest = R.tokens_of(v.s._formhp_mem_sched)
        assert v.stage == smallest(max(longest, 1), int(v.s._formhp_mem_sched.air_tokens)) or R._of(v.s._formhp_mem_sched).stay
