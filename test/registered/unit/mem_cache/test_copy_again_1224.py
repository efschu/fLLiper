# SPDX-License-Identifier: Apache-2.0
"""FORMHP-COPY-AGAIN (qwen-1224): more recurrent states on the card than the host RAM has places for, and then nobody asks anything. On the metal 16 109 of them were copied in three minutes.

Real are the tree with its sweep, the idle publish, the states' pool over a real arena (the C library), the store with its index, its evictor and the writer's pass, and what decides whether a state may go to the
disk. Doubles: the copy stream (it copies at once, the acknowledgement comes behind the sweep) and the server's idle loop, which has nothing else to do."""
from __future__ import annotations

import collections
import importlib.util
import logging
import os
import re
import shutil
import types
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_detach
from flliper.srt.managers import pdflip_flush_nonblock as FN
from flliper.srt.mem_cache import copy_again as CA
from flliper.srt.mem_cache import l3_own_requests as own
from flliper.srt.mem_cache import l3_secured as l3s
from flliper.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from flliper.srt.mem_cache.radix_cache import RadixKey
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as Tree
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=25, suite="base-a-test-cpu")
pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc (real C arena)")
L3_ASYNC_REAL = True                                     # (the scheduler's forms of l3_secured, not the bench's writing ones)


def _load(name, where="."):
    spec = importlib.util.spec_from_file_location("_ca_" + name, os.path.join(os.path.dirname(__file__), where, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B, M, T = _load("test_l3_reuse_after_restart_0928"), _load("test_arena_mamba_direct_1427"), _load("test_pdflip_d_seat_compact_0930", "../pdflip")
KV, STATE = ComponentType.FULL, ComponentType.MAMBA
PROBE, REAL = "probe-paar-g-51137604", "chatcmpl-7f3a"
STATES, PLACES = 8, 3


class Stream:
    """The copy stream: what the tree orders is on the host at once, told at the next poll."""

    write_policy = "write_back"

    def __init__(self, bench):
        self.bench, self.copies = bench, collections.Counter()

    def write(self, device_indices, node_id=-1, extra_pools=None, host_indices=None):
        for x in extra_pools or ():
            self.bench.pool.backup_from_device_all_layer(self.bench.card, x.host_indices, x.device_indices % M.N, "direct")
        self.copies[node_id] += 1
        return host_indices


class Server:
    def __init__(self, tmp_path, monkeypatch, states=STATES, places=PLACES):
        self.store = B._boot(tmp_path, monkeypatch, "boot1")
        self.arena = B.ShmArena(os.path.join(os.path.dirname(self.store._arenas[B.KV_TOTAL].path), f"arena-{M.TOTAL}.bin"), M.TOTAL, places)
        self.store._arenas[M.TOTAL] = self.arena
        self.pool, self.card = M._pool(self.arena), M._device_pool()
        self.pool._backend = self.store
        self.tree, card_pool, rows = T._build()
        self.stream = self.tree.cache_controller = Stream(self)
        self.tree._pdflip_mamba_pool = lambda: self.pool
        self.tree._mamba_write_through_pin_admissible = lambda node, write_back=False: True
        self.nodes, self.texts = [], []
        for i in range(states):
            text = list(range(1000 * (i + 1), 1000 * (i + 1) + 16))
            self.tree.insert(InsertParams(key=RadixKey(array("q", text)), value=rows.alloc(16), mamba_value=card_pool.mamba_allocator.alloc(1).reshape(1)))
            node = next(n for n in self.tree.root_node.children.values() if n not in self.nodes)
            node.hash_value, node.l3_present = [f"{i:02d}{k:02d}" + "ab" * 30 for k in range(16)], True          # the KV has its copy; the state is on the card alone
            self.nodes.append(node), self.texts.append(text)
        self.loop = types.SimpleNamespace(enable_hierarchical_cache=True, tree_cache=self.tree, running_batch=None, waiting_queue=[], chunked_req=None, forward_ct=1)

    @property
    def copies(self):
        return [self.stream.copies[n.id] for n in self.nodes]

    def poll(self):
        """The acknowledgements, as ``writing_check`` works them off."""
        t = self.tree
        for i, w in list(t.ongoing_write_through.items()):
            assert t._pdflip_direct_complete(w.node, t._write_receipts.pop(i))
            del t.ongoing_write_through[i]
            t.dec_lock_ref(w.node, w.lock_params)
            w.node.write_through_pending_id = None

    def writer(self):
        l3s._promote_drain()                              # (the hand-over's thread: a file somebody relied on is one like every other again)
        l3s.note_cycle(self.store.l3_write_behind_pass())

    def idle(self, turns=300):
        """The loop with nothing to do. The writer comes now and then, and every 50 turns a pass of somebody who has nothing to do with these states (a health check)."""
        for i in range(turns):
            FN.idle_publish(self.loop)
            self.poll()
            if i % 3 == 2:
                self.writer()
            if i % 50 == 49:
                self.loop.forward_ct += 1

    def request(self, i, rid):
        """Somebody asks for text ``i`` again: a match in the tree, a pass on the card, the turn's end."""
        own.begin(rid)
        self.tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", self.texts[i]))))
        self.loop.forward_ct += 1
        own.turn_end(rid, [self.nodes[i]], None)
        own.end(rid)

    def on_the_disk(self):
        return [os.path.exists(self.store._existing_path(self.pool._stems([n.hash_value[-1]])[0]) or "") for n in self.nodes]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (own.ENV, own.RIDS_ENV, CA.ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(FN, "idle_publish_on", lambda: True)
    monkeypatch.setattr(formhp_detach, "host_is_detached", lambda: True)
    now = types.SimpleNamespace(t=1000.0)
    own.reset_for_tests(), CA.reset_for_tests()
    monkeypatch.setattr(own, "clock", lambda: now.t)
    yield now
    own.reset_for_tests(), CA.reset_for_tests()


@pytest.fixture
def ours(tmp_path, monkeypatch):
    """The states on the card are those of our own measuring requests, the last of them is through."""
    s = Server(tmp_path, monkeypatch)
    own.begin(PROBE), own.end(PROBE)
    return s


@pytest.fixture
def real(tmp_path, monkeypatch, _clean):
    s = Server(tmp_path, monkeypatch)
    own.begin(REAL), own.end(REAL)
    return s


def test_states_of_our_own_are_copied_once_and_then_there_is_quiet(ours, caplog):
    caplog.set_level(logging.INFO, logger=CA.logger.name)
    ours.idle(40)
    assert ours.copies == [1] * STATES and not any(ours.on_the_disk())
    ours.idle(400)
    assert ours.copies == [1] * STATES, "the number of copies has to stand still"
    ours.idle(3)
    assert ours.loop._pdflip_idle_publish_clean_at == ours.loop.forward_ct, "nobody walks the tree again before the next pass"
    lines = [r for r in caplog.records if CA.MARK in r.getMessage()]
    assert len(lines) == STATES - PLACES and all(r.levelno == logging.INFO and "LET-GO" in r.getMessage() and "it may not go there" in r.getMessage() for r in lines)


def test_the_bench_shows_the_loop(ours, monkeypatch):
    monkeypatch.setenv(CA.ENV, "0")
    ours.idle(400)
    assert sum(ours.copies) > 300, "one a turn, the first ones of the tree push each other out"


def test_real_conversations_with_the_disk_switched_off(real, monkeypatch):
    """FLLIPER_FORMHP_L3D_PERSIST=0 lets every state leave without a copy."""
    monkeypatch.setenv(own.ENV, "0")
    real.idle(400)
    assert real.copies == [1] * STATES and not any(real.on_the_disk())
    assert _flush(real) == 0 and real.copies == [1] * STATES, "nothing goes to the disk, so the flush has nothing to save"
    monkeypatch.setenv(CA.ENV, "0")
    real.idle(400)
    assert sum(real.copies) > 300, "without the rule it is the same loop, with real conversations"


def _cap(server, states):
    ev = server.store._evictor
    with ev._lock:
        ev.max_size_bytes = states * M.TOTAL + ev._directory_bytes_locked()
    ev._is_storage_owner = ev._eviction_configured = ev._eviction_enabled = True
    return ev


def test_real_conversations_and_a_store_too_small_for_them(real, monkeypatch, caplog):
    """The cap takes the files of states that are still on the card. They are not copied, and written, in a circle."""
    caplog.set_level(logging.INFO, logger=CA.logger.name)
    _cap(real, 2)
    real.idle(400)
    assert real.copies == [1] * STATES and 0 < sum(real.on_the_disk()) <= 2
    assert "the store's cap took it" in caplog.text
    monkeypatch.setenv(CA.ENV, "0")
    for _ in range(10):                                                                   # (how fast it goes round is the disk's affair)
        real.idle(400)
        if sum(real.copies) > 100:
            break
    assert sum(real.copies) > 100, "without the rule: a circle over the disk"


def test_real_conversations_and_a_full_disk(real, monkeypatch):
    """Nothing can be written. The states stay in the host RAM, the next one is refused; nothing goes round, with the rule and without it. When there is room again all of them are saved."""
    monkeypatch.setenv(CA.ENV, "0")
    ev = real.store._evictor
    reserve = ev.reserve
    ev.reserve = lambda *a, **k: False
    real.idle(400)
    assert sorted(real.copies) == [0] * (STATES - PLACES) + [1] * PLACES
    ev.reserve = reserve
    real.idle(400)
    assert real.copies == [1] * STATES and all(real.on_the_disk())


def test_whoever_is_used_again_is_saved_again(real, _clean):
    ev = _cap(real, 2)
    real.idle(200)
    gone = real.on_the_disk().index(False)
    ev.max_size_bytes = 0                                                                 # the cap is raised
    real.request(gone, REAL)
    real.idle(200)
    assert real.copies == [2 if i == gone else 1 for i in range(STATES)] and real.on_the_disk()[gone]


def test_our_own_next_question_does_not_make_it_worth_saving(ours):
    ours.idle(200)
    for _ in range(5):
        for i in range(STATES):
            ours.request(i, PROBE)
            ours.idle(20)
    assert ours.copies == [1] * STATES


def test_a_real_conversation_that_goes_on_from_our_state_gets_it_to_the_disk(ours):
    ours.idle(200)
    name = ours.nodes[0].hash_value[-1]
    assert own.unwanted(name)
    ours.request(0, REAL)
    assert not own.unwanted(name), "at once, the writer has not looked yet"
    ours.writer()
    assert not own._chains and not own.unwanted(name)
    ours.idle(200)
    assert ours.copies == [2] + [1] * (STATES - 1) and ours.on_the_disk() == [True] + [False] * (STATES - 1)


def test_when_the_card_gives_a_state_up_it_is_copied_whatever_became_of_the_first_copy(ours):
    ours.idle(200)
    node = next(n for n in ours.nodes if not ours.pool.anchor_held(n.hash_value[-1]))
    assert ours.tree.write_backup_anchor_only(node) == 1
    ours.poll()
    assert ours.pool.anchor_held(node.hash_value[-1])


def test_who_names_his_nodes_gets_them_copied(ours):
    """A turn's end, a chunk, KV-DOWN: they ask for these nodes, not for whatever is left."""
    ours.idle(200)
    node = next(n for n in ours.nodes if not ours.pool.anchor_held(n.hash_value[-1]))
    assert ours.tree.publish_unbacked_sweep(first=[node])["issued"] == 0
    assert ours.tree.publish_unbacked_sweep(first=[node], chain_only=True)["issued"] == 1


def _flush(s, rounds=64):
    """``Scheduler.flush_cache``'s loop: up to 64 rounds of the sweep, each waits for its copies."""
    s.tree._pdflip_flush_spill = True
    try:
        for i in range(rounds):
            if s.tree.publish_unbacked_sweep(max_issue=256)["unbacked"] == 0:
                return i
            s.poll()
            s.writer()
        return rounds
    finally:
        s.tree._pdflip_flush_spill = False


def test_the_flush_leaves_our_own_states_alone(ours, monkeypatch):
    ours.idle(200)
    assert _flush(ours) == 0 and ours.copies == [1] * STATES
    monkeypatch.setenv(CA.ENV, "0")
    assert _flush(ours) == 64 and sum(ours.copies) > 100, "without the rule a flush went its 64 rounds for them"


def test_the_flush_saves_what_the_cap_took(real):
    ev = _cap(real, 2)
    real.idle(200)
    ev.max_size_bytes = 0
    held = lambda: [bool(real.pool.anchor_held(n.hash_value[-1])) for n in real.nodes]                     # noqa: E731 -- in the host RAM or on the disk
    assert not all(held()) and _flush(real) < 64 and all(held())


def test_the_limit_whatever_the_reason(real, monkeypatch, caplog):
    """A copy that is never complete, for a reason nobody has thought of: three times, then an error line with the name and the number, and quiet until somebody asks for the node."""
    monkeypatch.setattr(Tree, "_state_complete", lambda self, node, mp, rows, receipt: mp.abort_write(rows) and False)
    real.idle(400)
    assert real.copies == [CA.MOST] * STATES
    said = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR and CA.MARK in r.getMessage()]
    assert len(said) == STATES and all(re.search(r"STOP n=\d+: the state of node \d+ \(depth 16, \w{12}\) was copied from the card 3 times", x) for x in said)
    real.request(2, REAL)
    real.idle(300)
    assert real.copies == [CA.MOST * 2 if i == 2 else CA.MOST for i in range(STATES)] and CA.STATS["stopped"] == STATES + 1


def test_the_limit_holds_for_the_kv_too(real, caplog):
    for n in real.nodes[1:]:
        n._state_copied_at, n.pdflip_anchor_secured = n.last_access_time, True
    real.pool.anchor_held = lambda name: True
    node = real.nodes[0]
    node.l3_present = False
    n0 = [0]

    def write_backup(nd, **kw):                           # the tree's own from here on: entered, copied, and lost on the way
        n0[0] += 1
        real.tree._pdflip_anchor_only_ids.discard(nd.id)
        real.tree._track_write_through_node(nd, real.tree.inc_lock_ref(nd).to_dec_params())
        return 1

    real.tree.write_backup = write_backup
    real.tree._pdflip_direct_complete = lambda nd, receipt=None: True
    real.idle(300)
    assert n0[0] == CA.MOST and "STOP n=1: the KV of node %d" % node.id in caplog.text


def test_whoever_orders_one_copy_too_many_is_named(real, caplog):
    """Not the sweep: somebody else goes round. The copy is made, the line says who."""
    node = real.nodes[0]
    for i in range(CA.MOST + 3):
        assert real.tree.write_backup_anchor_only(node) == 1
        real.poll()
        node.pdflip_anchor_secured = False
    said = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR and "OVER" in r.getMessage()]
    assert len(said) == 1 and "copied from the card 4 time(s) with its state" in said[0] and "write_backup_anchor_only<test_whoever_orders_one_copy_too_many_is_named" in said[0]


def test_the_names_of_our_own_pages_are_bounded(monkeypatch):
    monkeypatch.setattr(own, "REAL_MAX", 5)
    own._keep(own._OURS, [str(i) for i in range(9)])
    own._keep(own._OURS, ["5"])
    assert list(own._OURS) == ["4", "6", "7", "8", "5"]


@pytest.mark.parametrize("value, most", [(None, 3), ("", 3), ("0", 0), ("7", 7), ("-1", 0), ("drei", 3)])
def test_the_switch(monkeypatch, value, most):
    if value is not None:
        monkeypatch.setenv(CA.ENV, value)
    assert CA.most() == most
