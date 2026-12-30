# SPDX-License-Identifier: Apache-2.0
"""READ-PLACES (qwen-1229): the place a recurrent state is read into goes back when the reading thread is through with it, not when the request is.

A waiting request has its K/V and its state read from the disk by a storage thread. Is it aborted, or does the read run out of its time, the scheduler marks the read as ended -- a flag, no
join -- and gave the state's place back at once. The thread sees the flag between two batches of K/V. The state behind them it reads in one go, and that is most of the bytes:

* with every place of the arena taken the state is read into a row of the pool's own. Given back meanwhile, that row went to somebody else, and the thread wrote the aborted request's state
  over theirs: a conversation that goes on with a foreign state, and nobody says a word;
* with room in the arena a placeholder stands in the transfer until the thread has a place. Giving back a placeholder does nothing; the place the thread took a moment later was nobody's, and
  stayed taken until the server ended. A machine with sixteen such places loses one with every such abort.

A request that is asked for again while its first read runs has two of them for a while. The first was put on a list that a later round cleans up -- and the list knew nothing of the state's
place (it never came back), gave the K/V back when the read's time was up although the thread was still on its rows, and gave back the rows the thread had already returned itself: a row that
belongs to two. And the refusal of the first read named only the request, so it took the second read away.

A pool that lies on the K/V's rows (the QSA index) is read behind the K/V. When a read runs out of its time in the middle of the K/V, its thread reads nothing more for it: the pages that have
landed are without their index, and in the tree they would be used with the one their rows' last owner left. The same goes for a page whose index does not come: the disk does not answer, or the
file is gone between the probe and the read.

Real here: the tree with its component for the states, the registration, the probe, both storage threads, the end of a read, the abort, the release queues with their drain, the states' pool and
its arena in shared memory. The K/V's rows are numbers, and one given back twice is an error; the disk is a function that can be held at a point."""
from __future__ import annotations

import importlib.util
import logging
import os
import random
import shutil
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_arena_mamba_direct_1427 as mam  # noqa: E402
from flliper.srt.managers import cache_controller as CC  # noqa: E402
from flliper.srt.managers.cache_controller import PREFETCH_IO_WORKERS_ENV  # noqa: E402
from flliper.srt.mem_cache import unified_radix_cache as urc  # noqa: E402
from flliper.srt.mem_cache.hicache_storage import HiCacheFile, PoolName, PoolTransfer, PoolTransferResult, SidecarPoolSpec  # noqa: E402
from flliper.srt.mem_cache.hybrid_cache.hybrid_cache_controller import HybridCacheController, PrefetchOperation  # noqa: E402
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena  # noqa: E402
from flliper.srt.mem_cache.utils import get_hash_str  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc (real C arena)")

_spec = importlib.util.spec_from_file_location("_t_build_read_places", os.path.join(os.path.dirname(__file__), "_hybrid_tree_builder.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
U, B, M = urc.UnifiedRadixCache, urc.BASE_COMPONENT_TYPE, urc.ComponentType.MAMBA
PLACES, ROWS, LONG = 16, mam.S, 24              # places in the arena, rows of the pool's own, tokens of a text
HANG = 60.0                                     # a thread that does not come: the test has failed, it does not wait for ever


class Rows:
    """Places that are numbers: each is free or taken, and nobody can give one back that is not taken."""

    arena_read = False
    page_size = 1
    size_per_token = 0

    def __init__(self, n):
        self.size, self.free_, self.taken, self.state = n, list(range(n)), set(), {}

    def alloc(self, k):
        if len(self.free_) < k:
            return None
        out, self.free_ = self.free_[:k], self.free_[k:]
        self.taken.update(out)
        return torch.tensor(out, dtype=torch.int64)

    def free(self, rows):
        for r in (int(x) for x in rows.tolist()):
            assert r in self.taken, f"place {r} given back, and it was not taken"
            self.taken.remove(r)
            self.free_.append(r)
        return len(rows)

    def available_size(self):
        return len(self.free_)


class Disk(HiCacheFile):
    """The real batch interface over a disk that can be held at a point of the read."""

    def __init__(self, arena, pool):  # noqa: super().__init__ builds a store
        self.arena, self.registered_pools, self.points = arena, {PoolName.MAMBA: pool}, {}
        self.fails, self.short, self.seen, self.canonical_mamba_blob = set(), {}, [], types.SimpleNamespace(total_bytes=mam.TOTAL)
        self._evictor = types.SimpleNamespace(check_free_space=lambda *a, **k: None)
        self.slow, self.absent, self.no_index, self.busy, self.wrong = None, set(), set(), set(), []

    def hold(self, point):
        self.points[point] = (threading.Event(), threading.Event())

    def at(self, point):
        self.seen.append(point)
        if self.slow is not None:
            threading.Event().wait(self.slow.random() * 0.004)
        gate = self.points.get(point)
        if gate is not None:
            gate[0].set()
            assert gate[1].wait(HANG), f"nobody let the thread go on behind {point}"

    def arrived(self, point, n=1):
        assert self.points[point][0].wait(HANG), f"the thread never came to {point}"
        while self.seen.count(point) < n:
            threading.Event().wait(0.002)

    def go_on(self, point):
        self.points.pop(point)[1].set()

    def _log_key(self, pool, key):
        return f"{key}.mamba"

    def _get_suffixed_key(self, key):
        return f"{key}.sfx"

    def batch_exists_v2(self, keys, transfers=None, extra_info=None):
        self.at("probe")
        n = 0 if keys and keys[0] in self.absent else len(keys)
        return PoolTransferResult(n, {t.name: n for t in transfers or ()} if n else {}, keys_asked=len(keys))

    def arena_fill_from_disk(self, arena, stems, total, room_wait=True):
        """Into a fresh place of the arena, as from a file; None = no place is free."""
        self.at("fill")
        slot, status, gen = arena.claim_slots(stems, [total])[0]
        if status == 4 and self.slow is not None:       # (a place nobody holds makes room)
            arena.free_evicted([s for s, *_ in arena.evict_candidates(1)])
            slot, status, gen = arena.claim_slots(stems, [total])[0]
        if status:
            return [None]
        arena.slot_view(slot, total)[:] = bytes([value_of(stems[0])]) * total
        assert arena.complete_slots([slot], [gen], [(0, total)]) == [1]
        return [slot]

    def _read_page(self, pool_name, key, pool, row):
        """Into a row of the pool's own: the thread has the row, the bytes are on their way."""
        row = int(row)
        if pool_name == PoolName.QSA_INDEXER:
            if row not in pool.on.taken:
                self.wrong.append(f"the index of K/V row {row} is written, and the row is free")
            if key in self.no_index:
                return False
            write_row(pool, row, value_of(key))
            return True
        if row in self.busy:
            self.wrong.append(f"two threads write row {row}")
        self.busy.add(row)
        try:
            self.at("row")
            if key in self.fails:
                raise OSError("the disk does not answer")
            if row in free_rows(pool):
                self.wrong.append(f"row {row} is written and free")
            write_row(pool, row, value_of(key))
        finally:
            self.busy.discard(row)
        return True


def value_of(key):
    return 1 + sum(key.split(".")[0].encode()) % 200


def write_row(pool, row, value):
    if isinstance(pool, Rows):
        pool.state[int(row)] = value
    else:
        pool.temporal_buffer[:, int(row)] = value


def free_rows(pool):
    return sorted(pool.free_) if isinstance(pool, Rows) else sorted(pool.free_slots.tolist())


def read_row(pool, row):
    return pool.state.get(int(row)) if isinstance(pool, Rows) else float(pool.temporal_buffer[0, int(row)].reshape(-1)[0])


class World:
    """One rank with its disk. ``arena``: the states lie in an arena beside a few rows of the pool's own; without it the pool has rows only. ``index``: a pool on the K/V's rows."""

    def __init__(self, tmp_path, arena=True, index=False):
        self.cache, self.pool, self.kv = T._build(kv_size=512, max_context_len=256)
        self.arena = ShmArena(str(tmp_path / "states.bin"), mam.TOTAL, PLACES) if arena else None
        self.states = mam._pool(self.arena) if arena else Rows(ROWS)
        self.states.lock = threading.RLock()
        self.disk, self.kv_host = Disk(self.arena, self.states), Rows(4096)
        kv, st = (types.SimpleNamespace(name=n, host_pool=p, is_primary_index_anchor=a) for n, p, a in ((PoolName.KV, self.kv_host, True), (PoolName.MAMBA, self.states, False)))
        self.index, pools = None, [kv, st]
        if index:
            self.index = Rows(0)
            self.index.on, self.index.state = self.kv_host, {r: 250 for r in range(self.kv_host.size)}                  # (what the rows' last owners left)
            self.disk.registered_pools[PoolName.QSA_INDEXER] = self.index
            pools.append(types.SimpleNamespace(name=PoolName.QSA_INDEXER, host_pool=self.index, is_primary_index_anchor=False))
            self.cache.sidecar_pool_specs.append(SidecarPoolSpec(pool_name=PoolName.QSA_INDEXER, indices_from_pool=PoolName.KV))
        group = types.SimpleNamespace(entries=pools, anchor_entry=kv, entry_map={e.name: e for e in pools}, page_size=1, size=self.kv_host.size, size_per_token=0,
                                      alloc=self.kv_host.alloc, free=self.kv_host.free, available_size=self.kv_host.available_size, get_pool={PoolName.MAMBA: self.states}.get)
        cc = self.cc = object.__new__(HybridCacheController)
        cc.has_draft, cc.enable_storage, cc.storage_stop_event, cc.page_size, cc.prefetch_threshold = False, True, threading.Event(), 1, 1
        cc.prefetch_sync_groups, cc.tp_group, cc.pp_rank, cc.tp_rank, cc.host_role = [], None, 0, 0, "retention"
        cc.storage_backend, cc.mem_pool_host, cc.get_hash_str, cc.prefetch_tokens_occupied = self.disk, group, get_hash_str, 0
        cc.write_queue, cc.load_queue, cc.ack_write_queue, cc.ack_load_queue, cc.draft_cold_spans = [], [], [], [], {}
        cc.short_read_anchor_consumer, cc.page_get_func, cc.write_policy = True, self._read_kv, "write_through"
        c = self.cache
        c.cache_controller, c.enable_storage, c.write_through_threshold, c.load_back_threshold = cc, True, 1 << 30, 1 << 30
        c.prefetch_threshold, c.prefetch_stop_policy, c.prefetch_timeout_base, c.prefetch_timeout_per_page = 1, "timeout", 1e9, 0.0
        c.components[M]._mamba_pool_host, c.components[B]._full_kv_pool_host = self.states, self.kv_host
        cc._start_storage_threads()
        self.n, self.others = 0, []

    def _read_kv(self, operation, keys, rows, extra_info):
        n = min(len(keys), self.disk.short.get(operation.request_id, len(keys)))
        operation.increment(n // 2)
        self.disk.at("kv")
        operation.increment(n - n // 2)

    # -- what happens to a request
    def text(self):
        self.n += 1
        return list(range(10_000 * self.n, 10_000 * self.n + LONG))

    def ask(self, rid, tokens):
        self.cache.prefetch_from_storage(rid, self.cache.root_node, tokens)

    def read(self, rid, tokens=None):
        before = self.cache.ongoing_prefetch.get(rid)
        self.ask(rid, tokens or self.text())
        assert self.cache.ongoing_prefetch.get(rid) is not before, "the read was not taken"
        return self.cache.ongoing_prefetch[rid].operation

    def admit(self, rid):
        """The scheduler asks whether the read is over; if so the request takes its seat (what is held for it until then falls)."""
        over = self.cache.check_prefetch_progress(rid)
        if over:
            self.cache.pop_prefetch_loaded_tokens(rid)
        return over

    def abort(self, rid):
        self.cache.release_aborted_request(rid)

    def rounds(self, n=1):
        """What the scheduler does with the queues of the storage threads, round by round."""
        for _ in range(n):
            self.cache.drain_retired_prefetch()
            self.cache.drain_storage_control_queues()

    def quiet(self):
        """The threads have nothing more to do, and the scheduler has seen all they had to say."""
        self.idle()
        self.rounds(2)

    def idle(self):
        cc, waited = self.cc, threading.Event()
        for _ in range(int(HANG / 0.002)):
            if cc.prefetch_queue.empty() and cc.prefetch_buffer.empty() and cc._prefetch_current is None and not cc._prefetch_io_inflight:
                break
            waited.wait(0.002)
        else:
            raise AssertionError("the storage threads never came to rest")

    # -- somebody else's places
    def take_the_arena(self):
        """Every place of the arena holds the state of a conversation that is still there."""
        for i in range(PLACES):
            slot, status, gen = self.arena.claim_slots([f"other-{i}.mamba.sfx"], [mam.TOTAL])[0]
            assert status == 0 and self.arena.complete_slots([slot], [gen], [(0, mam.TOTAL)]) == [1] and self.arena.ref_slots([slot], 1) == 1

    def take_every_row(self):
        """Somebody else asks for places until there are none, and writes a state into each."""
        while (row := self.states.alloc(1)) is not None:
            self.others.append(int(row[0]))
            write_row(self.states, row[0], 250)
        return self.others

    def rows_of_others_are_theirs(self):
        return all(read_row(self.states, r) == 250 for r in self.others)

    def give_back_what_others_have(self):
        if self.others:
            self.states.free(torch.tensor(self.others, dtype=torch.int64))
        self.others = []

    # -- the count
    def rows_free(self):
        return free_rows(self.states)

    def nodes(self):
        out, stack = [], list(self.cache.root_node.children.values())
        while stack:
            out.append(stack.pop())
            stack.extend(out[-1].children.values())
        return out

    def states_in_the_tree(self):
        return [(n, int(n.component_data[M].host_value[0])) for n in self.nodes() if n.component_data[M].host_value is not None]

    def forget_a_state(self, node):
        """The tree lets go of one state (somewhere it needs the place)."""
        data, lru = node.component_data[M], self.cache.host_lru_lists[M]
        if lru.in_list(node):
            lru.remove_node(node)
        self.states.free(data.host_value)
        data.host_value = None

    def each_place_once(self):
        """Nobody reads any more: every place is free, or the tree's, and that once."""
        c, tree = self.cache, [p for _, p in self.states_in_the_tree()]
        assert not c.ongoing_prefetch and not c._retired_prefetch and self.cc.prefetch_tokens_occupied == 0
        assert sorted(self.rows_free() + [p for p in tree if p < ROWS]) == list(range(ROWS)), "a row of the states' pool is lost, or has two owners"
        if self.arena is not None:
            assert self.held_places() == [tree.count(ROWS + i) for i in range(PLACES)], "a place of the arena is held by nobody, or let go under its owner"
        kv = [int(r) for n in self.nodes() if n.component_data[B].host_value is not None for r in n.component_data[B].host_value.tolist()]
        assert sorted(self.kv_host.free_ + kv) == list(range(self.kv_host.size)), "a K/V row is lost, or has two owners"
        assert not getattr(c, "_989_release_conflicts", 0), "a K/V row was queued twice"
        assert all(n.component_data[B].host_lock_ref == 0 for n in self.nodes()), "a read that is over still locks a node"
        assert not self.disk.wrong, self.disk.wrong
        self.each_page_with_its_own_index()

    def each_page_with_its_own_index(self):
        if self.index is not None:
            pages = [(key, row) for n in self.nodes() for key, row in zip(n.hash_value, n.component_data[B].host_value.tolist())]
            foreign = [row for key, row in pages if self.index.state[row] != value_of(key)]
            assert not foreign, f"{len(foreign)} of {len(pages)} pages in the tree have an index that is not theirs"

    def held_places(self):
        """How often each place of the arena is held."""
        return self.arena.slot_refs(list(range(PLACES)))

    def end(self):
        self.disk.points, points = {}, self.disk.points
        for _, go in points.values():
            go.set()
        self.cc._stop_storage_threads()


@pytest.fixture(params=["arena", "rows"])
def either(request, tmp_path):
    w = World(tmp_path, arena=request.param == "arena")
    yield w
    w.end()


@pytest.fixture
def w(tmp_path):
    world = World(tmp_path)
    yield world
    world.end()


def test_a_read_that_ends_well_leaves_its_state_in_the_tree(either):
    w = either
    text = w.text()
    w.read("well", text)
    w.quiet()
    assert w.cache.check_prefetch_progress("well") is True
    w.rounds(2)
    (node,) = w.cache.root_node.children.values()
    place = node.component_data[M].host_value
    assert len(node.key) == LONG and place is not None, "the state of a read that ended well is not there"
    if w.arena is not None:
        assert w.held_places().count(1) == 1 and w.held_places()[int(place[0]) - ROWS] == 1 and w.rows_free() == list(range(ROWS))
    else:
        assert sorted(w.rows_free() + [int(place[0])]) == list(range(ROWS)) and read_row(w.states, place[0]) == value_of(node.hash_value[-1])
    assert len(w.kv_host.taken) == LONG


def test_an_abort_while_the_state_is_written_leaves_the_place_to_the_writer(either):
    """The place goes to nobody else before the thread is through, and comes back when it is."""
    w = either
    if w.arena is not None:
        w.take_the_arena()                              # -> a row of the pool's own
    w.disk.hold("row")
    w.read("gone")
    w.disk.arrived("row")
    w.abort("gone")
    w.rounds(3)
    theirs, landed = list(w.take_every_row()), len(w.kv_host.taken)
    w.disk.go_on("row")
    w.quiet()
    assert w.rows_of_others_are_theirs(), "the aborted request's state was written over somebody else's"
    assert landed == LONG, "the K/V went back while a pool on its rows could still be written"
    assert len(theirs) == ROWS - 1, "the place was given away while the thread was writing into it"
    w.give_back_what_others_have()
    assert w.rows_free() == list(range(ROWS)), "the place of the aborted read did not come back"
    assert not w.kv_host.taken and w.cc.prefetch_tokens_occupied == 0


@pytest.mark.parametrize("end", ["aborted", "out of time"])
@pytest.mark.parametrize("room", [True, False], ids=["room", "full"])
def test_a_place_the_thread_takes_behind_the_end_comes_back(w, room, end):
    """The thread has looked for the state and is about to take a place for it: one of the arena or, with every place there taken, a row of the pool's own. The request goes; what the thread
    takes behind that is given back, however often it happens."""
    if not room:
        w.take_the_arena()
    for i in range(PLACES + 2):
        rid = f"gone-{i}"
        if end == "out of time":
            w.disk.short[rid] = LONG - 4                # (a K/V that is whole is waited for; one that ended short is not, once its time is up)
        w.disk.hold("fill")
        w.read(rid)
        w.disk.arrived("fill")
        if end == "aborted":
            w.abort(rid)
        else:
            w.cache.prefetch_timeout_base = -1.0
            assert w.cache.check_prefetch_progress(rid) is True
            w.cache.prefetch_timeout_base = 1e9
        w.rounds(2)
        w.disk.go_on("fill")
        w.quiet()
        assert w.held_places() == [0 if room else 1] * PLACES and w.rows_free() == list(range(ROWS)), f"after {i + 1} reads that ended early a place is held by nobody"
        w.arena.free_evicted([slot for slot, *_ in w.arena.evict_candidates(1)])        # (the next state needs a place: one nobody holds makes room)
    assert end == "out of time" or not w.kv_host.taken


def test_an_abort_before_the_state_reads_none(either):
    """Aborted while the K/V is still coming: the thread fetches no state for it, so no other conversation's state has to go for one nobody waits for."""
    w = either
    w.disk.hold("kv")
    w.read("gone")
    w.disk.arrived("kv")
    w.abort("gone")
    w.disk.go_on("kv")
    w.quiet()
    assert w.disk.seen == ["probe", "kv"], "a state was read for a request that is gone"
    assert w.rows_free() == list(range(ROWS)) and not w.kv_host.taken
    if w.arena is not None:
        assert w.held_places() == [0] * PLACES


def test_a_read_that_runs_out_of_its_time_leaves_the_place_to_the_writer(either):
    """The K/V ended short, the thread reads the state at the last page that has one, and the time is up: the request goes on, the place does not."""
    w = either
    if w.arena is not None:
        w.take_the_arena()
    w.disk.short["late"] = LONG - 4
    w.disk.hold("row")
    w.read("late")
    w.disk.arrived("row")
    assert w.cache.check_prefetch_progress("late") is False, "(the time is not up)"
    w.cache.prefetch_timeout_base = -1.0
    assert w.cache.check_prefetch_progress("late") is True
    w.rounds(3)
    theirs = list(w.take_every_row())
    w.disk.go_on("row")
    w.quiet()
    assert w.rows_of_others_are_theirs(), "the state that came too late was written over somebody else's"
    assert len(theirs) == ROWS - 1, "the place was given away while the thread was writing into it"
    w.give_back_what_others_have()
    assert w.rows_free() == list(range(ROWS)), "the place of the late read did not come back"
    assert all(n.component_data[M].host_value is None for n in w.cache.root_node.children.values()), "a state that came too late stands in the tree"


def test_threads_that_are_stopped_give_back_what_was_left_to_them(tmp_path, monkeypatch):
    """One thread, busy with another read, and the storage is taken away: the read behind it is never taken up, and its place comes back all the same."""
    monkeypatch.setenv(PREFETCH_IO_WORKERS_ENV, "1")
    w = World(tmp_path, arena=False)
    w.disk.hold("kv")
    w.read("busy")
    w.disk.arrived("kv")
    w.read("gone")
    while w.cc.prefetch_buffer.empty():
        threading.Event().wait(0.002)
    w.abort("gone")
    w.cc.storage_stop_event.set()                       # (as the stop does first: the thread takes up nothing behind it)
    w.disk.go_on("kv")
    w.cc._stop_storage_threads()
    w.abort("busy")
    w.rounds(2)
    assert w.rows_free() == list(range(ROWS))


@pytest.mark.parametrize("how", ["refused", "failed"])
def test_each_way_a_read_can_end_gives_back_what_was_left_to_the_thread(how, tmp_path):
    """The probe finds nothing, or the disk does not answer: aborted before, the place comes back once."""
    w = World(tmp_path, arena=False)
    point = {"refused": "probe", "failed": "row"}[how]
    w.disk.hold(point)
    text = w.text()
    keys = get_hash_str(text, None, page_size=1)
    (w.disk.absent if how == "refused" else w.disk.fails).update(keys)
    w.read("gone", text)
    w.disk.arrived(point)
    w.abort("gone")
    w.rounds(2)
    assert len(w.rows_free()) == ROWS - 1
    w.disk.go_on(point)
    w.quiet()
    assert w.rows_free() == list(range(ROWS)) and not w.kv_host.taken
    w.end()


def test_what_a_thread_finds_behind_a_read_that_was_left_counts_for_nobody():
    """The ranks vote on what the read has found. Who left the places goes on without them: a rank whose thread comes in late must not say it has the state."""
    def operation():
        return PrefetchOperation("r", torch.arange(4), list(range(4)), pool_transfers=[PoolTransfer(name=PoolName.MAMBA, host_indices=torch.tensor([7]))])

    left, kept = operation(), operation()
    assert left.leave_places(left.pool_transfers, left.host_indices[:2]) is True
    places, rows = left.places_through({PoolName.MAMBA: [True]})
    assert places == left.pool_transfers and rows.tolist() == [0, 1] and left.pool_storage_result.extra_pool_hit_pages == {} and left.pool_transfers_done
    assert kept.places_through({PoolName.MAMBA: [True]}) == ([], None) and kept.pool_storage_result.extra_pool_hit_pages == {PoolName.MAMBA: 1}
    assert kept.leave_places(kept.pool_transfers) is False, "a thread that is through gives nothing back any more"
    assert PrefetchOperation("r", torch.arange(4), list(range(4))).leave_places([], torch.arange(2)) is False, "a read of K/V alone has no place anybody writes behind it"


# -- a request that is asked for again while its first read runs
def test_the_first_read_gives_its_place_back_when_a_second_takes_over(either):
    """The list of reads that were taken over knew nothing of the places of the states: every request asked for again kept one for ever."""
    w = either
    if w.arena is not None:
        w.take_the_arena()
    text = w.text()
    w.disk.hold("row")
    w.read("again", text)
    w.disk.arrived("row")
    w.read("again", text)
    w.disk.arrived("row", 2)
    w.rounds(3)
    theirs = list(w.take_every_row())
    w.disk.go_on("row")
    w.quiet()
    assert w.rows_of_others_are_theirs() and not w.disk.wrong, "a state nobody waits for was written over somebody else's"
    assert len(theirs) == ROWS - 2, "the first read's place was given away while the thread was writing into it"
    assert w.admit("again") is True
    w.give_back_what_others_have()
    w.rounds(2)
    if w.arena is not None:
        w.arena.ref_slots(list(range(PLACES)), -1)      # (the others go)
    assert len(w.states_in_the_tree()) == 1, "the second read's state is not there"
    w.each_place_once()


@pytest.mark.parametrize("index", [True, False], ids=["with an index", "without"])
def test_a_time_that_ends_in_the_middle_of_the_kv_leaves_no_page_without_its_index(index, tmp_path):
    """The read ends with half the K/V there and nobody reads the index of that half any more. The text comes again and ends well: what is already in the tree stays, the state is filed behind
    it, and the whole prompt is served from it. A model without such a pool keeps the half that has landed."""
    w = World(tmp_path, index=index)
    text = w.text()
    w.disk.hold("kv")
    w.read("late", text)
    w.disk.arrived("kv")
    w.cache.prefetch_timeout_base = -1.0
    assert w.admit("late") is True
    w.cache.prefetch_timeout_base = 1e9
    half = sum(len(n.key) for n in w.nodes())
    w.disk.go_on("kv")
    w.quiet()
    assert half == (0 if index else LONG // 2)
    w.each_page_with_its_own_index()
    w.read("later", text)
    w.quiet()
    assert w.admit("later") is True
    w.rounds(2)
    assert sum(len(n.key) for n in w.nodes()) == LONG and len(w.states_in_the_tree()) == 1
    w.each_place_once()
    w.end()


@pytest.mark.parametrize("how", ["one page's index is gone", "the disk does not answer"])
def test_a_page_whose_index_does_not_come_has_not_landed(how, tmp_path):
    w = World(tmp_path, arena=False, index=True)
    text = w.text()
    keys = get_hash_str(text, None, page_size=1)
    gone = how.startswith("one")
    (w.disk.no_index if gone else w.disk.fails).add(keys[10 if gone else -1])
    w.read("short", text)
    w.quiet()
    assert w.admit("short") is True
    w.rounds(2)
    assert sum(len(n.key) for n in w.nodes()) == (10 if gone else 0)
    w.each_place_once()
    w.disk.no_index, w.disk.fails = set(), set()
    w.read("whole", text)
    w.quiet()
    assert w.admit("whole") is True
    w.rounds(2)
    assert sum(len(n.key) for n in w.nodes()) == LONG and len(w.states_in_the_tree()) == 1
    w.each_place_once()
    w.end()


@pytest.mark.parametrize("end", ["aborted", "out of time"])
def test_the_thread_takes_pages_back_while_the_scheduler_ends_the_read(end, tmp_path):
    """The scheduler has looked how much there is; before it asks about the places the thread finds that the index does not come, and takes the pages back. They go back once."""
    w = World(tmp_path, arena=False, index=True)
    w.cc.short_read_anchor_consumer = False             # (several ranks: a short read does not look for a state of its own)
    text = w.text()
    w.disk.no_index.add(get_hash_str(text, None, page_size=1)[0])
    point = "row" if end == "aborted" else "kv"
    w.disk.hold(point)
    w.read("r", text)
    w.disk.arrived(point)
    real, saw = w.cc.terminate_prefetch, []

    def end_it(operation):
        saw.append(real(operation))
        w.disk.go_on(point)
        w.idle()
        return saw[0]

    w.cc.terminate_prefetch = end_it
    if end == "aborted":
        w.abort("r")
    else:
        w.cache.prefetch_timeout_base = -1.0
        assert w.admit("r") is True
    assert saw[0][0] == (LONG if end == "aborted" else LONG // 2)
    w.rounds(2)
    w.each_place_once()
    assert not w.kv_host.taken
    w.end()


def test_an_error_behind_a_read_that_was_through_takes_nothing_back(tmp_path, monkeypatch):
    """All of it is there, the request has its seat, and only then something fails in the thread: what the tree has stays the tree's."""
    w = World(tmp_path, arena=False, index=True)
    real, behind, go_on = CC._probe_hold.release, threading.Event(), threading.Event()

    def release(operation, *a, **k):
        if k.get("reason") == "read-end":
            behind.set()
            assert go_on.wait(HANG)
            raise OSError("something else")
        return real(operation, *a, **k)

    monkeypatch.setattr(CC._probe_hold, "release", release)
    w.read("well")
    assert behind.wait(HANG)
    assert w.admit("well") is True
    go_on.set()
    w.quiet()
    assert sum(len(n.key) for n in w.nodes()) == LONG
    w.each_place_once()
    w.end()


def test_a_read_that_was_taken_over_keeps_its_rows_beyond_its_time(either):
    """No deadline makes a row free that is still written on: a pool may lie on the K/V's rows, and it is written behind them."""
    w = either
    if w.arena is not None:
        w.take_the_arena()
    text = w.text()
    w.disk.hold("row")
    w.read("again", text)
    w.disk.arrived("row")
    w.read("again", text)
    w.cache.prefetch_timeout_base = -1.0
    w.rounds(3)
    held = len(w.kv_host.taken)
    w.cache.prefetch_timeout_base = 1e9
    w.disk.go_on("row")
    w.quiet()
    assert held == 2 * LONG, "the time of the read was up, and its rows were given away under the thread"
    w.abort("again")
    w.rounds(2)
    if w.arena is not None:
        w.arena.ref_slots(list(range(PLACES)), -1)
    w.each_place_once()


def test_what_the_first_read_had_not_counted_goes_back_once(w):
    """Taken over in the middle of the K/V: the thread returns what the read has not counted, the reap what it has -- not all of it once more."""
    text = w.text()
    w.disk.hold("kv")
    w.read("again", text)
    w.disk.arrived("kv")
    w.read("again", text)
    w.disk.go_on("kv")
    w.quiet()
    w.abort("again")
    w.rounds(2)
    w.each_place_once()


def test_the_refusal_of_the_first_read_leaves_the_second_alone(either):
    """The first is refused because it was ended before the probe asked for it. The request is still waiting -- for the second."""
    w = either
    text = w.text()
    w.disk.hold("probe")
    w.read("again", text)
    w.disk.arrived("probe")
    w.read("again", text), w.read("again", text)        # (the one in the middle is refused; the first had been asked for already)
    w.disk.hold("fill"), w.disk.hold("row")
    w.disk.go_on("probe")
    w.disk.arrived("fill" if w.arena is not None else "row")
    w.rounds(3)
    assert "again" in w.cache.ongoing_prefetch, "the refusal of a read that was taken over took the request's own away"
    w.disk.go_on("fill"), w.disk.go_on("row")
    w.quiet()
    assert w.admit("again") is True
    w.rounds(2)
    assert len(w.states_in_the_tree()) == 1, "the request's own read did not count"
    w.each_place_once()


def test_storage_that_is_taken_away_loses_no_row(tmp_path, monkeypatch):
    """One thread, busy with a read that is taken over meanwhile. Behind it wait the one that took over and one that is aborted, and nobody takes them up: the threads are stopped, and the
    list of reads that were taken over is cleared on the spot. What each had goes back once, the K/V as well."""
    monkeypatch.setenv(PREFETCH_IO_WORKERS_ENV, "1")
    w = World(tmp_path, arena=False)
    text = w.text()
    w.disk.hold("kv")
    w.read("busy", text)
    w.disk.arrived("kv")
    w.read("busy", text), w.read("gone")
    while w.cc.prefetch_buffer.qsize() < 2:
        threading.Event().wait(0.002)
    w.abort("gone")
    w.cc.storage_stop_event.set()
    w.disk.go_on("kv")
    w.cc._stop_storage_threads()
    w.cache._release_retired_prefetch_local()
    w.abort("busy")
    w.rounds(2)
    w.each_place_once()


@pytest.mark.parametrize("seed", range(8))
def test_whatever_happens_to_the_reads_each_place_is_free_once(seed, tmp_path):
    """New reads, the same request again, twice in a row, aborted, out of its time, short, refused, with a disk that does not answer -- mixed, against four threads that take their time."""
    rng, w = random.Random(seed), World(tmp_path, arena=seed % 2 == 0, index=seed % 4 > 1)
    w.disk.slow, texts, what = random.Random(seed + 100), {}, []
    try:
        for step in range(220):
            waiting = list(w.cache.ongoing_prefetch)
            do = rng.choice(("new", "new", "again", "twice", "abort", "late", "look", "look", "forget"))
            if do == "new" and len(waiting) < 6:
                rid, text = f"r{step}", w.text()
                keys, kind = get_hash_str(text, None, page_size=1), rng.random()
                if kind < 0.2:
                    w.disk.short[rid] = rng.randrange(1, LONG)
                elif kind < 0.3:
                    w.disk.absent.add(keys[0])
                elif kind < 0.4:
                    w.disk.fails.update(keys)
                elif kind < 0.5:
                    w.disk.no_index.add(rng.choice(keys))
                texts[rid] = text
                w.ask(rid, text)
            elif do in ("again", "twice") and waiting:
                rid = rng.choice(waiting)
                for _ in range(1 + (do == "twice")):
                    w.ask(rid, texts[rid])
            elif do == "abort" and waiting:
                w.abort(rng.choice(waiting))
            elif do in ("late", "look") and waiting:
                w.cache.prefetch_timeout_base = -1.0 if do == "late" else 1e9
                w.admit(rng.choice(waiting))
                w.cache.prefetch_timeout_base = 1e9
            elif do == "forget" and w.states_in_the_tree():
                w.forget_a_state(rng.choice(w.states_in_the_tree())[0])
            what.append(do)
            if rng.random() < 0.6:
                w.rounds()
            assert len(set(w.rows_free())) == len(w.rows_free()) and not w.disk.wrong, (what[-6:], w.disk.wrong)
        for rid in list(w.cache.ongoing_prefetch):
            w.abort(rid)
        w.quiet()
        w.rounds(len(w.cache._retired_prefetch) + 2)
        w.each_place_once()
    finally:
        w.disk.slow = None
        w.end()


def test_the_log_says_that_a_read_ended_early_and_who_gave_its_place_back(w, caplog):
    def said():
        return [r.getMessage() for r in caplog.records if r.getMessage().startswith("READ-PLACES")]

    caplog.set_level(logging.INFO)
    w.disk.hold("fill")
    w.read("one")
    w.disk.arrived("fill")
    w.abort("one")
    (line,) = said()
    assert "rid=one: its read was aborted" in line and "stay with the storage thread" in line and "(n=1)" in line
    w.disk.go_on("fill")
    w.quiet()
    assert len(said()) == 2 and "rid=one: 1 place(s)" in said()[1] and "given back by the storage thread hicache-prefetch-io" in said()[1]
    caplog.clear()
    text = w.text()
    w.read("two", text)
    w.quiet()
    w.read("two", text)
    w.quiet()
    assert w.admit("two") is True
    (line,) = said()                                    # (the first was through, the second ended as it should: one line, not three)
    assert "rid=two: its read was asked for again" in line and "go back now" in line and "(n=2)" in line
    w.rounds(2)
    w.each_place_once()
