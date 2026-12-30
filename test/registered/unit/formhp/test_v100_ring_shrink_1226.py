# SPDX-License-Identifier: Apache-2.0
"""The K/V ring gets smaller while a round is on the card (formhp_seats.SeatRuntime._ring_live), and the look at the table before its memory goes (SeatRing.named_above).

Seats that are given back take their part of the ring with them: a small kernel evicts the blocks above the new size and writes it down, an event stands behind it, the map thread waits and takes the memory away. A
resolve reads the size once, when it begins. A round that had begun put blocks above the new size after the kernel had been there, because the kernel ran on the planner's stream, which waits for the round's last READ
of the shared buffers only. The table then named places without memory: the next round that hits one ends with an MMU fault (Xid 13); once the places have memory again and somebody else's block lies there, it reads that
block's K / V, and nothing says so: the counts of FORMHP-ROUND-TALLY and FORMHP-PASS-TALLY are about the experts.

The word stands on the rounds' stream now. Whatever else might put a block there one day: the map thread looks at the tables behind the end fence, and where one still names a place above the smaller ring it takes nothing away.

The seat runtime, its map thread's job, the ring's arenas and the kernels are the server's own (the kernels' source on the processor, both forms of the look-up); the card is two streams that wait for nobody. Once the
memory is really taken away (mprotect), in a process of its own."""
from __future__ import annotations

import collections
import contextlib
import ctypes
import os
import signal
import subprocess
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_kvstream as ks  # noqa: E402
from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_kv_trim_notes_1226 import GONE, G, Memory, _bytes  # noqa: E402
from test_formhp_seats_dyn_1109 import FakeBoss, SyncExecutor, _alloc, _clean, _zp  # noqa: E402,F401

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

#: a round of eight rows of 248 cells asks for 512 places at the most: two seats hold 1 024 blocks, six 3 072
RB, ROWS, NQ, CAP, SEAT = 528, 60_000, 8, 248, 512


class Card:
    """Two streams: what is launched waits in its stream, an event stands behind it, and who waits for the event lets that stream get there. A round that has begun goes on beside whatever runs on the other one."""

    def __init__(self):
        self.todo, self.launched, self.done = collections.defaultdict(collections.deque), collections.Counter(), collections.Counter()
        self.now, self.begun, card = "planner", False, self

        class Event:
            def record(self, st=None):
                self.on = card.now if st is None else st.name
                self.at = card.launched[self.on]

            def synchronize(self):
                card.run(self.on, self.at)

        self.Event, self.Stream = Event, lambda: types.SimpleNamespace(name="map thread")

    @contextlib.contextmanager
    def stream(self, st):
        was, self.now = self.now, st.name
        try:
            yield
        finally:
            self.now = was

    def launch(self, fn, on=None):
        self.todo[on or self.now].append(fn)
        self.launched[on or self.now] += 1

    def run(self, on, upto=1 << 30):
        while self.todo[on] and self.done[on] < upto:
            self.todo[on].popleft()()
            self.done[on] += 1
            if on != "forward" and self.begun:
                self.run("forward", self.done["forward"] + 1)
            self.begun = self.begun and on != "forward"


class Server:
    """One attention layer's ring that follows the seats, six of them with memory, one request left."""

    def __init__(self, monkeypatch, many=True, real=False, overlap=True):
        monkeypatch.setenv("FLLIPER_FORMHP_KVS_MANY", "1" if many else "0")
        monkeypatch.setattr(ks, "_MANY_OFF", [None])
        self.g, self.card, self.memory, self.zp = torch.Generator().manual_seed(7), Card(), Memory(real), _zp(cap=6)
        self.host = [torch.randint(1, 251, (ROWS, RB), dtype=torch.uint8, generator=self.g) for _ in range(2)]
        rows = FS.ring_pages_for_seats(6, NQ, CAP) * 4
        arenas = [FS.PrefixArena(rows, RB, "cuda:0", chunk_rows=2 * SEAT * 4, driver=self.memory, as_tensor=_bytes, granule=G) for _ in range(2)]
        self.ls = ls = ks.LayerStream(*self.host, arenas[0].t, arenas[1].t, rows // 4)
        assert ls.sim and ks.many_on() == bool(many) and rows // 4 == 6 * SEAT
        ops = FS.Ops()
        ops.map_pair = ops.unmap_pair = lambda pair: 1 << 20
        self.ring = FS.SeatRing([ls], arenas, NQ, CAP, zero=lambda ptr, n: ctypes.memset(ptr, 0, n))
        ops.apply_ring, ops.ring_named = self.ring.apply, self.ring.named_above
        alloc = _alloc(size=40, hot=self.zp.a_cap)
        ops.alloc, ops.zp = alloc, self.zp
        monkeypatch.setattr(FS, "_cuda", lambda: self.card)
        sched = types.SimpleNamespace(forward_stream=types.SimpleNamespace(name="forward"), enable_overlap=overlap)
        ex = SyncExecutor()
        self.rt = rt = FS.SeatRuntime(self.zp, alloc, FS.SeatMapper(ops, lambda: ex, notify=lambda k: None), per_pair_mib={0: 700.0}, boss=FakeBoss(), fence=lambda: FS._stream_fence(sched))
        rt.ring, rt.sched, rt.engaged = self.ring, sched, True
        FS.install(rt)
        lib = ks.sim_lib()
        monkeypatch.setattr(ks, "sim_lib", lambda: types.SimpleNamespace(**{**{n: getattr(lib, n) for n in _USED}, "formhp_kvs_sim_set_live": self._word(lib.formhp_kvs_sim_set_live)}))

    def _word(self, kernel):
        """The word's kernel goes onto the current stream, in its two halves: the look through the blocks' table, then the places' own words and the size. A resolve on another stream can run between them."""
        ls = self.ls

        def launch(m, n):
            size, words = int(n) or ls.n_slots, (ls.slot_block, ls.slot_stamp, ls.slot_ref, ls.ctl)

            def blocks():
                kept = [t.clone() for t in words]
                assert kernel(m, n) == 0
                for t, k in zip(words, kept):
                    t.copy_(k)

            def places():
                for t, free in zip(words, (-1, -1, 0)):
                    t[size:] = free
                ls.ctl[ks.CTL_LIVE] = 0 if size >= ls.n_slots else size
                if int(ls.ctl[1]) >= size:
                    ls.ctl[1] = 0

            self.card.launch(blocks)
            self.card.launch(places)
            return 0
        return launch

    def round(self, first, n):
        """A decode round over ``n`` cells from row ``first`` on. Right when the reader finds every one of them where the table says, with the bytes of the host copy."""
        rows = torch.full((NQ, CAP), -1, dtype=torch.int32)
        rows.view(-1)[:n] = torch.arange(first, first + n, dtype=torch.int32)
        at = self.ls.resolve(rows).reshape(-1)[:n].long()
        assert bool((at >= 0).all()), "a cell without a place"
        got = [a[at] for a in (self.ls.arena_k, self.ls.arena_v)]
        assert not any(bool((a == GONE).all(-1).any()) for a in got), "a round has read places that have no memory any more"
        wrong = sum(int((a != h[first:first + n]).any(-1).sum()) for a, h in zip(got, self.host))
        assert not wrong, f"{wrong} cells are not the request's own"

    def six_sessions(self):
        for k in range(5):
            self.round(8000 * k, NQ * CAP)                   # five of the six that write; the ring holds what they read
        assert int((self.ls.page_table >= 2 * SEAT).sum()) > 1000

    def on_the_card(self, first, n):
        """A round that has begun: it goes by the size it finds before the word is written, whatever the word's kernel has done by then."""
        self.card.launch(lambda: self.round(first, n), "forward")
        self.card.begun = True

    def requests_end(self):
        """The planner gives the seats above two back, the map thread waits for the card, looks and takes their memory; the next tick reads what it did."""
        self.rt.note_request_end()
        self.rt.tick(1)
        self.rt.tick(1)

    def one_is_left(self):
        self.requests_end()
        assert self.ring.arenas[0].mapped_rows() < 6 * SEAT * 4 and self.memory.log and self.ls.live_slots == 2 * SEAT

    def all_there(self):
        return self.ring.arenas[0].mapped_rows() == 6 * SEAT * 4 and not self.memory.log and self.ls.live_slots == 6 * SEAT

    def six_again(self):
        self.rt.want(6)
        self.rt.tick(6)
        self.card.run("planner")
        self.card.run("forward")
        assert self.ring.arenas[0].mapped_rows() == 6 * SEAT * 4 and self.ls.live_slots == 6 * SEAT and int(self.ls.ctl[ks.CTL_LIVE]) == 0


_USED = ("formhp_kvs_sim_reset", "formhp_kvs_sim_request_drop", "formhp_kvs_sim_resolve", "formhp_kvs_sim_resolve_many", "formhp_kvs_sim_append", "formhp_kvs_sim_counters")
both_kernels = pytest.mark.parametrize("many", [True, False], ids=["many blocks", "one block"])
MINE = 48_000                                                # the cells of the request that goes on


@pytest.fixture(autouse=True)
def _fresh():
    yield
    ks._reset_for_tests()


@pytest.fixture
def planners_stream(monkeypatch):
    """Where the word stood before: on the stream the planner works on."""
    monkeypatch.setattr(FS.SeatRuntime, "_ring_live", lambda self, seats: self.ring.set_live(seats))


def astray(monkeypatch):
    """The same for the word of a shrink alone: every other one goes where the server puts it."""
    right, shrink, inside = FS.SeatRuntime._ring_live, FS.SeatRuntime._shrink_to, []

    def _shrink_to(self, *a, **k):
        inside.append(1)
        try:
            return shrink(self, *a, **k)
        finally:
            inside.pop()
    monkeypatch.setattr(FS.SeatRuntime, "_shrink_to", _shrink_to)
    monkeypatch.setattr(FS.SeatRuntime, "_ring_live", lambda self, seats: self.ring.set_live(seats) if inside else right(self, seats))


@pytest.fixture
def nobody_looks(monkeypatch):
    monkeypatch.setattr(FS.SeatRing, "named_above", lambda self, seats: 0)


def _seats_go_beside_a_round(s):
    s.six_sessions()
    s.on_the_card(MINE, 1600)
    s.one_is_left()
    assert not s.card.todo["forward"], "the memory went and nobody had waited for the round"


def _the_next_round(s):
    assert int(s.ls.page_table.max()) < 2 * SEAT, "the table names places above the ring's size"
    s.round(MINE, 1600)
    assert s.ls.consistent()


def _the_places_come_back(s):
    """Six write again: the places have memory, other requests' blocks go there. Then the first one's next round."""
    s.six_again()
    for k in range(6):
        s.round(8000 * k + 2000, NQ * CAP)
    s.round(MINE, 1600)
    assert s.ls.consistent()


@both_kernels
def test_a_round_that_had_begun_leaves_nothing_above_the_smaller_ring(monkeypatch, many):
    s = Server(monkeypatch, many)
    _seats_go_beside_a_round(s)
    _the_next_round(s)


@both_kernels
def test_places_that_come_back_and_belong_to_other_blocks_are_read_as_those(monkeypatch, many):
    s = Server(monkeypatch, many)
    _seats_go_beside_a_round(s)
    _the_places_come_back(s)


@both_kernels
def test_the_word_on_the_planners_stream_is_seen(monkeypatch, many, planners_stream, nobody_looks):
    """What the first case is worth: the round's blocks stay in the table above the ring's size, and the next round reads places without memory."""
    s = Server(monkeypatch, many)
    _seats_go_beside_a_round(s)
    with pytest.raises(AssertionError, match="the table names places above"):
        _the_next_round(s)
    with pytest.raises(AssertionError, match="places that have no memory"):
        s.round(MINE, 1600)


@both_kernels
def test_the_word_on_the_planners_stream_reads_other_requests_cells(monkeypatch, many, planners_stream, nobody_looks):
    """What the second case is worth: K / V of another request, and no error anywhere."""
    s = Server(monkeypatch, many)
    _seats_go_beside_a_round(s)
    with pytest.raises(AssertionError, match="cells are not the request's own"):
        _the_places_come_back(s)


def _a_block_stays_named(s):
    """A shrink whose word goes astray beside a round. The map thread has looked, the planner has not read what it found: the request's next round reads the blocks where they are."""
    s.six_sessions()
    s.on_the_card(MINE, 1600)
    s.rt.note_request_end()
    s.rt.tick(1)
    assert not s.card.todo["forward"] and not s.memory.log, "the memory went"
    s.round(MINE, 1600)


@both_kernels
def test_places_the_table_still_names_keep_their_memory(monkeypatch, many, caplog):
    """The word of a shrink beside a round once more, and the map thread looks. The seats stay, the blocks are evicted before anybody else gets their places, and when the next request ends the seats go."""
    astray(monkeypatch)
    s = Server(monkeypatch, many)
    before = (s.rt.mapped_pairs, s.rt.granted)
    _a_block_stays_named(s)
    named = int((s.ls.page_table >= 2 * SEAT).sum())
    with caplog.at_level("INFO", logger=FS.logger.name):
        s.rt.tick(1)
    assert named > 0 and s.all_there() and (s.rt.mapped_pairs, s.rt.granted) == before and not s.rt.alloc.zone_pend_ranges()
    said = [r for r in caplog.records if r.name == FS.logger.name and (r.levelname in ("ERROR", "WARNING") or "STRANDED" in r.getMessage())]
    assert len(said) == 1 and said[0].levelname == "ERROR" and f"RING-NAMED #1: the K/V tables still keep {named} block(s)" in said[0].getMessage()
    assert not s.rt._compact_hint and s.rt.inflight is None     # nobody is moved for it, and nothing is asked for again on its own
    s.card.run("forward")
    assert int(s.ls.page_table.max()) < 2 * SEAT and int(s.ls.ctl[ks.CTL_LIVE]) == 0 and s.ls.consistent()
    for k in range(6):
        s.round(8000 * k + 2000, NQ * CAP)                      # the places are the ring's again, and others get them
    s.round(MINE, 1600)
    s.one_is_left()
    _the_next_round(s)
    assert s.rt.stats["ring_named"] == 1 == s.rt.effect()["ring_named"]


@both_kernels
def test_a_shrink_that_a_live_state_stops_evicts_them_as_well(monkeypatch, many):
    """The same beside a state that holds one of the seats' ids. The map thread stops at the state and does not ask the tables; the blocks go all the same, before the places are given to others."""
    astray(monkeypatch)
    s = Server(monkeypatch, many)
    s.rt.alloc.alloc_hot(s.zp.a_floor + 1)                      # the last of them belongs to the first pair above the fixed range
    _a_block_stays_named(s)
    assert int((s.ls.page_table >= 2 * SEAT).sum()) > 0
    s.rt.tick(1)
    assert s.rt.stats["stranded"] == 1 and "ring_named" not in s.rt.stats and s.all_there()
    s.card.run("forward")
    assert int(s.ls.page_table.max()) < 2 * SEAT and int(s.ls.ctl[ks.CTL_LIVE]) == 0 and s.ls.consistent()
    for k in range(6):
        s.round(8000 * k + 2000, NQ * CAP)
    s.round(MINE, 1600)


def test_the_map_thread_looks_and_finds_nothing_behind_the_rounds_stream(monkeypatch):
    s = Server(monkeypatch)
    seen, look = [], s.ring.named_above
    s.rt.mapper.ops.ring_named = lambda seats: seen.append((FS.on_map_thread(), seats, look(seats), len(s.card.todo["forward"]))) or seen[-1][2]
    _seats_go_beside_a_round(s)
    assert seen == [(True, 2, 0, 0)] and s.rt.effect()["ring_named"] == 0      # once a shrink, not on the planner's thread, behind the round
    s.six_again()
    assert len(seen) == 1                                       # nothing to look for when the ring grows


def test_what_counts_as_named():
    """The first place above the smaller ring does, the last one of it does not; every layer's table is asked; without a ring there is nothing to ask."""
    def layer(*places):
        t = torch.full((64,), -1, dtype=torch.int32)
        t[: len(places)] = torch.tensor(places, dtype=torch.int32)
        return types.SimpleNamespace(n_slots=6 * SEAT, live_slots=6 * SEAT, page_table=t)
    ring = lambda *layers: FS.SeatRing(layers, [], NQ, CAP).named_above(2)  # noqa: E731
    assert ring(layer(0, 2 * SEAT - 1), layer()) == 0
    assert ring(layer(0, 2 * SEAT)) == 1 and ring(layer(5), layer(2 * SEAT, 7, 6 * SEAT - 1), layer(3000)) == 3
    assert ring() == 0
    ops = FS.StateCacheOps(_zp(cap=6))
    assert ops.ring_named(2) == 0 == FS.Ops().ring_named(2)
    ops.ring = types.SimpleNamespace(named_above=lambda seats: 10 + seats)
    assert ops.ring_named(2) == 12


@pytest.mark.parametrize("many, where, ends", [(m, *w) for m in "10" for w in (("rounds", 0), ("planner", -signal.SIGSEGV), ("looked", 0))])
def test_with_the_memory_really_gone(many, where, ends):
    """The first case in a process of its own, where a place without memory cannot be read: with the word on the rounds' stream it ends well, on the planner's as the card's work would have, and there once more well
    when somebody looks before the memory goes."""
    r = subprocess.run([sys.executable, os.path.abspath(__file__), many, where], capture_output=True, text=True, timeout=600, env=dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p)))
    assert r.returncode == ends and ("right" in r.stdout) == (ends == 0) and ("seats stay" if where == "looked" else "seats gone") in r.stdout, (r.returncode, r.stdout[-300:], r.stderr[-1500:])


def test_the_two_halves_are_the_kernel(monkeypatch):
    """The model of the word's kernel that the cases above run: nothing between its halves, and the tables are what the kernel makes of them in one go."""
    s = Server(monkeypatch)
    s.six_sessions()
    names, lib = ("page_table", "slot_block", "slot_stamp", "slot_ref", "ctl"), ks.sim_lib()
    before = {n: getattr(s.ls, n).clone() for n in names}
    s.ls.set_live_slots(2 * SEAT)
    s.card.run("planner")
    halves = {n: getattr(s.ls, n).clone() for n in names}
    for n, t in before.items():
        getattr(s.ls, n).copy_(t)
    monkeypatch.undo()
    assert ks.sim_lib() is not lib and s.ls.set_live_slots(2 * SEAT) == 2 * SEAT
    assert all(torch.equal(getattr(s.ls, n), t) for n, t in halves.items()) and not torch.equal(halves["page_table"], before["page_table"])


def test_which_stream_the_word_goes_onto(monkeypatch):
    """The rounds', at every change of the seats and in front of the end fence; without the overlap the rounds run on the current one; nothing to choose without a card."""
    s = Server(monkeypatch)
    seen = []
    monkeypatch.setattr(s.ring, "set_live", lambda seats: seen.append((s.card.now, seats)))
    s.requests_end()
    s.rt.want(4)
    s.rt.tick(4)
    s.rt._ring_pending = 6
    s.rt._apply_ring_pending()
    assert seen == [("forward", 2), ("forward", 4), ("forward", 6)]
    s.rt.sched.enable_overlap = False
    s.rt._ring_live(2)
    monkeypatch.setattr(FS, "_cuda", lambda: None)
    s.rt.sched.enable_overlap = True
    s.rt._ring_live(4)
    assert seen[3:] == [("planner", 2), ("planner", 4)]
    import inspect

    src = inspect.getsource(FS.SeatRuntime)
    assert src.count("self.ring.set_live(") == 1             # .. and there is no way past it
    shrink = inspect.getsource(FS.SeatRuntime._shrink_to)
    assert shrink.index("self._ring_live(") < shrink.index("self._fence()")


if __name__ == "__main__":
    with pytest.MonkeyPatch.context() as mp:
        if sys.argv[2] != "rounds":
            astray(mp)
        if sys.argv[2] == "planner":
            mp.setattr(FS.SeatRing, "named_above", lambda self, seats: 0)
        server = Server(mp, sys.argv[1] == "1", real=True)
        if sys.argv[2] == "looked":
            _a_block_stays_named(server)
            server.rt.tick(1)
            print("seats stay" if server.all_there() else "seats gone", flush=True)
            server.card.run("forward")
            server.round(MINE, 1600)
            server.one_is_left()
        else:
            _seats_go_beside_a_round(server)
            print("seats gone", flush=True)
        server.round(MINE, 1600)
        print("right", flush=True)
        os._exit(0)
