# SPDX-License-Identifier: Apache-2.0
"""Three ranks of a decode group share their K/V out by token, a page is one token, and all three write a node's pages into one arena in host RAM.

Each copies the rows that lie on it. The first that was done used to say that all pages of the node were complete, and from then on they were read. What the others brought later was right all the same; where a rank had found no
room in the full arena it brought nothing, and its pages kept, under this text's names, what their slots had held before.

Real here: the arena (its file and its C code), the pools of the ranks, the controller's owner rule, and the group of pools between them. The copy itself is made by hand, a rank's row is a number of its own."""

import logging
import os
import shutil
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pdflip"))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_pdflip_direct_check_pools as C  # noqa: E402
from flliper.srt.managers.cache_controller import HiCacheController  # noqa: E402
from flliper.srt.mem_cache.memory_pool_host import HostPoolGroup  # noqa: E402
from flliper.srt.mem_cache.pool_host import arena_pool as AP  # noqa: E402
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")

PAGE, SLOTS, SHARES = 4 * C.CELL, 16, ((0, 6), (6, 11), (11, 16))                  # rows of 16: the first card has six, the others five each
OLD = 7


class Rank:
    def __init__(self, path, r, shares=SHARES):
        self.arena, self.r = ShmArena(path, PAGE, SLOTS), r
        self.pool = C.kv_pool(self.arena, 1)
        self.pool._own_extents = [(0, PAGE)]                                       # a page is one token's row, all layers of it
        group = object.__new__(HostPoolGroup)
        group.__dict__["anchor_entry"] = types.SimpleNamespace(host_pool=self.pool)
        ctx = None if shares is None else (16, *shares[r])
        self.ctl = types.SimpleNamespace(mem_pool_host=group, _dcp_owner_ctx=lambda: ctx)
        for name in ("_dcp_owned_device_rows", "_dcp_kv_transfer_pairs", "_dcp_kv_write_pairs"):
            setattr(self.ctl, name, types.MethodType(getattr(HiCacheController, name), self.ctl))

    def claim(self, names):
        self.rows = self.pool.alloc_write(names)
        return self.rows is not None

    def copy(self, device_rows, value):
        """As the pool does it: only the rows whose pages its claim did not find complete."""
        mine, _compact = self.ctl._dcp_kv_write_pairs(self.rows, torch.tensor(device_rows))
        for host in mine.tolist():
            if self.pool._pend_has([host - C.S])[0]:
                self.arena.slot_view(host - C.S, PAGE)[:] = bytes([value]) * PAGE
        return len(mine)

    def done(self):
        return self.pool.complete_write(self.rows)


def names(n, text="a"):
    return [f"{text}{i}" for i in range(n)]


def holds(arena, name):
    """What a reader gets: None = no page, else its byte."""
    (slot, state), = arena.find_slots([name])
    return None if state != 2 else bytes(arena.slot_view(slot, PAGE))[0]


@pytest.fixture
def ranks(tmp_path):
    return [Rank(str(tmp_path / "kv.bin"), r) for r in range(3)]


ROWS = [0, 1, 7, 12, 5, 9, 15, 10]                                                 # rows on the cards: of rank 0, 0, 1, 2, 0, 1, 2, 1
OWNER = [0, 0, 1, 2, 0, 1, 2, 1]


def full_of_old_pages(ranks):
    a = ranks[0]
    a.rows = a.pool.alloc_write(names(SLOTS, "old"))
    for s in range(SLOTS):
        a.arena.slot_view(s, PAGE)[:] = bytes([OLD]) * PAGE
    a.pool.complete_write(a.rows)
    a.pool.free(a.rows)


@pytest.mark.parametrize("order", [(0, 1, 2), (1, 2, 0), (2, 0, 1)])
def test_a_page_is_read_when_its_own_rank_has_written_it(ranks, order):
    """MUTANT: the first acknowledgement completes them all."""
    n = names(8)
    assert all(r.claim(n) for r in ranks) and [r.copy(ROWS, 100 + r.r) for r in ranks] == [3, 3, 2]
    for k, r in enumerate(order):
        ranks[r].done()
        there = set(order[: k + 1])
        assert [holds(ranks[0].arena, x) for x in n] == [100 + o if o in there else None for o in OWNER]


@pytest.mark.parametrize("why", ["arena_room", "pin_or_in_flight"])
def test_a_rank_that_did_not_write_leaves_no_foreign_page_behind(ranks, why):
    """The slots have held old pages. Rank 0 writes the node, the others put it off: they found no room in the full arena, or the node was pinned or under way there, and then they had not even asked for room.
    MUTANT: as above; then the old bytes stand under the new names."""
    full_of_old_pages(ranks)
    a, n = ranks[0], names(8)
    if why == "arena_room":
        assert all(r.pool.claim_needs_room(n) for r in ranks)
    a.arena.free_slots(list(range(8 if why == "arena_room" else SLOTS)), "room")   # (rank 0 made some for itself; or there was enough for everybody)
    assert a.claim(n) and a.copy(ROWS, 100) == 3
    a.done()
    assert [holds(a.arena, x) for x in n] == [100 if o == 0 else None for o in OWNER]
    # they still have the rows on their cards and come with the next sweep: the pages are taken already, they need no room
    assert all(not r.pool.claim_needs_room(n) for r in ranks[1:])
    for r in ranks[1:]:
        assert r.claim(n)
        r.copy(ROWS, 100 + r.r)
        r.done()
    assert [holds(a.arena, x) for x in n] == [100 + o for o in OWNER]


def test_a_rank_that_comes_late_still_writes(ranks):
    """The first one is through before the second has asked for the pages. MUTANT: it finds them complete and writes nothing."""
    n = names(8)
    assert ranks[0].claim(n)
    ranks[0].copy(ROWS, 100)
    ranks[0].done()
    for r in ranks[1:]:
        assert r.claim(n)
        r.copy(ROWS, 100 + r.r)
        r.done()
    assert [holds(ranks[0].arena, x) for x in n] == [100 + o for o in OWNER]


def test_a_page_whose_rank_never_comes_gives_its_place_back(ranks, monkeypatch):
    """Nobody holds it any more and no writer is open: then, and after the usual time, its slot is free. MUTANT: a rank without bytes for a page stays its open writer."""
    a, n = ranks[0], names(8)
    a.claim(n)
    a.copy(ROWS, 100)
    a.done()
    monkeypatch.setenv(AP.ENV_PARTIAL_REAP_S, "0.01")
    time.sleep(0.03)
    assert AP._reap_orphan_claims(a.arena) == []                                   # rank 0's tree still holds them
    a.pool.free(a.rows)
    time.sleep(0.03)
    assert len(AP._reap_orphan_claims(a.arena)) == 5
    assert [holds(a.arena, x) for x in n] == [100 if o == 0 else None for o in OWNER]
    assert a.arena.find_states(n) == [2 if o == 0 else 0 for o in OWNER]


def test_the_ranks_differing_is_said(ranks, caplog, monkeypatch):
    """Counted when pages have waited, and when they are given up; nothing where all of them write. MUTANTS: nobody looks; given up as soon as they are late."""
    now = [100.0]
    monkeypatch.setattr(AP._who_did_not_come, "__defaults__", (lambda: now[0],))
    a, b, c = ranks
    say = lambda word: [x.levelno for x in caplog.records if word in x.getMessage()]  # noqa: E731
    with caplog.at_level(logging.WARNING):
        for k, text in enumerate("ab"):                                            # everybody writes both nodes
            for r in ranks:
                r.claim(names(4, text))
                r.copy(ROWS[4 * k:][:4], 100 + r.r)
                r.done()
            now[0] += 5.0
        assert not say("HICACHE-")
        a.claim(names(2, "c")), a.copy([7, 12], 100), a.done()                     # only rank 0, and neither row is its own
        for step, said in ((0.5, 0), (5.0, 1), (60.0, 2)):
            now[0] += step
            a.claim(names(1, f"later{step}")), a.copy([0], 100), a.done()
            assert len(say("HICACHE-")) == said
    assert say("HICACHE-PAGES-WAIT pages=2 given_up=0") == say("HICACHE-PAGES-GIVEN-UP pages=2 waited=2") == [logging.WARNING]
    assert a.pool._ranks_differ == {"late": 2, "never": 2} and not a.pool._waits_for_its_rank


def test_a_load_of_an_unfinished_page_is_said(ranks, tmp_path, caplog, monkeypatch):
    """MUTANTS: nobody looks; a page that holds this rank's part is counted because another part is missing."""
    monkeypatch.setattr(AP, "_UNFINISHED", [0, 0])
    a, card = ranks[0], types.SimpleNamespace(k_buffer=[torch.zeros(32, 1)])

    def load(pool, rows, layer=0):
        pool._arena_load_guard(card, rows - C.S, torch.arange(len(rows)), layer, nrows=len(rows), nmiss=0, need_pinned=False)
        return list(AP._UNFINISHED)

    a.claim(names(8)), a.copy(ROWS, 100), a.done()                                 # five of the eight wait for their rank
    monkeypatch.setattr(AP._arena_file, "_writer_tag", 30)                         # (all three ranks are this process: the reader is a fourth)
    assert load(a.pool, a.rows, layer=1) == [0, 0]
    assert load(a.pool, a.rows) == [1, 5] and "HICACHE-LOAD-UNFINISHED n=1 pages=5" in caplog.text
    for r in ranks[1:]:
        r.claim(names(8)), r.copy(ROWS, 100 + r.r), r.done()
    assert load(a.pool, a.rows) == [1, 5]
    monkeypatch.setattr(AP._arena_file, "_writer_tag", None)
    lower = Rank(str(tmp_path / "stages.bin"), 0, shares=None)
    lower.pool._own_extents = [(0, PAGE // 2)]
    lower.claim(names(2)), lower.copy([0, 1], 100), lower.done()
    assert holds(lower.arena, "a0") is None and load(lower.pool, lower.rows) == [1, 5]      # its own layers are there


def test_a_group_that_shares_nothing_out_by_token_is_as_before(tmp_path):
    """One rank has every row, or each has its layers of every page."""
    r = Rank(str(tmp_path / "kv.bin"), 0, shares=None)
    r.claim(names(4))
    assert r.copy([0, 7, 12, 3], 100) == 4
    assert r.done() == 4 and not r.pool._by_token and not hasattr(r.pool, "_waits_for_its_rank")
    lower, upper = (Rank(str(tmp_path / "stages.bin"), 0, shares=None) for _ in range(2))
    lower.pool._own_extents, upper.pool._own_extents = [(0, PAGE // 2)], [(PAGE // 2, PAGE // 2)]
    for x in (lower, upper):
        assert x.claim(names(2))
    lower.copy([0, 1], 100)
    assert lower.done() == 0 and holds(lower.arena, "a0") is None and upper.done() == 2 and holds(lower.arena, "a0") == 100


@pytest.mark.parametrize("way", ["complete before, then cleared away", "freed while the write was under way"])
def test_what_was_said_of_a_slot_ends_with_its_page(ranks, way):
    """A slot's page goes, and it gets one of another text, whose rows lie on other cards. Only rank 0 writes that text. MUTANTS: pages that were found complete are noted as well, and nobody takes that back; the slot is noted without
    its generation, and whoever takes the pending page away has to think of it."""
    n, a = names(8), ranks[0]
    if way.startswith("complete"):
        for _ in range(2):                                                         # the second time all three find the pages complete: nobody has anything to finish
            for r in ranks:
                assert r.claim(n)
                r.copy(ROWS, 100 + r.r)
            for r in ranks:
                r.done()
                r.pool.free(r.rows)
        a.arena.free_slots([int(s) for s, _state in a.arena.find_slots(n)], "the test makes room")
        lay = ranks[1].rows
    else:
        assert a.claim(n) and a.copy(ROWS, 100) == 3
        lay = a.rows
        a.pool.free(lay)
    assert a.arena.find_states(n) == [0] * 8
    turned, owner, other = [7, 12, 0, 1, 9, 15, 5, 2], [1, 2, 0, 0, 1, 2, 0, 0], names(8, "b")
    a.arena.shrink(8) if a.arena.stats()["complete"] == 0 else None                # only the first eight slots are left: the new text gets the very same
    assert a.claim(other) and sorted(a.rows.tolist()) == sorted(lay.tolist())
    a.copy(turned, 100)
    a.done()
    assert [holds(a.arena, x) for x in other] == [100 if o == 0 else None for o in owner]


@pytest.mark.parametrize("way", ["abort_write", "free"])
def test_what_was_said_of_a_write_ends_with_it(ranks, way):
    """A rank gives up a write it had begun. Another rank has the pages open still, so they and their claim stay, and the first joins it again later, when other rows are its own. MUTANT: what it had said of them then still counts."""
    a, b, _c = ranks
    n, others = names(8), [9, 10, 0, 12, 7, 1, 13, 2]                              # rows of rank 1, 1, 0, 2, 1, 0, 2, 0
    assert a.claim(n) and b.claim(n) and b.pool.brings(b.rows[torch.tensor([2, 5, 7])]) is None   # its rows as ROWS has them; the copy fails
    getattr(b.pool, way)(b.rows)
    assert b.claim(n) and b.copy(others, 101) == 3
    b.done()
    assert [holds(a.arena, x) for x in n] == [101 if row in (9, 10, 7) else None for row in others]


def test_a_write_keeps_what_was_said_of_it(ranks):
    """The K/V stops being shared out while a write is under way. MUTANT: the next write, which has all rows, takes back what was said of this one."""
    r = ranks[1]
    r.claim(names(2)), r.copy([7, 0], 101)
    first = r.rows
    r.ctl._dcp_owner_ctx = lambda: None
    r.claim(names(2, "b")), r.copy([0, 1], 102)
    assert r.done() == 2 and r.pool.complete_write(first) == 1
    assert [holds(r.arena, x) for x in ("a0", "a1", "b0", "b1")] == [101, None, 102, 102]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
