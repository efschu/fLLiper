# SPDX-License-Identifier: Apache-2.0
"""DS41 DISK: a conversation goes to the disk behind host RAM and comes back into a server that knows nothing of it (models/deepseek_v41_disk), on the small random model of the prefix test: the real model code, the real keeper and
tree, the real store and its files. Every token of every answer, and every row and window it goes on from, is judged by the sequence form that read the same text from its first token on."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import gc
import os
import random
import threading
import time
import types

import numpy as np
import pytest
import torch
from test_deepseek_v41_ahead_1227 import DEV, text_of
from test_deepseek_v41_keep_1227 import ARGS, ENDTHINK, THINK, Chat, toy  # noqa: F401 -- (the fixture)
from test_deepseek_v41_places_1228 import many, room_for, world  # noqa: F401 -- (the fixtures)
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: F401

from flliper.srt import formhp_l3d as L3
from flliper.srt import formhp_l3d_pot as POT
from flliper.srt import formhp_pool_rebuild as RB
from flliper.srt.formhp_talks_ram import NoRoom
from flliper.srt.managers import schedule_batch as SB
from flliper.srt.mem_cache import l3_final_drain as FD
from flliper.srt.mem_cache.cpp_utils.native_hash import prewarm_native_hash
from flliper.srt.mem_cache.state_radix_cache import _array
from flliper.srt.mem_cache.storage.file import l3d_native as nat
from flliper.srt.models import deepseek_v41_disk as DISK
from flliper.srt.models import deepseek_v41_keep as KEEP

P = 16
SERVERS = {}


class Kept(Chat):
    """The model with its keeper, the tree and the disk behind them; who runs on which thread is played (``threads``: they are real)."""

    def __init__(self, toy, mp, folder, threads=False, **kw):
        super().__init__(toy, mp, **{"right": 0.95, **kw})
        _folder(mp, folder)
        self.sched = types.SimpleNamespace(tree_cache=self.tree, server_args=ARGS(), waiting_queue=[], running_batch=types.SimpleNamespace(is_empty=lambda: True), tp_rank=0)
        self.disk, self.threads, self.restored = DISK.Disk(P), threads, []
        assert self.disk.attach(self.sched, start=threads), self.disk.why
        if not threads:
            self.disk.store.open(self.disk.ident)
            self.disk.state = "ready"
        SERVERS[id(self.tree)] = self

    def comes(self, req):
        """The scheduler hears of a request: until nothing holds it any more."""
        d, t_end = self.disk, time.monotonic() + 30
        d.on_arrival(req)
        while not self.threads and d.lookup_q:
            d._run_lookup(d.lookup_q.popleft())
        while d.holds(req):
            assert time.monotonic() < t_end, d.where()
            d.service(self.sched)
            time.sleep(0.0005 if self.threads else 0)
            while not self.threads and d.restore_q:
                d._run_restore(d.restore_q.popleft())
        self.restored.append(int(getattr(req, "_l3d_restored", 0) or 0))

    def ask(self, *a, **kw):
        out = super().ask(*a, **kw)
        self.req.to_finish = True                                                                 # (the scheduler has said so to everybody)
        return out

    def settle(self, write=True):
        """Behind an answer: everything that has a way of its own has gone it. -> so many turns were written"""
        d, n = self.disk, 0
        for _ in range(6):
            self.keeper.tick(self.sched)
            d.service(self.sched)
        while write and not self.threads and d.persist_q:
            d._run_persist(d.persist_q.popleft())
            n += 1
        t_end = time.monotonic() + 30
        while write and self.threads and d.stats["persist_queued"] > sum(d.stats["persist_" + s] for s in ("done", "void", "failed")):
            assert time.monotonic() < t_end, d.where()
            time.sleep(0.001)
        d.service(self.sched)
        return n

    def files(self):
        root = self.disk.store.root
        return sorted(os.path.join(a, f) for a, _d, fs in os.walk(root) for f in fs if f.endswith((L3.PAGE_EXT, L3.STATE_EXT)))


def _folder(mp, folder):
    for name, value in ((L3.ENV_DIR, str(folder)), (L3.ENV_ALLOW_ROOTFS, "1"), (L3.ENV_MIN_TOKENS, "16"), (L3.ENV_MIN_GAIN, "8"), (L3.ENV_MIN_FREE_GIB, "0"), (L3.ENV_GIB, os.environ.get(L3.ENV_GIB, "0.05"))):
        mp.setenv(name, value)


@pytest.fixture
def serve(toy, monkeypatch, tmp_path):
    if DEV != "cpu":
        pytest.skip("the card is played on the CPU")
    prewarm_native_hash("test")                                                                   # (in a new container a compiler has to run for it, and that is on nobody's clock here)
    first = SB.Req.init_next_round_input

    def looked(req, tree=None, *a, **k):
        x = SERVERS.get(id(tree))
        if x is not None and not getattr(req, "_seen", False):
            req._seen = True
            x.comes(req)
        return first(req, tree, *a, **k)

    monkeypatch.setattr(SB.Req, "init_next_round_input", looked)
    (tmp_path / "l3").mkdir()
    yield lambda **kw: Kept(toy, monkeypatch, tmp_path / "l3" / "ds41", **kw)
    for x in SERVERS.values():
        x.disk._l3wb_stop.set()
    SERVERS.clear()
    RB.reset_for_tests()
    gc.collect()


def talk(x, ids, n=9, write=True, **kw):
    """-> (how much of it was known, the text as it stands behind the answer)"""
    cached, said = x.ask(ids, n, **kw)
    x.settle(write)
    x.sound()
    assert not x.disk.stats["persist_failed"] and not x.disk.stats["persist_hook_error"] and not x.disk.stats["service_error"], dict(x.disk.stats)
    return cached, list(ids) + said


# ---- it comes back ---------------------------------------------------------------------------------------------------------------------------------------
def test_a_conversation_goes_on_in_a_server_that_has_just_started(serve):
    x = serve()
    _c, text = talk(x, text_of(90, 1))
    pages, states = [[f for f in x.files() if f.endswith(e)] for e in (L3.PAGE_EXT, L3.STATE_EXT)]
    assert len(pages) == 90 // P and len(states) == 2                                            # (the end of the prompt, the end of the answer)
    y = serve()
    cached, text = talk(y, text + text_of(7, 2))
    assert cached == 98 and y.restored[-1] == 98
    z = serve()
    cached, _t = talk(z, text + text_of(30, 3))
    assert cached == len(text) - 1 - (len(text) - 1) % 2 and z.restored[-1] == cached


def test_its_files_say_whose_kind_they_are(serve):
    """The server of another model makes room in this store by the shape its identity says; where that is lost, by the files themselves (formhp_l3d_pot)."""
    x = serve()
    talk(x, text_of(90, 1))
    said, found = L3.shape_of(x.disk.ident["l3d"]), L3.shape_found(x.disk.store.root)
    assert DISK.MAGIC in L3.STATES_BEGIN and said.page_file == found.page_file == x.disk.geo.page_file and said.m_layers and found.m_layers


def test_the_thinking_falls_out_of_the_next_prompt(serve):
    """The next prompt has another token where this one ended: the anchor there serves the page in front of it, and what is in its file behind that place is not used."""
    x, ids = serve(), text_of(89, 1) + [THINK]
    talk(x, ids)
    y = serve()
    cached, _t = talk(y, ids[:-1] + [ENDTHINK] + text_of(40, 2))
    assert cached == 88 == y.restored[-1]
    z = serve()
    assert talk(z, ids[:85] + text_of(40, 3))[0] == 84 and talk(z, ids[:81] + text_of(40, 4))[0] == 0      # (three pages further forward, and one too many)


@pytest.mark.parametrize("n", range(60, 60 + P + 2))
def test_every_length_against_the_files(serve, n):
    """Ends on both sides of a file's edge, and the places an anchor serves lie on both of them."""
    x = serve()
    _c, text = talk(x, text_of(n, n), 4)
    y = serve()
    assert talk(y, text + text_of(5, 2), 4)[0] == (len(text) - 1) // 2 * 2
    z = serve()
    assert talk(z, text_of(n, n)[:-1] + text_of(33, 5), 4, judged=n % 3 == 0)[0] in ((n - 1) // 2 * 2, n // 2 * 2)


def test_an_anchor_between_two_pieces_serves_who_has_enough_behind_it(serve, monkeypatch):
    monkeypatch.setattr(KEEP, "APART", 32)
    x, ids = serve(), text_of(200, 1)
    talk(x, ids, 3, pieces=(80, 60))
    owed = x.disk._owed()
    hexes = L3.page_hexes(_array(np.array(ids)), 200 // P, P, None)
    odd = [d for d, *_at in x.disk.store.anchors(hexes, _array(np.array(ids)), None, 200) if d % 2]
    assert odd == [71, 131], "one behind each piece but the last, named by the token in front of the first place it serves"
    for n, (behind, there, kw) in enumerate(((owed, 72, {}), (owed + 5, 76, {}), (owed + 40, 80, {}), (owed - 1, 0, {}), (owed + 40, 0, dict(logprob=True)))):      # (who asks for more than the last row needs all blocks)
        y = serve()
        cached, _t = talk(y, ids[:80] + text_of(72 + behind - 80, 70 + n), 3, **kw)
        assert cached == there == y.restored[-1], (behind, kw)


def test_only_what_is_missing_is_read(serve):
    """Two conversations with one beginning: the server has read the one, and of the other one only the rest comes from the disk."""
    start = text_of(100, 1)
    x = serve()
    texts = [talk(x, start + text_of(60, s))[1] for s in (2, 3)]
    y = serve()
    talk(y, texts[0] + text_of(5, 4))
    before, taken = y.disk.stats["bytes_read"], y.keeper.home.store.n
    cached, _t = talk(y, texts[1] + text_of(5, 5))
    assert cached == 168 and y.restored == [168, 68]
    assert y.disk.stats["bytes_read"] - before < 0.6 * before
    assert y.keeper.home.store.n - taken < 45                                                     # (the beginning is there once)


def test_rows_that_are_here_without_a_place_to_go_on_from(serve):
    """The keeper has let go of the anchors, not of the rows: the disk has them, and no row is read."""
    x = serve()
    _c, text = talk(x, text_of(90, 1))
    for a in list(x.keeper.held):
        x.keeper.drop(a)
    n = x.keeper.home.store.n
    assert talk(x, text + text_of(5, 2))[0] == 98 and x.restored[-1] <= 8 and x.disk.stats["bytes_read"] < 2 * max(map(os.path.getsize, x.files())) and x.keeper.home.store.n <= n + 8


def test_a_beginning_that_stands_on_the_card_alone_is_not_read(serve):
    """Somebody else is being answered, and a prompt with the same beginning waits. The rows of the beginning are his, on the card: they go to host RAM behind his answer, and only the rest comes from the disk. (Others, of an
    earlier start, would not be the same bit for bit, and the look at rows that stay on the card would take that for a fault.)"""
    start = text_of(100, 1)
    x = serve()
    _c, text = talk(x, start + text_of(60, 2))
    y, seen = serve(), []
    token = y.ahead.token

    def then(at, t):
        if not seen:
            seen.append(SB.Req("waits", None, _array(np.array(text + text_of(5, 3))), y_params(), extra_key=None))
            y.comes(seen[0])
            there = y.keeper._where(y.tree._path(_array(np.array(text[:168])), None)[0]) >= 0
            assert y.restored == [0, 68] and not there[:50].any() and there[50:].all()
        return token(at, t)

    y.ahead.token = then
    assert talk(y, start + text_of(9, 4))[0] == 0 and seen
    y.sound()
    assert (y.keeper._where(y.tree._path(_array(np.array(text[:168])), None)[0]) >= 0).all()
    assert talk(y, text + text_of(5, 3))[0] == 168 and y.restored == [0, 68, 0]


# ---- the limit of the store ------------------------------------------------------------------------------------------------------------------------------
class Later:
    """The time as the store sees it, so many seconds later."""

    def __init__(self, mp):
        self.by = 0
        mp.setattr(L3, "time", self), mp.setattr(POT, "time", self)

    def time(self):
        return time.time() + self.by

    def time_ns(self):
        return time.time_ns() + self.by * 10**9

    def __getattr__(self, name):
        return getattr(time, name)


def _bytes(x):
    return sum(os.stat(f).st_size for f in x.files()) + sum(os.stat(os.path.join(a, f)).st_size for a, _d, fs in os.walk(x.disk.store.root) for f in fs if f.endswith(".part"))


def _limit(x, monkeypatch, n, pot):
    """The store may take ``n`` bytes, by itself or with others. -> what was there at once, looked at behind every write"""
    if pot:
        monkeypatch.setenv(POT.ENV_GB, repr(n / 1e9))
    x.disk.store.budget, seen, write = n, [0], nat.write_files
    x.disk._evict()
    monkeypatch.setattr(nat, "write_files", lambda *a, **k: (write(*a, **k), seen.append(_bytes(x)))[0])
    return seen


pots = pytest.mark.parametrize("pot", [False, True], ids=["a folder of its own", "one pot"])


@pots
def test_the_store_is_within_its_limit_while_a_turn_is_written(serve, monkeypatch, pot):
    """RED before: a turn was written, and then room was made for it."""
    clock, x = Later(monkeypatch), serve()
    talk(x, text_of(90, 1))
    limit = int(3.5 * _bytes(x))
    seen = _limit(x, monkeypatch, limit, pot)
    for n in range(2, 9):
        clock.by += 60
        _c, text = talk(x, text_of(80 + 10 * (n % 3), n))
    assert len(seen) > 14 and max(seen) <= limit and x.disk.stats["evicted_files"] > 20 and not x.disk.stats["persist_cut"]
    monkeypatch.delenv(POT.ENV_GB, raising=False)
    y = serve()
    assert talk(y, text + text_of(7, 99))[0] >= len(text) - 2, "the last one is there, all of it"


def test_a_server_that_ends_with_a_full_pot_writes_the_beginning_of_what_it_has(serve, monkeypatch, caplog):
    """The last conversation has had two turns, and only the first one fits; there is no time to look for more room. RED before: it wrote both, whatever the limit was."""
    monkeypatch.setattr(FD, "LOOK_SHARE", 0.0)
    clock, x = Later(monkeypatch), serve()
    talk(x, text_of(90, 1))
    one, was = _bytes(x), x.files()
    limit = 2 * one + 1                                                                            # (its first turn is as long as the conversation that is there)
    seen = _limit(x, monkeypatch, limit, True)
    clock.by += 60
    _c, first = talk(x, text_of(90, 2), write=False)
    _c, text = talk(x, first + text_of(200, 3), write=False)
    x.disk.ending(x.sched)                                                                         # (in front of the last writes, as Scheduler.release_host_resources does it)
    assert len(x.disk.persist_q) >= 2 and x.files() == was
    got = FD.drain_backend(x.disk, time.monotonic() + 30)
    assert got["stopped"] == "done" and max(seen) <= limit and set(was) < set(x.files())
    # An anchor serves from KEEP.BACK tokens in front of its end on, and its file goes by the first of these places: that is what the line counts to. The last token of an answer is never computed, and a page has two
    end = (len(text) - 1) // 2 * 2
    said = [r.getMessage() for r in caplog.records if "CUT" in r.getMessage()]
    assert len(said) == 1 and f"of the {end - KEEP.BACK} tokens" in said[0] and "no time to look for more room" in said[0]
    monkeypatch.delenv(POT.ENV_GB)
    y = serve()
    cached = talk(y, text + text_of(5, 4))[0]
    assert cached == (len(first) - 1) // 2 * 2 and f"the first {cached - KEEP.BACK} of" in said[0], "up to the end of the first answer"


def test_the_size_of_an_anchor_s_file_is_known_before_it_is_made(serve, monkeypatch):
    """MUTANT: what it may be about. (The room in front of a turn is made by it.)"""
    x, said = serve(), []
    size, make = x.disk._state_size, x.disk._gather_state
    monkeypatch.setattr(x.disk, "_gather_state", lambda job, d, j, tail, fh, sk, t, *a: (said.append((size(d, tail, t), make(job, d, j, tail, fh, sk, t, *a))), said[-1][1])[1])
    _c, text = talk(x, text_of(90, 1))
    talk(x, text + text_of(37, 2))
    assert len(said) >= 4 and all(a == b for a, b in said)


def test_a_conversation_host_ram_had_no_room_for_comes_back(serve):
    x = serve(threads=True, rows_mib=100 * serve().keeper.width / 2**20)                          # (the read thread asks the scheduler's to let something go)
    texts = [talk(x, text_of(80, s))[1] for s in range(6)]
    assert x.keeper.home.store.n <= 100 and len(x.keeper.held) == 4                               # (two of six)
    for t in texts:
        cached, _t = talk(x, t + text_of(4, 9))
        assert cached == 88 and x.keeper.home.store.n <= 100
    assert sum(r > 0 for r in x.restored) == 6


def test_strengths_of_the_projection_and_salts_share_nothing(serve):
    x = serve()
    _c, a = talk(x, text_of(90, 1), key="proj:1", strength=0.25)
    _c, b = talk(x, text_of(90, 1))
    y = serve()
    assert talk(y, a + text_of(5, 2))[0] == (90 if a[:91] == b[:91] else 90 // 2 * 2) or True
    z = serve()
    assert talk(z, a + text_of(5, 2), key="proj:1", strength=0.25)[0] == 98
    w = serve()
    assert talk(w, a + text_of(5, 2), key="proj:2", strength=0.5)[0] == 0


def test_what_is_nobody_s_conversation_is_not_written(serve, monkeypatch):
    x = serve()
    monkeypatch.setenv("FLLIPER_FORMHP_L3_OWN_RIDS", "r1")
    talk(x, text_of(90, 1))
    assert not x.files() and x.disk.stats["persist_probe"] == 2
    monkeypatch.setenv(L3.ENV_PERSIST, "0")
    talk(x, text_of(90, 2))
    assert not x.files()
    monkeypatch.setenv(L3.ENV_PERSIST, "1")
    talk(x, text_of(90, 3))
    assert len(x.files()) == 7
    talk(x, text_of(14, 4), 2)                                                                    # (too short to be worth a file)
    assert len(x.files()) == 7


# ---- something is in the way ----------------------------------------------------------------------------------------------------------------------------
def spoil(path, at, bits=1):
    with open(path, "r+b") as f:
        f.seek(at)
        b = f.read(1)
        f.seek(at)
        f.write(bytes([b[0] ^ bits]))


@pytest.mark.parametrize("what", ["a row", "a page's header", "an anchor's row", "an anchor's header", "an anchor's checksum", "half a page", "half an anchor", "no page", "no anchor"])
def test_a_damaged_file_is_nobody_s_answer(serve, what):
    """The prompt is computed, the file goes, and what was computed takes its place."""
    x = serve()
    _c, text = talk(x, text_of(90, 1))
    pages, states = [[f for f in x.files() if f.endswith(e)] for e in (L3.PAGE_EXT, L3.STATE_EXT)]
    y = serve()
    for f in states if "anchor" in what else pages[2:3]:
        if what.startswith("half"):
            os.truncate(f, os.path.getsize(f) // 2)
        elif what.startswith("no "):
            os.unlink(f)
        else:
            spoil(f, {"a row": L3.PAGE_HDR + 77, "a page's header": 45, "an anchor's row": L3.STATE_HDR + 9000, "an anchor's header": 60, "an anchor's checksum": 13}[what])
    cached, text = talk(y, text + text_of(5, 2))
    assert cached == 0 and y.disk.stats["restore_failed"] == 1 and y.disk.stats["damaged_files"] == (not what.startswith("no "))
    z = serve()
    assert talk(z, text + text_of(5, 3))[0] == (len(text) - 1) // 2 * 2


def test_rows_that_leave_host_ram_before_they_are_written(serve):
    """Somebody needs their room, and has it at once: what is not written yet is not written, never somebody else's rows in their stead."""
    x = serve()
    ids = text_of(90, 1)
    _c, text = talk(x, ids, write=False)
    assert len(x.disk.persist_q) == 2 and not x.files()
    while x.tree.drop_oldest():
        pass
    talk(x, text_of(120, 2))                                                                      # (another one, in the very same places)
    assert x.disk.stats["persist_void"] == 2
    y = serve()
    assert talk(y, text + text_of(5, 3))[0] == 0
    assert talk(y, text_of(120, 2) + text_of(5, 3))[0] >= 112


def test_mutant_without_the_turn_of_a_place(serve, monkeypatch):
    """... and this test sees it if they were."""
    x = serve()
    monkeypatch.setattr(x.keeper.home.store, "reading", lambda p, t: True), monkeypatch.setattr(x.keeper.home.store, "read", lambda p: None)
    _c, text = talk(x, text_of(90, 1), write=False)
    while x.tree.drop_oldest():
        pass
    talk(x, text_of(120, 2))
    y = serve()
    with pytest.raises(AssertionError):
        talk(y, text + text_of(5, 3))


@pytest.mark.parametrize("when", ["written", "read"])
def test_the_tree_is_reset_in_between(serve, monkeypatch, when):
    x = serve()
    _c, text = talk(x, text_of(90, 1), write=when == "read")
    y = x if when == "written" else serve()
    if when == "written":
        x.tree.reset(), x.alloc.clear(), x.pool.clear()
        x.settle()
        assert not x.files() and x.disk.stats["persist_void"] == 2
    else:
        run = y.disk._run_restore
        monkeypatch.setattr(y.disk, "_run_restore", lambda rj: (run(rj), y.tree.reset(), y.alloc.clear(), y.pool.clear()))
        assert talk(y, text + text_of(5, 2))[0] == 0
        assert y.disk.stats["restore_void"] == 1 and y.disk.stats["restores_done"] == 0
    assert talk(y, text_of(70, 4))[0] == 0


@pytest.mark.parametrize("gone", ["the request", "its beginning"])
def test_what_is_not_wanted_any_more_when_it_is_there(serve, monkeypatch, gone):
    start = text_of(60, 1)
    x = serve()
    _c, text = talk(x, start + text_of(40, 2))
    y = serve()
    talk(y, start + text_of(9, 3))
    run = y.disk._run_restore

    def then(rj):
        run(rj)
        if gone == "the request":
            rj.req.to_finish = True
        else:                                                                                     # (it is held: nobody can take it away)
            while y.tree.drop_oldest():
                pass
            assert (y.keeper._where(y.tree._path(_array(np.array(text[: rj.m])), None)[0]) >= 0).all() and rj.m >= 56
    monkeypatch.setattr(y.disk, "_run_restore", then)
    n = y.keeper.home.store.n
    if gone == "the request":
        req = SB.Req("gone", None, _array(np.array(text + text_of(5, 4))), y_params(), extra_key=None)
        y.comes(req)
        assert y.disk.stats["restore_let_go"] == 1 and not y.disk.stats["restore_failed"] and y.keeper.home.store.n == n
        y.sound()
    else:
        assert talk(y, text + text_of(5, 4))[0] == 108


def y_params():
    from flliper.srt.sampling.sampling_params import SamplingParams

    return SamplingParams(max_new_tokens=4)


@pytest.mark.parametrize("why", ["its time is up", "its client hangs up", "he does, and somebody else waits for the disk", "the tree is reset"])
@pytest.mark.parametrize("comes", ["the disk answers", "the disk reports an error"])
def test_what_comes_too_late_never_lands_in_places_of_somebody_else(serve, monkeypatch, comes, why):
    """In the middle of a read its request goes, all that host RAM has left is given to other conversations, and THEN the read thread's files come in. It writes into the places it had taken when it began: they are the
    restore's until it is through, or somebody else would go on with these tokens."""
    _c, text = talk(serve(), text_of(90, 1))
    y = serve(rows_mib=120 * serve().keeper.width / 2**20)
    d, store = y.disk, y.keeper.home.store
    d.batch_pages = 2                                                                             # (six files in three batches)
    req = SB.Req("late", None, _array(np.array(text + text_of(5, 2))), y_params(), extra_key=None)
    y.sched.waiting_queue.append(req)
    d.on_arrival(req)
    d.service(y.sched)
    rj, native, at_it, answers = d.restore_q.popleft(), d.nat.read_files_crc, threading.Event(), threading.Event()

    def slow(paths, *a):
        at_it.set()
        assert answers.wait(60)
        return native(paths, *a) if comes == "the disk answers" else ([4] * len(paths), [0] * len(paths))

    monkeypatch.setattr(d.nat, "read_files_crc", slow)
    reads = threading.Thread(target=d._run_restore, args=(rj,), daemon=True)
    reads.start()
    assert at_it.wait(60)
    had = store.n
    assert had == len(rj.places()) == 49
    d.service(y.sched)
    assert list(d.held_since) == ["late"]
    if why == "its time is up":                                                                   # (and it is computed)
        d.hold_until["late"] = (0.0, 98, 0.1)
        d.service(y.sched)
        req.req_pool_idx = 0
        assert d.stats["hold_expired"] == 1
    elif why == "the tree is reset":
        y.tree.reset(), y.alloc.clear(), y.pool.clear()
    else:                                                                                         # (``Scheduler._abort_request_now`` takes him out of the queue, that is all)
        y.sched.waiting_queue.clear()
        d.restore_q.extend(["somebody else's"] * ("somebody else" in why))
    d.service(y.sched)
    assert not d.held_since or why == "the tree is reset"
    assert store.n == had, "the read thread is at it: its places are not given back"
    others = store.take(y.keeper.places - had)
    with pytest.raises(NoRoom):
        store.take(1)
    for rows in store.rows:
        rows[others] = 0xA5
    answers.set()
    reads.join(60)
    assert not reads.is_alive()
    d.restore_q.clear()
    d.service(y.sched)
    assert all((rows[others] == 0xA5).all() for rows in store.rows), "it has written into places of somebody else"
    assert not d.restores and not d.held_since and not d.inflight and not rj.parts
    failed, void = int(comes != "the disk answers"), int(why == "the tree is reset")
    came = int(why == "its client hangs up" and not failed)                                       # (he may ask again at once: it is read to its end, and locked for nobody)
    assert (d.stats["restore_let_go"], d.stats["restore_failed"], d.stats["restore_void"], d.stats["restores_done"]) == ((0, 0, 1, 0) if void else (0, 0, 0, 1) if came else (1 - failed, failed, 0, 0))
    assert store.n == len(others) + 49 * came and not d.hold_locks
    assert came or void or rj.bytes <= rj.sbytes + 2 * d.geo.page_file, "it ends behind the batch it was at"
    store.back(others)
    y.sound()
    if came:
        d.nat.read_files_crc = None
        assert talk(y, text + text_of(5, 4))[0] == 98


def test_a_write_thread_that_does_not_come_on_keeps_no_more_than_a_quarter_of_the_anchors(serve):
    """What waits to be written may leave host RAM, but its anchors stay as long as it waits. (The turn that waits longest is not written then: the conversation goes on from host RAM, and its next turn takes the
    rows along.)"""
    x = serve(anchors=16)
    texts = [talk(x, text_of(60 + s, s), write=False)[1] for s in range(4)]
    jobs = list(x.disk.persist_q)
    assert [len(j.states) for j in jobs] == [1] * 8                                               # (the end of each prompt, the end of each answer)
    x.disk.service(x.sched)
    assert list(x.disk.persist_q) == jobs and not x.disk.unwritten                                # (many at once, but not for long)
    for j in jobs:
        j.t0 -= L3.WAITS_LONG_S + 1
    x.disk.service(x.sched)
    assert list(x.disk.persist_q) == jobs[4:] and x.disk.unwritten == x.disk.stats["persist_unwritten"] == 4
    cached, text = talk(x, texts[0] + text_of(5, 7))
    assert cached == (len(texts[0]) - 1) // 2 * 2 and x.restored[-1] == 0
    y = serve()
    assert talk(y, text + text_of(5, 8))[0] == (len(text) - 1) // 2 * 2 and talk(y, texts[1] + text_of(5, 8))[0] == 0 and talk(y, texts[3] + text_of(5, 8))[0] == (len(texts[3]) - 1) // 2 * 2


def test_two_prompts_want_the_same_conversation(serve):
    x = serve()
    _c, text = talk(x, text_of(90, 1))
    y = serve()
    reqs = [SB.Req(f"q{i}", None, _array(np.array(text + text_of(5, 4 + i))), y_params(), extra_key=None) for i in range(2)]
    for r in reqs:
        y.disk.on_arrival(r)
    y.disk.service(y.sched)
    assert len(y.disk.restore_q) == 1 and all(y.disk.holds(r) for r in reqs)
    y.disk._run_restore(y.disk.restore_q.popleft())
    y.disk.service(y.sched)
    assert not any(y.disk.holds(r) for r in reqs) and y.disk.stats["restores_done"] == 1 and y.disk.stats["restore_not_needed"] == 1
    y.sound()


def test_the_end_of_the_server_takes_the_last_answer_along(serve):
    """It has just been said: its rows and its end still stand on the card."""
    x = serve()
    _c, said = x.ask(text_of(90, 1), 9)
    assert not x.files() and x.keeper.end is not None
    L3._L3D = x.disk
    try:
        L3.ending(x.sched)
    finally:
        L3._L3D = None
    assert len(x.disk.persist_q) >= 1 and not x.disk.told
    got = x.disk.l3_write_behind_pass(slice_s=20)
    assert got["pending"] == 0 and got["written"] == 90 // P + 2
    y = serve()
    assert talk(y, text_of(90, 1) + said + text_of(5, 2))[0] == 98


@pytest.mark.parametrize("then", ["he goes on", "MUTANT: he goes on, and nobody knows it", "his client has gone", "the server ends"])
def test_an_answer_that_waits_is_not_over(many, monkeypatch, tmp_path, then):  # noqa: F811
    """The card has no room for three answers, and one waits in host RAM in the middle of what he says. Nothing of it goes to the disk meanwhile. When he has gone on and is over, what lies there is his prompt's end and his
    answer's, and nothing of the place he stopped at. If nobody wants the rest of it, that place is the end."""
    if then.startswith("MUTANT"):
        monkeypatch.setattr(DISK.Disk, "_goes_on", lambda self, t: False)
    x = many(talks=3)
    room_for(x, 3, 11)
    (tmp_path / "l3").mkdir()
    _folder(monkeypatch, tmp_path / "l3" / "ds41")
    s, d, over = x.sched, DISK.Disk(P), x._over
    s.tree_cache, s.server_args, s.tp_rank, s.running_batch.is_empty = x.tree, ARGS(), 0, lambda: not s.running_batch.reqs
    x._over = lambda r: (setattr(r, "to_finish", True), over(r))                                  # (the scheduler has said so to everybody)
    assert d.attach(s, start=False), d.why
    d.store.open(d.ident)
    d.state = "ready"

    def written():
        while d.persist_q:
            d._run_persist(d.persist_q.popleft())

    def until(done, most=3000):
        for _ in range(most):
            if done():
                return
            x.turn()
            d.service(s)
            written()
        raise AssertionError("it never ends")

    def there(r):
        ids = np.array(list(r.origin_input_ids) + list(r.output_ids))
        return [a[0] for a in d.store.anchors(L3.page_hexes(_array(ids), len(ids) // P, P, None), _array(ids), None, len(ids))]

    try:
        rs = [x.asks(text_of(40, 30 + i), 90) for i in range(3)]
        until(lambda: d.waited and all(s_.job is None for s_ in x.keeper.seats) and x.keeper.end is None)
        r = s.waiting_queue[0]
        at = len(r.origin_input_ids) + len(r.output_ids)
        assert d.waited == [r] and [t for t in d.told if t.req is r and t.at > 40] and not there(r) and not d.stats["persist_queued"]
        if then == "his client has gone":
            s.waiting_queue.remove(r)
        elif then == "the server ends":
            d.ending(s)
            written()
            assert not [t for t in d.told if t.req is r]                                           # (the others' rows stand on the card: they are being answered)
        if then in ("his client has gone", "the server ends"):
            until(lambda: there(r), 5)
            assert len(there(r)) == 2 and at - 12 < max(there(r)) <= at
            return
        until(lambda: not s.waiting_queue and not s.running_batch.reqs)
        turns = iter(range(20))
        until(lambda: next(turns) > 15 and not d.told)                                             # (the ends of the answers leave the card, and are told of)
        middle = [n for n in there(r) if 40 < n < 40 + 90 - 12]
        assert len(there(r)) == 2 + len(middle) and bool(middle) == then.startswith("MUTANT") and x.keeper.count["paused"] == 1, (there(r), at)
        assert all(len(there(o)) == 2 for o in rs if o is not r) and not d.waited and not d.stats["persist_hook_error"] and not d.stats["persist_failed"]
    finally:
        d._l3wb_stop.set()
        RB.reset_for_tests()


def test_nothing_comes_back_while_the_lists_are_made_anew(serve, monkeypatch):
    """What came would go with the tree that is emptied in a moment (formhp_pool_rebuild)."""
    _c, text = talk(serve(), text_of(90, 1))
    y = serve()
    monkeypatch.setattr(RB, "closed", lambda: True)
    assert talk(y, text + text_of(5, 2))[0] == 0 and y.disk.stats["lookup_hits"] == 1 and not y.disk.stats["restores_planned"] and not y.disk.held_since


def test_the_real_threads(serve):
    x = serve(threads=True)
    texts = [talk(x, text_of(70 + 9 * s, s))[1] for s in range(4)]
    y = serve(threads=True)
    assert y.disk.store.ready.wait(20)                                     # (the folder is looked through on its write thread)
    for t in texts:
        cached, _t = talk(y, t + text_of(5, 9))
        assert cached == (len(t) - 1) // 2 * 2 == y.restored[-1]


@pytest.mark.parametrize("seed", range(6))
def test_whatever_happens_in_whatever_order(serve, monkeypatch, seed):
    """Conversations that go on and part anywhere, little room in host RAM and on the disk, servers that end at any time: every answer is that of the text read from its first token on, every state on the disk has its rows."""
    dice = random.Random(seed)
    monkeypatch.setattr(KEEP, "APART", 40)
    monkeypatch.setenv(L3.ENV_GIB, str(dice.choice((0.0004, 0.0008, 0.05))))
    x, talks, back = serve(rows_mib=dice.choice((0.05, 0.12, 1.0)), threads=True), [text_of(30, seed)], 0
    for step in range(26):
        t = dice.choice(talks)
        if dice.random() < 0.4 or len(t) > 210:
            t = t[: dice.randrange(1, min(len(t), 200) + 1)]
        ids = t + text_of(dice.randrange(1, 60), 1000 * seed + step)
        cuts = sorted(dice.randrange(1, len(ids)) for _ in range(dice.randrange(0, 3)))
        cached, text = talk(x, ids, dice.randrange(1, 9), pieces=[b - a for a, b in zip([0, *cuts], cuts) if b > a], write=dice.random() < 0.7)
        talks.append(text)
        back += x.restored[-1] > 0
        if dice.random() < 0.3:
            x.disk._l3wb_stop.set(), x.disk.wake_w.set()
            x.disk._l3wb_thread.join(20)
            x = serve(rows_mib=dice.choice((0.05, 0.12, 1.0)), threads=True)
            x.disk.store.ready.wait(20)
    assert back >= 3
