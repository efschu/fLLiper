# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3D: the store stays within its limit at every moment, also while a turn is written and when the server ends, in a folder of its own and in one pot with other models. The files have the sizes they have in the models they
are of; the way of the write thread through its start, its turns and its end, the store and those beside it are the real ones, only the rows and states are nobody's. (DeepSeek-V4.1's: test_deepseek_v41_disk_1228.) CPU only."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import gc
import mmap
import os
import shutil
import types
from array import array

import numpy as np
import pytest
import test_formhp_l3d_sections_1228 as SECTIONS

from flliper.srt import formhp_l3d as L3
from flliper.srt import formhp_l3d_pot as POT
from flliper.srt import formhp_pool_rebuild as RB
from flliper.srt.mem_cache import l3_final_drain as FD
from flliper.srt.mem_cache.storage.file import l3d_native as nat
from test_formhp_l3d_1221 import _no_tier_left_behind  # noqa: F401 -- (the fixture)
from test_formhp_l3d_sections_1228 import Clock, anchors_on_disk, nothing_is_broken, on_disk, tokens_of

P = 64
#: the two as they stand in the logs of their servers: 340 KiB a page and 27.1 MiB a state, 508 KiB and 56.4 MiB
SHAPES = {"Nano": L3.Geometry(P, 8, 272, 132, 32, 786432, [((16896, 3), "torch.bfloat16", 101376)]), "422B": L3.Geometry(P, 12, 272, 132, 40, 1310720, [((28160, 3), "torch.bfloat16", 168960)])}
MB = 10**6


class Tier(L3.L3D):
    """A server that has just started, as its write thread sees it: what it computes has the shape of its model, and nothing in it."""

    BUFFERS = {}

    def __init__(self, root, model, gb):
        super().__init__()
        self.nat, self.geo, self.file_path, self.model = nat, SHAPES[model], str(root), model
        self.batch_pages = 16
        if model not in self.BUFFERS:
            self.BUFFERS[model] = [np.frombuffer(mmap.mmap(-1, n), np.uint8) for n in (16 * self.geo.page_file, self.geo.state_file(P - 1))]
        self.w = types.SimpleNamespace(**{name: (None, int(some.ctypes.data)) for name, some in zip(("pages", "state"), self.BUFFERS[model])})
        self.store = L3.Store(self.file_path, self.geo, POT.limit() or int(gb * 1e9), 0, nat, name=model)
        wake, self.wake_w = self.wake_w, types.SimpleNamespace(wait=lambda timeout: self._l3wb_stop.set(), clear=lambda: None, set=lambda: None)
        self._write_loop({"model_path": f"/models/{model}", "weights_fp": model, "model_config_sha1": model, "l3d": self.geo.describe()})
        self._l3wb_stop.clear()
        self.wake_w, self.state = wake, self.done_q.popleft()[0]
        assert self.state == "ready"

    def _slots_to_host(self, _w, values, _n, _stream, _what):
        return values

    def _sid_ints(self, ids, _stream):
        return list(ids)

    def _gather_pages(self, _pages, _slots, _stream):
        pass

    def _gather_state(self, _job, _d, _j, tail, *_a):
        return self.geo.state_file(tail)


class Rig:
    """One folder with the models' stores in it, one model at a time. ``most``: the bytes that were there at once, at the most, looked at behind every write."""

    def __init__(self, mp, clock, parent):
        self.mp, self.clock, self.parent, self.l3, self.gb, self.texts, self.most = mp, clock, parent, None, 1.0, {}, 0
        write, gone, unused = nat.write_files, nat.unlink, nat.unlink_unused

        def wrote(*a, **k):
            got = write(*a, **k)
            self.most = max(self.most, self.bytes())
            return got

        def free():
            if self.l3 is None:                                           # (it starts: nobody asks it anything yet)
                return
            assert self.l3.store.lock.acquire(blocking=False), "whoever asks for the store's lock waits until the files are gone"
            self.l3.store.lock.release()

        mp.setattr(nat, "write_files", wrote)
        mp.setattr(nat, "unlink", lambda *a, **k: (free(), gone(*a, **k))[1])
        mp.setattr(nat, "unlink_unused", lambda *a, **k: (free(), unused(*a, **k))[1])

    def root(self, model):
        return self.parent / model

    def stop(self):
        if self.l3 is not None and self.l3.store.held is not None:
            self.l3.store.held.close()
        self.l3 = None

    def start(self, model):
        self.stop()
        RB.reset_for_tests()
        self.l3 = Tier(self.root(model), model, self.gb)
        return self.l3

    def bytes(self):
        return sum(e.stat().st_size for m in SHAPES for x in ("kv", "st", "locked") for e in (self.root(m) / x).rglob("*") if e.is_file())

    def files(self):
        return {(m, e.name): e.stat().st_mtime_ns for m in SHAPES if self.root(m).is_dir() for group in on_disk(self.root(m)) for e in group.values()}

    def queue(self, seed, n, states=2, after=60, text=None):
        """The server that runs has answered: so many tokens, with ``states`` states on the way. -> the text"""
        self.clock.now += after
        text = list(text or ()) + tokens_of(seed, n)
        depths = sorted({(k + 1) * len(text) // states for k in range(states)})
        self.l3.persist_q.append(L3.PersistJob(f"r{seed}", array("q", text), None, None, len(text), [(d, d) for d in depths], [], [], self.l3.gen))
        self.texts.setdefault(self.l3.model, []).append(text)
        return text

    def say(self, *a, **k):
        text = self.queue(*a, **k)
        self.l3._run_persist(self.l3.persist_q.popleft())
        if getattr(self.l3, "cuts", None):                                # (the write thread does, behind its turns)
            self.l3._say_cuts()
        self.sound()
        return text

    def sound(self):
        assert not self.l3.stats["persist_failed"] and not self.l3.stats["persist_void"]
        for m, texts in self.texts.items():
            nothing_is_broken(self.root(m), texts)

    def deep(self, model, text):
        return max(anchors_on_disk(self.root(model), text), default=0)

    def size(self, n, states=2, model=None):
        g = SHAPES[model or self.l3.model]
        return n // P * g.page_file + states * g.state_file(0)


@pytest.fixture
def rig(monkeypatch, tmp_path):
    monkeypatch.setattr(SECTIONS, "P", P)
    monkeypatch.setenv(L3.ENV_MIN_FREE_GIB, "0")
    monkeypatch.delenv(POT.ENV_GB, raising=False)
    clock = Clock(monkeypatch)
    monkeypatch.setattr(POT, "time", clock)
    (tmp_path / "l3").mkdir()
    r = Rig(monkeypatch, clock, tmp_path / "l3")
    yield r
    r.stop()
    RB.reset_for_tests()
    gc.collect()
    shutil.rmtree(tmp_path / "l3")                                         # (hundreds of MB each, and pytest keeps the folders of its last runs)


def _limit(rig, n, pot):
    """The stores may take ``n`` bytes: all together, or each for itself."""
    rig.gb = n / 1e9
    if pot:
        rig.mp.setenv(POT.ENV_GB, repr(n / 1e9))


both = pytest.mark.parametrize("model", SHAPES)
places = pytest.mark.parametrize("pot", [False, True], ids=["a folder of its own", "one pot"])


@both
@places
def test_the_limit_holds_while_a_turn_is_written(rig, model, pot):
    """RED before: a turn was written, and then room was made for it: until then the store was over its limit by whatever the turn had written."""
    other = next(m for m in SHAPES if m != model)
    _limit(rig, 3 * rig.size(2048, model="422B"), pot)
    limit = int(rig.gb * 1e9)
    if pot:
        rig.start(other)
        rig.say(90, 2048)
    rig.start(model)
    for seed, n in enumerate((1024, 2048, 1024, 4096, 2048, 6144)):
        was = rig.files()
        text = rig.say(seed, n, states=2 if n < 4096 else 3)
        now = rig.files()
        assert rig.most <= limit and rig.deep(model, text) == len(text), "the whole of it is there"
        gone = [w for x, w in was.items() if x not in now]
        assert not gone or max(gone) < min(w for x, w in was.items() if x in now), "nobody keeps an older file than one that went"
    assert rig.deep(model, rig.texts[model][0]) < 1024 and not rig.l3.stats["persist_cut"], "(and room had to be made)"
    if pot:
        assert not any(m == other for m, _name in now), "the oldest was the other model's"


@both
@places
def test_a_turn_that_fits_into_what_is_kept_free_waits_for_no_room(rig, model, pot):
    """The rows it writes stay on the card or in host RAM until they are written: so the room is there before it comes. MUTANT: room is only made where it is short."""
    size = rig.size(1024, model=model)
    _limit(rig, 8 * size, pot)
    rig.start(model)
    rig.mp.setattr(POT, "headroom", lambda _budget: 3 * size)
    evict, asked = rig.l3._evict, []
    rig.mp.setattr(rig.l3, "_evict", lambda *a: (asked.append((bool(a), rig.files())), evict(*a)))
    for seed in range(12):
        asked.clear()
        text = rig.say(seed, 1024)
        assert [first for first, _f in asked] == [False], "only behind it"
        assert rig.deep(model, text) == len(text)
    assert rig.most <= 8 * size and len(rig.files()) < 8 * (1024 // P + 2)


@both
@places
def test_the_beginning_of_a_conversation_does_not_go_to_make_room_for_its_end(rig, model, pot):
    """It is the oldest there is, and somebody goes on with it. MUTANT: it is young only when all of it is written."""
    _limit(rig, rig.size(9216, states=6, model=model), pot)
    rig.start(model)
    text = rig.say(1, 4096)
    others = [rig.say(seed, 1024, after=3600) for seed in (2, 3)]
    text = rig.say(4, 4096, after=3600, text=text)
    assert rig.deep(model, text) == len(text) and rig.most <= rig.gb * 1e9
    assert [rig.deep(model, t) == len(t) for t in others] == [False, True]


@both
def test_a_server_that_ends_with_a_full_pot_writes_the_beginning_of_what_it_has(rig, model, caplog, monkeypatch):
    """A very long prompt, and the server is ended at once. It has seconds, and here none to look for room in all the stores: what fits is written, from the first token on up to a state, and the next server goes on from there.
    Nothing goes for it. RED before: it wrote all of it, whatever the limit was."""
    monkeypatch.setattr(FD, "LOOK_SHARE", 0.0)
    other = next(m for m in SHAPES if m != model)
    _limit(rig, rig.size(2048, model=other) + rig.size(2048, model=model) + rig.size(5120, states=3, model=model), True)
    limit = int(rig.gb * 1e9)
    rig.start(other)
    rig.say(1, 2048)
    rig.start(model)
    rig.say(2, 2048)
    was = rig.files()
    text = rig.queue(3, 16384, states=8)
    rig.l3._l3wb_stop.set()
    got = FD.drain_backend(rig.l3, FD.time.monotonic() + 30)
    rig.sound()
    deep = rig.deep(model, text)
    assert got["stopped"] == "done" and got["pending"] == 0 and rig.most <= limit and set(was) <= set(rig.files())
    assert deep == anchors_on_disk(rig.root(model), text)[-1] == 4096 and anchors_on_disk(rig.root(model), text) == [2048, 4096]
    said = [r.getMessage() for r in caplog.records if "CUT" in r.getMessage()]
    assert len(said) == 1 and "the first 4096 of the 16384 tokens of this conversation are on the disk, %.2f GB behind them are not" % (rig.size(16384 - 4096, states=0, model=model) / 1e9) in said[0] and "no time to look for more room" in said[0]
    nxt = rig.start(model)
    hexes = L3.page_hexes(array("q", text), len(text) // P, P, None)
    keys = [L3.key64(h) for h in hexes]
    assert nxt.store.best_state(array("q", text), hexes, nxt.store.idx.run(keys), len(text), None)[0] == 4096
    text = rig.say(4, 64, text=text)                                         # (and whoever goes on with it has all of it written, with the oldest gone for it)
    assert rig.deep(model, text) == len(text) and rig.most <= limit and not any(m == other for m, _n in rig.files())


@both
def test_a_server_that_ends_takes_the_oldest_of_all_for_it_if_there_is_time(rig, model, caplog):
    """The same, and the seconds suffice: the oldest conversation of the pot goes, though it is another model's, and all of the last one is written. The limit holds at every moment. MUTANTS: nobody looks any more / whoever looks may take as long as he likes."""
    other = next(m for m in SHAPES if m != model)
    _limit(rig, rig.size(8192, states=4, model=other) + rig.size(2048, model=model) + rig.size(5120, states=3, model=model), True)
    rig.start(other)
    old = rig.say(1, 8192, states=4)
    rig.start(model)
    young = rig.say(2, 2048)
    text = rig.queue(3, 8192, states=4)
    rig.l3._l3wb_stop.set()
    got = FD.drain_backend(rig.l3, FD.time.monotonic() + 30)
    rig.sound()
    assert got["stopped"] == "done" and rig.most <= rig.gb * 1e9 and rig.deep(model, text) == len(text) and rig.deep(model, young) == 2048 and rig.deep(other, old) < 8192
    assert not [r for r in caplog.records if "CUT" in r.getMessage()]
    rig.l3.l3_ends(0.01)
    assert rig.l3._l3wb_stop.wait(5), "and then he leaves off"


@both
@pytest.mark.parametrize("where", ["look", "visit", "steps", "sections", "unlink"])
def test_the_end_comes_while_room_is_made_for_the_last_writes(rig, model, where):
    """Their seconds are over in the middle of it, wherever that is. An old conversation of the own store and the oldest part of another model's were to go: what has left the own index by then goes from the disk all the same, for what still fits is
    reckoned by the index. The limit holds behind every write. MUTANT: those files stay, and the pot is over its limit by them."""
    other = next(m for m in SHAPES if m != model)
    _limit(rig, rig.size(4096, states=4, model=other) + 3 * rig.size(2048, model=model) + 1, True)
    limit = int(rig.gb * 1e9)
    rig.start(model)
    rig.say(1, 2048)
    rig.start(other)
    rig.say(2, 4096, states=4)
    rig.start(model)
    rig.say(3, 2048)
    text, stop, unused = rig.queue(4, 8192, states=4), rig.l3._l3wb_stop, nat.unlink_unused

    def one_goes(paths, since, at=None):
        b, status = unused(paths[:1], since)
        stop.set()
        more, rest = unused(paths[1:], since, at)
        return b + more, status + rest

    if where == "unlink":
        rig.mp.setattr(nat, "unlink_unused", one_goes)
    else:
        of, name = {"look": (nat, "bytes_below"), "visit": (L3.Store, "take_stock"), "steps": (L3.Store, "_thin"), "sections": (L3.Store, "ages")}[where]
        real = getattr(of, name)
        rig.mp.setattr(of, name, lambda *a, **k: (stop.set(), real(*a, **k))[1])
    stop.set()
    was = rig.files()
    FD.drain_backend(rig.l3, FD.time.monotonic() + 30)
    rig.sound()
    mine = {x for x in was if x[0] == model} - set(rig.files())
    assert stop.is_set() and bool(mine) == (where == "unlink"), "(it came where it was to come)"
    assert rig.most <= limit and rig.l3.store.bytes_used() == sum(e.stat().st_size for group in on_disk(rig.root(model)) for e in group.values())
    assert rig.deep(model, text) >= 2048 and rig.deep(model, rig.texts[model][1]) == 2048


@both
@places
def test_the_last_writes_take_nobody_away_who_need_not_go(rig, model, pot):
    """Two conversations wait: the last one fits into what is left, and for the other one goes, the oldest. MUTANTS: behind each write room is made for the turns to come / with what has to go goes what is kept free as well."""
    size = rig.size(1024, states=1, model=model)
    _limit(rig, 8 * size + 1, pot)
    rig.start(model)
    texts = [rig.say(seed, 1024, states=1) for seed in range(7)]
    rig.mp.setattr(POT, "headroom", lambda _budget: 3 * size)
    last = [rig.queue(seed, 1024, states=1) for seed in (8, 9)]
    rig.l3._l3wb_stop.set()
    FD.drain_backend(rig.l3, FD.time.monotonic() + 30)
    rig.sound()
    assert rig.most <= 8 * size + 1 and [rig.deep(model, t) for t in texts + last] == [0] + 8 * [1024]


@both
def test_what_is_there_is_as_young_as_its_last_use_though_nothing_more_of_it_fits(rig, model):
    """And nobody may go for it. RED before: with less left than what is kept free for the turns to come nothing was done at all, and what is there of the conversation was the oldest by its files."""
    _limit(rig, 4 * rig.size(4096, model=model), False)
    rig.start(model)
    text, was = rig.say(1, 2048), rig.files()
    rig.l3.store.budget = rig.bytes() + 1
    rig.mp.setattr(rig.l3, "_evict", lambda *a: None)
    text = rig.say(2, 2048, after=7200, text=text)
    assert rig.files().keys() == was.keys() and rig.deep(model, text) == 2048 and {w // 10**9 for w in rig.files().values()} == {int(rig.clock.now)}


@both
def test_a_prompt_whose_pieces_wait_one_by_one_is_written_as_far_as_it_goes(rig, model, caplog, monkeypatch):
    """While it is computed each piece of it is a turn to the write thread, with one state. When the server ends the last one comes first: the deepest that fits brings all pages in front of it. The log says it once."""
    monkeypatch.setattr(FD, "LOOK_SHARE", 0.0)
    _limit(rig, rig.size(2048, model=model) + rig.size(6400, states=1, model=model), True)
    rig.start(model)
    rig.say(1, 2048)
    text = tokens_of(2, 16384)
    for d in range(2048, 16385, 2048):
        rig.l3.persist_q.append(L3.PersistJob("long", array("q", text[:d]), None, None, d, [(d, d)], [], [], rig.l3.gen))
    rig.texts[model].append(text)
    rig.l3._l3wb_stop.set()
    FD.drain_backend(rig.l3, FD.time.monotonic() + 30)
    rig.sound()
    said = [r.getMessage() for r in caplog.records if "CUT" in r.getMessage()]
    assert anchors_on_disk(rig.root(model), text) == [6144] and rig.most <= rig.gb * 1e9 and len(said) == 1 and "the first 6144 of the 16384 tokens" in said[0]


@both
def test_a_server_that_ends_makes_the_room_in_a_folder_of_its_own(rig, model):
    """Nobody else's files are looked for there, so it takes no time: all of it is written, and the oldest goes in front of it."""
    _limit(rig, rig.size(2048, model=model) + rig.size(9216, states=8, model=model), False)
    rig.start(model)
    texts = [rig.say(seed, 2048) for seed in (1, 2)]
    text = rig.queue(3, 8192, states=6)
    rig.l3._l3wb_stop.set()
    FD.drain_backend(rig.l3, FD.time.monotonic() + 30)
    rig.sound()
    assert rig.most <= rig.gb * 1e9 and rig.deep(model, text) == len(text) and not rig.l3.stats["persist_cut"]
    assert rig.deep(model, texts[0]) < 2048 == rig.deep(model, texts[1]), "the oldest"


@both
@places
def test_a_conversation_larger_than_the_limit_is_there_up_to_the_last_state_that_fits(rig, model, pot, caplog):
    """MUTANT: it takes what is kept free for the turns to come as well, and its last section goes right behind that."""
    _limit(rig, rig.size(3072, states=3, model=model), pot)
    rig.start(model)
    old = rig.say(1, 1024)
    text = rig.say(2, 8192, states=8)
    assert rig.most <= rig.gb * 1e9 and anchors_on_disk(rig.root(model), text) == [1024, 2048]
    assert rig.deep(model, old) == 0 and rig.l3.stats["persist_cut"] == 1 and rig.l3.stats["states_written"] == 4
    assert [r for r in caplog.records if "the first 2048 of the 8192 tokens" in r.getMessage() and "no time" not in r.getMessage()]


@both
def test_whoever_starts_next_makes_the_room_if_there_is_too_much(rig, model):
    """The pot holds more than it may (somebody has lowered the limit): the next server takes the oldest out of it before it has written a byte, though it is another model's."""
    other = next(m for m in SHAPES if m != model)
    _limit(rig, 10 * rig.size(2048, model="422B"), True)
    rig.start(other)
    texts = [rig.say(seed, 2048) for seed in range(3)]
    rig.stop()
    _limit(rig, rig.bytes() - 1, True)
    rig.start(model)
    assert not any(m == model for m, _n in rig.files()) and rig.bytes() <= rig.gb * 1e9
    assert rig.deep(other, texts[0]) < 2048 and [rig.deep(other, t) for t in texts[1:]] == [2048, 2048]
    _limit(rig, rig.bytes() + 10**5, True)
    was = rig.files()
    rig.start(model)
    assert rig.files() == was, "and as long as everything fits nothing goes"


def test_a_model_without_states_goes_on_from_the_end_of_any_page(rig, monkeypatch):
    """(Of 40 and a half pages two are kept free: a twentieth.)"""
    monkeypatch.setitem(SHAPES, "Nano", L3.Geometry(P, 8, 272, 132, 0, 0, []))
    page = SHAPES["Nano"].page_file
    _limit(rig, 40 * page + page // 2, False)
    rig.start("Nano")
    text = tokens_of(1, 100 * P)
    rig.l3.persist_q.append(L3.PersistJob("r", array("q", text), None, None, len(text), [], [], [], rig.l3.gen))
    rig.l3._run_persist(rig.l3.persist_q.popleft())
    names = {h[:16] for h in L3.page_hexes(array("q", text), 38, P, None)}
    assert set(on_disk(rig.root("Nano"))[0]) == names and rig.most <= rig.gb * 1e9 and not rig.l3.stats["persist_failed"]


def test_what_the_filesystem_has_to_keep_free_stays_free_while_a_turn_is_written(rig, monkeypatch):
    _limit(rig, 8 * rig.size(2048, model="Nano"), False)
    rig.start("Nano")
    old = rig.say(1, 2048)
    st, room = rig.l3.store, rig.bytes() + rig.size(1024)
    st.min_free = 5 * MB
    monkeypatch.setattr(L3.Store, "free", lambda self: room + st.min_free - rig.bytes())
    text = rig.say(2, 2048)
    assert rig.most <= room and rig.deep("Nano", text) == 2048 and rig.deep("Nano", old) < 2048


def test_the_store_says_how_much_is_free():
    st = types.SimpleNamespace(root="/", budget=100, min_free=0, coming=0)
    sv = os.statvfs("/")
    assert abs(L3.Store.free(st) - sv.f_bavail * sv.f_frsize) < 1 << 30
    st.root = "/nowhere/at/all"
    assert L3.Store.free(st) == 1 << 62
