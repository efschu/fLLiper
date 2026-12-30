# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3D POT, a store of the file backend (HiCacheFile): when a conversation was last used stands in the times of its files, a time for each section, and what goes, goes by it -- whole sections, the deepest first, what nobody has used
for the longest time before everything else, in this store and in those beside it, whoever makes the room.

The store is the real one (HiCacheFile, its evictor, its journal, the launcher's look at the folder); beside it lie stores of formhp_l3d as their own tests make them. The clock is the test's. CPU only."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import gc
import hashlib
import os
import random
import threading
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_l3d as L3
from flliper.srt import formhp_l3d_pot as POT
from flliper.srt import formhp_pool_rebuild as RB
from flliper.srt.mem_cache import hicache_storage as HS
from flliper.srt.mem_cache import l3_anchor_policy as policy
from flliper.srt.mem_cache import l3_final_drain, l3_key_rule
from flliper.srt.mem_cache.canonical_page_store import CanonicalExtentWindow, CanonicalPageSpec, window_for_layers
from flliper.srt.mem_cache.storage.file import by_age, l3_index, l3d_native, lru_file_evictor, store_journal
from flliper.srt.mem_cache.storage.file.pageio import load as pageio
from flliper.srt.pdflip import launcher
from test_formhp_l3d_1221 import _no_tier_left_behind  # noqa: F401 -- (the fixture)
from test_formhp_l3d_pot_1228 import Rig
from test_formhp_l3d_sections_1228 import DAY, HOUR, Clock, anchors_on_disk

#: (whole blocks of 4 KiB each: a file of 128 bytes is 128 bytes long, and 4096 on one disk and 512 on another by what the store counts, which is what it occupies)
WINDOW = window_for_layers(CanonicalPageSpec(num_attn_layers=2, kv_bytes_per_token_per_attn_layer=2048), [0, 1], [0, 1])
KV, INDEX, STATE = WINDOW.spec.page_bytes, 4096, 40960
SFX = "_Model_0123456789abcdef_R6"
P = 64
#: (the fixture takes it away: the tests run the evictor themselves)
KICK = lru_file_evictor.LRUFileEvictor._kick_bg_evictor_locked


def chain(name, n, behind=()):
    """The hashes of ``n`` pages more behind ``behind``: a page's hangs on all in front of it."""
    out = list(behind)
    for i in range(n):
        out.append(hashlib.sha256(f"{out[-1] if out else ''}/{name}/{i}".encode()).hexdigest())
    return out


class Files:
    """The server whose conversations lie in ``root``, once started; a conversation is (its pages' hashes, behind how many of them there is a state)."""

    def __init__(self, mp, clock, root, model="Model", digest="0123456789abcdef", **config):
        self.mp, self.clock, self.root, self.be, self.said = mp, clock, root, None, []
        self.model, self.digest, self.sfx, self.config = model, digest, f"_{model}_{digest}_R6", config
        self.again = self.makes_room                                       # (where the evictor's own thread runs: a moment)
        root.mkdir(parents=True)
        (root / "L3_IDENTITY.json").write_text('{"model_path": "/models/files"}')

    def start(self, cap=10**9, **env):
        self.stop()
        self.clock.now += 1                                               # (no two starts in one second: a journal says by its second which start wrote it)
        with pytest.MonkeyPatch.context() as mp:
            for k, v in {"FLLIPER_HICACHE_FILE_BACKEND_STORAGE_DIR": str(self.root), **env}.items():
                mp.setenv(k, v)
            self.mp.setattr(policy, "BOOK", policy.AnchorBook())          # (another process)
            launcher.l3_persist_attach(self.said.append, str(self.root), False)
            self.be = HS.HiCacheFile(HS.HiCacheStorageConfig(
                tp_rank=0, tp_size=1, pp_rank=0, pp_size=1, attn_cp_rank=0, attn_cp_size=1, is_mla_model=False, enable_storage_metrics=False, is_page_first_layout=False, model_name=self.model, **self.config,
                model_identity_hash=l3_key_rule.named(self.digest), canonical_kv_page=WINDOW, canonical_qsa_page=CanonicalExtentWindow(INDEX, ((0, INDEX),), label="qsa"),
                canonical_mamba_blob=CanonicalExtentWindow(STATE, ((0, STATE),), label="mamba"), extra_config={"max_size": str(cap), "max_size_scope": "shared", "min_free_space": "0"}))
        self.ev = self.be._evictor
        return self

    def stop(self):
        if self.be is not None:
            self.ev.leave_off(for_good=True)
            self.ev._journal.sync()
            if self.be._l3_held is not None:
                self.be._l3_held.close()
        self.be = None

    # ---- a turn
    def put(self, stem, n):
        path = self.be._new_path(stem)
        if os.path.exists(path):
            return
        self.be._ensure_shard_dir(path)
        until = time.monotonic() + 30
        while not self.ev.reserve(stem, n, key=stem):                     # (the refusal asks for room, and the write-behind comes again with its next pass)
            assert time.monotonic() < until, "refused for good"
            self.again()
        with open(path, "wb") as f:
            f.write(b"\x11" * n)
        os.utime(path, ns=(self.clock.time_ns(),) * 2)
        self.ev.commit(stem)

    def path(self, talk):
        hashes, states = talk
        ends = sorted({*states, len(hashes)})
        return [(b * P, hashes[a:b]) for a, b in zip([0, *ends], ends)]

    def say(self, talk, after=60, times=True):
        """A turn of this conversation, so many seconds later: what is new of it gets to the disk, and the files hear that it was used."""
        self.clock.now += after
        hashes, states = talk
        known = [f"{hashes[n - 1]}" for n in sorted(states) if f"{hashes[n - 1]}.mamba{self.sfx}" in self.ev._lru]
        if known:                                                          # (what goes on is protected by its request until the answer is over, and by HiCacheFile.l3_used from then on)
            policy.BOOK.pin_live("the request", known[-1])
        self.ev.pot_use(self.path(talk))
        for i, h in enumerate(hashes):
            self.put(f"{h}.qsa_indexer{self.sfx}", INDEX)
            self.put(h + self.sfx, KV)
            if i + 1 in states:
                self.put(f"{h}.mamba{self.sfx}", STATE)
                sums = self.root / h[:2] / f"{h}.mamba{self.sfx}.bin.crc706"
                if not sums.exists():
                    sums.write_text("{}")
        if times:
            self.be._l3_give_times(self.clock.now, self.path(talk))
        policy.BOOK.release_live("the request")
        return talk

    # ---- what lies there
    def there(self):
        """{name without its ending: (time, access time, bytes)}"""
        return {p.name[:-4]: (p.stat().st_mtime_ns, p.stat().st_atime_ns, p.stat().st_size) for p in self.root.rglob("*.bin")}

    def bytes(self):
        return sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file() and len(p.parent.name) == 2)

    def beside(self):
        """What else lies in the store, as its evictor counts it: the sums of the states, the journals, the records. A dozen small files, a block each: more than a page or two."""
        there = [p.stat() for p in self.root.rglob("*") if p.is_file() and p.suffix != ".bin"]
        return sum(max(x.st_blocks * 512, x.st_size) for x in there)

    def beginnings(self, *talks):
        """How many pages of each are there; none may be behind one that is not, but for those of a section that has begun to go."""
        there, out = self.there(), []
        for hashes, states in talks:
            has = [h + self.sfx in there for h in hashes]
            n = has.index(False) if False in has else len(has)
            whole = max([0, *(s for s in states if s <= n)])
            assert not any(has[min([x for x in states if x > whole], default=len(has)):]), f"pages behind a gap: {has}"
            out.append(n)
        return out

    def depths(self, talk):
        """Behind how many of its pages the conversation can be gone on from; no state may be there without everything in front of it."""
        hashes, states = talk
        there, out = self.there(), []
        for n in sorted(states):
            if f"{hashes[n - 1]}.mamba{self.sfx}" in there:
                missing = [i for i, h in enumerate(hashes[:n]) if h + self.sfx not in there or f"{h}.qsa_indexer{self.sfx}" not in there]
                assert not missing, f"the state behind page {n} is there, and the pages {missing} are not"
                out.append(n)
        return out

    def books_are_right(self):
        assert set(self.ev._lru) == set(self.there()), "the index and the disk"

    def makes_room(self):
        """A run of the background evictor, on this thread."""
        if self.ev._pot_round():
            return None
        before = None
        for _ in range(1000):
            if (step := self.ev._bg_evict_batch(before)) is None:
                return None
            before = step[0]
            if step[2]:
                return "stuck"
        raise AssertionError("it never ends")


@pytest.fixture
def clock(monkeypatch, tmp_path):
    c = Clock(monkeypatch)
    for m in (POT, HS, lru_file_evictor, by_age, launcher):
        monkeypatch.setattr(m, "time", c)
    monkeypatch.setattr(lru_file_evictor.LRUFileEvictor, "_kick_bg_evictor_locked", lambda self: None)      # (the tests run it themselves)
    monkeypatch.setattr(lru_file_evictor, "GOES_ON_S", 0.0)                # (a minute lies between two conversations here)
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    monkeypatch.setenv("FLLIPER_HICACHE_ARENA_DIR", str(tmp_path / "shm"))
    monkeypatch.setenv("FLLIPER_HICACHE_ARENA_GIB", "0.001")               # (the shared memory of this test, not of a server)
    (tmp_path / "shm").mkdir()
    for k in ("FLLIPER_PDFLIP_L3_EPOCH", "FLLIPER_PDFLIP_L3_INHERITED_SUFFIXES", POT.ENV_GB):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(l3_index, "open_index", lambda path, real=l3_index.open_index: real(path, 1 << 12))      # (the table of what is on the disk: a server's has 134 MB, and /tmp may be memory)
    yield c


@pytest.fixture
def files(clock, monkeypatch, tmp_path):
    f = Files(monkeypatch, clock, tmp_path / "l3" / "files")
    yield f.start()
    f.stop()


@pytest.fixture
def rig(files, monkeypatch, clock):
    """Stores of formhp_l3d beside it: ``rig.say(seed, model=..)``."""
    r = Rig(monkeypatch, clock, files.root.parent)
    yield r
    r.stop()
    RB.reset_for_tests()
    gc.collect()


def section(talk, n):
    """The files of the section that ends with the state behind page ``n``."""
    hashes, states = talk
    a = max([0, *(s for s in states if s < n)])
    return [f"{hashes[n - 1]}.mamba{SFX}", *(h + e for h in hashes[a:n] for e in (SFX, f".qsa_indexer{SFX}"))]


# ----------------------------------------------------------------------------------------------------------------------------------- the times of the files
def test_the_files_of_a_section_get_one_time_and_the_deeper_one_is_older(files):
    talk = files.say((chain("a", 9), {3, 6, 9}))
    there, sec = files.there(), files.clock.now
    for n in (3, 6, 9):
        assert {there[x][:2] for x in section(talk, n)} == {(L3.when_of(sec, n * P), L3.when_of(sec, n * P) - 10**9)}
    files.say(talk, after=HOUR // 2)                                      # (used again within the hour)
    assert files.there() == there
    longer = files.say((chain("a", 3, talk[0]), {3, 6, 9, 12}), after=60)
    there = files.there()
    assert {there[x][0] for x in section(longer, 12)} == {L3.when_of(sec, 12 * P)}, "no part behind it is younger than its beginning"
    files.say(longer, after=HOUR)
    there = files.there()
    assert all({there[x][0] for x in section(longer, n)} == {L3.when_of(files.clock.now, n * P)} for n in (3, 6, 9, 12))


def test_a_page_two_conversations_share_is_as_young_as_the_later_one(files):
    a = files.say((chain("a", 6), {2, 6}))
    old = files.there()
    b = files.say((chain("b", 3, a[0][:4]), {2, 7}), after=DAY)            # (it leaves the other one in the middle of a section)
    there, sec = files.there(), files.clock.now
    assert {there[x][0] for x in section(b, 2)} == {L3.when_of(sec, 2 * P)}
    assert {there[h + SFX][0] for h in b[0][2:7]} == {L3.when_of(sec, 7 * P)}
    assert all(there[x] == old[x] for x in (a[0][4] + SFX, a[0][5] + SFX, f"{a[0][5]}.mamba{SFX}"))
    files.say(a, after=60)
    again = files.there()
    assert again[a[0][4] + SFX][0] == L3.when_of(sec, 6 * P) and again[a[0][2] + SFX][0] == L3.when_of(sec, 6 * P) and again[b[0][6] + SFX] == there[b[0][6] + SFX]


def test_neither_a_read_nor_a_page_that_is_there_already_touches_a_time(files):
    talk = files.say((chain("a", 4), {4}))
    there, be = files.there(), files.be
    import torch

    buf = [torch.zeros(KV, dtype=torch.uint8) for _ in range(4)]
    assert be.get(talk[0][0], buf[0]) is not None and int(buf[0][0]) == 0x11
    assert be.batch_get(talk[0], buf)[0] is not None and be.set(talk[0][1], buf[1])
    paths = [be._sharded_path(h + SFX) for h in talk[0]]
    assert list(HS.l3_read_pages_parallel(pageio(), paths, KV, [int(b.data_ptr()) for b in buf])[0]) == [0] * 4
    assert list(HS._read_windows(pageio(), paths * 3, [KV] * 12, [((0, KV),)] * 12, [int(b.data_ptr()) for b in buf] * 3, True)) == [0] * 12
    be._touch_present([h + SFX for h in talk[0]])
    be._l3_refresh_kept([h + SFX for h in talk[0]])
    assert files.there() == there


def test_without_the_switch_a_read_touches_what_it_reads_as_before(files):
    talk = files.say((chain("a", 2), {2}))
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FLLIPER_HICACHE_L3_SECTION_TIMES", "0")
        files.be._l3_times_ways()
        was = files.there()
        files.be._touch_present([talk[0][0] + SFX])
        assert files.there()[talk[0][0] + SFX][0] != was[talk[0][0] + SFX][0] and not files.ev.keep_times
    files.be._l3_times_ways()
    assert files.ev.keep_times


def test_what_the_journal_knew_about_files_without_such_a_time_is_in_them_behind_a_start(files):
    a, b = (chain("a", 4), {4}), (chain("b", 4), {4})
    for t in (a, b):
        files.say(t, times=False)
    written = files.there()
    files.clock.now += DAY                                                # (host RAM gives the first one up, its end first: the index and the journal hear of it, no file does)
    for h in reversed(a[0]):
        files.ev.touch_many([(h + SFX, ""), (f"{h}.qsa_indexer{SFX}", "")], mtime=False)
    assert files.there() == written
    used = files.clock.now
    files.start()
    files.be._l3_give_due(threading.Event(), written=False)
    there = files.there()
    times = [there[h + SFX][0] for h in reversed(a[0])]
    assert times == sorted(times) and len(set(times)) == 4 and all(abs(t - used * 10**9) < 10**9 for t in times)
    assert all(there[h + SFX][0] < times[0] - DAY * 10**9 // 2 for h in b[0])
    assert not any(w == at + 10**9 for w, at, _n in there.values()), "nobody has used them since such times are given"
    files.start()
    files.be._l3_give_due(threading.Event(), written=False)
    assert files.there() == there


def test_the_end_of_the_server_gives_the_times_that_are_due(files):
    talks = [files.say((chain(x, 3), {3}), times=False) for x in "ab"]
    files.be._l3wb_thread = NS(is_alive=lambda: False)
    for t in talks:
        files.be.l3_used(files.path(t))
    files.be._l3_give_due(threading.Event(), written=True)                # (too early: what is new of them may not be on the disk yet)
    assert len(files.be._l3_used) == 2
    used, files.clock.now = files.clock.now, files.clock.now + 90          # (it is the time of the use that counts)
    files.be._l3wb_stop = HS._TheEnd(files.ev)
    l3_final_drain.drain_backend(files.be, time.monotonic() + 20)
    there = files.there()
    assert files.ev._pot_ended and all({there[x][0] for x in section(t, 3)} == {L3.when_of(used, 3 * P)} for t in talks)


# ----------------------------------------------------------------------------------------------------------------------- another model's server makes the room
def _one_less(rig, files):
    """As little as possible has to go, by the server of formhp_l3d that runs."""
    rig.limit(rig.bytes() + files.bytes() - 1)
    rig.s.l3.pot = None
    rig.s.l3._evict()


def test_the_oldest_goes_first_in_stores_of_both_kinds(rig, files):
    f1 = files.say((chain("f1", 6), {2, 4, 6}))
    a1 = rig.say(1, model="ada")
    f2 = files.say((chain("f2", 6), {3, 6}))
    b1 = rig.say(2, model="bob")
    files.stop()
    look = lambda: (len(files.depths(f1)), len(anchors_on_disk(rig.root("ada"), a1)), len(files.depths(f2)), len(anchors_on_disk(rig.root("bob"), b1)))  # noqa: E731
    left = [look()]
    while sum(left[-1]):
        was = files.there()
        _one_less(rig, files)
        rig.whole()
        now = files.there()
        for w in {was[x][0] for x in set(was) - set(now)}:
            assert w not in {t for t, _a, _n in now.values()}, "a section goes as a whole"
        left.append(look())
        assert left[-1] != left[-2] or now != was
    first = [next(i for i, n in enumerate(left) if n[k] == 0) for k in range(4)]
    assert first == sorted(first) and len(set(first)) == 4, "one conversation behind the other, by their age"
    assert len({n[0] for n in left}) > 2, "(and it did not go all at once)"
    files.start()
    files.books_are_right()


def test_its_next_start_knows_without_a_walk_what_has_gone(rig, files):
    talks = [files.say((chain(f"f{i}", 5), {2, 5})) for i in range(6)]
    files.stop()
    rig.say(1, model="ada")
    while files.depths(talks[1]):
        _one_less(rig, files)
    assert files.depths(talks[0]) == [] and files.depths(talks[5]) == [2, 5]
    assert "E " in "".join(open(p).read() for p in store_journal.journal_paths(str(files.root)))
    files.start()
    assert files.ev._journal_source.startswith("snapshot")
    files.books_are_right()
    files.say(talks[0], after=60)                                         # (and the conversation is computed and stored once more)
    assert files.depths(talks[0]) == [2, 5]


def test_a_state_a_build_before_has_renewed_alone_keeps_its_pages(rig, files):
    a = files.say((chain("a", 6), {6}))
    others = [files.say((chain(x, 6), {6}), after=HOUR) for x in "bcd"]
    files.clock.now += 8 * HOUR                                            # (it has gone on from the first one until now, all of it in host RAM: its state alone has the time of now)
    name = f"{a[0][5]}.mamba{SFX}.bin"
    os.utime(files.root / name[:2] / name, ns=(files.clock.now * 10**9 + 3,) * 2)
    files.stop()
    rig.say(1, model="ada")
    was = files.there()
    while files.depths(a):                                                 # (raises where the state is there without its pages)
        _one_less(rig, files)
        assert files.depths(a) or not any(files.depths(o) for o in others), "it is the youngest of them"
        assert len(files.there()) < len(was)
        was = files.there()


def test_a_store_whose_server_runs_or_has_never_said_so_counts_and_stays(rig, files):
    files.say((chain("f", 4), {4}))
    was = files.there()
    rig.say(1, model="ada")
    _one_less(rig, files)
    assert files.there() == was and rig.s.l3.pot.beside[str(files.root)][1] == POT.RUNS
    files.stop()
    os.unlink(files.root / L3.HELD)
    _one_less(rig, files)
    assert files.there() == was and rig.s.l3.pot.beside[str(files.root)][1] == POT.UNSEEN
    files.start()
    files.stop()
    rig.say(2, after=DAY)
    _one_less(rig, files)
    assert len(files.there()) < len(was)


def test_files_of_an_earlier_rule_go_first_and_what_no_record_knows_stays(rig, files):
    talk = files.say((chain("f", 3), {3}))
    h = chain("x", 4)
    odd = {f"{h[0]}_Model_0123456789abcdef_R3.bin": "old", f"{h[1]}.mamba_Model_0123456789abcdef.bin": "old", f"{h[2]}_Other_fedcba9876543210_R6.bin": "", f"{h[3]}{SFX}.bin.tmp.1234": ""}
    for name in odd:
        (files.root / name[:2]).mkdir(exist_ok=True)
        (files.root / name[:2] / name).write_bytes(b"x" * 10**5)
    files.stop()
    rig.say(1, model="ada")
    for _ in range(2):
        _one_less(rig, files)
    left = {name for name in odd if (files.root / name[:2] / name).exists()}
    assert left == {name for name, what in odd.items() if not what} and files.depths(talk) == [3]


# ------------------------------------------------------------------------------------------------------------------------------- its own server makes the room
def _shared(files, rig, share):
    """The server of the file backend starts, and all stores together may take this part of what lies there."""
    rig.limit(int((rig.bytes() + files.bytes()) * share) + files.beside())
    files.start(cap=10**9, **{POT.ENV_GB: os.environ[POT.ENV_GB]})
    assert files.ev._pot is not None


def test_what_an_earlier_shape_of_its_server_has_left_is_old(tmp_path):
    """``were`` in the group's record: nobody reads those names. MUTANT: they stand among the ones that are read, and go by their time like a conversation of today."""
    import json

    now, was = "_Model_0123456789abcdef_R6_0_1", "_Model_ffffffffffffffff_R6_0_1"
    (tmp_path / "L3_SUFFIXES.D.json").write_text(json.dumps({"group": "D", "suffixes": [now], "were": [was]}))
    ends = by_age.endings(str(tmp_path))
    assert [by_age.kind_of("ab" + x + ".bin", ends) for x in (now, was, "_somebody", ".mamba" + now, ".mamba" + was)] == [by_age.PAGE, by_age.OLD, by_age.NONE, by_age.STATE, by_age.OLD]


def test_its_server_makes_room_in_the_other_stores_where_they_are_older(rig, files):
    a1 = rig.say(1, 330, model="ada")
    f1 = files.say((chain("f1", 8), {2, 4, 6, 8}))
    b1 = rig.say(2, 330, model="bob")
    f2 = files.say((chain("f2", 8), {2, 4, 6, 8}))
    rig.stop()
    look = lambda: (len(anchors_on_disk(rig.root("ada"), a1)), len(files.depths(f1)), len(anchors_on_disk(rig.root("bob"), b1)), len(files.depths(f2)))  # noqa: E731
    left = [look()]
    while any(left[-1]):
        _shared(files, rig, 0.9)
        limit, was = POT.limit(), rig.bytes() + files.bytes()
        assert files.makes_room() is None or not files.ev._lru            # (nothing of it is left)
        there = rig.bytes() + files.bytes()
        assert there < was and (not any(look()) or limit - 3 * POT.headroom(limit) - 120_000 < there + files.beside() <= limit), "and not much more has gone than had to"
        assert files.ev.max_size_bytes >= files.ev._directory_bytes_locked()
        rig.whole()
        files.books_are_right()
        left.append(look())
    assert len(left) > 5, left
    for k in range(3):                                                    # (nobody gives a section while somebody else has one of an older conversation)
        assert all(n[k] == 0 or n[k + 1] == left[0][k + 1] for n in left), left


def test_names_nobody_comes_to_do_not_keep_the_evictor_busy(rig, files):
    """Its index is empty by the time it gets there, or a rule of its own goes first and gets nothing."""
    files.say((chain("a", 4), {4}))
    _shared(files, rig, 0.5)
    files.ev._pot_round()
    assert files.ev._pot_next
    files.mp.setattr(files.ev, "_policy_evict_one_locked", lambda: ("skipped", 0))
    before = None
    for _ in range(20):
        step = files.ev._bg_evict_batch(before)
        if step is None or step[2]:
            break
        before = step[0]
    assert step[1:] == (0, True) and not files.ev._pot_next


def test_what_lies_in_front_of_a_state_that_is_kept_stays_with_it(rig, files):
    old, young = files.say((chain("a", 6), {2, 4, 6})), files.say((chain("b", 6), {6}))
    _shared(files, rig, 0.6)
    key = lru_file_evictor._ap_key(f"{old[0][5]}.mamba{SFX}")
    files.mp.setattr(files.ev._anchor_book, "hard_protected", lambda k: k == key)      # (a request goes on from there just now)
    files.ev._pot_round()
    named = [stem for _turn, _own, stem in files.ev._pot_next]
    assert set(named) >= {*section(old, 6), *section(old, 4), *section(old, 2)}
    files.ev._pot_next = type(files.ev._pot_next)(x for x in files.ev._pot_next if x[2] in {*section(old, 6), *section(old, 4), *section(old, 2)})
    with files.ev._lock:
        real, files.ev._lru = files.ev._evict_one_lru_locked, files.ev._lru
        files.ev._evict_one_lru_locked = lambda only_stem=None, force="": real(only_stem=only_stem) if only_stem else ("stop", 0)
        while files.ev._pot_next:
            files.ev._next_locked()
    assert files.depths(old) == [2, 4, 6]


def test_a_conversation_used_since_somebody_looked_is_not_taken(rig, files):
    old, young = (files.say((chain(x, 4), {4})) for x in "ab")
    _shared(files, rig, 0.9)
    files.ev._pot_round()
    assert {s for _t, _o, s in files.ev._pot_next} >= set(section(old, 4))
    files.say(old, after=HOUR)
    took = []
    with files.ev._lock:
        files.ev._evict_one_lru_locked = lambda only_stem=None, force="": (took.append(only_stem), ("evicted", only_stem))[1]
        while files.ev._next_locked()[0] != "none":                         # (and behind what it has named comes the rest, by its age)
            assert len(took) < 100
    assert not set(took) & set(section(old, 4)) and set(took) >= set(section(young, 4)) and None not in took, "nobody goes by the order of the index"


def test_who_goes_on_within_the_hour_stays_as_well(rig, files):
    """His files keep the times they have, and what is new of him lies behind them, older by its depth than its beginning and not among those anybody has named."""
    old, young = (files.say((chain(x, 14), {14})) for x in "ab")           # (so many pages for a state that no rule of the store's own takes one: half of it may be states)
    _shared(files, rig, 0.9)
    files.ev._pot_round()
    assert {s for _t, _o, s in files.ev._pot_next} >= set(section(old, 14))
    was = files.there()
    longer = files.say((chain("a2", 2, old[0]), {14, 16}), after=60)
    assert all(files.there()[s] == was[s] for s in section(old, 14))
    took, left = [], set(files.there())                                    # (some of the other one may have gone for what is new already)
    with files.ev._lock:
        files.ev._evict_one_lru_locked = lambda only_stem=None, force="": (took.append(only_stem), ("evicted", only_stem))[1]
        while files.ev._next_locked()[0] != "none":
            assert len(took) < 100
    assert not {s[:64] for s in took if s} & set(longer[0]) and set(took) >= set(section(young, 14)) & left and None not in took


def _asks(files, talk, n=40):
    """What is new of this conversation wants to the disk, page by page as the write-behind asks. -> how many pages were let in"""
    return sum(files.ev.reserve(h + SFX, KV, key=h) for h in chain("new", n, talk[0])[len(talk[0]):])


def test_where_all_that_is_left_goes_on_nothing_of_it_goes_and_nobody_waits(rig, files, caplog):
    """The conversations in use fill the pot by themselves. What is new of them is not written: at once, without a look on the writer's thread, and with one line for all of it. The next look goes by how long each has rested, and takes from the end.
    MUTANTS: behind the names comes the oldest of the index, as it was (the first page of the one written first, then its second ..) / a line for each file."""
    talks = [files.say((chain(x, 12), {3, 6, 9, 12})) for x in "abc"]
    _shared(files, rig, 0.97)
    files.ev._pot_round()
    for t in talks:
        files.say(t, after=60)                                            # (within the hour: their files keep the times they have, and by those they would go)
    was, looks = files.there(), files.ev._pot.own.looks
    with pytest.MonkeyPatch.context() as mp, caplog.at_level("WARNING"):
        mp.setattr(l3d_native, "listing", lambda *a: pytest.fail("the writer looks through the folder himself"))
        assert _asks(files, talks[0]) == 0 and files.ev.stats()["cap_refusals"] == 40
        said = [r.getMessage() for r in caplog.records if "CAP-UNHOLDABLE" in r.getMessage()]
        assert len(said) == 1 and "goes on" in said[0] and "FLLIPER_L3_POT_GB" in said[0], said
        files.ev._cap_said = files.ev._cap_said[0] - lru_file_evictor.SAY_FULL_S, files.ev._cap_said[1]
        assert _asks(files, talks[1], 3) == 0
        said = [r.getMessage() for r in caplog.records if "CAP-UNHOLDABLE" in r.getMessage()]
        assert len(said) == 2 and " 40 file(s) not written since the last line like this, 41 in all" in said[1], said
    assert files.there() == was and files.ev._pot.own.looks == looks
    files.books_are_right()
    assert files.makes_room() is None
    first, *others = files.beginnings(*talks)
    assert first < 12 and others == [12, 12], "the one that has rested longest, and he from his end"
    files.say((chain("a2", 1, talks[2][0]), {*talks[2][1], 13}))          # (and what was refused gets in)
    files.books_are_right()


def test_while_all_of_them_are_being_answered_the_folder_is_not_looked_through_all_the_time(rig, files, monkeypatch):
    """The evictor's own thread. Each refusal asks for a look, and as long as every conversation is protected by its request none of them finds anybody. MUTANT: a look for each."""
    talks = [files.say((chain(x, 6), {3, 6})) for x in "abc"]
    _shared(files, rig, 0.9)
    files.ev._pot_round()                                                 # (from here on it knows its limit)
    was = files.there()
    monkeypatch.setattr(files.ev._anchor_book, "hard_protected", lambda k: True)
    monkeypatch.setattr(lru_file_evictor.LRUFileEvictor, "_kick_bg_evictor_locked", KICK)
    until, looks = time.monotonic() + 20, files.ev._pot.own.looks
    assert _asks(files, talks[0], 1) == 0
    while not files.ev._pot_rests and time.monotonic() < until:
        time.sleep(0.01)
    assert files.ev._pot_rests and files.ev._pot.own.looks == looks + 1
    for i in range(20):
        assert _asks(files, talks[i % 3], 1) == 0
        time.sleep(0.02)
    assert files.ev._pot.own.looks == looks + 1 and files.there() == was
    monkeypatch.setattr(files.ev._anchor_book, "hard_protected", lambda k: False)
    files.ev._pot_rests = time.monotonic()                                # (the half minute is over)
    while files.there() == was and time.monotonic() < until:
        _asks(files, talks[0], 1)
        time.sleep(0.02)
    assert files.ev._pot.own.looks > looks + 1 and files.there() != was
    assert files.ev.pause_background_eviction(timeout=10)
    assert files.beginnings(*talks)[1:] == [6, 6]


def _nobody_may_touch(rig, size):
    """A store of a build before beside them: no server has said that others may make room in it."""
    old = rig.parent / "nobody-knows"
    (old / "ab").mkdir(parents=True)
    (old / "L3_IDENTITY.json").write_text('{"model_path": "/models/old"}')
    (old / "ab" / ("ab" + "0" * 62 + "_Old_00000000000000ff.bin")).write_bytes(b"x" * size)


def _idle(files):
    """The evictor's own thread is through with all it was asked for."""
    until, since = time.monotonic() + 30, time.monotonic()
    while time.monotonic() - since < 0.05:
        assert time.monotonic() < until
        if files.ev._bg_busy or files.ev._bg_evict_event.is_set():
            since = time.monotonic()
        time.sleep(0.005)


def _goes_by_age(before, after, new=()):
    """Nothing younger has gone while something older is left, whichever store it is in. ``before`` / ``after``: {(store, name): time}. (Every second state out of the middle of conversations that rest goes in front of all that,
    formhp_l3d: its pages stay, so they say what has gone.) -> how many files have"""
    pages = {x: t for x, t in before.items() if not x[1].endswith(L3.STATE_EXT)}
    gone, left = {x: t for x, t in pages.items() if x not in after}, {x: t for x, t in pages.items() if x in after}
    assert left and max(gone.values(), default=0) < min(left.values()), (max(gone.values()), min(left.values()))
    assert not [x for x in new if x not in after], "and nothing of what is new"
    return len(gone)


@pytest.mark.parametrize("beside", [0, 1])
def test_behind_a_change_of_the_model_the_oldest_of_all_go_and_nothing_else(rig, files, clock, monkeypatch, beside):
    """The pot is full, another model's server starts and writes more than half of the pot anew, with the evictor's own thread at work. What nobody has used for the longest time goes, across all stores, step by step; what is younger stays, and so does all
    that is written. ``beside``: a store nobody may touch takes a third of the pot. MUTANTS: a look in which the others have given all of the room is followed by half a minute's rest, and its own go meanwhile / a writer who finds no names left takes the
    next of its own."""
    monkeypatch.setattr(lru_file_evictor, "GOES_ON_S", 600.0)
    third = Files(monkeypatch, clock, rig.parent / "third", model="Third", digest="fedcba9876543210")
    files.stop()
    talks = []
    for day in range(4):                                                  # (the three models take turns, a day each; the store of the third is of the same kind as its own)
        rig.say(day, 330, after=DAY, model="ada")
        talks.append(files.start().say((chain(f"mine{day}", 12), {4, 8, 12}), after=DAY))
        files.stop()
        rig.say(day, 330, after=DAY, model="bob")
        third.start().say((chain(f"third{day}", 12), {4, 8, 12}), after=DAY)
        third.stop()
    rig.stop()
    all_of_it = lambda: {**rig.files(), **{("third", x): (t, n) for x, (t, _a, n) in third.there().items()}, **{("mine", x): (t, n) for x, (t, _a, n) in files.there().items()}}  # noqa: E731
    size = sum(n for _t, n in all_of_it().values())
    if beside:
        _nobody_may_touch(rig, size // 2)
    rig.limit(int((size + beside * (size // 2)) * 1.01) + files.beside())
    clock.now += DAY
    before = {x: t for x, (t, _n) in all_of_it().items()}
    monkeypatch.setattr(lru_file_evictor.LRUFileEvictor, "_kick_bg_evictor_locked", KICK)
    files.start(cap=4 * 10**9, **{POT.ENV_GB: os.environ[POT.ENV_GB]})
    files.again = lambda: time.sleep(0.01)
    _idle(files)
    assert files.ev.max_size_bytes < POT.limit() and set(all_of_it()) == set(before), "it knows what is left for it, and a start takes nothing"
    n, new, steps = 0, set(), 0
    while n * (12 * (KV + INDEX) + 3 * STATE) < size * 0.6:
        talk, n = files.say((chain(f"new{n}", 12), {4, 8, 12}), after=60), n + 1
        new |= {("mine", x) for h in talk[0] for x in (h + SFX, f"{h}.qsa_indexer{SFX}")} | {("mine", f"{talk[0][k - 1]}.mamba{SFX}") for k in talk[1]}
        _idle(files)
        now = {x: t for x, (t, _n) in all_of_it().items()}
        steps += _goes_by_age(before, now, new) > 0
    assert steps > 3 and {s for s, x in before if (s, x) not in now} == {"ada", "bob", "third", "mine"}, "each has given of its oldest"
    rig.whole()
    files.books_are_right()
    assert files.beginnings(*talks)[-1] == 12 and rig.bytes() + files.bytes() + third.bytes() <= POT.limit()


@pytest.mark.parametrize("how", ["used", "being answered"])
def test_whoever_is_taken_up_again_after_days_is_not_the_oldest_any_more(rig, files, monkeypatch, how):
    """Its files have the times of then until its turn is over, and within the hour of a turn they keep them. MUTANT: the look goes by those: it names this one alone, all of it stays, and no room is made."""
    monkeypatch.setattr(lru_file_evictor, "GOES_ON_S", 600.0)
    old, other = (files.say((chain(x, 6), {3, 6}), after=DAY) for x in "ab")
    ada = rig.say(1, after=DAY, model="ada")                              # (somebody else has younger ones: its own are not gone on with beyond what has been named)
    rig.stop()
    _shared(files, rig, 0.9)
    if how == "used":
        files.ev.pot_use(files.path(old))
    else:
        policy.BOOK.pin_live("r", old[0][5])
    assert files.makes_room() is None
    assert files.beginnings(old)[0] == 6 and files.beginnings(other)[0] < 6 and anchors_on_disk(rig.root("ada"), ada)


@pytest.mark.parametrize("whose", ["the sibling group's", "a pinned one's"])
def test_what_may_not_go_is_named_once_and_somebody_else_in_its_place_the_next_time(rig, files, clock, monkeypatch, whose):
    """The oldest here belong to the other group of the server, which alone may take them, or somebody has pinned them. Named again by each look they left no room, for as long as the other group slept, although another store has some that may go.
    MUTANTS: nobody remembers it / a look that has only found such ones is followed by half a minute's rest."""
    monkeypatch.setattr(lru_file_evictor, "GOES_ON_S", 600.0)
    old = files.say((chain("a", 12), {4, 8, 12}))
    ada = rig.say(1, 330, after=DAY, model="ada")
    rig.stop()
    young = files.say((chain("b", 6), {3, 6}), after=DAY)
    _shared(files, rig, 0.95)
    his = {s for n in old[1] for s in section(old, n)}
    if whose == "a pinned one's":
        files.ev._pins = NS(is_pinned=lambda stem: stem in his)
    else:
        files.ev._foreign_indexed |= his
    clock.now += DAY
    monkeypatch.setattr(lru_file_evictor.LRUFileEvictor, "_kick_bg_evictor_locked", KICK)
    until, was = time.monotonic() + 20, files.there()
    while len(anchors_on_disk(rig.root("ada"), ada)) == 5:
        assert time.monotonic() < until and not files.ev._pot_rests
        with files.ev._lock:
            files.ev._kick_bg_evictor_locked()
        _idle(files)
    assert files.there() == was and files.beginnings(old, young) == [12, 6]


def test_what_is_being_written_makes_no_room_for_itself(rig, files, monkeypatch):
    """A prompt longer than what the pot can hold, page by page while it is computed: no state behind its pages yet, and no request on it has ended. MUTANT: they go by the times of their writing: its beginning goes for its end."""
    monkeypatch.setattr(lru_file_evictor, "GOES_ON_S", 600.0)
    old, hashes, tries = files.say((chain("a", 6), {3, 6})), chain("long", 90), []
    _shared(files, rig, 2.5)
    files.clock.now += DAY
    files.makes_room()                                                    # (until somebody has looked the cap is its own)

    def again():
        tries.append(files.makes_room())
        if len(tries) > 9:
            raise InterruptedError

    files.again = again
    with pytest.raises(InterruptedError):
        for h in hashes:
            files.put(f"{h}.qsa_indexer{SFX}", INDEX)
            files.put(h + SFX, KV)
    has = [h + SFX in files.there() for h in hashes]
    assert has == sorted(has, reverse=True) and 30 < sum(has) < 90 and not files.depths(old)


def test_the_share_of_the_states_takes_no_conversation_that_goes_on_its_last_one(rig, files):
    """More than half of the store are states here, and the rule for that takes the oldest of them first. MUTANT: it takes them of a conversation in use as well: its pages stay, and nobody can go on from them."""
    talks = [files.say((chain(x, 2), {2})) for x in "abcd"]
    _shared(files, rig, 0.9)
    files.ev._pot_round()
    for t in talks[:3]:
        files.ev.pot_use(files.path(t))
    with files.ev._lock:
        files.ev._evict_locked(0, target=0)
    assert [files.depths(t) for t in talks] == [[2], [2], [2], []]


def test_when_the_server_ends_the_rest_goes_in_the_same_order(rig, files):
    """What host RAM still has is written then, and the store may be full. MUTANT: behind the names of the last look comes the oldest of the index: within the hour the end of a conversation is the younger part of it there."""
    old = files.say((chain("a", 3), {3}))
    old, young = files.say((chain("a2", 9, old[0]), {3, 6, 9, 12}), after=60), files.say((chain("b", 12), {3, 6, 9, 12}))
    _shared(files, rig, 0.97)
    files.ev._pot_round()
    files.ev.leave_off(for_good=True)
    with files.ev._lock:
        files.ev._evict_locked(0, target=files.ev._directory_bytes_locked() - 5 * (3 * (KV + INDEX) + STATE))
    assert files.beginnings(old, young) == [0, 9]


def test_a_server_that_ends_without_ever_having_looked_goes_by_the_times_and_past_those_in_use(rig, files):
    old, young = (files.say((chain(x, 6), {3, 6})) for x in "ab")
    _shared(files, rig, 1.0)
    assert files.ev._pot.own.order is None
    files.ev.pot_use(files.path(old))                                     # (the older one by its files)
    was = files.there()
    with files.ev._lock:
        assert files.ev._next_locked() == ("none", 0), "the first look is still to come"
        files.ev._pot_ended = True
        files.ev._evict_locked(0, target=files.ev._directory_bytes_locked() - (3 * (KV + INDEX) + STATE))
    assert files.beginnings(old, young) == [6, 3] and files.depths(young) == [3] and set(files.there()) < set(was)
    with files.ev._lock:
        files.ev._evict_locked(0, target=0)
    assert files.beginnings(old, young) == [6, 0] and files.depths(old) == [3, 6]


def test_where_nobody_can_look_beside_it_it_makes_the_room_in_its_own_folder_and_in_the_same_order(rig, files, monkeypatch, caplog):
    old = files.say((chain("a", 3), {3}))
    old, young = files.say((chain("a2", 9, old[0]), {3, 6, 9, 12}), after=60), files.say((chain("b", 12), {3, 6, 9, 12}))
    _shared(files, rig, 2.0)
    assert files.makes_room() is None and files.beginnings(old, young) == [12, 12]                # (somebody has looked once)
    files.ev._pot.own.budget = int(0.97 * files.bytes()) + files.beside()
    monkeypatch.setattr(files.ev._pot, "look", lambda: 1 / 0)
    with caplog.at_level("WARNING"):
        assert files.makes_room() is None
    left, all_of_it = files.beginnings(old, young)
    assert 0 < left < 12 and all_of_it == 12 and "cannot be looked at" in caplog.text and not files.ev._pot.own.blind
    files.ev._pot.own.budget = 1                                          # (and its own folder neither)
    files.ev.pot_use(files.path(old))
    monkeypatch.setattr(l3d_native, "listing", lambda *a: None)
    with caplog.at_level("WARNING"):
        files.makes_room()
    assert files.ev._pot.own.blind and "cannot be looked through" in caplog.text
    with files.ev._lock:
        files.ev._evict_locked(0, target=0)
    assert files.beginnings(old, young) == [left, 0], "by the order of the index then, but past the one in use"


def test_until_somebody_has_looked_beside_it_nothing_is_written_and_nothing_goes(rig, files, monkeypatch, caplog):
    """RED before: it wrote on within the cap it was given by itself, whatever the others had."""
    files.say((chain("a", 6), {3, 6}))
    rig.say(1, 330, model="ada")
    rig.stop()
    _shared(files, rig, 2.0)
    look, was = files.ev._pot.look, files.there()
    monkeypatch.setattr(files.ev._pot, "look", lambda: 1 / 0)
    with caplog.at_level("WARNING"):
        files.makes_room()
    assert "nothing is written until they can be" in caplog.text and not files.ev.reserve(chain("b", 1)[0] + SFX, KV) and files.there() == was
    monkeypatch.setattr(files.ev._pot, "look", look)
    files.makes_room()
    files.say((chain("b", 3), {3}))
    assert files.there().keys() > was.keys()


def test_while_somebody_looks_the_last_list_holds(rig, files, monkeypatch):
    """A writer that needs room this very moment asks for the next names while the folder is being looked through on another thread: it gets those of the look before, or none while the list itself is in use, and waits for nobody."""
    for x in "ab":
        files.say((chain(x, 4), {4}))
    _shared(files, rig, 0.9)
    files.ev._pot_round()
    own, seen, listing = files.ev._pot.own, [], l3d_native.listing
    own.k, looks = 0, own.looks
    monkeypatch.setattr(l3d_native, "listing", lambda *a: (seen.append(own.more(1)), listing(*a))[1])
    own.refresh()
    assert seen[0] and {s for _t, _o, s in seen[0]} <= set(files.there()) and own.looks == looks + 1 and own.k == 0
    with own.lock:
        assert own.more() == []
    assert own.more()


def test_a_use_that_waits_for_its_times_counts_when_somebody_looks(rig, files):
    """Its files get their times some seconds behind the end of the answer, when what is new of it is on the disk. Whoever looks for the oldest before that gives them at once."""
    old, young = (files.say((chain(x, 4), {4})) for x in "ab")
    _shared(files, rig, 0.9)
    files.clock.now += 2 * HOUR
    files.be._l3wb_thread = object()
    files.be.l3_used(files.path(old))
    files.ev._pot_round()
    files.be._l3wb_thread = None
    named = [s for _t, _o, s in files.ev._pot_next]
    assert len(files.be._l3_used) == 1 and set(named[: len(section(young, 4))]) == set(section(young, 4)), "he is the older one now"
    assert files.there()[section(old, 4)[0]][0] == L3.when_of(files.clock.now, 4 * P)


def test_the_group_that_goes_to_sleep_leaves_off(rig, files, monkeypatch):
    rig.say(1, model="ada")
    rig.stop()
    files.say((chain("f", 4), {4}))
    was = rig.files()
    _shared(files, rig, 0.3)
    below = l3d_native.bytes_below

    def pause(path, stop=None):
        assert files.ev.pause_background_eviction(timeout=1)
        return below(path, stop)

    monkeypatch.setattr(l3d_native, "bytes_below", pause)
    files.ev._pot_round()
    assert rig.files() == was and not files.ev._pot_next
    monkeypatch.setattr(l3d_native, "bytes_below", below)
    files.ev.resume_background_eviction()
    files.makes_room()
    assert rig.files() != was


def test_a_store_that_has_grown_beyond_its_own_cap_loses_nothing_at_a_start(rig, files):
    talks = [files.say((chain(x, 4), {4})) for x in "abc"]
    was, limit = files.there(), 3 * files.bytes()
    rig.limit(limit)
    files.start(cap=files.bytes() // 2, **{POT.ENV_GB: os.environ[POT.ENV_GB]})
    assert files.makes_room() is None and files.there() == was and [files.depths(t) for t in talks] == [[4]] * 3
    assert files.ev.max_size_bytes == POT.limit()
    files.start(cap=files.bytes() // 2, **{POT.ENV_GB: ""})
    assert len(files.there()) < len(was), "(and without the pot the cap is the one it was given)"


@pytest.mark.parametrize("beside", [0, 1])
def test_a_start_takes_nothing_as_long_as_everything_fits_and_the_pot_stays_nearly_full(rig, files, monkeypatch, beside):
    """277.5 of 280 GB lay in the pot, and a start would have made 8.7 GB of room before anybody had said a word: it counted the room it wants in front of the limit, a fiftieth (here a tenth), and then made it twice. Now it comes down to that room once
    half of it is left, or in a pause, and in neither before it has written something. ``beside``: a store nobody may touch, and one with a younger conversation. MUTANTS: a start wants its room as well / what goes makes the room twice / in a pause it wants
    half of it / the room is a part of what the store nobody may touch leaves, less than the evictor's / the first pause makes room for a server that has only been started."""
    talks = [files.say((chain(f"t{i}", 8), {8})) for i in range(40)]       # (so many pages for a state that no rule of the store's own takes one)
    if beside:
        rig.say(1, model="ada")
        rig.stop()
        _nobody_may_touch(rig, 3 * 10**6)
    files.start()                                                         # (what the first server has written down of its writes goes into the index now, and occupies less)
    there = lambda: files.ev._directory_bytes_locked() + sum(l3d_native.bytes_below(str(p), None)[0] for p in rig.parent.iterdir() if p != files.root)  # noqa: E731
    level = lambda: there() / POT.limit()  # noqa: E731
    rig.limit(int(there() / 0.97))
    files.start(cap=10**9, **{POT.ENV_GB: os.environ[POT.ENV_GB]})
    was = files.there()
    assert files.makes_room() is None and files.there() == was, "the first look says how much is left for it, and nothing goes"
    assert files.ev.max_size_bytes == POT.limit() - (there() - files.ev._directory_bytes_locked()) and not files.ev.evict_ahead()
    assert files.makes_room() is None and 0.86 < level() <= 0.9, "somebody writes: it comes down to its room, and no further than a section below"
    gone = files.beginnings(*talks).index(8)
    assert files.beginnings(*talks) == [0] * gone + [8] * (40 - gone) and 1 <= gone <= 7
    asked = []
    monkeypatch.setattr(files.ev, "_kick_bg_evictor_locked", lambda: asked.append(level()))
    n = 0
    while level() < 0.925:
        n = n + 1 if files.say((chain(f"new{n}", 8), {8})) else n
    assert level() < 0.95 and not asked, "half of the room is left, and nobody asks for more"
    while not asked and level() < 1:
        n = n + 1 if files.say((chain(f"new{n}", 8), {8})) else n
    assert asked and min(asked) > 0.93, "now somebody does"
    assert files.ev.evict_ahead() and files.makes_room() is None and 0.86 < level() <= 0.9, "a pause makes all of it"


def test_a_start_with_nothing_of_its_own_makes_the_room_if_there_is_too_much(rig, files):
    """Somebody has lowered the limit, say. The next server takes the oldest out of the pot, though all of it is another model's and it has not written a byte."""
    ada, bob = rig.say(1, 330, model="ada"), rig.say(2, 330, after=DAY, model="bob")
    rig.stop()
    was = {m: anchors_on_disk(rig.root(m), t) for m, t in (("ada", ada), ("bob", bob))}
    rig.limit(rig.bytes() + files.beside() - 1)
    files.start(cap=10**9, **{POT.ENV_GB: os.environ[POT.ENV_GB]})
    assert files.makes_room() is None and not files.there() and rig.bytes() + files.beside() <= POT.limit()
    assert len(anchors_on_disk(rig.root("ada"), ada)) < len(was["ada"]) and anchors_on_disk(rig.root("bob"), bob)[-1] == was["bob"][-1]
    rig.whole()


def test_nothing_is_written_until_somebody_has_looked_what_the_others_have(rig, files):
    """Its own cap says nothing about that. RED before: until the first look, seconds behind a start, the pot went over its limit by whatever was written."""
    rig.say(1, 330, model="ada")
    rig.stop()
    rig.limit(rig.bytes() + files.beside() + 8 * (KV + INDEX))
    files.start(cap=10**9, **{POT.ENV_GB: os.environ[POT.ENV_GB]})
    names = [h + SFX for h in chain("a", 3)]
    assert not files.ev.reserve(names[0], KV) and not any(files.ev.reserve_many(names, KV)) and not files.ev.room_for(1)
    files.makes_room()
    assert all(files.ev.reserve_many(names, KV)) and files.ev.room_for(KV) and not files.ev.room_for(16 * KV)
    for name in names:
        files.ev.abort(name)


def test_the_last_look_takes_the_oldest_of_all_for_what_is_still_to_be_written(rig, files, monkeypatch):
    """The server ends. MUTANTS: only its own go / it looks as long as it takes / more goes than has to."""
    monkeypatch.setattr(lru_file_evictor, "GOES_ON_S", 600.0)
    ada = rig.say(1, 330, model="ada")
    mine = files.say((chain("a", 12), {4, 8, 12}), after=DAY)
    bob = rig.say(2, 330, after=DAY, model="bob")
    rig.stop()
    _shared(files, rig, 1.0)
    files.makes_room()
    files.ev.leave_off(for_good=True)
    was, n = (rig.files(), files.there()), 4 * (KV + INDEX) + STATE
    assert not files.ev.room_for(n)
    files.ev.last_look(n, 0.0)
    files.ev.last_look(n, 1e-6)
    assert (rig.files(), files.there()) == was and not files.ev.room_for(n), "there was no time"
    files.ev.last_look(n, 20.0)
    assert files.ev.room_for(n) and files.ev._pot_ended and files.there() == was[1] and files.beginnings(mine) == [12]
    assert len(anchors_on_disk(rig.root("ada"), ada)) < 5 and anchors_on_disk(rig.root("bob"), bob)[-1] == len(bob) - 1
    assert was[0].keys() - rig.files().keys() and sum(b for x, (_w, b) in was[0].items() if x not in rig.files()) < 2.5 * n


def test_the_last_look_leaves_off_in_its_own_folder_as_well(rig, files, monkeypatch):
    """That of a model with a file for every token has millions of them, and a server that ends has seconds. RED before: its own was looked through to the end, however long that took."""
    files.say((chain("a", 12), {4, 8, 12}))
    rig.say(1, 330, after=DAY, model="ada")
    rig.stop()
    _shared(files, rig, 1.0)
    files.makes_room()
    files.ev.leave_off(for_good=True)
    left, was, real = files.ev._pot.left, files.there(), l3d_native.listing
    monkeypatch.setattr(l3d_native, "listing", lambda root, stop=None: None if stop is not None and stop.wait(20) else real(root, stop))
    began = time.monotonic()
    files.ev.last_look(8 * (KV + INDEX), 0.3)
    assert time.monotonic() - began < 10 and files.there() == was and files.ev._pot.left == left and not files.ev._pot.own.blind
    monkeypatch.setattr(l3d_native, "listing", real)
    files.ev.last_look(8 * (KV + INDEX), 20.0)
    assert len(files.there()) < len(was) and files.ev.room_for(8 * (KV + INDEX))


def test_without_the_pot_its_cap_and_its_order_are_its_own(files):
    assert files.ev._pot is None
    files.ev._pot_round()
    files.say((chain("a", 3), {3}))
    assert files.ev.max_size_bytes == 10**9 and not files.ev._pot_next


# --------------------------------------------------------------------------------------------------------------------------------------------- everything
@pytest.mark.parametrize("seed", range(6))
def test_servers_of_both_kinds_take_turns_in_a_small_pot(rig, files, monkeypatch, seed):
    """Whoever runs goes on with one of his conversations or begins one. Behind every step no state is there without what lies in front of it, all fit the pot together, and the store's index is right."""
    monkeypatch.setattr(lru_file_evictor, "GOES_ON_S", 600.0)
    monkeypatch.setattr(files.clock, "monotonic", lambda: files.clock.now, raising=False)
    dice, talks, count = random.Random(seed), [], {"files gave": 0, "others gave": 0}

    def later():
        """Everything there goes on: the page waits in host RAM, the conversation's files hear meanwhile that it was used, and a minute later the writer comes again."""
        files.clock.now += 60
        files.be._l3_give_times(files.clock.now, files.path(talk))
        files.makes_room()

    files.again = later
    rig.say(0, 60, model="ada")
    limit = rig.bytes() * 9
    rig.limit(limit)
    running, turns = "ada", 0
    files.stop()
    for step in range(60):
        rig.clock.now += dice.choice((1, 60, HOUR // 2, 3 * HOUR, 9 * HOUR))
        if dice.random() < 0.3:
            running = dice.choice([x for x in ("ada", "files", "files", "bob") if x != running])
            rig.stop()
            files.stop()
            if running == "files":
                files.start(cap=limit, **{POT.ENV_GB: os.environ[POT.ENV_GB]})
            else:
                rig.start(running)
                turns = 0
        mine, others = files.there(), rig.files()
        if running == "files":
            t = dice.choice(talks) if talks and dice.random() < 0.6 else (chain(f"{seed}/{step}", dice.randrange(1, 5)), set())
            hashes = t[0][: dice.randrange(1, len(t[0]) + 1)] if dice.random() < 0.3 else list(t[0])
            hashes = chain(f"{seed}/{step}/x", dice.randrange(0, 4), hashes)
            talk = hashes, {n for n in t[1] if n <= len(hashes)} | {len(hashes)}
            talks.append(files.say(talk, after=0))
            files.makes_room()
            files.books_are_right()
            count["others gave"] += len(rig.files()) < len(others)
            assert files.bytes() + rig.bytes() <= limit
        else:
            turns += 1
            if turns % 8 == 0:                                            # (the played server has ten places for requests, and none is given back)
                rig.start(running)
            rig.say(100 + step, dice.randrange(20, 90), after=0)
            count["files gave"] += len(files.there()) < len(mine)
            assert files.bytes() + rig.bytes() <= limit
        rig.whole()
        for t in talks:
            files.depths(t)
    assert count["files gave"] and count["others gave"], count
