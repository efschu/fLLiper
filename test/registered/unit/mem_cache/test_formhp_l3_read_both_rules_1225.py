# SPDX-License-Identifier: Apache-2.0
"""FORMHP-END-ANCHOR, the disk: ``_R6`` writes its own names and reads the pages of ``_R5`` as well (``l3_key_rule.GOOD_RULES``).

A conversation stored by the build before goes on without its beginning being computed or stored again; what is new lies under the new marker, so the build before, started again, finds what it had stored and
nothing of what came after it. The store is the real one (HiCacheFile, its evictor and journal, the launcher's look at the folder), once with the marker's module as the build before has it, once as it is."""
from __future__ import annotations

import os
import re
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.mem_cache import l3_anchor_policy as policy  # noqa: E402
from flliper.srt.mem_cache import l3_key_rule as rule  # noqa: E402
from flliper.srt.mem_cache.canonical_page_store import CanonicalPageSpec, window_for_layers  # noqa: E402
from flliper.srt.mem_cache.hicache_storage import HiCacheFile, HiCacheStorageConfig, PoolName  # noqa: E402
from flliper.srt.mem_cache.storage.file import store_journal as sj  # noqa: E402
from flliper.srt.pdflip import front_store, launcher  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

LAYERS, IDENTITY = [0, 1], "0123456789abcdef"
SPEC = CanonicalPageSpec(num_attn_layers=len(LAYERS), kv_bytes_per_token_per_attn_layer=64)
WINDOW = window_for_layers(SPEC, LAYERS, LAYERS)
STATE, INDEX = f".{PoolName.MAMBA}", f".{PoolName.QSA_INDEXER}"
KINDS = ("", STATE, INDEX)
BEFORE, TODAY = "_R5", "_R6"


def _hash(i):
    return f"{i:064x}"


def _name(i, kind="", marker=TODAY):
    return f"{_hash(i)}{kind}_Model_{IDENTITY}{marker}" + ("_0_1" if kind else "")         # (a state and an index page of this store carry the rank as well)


def _page(tag):
    return torch.full((WINDOW.spec.page_bytes,), tag, dtype=torch.uint8)


@pytest.fixture
def world(tmp_path, monkeypatch):
    for k in ("FLLIPER_PDFLIP_L3_EPOCH", "FLLIPER_PDFLIP_L3_INHERITED_SUFFIXES"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    root = tmp_path / "store" / "l3-nextflash-Model-abcdef0123"
    root.mkdir(parents=True)
    (root / "L3_IDENTITY.json").write_text("{}")
    monkeypatch.setenv("FLLIPER_HICACHE_FILE_BACKEND_STORAGE_DIR", str(root))
    monkeypatch.setenv("FLLIPER_HICACHE_ARENA_DIR", str(tmp_path / "shm"))
    monkeypatch.setenv("FLLIPER_HICACHE_ARENA_GIB", "0.001")                            # (the host's shared memory of this test, not of a server)
    (tmp_path / "shm").mkdir()
    return NS(root=root, mp=monkeypatch, said=[])


def _as_before(mp):
    """The module as the build of ``_R5`` has it."""
    mp.setattr(rule, "RULE", BEFORE)
    mp.setattr(rule, "OLD_RULES", ("_R3", "_r2", ""))
    mp.setattr(rule, "GOOD_RULES", ())
    mp.setattr(rule, "_IDENTITY", re.compile("(?<=_)([0-9a-f]{16})(_R5|_R3|_r2)?(?=_|$)"))


def _start(w, *, before=False, cap=None):
    """One start: the launcher's look at the store, then the rank's own."""
    with pytest.MonkeyPatch.context() as mp:
        if before:
            _as_before(mp)
            mp.setattr(HiCacheFile, "_former_suffixes", lambda self, shared_keys: ())               # (that build knows none)
        w.said.clear()
        w.mp.setattr(policy, "BOOK", policy.AnchorBook())                               # (another process: what the one before knew is in the store's journal)
        launcher.l3_persist_attach(w.said.append, str(w.root), False)
        return HiCacheFile(HiCacheStorageConfig(
            tp_rank=0, tp_size=1, pp_rank=0, pp_size=1, attn_cp_rank=0, attn_cp_size=1, is_mla_model=False, enable_storage_metrics=False, is_page_first_layout=False, model_name="Model",
            model_identity_hash=rule.named(IDENTITY), canonical_kv_page=WINDOW,
            extra_config={} if cap == 0 else {"max_size": str(cap or 10**9), "max_size_scope": "shared", "min_free_space": "0", "eviction_ratio": "1.0"}))


def _files(w):
    return sorted(p.stem for p in w.root.rglob("*.bin"))


def _bytes(w):
    return sum(max(p.stat().st_blocks * 512, p.stat().st_size) for p in w.root.rglob("*.bin"))


def _put(be, i, kind="", tag=0x11, t=None):
    return _put_stem(be, be._get_suffixed_key(_hash(i) + kind), tag, t)


def _put_stem(be, stem, tag=0x11, t=None):
    """A page as a writer of the store leaves it: reserved, a new file, committed."""
    body = bytes([tag]) * WINDOW.spec.page_bytes
    path = be._new_path(stem)
    be._ensure_shard_dir(path)
    assert be._evictor.reserve(stem, len(body), key=stem)
    with open(path, "wb") as f:
        f.write(body)
    if t is not None:
        os.utime(path, (t, t))
    be._evictor.commit(stem)
    return stem


def _get(be, i):
    got = be.get(_hash(i), torch.zeros(WINDOW.spec.page_bytes, dtype=torch.uint8))
    return None if got is None else int(got[0]) if bool((got == got[0]).all()) else "mixed"


def _stored_before(w, n=4):
    """What the build before left: ``n`` pages of a conversation, each with its state and its index, the first the oldest."""
    be = _start(w, before=True)
    for i in range(n):
        for k in KINDS:
            _put(be, i, k, tag=0x10 + i, t=1_700_000_000 + i)
    be._evictor._journal.sync()
    assert _files(w) == sorted(_name(i, k, BEFORE) for i in range(n) for k in KINDS)
    return be


def _journal_names(w):
    out = []
    for p in sj.journal_paths(str(w.root)):
        recs, _ = sj.parse_lines(open(p, "rb").read())
        out += [(op, stem) for _t, op, _n, stem in recs]
    return out


def test_a_conversation_goes_on_behind_a_beginning_of_the_build_before(world):
    _stored_before(world)
    was = {p.name: (p.stat().st_ino, p.read_bytes()) for p in world.root.rglob("*.bin")}
    be = _start(world)
    assert not any("orphans=" in s and "orphans=0" not in s for s in world.said), world.said
    # the beginning is found and read, page by page and in one go
    assert all(be.exists(_hash(i) + k) for i in range(4) for k in KINDS) and [_get(be, i) for i in range(4)] == [0x10, 0x11, 0x12, 0x13]
    stems = [be._get_suffixed_key(_hash(i) + k) for i in range(4) for k in KINDS]
    assert all(TODAY in s for s in stems)
    assert set(be._stat_stems(stems, use_index=False)) == set(stems)
    assert be._known_paths(stems) == [be._existing_path(s) for s in stems] and all(os.path.exists(p) for p in be._known_paths(stems)) and all(BEFORE in p for p in be._known_paths(stems))
    out = [torch.zeros(WINDOW.spec.page_bytes, dtype=torch.uint8) for _ in range(4)]
    assert be.batch_get([_hash(i) for i in range(4)], out)[0] is not None and [int(t[0]) for t in out] == [0x10, 0x11, 0x12, 0x13]
    # it is not stored again ...
    assert be.set(_hash(0), _page(0x77)) and _get(be, 0) == 0x10
    # ... and what is new lies under the marker of today
    assert be.set(_hash(4), _page(0x14))
    _put(be, 4, STATE, tag=0x14)
    assert _files(world) == sorted([*(_name(i, k, BEFORE) for i in range(4) for k in KINDS), _name(4), _name(4, STATE)])
    assert {n: (p.stat().st_ino, p.read_bytes()) for n in was for p in world.root.rglob(n)} == was, "a file of the build before was written to"
    # the books hold every file once, and none of these is one of the old that go first
    ev = be._evictor
    assert ev._total_bytes == _bytes(world) and len(ev._lru) == 14 and not ev._old_stems and set(ev._lru) == {*stems, be._get_suffixed_key(_hash(4)), be._get_suffixed_key(_hash(4) + STATE)}
    # the store's journal names files that are there
    assert {s for op, s in _journal_names(world) if op in ("C", "T")} <= set(_files(world))
    again = _start(world)
    assert [_get(again, i) for i in range(5)] == [0x10, 0x11, 0x12, 0x13, 0x14] and again._evictor._total_bytes == _bytes(world) and len(again._evictor._lru) == 14


def test_the_build_before_started_again_finds_its_own_and_nothing_of_what_came_after(world):
    _stored_before(world)
    be = _start(world)
    assert _get(be, 0) == 0x10 and be.set(_hash(4), _page(0x14)) and be.set(_hash(5), _page(0x15))
    files = _files(world)
    for step in range(3):                                                               # (the first start writes the group's record anew with its own names alone, the next ones act on it)
        old = _start(world, before=True)
        assert _files(world) == files, f"start {step} of the build before took files away: {world.said}"
        assert [_get(old, i) for i in range(6)] == [0x10, 0x11, 0x12, 0x13, None, None] and not old.exists(_hash(4))
        assert not any(TODAY in s for s in old._evictor._lru)
    # it goes on in its own way: the same page computed once more there, under its own name
    with pytest.MonkeyPatch.context() as mp:
        _as_before(mp)
        assert old.set(_hash(4), _page(0x24)) and _get(old, 4) == 0x24
    old._evictor._journal.sync()
    # and forward again: where both have a page, the present rule's is read; the other one is one of the old, counted, the first to go
    be = _start(world)
    assert [_get(be, i) for i in range(6)] == [0x10, 0x11, 0x12, 0x13, 0x14, 0x15]
    assert list(be._evictor._old_stems) == [_name(4, "", BEFORE)] and be._evictor._total_bytes == _bytes(world)
    with be._evictor._lock:
        assert be._evictor._evict_old_locked()[0] == "evicted"
    assert _name(4, "", BEFORE) not in _files(world) and _get(be, 4) == 0x14


def test_room_is_made_by_age_whatever_the_rule(world):
    """The pages of the build before are not the first to go because of their name: the one nobody read for the longest time goes, from the disk and from the books, and the journal says which FILE went."""
    _stored_before(world, n=4)
    one = _bytes(world) // 12
    be = _start(world)
    ev = be._evictor
    ev._evict_offpath = False
    ev.max_size_bytes = ev._directory_bytes_locked() + 2 * one                          # (the journals count as well) room for two more
    assert _get(be, 0) == 0x10                                                          # the oldest is read: its page is the newest now
    for i in range(20, 26):
        assert be.set(_hash(i), _page(i))
    left = set(_files(world))
    assert _name(0, "", BEFORE) in left and _name(1, "", BEFORE) not in left, "the page that was read went before one that was not"
    assert all(_name(i) in left for i in range(20, 26)), "a page of today went while older ones were left"
    assert ev._total_bytes == _bytes(world) <= 14 * one and ev.old_evicted == 0
    gone = {_name(i, k, BEFORE) for i in range(4) for k in KINDS} - left
    ended = {s for op, s in _journal_names(world) if op == "E"}
    assert gone and gone == ended, "the journal names pages, not files"
    assert not {be._evictor.indexed_name(s) for s in gone} & set(ev._lru) and set(be._kept.values()) == {f for f in left if BEFORE in f}
    # the next start finds the store as it is
    ev._journal.sync()
    again = _start(world)
    assert again._evictor._total_bytes == _bytes(world) and len(again._evictor._lru) == len(left) and _get(again, 1) is None and _get(again, 0) == 0x10


def test_an_index_page_goes_with_its_page(world):
    """The pair rule goes by the names in the server: two files of the build before are a pair, and so are one of each build."""
    be = _start(world, before=True)
    index = lambda i, marker: f"{_hash(i)}{INDEX}_Model_{IDENTITY}{marker}"             # noqa: E731 -- (in the server the index page ends as its page does)
    for i in range(3):
        _put(be, i, t=1_700_000_000 + i)
        _put_stem(be, index(i, BEFORE))
    be._evictor._journal.sync()
    be = _start(world)
    ev = be._evictor
    ev._pair_evict = True
    ev.let_go(_name(2))                                                                 # (page 2 is written anew by this one, its index page is there from the build before)
    _put(be, 2)
    assert _name(2) in _files(world) and index(2, BEFORE) in _files(world)
    with ev._lock:
        for i in (0, 2):
            assert ev._evict_one_lru_locked(only_stem=index(i, TODAY))[0] == "skipped", "an index page went in front of its page"
            assert ev._evict_one_lru_locked(only_stem=_name(i))[0] == "evicted"
    assert _files(world) == sorted([_name(1, "", BEFORE), index(1, BEFORE), _name(2, "", BEFORE)])
    assert {s for op, s in _journal_names(world) if op == "E"} == {_name(0, "", BEFORE), index(0, BEFORE), _name(2), index(2, BEFORE)}
    assert set(be._kept) == {_name(1), index(1, TODAY)} and list(ev._old_stems) == [_name(2, "", BEFORE)] and ev._total_bytes == _bytes(world)


def test_a_writer_that_does_not_know_the_page_is_there_leaves_it_alone(world):
    """The write-behind asks the shared index, which is not filled yet right behind a start. It comes with bytes of its own, finds the page complete and goes: no second file, nothing written into the first."""
    from flliper.srt.mem_cache.storage.file.pageio import load

    pio = load()
    if pio is None:
        pytest.skip("no page writer in this image")
    _stored_before(world, n=1)
    be = _start(world)
    ev, stem, n = be._evictor, _name(0), WINDOW.spec.page_bytes
    files, body = _files(world), open(be._existing_path(stem), "rb").read()
    assert ev.reserve(stem, n, key=stem)
    path = be._new_path(stem)
    mine = torch.full((n,), 0x99, dtype=torch.uint8)
    assert list(pio.write_pages([path], [n], [((0, n),)], [int(mine.data_ptr())], False)) == [2]       # (2: it was there already)
    ev.commit(stem)
    assert _files(world) == files and open(be._existing_path(stem), "rb").read() == body and stem in be._kept and _get(be, 0) == 0x10 and ev._total_bytes == _bytes(world)


@pytest.mark.parametrize("order", ["the path first", "the reservation first"])
def test_a_page_whose_file_was_put_aside_is_stored_again_under_the_name_of_today(world, order):
    """A file of the build before that turned out to be no good (its checksum, a number that is none) is moved aside; the page is computed and stored again."""
    _stored_before(world, n=2)
    be = _start(world)
    ev, stem = be._evictor, _name(0)
    os.replace(be._existing_path(stem), be._existing_path(stem) + ".csumbad706")
    if order == "the path first":
        _put(be, 0, tag=0x55)
    else:
        assert ev.reserve(stem, WINDOW.spec.page_bytes, key=stem)
        path = be._new_path(stem)
        assert TODAY in path
        open(path, "wb").write(b"\x55" * WINDOW.spec.page_bytes)
        ev.commit(stem)
    assert stem not in be._kept and _get(be, 0) == 0x55 and _name(0) in _files(world) and _name(0, "", BEFORE) not in _files(world)
    assert ev._total_bytes == _bytes(world) and not ev._old_stems and _get(be, 1) == 0x11


def test_a_file_that_is_gone_is_a_miss_and_leaves_no_name_behind(world):
    _stored_before(world, n=2)
    be = _start(world)
    stem = _name(0)
    os.unlink(be._existing_path(stem))
    assert _get(be, 0) is None and not be.exists(_hash(0)) and be._evictor.forget([stem]) == 1 and stem not in be._kept and be._evictor._total_bytes == _bytes(world)
    assert ("E", _name(0, "", BEFORE)) in _journal_names(world)
    assert be.set(_hash(0), _page(0x66)) and _name(0) in _files(world) and _get(be, 0) == 0x66


def test_the_shared_index_is_asked_for_pages_and_filled_with_them(world):
    """The store's own index on the disk names files; the one in shared memory, which the front and the scheduler ask, names pages."""
    _stored_before(world, n=3)
    be = _start(world)
    be.set(_hash(9), _page(9))
    got = []
    assert be._l3p_seed_index(NS(add=got.extend, path="-")) == 9                         # (what this start wrote is told by the evictor as it lands)
    assert set(got) == {_name(i, k) for i in range(3) for k in KINDS}
    assert front_store.shared_suffix(str(world.root))[0] == f"_Model_{IDENTITY}{TODAY}"
    assert front_store.store_components(str(world.root), f"_Model_{IDENTITY}{TODAY}_0_1") == {STATE[1:], INDEX[1:]}  # (all of these lie in files of the build before)


def test_another_look_at_the_folder_keeps_the_names(world):
    _stored_before(world, n=3)
    be = _start(world)
    ev, kept = be._evictor, dict(be._kept)
    assert len(kept) == 9 and be._kept is ev.kept
    world.mp.setattr(ev, "_journal_reader", None)                                       # (the walk, not the journals)
    ev.rescan()
    assert be._kept == kept and [_get(be, i) for i in range(3)] == [0x10, 0x11, 0x12] and ev._total_bytes == _bytes(world)
    ev.clear()
    assert not be._kept


def test_a_store_without_a_cap_reads_them_too(world):
    _stored_before(world, n=2)
    be = _start(world, cap=0)
    assert not be._evictor._eviction_enabled and [_get(be, i) for i in range(2)] == [0x10, 0x11]
    assert be.set(_hash(1), _page(0x33)) and _get(be, 1) == 0x11 and be.set(_hash(3), _page(0x13)) and _name(3) in _files(world)


def test_a_checkpoint_keeps_its_page_under_either_name(world):
    _stored_before(world, n=2)
    be = _start(world)
    ev = be._evictor
    ev._pins = NS(is_pinned=lambda stem: stem == _name(0, "", BEFORE))                  # pinned by the build before
    with ev._lock:
        assert ev._evict_one_lru_locked(only_stem=_name(0))[0] == "skipped" and ev._evict_one_lru_locked(only_stem=_name(1))[0] == "evicted"
    assert _get(be, 0) == 0x10 and _get(be, 1) is None


def test_only_the_rule_named_good_is_read(world):
    """The rules before that one stay unread, the reason they are old stands."""
    with pytest.MonkeyPatch.context() as mp:
        _as_before(mp)
        mp.setattr(rule, "RULE", "_r2")
        mp.setattr(rule, "OLD_RULES", ("",))
        mp.setattr(rule, "_IDENTITY", re.compile("(?<=_)([0-9a-f]{16})(_r2)?(?=_|$)"))
        launcher.l3_persist_attach(world.said.append, str(world.root), False)
        older = HiCacheFile(HiCacheStorageConfig(
            tp_rank=0, tp_size=1, pp_rank=0, pp_size=1, attn_cp_rank=0, attn_cp_size=1, is_mla_model=False, enable_storage_metrics=False, is_page_first_layout=False, model_name="Model",
            model_identity_hash=rule.named(IDENTITY), canonical_kv_page=WINDOW, extra_config={"max_size": "1000000000", "max_size_scope": "shared", "min_free_space": "0"}))
        _put(older, 0, tag=0x01)
        older._evictor._journal.sync()
    be = _start(world)
    assert _files(world) == [_name(0, "", "_r2")] and _get(be, 0) is None and not be._kept and list(be._evictor._old_stems) == [_name(0, "", "_r2")]
