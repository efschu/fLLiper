# SPDX-License-Identifier: Apache-2.0
"""FORMHP-END-ANCHOR, the disk: what a server of before the rule stored is not read any more, and nobody takes it away.

Pages computed behind a state that had read 64 tokens twice are wrong under the right key, nothing in the file says so, and a page that is there is not written again. So every file has a new name
(``mem_cache/l3_key_rule.py``). The old ones stay: no start removes them, neither the new server's nor an old one's after it; they count against the cap and go first, one by one.
The same once more for ``_R3``, with two kinds of servers before it: the ones without a marker and the ones of ``_r2``, whose launcher rewrites every ``_r<number>`` it meets. (``_R6`` reads what ``_R5``
stored: test_formhp_l3_read_both_rules_1225.)

The store here is made by the real constructor over a directory an "old" server filled: the same constructor under the old rule. The start of the launcher is its own functions."""
from __future__ import annotations

import inspect
import json
import logging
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
from flliper.srt.pdflip import front_store, l3_root_cap, launcher  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

LAYERS, IDENTITY = [0, 1], "0123456789abcdef"
SPEC = CanonicalPageSpec(num_attn_layers=len(LAYERS), kv_bytes_per_token_per_attn_layer=64)
WINDOW = window_for_layers(SPEC, LAYERS, LAYERS)
KINDS = ("", f".{PoolName.MAMBA}", f".{PoolName.QSA_INDEXER}", f".{PoolName.DRAFT}")


def _hash(i):
    return f"{i:064x}"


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


def _as_r2(mp):
    """The module as a server of the rule ``_r2`` has it (8d960193ea): its launcher puts its own markers in the place of every ``_r<number>`` of a record and keeps no other form of a name."""
    ident = re.compile(r"(?<=_)([0-9a-f]{16})(_r[0-9]+)?(?=_|$)")
    mp.setattr(rule, "RULE", "_r2")
    mp.setattr(rule, "OLD_RULES", ("",))
    mp.setattr(rule, "_IDENTITY", ident)
    mp.setattr(rule, "of_every_rule", lambda suffixes: tuple(dict.fromkeys(ident.sub(lambda m, r=r: m[1] + r, x) for x in suffixes if x for r in ("_r2", ""))))


def _as_r3(mp):
    """The module as a server of the rule ``_R3`` has it (f4c43fd458)."""
    mp.setattr(rule, "RULE", "_R3")
    mp.setattr(rule, "OLD_RULES", ("_r2", ""))
    mp.setattr(rule, "GOOD_RULES", ())
    mp.setattr(rule, "_IDENTITY", re.compile("(?<=_)([0-9a-f]{16})(_R3|_r2)?(?=_|$)"))


def _start(w, *, old=False, cap=None):
    """One boot: the launcher's look at the store, then the rank's own. ``old``: True = a server from before the rule (its names carry no marker, and its launcher knows of none), "_r2" = one of that rule."""
    with pytest.MonkeyPatch.context() as mp:
        if old == "_r2":
            _as_r2(mp)
        elif old == "_R3":
            _as_r3(mp)
        elif old:
            mp.setattr(rule, "of_every_rule", lambda suffixes: tuple(dict.fromkeys(x for x in suffixes if x)))     # (its ``l3_registered_suffixes``: the records' names as they are)
        if old:
            mp.setattr(HiCacheFile, "_former_suffixes", lambda self, shared_keys: ())               # (none of them writes down what shapes before it wrote)
        w.said.clear()
        w.mp.setattr(policy, "BOOK", policy.AnchorBook())                               # (another process: what the one before knew is in the store's journal)
        launcher.l3_persist_attach(w.said.append, str(w.root), False)
        be = HiCacheFile(HiCacheStorageConfig(
            tp_rank=0, tp_size=1, pp_rank=0, pp_size=1, attn_cp_rank=0, attn_cp_size=1, is_mla_model=False, enable_storage_metrics=False, is_page_first_layout=False, model_name="Model",
            model_identity_hash=IDENTITY if old is True else rule.named(IDENTITY), canonical_kv_page=WINDOW, extra_config={"max_size": str(cap or 10**9), "max_size_scope": "shared", "min_free_space": "0", "eviction_ratio": "1.0"}))
    return be


def _files(w):
    return sorted(p.name for p in w.root.rglob("*.bin"))


def _unknown(w):
    """The start that was just made has met files whose ending is on no record. Today's leaves them where they are; a server of a build before 29.12. removes them."""
    return any("orphans=" in s and "orphans=0" not in s for s in w.said)


def _name(h, kind, marker):
    return f"{h}{kind}_Model_{IDENTITY}{marker}.bin"


def _fill_old(w, n=4, size=4096):
    """What an old server left: pages of every kind under the keys of ``n`` prefixes, the first the oldest."""
    be = _start(w, old=True)
    for i in range(n):
        for k in KINDS:
            stem = f"{_hash(i)}{k}_Model_{IDENTITY}"
            be._ensure_shard_dir(be._sharded_path(stem))
            with open(be._sharded_path(stem), "wb") as f:
                f.write(b"\x11" * size)
            os.utime(be._sharded_path(stem), (1_700_000_000 + i, 1_700_000_000 + i))
            if be._evictor._journal is not None:
                be._evictor._journal.write("C", 1_700_000_000 + i, size, stem)
    if be._evictor._journal is not None:
        be._evictor._journal.sync()
    assert _files(w) == sorted(_name(_hash(i), k, "") for i in range(n) for k in KINDS)
    return be


def _page(tag):
    return torch.full((WINDOW.spec.page_bytes,), tag, dtype=torch.uint8)


def test_a_start_over_an_old_store_removes_nothing_and_reads_nothing(world):
    """New, new, then back to the old server for two starts (the first writes the group's record anew with its own names alone, the second acts on it), and the new one again: every file of both is there."""
    _fill_old(world)
    assert _start(world).set(_hash(50), _page(0x50))
    before = _files(world)
    assert len(before) == 17
    for step, old in (("the second start", False), ("an old server again", True), ("the old server's second start", True), ("its third", True), ("and the new one", False), ("once more", False)):
        be = _start(world, old=old)
        assert _files(world) == before and not _unknown(world), f"{step} took files away: {world.said}"
        if not old:
            assert len(be._evictor._lru) == len(before), f"{step}: files outside the index are outside the cap"
            assert not any(be.exists(_hash(i) + k) for i in range(4) for k in KINDS), "an old page is found"
            assert be.get(_hash(0), torch.zeros(WINDOW.spec.page_bytes, dtype=torch.uint8)) is None
            assert bool((be.get(_hash(50), torch.zeros(WINDOW.spec.page_bytes, dtype=torch.uint8)) == 0x50).all())
            assert be._evictor._total_bytes == sum(max(p.stat().st_blocks * 512, p.stat().st_size) for p in world.root.rglob("*.bin"))
    assert not list(world.root.parent.glob("*.revoked"))


@pytest.mark.parametrize("marker", ["_R6", "_r6"])
def test_going_back_over_both_rules_takes_nothing_away(world, marker):
    """The way back in operation: this server, then one of the rule before, then one from before any rule, each started three times (the first start writes its own names alone, the next one acts on
    them), and forward again. ``_r6`` would have been the marker one would think of: the server of ``_r2`` reads it as its own kind, and its start removes every file under it."""
    world.mp.setattr(rule, "RULE", marker)
    world.mp.setattr(rule, "_IDENTITY", re.compile("(?<=_)([0-9a-f]{16})(" + marker + "|_r2)?(?=_|$)"))
    _fill_old(world, n=2)
    assert _start(world, old="_r2").set(_hash(60), _page(0x60)) and _start(world).set(_hash(70), _page(0x70))
    before = _files(world)
    assert [sum(f.endswith(f"_{IDENTITY}{m}.bin") for f in before) for m in ("", "_r2", marker)] == [8, 1, 1]
    kept = True
    for old in ("_r2", "_r2", "_r2", True, True, True, "_r2", "_r2", False, False):
        be = _start(world, old=old)
        assert _files(world) == before
        kept = kept and not _unknown(world)
        if kept and not old:
            assert len(be._evictor._lru) == len(before) and be.exists(_hash(70)) and not be.exists(_hash(60)) and not be.exists(_hash(0))
    assert kept is (marker == "_R6"), _files(world)


def test_what_the_rule_before_both_stored_is_not_read_and_neither_start_takes_the_others_files(world):
    """``_R3`` was in operation: its pages stay and go first, this server reads none of them; a start of that one in between takes nothing of this one's away and reads none of it."""
    assert _start(world, old="_R3").set(_hash(60), _page(0x60))
    assert _start(world).set(_hash(70), _page(0x70))
    before = _files(world)
    assert [sum(f.endswith(f"_{IDENTITY}{m}.bin") for f in before) for m in ("_R3", rule.RULE)] == [1, 1]
    for old in ("_R3", "_R3", "_R3", False, False, "_R3", False):
        be = _start(world, old=old)
        assert _files(world) == before and not _unknown(world) and be.exists(_hash(60)) is bool(old) and be.exists(_hash(70)) is not bool(old)


def test_the_page_computed_again_lies_beside_the_old_one_and_is_the_one_that_is_read(world):
    """The same key, another content: before, the page that was there stayed and the new one was thrown away."""
    _fill_old(world)
    be = _start(world)
    assert be.set(_hash(0), _page(0x42))
    assert _name(_hash(0), "", "") in _files(world) and _name(_hash(0), "", rule.RULE) in _files(world)
    got = be.get(_hash(0), torch.zeros(WINDOW.spec.page_bytes, dtype=torch.uint8))
    assert got is not None and bool((got == 0x42).all())
    again = _start(world)                                                              # ... and behind the next start
    got = again.get(_hash(0), torch.zeros(WINDOW.spec.page_bytes, dtype=torch.uint8))
    assert got is not None and bool((got == 0x42).all()) and not again.exists(_hash(1))


@pytest.mark.parametrize("kind", KINDS, ids=["kv", "state", "index", "draft"])
def test_every_kind_of_file_has_the_marker(world, kind):
    be = _start(world)
    assert f"_{IDENTITY}{rule.RULE}" in be._get_suffixed_key(_hash(7) + kind) and f"_{IDENTITY}{rule.RULE}" in be._get_component_key(_hash(7), kind[1:] or None)
    assert all(f"_{IDENTITY}{rule.RULE}" in s for s in be._group_scan_suffixes())
    assert be._old_scan_suffixes() == tuple(s.replace(rule.RULE, r) for r in ("_R5", "_R3", "_r2", "_RX", "") for s in be._group_scan_suffixes())


def test_the_server_gives_its_store_the_marked_identity():
    """The one place the names' identity comes from in operation, and what every backend gets."""
    from flliper.srt.managers import cache_controller as cc

    src = inspect.getsource(cc.HiCacheController._generate_storage_config)
    made, marked, given = src.index("canonical_identity_hash_for("), src.index("model_identity_hash = l3_key_rule.named(model_identity_hash)"), src.index("model_identity_hash=model_identity_hash")
    assert made < marked < given
    assert rule.named(IDENTITY) == IDENTITY + "_R6" and rule.named(None) is None and rule.named("") == ""
    assert rule.older(IDENTITY + "_R6") == (IDENTITY + "_R5", IDENTITY + "_R3", IDENTITY + "_r2", IDENTITY + "_RX", IDENTITY) and rule.older(IDENTITY) == ()
    assert rule.still_good(IDENTITY + "_R6") == (IDENTITY + "_R5",) and rule.still_good(IDENTITY) == ()


def test_the_old_ones_go_first_and_one_by_one(world):
    """Room for ten files, sixteen old ones there: a new page takes one old file (with its index page) at a time, the oldest first; no new page goes while an old one is left."""
    _fill_old(world, n=4)
    size = os.stat(next(world.root.rglob("*.bin"))).st_blocks * 512 or 4096
    be = _start(world, cap=16 * max(size, 4096))
    ev = be._evictor
    ev._pair_evict = True
    n_old = lambda: sum(not f.endswith(rule.RULE + ".bin") for f in _files(world))  # noqa: E731
    left, news = [n_old()], []
    for i in range(100, 112):
        assert be.set(_hash(i), _page(i % 256))
        news.append(_name(_hash(i), "", rule.RULE))
        left.append(n_old())
        assert set(news) <= set(_files(world)), "a page of today went while old ones were left"
        if left[-1] == 0:
            break
    steps = [a - b for a, b in zip(left, left[1:])]
    assert max(steps) <= 2 and sum(steps) > 0, f"not one by one: {left}"
    gone = {f.split("_Model_")[0].split(".")[0] for f in (_name(_hash(i), k, "") for i in range(4) for k in KINDS) if f not in _files(world)}
    assert _hash(0) in gone, "the oldest first"
    assert ev.old_evicted > 0 and ev._total_bytes <= 16 * max(size, 4096)


def test_the_states_book_knows_the_new_file_only(world):
    """The order of the states goes by their hash alone: an old state of the same place neither stands in for the new one nor takes it out of the book when it goes."""
    be = _fill_old(world, n=2)
    be = _start(world)
    ev = be._evictor
    book = ev._anchor_book
    if book is None:
        pytest.skip("no order of the states in this build")
    assert _hash(0) not in book
    stem = be._get_suffixed_key(f"{_hash(0)}.{PoolName.MAMBA}")
    book.note(_hash(0), 3328)
    with ev._lock:
        assert ev._evict_one_lru_locked(only_stem=f"{_hash(0)}.{PoolName.MAMBA}_Model_{IDENTITY}")[0] == "evicted"
    assert _hash(0) in book and stem not in ev._lru
    assert ev._anchor_accounting_locked()["state_entries"] == 1                         # the other old one: counted, asked nobody


def test_the_front_asks_for_the_present_names(world):
    _fill_old(world)
    _start(world)
    rec = json.loads((world.root / "L3_SUFFIXES.D.json").read_text())["suffixes"]
    assert f"_Model_{IDENTITY}{rule.RULE}" in rec and f"_Model_{IDENTITY}" in rec       # (an old launcher would take what the record does not name for an orphan)
    assert front_store.shared_suffix(str(world.root))[0] == f"_Model_{IDENTITY}{rule.RULE}"
    _start(world, old=True)                                                             # a server from before the rule: its front takes what every record names, and finds its own
    assert json.loads((world.root / "L3_SUFFIXES.D.json").read_text())["suffixes"] == [f"_Model_{IDENTITY}_0_1", f"_Model_{IDENTITY}"]
    assert front_store.shared_suffix(str(world.root))[0] == f"_Model_{IDENTITY}"
    assert {f"_Model_{IDENTITY}", f"_Model_{IDENTITY}{rule.RULE}"} <= set(launcher.l3_registered_suffixes(str(world.root)))


def test_the_front_finds_the_present_names_behind_a_server_of_the_rule_before(world):
    """That one leaves a second record of its own, and the front takes what every record names."""
    be = _start(world, old="_r2")
    assert be is not None and sorted(p.name for p in world.root.glob("L3_SUFFIXES.*")) == ["L3_SUFFIXES.D.json", "L3_SUFFIXES.D_r2.json"]
    _start(world)
    assert front_store.shared_suffix(str(world.root))[0] == f"_Model_{IDENTITY}{rule.RULE}"
    _start(world, old="_r2")
    with pytest.MonkeyPatch.context() as mp:
        _as_r2(mp)
        assert front_store.shared_suffix(str(world.root))[0] == f"_Model_{IDENTITY}_r2"
    _start(world)
    assert front_store.shared_suffix(str(world.root))[0] == f"_Model_{IDENTITY}{rule.RULE}"


def test_without_a_record_nothing_is_known(world):
    assert launcher.l3_registered_suffixes(str(world.root)) is None
    old, r2, r3, r5, locked, new = (f"_M-r2_{IDENTITY}{m}_0_1" for m in ("", "_r2", "_R3", "_R5", "_RX", "_R6"))    # (the marker stands behind the identity, a model's name may look like it)
    assert rule.of_every_rule([old, new, ""]) == (new, r5, r3, r2, locked, old) == rule.of_every_rule([old]) == rule.of_every_rule([r2]) == rule.of_every_rule([r3]) and rule.of_every_rule(["_M_0_1"]) == ("_M_0_1",)
    later = f"_M-r2_{IDENTITY}_r9_0_1"                                                   # (a marker nobody knows yet: its name stays as it stands)
    assert later in rule.of_every_rule([later])
    assert rule.present([old, r2, r3, r5, locked, new]) == (new,) and rule.present([old]) == (old,)
    assert rule.read_under(new) == (new, r5) and rule.read_under("_M_0_1") == ("_M_0_1",)


@pytest.mark.parametrize("kind", ("", f".{PoolName.MAMBA}", f".{PoolName.QSA_INDEXER}"), ids=["kv", "state", "index"])
def test_the_name_of_a_file_nobody_may_read_again(kind):
    """The marker stands where every rule's stands, whatever rule the file had; a second file of the same page is told apart behind the hash."""
    name = lambda x, m: f"{_hash(7)}{x}{kind}_M-r2_{IDENTITY}{m}_0_1"                      # noqa: E731
    assert {rule.locked(name("", m)) for m in ("_R6", "_R5", "_R3", "_r2", "")} == {name("", "_RX")}
    assert [rule.locked(name("", "_R6"), n) for n in (1, 2)] == [name(".x1", "_RX"), name(".x2", "_RX")]
    assert rule.locked("page_M") == "page_M_RX"                                          # (a store whose names carry no identity)
    assert name("", "_RX").endswith(rule.of_every_rule([f"_M-r2_{IDENTITY}_R6_0_1"])) and not name("", "_RX").endswith(rule.read_under(f"_M-r2_{IDENTITY}_R6_0_1"))


# ---------------------------------------------------------------------------------------------------------------------------------- the cap over all stores
def test_no_start_removes_a_folder_of_its_own_model(tmp_path):
    root = tmp_path / "all"
    mk = lambda n, kb: (os.makedirs(root / n), (root / n / "a.bin").write_bytes(b"x" * kb * 1024), os.utime(root / n, (1, 1)), os.utime(root / n / "a.bin", (1, 1)))  # noqa: E731
    mk("l3-nextflash-Model-1111111111", 300)
    mk("l3-nextflash-Model-2222222222", 10)
    from flliper.srt.pdflip import launcher as L

    ident = {"profile": "nextflash", "model_path": "/m/Other"}                          # (another model's: only with the identity file that gives it its name)
    other = L.l3_persist_dir_name(ident)
    mk(other, 200)
    (root / other / L.L3_IDENTITY_FILE).write_text(json.dumps(ident)), os.utime(root / other, (1, 1))
    said = []
    res = l3_root_cap.enforce_root_cap(str(root), str(root / "l3-nextflash-Model-2222222222"), 100 * 1024, said.append, cap_bytes=200 * 1024, min_age=0.0)
    assert sorted(os.listdir(root)) == ["l3-nextflash-Model-1111111111", "l3-nextflash-Model-2222222222"]
    assert [os.path.basename(p) for p, _ in res.evicted] == [other] and not res.satisfied
    assert any("l3-nextflash-Model-1111111111" in s and "decide by hand" in s for s in said)


def test_the_total_since_24_12(monkeypatch):
    monkeypatch.delenv(l3_root_cap.ENV_CAP_GB, raising=False)
    assert l3_root_cap.cap_gb() == 280.0


def test_the_line_of_the_start_names_the_old_files(world, caplog):
    _fill_old(world)
    with caplog.at_level(logging.INFO):
        _start(world)
    assert any("16 files from before the present rule" in r.getMessage() for r in caplog.records)
