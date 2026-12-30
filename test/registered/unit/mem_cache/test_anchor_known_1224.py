# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (FORMHP-ANCHOR-KNOWN): nobody waits for the disk to say that a state is not there when the directories in memory have said so.

On the metal every follow-up question was held for the read of a recurrent state at the point where an earlier turn had branched off. No turn ended there, none was ever
written; the server knew it (held=0 on the line) and asked the disk all the same, 0.5 to 8 ms, and saw the answer a pass later: 15 to 50 ms alone, 244 beside other sessions. 118 of 118 such answers in five logs
were what the directories had said.

The real tree and flow over stub nodes (the harness of test_anchor_async_read_linec_1112), the real stem index with its seed."""
import os
import shutil
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

import test_anchor_async_read_linec_1112 as A
import test_anchor_l3_resume_1101 as R
from flliper.srt.environ import envs
from flliper.srt.mem_cache import anchor_async_read as aar
from flliper.srt.mem_cache import hicache_storage as hs
from flliper.srt.mem_cache.storage.file import l3_index as l3
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)


def _world(monkeypatch, directory, whole=True, secured=()):
    """Five pages of a text in the tree, a node a page; ``directory`` = the hashes the arena's and the disk's directories name, the disk itself holds the same."""
    monkeypatch.setattr(aar, "_HUNG", [False])
    monkeypatch.setattr(aar, "STATS", {"submitted": 0, "ok": 0, "miss": 0, "abandoned": 0, "ms_sum": 0.0, "ms_max": 0.0})
    monkeypatch.delenv(aar.ENV_KNOWN, raising=False)
    store = A._GateStore(directory)
    store.l3_index_whole = lambda: whole
    t, nodes = R._tree(monkeypatch, store, [(i, False) for i in range(1, 6)])
    for i in secured:
        nodes[i - 1].pdflip_anchor_secured = True
    t.ongoing_prefetch = {}
    t.__dict__["_aor_async_armed"] = True
    asked = []
    t._pdflip_mamba_pool = lambda: types.SimpleNamespace(anchor_held=lambda h: asked.append(h) or h in directory)
    req = R._req(5 * R.PAGE, sad=0, rid="ab45bc67")
    req.mamba_branching_seqlen = 5 * R.PAGE
    return store, t, nodes, req, asked


def _ask(t, req):
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        got = t.pdflip_anchor_only_read(req)
        return got, A._pass(t, req)[1]


def test_what_no_directory_names_holds_nobody(monkeypatch, caplog):
    store, t, _nodes, req, asked = _world(monkeypatch, directory=())
    with caplog.at_level("INFO"):
        assert _ask(t, req) == (0, False)                                          # nothing attached, nothing held
    assert store.threads == [] and "p4" in asked                                       # the disk was not asked, the directories were
    assert "FORMHP-ANCHOR-KNOWN n=1 rid=ab45bc67 depth=320: neither the arena's nor the disk's directory names a state there" in caplog.text
    assert req._rp_anchor == ("match", "branch_point_never_anchored", 320, 0)          # the re-prefill line still names its cause
    assert not req.__dict__.get("_aor_jobs") and not t.__dict__.get("_aor_pending")


def test_the_state_above_it_is_read_at_once(monkeypatch):
    """The point where the turns part has none, the turn's end a page above has: that read starts in the same pass, not one pass later."""
    store, t, nodes, req, _asked = _world(monkeypatch, directory=("p3",), secured=(4,))
    assert _ask(t, req) == (0, True)                                               # held, for a read that finds something
    store.gate.set()
    assert A._wait_done(req) and store.threads == ["anchor-async-read"]
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        got, held = A._pass(t, req)
    assert (got, held) == (4 * R.PAGE, False) and nodes[3].component_data[ComponentType.MAMBA].host_value is not None
    assert len(store.threads) == 1


def _raises():
    raise RuntimeError("the index went away")


@pytest.mark.parametrize("doubt", ["the index is being filled", "the index went away", "a store without the question", "no index", "a state was secured here", "this server wrote one", "switched off"])
def test_in_doubt_the_disk_is_asked(monkeypatch, doubt):
    store, t, nodes, req, _asked = _world(monkeypatch, directory=(), whole=doubt != "the index is being filled")
    if doubt == "the index went away":
        store.l3_index_whole = _raises
    elif doubt == "a store without the question":
        del store.l3_index_whole
    elif doubt == "no index":
        t._pdflip_mamba_pool = lambda: types.SimpleNamespace(anchor_held=lambda h: None)
    elif doubt == "a state was secured here":
        nodes[4].pdflip_anchor_secured = True
    elif doubt == "this server wrote one":
        t.__dict__["_s109r_written"] = {"p4"}
    elif doubt == "switched off":
        monkeypatch.setenv(aar.ENV_KNOWN, "0")
    assert _ask(t, req) == (0, True)
    store.gate.set()
    assert A._wait_done(req) and store.threads == ["anchor-async-read"]
    assert not aar.STATS.get("known_absent")


def test_a_state_the_directory_names_is_read(monkeypatch):
    store, t, nodes, req, _asked = _world(monkeypatch, directory=("p4",))
    assert _ask(t, req) == (0, True)
    store.gate.set()
    assert A._wait_done(req)
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        assert A._pass(t, req) == (5 * R.PAGE, False)
    assert nodes[4].component_data[ComponentType.MAMBA].host_value is not None


# -- when is the index whole --------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def store(tmp_path, monkeypatch):
    if shutil.which("gcc") is None:
        pytest.skip("needs gcc")
    root = tmp_path / "store"
    root.mkdir()
    for i in range(3):
        (root / f"{i:064x}.mamba_M.bin").write_bytes(b"\x01" * 4096)
    be = object.__new__(hs.HiCacheFile)
    be.file_path = str(root)
    be._arena_dir = lambda: str(tmp_path / "arena")
    be._evictor = types.SimpleNamespace(forget=lambda gone: None)
    be._iter_existing_files = lambda: ((p.name[:-4], p.stat()) for p in sorted(root.glob("*.bin")))
    monkeypatch.delenv("FLLIPER_PDFLIP_L3_PERSIST", raising=False)
    monkeypatch.setattr("flliper.srt.mem_cache.storage.file.store_journal.enabled", lambda: False)
    started = []
    monkeypatch.setattr(hs.threading, "Thread", lambda target, args, name, daemon: types.SimpleNamespace(start=lambda: started.append((target, args))))
    return be, started


def test_an_index_is_whole_when_its_seed_is_through(store):
    be, started = store
    assert not be.l3_index_whole()
    idx = be._l3_index()
    assert idx is not None and not be.l3_index_whole()                                 # empty, and a store of earlier boots beside it
    (seed, args), = started
    seed(*args)
    assert be.l3_index_whole() and be.l3_listed([f"{2:064x}.mamba_M", "nowhere"]) == [True, False]


def test_a_seed_that_breaks_off_leaves_it_in_doubt(store):
    be, started = store

    def torn():
        yield f"{0:064x}.mamba_M", None
        raise OSError("the walk broke off")

    be._iter_existing_files = torn
    be._l3_index()
    (seed, args), = started
    seed(*args)
    assert not be.l3_index_whole()


def test_a_store_of_this_boot_alone_is_whole_at_once_and_a_joined_index_never(store, monkeypatch):
    be, started = store
    monkeypatch.setenv("FLLIPER_PDFLIP_L3_PERSIST", "0")
    be._l3_index()
    assert be.l3_index_whole() and not started
    other = object.__new__(hs.HiCacheFile)
    other.file_path, other._arena_dir, other._evictor = be.file_path, be._arena_dir, types.SimpleNamespace()
    assert other._l3_index() is not None and not other._l3_index().created and not other.l3_index_whole()
