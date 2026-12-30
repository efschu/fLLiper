# SPDX-License-Identifier: Apache-2.0
"""A long prompt's pieces go up to the host cache pass by pass (``claim_bulk_noroom``). A cache that had no room for the chain's first piece is asked for that one alone the next time: the refusal is the
same, the names of all the pages behind it are not made for it.

Real are the arena (its C library on a file), the pool's claim and the store's names; each case is held against a pool that asks for the whole chain every time, as it was."""
from __future__ import annotations

import importlib.util
import os
import pathlib
import shutil
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.mem_cache import hicache_storage as hs
from flliper.srt.mem_cache.pool_host import arena_pool as ap
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc (real C arena)")

_spec = importlib.util.spec_from_file_location("_k2b_for_full_claim", pathlib.Path(__file__).with_name("test_k2b_chunk_publish_1102.py"))
KB = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = KB
_spec.loader.exec_module(KB)

SLOTS, PAGES = 100, 32


class Cache:
    """An arena of 100 pages and the pool that claims in it."""

    def __init__(self, path, monkeypatch, asks_all=False):
        path.mkdir()
        self.rig, self.asks_all, self.calls = KB.Rig(path, monkeypatch, slots=SLOTS), asks_all, []
        self.arena, self.pool = self.rig.arena, self.rig.pool
        self.others = []

    def full_but(self, free):
        """Others' pages take the arena up to ``free`` slots."""
        have = self.arena.stats()
        n = SLOTS - have["complete"] - have["claimed"] - free
        if n > 0:
            got = self.arena.claim_slots([f"other-{len(self.others)}-{i}" for i in range(n)], [KB.SLOT_BYTES] * n)
            self.arena.complete_slots([s for s, _st, _g in got], [g for _s, _st, g in got], [(0, KB.SLOT_BYTES)])
            self.others += [s for s, _st, _g in got]
        elif n < 0:
            self.arena.free_slots(self.others[n:])
            del self.others[n:]

    def claim(self, chain, monkeypatch):
        if self.asks_all:
            self.pool.__dict__.pop("_bulk_refused", None)
        real = ap._host_write_claim_np
        with monkeypatch.context() as m:
            m.setattr(ap, "_host_write_claim_np", lambda a, stems, totals: self.calls.append(len(stems)) or real(a, stems, totals))
            return self.pool.claim_bulk_noroom(chain)


@pytest.fixture
def two(tmp_path, monkeypatch):
    new, old = Cache(tmp_path / "new", monkeypatch), Cache(tmp_path / "old", monkeypatch, asks_all=True)
    yield new, old
    new.rig.close()
    old.rig.close()


def _chain(name, items, pages=PAGES):
    return [[f"{name}-{j}-{i}" for i in range(pages)] for j in range(items)]


def _same(new, old, chain, monkeypatch):
    """Both are asked; the answers, what is pending and the arena's own count are the same. -> the answer, how many pages the new way named."""
    del new.calls[:]
    a, b = new.claim(chain, monkeypatch), old.claim(chain, monkeypatch)
    assert [x is None for x in a] == [x is None for x in b] and [None if x is None else x.numel() for x in a] == [None if x is None else x.numel() for x in b]
    assert new.arena.stats() == {**old.arena.stats()} and int(new.pool._pending_mask.sum()) == int(old.pool._pending_mask.sum())
    ids = torch.cat([x for x in a if x is not None]) if any(x is not None for x in a) else torch.empty(0)
    assert ids.unique().numel() == ids.numel(), "no page twice"
    return [x is not None for x in a], list(new.calls)


def test_a_full_cache_is_asked_for_the_first_piece_alone(two, monkeypatch):
    for c in two:
        c.full_but(10)
    seen = [_same(*two, _chain("p", n), monkeypatch) for n in (3, 4, 5, 6)]              # the chain grows by a piece a pass, as a prompt's does
    assert all(got == [False] * n for (got, _), n in zip(seen, (3, 4, 5, 6)))
    assert [calls for _, calls in seen] == [[3 * PAGES], [PAGES], [PAGES], [PAGES]]
    assert two[0].arena.stats()["claimed"] == 0, "nothing of a refused claim stays"


def test_room_again_and_the_whole_chain_goes_up_at_once(two, monkeypatch):
    for c in two:
        c.full_but(10)
    _same(*two, _chain("p", 3), monkeypatch)
    for c in two:
        c.full_but(3 * PAGES)
    assert _same(*two, _chain("p", 3), monkeypatch) == ([True] * 3, [PAGES, 2 * PAGES])
    for c in two:
        c.full_but(0)
        c.others and c.full_but(0)
    assert _same(*two, _chain("q", 2, 1), monkeypatch)[1] == [2], "the last claim had room: one call for all, as ever"


def test_room_for_some_of_it(two, monkeypatch):
    for c in two:
        c.full_but(10)
    _same(*two, _chain("p", 3), monkeypatch)
    for c in two:
        c.full_but(PAGES + 5)
    assert _same(*two, _chain("p", 3), monkeypatch) == ([True, False, False], [PAGES, 2 * PAGES])
    assert _same(*two, _chain("p", 3)[1:], monkeypatch) == ([False, False], [PAGES]), "what is left of the chain was refused: its first piece alone"


def test_a_chain_whose_first_piece_fits_is_never_split(two, monkeypatch):
    for c in two:
        c.full_but(PAGES + 5)
    assert _same(*two, _chain("p", 3), monkeypatch) == ([True, False, False], [3 * PAGES])
    assert _same(*two, _chain("r", 1, 2), monkeypatch) == ([True], [2])


def test_pages_somebody_else_wrote_are_no_new_ones(two, monkeypatch):
    """The first piece is in a full arena already, complete: it is taken, the rest is refused."""
    chain = _chain("p", 3)
    for c in two:
        stems = c.pool._stems(chain[0])
        got = c.arena.claim_slots(stems, [KB.SLOT_BYTES] * PAGES)
        c.arena.complete_slots([s for s, _st, _g in got], [g for _s, _st, g in got], [(0, KB.SLOT_BYTES)])
        c.full_but(4)
    _same(*two, _chain("x", 2), monkeypatch)                                             # refused
    assert _same(*two, chain, monkeypatch) == ([True, False, False], [PAGES, 2 * PAGES])


@pytest.mark.parametrize("key", ["ab12", "ab12.draft", "ab12.draft-dflash2", "ab12.draftx", "ab12.mamba", "ab12.mamba_x", "ab12.qsa_indexer", "ab12.swa", "", ".draft", "ab.draft-", "draft"])
@pytest.mark.parametrize("windows", [False, True])
def test_a_keys_kind_is_told_as_before(key, windows):
    s = object.__new__(hs.HiCacheFile)
    s.canonical_qsa_page = s.canonical_mamba_blob = object() if windows else None
    P = hs.PoolName
    assert s._is_draft_key(key) is (f".{P.DRAFT}-" in key or key.endswith(f".{P.DRAFT}"))
    assert s._is_qsa_key(key) is (windows and key.endswith(f".{P.QSA_INDEXER}")) and s._is_shared_mamba_key(key) is (windows and key.endswith(f".{P.MAMBA}"))
