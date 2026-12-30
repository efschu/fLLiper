# SPDX-License-Identifier: Apache-2.0
"""formhp-l3stale-1102: an L3 index entry whose object file is gone (here: the 83 poisoned GDN states moved to quarantine on 02.11.,
the shared index still names them) is a clean MISS -- never a read, never an exception -- and it is struck from the index and the
evictor and NAMED once (``L3-INDEX-STALE``), so a boot after a quarantine shows how many entries it dropped. The miss / strike existed
since 28.09. (HiCacheFile._stat_stems); the line is new. CPU, real L3Index (shared-memory table) and the real batched C stat."""

from __future__ import annotations

import logging
import os
import shutil
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.mem_cache import hicache_storage as hs  # noqa: E402
from flliper.srt.mem_cache.storage.file import l3_index as l3  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc (pageio / l3idx)")


def _store(tmp_path, stems, missing):
    root = tmp_path / "store"
    root.mkdir()
    for s in stems:
        if s not in missing:
            (root / hs.page_shard(s)).mkdir(exist_ok=True)
            (root / hs.page_shard(s) / (s + ".bin")).write_bytes(b"\x01" * 4096)
    idx = l3.L3Index(str(tmp_path / "l3idx.bin"), cap=1024)
    idx.add(stems)
    forgot = []
    fake = object.__new__(hs.HiCacheFile)
    fake.file_path = str(root)
    fake._l3_index = lambda: idx
    fake._flat_layout_present = lambda: False
    fake._evictor = types.SimpleNamespace(forget=lambda gone: forgot.extend(gone))
    return fake, idx, forgot


def test_a_quarantined_object_is_a_clean_miss_struck_from_the_index_and_named(tmp_path, caplog):
    stems = [f"{i:064x}.mamba_M" for i in range(8)]
    missing = {stems[2], stems[5]}
    fake, idx, forgot = _store(tmp_path, stems, missing)
    hs._L3_STALE_SAID[0] = 0
    with caplog.at_level(logging.INFO):
        got = hs.HiCacheFile._stat_stems(fake, stems)
    assert set(got) == set(stems) - missing and all(v == 4096 for v in got.values())  # the present ones, their sizes
    assert idx.has(sorted(missing)) == [False, False]          # struck from the shared index
    assert sorted(forgot) == sorted(missing)                    # and from the evictor
    lines = [r.getMessage() for r in caplog.records if "L3-INDEX-STALE" in r.getMessage()]
    assert lines and "2 of 8" in lines[0], lines
    # a second probe of the same stems: the index no longer names them -> not even stat'ed, no new line
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert set(hs.HiCacheFile._stat_stems(fake, stems)) == set(stems) - missing
    assert not [r for r in caplog.records if "L3-INDEX-STALE" in r.getMessage()]


def test_the_readable_set_drops_the_quarantined_object(tmp_path):
    """What the prefetch / exists probe asks (``_readable_stems``): the missing object is not readable (the claim is cut there)."""
    stems = [f"{i:064x}.mamba_M" for i in range(4)]
    fake, idx, forgot = _store(tmp_path, stems, {stems[1]})
    fake._arena_dir = lambda: None
    fake._canonical_total_for_stem = lambda s: None
    fake._log_claim_open = lambda n, missing: None
    assert hs.HiCacheFile._readable_stems(fake, stems) == [stems[0], stems[2], stems[3]]


def test_the_seed_from_the_journal_adds_only_stems_whose_object_file_exists(tmp_path, monkeypatch, caplog):
    """Review 31: ``l3_listed`` answers from the index ALONE and feeds the L3-secured decision (what L2 / the card may drop). A journal
    stem whose object file is gone (the quarantine) must never be seeded: it would count as secured until a stat struck it, and the
    device / L2 copy could be dropped (data loss). The seed stats every journal batch (the batched C stat) and adds only what is on
    disk; the rest is named on the L3-INDEX-STALE line and forgotten by the evictor."""
    from flliper.srt.mem_cache.storage.file import store_journal as sj

    stems = [f"{i:064x}.mamba_M" for i in range(10)]
    missing = {stems[0], stems[4], stems[9]}
    root = tmp_path / "store"
    root.mkdir()
    for s in stems:
        if s not in missing:
            (root / hs.page_shard(s)).mkdir(exist_ok=True)
            (root / hs.page_shard(s) / (s + ".bin")).write_bytes(b"\x01" * 4096)
    idx = l3.L3Index(str(tmp_path / "l3idx.bin"), cap=1024)
    forgot = []
    fake = object.__new__(hs.HiCacheFile)
    fake.file_path = str(root)
    fake._l3idx = idx
    fake._l3_index = lambda: idx
    fake._flat_layout_present = lambda: False
    fake._evictor = types.SimpleNamespace(forget=lambda gone: forgot.extend(gone))
    monkeypatch.setattr(sj, "enabled", lambda: True)
    monkeypatch.setattr(sj, "attach_epoch", lambda: 0)
    monkeypatch.setattr(sj, "index_stems", lambda path, epoch: (list(stems), None))
    monkeypatch.delenv("FLLIPER_PDFLIP_L3_PERSIST", raising=False)
    with caplog.at_level(logging.INFO):
        n = hs.HiCacheFile._l3p_seed_index(fake, idx)
    assert n == len(stems) - len(missing)
    assert idx.has(sorted(missing)) == [False] * 3                       # never listed -> never "secured"
    assert idx.has(sorted(set(stems) - missing)) == [True] * 7
    assert sorted(forgot) == sorted(missing)
    assert hs.HiCacheFile.l3_listed(fake, [stems[0], stems[1]]) == [False, True]
    msgs = [r.getMessage() for r in caplog.records]
    assert any("L3-INDEX-STALE seed" in m and "3 of 10" in m for m in msgs), msgs
    assert any("L3-PERSIST index_seeded=7" in m and "stale=3" in m for m in msgs), msgs
