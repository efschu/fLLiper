# SPDX-License-Identifier: Apache-2.0
"""formhp-linec-1112 (hf7d / hf7d2): after the anchor arena's first growth EVERY pass of the L3 write-behind failed with
``IndexError('index 92 is out of bounds for axis 0 with size 64')`` (hf7d2: ``index 64 ... size 64``) -- the pass's per-process visit baseline ``arena._l3wb_sec`` was created with the ACTIVE slot count and indexed by the slots of
the grown arena. No page was ever written to L3 again, the arenas could not free a slot (``ARENA-DROP freed=0``: a page without an L3 copy is never dropped), every backup was refused, the L2 loads (START-LOADING, MAMBA-HOST-RESUME)
stopped and the re-prefills piled up. A per-slot sidecar is sized for the file's geometry count (``capacity``); these tests grow a real arena AFTER the sidecar was created and use the next slots."""
import os
import types
import shutil

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

from flliper.srt.mem_cache import l3_secured as L3S
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena, capacity

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")


def test_the_write_behind_pass_survives_the_growth_of_an_arena_it_has_already_visited(tmp_path, monkeypatch):
    import test_l3_reuse_after_restart_0928 as RR

    monkeypatch.setenv("FLLIPER_HICACHE_FILE_BACKEND_EVICT_OFFPATH", "0")
    be = RR._boot(tmp_path, monkeypatch, "boot1")
    old = be._arenas[RR.KV_TOTAL]
    old.close()
    grow = ShmArena(str(tmp_path / "arena-growable.bin"), RR.KV_TOTAL, 4, 16)
    be._arenas[RR.KV_TOTAL] = grow
    for a in be._arenas.values():
        L3S.register_backend(a, be)
        L3S.arrays(a, create=True)
    hs = RR._hashes("g")
    for i, h in enumerate(hs[:4]):
        RR._put(grow, be._get_suffixed_key(h), RR.KV_TOTAL, 0x40 + i)
        RR._put(be._arenas[RR.Q_TOTAL], be._get_suffixed_key(f"{h}.{RR.PoolName.QSA_INDEXER}"), RR.Q_TOTAL, 0x80 + i)
    r1 = be.l3_write_behind_pass()
    assert r1["written"] >= 4 and grow._l3wb_sec[0].shape[0] == capacity(grow) == 16, "the baseline is sized for the file's geometry count, not the active 4"
    assert grow.grow(8) == 8
    for i, h in enumerate(hs[4:8], start=4):
        RR._put(grow, be._get_suffixed_key(h), RR.KV_TOTAL, 0x40 + i)
        RR._put(be._arenas[RR.Q_TOTAL], be._get_suffixed_key(f"{h}.{RR.PoolName.QSA_INDEXER}"), RR.Q_TOTAL, 0x80 + i)
    slots = [s for (s, _st) in grow.find_slots([be._get_suffixed_key(h) for h in hs[4:8]])]
    assert max(slots) >= 4, "the new pages sit in the grown slots"
    r2 = be.l3_write_behind_pass()                # RED before the fix: IndexError 'index 4+ is out of bounds for axis 0 with size 4'
    assert r2["written"] >= 4, r2
    assert L3S.secured(grow, slots, be).tolist() == [True] * 4, "the pages of the grown slots reached L3 and are marked secured"


def test_mark_unpairable_after_growth_uses_the_geometry_sized_arrays(tmp_path):
    a = ShmArena(str(tmp_path / "arena-u.bin"), 4096, 4, 12)
    try:
        s1, st1, g1 = a.claim_slots(["unp-a"], [4096])[0]
        assert st1 == 0 and s1 < 4
        assert L3S.mark_unpairable(a, [s1], [g1], final=True) == 1, "a claimed slot with its real generation is made final"
        assert L3S.unpairable_mask(a, [s1], [g1]).tolist() == [True]
        assert getattr(a, L3S._UNP_ATTR).shape[0] == 12, "created with the file's geometry count"
        for k in range(3):                                        # fill the active range so that the next claim needs the grown one
            a.claim_slots([f"unp-fill{k}"], [4096])
        assert a.grow(8) == 8
        s2, st2, g2 = a.claim_slots(["unp-b"], [4096])[0]
        assert st2 == 0 and s2 >= 4, "a slot of the grown range"
        assert L3S.mark_unpairable(a, [s2], [g2], final=True) == 1       # arrays created BEFORE the growth
        assert L3S.unpairable_mask(a, [s2], [g2]).tolist() == [True]
    finally:
        a.close()


def test_a_process_that_did_not_grow_the_arena_itself_still_counts_all_complete_slots(tmp_path):
    """linec review N1: complete_census sized its buffers with the process-local ``self.slots``; a second handle (another process) opened before the growth kept 4 and counted capped."""
    path = str(tmp_path / "arena-c.bin")
    a = ShmArena(path, 4096, 4, 12)
    b = ShmArena(path, 4096, 4, 12)
    try:
        assert a.grow(8) == 8 and b.slots == 4, "b is stale: its own count did not move"
        for i in range(8):
            (s, st, g), = a.claim_slots([f"cc{i}"], [4096])
            assert st == 0
            a.complete_slots_np([s], [g], ((0, 4096),))
        slots, gens, klo, khi = b.complete_census()
        assert sorted(slots.tolist()) == list(range(8)), "all 8 COMPLETE slots, the grown ones included"
    finally:
        a.close()
        b.close()


def test_shrink_then_grow_again_a_new_page_in_the_same_slot_is_written_again(tmp_path, monkeypatch):
    """linec review N2: the pass's baseline holds (generation, key) per slot; a page written into a slot after shrink + regrow must be NEW again and reach L3."""
    import test_l3_reuse_after_restart_0928 as RR

    monkeypatch.setenv("FLLIPER_HICACHE_FILE_BACKEND_EVICT_OFFPATH", "0")
    be = RR._boot(tmp_path, monkeypatch, "boot1")
    be._arenas[RR.KV_TOTAL].close()
    grow = ShmArena(str(tmp_path / "arena-shr.bin"), RR.KV_TOTAL, 4, 8)
    be._arenas[RR.KV_TOTAL] = grow
    for a in be._arenas.values():
        L3S.register_backend(a, be)
        L3S.arrays(a, create=True)

    def put(tag, n0, n1):
        hs = RR._hashes(tag)[n0:n1]
        for i, h in enumerate(hs):
            RR._put(grow, be._get_suffixed_key(h), RR.KV_TOTAL, 0x40 + i)
            RR._put(be._arenas[RR.Q_TOTAL], be._get_suffixed_key(f"{h}.{RR.PoolName.QSA_INDEXER}"), RR.Q_TOTAL, 0x80 + i)
        return hs

    put("s", 0, 4)
    assert be.l3_write_behind_pass()["written"] >= 4
    assert grow.grow(8) == 8
    first = put("t", 0, 4)
    assert be.l3_write_behind_pass()["written"] >= 4
    slots = [s for (s, _st) in grow.find_slots([be._get_suffixed_key(h) for h in first])]
    assert min(slots) >= 4
    grow.free_slots(slots)                                         # the grown range is free again ...
    assert grow.shrink(4) == 4                                     # ... and goes back
    assert grow.grow(8) == 8                                       # ... and comes again
    second = put("u", 0, 4)                                        # NEW pages (other keys) in the SAME slots
    r = be.l3_write_behind_pass()
    assert r["written"] >= 4, r
    slots2 = [s for (s, _st) in grow.find_slots([be._get_suffixed_key(h) for h in second])]
    assert sorted(slots2) == sorted(slots), "the same slots"
    assert L3S.secured(grow, slots2, be).tolist() == [True] * 4


# ---- instruments of the L3 anchor churn (hf7d3 -> hf7d5): evictions that meet held anchors, declined for good, secured share ----
def _boot_with_pages(tmp_path, monkeypatch, n=4):
    import test_l3_reuse_after_restart_0928 as RR

    monkeypatch.setenv("FLLIPER_HICACHE_FILE_BACKEND_EVICT_OFFPATH", "0")
    be = RR._boot(tmp_path, monkeypatch, "boot1")
    for a in be._arenas.values():
        L3S.register_backend(a, be)
        L3S.arrays(a, create=True)
    hs = RR._hashes("e")[:n]
    RR._prefill(be, hs)
    return RR, be, hs


def test_an_l3_take_of_a_page_the_arena_still_holds_is_counted_by_the_class_of_the_take(tmp_path, monkeypatch):
    RR, be, hs = _boot_with_pages(tmp_path, monkeypatch)
    assert be.l3_write_behind_pass()["written"] >= 4
    kv = be._arenas[RR.KV_TOTAL]
    L3S.EVICT_HELD.clear()
    stems = [be._get_suffixed_key(h) for h in hs]
    slots = [s for (s, _st) in kv.find_slots(stems)]
    assert kv.ref_slots([slots[0]], +1) == 1                               # the tree holds this one (a reader reference)
    class _Ev:
        _evict_kind_now = "share"

    be._evictor = _Ev()
    be._l3sec_on_evict(stems[0])                                           # share take of a HELD page
    be._l3sec_on_evict(stems[1])                                           # share take of an unheld page
    be._evictor._evict_kind_now = None
    be._l3sec_on_evict(stems[2])                                           # any other take: "lru"
    assert L3S.EVICT_HELD[("share", RR.KV_TOTAL)] == [2, 1], L3S.EVICT_HELD
    assert L3S.EVICT_HELD[("lru", RR.KV_TOTAL)] == [1, 0]
    assert L3S.evict_held_text(RR.KV_TOTAL) == "lru:1/0 share:2/1"
    assert L3S.evict_held_text(123456) == "-"


def test_the_evictor_names_the_class_of_a_policy_take_while_it_runs(monkeypatch):
    """the class rides ``_evict_kind_now`` around ``_evict_one_lru_locked`` of ``_policy_evict_one_locked`` and is cleared after it (MUTANT: no set = every take reads lru)."""
    import inspect

    from flliper.srt.mem_cache.storage.file import lru_file_evictor as LFE

    src = inspect.getsource(LFE.LRUFileEvictor._policy_evict_one_locked)
    i, j, k = src.index("self._evict_kind_now = _kind"), src.index("self._evict_one_lru_locked(only_stem=_ov)"), src.index("self._evict_kind_now = None")
    assert i < j < k


def test_the_pass_line_carries_declined_for_good_and_the_secured_share_of_the_complete_anchors(tmp_path, monkeypatch, caplog):
    import logging

    from flliper.srt.mem_cache.hicache_storage import HiCacheFile

    RR, be, hs = _boot_with_pages(tmp_path, monkeypatch)
    monkeypatch.setattr(HiCacheFile, "_l3wb_anchor_min_bytes", staticmethod(lambda: 1))      # the small test arena counts as an anchor arena
    caplog.set_level(logging.INFO)
    be.l3_write_behind_pass()
    kv = be._arenas[RR.KV_TOTAL]
    stems = [be._get_suffixed_key(h) for h in hs]
    assert L3S.decline_stems(kv, stems[:2]) == 2                                              # the policy took two files: declined for good
    be.l3_write_behind_pass()
    lines = [r.getMessage() for r in caplog.records if "L3-REUSE WRITE-BEHIND pass=" in r.getMessage()]
    assert lines and "declined_now=2 " in lines[-1] and "anchor_secured=" in lines[-1], lines[-1:]


def test_the_holder_census_asks_the_l3_record_per_role_and_prints_the_evictions(monkeypatch):
    """ARENA-REF-HOLDERS: ``sec[role=N ... | unsec=a/b] l3evict[...]`` -- N = slots of that role that are L3-secured now."""
    from flliper.srt.mem_cache import mamba_evict_probe as MEP

    pool = types.SimpleNamespace(arena=types.SimpleNamespace(slot_bytes=115458048), _backend=None)
    monkeypatch.setattr(L3S, "secured", lambda arena, slots, backend=None, evicting_ok=False: np.asarray([int(s) % 2 == 0 for s in slots]))
    L3S.EVICT_HELD.clear()
    L3S.note_evict_held("share", 115458048, 3, 2)
    txt = MEP.sec_text(pool, {"final": [0, 1], "fork": [], "round": [2, 4, 6], "end": [], "backup": [1], "capped": [3, 5], "extra": [8]})
    assert txt.startswith("sec[final=1 fork=0 round=3 end=0 backup=0 capped=0 extra=1 | unsec=4/9] ") and "l3evict[share:3/2]" in txt, txt
    assert MEP.sec_text(object(), {}) == ""


def test_every_class_of_take_has_its_own_name_capped_surplus_orphan_not_lru():
    """linec review of 7b8531b415 (A1): the tree's own cap drop (drop_capped), a surplus pick and the orphans behind a dead anchor set their class around the take; before, they counted as ``lru``."""
    import inspect

    from flliper.srt.mem_cache.storage.file import lru_file_evictor as LFE

    src = inspect.getsource(LFE.LRUFileEvictor.drop_capped)
    assert src.index('self._evict_kind_now = "capped"') < src.index("self._evict_one_lru_locked(only_stem=stem)") < src.index("self._evict_kind_now = None")
    full = inspect.getsource(LFE)
    assert 'self._evict_kind_now = "surplus"' in full and 'self._evict_kind_now = "orphan"' in full


def test_ref_counts_any_reader_reference_not_only_the_trees():
    """linec review of 7b8531b415 (A2): ``ref`` is every reader reference of arena.slot_refs (tree, park, prefetch, dormant hold) -- named so in the doc and the line."""
    from flliper.srt.mem_cache import mamba_evict_probe as MEP

    assert "l3evict[kind:l2/ref" in MEP.sec_text.__doc__ and "ANY reader reference" in MEP.sec_text.__doc__
    assert "ANY reader reference" in (L3S.evict_held_text.__doc__ or "")
