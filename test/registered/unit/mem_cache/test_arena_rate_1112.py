# SPDX-License-Identifier: Apache-2.0
"""formhp-kvfree-1112 measurement line (b): ARENA-RATE compares the arena's FILL rate (FRESH slots of accepted claims) with the L2->L3 hand-over rate at every claim-time drop of
THAT pool -- event-driven (no timer), the first drop only takes the snapshot, the deltas are since that pool's previous drop, a starved drop (freed < need) is named and counted."""
import logging

import numpy as np
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

from flliper.srt.mem_cache import l3_secured as L3S
from flliper.srt.mem_cache.pool_host import arena_pool as AP


def _reset(monkeypatch):
    monkeypatch.setattr(AP, "_RATE", {})
    monkeypatch.setattr(AP.ArenaMHAHostPool, "_257_written_to_l3", 0, raising=False)
    monkeypatch.setattr(L3S, "HAND_STATS", {"queued": 0, "freed": 0, "free_refused": 0, "copy_failed": 0, "reaped": 0, "voided": 0, "dropped_without_l3": 0})
    monkeypatch.setattr(L3S, "PROMOTE_STATS", {"queued": 0, "refreshed": 0, "missed": 0, "overflow": 0})


def _lines(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("ARENA-RATE")]


class _P:
    """a pool stand-in: only an identity and an arena path"""

    def __init__(self, path="/arena/kv"):
        self.arena = type("A", (), {"path": path})()


def test_the_first_drop_takes_the_snapshot_the_second_names_fill_against_handover(monkeypatch, caplog):
    _reset(monkeypatch)
    p = _P()
    with caplog.at_level(logging.INFO):
        AP._arena_rate_note(p, 10, 10, (10, 0, 0))                            # snapshot only
        assert _lines(caplog) == []
        AP._rate_fresh(p, 400)                                                # 400 FRESH slots entered L2 since
        L3S.HAND_STATS["freed"] = 80                                          # the hand-over writer freed 80 after their L3 copy
        AP.ArenaMHAHostPool._257_written_to_l3 = 20                           # + 20 written by the claim-time drop itself
        L3S.PROMOTE_STATS["refreshed"] = 5
        AP._arena_rate_note(p, 300, 100, (100, 0, 0))                         # freed 100 < need 300: starved
    ln = _lines(caplog)
    assert len(ln) == 1
    assert "arena=/arena/kv" in ln[0] and "fill(fresh slots claimed)=400" in ln[0] and "handover_freed=80" in ln[0] and "written_l3=20" in ln[0] and "promote_refreshed=5" in ln[0]
    assert "starved=1" in ln[0] and "starved_cum=1" in ln[0] and "fill/L2->L3=4.00" in ln[0], ln[0]


def test_each_pool_has_its_own_fill_counter_and_snapshot(monkeypatch, caplog):
    """B8: an anchor arena's drops never read the KV arena's fill counter."""
    _reset(monkeypatch)
    kv, anchor = _P("/arena/kv"), _P("/arena/anchor")
    with caplog.at_level(logging.INFO):
        AP._arena_rate_note(kv, 1, 1, (1, 0, 0))
        AP._arena_rate_note(anchor, 1, 1, (1, 0, 0))
        AP._rate_fresh(kv, 500)
        AP._rate_fresh(anchor, 7)
        AP._arena_rate_note(anchor, 1, 1, (1, 0, 0))
        AP._arena_rate_note(kv, 1, 1, (1, 0, 0))
    ln = {("anchor" if "/anchor" in x else "kv"): x for x in _lines(caplog)}
    assert "fill(fresh slots claimed)=7 " in ln["anchor"] and "fill(fresh slots claimed)=500 " in ln["kv"], ln


def test_no_handover_at_all_is_inf_and_never_raises_without_the_l3_module_state(monkeypatch, caplog):
    _reset(monkeypatch)
    p = _P()
    with caplog.at_level(logging.INFO):
        AP._arena_rate_note(p, 1, 1, (1, 0, 0))
        AP._rate_fresh(p, 50)
        AP._arena_rate_note(p, 1, 1, (1, 0, 0))
    assert "fill/L2->L3=inf" in _lines(caplog)[0] and "starved=0" in _lines(caplog)[0]
    monkeypatch.setattr(L3S, "HAND_STATS", None)
    AP._arena_rate_note(p, 1, 1, (1, 0, 0))                                   # instrument: swallowed


def _pool_np(monkeypatch, st_codes):
    """a real ArenaMHAHostPool shell for the numpy claim paths: the arena answers ``st_codes`` (0 fresh, 1 joined, 2 complete, 3/4 refused)"""
    pool = AP.ArenaMHAHostPool.__new__(AP.ArenaMHAHostPool)
    n = len(st_codes)
    pool.arena = type("A", (), {"path": "/arena/fake", "unclaim": lambda self, *a: None, "ref_slots": lambda self, *a: None})()
    pool._page_bytes, pool.staging_rows = 8, 0
    pool._pending_mask = torch.zeros(64, dtype=torch.bool)
    pool._older = torch.full((64,), -1, dtype=torch.int64)
    pool._pending_gen = torch.zeros(64, dtype=torch.int64)
    pool._pending_fresh = torch.zeros(64, dtype=torch.bool)
    pool._backend = object()
    monkeypatch.setattr(AP, "_host_write_claim_np", lambda arena, stems, totals: (np.arange(len(stems), dtype=np.int64), np.array(st_codes[:len(stems)]), np.zeros(len(stems), dtype=np.int64)))
    monkeypatch.setattr(AP, "_release_fresh", lambda *a, **k: None)
    monkeypatch.setattr(AP.ArenaMHAHostPool, "_found_complete_np", lambda self, *a, **k: None)
    monkeypatch.setattr(AP, "_arena_fill_log", lambda *a, **k: None)
    monkeypatch.setattr(AP, "_psz", lambda self: 1, raising=False)
    monkeypatch.setattr(AP.ArenaMHAHostPool, "_stems", lambda self, hashes: list(hashes))
    return pool


def test_claim_np_counts_only_fresh_slots_of_an_accepted_claim_never_joins_or_refused(monkeypatch):
    _reset(monkeypatch)
    pool = _pool_np(monkeypatch, [0, 0, 1, 2, 0])                              # 3 fresh, a join, a complete
    assert pool._claim_np(["a", "b", "c", "d", "e"], [8] * 5) is not None
    assert AP._rate_state(pool)["fresh"] == 3, "fresh only: joins and found-complete pages do not fill the arena"
    pool2 = _pool_np(monkeypatch, [0, 0, 3])                                   # one page refused -> the whole claim is refused, its fresh slots freed
    assert pool2._claim_np(["a", "b", "c"], [8] * 3) is None
    assert AP._rate_state(pool2)["fresh"] == 0


def test_claim_bulk_noroom_the_form_b_main_path_counts_fresh_slots_of_the_accepted_items_only(monkeypatch):
    _reset(monkeypatch)
    pool = _pool_np(monkeypatch, [0, 0, 1, 0, 4, 0])                           # item 0 = pages 0-1 (fresh x2), item 1 = pages 2-3 (join, fresh), item 2 = page 4-5 refused (4 = no room)
    out = pool.claim_bulk_noroom([["a", "b"], ["c", "d"], ["e", "f"]])
    assert out is not None and out[0] is not None and out[1] is not None and out[2] is None
    assert AP._rate_state(pool)["fresh"] == 3, "items 0 and 1: three fresh slots; the refused item's fresh slot (page 5) is freed, not counted"


def test_claim_list_path_counts_fresh_of_an_accepted_claim(monkeypatch):
    _reset(monkeypatch)
    pool = AP.ArenaMHAHostPool.__new__(AP.ArenaMHAHostPool)
    pool.arena = type("A", (), {"path": "/arena/list", "ref_slots": lambda self, *a: None})()
    pool._page_bytes, pool._pending_mask, pool._pending = 8, None, {}
    monkeypatch.setattr(AP, "_host_write_claim", lambda arena, stems, totals: [(i, 0 if i != 1 else 1, 0) for i in range(len(stems))])
    monkeypatch.setattr(AP, "_arena_fill_log", lambda *a, **k: None)
    monkeypatch.setattr(AP.ArenaMHAHostPool, "_pend_mark", lambda self, *a, **k: None, raising=False)
    assert pool._claim(["a", "b", "c"]) == [0, 1, 2]
    assert AP._rate_state(pool)["fresh"] == 2
