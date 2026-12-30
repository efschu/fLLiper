# SPDX-License-Identifier: Apache-2.0
"""formhp-alloccache-1028: the chunk room's hand-back credits the cache its empty_cache cannot return.

Finding (formb139 ``boot_..._c0f947cf77_1028_093131.D.log``): after every prefill the room went back only partly --
"give 2246 MiB (was 3036) ... card free 2769 MiB pays 790 of 3036 MiB; keeps 1944 = line 400 + decode cache 512 +
sampling verify 136 + swap staging 256 + user reserve 640", 2112-2246 MiB owed until 09:53. ``#1028c BOUND alloc_cache`` measured
a minimum of 1355-1421 MiB reserved-but-unallocated, of which PDFLIP-GRAPH-POOL ``private_free_mib=763`` is graph/tag private
pool space (unreachable for empty_cache and untouched here) and ~600-660 MiB general cache that the hand-back's own
``synchronize + empty_cache`` could not return (a live block pins its segment). The keep booked the decode's cache regrowth and
the sampling verify as DRIVER-free bytes although the caching allocator serves those eager tensors from exactly that resident
cache -- double booked. And the give-back's pre-check counted ALL general cache as returnable, so an owed room synced the device
beside the decode every 2 s to pay ~68 MiB.

The fix (``formhp_chunk_fit``): after the hand-back's empty_cache, the free blocks >= 64 MiB left in DEFAULT-pool segments of the
current stream are measured (``resident_cache_free_bytes``, graph/tag private pools excluded) and credited against the keep's
EAGER parts only (``eager_keep_credit``: decode regrow + sampling verify; never the near-OOM line, the swap staging -- it gates on
driver-free VRAM, formb130 -- or the user reserve). The pre-check counts only cache above the residue the last empty_cache left.
Every call's sync / empty_cache / snapshot ms is on the CHUNK-ROOM line (EMPTY_CACHE_STATS).

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_kv_elastic as KE
from flliper.test.ci.ci_register import register_cpu_ci

try:  # imported before torch is stubbed (handback_keep_parts reads SWAP_DECODE_RESERVE_MIB from it)
    from flliper.srt.layers.moe import formhp_swap_cascade as _SC  # noqa: F401
except Exception:  # noqa: BLE001
    _SC = None

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20
ROW = int(2.64 * MIB)  # one expert-layer row of the arena
STREAM = 7


class _Ex:
    """The KV elastic's room side: ``give_back_fit(want, budget)`` = the transient after paying ``budget`` bytes in whole rows."""

    def __init__(self, transient):
        self.transient = transient
        self.k = 62
        self.room_owed = False

    def give_back_fit(self, want, budget):
        pay = max(0, int(budget)) // ROW * ROW
        return max(int(want), int(self.transient) - pay)

    def set_transient(self, n):
        self.transient = int(n)


def _snapshot(resident_mib):
    return [
        # default pool, compute stream: one live block pins the segment, the rest is free
        {"device": 0, "segment_pool_id": (0, 0), "stream": STREAM, "blocks": [
            {"state": "active_allocated", "size": 8 * MIB}, {"state": "inactive", "size": resident_mib * MIB}]},
        # graph private pool: never counted
        {"device": 0, "segment_pool_id": (1, 3), "stream": STREAM, "blocks": [{"state": "inactive", "size": 763 * MIB}]},
    ]


def _card(monkeypatch, *, free0_mib, held_mib, gc_before_mib, gc_after_mib, resident_mib):
    ex = _Ex(held_mib * MIB)
    calls = {"sync": 0, "empty": 0}
    gc = {"v": gc_before_mib * MIB}

    def mem_get_info():  # the card's driver-free VRAM falls by every row mapped back to the arena
        return (free0_mib * MIB - (held_mib * MIB - ex.transient), 32111 * MIB)

    def sync():
        calls["sync"] += 1

    def empty():
        calls["empty"] += 1
        gc["v"] = gc_after_mib * MIB  # what empty_cache could not return

    cuda = types.SimpleNamespace(is_available=lambda: True, mem_get_info=mem_get_info, synchronize=sync, empty_cache=empty,
                                 memory_snapshot=lambda: _snapshot(resident_mib), current_device=lambda: 0,
                                 current_stream=lambda: types.SimpleNamespace(cuda_stream=STREAM))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(KE, "installed", lambda: ex)
    monkeypatch.setattr(CF, "_host_general_cache", lambda: gc["v"])
    monkeypatch.setattr(CF, "decode_verify_bytes", lambda: 136 * MIB)
    monkeypatch.setattr(CF, "handback_stage_bytes", lambda: 256 * MIB)
    monkeypatch.setattr(CF, "user_reserve_bytes", lambda: 640 * MIB)
    monkeypatch.setattr(CF, "room_linger_s", lambda: 0.0)
    f = CF.ChunkFit(16384, 64)
    f._avail = 2000 * MIB
    return f, ex, calls, gc


def test_repro_formb139_handback_credits_the_resident_cache(monkeypatch):
    # formb139: held 3036, card free 2769, keep 1944; general cache 1314 before, ~660 left after empty_cache
    f, ex, calls, _gc = _card(monkeypatch, free0_mib=2769, held_mib=3036, gc_before_mib=1314, gc_after_mib=660,
                              resident_mib=700)
    f.room(16384, 0, decode_live=False, long_queued=False)
    assert calls["sync"] == 1 and calls["empty"] == 1
    # old: budget 2769 - 1944 = 825 MiB -> ~2211 MiB stay owed; new: + credit min(512 + 136, 700) = 648 -> 1473 MiB paid
    paid = 3036 * MIB - ex.transient
    assert paid >= 1460 * MIB, paid / MIB
    assert ex.transient <= 1580 * MIB
    # the keep's driver-level parts stay: line 400 + staging 256 + reserve 640 = 1296 MiB driver-free after the give-back
    free_after = 2769 * MIB - paid
    assert free_after >= (400 + 256 + 640) * MIB - ROW
    assert CF.EMPTY_CACHE_STATS["calls"] >= 1 and CF.EMPTY_CACHE_STATS["credit_mib"] == 648


def test_an_owed_room_does_not_sync_the_card_for_cache_it_cannot_return(monkeypatch):
    f, ex, calls, gc = _card(monkeypatch, free0_mib=2769, held_mib=3036, gc_before_mib=1314, gc_after_mib=660,
                             resident_mib=700)
    f.room(16384, 0, decode_live=False, long_queued=False)
    assert calls["sync"] == 1
    held = ex.transient
    # the decode runs; the general cache is back at the residue the hand-back's empty_cache left -- nothing more to return
    gc["v"] = 660 * MIB
    f._room_retry_t = 0.0
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert calls["sync"] == 1 and calls["empty"] == 1  # old pre-check: free + 660 MiB "returnable" -> sync + empty_cache again
    assert ex.transient == held


def test_resident_free_blocks_count_only_the_default_pool_of_this_stream():
    snap = [
        {"device": 0, "segment_pool_id": (0, 0), "stream": STREAM, "blocks": [
            {"state": "inactive", "size": 300 * MIB}, {"state": "active_allocated", "size": 500 * MIB},
            {"state": "inactive", "size": 20 * MIB}]},  # below the 64 MiB block floor
        {"device": 0, "segment_pool_id": (2, 1), "stream": STREAM, "blocks": [{"state": "inactive", "size": 900 * MIB}]},
        {"device": 0, "segment_pool_id": (0, 0), "stream": 99, "blocks": [{"state": "inactive", "size": 400 * MIB}]},
        {"device": 1, "segment_pool_id": (0, 0), "stream": STREAM, "blocks": [{"state": "inactive", "size": 400 * MIB}]},
    ]
    assert CF.resident_cache_free_bytes(snap, device=0, stream=STREAM) == 300 * MIB
    assert CF.resident_cache_free_bytes(snap, device=0, stream=None) == 700 * MIB
    assert CF.resident_cache_free_bytes([{"bad": 1, "blocks": [{"state": "inactive"}]}]) == 0


def test_the_credit_covers_only_the_eager_parts():
    assert CF.eager_keep_credit(512 * MIB, 136 * MIB, 700 * MIB) == 648 * MIB
    assert CF.eager_keep_credit(512 * MIB, 136 * MIB, 200 * MIB) == 200 * MIB
    assert CF.eager_keep_credit(0, 0, 900 * MIB) == 0


def test_the_owed_rest_line_names_the_keep_of_the_decision_that_paid_nothing(monkeypatch):
    """§26 (230dk: the REGROW line said "payable_slots=5 ... the owed step maps them" against the bare near-OOM line while
    the give-back's keep paid nothing): the owed-rest line gets the keep the give-back decision itself held."""
    from flliper.srt import formhp_arena_regrow as AR

    got = []
    monkeypatch.setattr(AR, "note_owed", lambda ex, owed, free, floor, cache_left=None, **k: got.append((free, floor, k.get("floor_why"))))
    f, ex, calls, gc = _card(monkeypatch, free0_mib=2769, held_mib=3036, gc_before_mib=1314, gc_after_mib=660, resident_mib=700)
    f.room(16384, 0, decode_live=False, long_queued=False)
    gc["v"] = 660 * MIB
    f._room_retry_t = 0.0
    f.room(16384, 0, decode_live=True, long_queued=False)
    owed_lines = [g for g in got if g[2] is not None]
    assert owed_lines, got
    free, floor, why = owed_lines[-1]
    assert why.startswith("the give-back's keep (") and "physical line" in why
    assert free - floor < ROW          # the line's payable bytes are the decision's budget: not one more row than it would map


def test_the_owed_rest_line_after_an_empty_cache_that_returned_nothing(monkeypatch):
    """§26: the give-back's own decision path (after its empty_cache) -- the cache it hoped for stayed, the keep pays nothing."""
    from flliper.srt import formhp_arena_regrow as AR

    got = []
    monkeypatch.setattr(AR, "note_owed", lambda ex, owed, free, floor, cache_left=None, **k: got.append((free, floor, k.get("floor_why"))))
    f, ex, calls, gc = _card(monkeypatch, free0_mib=1300, held_mib=3036, gc_before_mib=1314, gc_after_mib=1314, resident_mib=0)
    f.room(16384, 0, decode_live=False, long_queued=False)
    assert calls["empty"] == 1 and ex.transient == 3036 * MIB     # synced + emptied, nothing returned, nothing paid
    owed_lines = [g for g in got if g[2] is not None]
    assert owed_lines, got
    free, floor, why = owed_lines[-1]
    assert why.startswith("the give-back's keep (keep") or why.startswith("the give-back's keep (owed-step")
    assert free - floor < ROW
