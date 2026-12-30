# SPDX-License-Identifier: Apache-2.0
"""formhp-swapfast-1027: after a long prefill the swap cascade gets its staging room back -- the re-layout runs at batch size,
not one expert per launch.

formb94 (5e3fb5873b, boot_weg2_dkrnfnvfp4bbar1sw310270923_5e3fb5873b_1027_092407.D.log):
* "FORMHP-CHUNK-ROOM host expert slots give 22 MiB (was 4115) ... ok (partial: card free 4839 MiB pays 4093 of 4115
  MiB)" -- the give-back's budget was ``free - NEAR_OOM_MIB`` right after an ``empty_cache``;
* "PDFLIP-GRAPH-POOL ... general_cache_mib=459 card_free_mib=461" -- the decode took its cache back;
* FORMHP-SWAP-LINKS "batch=1 free_above_floor_mib=0 mailbox_direct=192", FORMHP-SWAP job=102 "gbps=0.414"
  (gate_wait=204x/2654 ms, pace_wait=72x/1863 ms); at card_free_mib=583 "batch=8" (the 64 MiB soft allowance);
  before the prefill job=91/93 "batch=192 ... busy_gbps=8.149/7.670".
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_tune as ST  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20
DEV = torch.device("cuda", 0)
EXPERT_BYTES = 2_764_824  # FORMHP-SWAP-TUNE expert bytes (530.9 MB / 192 in FORMHP-SWAP-STEPS down_cpu_convert)
FLOOR_MIB = 767  # formb94: card_free 1105 at free_above_floor_mib=338
LEVEL = int(48 * 2.6367 * MIB)  # one host slot per layer, 48 layers


# ---------------------------------------------------------------------------------------------------------------------------
# the card
# ---------------------------------------------------------------------------------------------------------------------------
class _Card:
    """Driver-free bytes + the caching allocator's general cache; empty_cache hands the cache to the driver."""

    def __init__(self, free_mib, general_cache_mib):
        self.free = free_mib * MIB
        self.gc = general_cache_mib * MIB
        self.syncs = 0
        self.trims = 0

    def empty_cache(self):
        self.trims += 1
        self.free += self.gc
        self.gc = 0

    def torch_stub(self):
        cuda = types.SimpleNamespace(is_available=lambda: True, synchronize=self._sync, empty_cache=self.empty_cache,
                                     mem_get_info=lambda *a, **k: (self.free, 32111 * MIB), current_device=lambda: 0)
        return types.SimpleNamespace(cuda=cuda, device=torch.device)

    def _sync(self):
        self.syncs += 1


class _Arena:
    slots_boot = 175

    def mapped(self, k):
        return int(k) * LEVEL

    def freed(self, k):
        return (self.slots_boot - int(k)) * LEVEL


class _Kv:
    def __init__(self, need):
        self._need = need

    def need(self, tokens, boot):
        return self._need


def _elastic(card, kv_need_mib=900, transient_mib=4115):
    """A real HostKvElastic.give_back_fit / set_transient on a fake arena; a shrink maps rows (driver-free drops)."""
    ex = ke.HostKvElastic.__new__(ke.HostKvElastic)
    ex.arena, ex.kv, ex.gdn = _Arena(), _Kv(kv_need_mib * MIB), None
    ex.tokens, ex.boot_tokens, ex._k_cache = 196608, 61696, {}
    ex.transient = transient_mib * MIB
    ex.k = ke.slots_for_stage(kv_need_mib * MIB + ex.transient, ex.arena.freed, ex.arena.slots_boot)
    ex.counters = {}
    ex.calls = []
    # the HostKvElastic.__init__ fields the real set_transient / _room_hold / _room_grow read (formhp-kvahead-1027);
    # a __new__ stub without them rolls every set_transient back through the except-BaseException in set_transient
    ex._ahead = None
    ex._ahead_job = None
    ex._ahead_broken = None
    ex._room_win = ke.PeakWindow()
    ex._need_win = ke.PeakWindow()
    ex._room_back_t = -1e18
    ex.sync = lambda: None

    def shrink(tokens):
        k_new = ex.k_for(ex.tokens)
        card.free -= ex.arena.mapped(k_new) - ex.arena.mapped(ex.k)
        ex.calls.append(("shrink", ex.k, k_new))
        ex.k = k_new

    ex.shrink = shrink
    def grow(tokens, *, sync_max=None, why=None, waiting=None, sync_ok=None):  # formhp-chunk64-1029: the price
        ex.calls.append(("grow",))
    ex.grow = grow
    return ex


def _fit(monkeypatch, card, ex):
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(cf, "room_linger_s", lambda: 0.0)
    monkeypatch.setattr(cf, "_host_general_cache", lambda: card.gc)
    monkeypatch.setattr(SC, "_corridor_floor_bytes", lambda: FLOOR_MIB * MIB)
    monkeypatch.setitem(sys.modules, "torch", card.torch_stub())
    f = cf.ChunkFit(16384, 64)
    f._avail = card.free
    return f


# ---------------------------------------------------------------------------------------------------------------------------
# 1. the give-back plans to the floor + the booked staging room + the decode cache it takes away
# ---------------------------------------------------------------------------------------------------------------------------
def test_repro_formb94_the_give_back_keeps_the_staging_room_and_the_decode_cache(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_STAGE_BOOK_MIB", raising=False)
    card = _Card(free_mib=4839 - 1612, general_cache_mib=1612)  # Cache 39026 - 36806 - private 608
    ex = _elastic(card)
    f = _fit(monkeypatch, card, ex)
    f.room(16384, 0)  # "for a 0-row chunk ... cause=prefill-done"
    assert card.trims == 1 and ex.calls and ex.calls[0][0] == "shrink"
    keep, line, regrow = cf.give_back_keep_bytes(1612 * MIB)
    assert line == (SC.SWAP_HARD_MIB + 256) * MIB and regrow == SC.SWAP_DECODE_RESERVE_MIB * MIB
    assert keep == (SC.SWAP_HARD_MIB + 256 + SC.SWAP_DECODE_RESERVE_MIB) * MIB  # formhp-leasecut-1109: the keep the lease's give-back used, now the room's alone
    assert card.free >= keep, card.free // MIB  # before: 4839 - 4093 = 746 MiB (the near-OOM line + one granule)
    assert ex.transient > 0  # what the budget could not pay stays lent (partial, named)
    # the decode takes its cache back (general_cache_mib=459): the staging still has its booked room
    card.free -= 459 * MIB
    monkeypatch.setitem(sys.modules, "torch", torch)
    room = _staging_room(monkeypatch, card.free // MIB)
    assert room >= 256 * MIB, room // MIB  # formb94: 461 MiB driver-free -> room 0 -> batch 1
    assert _batch(monkeypatch, card.free // MIB) >= 30


def test_before_the_fix_the_same_card_left_no_staging_room(monkeypatch):
    """The formb94 arithmetic pinned: a give-back to ``free - near-OOM`` + the decode's regrow -> below the hard line."""
    left = 4839 - 4093 - 459 + 174  # 746 after the map, the cache back, the 22 MiB residue given back later = 461
    assert left < SC.SWAP_HARD_MIB
    assert _staging_room(monkeypatch, left) == 0 and _batch(monkeypatch, left) == 1


def test_a_waiting_residue_costs_no_device_sync(monkeypatch):
    """A lent rest the card cannot pay back is asked every ROOM_WAIT_RETRY_S: no synchronize + empty_cache in the decode then
    (formhp-vramfill-1027's concern, formb86/88), and it is named with what the card keeps."""
    card = _Card(free_mib=700, general_cache_mib=300)
    ex = _elastic(card, transient_mib=1500)
    f = _fit(monkeypatch, card, ex)
    f.room(16384, 0)
    assert card.syncs == 0 and card.trims == 0 and ex.calls == [] and ex.transient == 1500 * MIB
    assert f._room_said == (1500 * MIB, "wait")


def test_a_free_card_gives_everything_back(monkeypatch):
    card = _Card(free_mib=9000, general_cache_mib=200)
    ex = _elastic(card)
    f = _fit(monkeypatch, card, ex)
    f.room(16384, 0)
    assert ex.transient < LEVEL and card.trims == 1  # all rows mapped; the rest lies inside one granule
    f._room_retry_t = 0.0
    f.room(16384, 0)  # the residue goes back without a remap (vramfill-1027), whatever the budget
    assert ex.transient == 0 and len(ex.calls) == 1


def test_without_a_card_the_give_back_is_unbound(monkeypatch):
    """The CPU tests' path (no CUDA): nothing kept, nothing synced -- unchanged."""
    card = _Card(free_mib=100, general_cache_mib=0)
    ex = _elastic(card)
    f = _fit(monkeypatch, card, ex)
    stub = card.torch_stub()
    stub.cuda.is_available = lambda: False
    monkeypatch.setitem(sys.modules, "torch", stub)
    f.room(16384, 0)
    assert ex.transient < LEVEL and card.syncs == 0


def test_keep_without_the_cascade_module_is_the_near_oom_line(monkeypatch):
    monkeypatch.setattr(SC, "_corridor_floor_bytes", lambda: (_ for _ in ()).throw(RuntimeError("no floor")))
    assert cf.give_back_keep_bytes(None) == (cf.NEAR_OOM_MIB * MIB, cf.NEAR_OOM_MIB * MIB, 0)


def test_the_floor_decides_when_it_is_above_the_booked_room(monkeypatch):
    monkeypatch.setattr(SC, "_corridor_floor_bytes", lambda: 1104 * MIB)
    keep, line, regrow = cf.give_back_keep_bytes(100 * MIB)
    assert line == 1104 * MIB and regrow == 100 * MIB and keep == 1204 * MIB


def test_booking_off_restores_the_formb94_line(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_STAGE_BOOK_MIB", "0")
    monkeypatch.setattr(SC, "_corridor_floor_bytes", lambda: 400 * MIB)
    keep, line, _ = cf.give_back_keep_bytes(None)
    assert line == SC.SWAP_HARD_MIB * MIB == keep


# ---------------------------------------------------------------------------------------------------------------------------
# 2. a residue inside one granule goes back even when the budget is <= 0
# ---------------------------------------------------------------------------------------------------------------------------
def test_a_residue_goes_back_with_no_budget():
    card = _Card(free_mib=0, general_cache_mib=0)
    ex = _elastic(card, kv_need_mib=900, transient_mib=90)
    ex.k = ke.slots_for_stage(900 * MIB, ex.arena.freed, ex.arena.slots_boot)
    assert ke.slots_for_stage(990 * MIB, ex.arena.freed, ex.arena.slots_boot) == ex.k
    assert ex.give_back_fit(0, 0) == 0 and ex.give_back_fit(0, -500 * MIB) == 0  # before: held (90 MiB) for good
    big = _elastic(card, kv_need_mib=900, transient_mib=1500)
    assert big.give_back_fit(0, 0) == big.transient  # a real map-back still needs budget


# ---------------------------------------------------------------------------------------------------------------------------
# 3. the staging room below the floor is the booked room, never past the hard line
# ---------------------------------------------------------------------------------------------------------------------------
def _staging_room(monkeypatch, free_mib):
    from flliper.srt.planner import graph_pool_ledger as gpl

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (free_mib * MIB, 32111 * MIB))
    monkeypatch.setattr(SC, "_corridor_floor_bytes", lambda: FLOOR_MIB * MIB)
    monkeypatch.setattr(gpl, "last_private_free_or_none", lambda: None)  # the general cache is not counted
    return SC.staging_room_bytes(DEV)


def _batch(monkeypatch, free_mib):
    _staging_room(monkeypatch, free_mib)
    fake = type("T", (), {"device": DEV, "expert_bytes": EXPERT_BYTES, "s": type("S", (), {"seed_convert_batch": 8})()})()
    return int(ST.SwapTuner.convert_batch(fake, 192).value)


def test_repro_formb94_583_mib_free_was_batch_8(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_STAGE_BOOK_MIB", raising=False)
    # card_free_mib=583: soft = min(256, 583 - 512) = 71 MiB (was min(64, 71) = 64 MiB -> batch 8)
    assert _staging_room(monkeypatch, 583) == 71 * MIB
    assert _staging_room(monkeypatch, 1000) == 256 * MIB  # above the floor by 233, the booked room by 256
    assert _batch(monkeypatch, 1000) == 32


def test_the_hard_line_holds(monkeypatch):
    for free in (100, 400, 461, 512):
        assert _staging_room(monkeypatch, free) == 0, free
    assert _staging_room(monkeypatch, 600) == 88 * MIB


def test_book_zero_keeps_the_corridor_rule_only(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_STAGE_BOOK_MIB", "0")
    assert _staging_room(monkeypatch, 700) == 0
    assert _staging_room(monkeypatch, 2000) == (2000 - FLOOR_MIB) * MIB
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_STAGE_BOOK_MIB", "junk")
    assert SC.swap_stage_book_mib() == SC.SWAP_STAGE_BOOK_MIB_DEFAULT
