# SPDX-License-Identifier: Apache-2.0
"""formhp-handback-1027: the chunk room hands the 5090's expert rows back WHOLE before the first decode round after a prefill.


Evidence (boot logs /srv/flliper/docker-acceptance/nf-formb/evidence/):
* formb99 7c4dad035 (_105411): the last long chunk, decode, the room back only (linger),
  "give 904 MiB (was 4054) ... partial ... keeps 1280 = line 768 + decode cache 512" -> 904/802 MiB lent for good;
  FILL cut at FILL_MAX_MS (1050 promoted, free_left=390 one tick = one decode round later);
* formb98 d04fcaf41 (_102247): 494 MiB residue "keeps 983 = line 768 + decode cache 215";
* formb101 ed66dd754 (_114844): 626 MiB residue.

Pinned: the lent experts are recorded at the lend and restored EXACTLY (hottest first), the fill of a hand-back is not cut per
tick, FORMHP-ROOM-HANDBACK names ms / MiB / rows; the room's give-back keeps only near-OOM + the decode's own cache; no linger
while a decode waits; the last long chunk's surplus goes back before it runs; a short queued request never holds the room.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

H, C = ke.TIER_HOST, ke.TIER_CPU
MIB = 1 << 20


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_hb_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KV = _sibling("test_formhp_kv_elastic_1026")  # the fake card world (FakeStore / ArenaRows / the card mover)
SF = _sibling("test_formhp_swapfast_1027")  # the fake driver-free card + a real give_back_fit on a fake arena


@pytest.fixture(autouse=True)
def _reset():
    ke.set_boot_tokens(None)
    ke.install(None)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


# ---------------------------------------------------------------------------------------------------------------------------
# 1. the restore plan: exactly the lent experts, hottest first
# ---------------------------------------------------------------------------------------------------------------------------
def test_restore_plan_takes_the_lent_experts_before_hotter_cpu_experts():
    tier, slot, row, _ = KV._layer()
    tier[[1, 3, 5]] = C  # lent: 1, 3, 5 demoted into their standby rows 4, 6, 8
    slot[[1, 3, 5]] = -1
    row[1], row[3], row[5] = 4, 6, 8
    heat = np.array([9, 1, 8, 2, 7, 3, 0, 0, 0, 5, 6, 4], np.float64)  # 9..11 are hotter than the lent ones (prefill heat)
    assert ke.plan_layer_grow(tier, slot, row, heat, 6) == [(10, 1, 1), (9, 0, 3), (11, 2, 5)]  # before: the prefill-hot ones
    got = ke.plan_layer_restore(tier, slot, row, heat, 6, {1: 4, 3: 6, 5: 8})
    assert got == [(5, 8, 1), (3, 6, 3), (1, 4, 5)]  # the lent set, hottest first, into the free slots
    # a lent expert the cascade placed elsewhere meanwhile is skipped; a free slot left over takes the hottest other one
    tier[3], row[3] = KV.P1, -1
    got = ke.plan_layer_restore(tier, slot, row, heat, 6, {1: 4, 3: 6, 5: 8})
    assert got == [(5, 8, 1), (1, 4, 3), (10, 1, 5)]
    assert ke.plan_layer_restore(tier, slot, row, heat, 6, None) == ke.plan_layer_grow(tier, slot, row, heat, 6)


# ---------------------------------------------------------------------------------------------------------------------------
# 2. the executor: the lend is recorded, the hand-back restores it in one fill and names it
# ---------------------------------------------------------------------------------------------------------------------------
def _lent_world():
    w = KV._card_world()
    w.ex.set_transient(600)  # the chunk room lends 3 rows per layer: the 3 coldest host experts 1, 3, 5 go to the CPU tier
    assert w.ex.k == 3
    for l in range(w.L):
        assert w.ex.lent[l] == {1: 4, 3: 6, 5: 8}
    return w


def test_a_kv_grow_is_not_a_lend():
    w = KV._card_world()
    w.ex.grow(7000)
    assert w.ex.lent == {}


def test_the_hand_back_restores_exactly_the_lent_rows_and_names_it(caplog, monkeypatch):
    w = _lent_world()
    monkeypatch.setattr(ke, "FILL_MAX_MS", 0.0)  # the per-tick cut would stop after one batch -- the hand-back is not cut
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        w.ex.set_transient(0)
        hb = w.ex.handback_check()
    assert hb and hb["rows"] == 6 and hb["lent_back"] == 6 and hb["lent_rows"] == 6 and hb["residue_mib"] == 0.0
    assert hb["fills"] == 1 and hb["fill_waits"] == 0 and hb["ms"] >= 0.0 and hb["bytes"] > 0
    for l in range(w.L):
        # the decode's placement is back: 0..5, not the prefill-hot CPU experts 9/10/11 (plan_layer_grow would take those)
        assert sorted(np.nonzero(w.live.tier_of[l].numpy() == H)[0].tolist()) == [0, 1, 2, 3, 4, 5]
    KV._host_bytes_match(w)
    assert w.ex.lent == {} and w.ex._handback is None
    assert w.store.mover.calls == [2, 1, 2, 1]  # every batch in the one fill, despite FILL_MAX_MS = 0
    line = [r.getMessage() for r in caplog.records if ke.HANDBACK_MARK in r.getMessage()]
    assert len(line) == 1
    for key in ("ms=", "mib=", "rows=6", "lent_rows=6", "lent_back=6", "residue_mib=0.0", "why=prefill-done"):
        assert key in line[0], (key, line[0])


def test_without_a_hand_back_the_fill_keeps_its_per_tick_cut(monkeypatch):
    """The negative control: the same lend given back with no hand-back open is cut after one batch (FILL_MAX_MS = 0)."""
    w = _lent_world()
    monkeypatch.setattr(ke, "FILL_MAX_MS", 0.0)
    monkeypatch.setattr(ke, "room_hold_s", lambda: 0.0)  # formhp-kvahead-1027: a give-back WITHOUT a hand-back is held
    w.ex.set_transient(0)  # FLLIPER_FORMHP_KV_ROOM_HOLD_S after the lend; this control pins the fill cut, not the hold
    assert w.store.mover.calls == [2] and w.ex._want_fill  # one batch, the rest next tick (a decode round later)


def test_a_busy_channel_holds_the_hand_back_open_and_names_why(caplog):
    w = _lent_world()
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    w.state["busy"] = "a round is in flight"
    w.ex.set_transient(0)  # the rows are mapped back; the fill waits for the channel
    assert w.ex.transient == 0 and w.ex.handback_check() is None and w.ex._handback["fill_waits"] == 1
    with caplog.at_level(logging.WARNING, logger=ke.logger.name):
        assert w.ex.handback_check(now=w.ex._handback["t0"] + ke.HANDBACK_LATE_S + 0.1) is None
    assert "still open" in caplog.text and "a round is in flight" in caplog.text
    w.state["busy"] = None
    w.ex.fill_free()  # the next tick
    hb = w.ex.handback_check()
    assert hb and hb["lent_back"] == 6 and hb["fill_waits"] == 1


def test_rows_the_kv_took_meanwhile_are_displaced_not_owed():
    w = _lent_world()
    w.ex.handback_start("prefill-done")
    w.ex.tokens = 2000  # the KV stage grew during the prefill: 100 B of KV keep one row (both layers) -> k comes back to 5
    w.ex._k_cache.clear()
    w.ex.set_transient(0)
    hb = w.ex.handback_check()
    assert hb is not None and hb["lent_back"] == 4 and hb["displaced"] == 2 and w.ex.lent == {}


def test_a_new_lend_interrupts_an_open_hand_back_by_name(caplog):
    w = _lent_world()
    w.ex.handback_start("last-chunk")
    w.ex.set_transient(400)  # the last chunk's surplus goes back (one row per layer)
    assert w.ex._handback is not None and w.ex._handback["lent_back"] == 2
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        w.ex.set_transient(600)  # the next long prompt lends again before the rest came back
    assert w.ex._handback is None and "INTERRUPTED by a new chunk-room lend" in caplog.text
    assert all(len(d) == 3 for d in w.ex.lent.values())  # the ledger keeps every row still lent (and the new one)


# ---------------------------------------------------------------------------------------------------------------------------
# 3. the keep line: near-OOM + the decode's own cache, no corridor / staging plan target
# ---------------------------------------------------------------------------------------------------------------------------
def test_handback_keep_is_near_oom_plus_the_decode_cache(monkeypatch):
    # formhp-keepverify-1028: plus the side bookings that run beside the decode (sampling verify: geometry, unset here = 0;
    # the swap staging's booked room) -- formb130 died inside "keeps 912 = line 400 + decode cache 512"
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_STAGE_BOOK_MIB", raising=False)
    side = cf.handback_side_bytes()
    assert side == cf.decode_verify_bytes() + SC.swap_stage_book_mib() * MIB
    assert cf.handback_keep_bytes(None) == (cf.NEAR_OOM_MIB * MIB + side, cf.NEAR_OOM_MIB * MIB, 0)
    keep, line, regrow = cf.handback_keep_bytes(2000 * MIB)
    assert line == cf.NEAR_OOM_MIB * MIB and regrow == SC.SWAP_DECODE_RESERVE_MIB * MIB and keep == line + regrow + side
    assert cf.handback_keep_bytes(215 * MIB)[2] == 215 * MIB
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_KEEP_VERIFY", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_KEEP_STAGE", "0")
    assert cf.handback_keep_bytes(2000 * MIB) == ((cf.NEAR_OOM_MIB + SC.SWAP_DECODE_RESERVE_MIB) * MIB,
                                                  cf.NEAR_OOM_MIB * MIB, SC.SWAP_DECODE_RESERVE_MIB * MIB)


def _room(monkeypatch, card, ex, linger=5.0):
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(cf, "room_linger_s", lambda: linger)
    monkeypatch.setattr(cf, "_host_general_cache", lambda: card.gc)
    monkeypatch.setattr(SC, "_corridor_floor_bytes", lambda: SF.FLOOR_MIB * MIB)
    monkeypatch.setitem(sys.modules, "torch", card.torch_stub())
    f = cf.ChunkFit(16384, 64)
    f._avail = card.free
    return f


def test_repro_formb99_the_plan_line_left_904_mib_the_hand_back_line_only_what_the_card_lacks(monkeypatch):
    """Card free 4465 MiB after the empty_cache, 4054 MiB lent. The plan line (768 + decode cache 512) paid 3150 and
    left 904 MiB lent for good. The hand-back line (near-OOM 400 + the decode's cache 512) pays all but what the card
    physically lacks for near-OOM + the decode cache above the rows (4054 + 912 - 4465 = 501 MiB, granule-rounded) -- that rest
    is a retained allocation, not a plan target (named by FORMHP-ROOM-HANDBACK residue_mib). A card that holds what it held
    before the loan gets every row back."""
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_STAGE_BOOK_MIB", raising=False)
    old = SF._Card(free_mib=4465 - 512, general_cache_mib=512)
    ex_old = SF._elastic(old, transient_mib=4054)
    _room(monkeypatch, old, ex_old, linger=0.0).room(16384, 0)  # the legacy call: the plan line
    res_old = ex_old.transient // MIB
    same = SF._Card(free_mib=4465 - 512, general_cache_mib=512)
    ex_same = SF._elastic(same, transient_mib=4054)
    _room(monkeypatch, same, ex_same).room(16384, 0, decode_live=True, long_queued=False)
    res_new = ex_same.transient // MIB
    side = cf.handback_side_bytes() // MIB  # formhp-keepverify-1028: the swap staging's booked room (+ the verify, unset here)
    lacks = 4054 + cf.NEAR_OOM_MIB + 512 + side - 4465
    assert res_old > 800 and lacks <= res_new < lacks + SF.LEVEL // MIB + 1 and res_new < res_old, (res_old, res_new)
    new = SF._Card(free_mib=4054 + 400 + 512 + side + 60 - 512, general_cache_mib=512)
    ex_new = SF._elastic(new, transient_mib=4054)
    _room(monkeypatch, new, ex_new).room(16384, 0, decode_live=True, long_queued=False)
    assert ex_new.transient < SF.LEVEL, ex_new.transient // MIB  # all rows mapped (a sub-granule rest maps nothing)
    assert new.free >= (cf.NEAR_OOM_MIB + 512 + side) * MIB  # the hard line + the decode's cache + the side bookings stay free


# ---------------------------------------------------------------------------------------------------------------------------
# 4. the linger: only when nothing decodes AND another long prefill waits
# ---------------------------------------------------------------------------------------------------------------------------
def _held(monkeypatch, linger=5.0):
    card = SF._Card(free_mib=9000, general_cache_mib=100)
    ex = SF._elastic(card, transient_mib=2000)
    f = _room(monkeypatch, card, ex, linger=linger)
    f._room_need_t = f.clock()  # the last long chunk was decided just now
    return f, ex


@pytest.mark.parametrize("decode_live,long_queued,kept", [
    (True, False, False),   # formb99: a decode waits -> back at once
    (True, True, False),    # a decode waits, a long prompt queued that was not admitted -> back (the decode gets its experts)
    (False, False, False),  # nothing decodes, nothing long queued -> back
    (False, True, True),    # formb82: nothing decodes, the next long prompt queued -> the room lingers for it
])
def test_the_room_lingers_only_when_nothing_decodes_and_another_long_prefill_waits(monkeypatch, decode_live, long_queued,
                                                                                   kept):
    f, ex = _held(monkeypatch)
    f.room(16384, 0, decode_live=decode_live, long_queued=long_queued)
    assert (ex.transient == 2000 * MIB) is kept


def test_legacy_call_keeps_the_time_linger(monkeypatch):
    f, ex = _held(monkeypatch)
    f.room(16384, 0)
    assert ex.transient == 2000 * MIB and f._room_said[1] == "linger"


# ---------------------------------------------------------------------------------------------------------------------------
# 5. the last long chunk gives its surplus back before it runs
# ---------------------------------------------------------------------------------------------------------------------------
def test_the_last_chunk_gives_its_surplus_back_before_it_runs(monkeypatch):
    f, ex = _held(monkeypatch)
    f.sample = (8192, 3000 * MIB)
    monkeypatch.setattr(cf, "plan_need_bytes", lambda rows: 0)  # the measured sample prices it: 3000 MiB at 8192 rows
    f._avail = 6000 * MIB  # the tail of 1300 rows needs far less than the room + the card hold
    f.room(4096, 1300, decode_live=False, long_queued=False)
    assert ex.transient < 2000 * MIB and f.last_chunk_trim is True  # back now, not after the linger
    f2, ex2 = _held(monkeypatch)
    f2.sample, f2._avail = (8192, 3000 * MIB), 6000 * MIB
    f2.room(4096, 1300, decode_live=False, long_queued=True)  # another long prompt waits, nothing decodes: kept for it
    assert ex2.transient == 2000 * MIB and f2.last_chunk_trim is False


# ---------------------------------------------------------------------------------------------------------------------------
# 6. the round tick: a short queued request never holds the room; a waiting long prompt holds it only while it prefills next
# ---------------------------------------------------------------------------------------------------------------------------
class _Req:
    def __init__(self, n, done=False):
        self.origin_input_ids = list(range(n))
        self.prefix_indices = []
        self._done = done

    def finished(self):
        return self._done


class _Mode:
    def __init__(self, extend):
        self._e = extend

    def is_extend(self):
        return self._e

    def is_decode(self):
        return not self._e


def _sched(waiting=(), running=(), last_extend=True, last_reqs=()):
    calls = []
    fit = types.SimpleNamespace(cap=16384, room=lambda *a, **k: calls.append((a, k)))
    rb = types.SimpleNamespace(reqs=list(running), is_empty=lambda: not running)
    lb = types.SimpleNamespace(forward_mode=_Mode(last_extend), reqs=list(last_reqs))
    s = types.SimpleNamespace(_formhp_chunk_fit=fit, chunked_req=None, waiting_queue=list(waiting), running_batch=rb,
                              last_batch=lb)
    return s, calls


class _Ex:
    def __init__(self):
        self.transient = 1000 * MIB
        self._handback = None
        self.started = []

    def handback_start(self, why):
        self.started.append(why)
        self._handback = {"t_end": None}

    def handback_mark_end(self):
        self._handback["t_end"] = 1.0

    def handback_check(self):
        return None


def test_repro_formb99_a_short_queued_request_does_not_hold_the_room():
    s, calls = _sched(waiting=[_Req(300)], last_reqs=[_Req(9000)])
    ex = _Ex()
    assert hooks.handback_tick(s, ex) == "give-back"
    assert calls == [((16384, 0), {"decode_live": True, "long_queued": False})]  # the prefilled request decodes next
    assert ex.started == ["prefill-done"] and ex._handback["t_end"] == 1.0


def test_a_long_prompt_that_prefills_next_keeps_the_room_for_its_pass():
    s, calls = _sched(waiting=[_Req(30000)], running=[_Req(10)], last_extend=True, last_reqs=[_Req(9000)])
    assert hooks.handback_tick(s, _Ex()).startswith("held") and calls == []


def test_a_long_prompt_that_was_not_admitted_while_the_decode_ran_releases_the_room():
    s, calls = _sched(waiting=[_Req(30000)], running=[_Req(10)], last_extend=False)
    assert hooks.handback_tick(s, _Ex()) == "give-back"
    assert calls[0][1] == {"decode_live": True, "long_queued": True}


def test_nothing_lent_nothing_done():
    s, calls = _sched()
    ex = _Ex()
    ex.transient = 0
    assert hooks.handback_tick(s, ex) is None and calls == []
