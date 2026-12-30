# SPDX-License-Identifier: Apache-2.0
"""formhp-roomflap-1028: the chunk room is lent only for rows that really prefill, given back without an old residue's wait, and
grown only when the measured balance says it saves time.

Evidence: formb143 (6c27ba5a8, ``boot_weg2_dkrnfnvfp4bbar1sw310281124_6c27ba5a8d_1028_112505.D.log``), 6 agents:
37 room grows, 24 of them for a prefill that fit WITHOUT the room (195-2498 rows, fits 1216-5056), 5 for a request the
admission then refused. "give 3904 MiB (was 2284) for a 16384-row chunk (fits 3072, remaining 19663)" for rid
32bb2765 (prompt 132047, device prefix 18944 = the agents' shared system prefix, host extent 112384) -> "Prefill batch
#new-token: 719, #cached-token: 131328". "remaining 135978|132230" for a request whose store read was in
flight -> "#988 LOADBACK ... prefix moved to 154752", a 134-token prefill.

Hand-back: a 2284 MiB residue "pays no row back yet (waits 2 s)"; a new 1620 MiB lend; its give-back was
held by that 2 s wait through 24 decode rounds (cold_total ~690 vs ~525), FORMHP-ROOM-HANDBACK ms=3270.

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
# The fix-D tests check the pre-lend repayment rule itself; the OOM step on its floor has its own test below.
_OOM_STEP_MIB = cf.LEND_KEEP_OOM_STEP_MIB
cf.LEND_KEEP_OOM_STEP_MIB = 0
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


class _Req:
    def __init__(self, n, dev=0, host=0, matched=0, span=0, start=0, rid="r"):
        self.rid = rid
        self.origin_input_ids = list(range(n))
        self.prefix_indices = list(range(dev))
        self.host_hit_length = host
        self.num_matched_prefix_tokens = matched
        if span:
            self._prefetch_span_tokens = span
            self._prefetch_registered_prefix_len = start


# ---------------------------------------------------------------------------------------------------------------------------
# 1. uncached_rows: the device prefix and the host hit are disjoint before the load-back
# ---------------------------------------------------------------------------------------------------------------------------
def test_repro_formb143_32bb_device_prefix_beside_a_host_extent_is_summed():
    # Prompt 132047, device 18944, host 112384, a stale policy match -> prefilled 719 (was counted 19663)
    r = _Req(132047, dev=18944, host=112384, matched=15488)
    assert cf.uncached_rows(r) == 719


@pytest.mark.parametrize("n,dev,host,real", [
    (134550, 18944, 113152, 2454),  # 974ce399: counted 21398
    (115555, 18944, 94464, 2147),   # b878bf4e: counted 21091
])
def test_formb143_more_agents_on_the_shared_prefix(n, dev, host, real):
    assert cf.uncached_rows(_Req(n, dev=dev, host=host)) == real


def test_after_the_load_back_the_host_part_is_not_counted_twice():
    # the load-back makes prefix_indices cover the host part; host_hit_length stays set (schedule_batch cache breakdown)
    assert cf.uncached_rows(_Req(132047, dev=131328, host=112384)) == 719


def test_a_device_prefix_at_least_the_host_hit_keeps_the_earlier_count():
    assert cf.uncached_rows(_Req(60000, dev=50000, host=10000)) == 10000
    assert cf.uncached_rows(_Req(60000, dev=50000, host=0)) == 10000
    assert cf.uncached_rows(_Req(60000)) == 60000  # nothing matched: the whole prompt


def test_a_fresh_policy_match_stays_a_floor():
    assert cf.uncached_rows(_Req(60000, dev=1000, host=0, matched=59000)) == 1000


def test_repro_formb143_eef3_a_registered_store_read_counts_its_target():
    # Prompt 154886, device 18944, host 22656 while the store read ran -> counted 132230 (113286 summed); the read
    # brought it to 154752 -> a 134-token prefill
    r = _Req(154886, dev=18944, host=22656, span=154752 - 131328, start=131328)
    assert cf.uncached_rows(r) == 134
    # a read that targets less than the match already holds changes nothing
    assert cf.uncached_rows(_Req(132047, dev=18944, host=112384, span=100, start=1000)) == 719


def test_formb143_the_round_tick_counts_no_long_prefill_for_a_short_turn(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_SEATED", "0")
    s = types.SimpleNamespace(waiting_queue=[_Req(132047, dev=18944, host=112384, matched=15488)], running_batch=None)
    assert hooks.long_prefill_waiting(s, gate=None) == 0
    s.waiting_queue.append(_Req(30000, rid="long"))
    assert hooks.long_prefill_waiting(s, gate=None) == 1


# ---------------------------------------------------------------------------------------------------------------------------
# 2. the give-back: a residue's wait does not hold a room grown after it
# ---------------------------------------------------------------------------------------------------------------------------
class _Card:
    def __init__(self, free_mib):
        self.free = free_mib * MIB

    def torch_stub(self):
        cuda = types.SimpleNamespace(is_available=lambda: True, synchronize=lambda: None, empty_cache=lambda: None,
                                     mem_get_info=lambda *a, **k: (self.free, 32111 * MIB), current_device=lambda: 0,
                                     current_stream=lambda: types.SimpleNamespace(cuda_stream=0))
        return types.SimpleNamespace(cuda=cuda, device=lambda *a, **k: None)


class _Arena:
    slots_boot = 175

    def mapped(self, k):
        return int(k) * 127 * MIB


class _Ex:
    """set_transient records the change; give_back_fit pays what the budget holds (whole bytes)."""

    def __init__(self, transient_mib, grow_ms=120.0):
        self.transient = transient_mib * MIB
        self.k = 74
        self.arena = _Arena()
        self.room_owed = False
        self.sets = []
        self.grow_ms = grow_ms
        self.last_handback = None

    def set_transient(self, n):
        old, self.transient = self.transient, int(n)
        self.sets.append(int(n))
        return types.SimpleNamespace(ms=self.grow_ms if n > old else 60.0)

    def give_back_fit(self, want, budget):
        return max(int(want), int(self.transient) - max(0, int(budget)))


def _fit(monkeypatch, card, ex):
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(cf, "room_linger_s", lambda: 0.0)
    monkeypatch.setattr(cf, "_host_general_cache", lambda: 0)
    monkeypatch.setattr(cf, "resident_cache_free_bytes", lambda *a, **k: 0)
    monkeypatch.setattr(cf, "handback_keep_bytes", lambda gc: (1944 * MIB, 400 * MIB, 0))
    monkeypatch.setitem(sys.modules, "torch", card.torch_stub())
    f = cf.ChunkFit(16384, 64)
    return f


def test_repro_formb143_a_residue_wait_does_not_hold_a_new_lend(monkeypatch):
    card = _Card(free_mib=3717)  # "card free 3717 MiB pays 1620 of 3904 MiB"
    ex = _Ex(transient_mib=3904)
    f = _fit(monkeypatch, card, ex)
    f._room_retry_t = time.monotonic() + 100.0  # The 2284 MiB residue waited ROOM_WAIT_RETRY_S
    f._room_wait_held = 2284 * MIB
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient < 3904 * MIB, ex.transient // MIB  # given back now, not after the residue's wait


def test_the_residue_itself_still_waits(monkeypatch):
    card = _Card(free_mib=3717)
    ex = _Ex(transient_mib=2284)
    f = _fit(monkeypatch, card, ex)
    f._room_retry_t = time.monotonic() + 100.0
    f._room_wait_held = 2284 * MIB
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient == 2284 * MIB and ex.sets == []


def test_a_map_failure_still_holds_every_give_back(monkeypatch):
    card = _Card(free_mib=3717)
    ex = _Ex(transient_mib=3904)
    f = _fit(monkeypatch, card, ex)
    f._room_retry_t = time.monotonic() + 100.0
    f._room_wait_held = None  # ROOM_RETRY_S after a tms map failure
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient == 3904 * MIB and ex.sets == []


def test_room_wait_records_the_residue_it_waits_for(monkeypatch):
    card = _Card(free_mib=1936)  # "card free 1936 MiB - keep 1944": no row back
    ex = _Ex(transient_mib=1966)
    f = _fit(monkeypatch, card, ex)
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient == 1966 * MIB and f._room_wait_held == 1966 * MIB and f._room_retry_t > time.monotonic()


# ---------------------------------------------------------------------------------------------------------------------------
# 3. the measured balance
# ---------------------------------------------------------------------------------------------------------------------------
def _rounds(fixed=876.0, per_tok=0.197, toks=(200, 500, 900, 1500, 2500, 4000, 6000, 9000, 12000)):
    return [(t, fixed + per_tok * t) for t in toks]


def test_chunk_fixed_ms_is_the_intercept_of_the_prefill_rounds():
    assert abs(cf.chunk_fixed_ms(_rounds()) - 876.0) < 1e-6
    assert cf.chunk_fixed_ms(_rounds()[:5]) is None  # too few rounds
    assert cf.chunk_fixed_ms([(1000, 900.0 + i) for i in range(10)]) is None  # no token spread
    assert cf.chunk_fixed_ms([(t, 2000.0 - 0.1 * t) for t in (100, 1000, 3000, 9000, 200, 400, 800, 1600)]) is None


def test_note_prefill_round_keeps_the_last_rounds(monkeypatch):
    monkeypatch.setattr(cf, "PREFILL_ROUNDS", [])
    for t, w in _rounds() * 10:
        cf.note_prefill_round(t, w)
    cf.note_prefill_round(0, 5.0)  # no tokens: not a round
    assert len(cf.PREFILL_ROUNDS) == cf.PREFILL_ROUNDS_KEEP and abs(cf.chunk_fixed_ms() - 876.0) < 1e-6


def test_the_prefill_clock_feeds_the_rounds(monkeypatch):
    from flliper.srt.layers.moe.formhp_cold_stream import PrefillClock

    monkeypatch.setattr(cf, "PREFILL_ROUNDS", [])
    pc = PrefillClock(rank=0, emit=lambda line: None)
    pc.emit_bw = lambda line: None
    pc.active, pc.tokens, pc.t0, pc.since_prev_ms = True, 719, time.perf_counter() - 1.0, -1.0
    pc.end_window()
    assert len(cf.PREFILL_ROUNDS) == 1 and cf.PREFILL_ROUNDS[0][0] == 719 and cf.PREFILL_ROUNDS[0][1] >= 1000.0


def _window_rounds(n=40):
    """review holdprice-1108 M1: the decode rounds that ran in the hand-back window (formb143: decode rounds on the lent slots) --
    the one-shot's cold term is bounded by them x the round price (seed HOLD_ROUND_SEED_MS while none is measured); 40 x 50 ms
    covers every window below, so the cold term stays frac x the window as asserted."""
    cf.DECODE_COLD["return"][1] += n


def test_a_closed_hand_back_prices_the_lend():
    f = cf.ChunkFit(16384, 64)
    ex = _Ex(transient_mib=0)
    f._note_lend(types.SimpleNamespace(ms=129.0))
    saved_ret = list(cf.DECODE_COLD["return"])
    _window_rounds()
    ex.last_handback = {"ms": 576.0, "shrink_ms": 61.0, "fill_ms": 10.0, "interrupted": ""}
    f._fold_handback(ex)
    assert abs(f.room_cost_ms - (129.0 + 61.0 + 10.0 + cf.ROOM_DECODE_COLD_FRAC * 576.0)) < 1e-6
    first = f.room_cost_ms
    f._fold_handback(ex)  # the same record twice: folded once
    assert f.room_cost_ms == first
    f._note_lend(types.SimpleNamespace(ms=100.0))
    ex.last_handback = {"ms": 9000.0, "shrink_ms": 0.0, "fill_ms": 0.0, "interrupted": "a new chunk-room lend"}
    f._fold_handback(ex)  # interrupted: the lend goes on, nothing priced
    assert f.room_cost_ms == first and f._lend_open
    _window_rounds()
    ex.last_handback = {"ms": 1000.0, "shrink_ms": 50.0, "fill_ms": 5.0, "interrupted": ""}
    f._fold_handback(ex)
    cf.DECODE_COLD["return"][:] = saved_ret
    cost2 = 100.0 / 2 + 50.0 + 5.0 + cf.ROOM_DECODE_COLD_FRAC * 1000.0  # review R2: two lends bundled, priced per lend
    assert abs(f.room_cost_ms - ((1 - cf.ROOM_COST_EMA) * first + cf.ROOM_COST_EMA * cost2)) < 1e-6


def _grow_fit(monkeypatch, cost_ms, rounds):
    monkeypatch.setattr(cf, "PREFILL_ROUNDS", list(rounds))
    monkeypatch.setattr(cf, "room_min_saved_chunks", lambda: 2)
    ex = _Ex(transient_mib=0)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    f = cf.ChunkFit(16384, 64)
    f._avail = 2400 * MIB
    f.room_cost_ms = cost_ms
    return f, ex


def test_the_balance_refuses_a_grow_that_costs_more_than_it_saves(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_LONGREST", "0")  # formhp-paket-p-1104: this pins the old gates (a long rest now gets the long-rest room, test_formhp_paket_p_1104)
    # 3 chunks of 3072 -> 1: saves 2 x 876 = 1752 ms against a measured lend cost of 2400 ms
    f, ex = _grow_fit(monkeypatch, 2400.0, _rounds())
    with caplog.at_level("INFO"):
        f.room(3072, 9000, decode_live=True, long_queued=False)
    assert ex.transient == 0 and f.room_balance_refusals == 1
    assert any("lend cost 2400 ms" in r.getMessage() for r in caplog.records)


def test_the_balance_grows_when_the_saved_chunks_pay(monkeypatch):
    f, ex = _grow_fit(monkeypatch, 390.0, _rounds())  # formb143: ~129 + 61 + 10 + 0.32 x 576
    f.room(3072, 9000, decode_live=True, long_queued=False)
    assert ex.transient > 0 and f.last_room_grow and f._lend_open and f._lend_ms == 120.0


def test_unmeasured_the_deadband_alone_decides_as_before(monkeypatch):
    f, ex = _grow_fit(monkeypatch, None, [])
    f.room(3072, 9000, decode_live=True, long_queued=False)
    assert ex.transient > 0
    f2, ex2 = _grow_fit(monkeypatch, None, [])
    f2.room(3072, 4000, decode_live=True, long_queued=False)  # 2 chunks -> 1: saves 1 < 2, nothing measured
    assert ex2.transient == 0


@pytest.mark.parametrize("cost_ms,grows", [(10.0, True), (870.0, True), (880.0, False), (2400.0, False)])
def test_one_pass_fewer_takes_the_room_when_its_measured_ms_pay(monkeypatch, caplog, cost_ms, grows):
    """qwen-uebertrag-1223 (no minimum gain of our own, a measured one counts): a pass is 876 ms by itself, a lend has cost ``cost_ms``."""
    f, ex = _grow_fit(monkeypatch, cost_ms, _rounds())
    monkeypatch.setattr(cf, "decode_balance", lambda *a, **k: None)
    with caplog.at_level("INFO"):
        f.room(3072, 4000, decode_live=False, long_queued=False)  # 2 chunks -> 1
    assert (ex.transient > 0) is grows
    assert grows or f"one pass is 876 ms by itself, a lend cost {cost_ms:.0f} ms, both measured" in caplog.text
    f, ex = _grow_fit(monkeypatch, 0.0, _rounds())
    f.room(3072, 3000, decode_live=False, long_queued=False)      # saves no pass: never
    assert ex.transient == 0


# ---------------------------------------------------------------------------------------------------------------------------
# 4. formhp-roomflap2-1028 (formb145 bd5bc7a8a, boot_..._1028_122123.D.log): the give-back repays to the pre-lend card, and a
#    follow-up grow of the same lend is repaid with it
# ---------------------------------------------------------------------------------------------------------------------------
def _floor() -> int:
    """formhp-stageroom-1028: the give-back's floor = the swap staging's hard line + user reserve + its booked room."""
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    return (max(cf.NEAR_OOM_MIB, SC.SWAP_HARD_MIB) * MIB + cf.user_reserve_bytes() + cf.handback_stage_bytes()
            + cf.LEND_KEEP_OOM_STEP_MIB * MIB)


def test_repro_formb153_the_floor_leaves_the_staging_its_booked_room(monkeypatch):
    """formhp-stageroom-1028 (formb153 FORMHP-SWAPROOM "free 1113-1449 MiB, room 0 MiB"; staging 1.2-4.4 GB/s since formb146 vs
    10.5-11.3 in formb141/145): a give-back at the floor leaves the staging its booked room above its own hard line."""
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 640 * MIB)
    f = cf.ChunkFit(16384, 64)
    f._lend_avail0 = 1599 * MIB
    keep = f.lend_keep_bytes(1944 * MIB, 1599 * MIB)  # the pre-lend avail is all cache: the floor decides
    staging_line = SC.SWAP_HARD_MIB * MIB + 640 * MIB
    assert keep - staging_line >= SC.swap_stage_book_mib() * MIB > 0
    assert keep >= (cf.NEAR_OOM_MIB + 640) * MIB  # near-OOM + user reserve still respected


def test_lend_keep_is_the_pre_lend_avail_less_the_cache_still_held(monkeypatch):
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 640 * MIB)
    f = cf.ChunkFit(16384, 64)
    assert f.lend_keep_bytes(1944 * MIB, 460 * MIB) == 1944 * MIB  # no baseline: the plan keep
    f._lend_avail0 = 1599 * MIB  # CHUNK-FIT avail=1599 MiB before the lend
    assert f.lend_keep_bytes(1944 * MIB, 460 * MIB) == max(1139 * MIB, _floor())
    assert f.lend_keep_bytes(1944 * MIB, 1500 * MIB) == _floor()  # floor: staging line + user reserve + booked staging room
    f._lend_avail0 = 9000 * MIB
    assert f.lend_keep_bytes(1944 * MIB, 0) == 1944 * MIB  # never more than the plan keep


def test_repro_formb145_the_give_back_repays_to_the_pre_lend_card(monkeypatch):
    # "card free 3663 MiB pays 1694 of 3670 MiB; keeps 1944 ... general cache left 460 MiB" -> 1976 MiB owed for good
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 640 * MIB)
    card = _Card(free_mib=3663)
    ex = _Ex(transient_mib=3670)
    f = _fit(monkeypatch, card, ex)
    monkeypatch.setattr(cf, "_host_general_cache", lambda: 460 * MIB)
    f._lend_avail0 = 1599 * MIB
    f.room(16384, 0, decode_live=True, long_queued=False)
    keep = max(1139 * MIB, _floor())  # formhp-stageroom-1028: the staging's booked room stays free on top of the pre-lend card
    # formhp-ackroom-1028 OWED STEP: the rest (no prefill wants it) repays one step further toward the pre-lend card (1139)
    step = min(cf.ROOM_OWED_STEP_MIB * MIB, keep - max(1139 * MIB, (cf.NEAR_OOM_MIB + 640 + cf.LEND_KEEP_OOM_STEP_MIB) * MIB))
    assert ex.transient == 3670 * MIB - (3663 * MIB - keep) - step, ex.transient // MIB
    assert f.lend_keep_lowered == 1


def test_without_a_baseline_the_give_back_keeps_the_plan_line(monkeypatch):
    card = _Card(free_mib=3663)
    ex = _Ex(transient_mib=3670)
    f = _fit(monkeypatch, card, ex)
    monkeypatch.setattr(cf, "_host_general_cache", lambda: 460 * MIB)
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient == (3670 - (3663 - 1944)) * MIB and f.lend_keep_lowered == 0


def test_the_lend_baseline_is_taken_at_the_opening_grow_and_cleared_when_repaid(monkeypatch):
    f, ex = _grow_fit(monkeypatch, None, [])
    f.room(3072, 40000, decode_live=True, long_queued=False)
    assert ex.transient > 0 and f._lend_avail0 == 2400 * MIB
    f._avail = 5000 * MIB  # a follow-up grow of the same lend (held > 0): the baseline stays the pre-lend card
    monkeypatch.setattr(cf, "fit_rows", lambda *a, **k: 3072 if a[1] <= 2400 * MIB else 16384)
    f.room(3072, 40000, decode_live=True, long_queued=False)
    assert f._lend_avail0 == 2400 * MIB
    card = _Card(free_mib=30000)
    monkeypatch.setitem(sys.modules, "torch", card.torch_stub())
    monkeypatch.setattr(cf, "_host_general_cache", lambda: 0)
    monkeypatch.setattr(cf, "resident_cache_free_bytes", lambda *a, **k: 0)
    f._room_need_t = None
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient == 0 and f._lend_avail0 is None


def test_review_r1_a_stale_lend_cost_decides_nothing(monkeypatch):
    f, ex = _grow_fit(monkeypatch, 2400.0, _rounds())
    t = [1000.0]
    f.clock = lambda: t[0]
    f._cost_t = 1000.0
    assert f.room_balance(2) is not None
    t[0] += cf.ROOM_COST_TTL_S + 1.0
    assert f.room_balance(2) is None
    f.room(3072, 9000, decode_live=True, long_queued=False)  # the deadband alone: 3 -> 1 chunks, grown (a new measurement)
    assert ex.transient > 0


def test_review_r2_bundled_lends_are_priced_per_lend():
    f = cf.ChunkFit(16384, 64)
    ex = _Ex(transient_mib=0)
    f._note_lend(types.SimpleNamespace(ms=120.0))
    ex.last_handback = {"ms": 100.0, "shrink_ms": 0.0, "fill_ms": 0.0, "interrupted": "a new chunk-room lend"}
    f._fold_handback(ex)
    f._note_lend(types.SimpleNamespace(ms=80.0))
    saved_ret = list(cf.DECODE_COLD["return"])
    _window_rounds()
    ex.last_handback = {"ms": 500.0, "shrink_ms": 60.0, "fill_ms": 10.0, "interrupted": ""}
    f._fold_handback(ex)
    cf.DECODE_COLD["return"][:] = saved_ret
    assert abs(f.room_cost_ms - ((120.0 + 80.0) / 2 + 60.0 + 10.0 + cf.ROOM_DECODE_COLD_FRAC * 500.0)) < 1e-6
    assert f._lend_parts == 1 and not f._lend_open


def test_oom_step_raises_only_the_lend_keep_floor():
    """formb146 c56301739: torch OOM (88 MiB, 7 MiB free) in the eager forward right after a give-back that kept
    1040 MiB. The OOM step (user OOM strategy, 256-MiB steps) lifts the floor of lend_keep_bytes and nothing else."""
    f = cf.ChunkFit(16384, 64)
    f._lend_avail0 = 1599 * MIB
    base = _floor()
    try:
        cf.LEND_KEEP_OOM_STEP_MIB = 0
        low = f.lend_keep_bytes(1944 * MIB, 1599 * MIB)
        cf.LEND_KEEP_OOM_STEP_MIB = 256
        high = f.lend_keep_bytes(1944 * MIB, 1599 * MIB)
    finally:
        cf.LEND_KEEP_OOM_STEP_MIB = 0
    assert low == base
    assert high == base + 256 * MIB
    # formhp-lendpeak-1028: the cause is fixed in room() (pass_width), so the shipped step is back down to 0; the env raises it
    assert _OOM_STEP_MIB == 0


# ---------------------------------------------------------------------------------------------------------------------------
# 5. formhp-lendpeak-1028 (formb146 c56301739, boot_..._1028_131130.D.log, TP0 torch OOM): a give-back inside a
#    prefill pass keeps the price of the width that pass was decided at
# ---------------------------------------------------------------------------------------------------------------------------
def _formb146(monkeypatch):
    # "FORMHP-CHUNK-FIT rows=7552 ... need=2905 MiB avail=3311 MiB (free 1409 + cache 2670 - graph-private 763)";
    # "give 3436 MiB (was 3907) for a 64-row chunk (fits 7552, remaining 2) -> ok (partial: card free 2035 MiB pays 471 of
    # 3907 MiB; keeps 1040 ...; general cache left 1281 MiB ... keep lowered 1944 -> 1040 MiB = the pre-lend avail 1615 MiB -
    # general cache 1281 MiB" -> "#969 EXTENT ... ('9617a4cb..', 2 rows), ('6a53397a..', 7488 rows)" -> OOM 88 MiB, 7 MiB free
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 640 * MIB)
    monkeypatch.setattr(cf, "LEND_KEEP_OOM_STEP_MIB", 0)
    card = _Card(free_mib=2035)
    ex = _Ex(transient_mib=3907)
    f = _fit(monkeypatch, card, ex)
    monkeypatch.setattr(cf, "_host_general_cache", lambda: 1281 * MIB)
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: (2905 if rows >= 7552 else 64) * MIB)
    f._lend_avail0 = 1615 * MIB
    return f, ex


def test_repro_formb146_a_give_back_inside_the_pass_keeps_the_decided_width_free(monkeypatch):
    f, ex = _formb146(monkeypatch)
    f.room(7552, 2, decode_live=False, long_queued=False, pass_width=7552)
    assert ex.transient == 3907 * MIB, ex.transient // MIB  # the 7490-row pass keeps its room; nothing mapped under it


def test_formb146_without_a_decided_pass_the_give_back_pays_as_before(monkeypatch):
    f, ex = _formb146(monkeypatch)
    f.room(7552, 2, decode_live=False, long_queued=False)  # the round tick's call: no width decided yet
    assert ex.transient < 3907 * MIB  # the next decide prices the width against what is left


def test_chunk_fit_width_hands_the_decided_width_to_the_room(monkeypatch):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("_rf_rg", Path(__file__).with_name("test_formhp_roomgate_1028.py"))
    RGT = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(RGT)
    s = RGT._sched([RGT._Req("short", 3000, dev=0)], avail=200000)
    seen = []
    s._formhp_chunk_fit.room = lambda rows_fit, remaining, decoding=False, **k: seen.append((rows_fit, k.get("pass_width")))
    hooks.chunk_fit_width(s, 16384)
    assert seen == [(960, 960)]
