# SPDX-License-Identifier: Apache-2.0
"""formhp-latte-1029: the client "Latte" (latte_bench.py, 4k prompt, 150 tokens, thinking off) of formb176 (eb24ec838,
boot_weg2_dkrnfnvfp4bbar1sw310290102_eb24ec838d_1029_010304.D.log, TP0, window). CPU only, one file, plain
pytest, never -n.

1. FILL STAGE FREE + OWED STEP AFTER FILL -- the hand-back's async fill ran at one expert per batch:
   shrink 2506 -> 762 MiB ("card free 3235 MiB pays 1744", keep 1408 = the pre-lend card), then "owed step 220 MiB below
   the staging floor 1408 MiB toward 1040 MiB"; "FORMHP-KVELASTIC fill ... promoted=858 ... gbps=0.94 batch=1/16
   pool_mib=5.3 wall_ms=2515.9"; "FORMHP-ROOM-HANDBACK ms=3524.8 ... fill_wall_ms=3380.9". The fill line (near-OOM 400 +
   user reserve 640 + verify 136 + staging 256 = 1432 MiB) stood above the keep (1408), so the batch was what the fill stream's
   pool already held (one expert). Batches >= 3/16 in the same boot ran 3.2-5.1 GB/s. Bisect over the evidence logs:
   formb156 72410cec5 (no owed step) batches 10-16/16, hand-back p50 581 ms; formb157 7808f74c2 / formb158 3ea0dfc4a (ackroom's
   owed step) batches 1-6/16, p50 1400-1570 ms.
2. ROOM TAIL SLACK -- "give 2506 MiB (was 0) for a 4096-row chunk (fits 64, remaining 4066)" -> "widens it: 64 -> 4032
   rows" 576 -> 3520 (remaining 3553): the 34/33-row rest ran as its own pass (PDFLIP-VRAM-PEAK window_ms=464).
"""

from __future__ import annotations

import os
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
SWITCHES = ("FLLIPER_FORMHP_FILL_STAGE_FREE", "FLLIPER_FORMHP_OWED_STEP_AFTER_FILL", "FLLIPER_FORMHP_ROOM_TAIL_SLACK",
            "FLLIPER_FORMHP_OWED_STEP_FILL_WAIT_S", "FLLIPER_FORMHP_ROOM_TAIL_DRIFT_MIB")


@pytest.fixture(autouse=True)
def _knobs(monkeypatch):
    for k in SWITCHES:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 640 * MIB)  # formb176 --rank-user-reserve-mib 640 on the 5090
    monkeypatch.setattr(cf, "decode_verify_bytes", lambda: 136 * MIB)  # "sampling verify booked 136 MiB"
    monkeypatch.setattr(cf, "handback_stage_bytes", lambda: 256 * MIB)  # "swap staging 256 MiB"
    monkeypatch.setattr(cf, "_swap_job_active", lambda: False)  # "no swap job in flight"
    yield


# ---------------------------------------------------------------------------------------------------------------------------
# 1a. the fill line books the swap staging only while a swap job stages
# ---------------------------------------------------------------------------------------------------------------------------

def test_fill_line_leaves_the_staging_room_to_the_fill_when_no_job_stages():
    assert cf.handback_fill_line_bytes() // MIB == 400 + 640 + 136 + 256  # 1432: above the hand-back keep 1408
    assert cf.fill_line_bytes() // MIB == 400 + 640 + 136  # 1176: near-OOM + user reserve + verify stay free


def test_fill_line_keeps_the_staging_room_while_a_job_stages(monkeypatch):
    monkeypatch.setattr(cf, "_swap_job_active", lambda: True)
    assert cf.fill_line_bytes() == cf.handback_fill_line_bytes()


def test_fill_line_switch_off_is_the_old_line(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_FILL_STAGE_FREE", "0")
    assert cf.fill_line_bytes() == cf.handback_fill_line_bytes()


def _fill_fit(monkeypatch, free_mib, pool_mib=5.3, batch=16):
    ex = ke.HostKvElastic.__new__(ke.HostKvElastic)
    ex.counters = {}
    ex.fill_pool_bytes = int(pool_mib * MIB)  # "pool_mib=5.3": the one expert the fill stream's pool held
    ex._fill_pool_per = 0
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (int(free_mib * MIB), 32111 * MIB))
    return ex._fill_batch_fit(batch, torch.device("cuda", 0))


def test_repro_formb176_the_fill_after_the_shrink_takes_its_full_batch(monkeypatch):
    """RED on eb24ec838: card free 1395 MiB after the shrink (3235 - 1818 arena + the cache back) < line 1432 -> batch 1."""
    assert _fill_fit(monkeypatch, 1395) == 16


def test_switch_off_is_the_formb176_batch(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_FILL_STAGE_FREE", "0")
    assert _fill_fit(monkeypatch, 1395) == 1  # "batch=1/16 pool_mib=5.3"


def test_the_fill_still_leaves_near_oom_reserve_and_verify(monkeypatch):
    per = ke.fill_transient_estimate(1)
    got = _fill_fit(monkeypatch, 400 + 640 + 136 + 10, pool_mib=0.0)
    assert got == max(1, (10 * MIB) // per)  # 10 MiB above the line pays one expert at most: never more
    assert _fill_fit(monkeypatch, 300, pool_mib=0.0) == 1  # never a refusal (soft), never below one


def test_after_the_owed_step_the_line_alone_does_not_help(monkeypatch):
    """Why 1b is needed too: the owed step took the card to 1175 MiB ("pays 220 of 762") -- below 1176."""
    assert _fill_fit(monkeypatch, 1175) == 1


# ---------------------------------------------------------------------------------------------------------------------------
# 1b. the owed step waits for the hand-back's fill
# ---------------------------------------------------------------------------------------------------------------------------

class _FillEx:
    def __init__(self, job=None, want=False, hb=None):
        self._fill_job, self._want_fill, self._handback = job, want, hb


def _owed_fit(monkeypatch, ex, deep_mib=1040):
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(cf, "ROOM_OWED_STEP_MIB", 256)
    f = cf.ChunkFit(16384, 64)
    monkeypatch.setattr(f, "owed_keep_bytes", lambda keep_plan, cache_held: deep_mib * MIB)
    return f


def _budget(f, free_mib=1395):
    # formb176: card free 1395 MiB, keep 1408 -> base pays 0; the owed step would reach 256 MiB below the floor
    return f._giveback_budget(free_mib * MIB, 1408 * MIB, 1944 * MIB, 0, 0, 0, True)


def test_repro_formb176_no_owed_step_while_the_hand_back_fill_is_in_flight(monkeypatch):
    f = _owed_fit(monkeypatch, _FillEx(job={"t0": 0.0}))
    budget, deep = _budget(f)
    assert deep is None and budget == (1395 - 1408) * MIB and f.owed_step_fill_held == 1


def test_no_owed_step_while_the_fill_is_wanted_and_the_hand_back_open(monkeypatch):
    f = _owed_fit(monkeypatch, _FillEx(want=True, hb={"t0": 0.0}))
    assert _budget(f)[1] is None


def test_the_owed_step_runs_once_the_fill_has_landed(monkeypatch):
    ex = _FillEx(job={"t0": 0.0})
    f = _owed_fit(monkeypatch, ex)
    assert _budget(f)[1] is None
    ex._fill_job = None  # landed, the hand-back closed
    budget, deep = _budget(f)
    assert deep == 1040 * MIB and budget == 0 + 256 * MIB - 13 * MIB or budget > 0


def test_a_fill_wanted_without_an_open_hand_back_does_not_hold_the_owed_rest(monkeypatch):
    f = _owed_fit(monkeypatch, _FillEx(want=True, hb=None))
    assert _budget(f)[1] == 1040 * MIB  # formb155: an owed rest is never held by an unrelated refill


def test_the_wait_is_bounded(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_OWED_STEP_FILL_WAIT_S", "0.05")
    f = _owed_fit(monkeypatch, _FillEx(job={"t0": 0.0}))
    assert _budget(f)[1] is None
    time.sleep(0.08)
    assert _budget(f)[1] == 1040 * MIB  # a fill that never lands does not keep the rest lent


def test_owed_after_fill_switch_off_steps_beside_the_fill(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_OWED_STEP_AFTER_FILL", "0")
    f = _owed_fit(monkeypatch, _FillEx(job={"t0": 0.0}))
    assert _budget(f)[1] == 1040 * MIB


# ---------------------------------------------------------------------------------------------------------------------------
# 2. a room for the whole rest is priced one page wider + the drift
# ---------------------------------------------------------------------------------------------------------------------------

def test_price_rows_whole_rest_one_page_wider():
    f = cf.ChunkFit(16384, 64)
    assert f._room_price_rows(4096, 4066) == 4160  # "a 4096-row chunk (remaining 4066)"
    assert f._room_price_rows(3584, 3553) == 3648
    assert f._room_drift_bytes(3584, 3553) == 64 * MIB


def test_price_rows_a_capped_chunk_is_unchanged():
    f = cf.ChunkFit(16384, 64)
    assert f._room_price_rows(16384, 31971) == 16384  # The 32k rest: the cap decides, no tail to absorb
    assert f._room_drift_bytes(16384, 31971) == 0


def test_a_rest_of_exactly_the_cap_gets_the_drift_but_no_wider_price():
    f = cf.ChunkFit(16384, 64)
    assert f._room_price_rows(16384, 16380) == 16384  # never above the cap
    assert f._room_drift_bytes(16384, 16380) == 64 * MIB  # its width one page short would leave a 4-row pass too


def test_tail_slack_switch_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_TAIL_SLACK", "0")
    f = cf.ChunkFit(16384, 64)
    assert f._room_price_rows(3584, 3553) == 3584 and f._room_drift_bytes(3584, 3553) == 0


class _Arena:
    slots_boot = 450

    def mapped(self, k):
        return int(k) * 64 * MIB  # 0.25 x 450 x 64 MiB = 7200 MiB room cap: never binds below


class _RoomEx:
    def __init__(self, transient_mib):
        self.transient = int(transient_mib * MIB)
        self.k, self.arena, self.room_owed, self.last_handback = 451, _Arena(), False, None

    def set_transient(self, n):
        old, self.transient = self.transient, int(n)
        return types.SimpleNamespace(ms=950.0 if n > old else 60.0, arena_mib=0.0)

    def give_back_fit(self, want, budget):
        return max(int(want), int(self.transient) - max(0, int(budget)))


def _stream2(monkeypatch, drift_mib=34):
    """Stream 2: avail 1219 MiB at the first pass, rest 3553 rows after its 576-row chunk, residue 434 MiB lent;
    the card after the grow kept ``drift_mib`` less than lent (lent 2271 MiB, avail rose 2237 MiB)."""
    ex = _RoomEx(434)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(cf, "room_linger_s", lambda: 0.0)
    monkeypatch.setattr(cf, "_host_general_cache", lambda: 0)
    monkeypatch.setattr(cf, "resident_cache_free_bytes", lambda *a, **k: 0, raising=False)
    # the formb176 price line: "small=2961 MiB (demand 0.50 MiB/row x 1.25 + 256 + ring 506)" at 3520 rows, linear here
    price = lambda rows, *a, **k: int((0.625 * int(rows) + 256 + 506) * MIB)  # noqa: E731
    monkeypatch.setattr(cf, "effective_need_bytes", price)
    f = cf.ChunkFit(16384, 64)
    f._avail = 1219 * MIB
    held0 = ex.transient
    f.room(576, 3553, decode_live=False, long_queued=False, pass_width=576)
    lent = ex.transient - held0
    after = f._avail + lent - drift_mib * MIB
    width = cf.fit_rows(min(f.cap, 4096), after, f.page, f.sample, need=price)
    return lent, width


def test_repro_formb176_the_widened_chunk_takes_the_whole_rest(monkeypatch):
    """RED on eb24ec838: the room priced 3584 rows exactly, 34 MiB went elsewhere, the width fell to 3520 (< 3553)."""
    lent, width = _stream2(monkeypatch)
    assert lent > 0 and width >= 3553, (lent // MIB, width)


def test_tail_slack_off_is_the_formb176_width(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_TAIL_SLACK", "0")
    _lent, width = _stream2(monkeypatch)
    assert width < 3553  # one page short: the 33-row tail pass


def test_repro_formb176_stream1_a_grow_that_also_grew_the_gdn_slots(monkeypatch):
    """"FORMHP-KVELASTIC grow ... gdn_slots=34->35 gdn_mib=+54.0": the card kept ~90 MiB less than lent -- the page's
    price alone (40 MiB) does not cover it, the drift does."""
    _lent, width = _stream2(monkeypatch, drift_mib=90)
    assert width >= 3553


# ---------------------------------------------------------------------------------------------------------------------------
# 3. READ CREDIT BY PROBE: a store read's span counts as cached only up to what the probe says the store holds
#    formb177 (3fb5fc7ba, boot_..._1029_012221) rid f64795b4: prompt 4129, read asked=64 pages, "READ-TRACE readable=0
#    why=no-file", "PDFLIP-CLAIM-SHORT claimed=0" -> "CHUNK-FIT rows=256" without a CHUNK-ROOM line, 256 rows ran (466 ms), the
#    room came one pass later "give 2460 MiB ... (fits 256, remaining 3873)"
# ---------------------------------------------------------------------------------------------------------------------------

class _Op:
    def __init__(self, hit=None):
        self.probed_hit_tokens = hit


class _Ongoing(types.SimpleNamespace):
    pass


class _Tc:
    def __init__(self, ongoing=None, loaded=None):
        self.ongoing_prefetch = ongoing or {}
        self.prefetch_loaded_tokens_by_reqid = loaded or {}


def _fresh_req(rid="f64795b4", n=4129):
    return types.SimpleNamespace(rid=rid, origin_input_ids=list(range(n)), prefix_indices=[], host_hit_length=0,
                                 num_matched_prefix_tokens=0, _prefetch_span_tokens=n - 1,
                                 _prefetch_registered_prefix_len=0)


@pytest.fixture
def _tc(monkeypatch):
    def put(tc):
        monkeypatch.setitem(cf._TREE_CACHE, "tc", tc)
        return tc
    yield put
    cf._TREE_CACHE["tc"] = None


def test_repro_formb177_a_read_the_probe_answered_zero_leaves_the_prompt_uncached(_tc):
    """RED on 3fb5fc7ba: the span counted whole -> uncached 1 row -> no room in the first pass."""
    req = _fresh_req()
    _tc(_Tc({req.rid: _Ongoing(operation=_Op(hit=0))}))
    assert cf.uncached_rows(req) == 4129


def test_formb143_a_read_the_store_holds_still_counts(_tc):
    req = _fresh_req(n=135978)
    _tc(_Tc({req.rid: _Ongoing(operation=_Op(hit=135936))}))
    assert cf.uncached_rows(req) == 135978 - 135936  # the 134-token prefill: no room lent


def test_a_partial_claim_counts_its_part(_tc):
    req = _fresh_req()
    _tc(_Tc({req.rid: _Ongoing(operation=_Op(hit=2048))}))
    assert cf.uncached_rows(req) == 4129 - 2048


def test_an_unprobed_read_is_waited_for_once_then_the_span_counts(_tc, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_PROBE_WAIT_MS", "20")
    req = _fresh_req()
    _tc(_Tc({req.rid: _Ongoing(operation=_Op(hit=None))}))
    t0 = time.monotonic()
    assert cf.uncached_rows(req) == 1  # still unprobed: the span as before (the adder will skip it this pass)
    assert 0.015 <= time.monotonic() - t0 < 0.5
    t1 = time.monotonic()
    assert cf.uncached_rows(req) == 1
    assert time.monotonic() - t1 < 0.01  # once per request, not per call


def test_a_probe_that_answers_during_the_wait_is_taken(_tc, monkeypatch):
    import threading

    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_PROBE_WAIT_MS", "500")
    req = _fresh_req()
    op = _Op(hit=None)
    _tc(_Tc({req.rid: (None, None, None, op)}))  # a plain tuple entry (hiradix_cache form)
    threading.Timer(0.01, lambda: setattr(op, "probed_hit_tokens", 0)).start()
    assert cf.uncached_rows(req) == 4129


def test_a_finished_read_counts_what_it_loaded(_tc):
    req = _fresh_req()
    _tc(_Tc(loaded={req.rid: types.SimpleNamespace(materialized=0)}))
    assert cf.uncached_rows(req) == 4129
    _tc(_Tc(loaded={req.rid: 3000}))
    assert cf.uncached_rows(req) == 4129 - 3000


def test_no_tracked_read_keeps_the_span_only_while_a_reissue_is_owed(_tc):
    """formhp-readcredit-1102: neither in flight nor finished-unpopped = declined or already taken by the adder: no credit;
    the deferral mark (a re-issue is owed) is the only untracked state whose read still comes."""
    req = _fresh_req()
    _tc(_Tc())
    assert cf.uncached_rows(req) == 4129
    req.prefetch_deferred = "store_prefix_short"
    assert cf.uncached_rows(req) == 1
    req.prefetch_deferred = None
    assert cf.uncached_rows(req) == 4129


def test_repro_230t_a_read_the_adder_took_does_not_read_the_admitted_request_as_done(_tc):
    """e250893e (230t): prompt 261949, 53376 loaded and in the prefix, span stamped to the prompt's end, the record popped at
    the admission: 206397 rows still to prefill, not 0 (RED before formhp-readcredit-1102: 0)."""
    n = 261949
    req = types.SimpleNamespace(rid="e250893e", origin_input_ids=list(range(n)), prefix_indices=list(range(55552)),
                                host_hit_length=53376, num_matched_prefix_tokens=53376, _prefetch_span_tokens=208573,
                                _prefetch_registered_prefix_len=53376, prefetch_deferred=None)
    _tc(_Tc())
    assert cf.uncached_rows(req) == n - 55552
    _tc(_Tc(loaded={req.rid: 0}))  # before the pop (a zero answer): the same count
    assert cf.uncached_rows(req) == n - 55552


def test_no_tree_cache_keeps_the_span():
    cf._TREE_CACHE["tc"] = None
    assert cf.uncached_rows(_fresh_req()) == 1


def test_read_probe_switch_off_is_the_formb177_count(_tc, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_READ_PROBE", "0")
    req = _fresh_req()
    _tc(_Tc({req.rid: _Ongoing(operation=_Op(hit=0))}))
    assert cf.uncached_rows(req) == 1


def test_the_scheduler_hook_registers_the_tree_cache():
    import inspect

    from flliper.srt import formhp_scheduler_hooks as H

    assert "register_tree_cache(getattr(self, \"tree_cache\", None))" in inspect.getsource(H.chunk_fit_width)


# ---------------------------------------------------------------------------------------------------------------------------
# 4. ADAPTIVE LEND: the room's cap is priced, under a Basalt ceiling (85 % of the expert arena, keep 8 slots per layer)
#    formb176 (32k rep 1): "give 3897 MiB (was 1354) for a 16384-row chunk (fits 896, remaining 31971)" = the 0.25 cap,
#    widths 8064/8128/6656/8192 + 931 tail; hull "1.25 x (691 + 0.241 MiB/row) + 256, ring 675"; avail 1563 MiB;
#    PREFILLCLOCK 832 rows 547 ms, 8064 rows 1353 ms -> a ~455 ms, b ~0.111 ms/row
# ---------------------------------------------------------------------------------------------------------------------------

class _Arena32k:
    slots_boot = 160  # 0.25 x mapped(160) = 3897 MiB, the logged cap

    def mapped(self, k):
        return int(int(k) * 97.44 * MIB)


def _fit32k(monkeypatch, per_mib=None, line=(455.0, 0.111)):
    monkeypatch.setattr(cf, "chunk_line", lambda points=None: line)
    monkeypatch.setattr(cf, "ring_bytes", lambda rows: 0)
    monkeypatch.setattr(cf, "effective_need_bytes",
                        lambda rows, *a, **k: int((1.25 * (691 + 0.241 * int(rows)) + 256 + 675) * MIB))
    f = cf.ChunkFit(16384, 64)
    f._avail = 1563 * MIB
    f.room_cost_ms_per_mib = per_mib
    ex = types.SimpleNamespace(arena=_Arena32k())
    return f, ex


def test_old_cap_is_the_formb176_figure():
    assert int(0.25 * _Arena32k().mapped(160)) // MIB == 3897


def test_repro_formb176_32k_a_measured_cheap_lend_takes_the_full_width(monkeypatch):
    """RED on 3fb5fc7ba: the cap was 3897 MiB -> 8k-row chunks; priced, two 16384-row chunks are cheaper."""
    f, ex = _fit32k(monkeypatch, per_mib=0.13)
    cap = f.room_cap_bytes(ex, 1354 * MIB, 16384, 31971)
    need16k = 1354 + int(1.25 * (691 + 0.241 * 16384) + 931) - (1563 - 400)
    assert cap // MIB >= need16k, (cap // MIB, need16k, f.last_room_cap)
    assert "2 chunk(s)" in f.last_room_cap[1]


def test_an_expensive_lend_stays_near_the_old_cap(monkeypatch):
    f, ex = _fit32k(monkeypatch, per_mib=1.0)
    cap = f.room_cap_bytes(ex, 1354 * MIB, 16384, 31971)
    assert cap // MIB < 4500  # 1 ms per lent MiB: the wider lend costs more than its saved chunks
    assert cap >= int(0.25 * ex.arena.mapped(160))  # never below the old cap


def test_without_a_measured_line_the_basalt_ceiling(monkeypatch):
    f, ex = _fit32k(monkeypatch, line=None)
    cap = f.room_cap_bytes(ex, 1354 * MIB, 16384, 31971)
    assert cap == int(0.85 * ex.arena.mapped(160))
    assert "ceiling" in f.last_room_cap[1]


def test_the_ceiling_keeps_slots(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_LEND_PCT", "100")
    f, ex = _fit32k(monkeypatch, line=None)
    assert f.room_cap_bytes(ex, 0, 16384, 31971) == ex.arena.mapped(160) - ex.arena.mapped(8)


def test_a_lend_above_the_ceiling_is_not_chosen(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_LEND_PCT", "30")  # ceiling 4676 MiB: two 16k chunks (6.9 GiB) do not fit
    f, ex = _fit32k(monkeypatch, per_mib=0.01)
    cap = f.room_cap_bytes(ex, 1354 * MIB, 16384, 31971)
    assert cap <= int(0.30 * ex.arena.mapped(160))


def test_adaptive_cap_switch_off_is_the_old_cap(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ADAPTIVE_CAP", "0")
    f, ex = _fit32k(monkeypatch, per_mib=0.13)
    assert f.room_cap_bytes(ex, 1354 * MIB, 16384, 31971) == int(0.25 * ex.arena.mapped(160))


def test_the_lend_cost_per_mib_is_measured_from_the_hand_back(monkeypatch):
    f = cf.ChunkFit(16384, 64)
    f._lend_open, f._lend_ms, f._lend_parts = True, 140.0, 1
    hb = {"shrink_ms": 70.0, "fill_ms": 20.0, "ms": 900.0, "lent_mib": 3897.0}
    monkeypatch.setattr(cf, "decode_cold_frac", lambda: 0.32)
    # review holdprice-1108 M1: the one-shot's cold term is bounded by the decode rounds that ran in the hand-back window x the round
    # price (seed while unmeasured) -- formb176's 900 ms window carried decode rounds; 40 x 50 ms covers it, the term stays 0.32 x 900
    monkeypatch.setattr(cf, "_rounds_since", lambda _snap: 40)
    f._fold_handback(types.SimpleNamespace(last_handback=hb))
    assert f.room_cost_ms_per_mib == pytest.approx((140 + 70 + 20 + 0.32 * 900) / 3897.0)


def test_a_lend_cheaper_than_the_old_cap_keeps_the_old_cap(monkeypatch):
    f, ex = _fit32k(monkeypatch, per_mib=100.0)
    assert f.room_cap_bytes(ex, 1354 * MIB, 16384, 31971) == int(0.25 * ex.arena.mapped(160))


def test_repro_formb176_32k_the_room_lends_past_the_old_cap(monkeypatch):
    """The room() call site: lent 3897 MiB (the cap); priced it lends what two 16k chunks need."""
    f, _ex = _fit32k(monkeypatch, per_mib=0.13)
    ex = _RoomEx(1354)
    ex.arena = _Arena32k()
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(cf, "room_linger_s", lambda: 0.0)
    monkeypatch.setattr(cf, "_host_general_cache", lambda: 0)
    monkeypatch.setattr(cf, "resident_cache_free_bytes", lambda *a, **k: 0, raising=False)
    f.room(896, 31971, decode_live=False, long_queued=False, pass_width=896)
    assert ex.transient // MIB > 3897 + 1000, (ex.transient // MIB, f.last_room_cap)


# ---------------------------------------------------------------------------------------------------------------------------
# 5. COPYDOWN DOUBLE: the grow's copy-down overlaps batch i+1's conversion with batch i's row write
#    formb176 "FORMHP-KVELASTIC grow ... down=332 ... mib=875.4 down_ms=585.5 via=card" (1.5 GB/s) inside the chunk's
#    "FORMHP-KV-WAIT kind=chunk ms=791.2"
# ---------------------------------------------------------------------------------------------------------------------------

def _mover(batch, log):
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    mv = SC.ExpertLayoutMover.__new__(SC.ExpertLayoutMover)
    mv.mode, mv.batch, mv.experts = "gpu", batch, 0
    mv._count = lambda **k: None

    def to_ggml(block, ids):
        log.append(("convert", tuple(ids)))
        n = len(ids)
        w13 = torch.stack([torch.cat((torch.full((2, 3), 100 + a, dtype=torch.uint8),  # up half
                                      torch.full((2, 3), a, dtype=torch.uint8))) for a in ids])  # gate half
        w2 = torch.stack([torch.full((2, 3), 200 - a, dtype=torch.uint8) for a in ids])
        sc = torch.tensor([float(a) for a in ids])
        return types.SimpleNamespace(w13=w13, w2=w2, gs13=sc, gs2=sc + 0.5)
    mv._block_to_ggml = to_ggml
    return mv


def _copy_down(monkeypatch, double, addrs=(3, 4, 5, 6, 7, 8, 9), batch=2):
    monkeypatch.setenv("FLLIPER_FORMHP_COPYDOWN_DOUBLE", "1" if double else "0")
    log, got = [], {}
    mv = _mover(batch, log)

    def sink(i, g):
        log.append(("sink", i))
        got[i] = (int(g.gu[0, 0]), int(g.gu[-1, 0]), int(g.down[0, 0]), g.sg, g.sd)  # read NOW: the views are reused

    mv.slots_to_cpu_into(None, list(addrs), sink)
    return log, got, mv


def test_copy_down_double_lands_every_expert_bit_exact(monkeypatch):
    log, got, mv = _copy_down(monkeypatch, True)
    want = {i: (a, 100 + a, 200 - a, float(a), float(a) + 0.5) for i, a in enumerate((3, 4, 5, 6, 7, 8, 9))}
    assert got == want  # gate rows first, then up rows; down; the scales
    assert mv.experts == 7


def test_copy_down_double_converts_the_next_batch_before_the_row_write(monkeypatch):
    log, _got, _mv = _copy_down(monkeypatch, True)
    first_sink = log.index(("sink", 0))
    assert ("convert", (5, 6)) in log[:first_sink]  # batch 1 is on the card before batch 0 is written
    assert log.index(("sink", 1)) < log.index(("convert", (7, 8)))  # pair 0 is reused only after its sink


def test_copy_down_single_is_strictly_in_turn(monkeypatch):
    log, got, _mv = _copy_down(monkeypatch, False)
    assert log.index(("sink", 1)) < log.index(("convert", (5, 6)))
    assert len(got) == 7


# ---------------------------------------------------------------------------------------------------------------------------
# 6. WAVEFRONT MULTI: a chunk of several requests is cut inside its first request
#    formb178d (77a94990f, boot_..._1029_021322) "#969 EXTENT n=11 reqs=[('073109ad', 192, 4133, 192, 3941),
#    ('c42b5f53', 0, 256, 0, 256)]" -> "FORMHP-PFOVERLAP ... mode=sequential tokens=4197 reason=batch_size", wall 1271.9 ms;
#    ten such chunks, the wächter's "func-wavefront-off ... 100 % of the last 10 chunks >= 4096 tokens"
# ---------------------------------------------------------------------------------------------------------------------

def _fb_multi(lens=(3941, 256), pres=(192, 0), seqlens=None, mask=None):
    from flliper.srt.model_executor import forward_batch_info as fbi

    T = sum(lens)
    bs = len(lens)
    starts = [sum(lens[:i]) for i in range(bs)]
    kw = dict(forward_mode=fbi.ForwardMode.EXTEND, batch_size=bs, input_ids=torch.arange(T),
              req_pool_indices=torch.tensor([7 + i for i in range(bs)]),
              seq_lens=torch.tensor([p + n for p, n in zip(pres, lens)]), out_cache_loc=torch.arange(1000, 1000 + T),
              seq_lens_sum=sum(p + n for p, n in zip(pres, lens)),
              seq_lens_cpu=torch.tensor([p + n for p, n in zip(pres, lens)]),
              positions=torch.cat([torch.arange(p, p + n) for p, n in zip(pres, lens)]), extend_num_tokens=T,
              extend_seq_lens=torch.tensor(list(lens)), extend_prefix_lens=torch.tensor(list(pres)),
              extend_start_loc=torch.tensor(starts), extend_prefix_lens_cpu=list(pres), extend_seq_lens_cpu=list(lens))
    if seqlens is not None:
        kw.update(mamba_track_indices=torch.tensor([20 + i for i in range(bs)]),
                  mamba_track_mask=torch.tensor(mask if mask is not None else [True] * bs),
                  mamba_track_seqlens=torch.tensor(list(seqlens), dtype=torch.int64))
    return fbi.ForwardBatch(**kw)


@pytest.fixture
def _pfo():
    from flliper.srt import formhp_pf_overlap as pfo

    return pfo


def test_repro_formb178d_a_two_request_chunk_is_cut(_pfo):
    """RED on 77a94990f: multi_refusal did not exist; batch_refusal -> batch_size, the chunk ran sequentially."""
    fb = _fb_multi()
    assert _pfo.batch_refusal(fb) == "batch_size"  # the one-request cut still refuses it
    assert _pfo.multi_refusal(fb) is None
    a, b = _pfo.build_children_multi(fb, 2048, track_chunk=64)
    assert a.batch_size == 1 and a.extend_seq_lens_cpu == [2048] and a.extend_prefix_lens_cpu == [192]
    assert a.seq_lens_sum == 192 + 2048 and a.seq_lens_cpu.tolist() == [2240] and a.req_pool_indices.tolist() == [7]
    assert torch.equal(a.input_ids, torch.arange(2048)) and torch.equal(a.out_cache_loc, torch.arange(1000, 3048))
    assert torch.equal(a.positions, torch.arange(192, 2240))
    assert b.batch_size == 2 and b.extend_seq_lens_cpu == [1893, 256] and b.extend_prefix_lens_cpu == [2240, 0]
    assert b.extend_seq_lens.tolist() == [1893, 256] and b.extend_prefix_lens.tolist() == [2240, 0]
    assert b.extend_start_loc.tolist() == [0, 1893] and b.extend_num_tokens == 4197 - 2048
    assert b.seq_lens.tolist() == [4133, 256] and b.seq_lens_sum == fb.seq_lens_sum  # totals unchanged
    assert b.req_pool_indices is fb.req_pool_indices
    assert torch.equal(b.positions, torch.cat([torch.arange(2240, 4133), torch.arange(0, 256)]))
    # the parent is untouched
    assert fb.extend_seq_lens.tolist() == [3941, 256] and fb.extend_start_loc.tolist() == [0, 3941]


def test_three_ranges_cut_the_first_request_twice(_pfo):
    fb = _fb_multi()
    fbs = _pfo.build_children_multi_k(fb, [1024, 2560], track_chunk=64)
    assert [c.extend_seq_lens_cpu for c in fbs] == [[1024], [1536], [1381, 256]]
    assert [c.extend_prefix_lens_cpu for c in fbs] == [[192], [1216], [2752, 0]]
    assert sum(int(c.input_ids.shape[0]) for c in fbs) == 4197


def test_multi_cuts_stay_inside_the_first_request(_pfo):
    fb = _fb_multi()
    assert _pfo.multi_cuts(fb, [1408, 2816, 4096], 0) == [1408, 2816]  # 4096 is past r0's 3941 rows
    assert _pfo.multi_cuts(fb, [3941], 0) == []  # a cut AT the boundary is not a continuation
    assert _pfo.multi_cuts(fb, [3900], 512) == []  # A 3900, B 297 < 512: no range below the minimum


def test_a_cut_outside_the_first_request_is_refused_by_name(_pfo):
    with pytest.raises(_pfo.ForwardBatchSplitRefused, match="multi_split_rows"):
        _pfo.build_children_multi(_fb_multi(), 3941, track_chunk=64)


def test_the_track_of_the_first_request_goes_to_its_owner(_pfo):
    # r0 tracked at seqlen 4133 (its chunk end, unaligned 3941 % 64 = 37): the boundary is past m -> B owns it
    fb = _fb_multi(seqlens=(4133, 256), mask=[True, True])
    a, b = _pfo.build_children_multi(fb, 2048, track_chunk=64)
    assert a.mamba_track_mask is None and b.mamba_track_mask.tolist() == [True, True]
    # tracked at 192 + 1000 (unaligned: h[15], the state after 960 tokens -- inside A) -> A owns it, B's r0 track is off,
    # r1's stays; an aligned mid-chunk length is refused by name as for one request (track_aligned_mid)
    with pytest.raises(_pfo.ForwardBatchSplitRefused, match="track_aligned_mid"):
        _pfo.build_children_multi(_fb_multi(seqlens=(192 + 1024, 256)), 2048, track_chunk=64)
    fb = _fb_multi(seqlens=(192 + 1000, 256), mask=[True, True])
    a, b = _pfo.build_children_multi(fb, 2048, track_chunk=64)
    assert a.mamba_track_mask.tolist() == [True] and a.mamba_track_indices.tolist() == [20]
    assert b.mamba_track_mask.tolist() == [False, True]
    assert fb.mamba_track_mask.tolist() == [True, True]  # the parent's mask untouched


def test_multi_switch_off_is_the_formb178d_fallback(_pfo, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_MULTI", "0")
    assert _pfo.multi_refusal(_fb_multi()) == "batch_size"


def test_the_model_entry_takes_the_multi_cut():
    import inspect

    from flliper.srt.models import qwen4_exp as Q

    src = inspect.getsource(Q)
    assert "_pfo.build_children_multi_k(forward_batch, cuts" in src and "_split_ple_batch_multi(rest, c - base, lens)" in src


def _ple_parent(lens=(3941, 256), ctx_w=2, eos=-1):
    from flliper.srt.models import qwen4_exp as Q
    from flliper.srt.model_executor import forward_batch_info as fbi

    T = sum(lens)
    toks = torch.arange(10, 10 + T)
    starts = [sum(lens[:i]) for i in range(len(lens))]
    req = torch.cat([torch.full((n,), i) for i, n in enumerate(lens)])
    off = torch.cat([torch.arange(n) for n in lens])
    W = max(lens)
    pad = torch.full((len(lens), W), eos)
    pad[req, off] = toks
    hist = torch.tensor([[-(100 + i), -(200 + i)] for i in range(len(lens))])[:, :ctx_w]
    ctx = torch.cat([hist, pad], dim=1)
    return Q, Q._PLEBatch(mode=fbi.ForwardMode.EXTEND, use_decode_fast_path=False, physical_tokens=T, processed_tokens=T,
                          lengths=torch.tensor(list(lens)), row_width=W, req_indices=req, token_offsets=off,
                          valid_tokens=torch.ones(T, dtype=torch.bool), state_indices=torch.tensor([3, 4][:len(lens)]),
                          ngram_context=ctx, ngram_eos_token_id=eos), toks


def _windows(batch, toks_global, base):
    """Every token's n-gram window (its ctx_w predecessors + itself) as read through the batch's own layout."""
    ctx = batch.ngram_context
    w = ctx.shape[1] - batch.row_width
    out = {}
    for i in range(int(batch.processed_tokens)):
        r, o = int(batch.req_indices[i]), int(batch.token_offsets[i])
        out[base + i] = tuple(ctx[r, o: o + w + 1].tolist())
    return out


def test_ple_split_keeps_every_tokens_ngram_window():
    Q, parent, toks = _ple_parent()
    a, b = Q._split_ple_batch_multi(parent, 2048, [3941, 256])
    want = _windows(parent, toks, 0)
    got = {**_windows(a, toks, 0), **_windows(b, toks, 2048)}
    assert got == want  # B's r0 history = the 2 tokens before row 2048, r1 unchanged
    assert a.state_indices.tolist() == [3] and b.state_indices.tolist() == [3, 4]
    assert b.lengths.tolist() == [1893, 256] and b.row_width == 1893 and a.row_width == 2048
    assert int(b.token_offsets[0]) == 0 and int(b.token_offsets[1893]) == 0


def test_ple_split_where_the_continuation_is_shorter_than_the_next_request():
    Q, parent, toks = _ple_parent(lens=(1200, 900))
    a, b = Q._split_ple_batch_multi(parent, 1024, [1200, 900])
    assert {**_windows(a, toks, 0), **_windows(b, toks, 1024)} == _windows(parent, toks, 0)
    assert b.row_width == 900  # the longest B row: r1


# ---------------------------------------------------------------------------------------------------------------------------
# 7. PFPOOL: the prefill chunk transient in its own MemPool, released whole after the pass
#    formb178d / formb179: owed rests 236-2208 MiB after the give-backs, correlated 0.85 with the general cache the give-back's
#    empty_cache could not return ("general cache left" 855-2008 MiB); FORMHP-OWED-ALLOC 1046 MiB live blocks pinning it
# ---------------------------------------------------------------------------------------------------------------------------

class _FakePool:
    n = 0

    def __init__(self):
        _FakePool.n += 1
        self.id = (0, _FakePool.n)
        self.segments = [{"total_size": 64 << 20}]

    def snapshot(self):
        return list(self.segments)


class _FakeCuda:
    def __init__(self):
        self.routed = []  # (thread, pool id, "begin"/"end")
        self.MemPool = _FakePool
        self.split = 300 << 20

    def is_available(self):
        return True

    def is_current_stream_capturing(self):
        return False

    def memory_stats(self):
        return {"inactive_split_bytes.all.current": self.split}

    def use_mem_pool(self, pool):
        import contextlib
        import threading

        outer = self

        @contextlib.contextmanager
        def cm():
            outer.routed.append((threading.current_thread().name, pool.id, "begin"))
            try:
                yield
            finally:
                outer.routed.append((threading.current_thread().name, pool.id, "end"))
        return cm()


@pytest.fixture
def _pp(monkeypatch):
    from flliper.srt import formhp_pfpool as pp

    fake = _FakeCuda()
    monkeypatch.setattr(torch, "cuda", fake)
    for k in list(pp.STATS):
        pp.STATS[k] = 0 if not isinstance(pp.STATS[k], float) else 0.0
    pp._PASS.update(active=False, pools=[], rows=0)
    pp._SAID.clear()
    pp._KEPT.clear()
    pp._RATIO.clear()
    monkeypatch.delenv("FLLIPER_FORMHP_PF_POOL", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_POOL_MIN_ROWS", raising=False)
    return pp, fake


def test_a_large_extend_pass_runs_in_its_own_pool(_pp):
    pp, fake = _pp
    with pp.pass_scope(4160, True) as used:
        assert used and pp.active()
    assert [r[2] for r in fake.routed] == ["begin", "end"] and not pp.active()
    assert pp.STATS["passes"] == 1 and pp.STATS["last_pool_mib"] == 64.0 and pp._PASS["pools"] == []  # dropped at the end
    assert "pfpool_mib=64" in pp.handback_text()


def test_wavefront_children_get_their_own_pools(_pp):
    import threading

    pp, fake = _pp
    with pp.pass_scope(8192, True):
        def child():
            with pp.child_scope() as used:
                assert used
        ts = [threading.Thread(target=child, name=f"w{i}") for i in range(2)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert len(pp._PASS["pools"]) == 3
    ids = {r[1] for r in fake.routed}
    assert len(ids) == 3  # host + two children, each its own pool (use_mem_pool routes only the current thread)
    assert pp.STATS["last_pool_mib"] == 3 * 64.0 and pp.STATS["children"] == 2


def test_no_pool_outside_a_pass_small_nested_or_switched_off(_pp, monkeypatch):
    pp, fake = _pp
    with pp.child_scope() as used:
        assert not used  # no pass in flight
    with pp.pass_scope(512, True) as used:
        assert not used  # below FLLIPER_FORMHP_PF_POOL_MIN_ROWS (1024)
    with pp.pass_scope(4096, False) as used:
        assert not used  # not an eligible pass (decode / captured / not Form B)
    with pp.pass_scope(4096, True):
        with pp.pass_scope(4096, True) as inner:
            assert not inner  # nested: one pool per pass
    monkeypatch.setenv("FLLIPER_FORMHP_PF_POOL", "0")
    with pp.pass_scope(4096, True) as used:
        assert not used
    assert pp.pinned_general_bytes() == 0


def test_a_pool_that_cannot_be_made_runs_the_pass_in_the_general_pool(_pp, monkeypatch, caplog):
    pp, fake = _pp

    def boom():
        raise RuntimeError("no pools on this allocator")
    fake.MemPool = boom
    with pp.pass_scope(4096, True) as used:
        assert not used  # never a refusal of the pass
    assert pp.STATS["failed"] == 1 and "pool not entered" in caplog.text


def test_an_exception_in_the_pass_still_ends_the_routing(_pp):
    pp, fake = _pp
    with pytest.raises(ValueError):
        with pp.pass_scope(4096, True):
            raise ValueError("forward failed")
    assert [r[2] for r in fake.routed] == ["begin", "end"] and not pp.active()


def test_owed_rest_after_a_pool_pass_is_checked_and_named(_pp, caplog):
    pp, fake = _pp
    with pp.pass_scope(4160, True):
        pass
    assert pp.check_owed(100 << 20, False) is None  # ~0: ok
    txt = pp.check_owed(2100 << 20, False)  # the formb179 rest
    assert txt and "OWED rest 2100 MiB" in txt and "split-free 300 MiB" in txt
    assert pp.STATS["owed_checks"] == 2 and pp.STATS["owed_ok"] == 1 and pp.STATS["owed_named"] == 1
    assert pp.check_owed(2100 << 20, True) is None  # an interrupted hand-back is no verdict


def test_pinned_general_bytes_is_the_split_free_stat(_pp):
    pp, fake = _pp
    assert pp.pinned_general_bytes() == 300 << 20


def test_chunk_fit_books_the_general_split_free_bytes(monkeypatch):
    """The pool cannot take the general pool's split-free bytes: CHUNK-FIT's avail leaves them out (no unbooked peak)."""
    from flliper.srt import formhp_pfpool as pp

    card = types.SimpleNamespace(
        cuda=types.SimpleNamespace(mem_get_info=lambda *a, **k: (2000 * MIB, 32111 * MIB),
                                   memory_reserved=lambda *a, **k: 3000 * MIB, memory_allocated=lambda *a, **k: 1000 * MIB,
                                   max_memory_allocated=lambda *a, **k: 0, max_memory_reserved=lambda *a, **k: 0,
                                   reset_peak_memory_stats=lambda *a, **k: None))
    monkeypatch.setitem(sys.modules, "torch", card)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 0)
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 0)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (0, 0))
    monkeypatch.setattr(cf.PW, "open_watch", lambda *a, **k: None, raising=False)
    f = cf.ChunkFit(16384, 64)
    monkeypatch.setattr(pp, "pinned_general_bytes", lambda *a, **k: 0)
    f.decide(1)
    base = f._avail
    monkeypatch.setattr(pp, "pinned_general_bytes", lambda *a, **k: 700 * MIB)
    f.decide(2)
    assert base - f._avail == 700 * MIB
    monkeypatch.setattr(pp, "pinned_general_bytes", lambda *a, **k: 5000 * MIB)
    f.decide(3)
    assert base - f._avail == 2000 * MIB  # never more than the general cache itself


def test_the_model_entry_runs_the_pass_and_the_children_in_pools():
    import inspect

    from flliper.srt.models import qwen4_exp as Q

    src = inspect.getsource(Q)
    assert "_pfpool.pass_scope(int(hidden_states.shape[0]), _pool_ok)" in src
    assert "with _pfo_pool_child(), forward_context(" in src


def test_the_hand_back_line_carries_the_pool_and_checks_the_rest():
    import inspect

    src = inspect.getsource(ke.HostKvElastic._handback_log_body)
    assert "_pp.handback_text()" in src and "_pp.check_owed(" in src


# ---------------------------------------------------------------------------------------------------------------------------
# 8. PFHYB WAIT MEASURED: the boot's first stream-all window drops nothing before the cards' window time is measured
#    formb179 "FORMHP-PFHYB round=7 tokens=3776 ... dropped_pct=52.1 cpu_experts=2243 cpu_rows=111921 cpu_ms=1973.5
#    misses=937 ... budget_ms=7.81 ... card_cap_ms=0.0" -> PREFILLCLOCK door_collect_ms=1665.8; formb180 1720.6;
#    formb179h1 (levers off: a 320-row first pass measured the cards) round=8 dropped 19.1 %, misses=112, door_collect 99.8 ms
# ---------------------------------------------------------------------------------------------------------------------------

def _hyb_mod():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("_latte_pfhyb", Path(__file__).with_name("test_formhp_pfhyb_1027.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_repro_formb179_the_first_stream_all_round_drops_nothing_unmeasured(monkeypatch):
    """RED on 4a2d0214d2: card_ms_per_row empty (card_cap_ms=0.0) and the round dropped the boot-cold heat's rows to the CPU."""
    T = _hyb_mod()
    monkeypatch.setenv("FLLIPER_FORMHP_PFHYB_WAIT_MEASURED", "1")
    hy = T._hyb()
    assert hy.card_cap_on and not hy.card_ms_per_row
    hy.freeze(256, h2d_ms_per_expert=0.106)
    keep, drop, pred = hy.select(0, list(range(T.R)), 256)
    assert drop == [] and pred == 0.0 and "cards unmeasured" in hy.why_off
    # the round measured the cards' window time: the next round drops by the rule (capped by that time)
    for layer in range(T.L):
        hy.note_card_ms(layer, 256, 50.0)
    hy.freeze(256, h2d_ms_per_expert=0.106)
    keep2, drop2, _ = hy.select(0, list(range(T.R)), 256)
    assert drop2 and sorted(keep2 + drop2) == list(range(T.R))


def test_wait_measured_switch_off_drops_from_the_first_round(monkeypatch):
    T = _hyb_mod()
    monkeypatch.setenv("FLLIPER_FORMHP_PFHYB_WAIT_MEASURED", "0")
    hy = T._hyb()
    hy.freeze(256, h2d_ms_per_expert=0.106)
    assert hy.select(0, list(range(T.R)), 256)[1]  # the formb179 form


def test_without_the_card_cap_the_wait_does_not_apply(monkeypatch):
    T = _hyb_mod()
    monkeypatch.setenv("FLLIPER_FORMHP_PFHYB_WAIT_MEASURED", "1")
    hy = T._hyb()
    hy.card_cap_on = False  # FLLIPER_FORMHP_PFHYB_CARD_CAP=0: no measured cap would ever come
    hy.freeze(256, h2d_ms_per_expert=0.106)
    assert hy.select(0, list(range(T.R)), 256)[1]



# ---------------------------------------------------------------------------------------------------------------------------
# 9. PFPOOL2: kept across the passes of a lend, booked by its measured bytes per row, dropped at the give-back
#    formb182 (pool per pass): latte prefill 1841 tok/s per chunk >= 1024 vs 3528 with the pool off (formb182p); the hull
#    priced 5824 rows at 3049 MiB, the pool took 0.69-0.89 MiB/row -> CUDA OOM "Tried to allocate 46.00 MiB ... 41.06 MiB is free"
# ---------------------------------------------------------------------------------------------------------------------------

def test_the_pool_is_kept_across_the_passes_of_a_lend(_pp):
    pp, fake = _pp
    for _ in range(3):
        with pp.pass_scope(4096, True) as used:
            assert used
    assert pp.STATS["made"] == 1 and len({r[1] for r in fake.routed}) == 1  # one pool, no cudaMalloc/Free per pass
    assert "host" in pp._KEPT
    n = pp.release("prefill-done")
    assert n == 64 << 20 and not pp._KEPT and pp.STATS["released"] == 1
    with pp.pass_scope(4096, True):
        pass
    assert pp.STATS["made"] == 2  # the next lend makes a new one


def test_release_never_during_a_pass(_pp):
    pp, fake = _pp
    with pp.pass_scope(4096, True):
        assert pp.release() == 0 and pp._KEPT
    assert pp.release() > 0


def test_children_keep_their_own_pools_across_passes(_pp):
    import threading

    pp, fake = _pp
    for _ in range(2):
        with pp.pass_scope(8192, True):

            def child():
                with pp.child_scope():
                    pass
            t = threading.Thread(target=child, name="w0")
            t.start()
            t.join()
    assert set(pp._KEPT) == {"host", "child:w0"} and pp.STATS["made"] == 2


def test_the_pool_need_is_booked_by_the_measured_bytes_per_row(_pp, monkeypatch):
    pp, fake = _pp
    assert pp.need_bytes(5824) == int(0.9 * 5824 * 2**20)  # the seed (formb182 0.69-0.89 MiB/row)
    assert pp.need_bytes(512) == 0  # below the pool's rows: no pool
    big = _FakePool.__init__

    def grow(self):
        big(self)
        self.segments = [{"total_size": 3672 << 20}]
    monkeypatch.setattr(_FakePool, "__init__", grow)
    with pp.pass_scope(4130, True):
        pass
    assert abs(pp.mib_per_row() - 3672 / 4130) < 1e-9  # the pass grew the kept pool: its ratio
    monkeypatch.setenv("FLLIPER_FORMHP_PF_POOL", "0")
    assert pp.need_bytes(5824) == 0


def test_repro_formb182_the_chunk_price_carries_the_pool_need(_pp, monkeypatch):
    """RED on ab53ad61e: effective_need_bytes was the allocated hull (3049 MiB at 5824 rows) with the pool on."""
    pp, fake = _pp
    monkeypatch.setattr(cf, "need_bytes", lambda rows, sample, plan=None: 7684 * MIB)
    hull = (347.0, 0.324, 8266)
    monkeypatch.setattr(cf, "ring_bytes", lambda rows: 675 * MIB)
    got = cf.effective_need_bytes(5824, None, fit=hull)
    assert got >= int(0.9 * 5824 * 2**20) > 3100 * MIB
    monkeypatch.setenv("FLLIPER_FORMHP_PF_POOL", "0")
    assert cf.effective_need_bytes(5824, None, fit=hull) < 3200 * MIB  # the hull alone without the pool


def test_kept_pool_free_bytes_are_not_booked_away(_pp):
    pp, fake = _pp
    with pp.pass_scope(4096, True):
        pass
    pp._KEPT["host"].segments = [{"total_size": 64 << 20, "blocks": [{"state": "inactive", "size": 40 << 20},
                                                                     {"state": "active_allocated", "size": 24 << 20}]}]
    assert pp.kept_free_bytes() == 40 << 20


def test_the_give_back_releases_the_kept_pools_at_prefill_done():
    import inspect

    # formhp-hotfix-1111: with every give-back that hands the room to the decode, not only at the end of the whole prefill
    src = inspect.getsource(cf)
    assert cf._PFREL_CAUSES == ("prefill-done", "decode-protect")
    room = src[src.index("    def room(self"):]
    assert room.count("if cause in _PFREL_CAUSES:") >= 2 and room.count('_pp.release("prefill-done")') >= 2


# ---------------------------------------------------------------------------------------------------------------------------
# 10. the general pool's split-free hole: FP8 autotune's int32 flush sum materialised a 256 MiB int64 copy
#     formb182 snapshot formhp-owed-alloc-746.pickle: five 256 MiB segments on five streams (one in capture pool 137), each pinned by
#     one 8519680-byte block (torch's cuBLAS workspace) at offset 0 = 992 MiB of the 1091 MiB split-free in the default pool
# ---------------------------------------------------------------------------------------------------------------------------

def _alloc_peak_mib(fn):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as p:
        fn()
    return max((e.cpu_memory_usage for e in p.events()), default=0) / 2**20


def test_repro_formb182_the_flush_read_makes_no_buffer_sized_temporary():
    """RED on ab53ad61e: buf.sum() of the 128 MiB int32 flush buffer allocated a 256 MiB int64 copy."""
    from flliper.srt.layers.quantization import formhp_fp8_autotune as fa

    buf = torch.ones((32 << 20) // 4, dtype=torch.int32)  # 32 MiB (the production buffer is 128 MiB)
    assert _alloc_peak_mib(lambda: buf.sum()) >= 63.0  # the old read: the int64 copy, 2x the buffer
    assert _alloc_peak_mib(lambda: fa._flush_read(buf)) < 1.0


def test_pin_lines_name_the_workspace_pins():
    from flliper.srt import formhp_owed_alloc as oa

    ws = 8519680
    segs = [{"total_size": 256 << 20, "stream": 661997424, "segment_pool_id": (0, 0),
             "blocks": [{"state": "active_allocated", "size": ws}, {"state": "inactive", "size": (256 << 20) - ws}]},
            {"total_size": 20 << 20, "stream": 1, "segment_pool_id": (0, 0),
             "blocks": [{"state": "active_allocated", "size": 16 << 20}, {"state": "inactive", "size": 4 << 20}]}]
    lines = oa.pin_lines({"segments": segs})
    assert len(lines) == 2 and "stream=661997424" in lines[0] and "pinned by 1 block(s) 8.12 MiB" in lines[0]
    assert "PIN total=248 MiB in 1 segment(s)" == lines[1]
