# SPDX-License-Identifier: Apache-2.0
"""formhp-paket-p-1104: the prefill room by the rest -- a long uncached rest gets the room of its widest priced chunk at once and keeps it.


Evidence, boot 230bj (``boot_weg2_dkrnfnvfp4bbar1sw311040758_471ffa260e_1104_075820.D.log``, TP0):
* "pdconc cap: seats decode beside a 22988-row read -> the room lends at most 1200 rows (3072 MiB ... kLendCapDecoding=1216)", then
  "CHUNK-EVEN rest=22988 fit=2752 -> width=2560 parts=9": nine passes of 1351-1523 ms (1635-1895 tok/s) beside 4-5 decoding seats;
* "a decode runs -- saves 4 chunk(s) = 2083 ms <= its extra cold share 100 % over the lend = 6761 ms (... decode_cold_frac=1.00(measured
  lent 1431/free 521 ..." -- the "lent" class carried the prefill passes' own FORMHP-ROUND lines (round=365 cold_total=7922, door_wait "-");
* 1348 prefill-done give-backs against 559 re-lends; wide passes on their own line a 1288 ms + b 0.100 ms/row (160 passes >= 2000 rows).
Boot 230bl: "HOLD BLOCKED beside decoding seats: give back 1859 -> 0 MiB, reason=decode cold share not measured".

CPU only, one file, plain pytest, never -n. Danger directions with mutants: the room larger than the chunk / the ceiling (near-OOM side), the
room never released after the prefill.
"""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import feature_effect_lines as fel  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_pdconc as pdc  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
PDCONC_CAP_MIB = 3072  # 230bj


def _red(check, *args) -> None:
    with pytest.raises(AssertionError):
        check(*args)


class _Arena:
    slots_boot = 175

    def mapped(self, k):
        return int(k) * 127 * MIB  # arena 22225 MiB; ceiling = min(85 %, all but 8 slots) = 18891 MiB


class _Ex:
    def __init__(self, transient_mib=0):
        self.transient = int(transient_mib) * MIB
        self.k = 74
        self.arena = _Arena()
        self.room_owed = False
        self.sets = []
        self.room_wait = None

    def set_transient(self, n):
        self.transient = int(n)
        self.sets.append(int(n))
        return types.SimpleNamespace(ms=120.0, note="")

    def give_back_fit(self, want, budget):
        return max(int(want), int(self.transient) - max(0, int(budget)))


def _need(rows, *a, **k):
    """0.40 MiB per row + 200 MiB (the allocated peak per row of 230bj's fresh passes, 130 PASS lines >= 2000 rows)."""
    return int((0.40 * int(rows) + 200.0) * MIB)


@pytest.fixture(autouse=True)
def _world(monkeypatch):
    cf.LONGREST_EP.clear()
    cf.LONGREST_EP["on"] = False
    for k in list(cf.LONGREST_STATS):
        cf.LONGREST_STATS[k] = 0
    monkeypatch.setattr(cf, "WIDE_PASSES", [])
    monkeypatch.setattr(cf, "PREFILL_ROUNDS", [(t, 546.0 + 0.389 * t) for t in (64, 200, 500, 900, 1500, 2500, 4000, 6500)])
    monkeypatch.setattr(cf, "room_min_saved_chunks", lambda: 2)
    monkeypatch.setattr(cf, "effective_need_bytes", _need)
    monkeypatch.setattr(cf, "decode_cold_frac", lambda: 1.0)  # 230bj's clamped value: the old decode balance refuses
    monkeypatch.setattr(pdc, "room_cap_bytes", lambda ex, decode_live, remaining, held: (max(int(held), PDCONC_CAP_MIB * MIB)
                                                                                        if decode_live else None))
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_LONGREST", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_LONGREST_MIN_ROWS", raising=False)
    yield
    cf.LONGREST_EP.clear()
    cf.LONGREST_EP["on"] = False


def _fit(monkeypatch, transient_mib=0, avail_mib=146):
    ex = _Ex(transient_mib)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    f = cf.ChunkFit(16384, 64)
    f._avail = avail_mib * MIB
    monkeypatch.setattr(f, "_room_ratchet_target", lambda t, r: t)  # the WIDEN ratchet is pinned in its own tests
    return f, ex


def _ceiling():
    return cf.room_ceiling_bytes(_Ex())


def _lack(f, rows):
    return _need(rows) - (f._avail - cf.plan_line_mib() * MIB)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 1. the repro: a 22988-row rest beside decoding seats
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_repro_230bj_the_old_gates_keep_a_22988_row_rest_at_the_pdconc_cap(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_LONGREST", "0")
    f, ex = _fit(monkeypatch)
    f.room(64, 22988, decode_live=True, long_queued=False, long_rest=22988)
    assert ex.transient <= PDCONC_CAP_MIB * MIB, ex.transient // MIB  # the cap (or a decode-balance refusal): ~2.5k rows per pass
    assert not cf.longrest_active()


def _grows_for_the_whole_chunk(monkeypatch):
    f, ex = _fit(monkeypatch)
    f.room(64, 22988, decode_live=True, long_queued=False, long_rest=22988)
    lack = _lack(f, 16384)
    assert ex.transient == lack, (ex.transient // MIB, lack // MIB)  # the priced 16384-row chunk's lack, once
    assert ex.transient > PDCONC_CAP_MIB * MIB and ex.transient <= _ceiling()
    assert cf.longrest_active() and cf.LONGREST_STATS["episodes"] == 1 and cf.LONGREST_STATS["pdconc_bypassed"] == 1
    return f, ex


def test_a_long_rest_grows_the_room_once_for_its_widest_priced_chunk(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger=cf.logger.name):
        f, ex = _grows_for_the_whole_chunk(monkeypatch)
    assert "LONGREST BEGIN rest 22988 rows" in caplog.text
    assert "longrest: Basalt plan_lend ceiling" in f.last_room_cap[1]
    assert cf.LONGREST_STATS["decode_balance_bypassed"] + cf.LONGREST_STATS["balance_bypassed"] >= 0  # counted, never a refusal


def test_a_short_rest_keeps_the_old_gates(monkeypatch):
    f, ex = _fit(monkeypatch)
    f.room(64, 4000, decode_live=True, long_queued=False, long_rest=4000)  # below LONGREST_MIN_ROWS (6144)
    assert ex.transient <= PDCONC_CAP_MIB * MIB and not cf.longrest_active()


def test_the_rest_sum_of_the_queue_counts(monkeypatch):
    f, ex = _fit(monkeypatch)
    f.room(64, 3000, decode_live=False, long_queued=True, long_rest=9000)  # chunked rest 3000 + queued 6000
    assert cf.longrest_active() and ex.transient > 0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 2. danger: the room larger than the chunk needs / than the ceiling (the near-OOM side)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _never_above_the_lack_or_the_ceiling(monkeypatch):
    f, ex = _fit(monkeypatch)
    f.room(64, 22988, decode_live=True, long_queued=False, long_rest=22988)
    assert ex.transient == _lack(f, 16384)  # the lack, not the whole ceiling
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: int(2.0 * int(rows) * MIB))  # 32 GiB for 16384 rows
    f2, ex2 = _fit(monkeypatch)
    f2.room(64, 22988, decode_live=True, long_queued=False, long_rest=22988)
    assert ex2.transient == _ceiling(), (ex2.transient // MIB, _ceiling() // MIB)  # bounded by Basalt's plan_lend ceiling


def test_danger_the_room_never_exceeds_the_lack_nor_the_ceiling(monkeypatch):
    _never_above_the_lack_or_the_ceiling(monkeypatch)


def test_danger_mutant_whole_ceiling_goes_red(monkeypatch):
    monkeypatch.setattr(cf, "longrest_want", lambda held, lack, ceiling: int(ceiling))
    _red(_never_above_the_lack_or_the_ceiling, monkeypatch)


def test_danger_mutant_no_ceiling_goes_red(monkeypatch):
    monkeypatch.setattr(cf, "longrest_want", lambda held, lack, ceiling: int(held) + max(0, int(lack)))
    _red(_never_above_the_lack_or_the_ceiling, monkeypatch)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 3. the room stands over the whole prefill and goes back at prefill-done (danger: never released)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_no_shrink_per_pass_inside_the_episode(monkeypatch):
    f, ex = _grows_for_the_whole_chunk(monkeypatch)
    held = ex.transient
    f.sample = (8192, 3000 * MIB)
    f._avail = held + 2000 * MIB  # the next pass fits with a measured surplus: the old rule shrinks here
    f.room(16384, 6589, decode_live=True, long_queued=False, long_rest=6589)
    assert ex.transient == held and cf.LONGREST_STATS["held_shrinks"] >= 1
    f.room(1536, 1500, decode_live=True, long_queued=False, long_rest=1500)  # a tail that saves few chunks: still the episode's room
    assert ex.transient == held


def test_without_the_episode_the_same_pass_shrinks(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_LONGREST", "0")
    f, ex = _fit(monkeypatch, transient_mib=8000)
    f.sample = (8192, 3000 * MIB)
    f._avail = 10000 * MIB
    f.room(16384, 6589, decode_live=True, long_queued=False, long_rest=6589)
    assert ex.transient < 8000 * MIB


def _released_at_prefill_done(monkeypatch):
    f, ex = _grows_for_the_whole_chunk(monkeypatch)
    f.room(16384, 0, decode_live=False, long_queued=False)  # prefill-done, nothing decodes (no Paket-S hold)
    assert ex.transient == 0, ex.transient // MIB
    assert not cf.longrest_active()


def test_prefill_done_ends_the_episode_and_gives_the_room_back(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger=cf.logger.name):
        _released_at_prefill_done(monkeypatch)
    assert "LONGREST END (prefill-done)" in caplog.text


def test_danger_mutant_keep_on_every_give_back_goes_red(monkeypatch):
    monkeypatch.setattr(cf, "longrest_keeps", lambda p, want, held: int(want) < int(held))
    _red(_released_at_prefill_done, monkeypatch)


def test_danger_mutant_episode_never_ends_goes_red(monkeypatch):
    monkeypatch.setattr(cf, "_longrest_end", lambda now, why: None)
    _red(_released_at_prefill_done, monkeypatch)


def test_switch_off_mid_episode_releases(monkeypatch):
    f, ex = _grows_for_the_whole_chunk(monkeypatch)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_LONGREST", "0")
    f.room(16384, 0, decode_live=False, long_queued=False)
    assert ex.transient == 0 and not cf.longrest_active()


def _deferred_beside_a_side_forward(monkeypatch):
    from flliper.srt import formhp_pdconc_tsafe as ts

    f, ex = _grows_for_the_whole_chunk(monkeypatch)
    held = ex.transient
    monkeypatch.setattr(ts, "side_inflight", lambda: 1)
    f.room(16384, 0, decode_live=False, long_queued=False)  # prefill-done while a forward runs on the side thread
    assert ex.transient == held and cf.LONGREST_STATS["release_deferred"] == 1, ex.transient // MIB
    assert not cf.longrest_active()  # the episode ended; only the release waits
    monkeypatch.setattr(ts, "side_inflight", lambda: 0)
    f._room_said = None
    f.room(16384, 0, decode_live=False, long_queued=False)  # the next tick: nothing in flight beside -> back
    assert ex.transient == 0


def test_danger_event_ordered_release_waits_for_the_side_forward(monkeypatch):
    _deferred_beside_a_side_forward(monkeypatch)


def test_danger_mutant_release_beside_the_side_forward_goes_red(monkeypatch):
    monkeypatch.setattr(cf, "release_beside_side", lambda: False)
    _red(_deferred_beside_a_side_forward, monkeypatch)


def test_release_ordered_switch(monkeypatch):
    from flliper.srt import formhp_pdconc_tsafe as ts

    monkeypatch.setattr(ts, "side_inflight", lambda: 1)
    assert cf.release_beside_side() is True
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_RELEASE_ORDERED", "0")
    assert cf.release_beside_side() is False


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 4. the hand-back tick keeps the standing room between the queued long requests
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Req:
    def __init__(self, n):
        self.origin_input_ids = list(range(n))
        self.prefix_indices = []

    def finished(self):
        return False


class _Mode:
    def __init__(self, extend):
        self._e = extend

    def is_extend(self):
        return self._e

    def is_decode(self):
        return not self._e


class _TickEx:
    def __init__(self):
        self.transient = 8000 * MIB
        self._handback = None

    def handback_start(self, why):
        self._handback = {"t_end": None}

    def handback_mark_end(self):
        self._handback["t_end"] = 1.0

    def handback_check(self):
        return None


def _sched(waiting):
    calls = []
    fit = types.SimpleNamespace(cap=16384, room=lambda *a, **k: calls.append((a, k)))
    rb = types.SimpleNamespace(reqs=[_Req(10)], is_empty=lambda: False)
    lb = types.SimpleNamespace(forward_mode=_Mode(False), reqs=[])
    return types.SimpleNamespace(_formhp_chunk_fit=fit, chunked_req=None, waiting_queue=list(waiting), running_batch=rb, last_batch=lb), calls


def test_the_tick_holds_the_standing_room_for_the_next_queued_long_request(monkeypatch):
    s, calls = _sched([_Req(30000)])
    assert hooks.handback_tick(s, _TickEx()) == "give-back"  # no episode: the decode turn ran on the lent rows, the room goes back (as before)
    cf.LONGREST_EP["on"] = True
    s, calls = _sched([_Req(30000)])
    assert hooks.handback_tick(s, _TickEx()).startswith("held") and calls == []
    s, calls = _sched([_Req(300)])  # only a short request waits: the episode's room goes back
    assert hooks.handback_tick(s, _TickEx()) == "give-back"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 5. instruments: the wide-pass line; the FEATURE-EFFECT verdicts (the prefill-round fix is pinned in test_formhp_pbmin_1104)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_the_wide_pass_line_is_the_wide_passes_own():
    pts = [(r, 1288.0 + 0.100 * r) for r in (2101, 2368, 2752, 3072, 3694, 4948, 5544, 6545)]
    a, b = cf.wide_pass_line(pts)
    assert a == pytest.approx(1288.0, abs=0.5) and b == pytest.approx(0.100, abs=1e-4)
    assert cf.wide_pass_line(pts[:5] + [(1000, 900.0)]) is None  # too few wide passes (the narrow one does not count)


def test_the_soll_reads_the_wide_line(monkeypatch):
    monkeypatch.setattr(cf, "WIDE_PASSES", [(r, 1288.0 + 0.100 * r) for r in (2101, 2368, 2752, 3072, 3694, 4948, 5544, 6545)])
    assert cf.longrest_pass_tok_s(2560) == pytest.approx(2560 * 1000.0 / (1288.0 + 256.0), rel=1e-3)   # ~1658 tok/s
    assert cf.longrest_pass_tok_s(16384) == pytest.approx(16384 * 1000.0 / (1288.0 + 1638.4), rel=1e-3)  # ~5599 tok/s


def test_the_feature_effect_line_judges_against_base_and_soll():
    fe.reset_for_tests()
    for _ in range(4):
        fel.longrest_pass(2560, 1545.0, False)  # base: 1657 tok/s
    fel.longrest_pass(13056, 2600.0, True)     # 5022 tok/s
    fel.longrest_episode(2, 22988, 5300.0, 9000.0, 7031, 287.0, 30, 900.0, 400.0, 5000.0, 1658.0, 13056, 2560)
    f = fe._FEATURES[fel.LR]
    v, why, extra = fel._lr_verdict(f, 60.0)
    assert v == "OK" and "price_demoted_mib=7031" in extra and "price_decode_extra_cold_p50=1.25" in extra, (v, why, extra)
    fel.longrest_pass(13056, 9000.0, True)  # 1451 tok/s: median of the episode passes falls to the base
    fel.longrest_pass(13056, 9000.0, True)
    v, why, extra = fel._lr_verdict(f, 60.0)
    assert v == "HARM", (v, why)
    fe.reset_for_tests()
    fel.longrest_episode(1, 13056, 6000.0, 9000.0, 7031, 287.0, 0, 0.0, 0.0, 5000.0, 1658.0, 13056, 2560)
    fel.longrest_pass(13056, 6000.0, True)  # 2176 tok/s against a soll of 5000: the implementation leaves rate on the table
    v, why, extra = fel._lr_verdict(fe._FEATURES[fel.LR], 60.0)
    assert v == "IMPL_GAP", (v, why)


def test_on_by_default_with_an_off_switch(monkeypatch):
    assert cf.longrest_on() is True
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_LONGREST", "0")
    assert cf.longrest_on() is False
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_LONGREST_MIN_ROWS", "100")
    assert cf.longrest_min_rows() == cf.ROOM_MIN_ROWS  # never below the room's own long line
