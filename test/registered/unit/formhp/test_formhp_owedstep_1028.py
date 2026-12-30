# SPDX-License-Identifier: Apache-2.0
"""formhp-ackroom-1028 OWED STEP: an owed chunk-room rest repays below the swap staging's floor, stepwise, and the decode's
extra cold share of a lend is measured. CPU only, one file, plain pytest, never -n.

formb155 (``boot_..._c771eb0a5c_1028_181556``), TP0:
  "give 678 MiB (was 0) for a 2624-row chunk"; "keep 678 MiB for a 192-row chunk (fits 2368, remaining
  138): card free 1297 MiB - keep 1408 (line 400 + decode cache 512 + side 496; ...) - next chunk 1373 MiB pays no row back
  yet (waits 2 s) cause=prefill-done"; HANDBACK owed_mib=678.6; nothing back until the next lend;
  "keep lowered 1944 -> 1408 MiB = the pre-lend avail 1158 MiB - general cache 852". 1408 = the swap staging's
  floor (formhp-stageroom-1028: SWAP_HARD 512 + user reserve 640 + booked staging 256) -- ABOVE the card the room borrowed
  from, so the owed rows waited for VRAM the card never had while the decode ran colder. 40 such waits in the boot: 16 with
  card free < keep alone, 15 < keep + the pass's chunk need, 9 other.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_os_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RF = _sibling("test_formhp_roomflap_1028")


@pytest.fixture(autouse=True)
def _knobs(monkeypatch):
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 640 * MIB)
    monkeypatch.setattr(cf, "LEND_KEEP_OOM_STEP_MIB", 0)
    monkeypatch.setattr(cf, "ROOM_OWED_STEP_MIB", 256, raising=False)
    monkeypatch.setattr(cf, "_swap_job_active", lambda: False, raising=False)
    monkeypatch.setattr(cf, "handback_stage_bytes", lambda: 256 * MIB)
    monkeypatch.setattr(cf, "_swap_hard_mib", lambda: 512)
    for c in getattr(cf, "DECODE_COLD", {}).values():
        c[0], c[1] = 0.0, 0
    yield
    for c in getattr(cf, "DECODE_COLD", {}).values():
        c[0], c[1] = 0.0, 0


def _formb155(monkeypatch, free_mib=1297, held_mib=678):
    card = RF._Card(free_mib=free_mib)
    ex = RF._Ex(transient_mib=held_mib)
    f = RF._fit(monkeypatch, card, ex)
    monkeypatch.setattr(cf, "handback_keep_bytes", lambda gc: (1944 * MIB, 400 * MIB, 512 * MIB))
    monkeypatch.setattr(cf, "_host_general_cache", lambda: 852 * MIB)
    f._lend_avail0 = 1158 * MIB  # "the pre-lend avail 1158 MiB"
    return f, ex, card


# ---------------------------------------------------------------------------------------------------------------------------
# 1. the owed rest repays below the staging floor, a step at a time
# ---------------------------------------------------------------------------------------------------------------------------

def test_repro_formb155_an_owed_rest_repays_below_the_staging_floor_stepwise(monkeypatch):
    """RED on c771eb0a5: card free 1297 < keep 1408 (the staging floor) -> 'pays no row back yet' for the whole decode."""
    f, ex, card = _formb155(monkeypatch)
    assert f.lend_keep_bytes(1944 * MIB, 852 * MIB) == 1408 * MIB  # the staging floor, as logged
    f.room(16384, 0, decode_live=True, long_queued=False)  # prefill done, a decode runs
    assert ex.transient == (678 - 256) * MIB, ex.transient // MIB  # one step of 256 MiB below the floor
    assert f.owed_keep_bytes(1944 * MIB, 852 * MIB) == 1040 * MIB  # near-OOM 400 + user reserve 640 (+ OOM step 0)
    assert f.owed_steps == 1 and f.owed_step_mib == 256 and ex.room_owed is True
    f.room(16384, 0, decode_live=True, long_queued=False)  # the next round: the step waits ROOM_WAIT_RETRY_S
    assert ex.transient == 422 * MIB
    card.free -= 256 * MIB  # the step's rows took their driver-free bytes
    f._room_retry_t = 0.0
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient == 422 * MIB - 1 * MIB  # 1041 - 1040: the physical line holds, the rest stays owed (named)
    card.free -= 1 * MIB
    f._room_retry_t = 0.0
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient == 421 * MIB and f._room_said[1] == "wait"


def test_a_swap_job_in_flight_keeps_the_staging_floor(monkeypatch):
    f, ex, _card = _formb155(monkeypatch)
    monkeypatch.setattr(cf, "_swap_job_active", lambda: True)
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient == 678 * MIB and f.owed_steps == 0 and f.owed_step_swap_held >= 1


def test_step_zero_is_the_old_floor(monkeypatch):
    f, ex, _card = _formb155(monkeypatch)
    monkeypatch.setattr(cf, "ROOM_OWED_STEP_MIB", 0)
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient == 678 * MIB and f.owed_steps == 0


def test_above_the_staging_floor_the_rest_goes_at_once_and_one_step_below(monkeypatch):
    f, ex, _card = _formb155(monkeypatch, free_mib=1889, held_mib=1484)  # "card free 1889 MiB pays 356 of 1484"
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient == (1484 - (1889 - 1408) - 256) * MIB, ex.transient // MIB


def test_without_a_baseline_and_for_a_room_in_use_nothing_steps(monkeypatch):
    f, ex, _card = _formb155(monkeypatch)
    f._lend_avail0 = None  # the plan keep (1944 > card free): no step below a plan line
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient == 678 * MIB and f.owed_steps == 0
    f2, _ex2, _c = _formb155(monkeypatch)
    base, deep = f2._giveback_budget(1297 * MIB, 1408 * MIB, 1944 * MIB, 852 * MIB, 0, 0, owed=False)
    assert base == -111 * MIB and deep is None  # a lend in use / a tail's surplus: the staging floor as before


def test_the_user_reserve_and_near_oom_bound_every_step(monkeypatch):
    f, _ex, _card = _formb155(monkeypatch)
    f._lend_avail0 = 0
    assert f.owed_keep_bytes(1944 * MIB, 5000 * MIB) == (cf.NEAR_OOM_MIB + 640) * MIB
    monkeypatch.setattr(cf, "LEND_KEEP_OOM_STEP_MIB", 256)  # the OOM strategy's step lifts this floor too
    assert f.owed_keep_bytes(1944 * MIB, 5000 * MIB) == (cf.NEAR_OOM_MIB + 640 + 256) * MIB


def test_swap_job_active_reads_the_installed_driver(monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    monkeypatch.undo()  # the real accessor
    monkeypatch.setattr(SC, "_INSTALLED", None)
    assert cf._swap_job_active() is False
    monkeypatch.setattr(SC, "_INSTALLED", types.SimpleNamespace(state="idle"))
    assert cf._swap_job_active() is False
    for st in ("staging_down", "prepared", "staging_up", "committing"):
        monkeypatch.setattr(SC, "_INSTALLED", types.SimpleNamespace(state=st))
        assert cf._swap_job_active() is True


# ---------------------------------------------------------------------------------------------------------------------------
# 2. the last chunk's pass width holds the rest only for that pass
# ---------------------------------------------------------------------------------------------------------------------------
def test_repro_formb155_the_pass_width_alone_waits_for_the_pass_end_not_2_s(monkeypatch):
    """RED on c771eb0a5: a give-back held only by the decided pass's chunk need (formhp-lendpeak-1028, kept: formb146's OOM)
    waited ROOM_WAIT_RETRY_S; now the next decision (the round tick after the pass) asks again."""
    f, ex, _card = _formb155(monkeypatch, free_mib=2400)
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: (1373 if rows >= 2368 else 0) * MIB)
    f.room(2368, 138, decode_live=True, long_queued=False, pass_width=2368)  # The last 192-row chunk's pass
    assert ex.transient == 678 * MIB and f._room_retry_t == 0.0
    f.room(2368, 0, decode_live=True, long_queued=False)  # the round tick after the pass: no width decided
    assert ex.transient < 678 * MIB


def test_a_card_that_cannot_pay_without_the_pass_waits_as_before(monkeypatch):
    f, ex, _card = _formb155(monkeypatch, free_mib=1040)
    monkeypatch.setattr(cf, "_host_general_cache", lambda: 0)  # no cache the empty_cache could hand back: est = free
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: (1373 if rows >= 2368 else 0) * MIB)
    f.room(2368, 138, decode_live=True, long_queued=False, pass_width=2368)
    assert ex.transient == 678 * MIB and f._room_retry_t > time.monotonic()


# ---------------------------------------------------------------------------------------------------------------------------
# 3. review (1) of roomstand: the decode's extra cold share is measured (FORMHP-ROUND), the 0.32 only seeds it
# ---------------------------------------------------------------------------------------------------------------------------
def _lent(monkeypatch, on):
    ex = types.SimpleNamespace(transient=100 if on else 0, room_owed=False)
    monkeypatch.setattr(ke, "installed", lambda: ex)


def test_decode_cold_frac_seed_until_both_classes_are_measured(monkeypatch):
    _lent(monkeypatch, False)
    for _ in range(cf.DECODE_COLD_MIN_ROUNDS):
        cf.note_round_cold(788, decode=True)
    _lent(monkeypatch, True)
    for _ in range(cf.DECODE_COLD_MIN_ROUNDS - 1):
        cf.note_round_cold(937, decode=True)
    assert cf.decode_cold_frac() == cf.ROOM_DECODE_COLD_FRAC and "seed" in cf.decode_cold_text()
    cf.note_round_cold(937, decode=True)  # formb154: 937 / 788 - 1 = 0.19
    assert cf.decode_cold_frac() == pytest.approx(937 / 788 - 1.0)
    assert "measured lent 937/free 788" in cf.decode_cold_text()


def test_decode_cold_frac_counts_decode_rounds_only_and_is_bounded(monkeypatch):
    _lent(monkeypatch, True)
    cf.note_round_cold(99999, decode=False)  # a prefill round (door values): not the decode's share
    assert cf.DECODE_COLD["lent"][1] == 0
    for _ in range(cf.DECODE_COLD_MIN_ROUNDS):
        cf.note_round_cold(5000, decode=True)
    _lent(monkeypatch, False)
    for _ in range(cf.DECODE_COLD_MIN_ROUNDS):
        cf.note_round_cold(1000, decode=True)
    assert cf.decode_cold_frac() == cf.DECODE_COLD_FRAC_MAX  # 4.0 clamped to 1.0
    for c in getattr(cf, "DECODE_COLD", {}).values():
        c[0], c[1] = 0.0, 0
    ex = types.SimpleNamespace(transient=100, room_owed=True)  # an OWED rest is not a lend in use: booked as free
    monkeypatch.setattr(ke, "installed", lambda: ex)
    cf.note_round_cold(900, decode=True)
    assert cf.DECODE_COLD["free"][1] == 1 and cf.DECODE_COLD["lent"][1] == 0


def test_decode_balance_prices_with_the_measured_share(monkeypatch):
    monkeypatch.setattr(cf, "decode_cold_frac", lambda: 0.19)
    saved, cost = cf.decode_balance(5, 5056, 15442, line=(744.0, 0.1209))
    assert cost == pytest.approx(0.19 * (4 * 744.0 + 0.1209 * 15442), rel=1e-6)


def test_the_round_collector_feeds_the_measurement(monkeypatch):
    from flliper.srt import formhp_instruments as I

    _lent(monkeypatch, False)
    c = I.FormhpRoundCollector(layers=2)
    c.start_round(1)
    c.record_layer(0, 300)
    c.record_layer(1, 400)
    c.finish_round()  # no door values: a decode round
    assert cf.DECODE_COLD["free"] == [700.0, 1]
    c.start_round(2)
    c.record_layer(0, 300, door_wait_ms=0.1)
    c.record_layer(1, 400, door_wait_ms=0.1)
    c.finish_round()  # a prefill round
    assert cf.DECODE_COLD["free"][1] == 1
