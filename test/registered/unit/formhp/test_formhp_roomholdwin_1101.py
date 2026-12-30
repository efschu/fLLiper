# SPDX-License-Identifier: Apache-2.0
"""formhp-roomholdwin-1101: the CHUNK-ROOM lend balance prices the extra cold share over the HOLD WINDOW (hand-back span +
the counted held rounds at the measured round length), not once per chunk. CPU only.

Numbers from boot formb230o (log boot_weg2_dkrnfnvfp4bbar1sw311011908_585e04263a_1101_190843.D.log):
  * refusal line: a lend saved 2 chunks (their fixed share 2 x 608 ms = 1216 ms), measured cold share
    decode_cold_frac = 1.00 ("lent 6678 / free 371 cold per round, n=79/71297");
  * one closed lend cycle: grow 20 ms, hand-back shrink 1 ms + fill 14 ms, hand-back window 700 ms, hold span 1170 ms over
    10 counted rounds -> measured round 117 ms, miss-held rounds 8 (formhp_pfhyb MISS_HOLD_ROUNDS);
  * the window ran 53 lend cycles while the arena stayed cold across the boot (cold_mean 1.15 vs 0.25 without the lends).
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_cold_classes():
    """formhp-roomkeep-1103: these tests write the module's DECODE_COLD classes and the hold-after window IN PLACE -- restored after
    each test, else the next file inherits decode_cold_frac = 1.0 (roomflap_1028 priced its lends at 1.0 x the hand-back window)."""
    saved = {k: list(v) for k, v in cf.DECODE_COLD.items()}
    left = cf._HOLD_AFTER["left"]
    yield
    for k, v in saved.items():
        cf.DECODE_COLD[k][:] = v
    cf._HOLD_AFTER["left"] = left


def _measured(fit, *, lent=6678.0, free=371.0, n_lent=79, n_free=71297, round_ms=117.0):
    """Measured inputs as the boot's own records: both cold classes past DECODE_COLD_MIN_ROUNDS, EMA round length known."""
    cf.DECODE_COLD["lent"][:] = [lent, n_lent]
    cf.DECODE_COLD["free"][:] = [free, n_free]
    fit.hold_round_ms = round_ms


def _cycle(fit):
    """One full lend cycle as the instruments record it: grow 20 ms, 10 counted decode rounds over a hold span of 1170 ms,
    hand-back shrink 1 ms + fill 14 ms behind a 700 ms hand-back window."""
    fit._note_lend(types.SimpleNamespace(ms=20.0, converted=0))
    cf.DECODE_COLD["lent"][1] += 10  # ten decode rounds while the room is held (what note_round_cold counts)
    hb = {"ms": 700.0, "ms_total": 1170.0, "shrink_ms": 1.0, "fill_ms": 14.0, "lent_mib": 1831.0, "interrupted": False}
    fit._fold_handback(types.SimpleNamespace(last_handback=hb, room_copy=None))


def _fresh(*, lent=6678.0, free=371.0):
    cf.DECODE_COLD["lent"][:] = [0.0, 0]
    cf.DECODE_COLD["free"][:] = [0.0, 0]
    fit = cf.ChunkFit(16384, 64)
    _measured(fit, lent=lent, free=free)
    return fit


# --------------------------------------------------------------------------------------------------------------
def test_hold_term_from_measured_parts(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PFHYB_MISS_HOLD_ROUNDS", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_HOLD_COST", raising=False)
    fit = _fresh()
    hold, rounds, rms = fit.hold_cost_ms()
    assert (rounds, rms) == (8, 117.0)
    assert abs(hold - 1.0 * 117.0 * 8) < 1e-6  # cold share: min(1, 6678/371 - 1) = 1.00
    # the rounds come from the cascade's own env (one source, no second constant)
    monkeypatch.setenv("FLLIPER_FORMHP_PFHYB_MISS_HOLD_ROUNDS", "4")
    hold4, rounds4, _rms = fit.hold_cost_ms()
    assert rounds4 == 4 and abs(hold4 - 1.0 * 117.0 * 4) < 1e-6
    # the Notaus: without the hold term the old one-shot figure stands alone
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_HOLD_COST", "0")
    assert fit.hold_cost_ms() == (0.0, 0, 0.0)


def test_hold_window_is_counted_not_assumed():
    # rounds held = what the DECODE_COLD lent-count gained while THIS lend was open; round ms = hold span / rounds
    fit = _fresh(lent=500.0, free=250.0)
    cf.DECODE_COLD["lent"][1] = 40  # some rounds counted before the lend: the baseline snapshots them
    _cycle(fit)
    assert abs(fit.hold_round_ms - 117.0) < 1e-9
    # the one-shot EMA keeps the OLD shape (grow + shrink/fill + cold share over the hand-back window) -- the hold term is
    # priced per decision, not smuggled into the EMA: one-shot = 20 + 1 + 14 + frac x 700, frac = min(1, 500/250 - 1) = 1.0
    assert abs(fit.room_cost_ms - 735.0) < 1e-6


def test_cold_arena_refuses_repeated_lends_from_the_second_cycle(monkeypatch):
    monkeypatch.setattr(cf, "chunk_fixed_ms", lambda: 608.0)
    monkeypatch.delenv("FLLIPER_FORMHP_PFHYB_MISS_HOLD_ROUNDS", raising=False)
    fit = _fresh()
    refusals = []
    for i in range(1, 54):  # the boot's 53 cycles
        bal = fit.room_balance(2)
        if bal is not None and bal[0] <= bal[1]:
            refusals.append(i)
        _cycle(fit)
    # cycle 1: nothing measured yet, the balance decides nothing (deadband lends, as before); from cycle 2 the measured
    # hold-window cost (one-shot 735 + hold 936) exceeds the saved fixed ms (2 x 608 = 1216) -- repeated lends stop,
    # the wide chunks the first cycle bought stay
    assert refusals and refusals[0] == 2 and len(refusals) == 52
    bal = fit.room_balance(2)
    assert bal is not None
    assert bal[0] == 1216.0
    assert abs(bal[3] - 735.0) < 1e-6                              # one-shot as before
    assert bal[4] == 8 and abs(bal[5] - 117.0) < 1e-9              # rounds x measured round ms
    assert abs((bal[3] + bal[4] * bal[5]) - bal[1]) < 1e-6         # deciding cost = one-shot + hold


def test_mild_cold_share_keeps_the_wide_chunks(monkeypatch):
    monkeypatch.setattr(cf, "chunk_fixed_ms", lambda: 608.0)
    monkeypatch.delenv("FLLIPER_FORMHP_PFHYB_MISS_HOLD_ROUNDS", raising=False)
    fit = _fresh(lent=300.0, free=250.0)  # cold share 0.20: hold = 0.2 x 117 x 8 = 187 ms
    refusals = []
    for i in range(1, 54):
        bal = fit.room_balance(2)
        if bal is not None and bal[0] <= bal[1]:
            refusals.append(i)
        _cycle(fit)
    # one-shot 35 + 0.2 x 700 = 175 ms; 175 + 187 = 362 ms < 1216 ms saved -> every cycle still lends: the chunk-width
    # gain (>= 8192-row chunks, p50 4641 tok/s) is kept while the arena is not cold-bound
    assert refusals == []
    bal = fit.room_balance(2)
    assert bal is not None and bal[0] > bal[1]


def test_hold_span_aligned_to_the_counted_rounds():
    # review 1102 (1): numerator and denominator over the SAME interval -- lend open to hand-back close. Clock stubbed.
    fit = _fresh()
    fit.hold_round_ms = None   # formhp-roomkeep-1103: this fold's own figure, not an EMA over _fresh's seeded 117 ms (0.7 x 117 + 0.3 x 167 = 132)
    fit.clock = lambda: 100.0
    fit._note_lend(types.SimpleNamespace(ms=20.0, converted=0))
    assert fit._lend_t0 == 100.0
    cf.DECODE_COLD["lent"][1] += 10
    hb = {"ms": 700.0, "ms_total": 1170.0, "t0": 100.5, "shrink_ms": 1.0, "fill_ms": 14.0,
          "lent_mib": 1831.0, "interrupted": False}
    fit._fold_handback(types.SimpleNamespace(last_handback=hb, room_copy=None))
    # span = (hb close 100.5 + 1.17) - open 100 = 1.67 s over the SAME 10 rounds -> 167 ms
    assert abs(fit.hold_round_ms - 167.0) < 1e-9
    assert fit._lend_t0 is None and fit._lend_open is False
    # a record without t0 keeps the old shape (hand-back window over the counted rounds)
    fit2 = _fresh()
    fit2.clock = lambda: 100.0
    fit2._note_lend(types.SimpleNamespace(ms=20.0, converted=0))
    cf.DECODE_COLD["lent"][1] += 10
    fit2._fold_handback(types.SimpleNamespace(
        last_handback={"ms": 700.0, "ms_total": 1170.0, "shrink_ms": 1.0, "fill_ms": 14.0,
                       "lent_mib": 1831.0, "interrupted": False}, room_copy=None))
    assert abs(fit2.hold_round_ms - 117.0) < 1e-9


def test_after_refill_window_is_its_own_measurement():
    # review 1102 (2): closing a hand-back opens the after-refill window; exactly miss_hold_rounds decode rounds join it.
    fit = _fresh()
    cf._HOLD_AFTER["left"] = 0
    cf.DECODE_COLD["after"][:] = [0.0, 0]
    fit._note_lend(types.SimpleNamespace(ms=20.0, converted=0))
    fit._fold_handback(types.SimpleNamespace(
        last_handback={"ms": 700.0, "ms_total": 1170.0, "shrink_ms": 1.0, "fill_ms": 14.0,
                       "lent_mib": 1831.0, "interrupted": False}, room_copy=None))
    assert cf._HOLD_AFTER["left"] == cf.miss_hold_rounds() == 8
    for _ in range(10):
        cf.note_round_cold(900, decode=True)
    assert cf.DECODE_COLD["after"][1] == 8  # the window spent itself after miss_hold_rounds rounds
    assert cf._HOLD_AFTER["left"] == 0
    # enough rounds in both classes -> the hold term reads the AFTER share, not the beside-the-lend share
    cf.DECODE_COLD["after"][:] = [740.0, 40]
    cf.DECODE_COLD["free"][:] = [370.0, 200]
    assert abs(cf.hold_cold_frac() - 1.0) < 1e-9  # 740/370 - 1, capped at 1.0
    fit.hold_round_ms = 100.0
    hold, rounds, _rms = fit.hold_cost_ms()
    assert rounds == 8 and abs(hold - 1.0 * 100.0 * 8) < 1e-9
    # prefill rounds never join the window
    cf._HOLD_AFTER["left"] = 3
    n0 = cf.DECODE_COLD["after"][1]
    cf.note_round_cold(1200, decode=False)
    assert cf.DECODE_COLD["after"][1] == n0


def test_stale_cost_names_its_return_path_once(caplog, monkeypatch):
    import logging

    monkeypatch.setattr(cf, "chunk_fixed_ms", lambda: 608.0)   # formhp-roomkeep-1103: a measured fixed share (230o), else room_balance returns before the TTL branch
    fit = _fresh()
    fit._note_lend(types.SimpleNamespace(ms=20.0, converted=0))
    fit._fold_handback(types.SimpleNamespace(
        last_handback={"ms": 700.0, "ms_total": 1170.0, "shrink_ms": 1.0, "fill_ms": 14.0,
                       "lent_mib": 1831.0, "interrupted": False}, room_copy=None))
    assert fit.room_cost_ms is not None
    base = fit.clock()
    fit.clock = lambda: base + cf.ROOM_COST_TTL_S + 1.0
    with caplog.at_level(logging.INFO):
        assert fit.room_balance(2) is None
        assert fit.room_balance(2) is None
    said = [r.getMessage() for r in caplog.records if "return path" in r.getMessage()]
    assert len(said) == 1
    # a fresh closed lend re-arms the line for the next stale episode
    fit.clock = lambda: base + cf.ROOM_COST_TTL_S + 2.0
    fit._note_lend(types.SimpleNamespace(ms=10.0, converted=0))
    fit._fold_handback(types.SimpleNamespace(
        last_handback={"ms": 100.0, "ms_total": 200.0, "shrink_ms": 1.0, "fill_ms": 4.0,
                       "lent_mib": 500.0, "interrupted": False}, room_copy=None))
    assert fit._ttl_said is False


def test_decode_branch_is_priced_when_the_hold_cost_is_on():
    """formhp-roomkeep-1103: the source pins of the decode branch moved to behaviour tests (test_formhp_k4_roomkeep2_1103); the
    balance still carries the width gain and names its return path."""
    import inspect

    rsrc = inspect.getsource(cf.ChunkFit.room_balance)
    assert "gain_ms" not in rsrc and "return path" in rsrc and not hasattr(cf, "width_gain_ms")
