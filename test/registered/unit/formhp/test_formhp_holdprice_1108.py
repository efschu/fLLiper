# SPDX-License-Identifier: Apache-2.0
"""formhp-holdprice-1108: the CHUNK-ROOM hold price is the measured length of a DECODE ROUND, not a lend window's wall clock over its
few decode rounds -- and a poisoned price never locks the lend for the rest of the boot. CPU only.

Numbers from boot 230v7n (code 2cfdde218, log boot_weg2_dkrnfnvfp4bbar1sw311081047_2cfdde2189_1108_104739.D.log):
  * "miss-held rounds x N ms" over the boot: 0 (26 lines) -> 5524 (85) -> 5958 (104) -> 4358 (675); the EMA (0.3) steps need window
    figures of 5524, ~6971 and ~625 ms per round, while FORMHP-DSTEP wall_mean read 22-27 ms (merge_tor eff bs1-6: 20-50 ms);
  * on 41 hand-backs closed with no decode round counted as "lent" (prefill-first: the decode pauses while the room is
    lent) -- the price was never re-measured, each close refreshed the 120 s TTL, 706 refusals: "saves 5 chunk(s) x 265 ms fixed =
    1326 ms <= lend cost 35050 ms = one-shot 184 ms + hold 34866 ms (8 miss-held rounds x 4358 ms)".
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_dstep as ds  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import pytest  # noqa: E402

EFF_MS = 25.0  # a decode round as FORMHP-DSTEP measured it in 230v7n (wall_mean 22-27 ms)


@pytest.fixture(autouse=True)
def _restore(monkeypatch):
    saved = {k: list(v) for k, v in cf.DECODE_COLD.items()}
    left = cf._HOLD_AFTER["left"]
    eff = dict(getattr(ds, "EFF_ROUND", {}) or {})
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_HOLD_ROUND_EFF", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_HOLD_COST", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PFHYB_MISS_HOLD_ROUNDS", raising=False)
    _no_dstep()
    yield
    for k, v in saved.items():
        cf.DECODE_COLD[k][:] = v
    cf._HOLD_AFTER["left"] = left
    if hasattr(ds, "EFF_ROUND"):
        ds.EFF_ROUND.clear()
        ds.EFF_ROUND.update(eff)


def _no_dstep():
    if hasattr(ds, "EFF_ROUND"):
        ds.EFF_ROUND.update({"ms": None, "last": None, "n": 0, "rows": 0, "windows": 0, "t": None})


def _dstep_window(eff_ms=EFF_MS, n=64, pf_ms=0.0):
    """One FORMHP-DSTEP window as the decode publishes it (no lend involved)."""
    return ds.note_eff_round(eff_ms * n + pf_ms, n, pf_ms, rows=8)


def _fit():
    for k in cf.DECODE_COLD:
        cf.DECODE_COLD[k][:] = [0.0, 0]
    cf.DECODE_COLD["lent"][:] = [500.0, 79]     # decode_cold_frac = min(1, 500/250 - 1) = 1.0 (230v7n priced at the cap too)
    cf.DECODE_COLD["free"][:] = [250.0, 71297]
    fit = cf.ChunkFit(16384, 64)
    fit.clock = lambda: fit._t
    fit._t = 100.0
    return fit


def _lend_cycle(fit, *, span_s, decode_rounds, hb_ms=400.0, cls="lent"):
    """A lend that stays open ``span_s`` seconds (prefill-first: idle / ack wait / planning between the forwards) while only
    ``decode_rounds`` decode rounds run, then closes with a ``hb_ms`` hand-back."""
    fit._note_lend(types.SimpleNamespace(ms=20.0, converted=0))
    cf.DECODE_COLD[cls][1] += decode_rounds
    t_close = fit._t + span_s
    hb = {"ms": hb_ms, "ms_total": hb_ms, "t0": t_close - hb_ms * 1e-3, "shrink_ms": 1.0, "fill_ms": 14.0,
          "lent_mib": 1831.0, "interrupted": False}
    fit._t = t_close
    fit._fold_handback(types.SimpleNamespace(last_handback=hb, room_copy=None))


# ---- red before the fix, green after -------------------------------------------------------------------------------------
def test_long_window_with_two_rounds_keeps_the_round_price_at_the_decode_round():
    fit = _fit()
    _dstep_window()
    _lend_cycle(fit, span_s=5.0, decode_rounds=2)       # 5 s window / 2 rounds = 2500 ms "per round"
    hold, rounds, round_ms = fit.hold_cost_ms()
    assert rounds == 8
    assert round_ms < 100.0, f"round price {round_ms:.0f} ms from a 5 s window over 2 rounds"
    assert abs(round_ms - EFF_MS) < 1e-6 and fit.hold_round_src.startswith("dstep-eff")
    assert hold < 1000.0


def test_long_window_with_two_rounds_without_dstep_sets_no_price():
    fit = _fit()                                         # no FORMHP-DSTEP window in this process: the fallback alone
    _lend_cycle(fit, span_s=5.0, decode_rounds=2)
    _hold, _rounds, round_ms = fit.hold_cost_ms()
    assert round_ms < 100.0, f"round price {round_ms:.0f} ms from a 5 s window over 2 rounds"
    assert fit.hold_round_fold is not None and fit.hold_round_fold > 1000.0   # still NAMED (instrument), never priced


def test_poisoned_price_recovers_from_the_decode_without_a_lend(monkeypatch):
    monkeypatch.setattr(cf, "chunk_fixed_ms", lambda: 265.0)
    fit = _fit()
    fit.hold_round_ms = 4358.0                           # the 230v7n state on: one-shot 184 ms, fresh
    fit.room_cost_ms, fit._cost_t = 184.0, fit._t
    for _ in range(3):
        _dstep_window()                                  # the decode runs on; no lend closes
    _hold, _rounds, round_ms = fit.hold_cost_ms()
    assert abs(round_ms - EFF_MS) < 1e-6
    bal = fit.room_balance(5)
    # 5 x 265 = 1325 ms saved against 184 + 1.0 x 8 x 25 = 384 ms: the lend runs (230v7n: 35050 ms, refused)
    assert bal is not None and bal[0] > bal[1] and abs(bal[1] - 384.0) < 1e-6


def test_poisoned_window_figure_expires_while_zero_round_lends_close(monkeypatch):
    monkeypatch.setattr(cf, "chunk_fixed_ms", lambda: 265.0)
    fit = _fit()                                         # no DSTEP: only the fallback could lock
    _lend_cycle(fit, span_s=34.9, decode_rounds=8)       # a window figure of ~4358 ms that passes the 8-round floor
    assert fit.hold_cost_ms()[2] > 4000.0
    # then only lends with no decode round in them close (230v7n: 41 of them) -- every close refreshes the one-shot's TTL
    for _ in range(4):
        fit._t += 40.0
        _lend_cycle(fit, span_s=2.0, decode_rounds=0)
    assert fit.hold_cost_ms() == (0.0, 0, 0.0), "the window figure did not expire"
    assert fit.hold_round_src.startswith("window-stale")
    bal = fit.room_balance(5)
    assert bal is not None and bal[0] > bal[1]           # 5 x 265 ms saved beats the honest one-shot: the lend runs again


def test_one_shot_cold_term_counts_the_decode_rounds_not_the_ack_wait():
    fit = _fit()
    _dstep_window()
    # a hand-back held open 5 s ("not acked by both peers") with NO decode round in it: no decode paid the cold share
    _lend_cycle(fit, span_s=6.0, decode_rounds=0, hb_ms=5000.0)
    assert abs(fit.room_cost_ms - (20.0 + 1.0 + 14.0)) < 1e-6
    assert abs(fit.room_cost_ms_per_mib - 35.0 / 1831.0) < 1e-9
    # 4 decode rounds ran in the window (a released return): they pay frac x 4 x the measured round
    fit2 = _fit()
    _lend_cycle(fit2, span_s=6.0, decode_rounds=4, hb_ms=5000.0, cls="return")
    assert abs(fit2.room_cost_ms - (35.0 + 1.0 * 4 * EFF_MS)) < 1e-6


# ---- the source and the instrument ----------------------------------------------------------------------------------------
def test_dstep_publishes_merge_tors_effective_round(monkeypatch):
    from flliper.srt import formhp_pfpause as pf

    life = {"extend_ms": 0.0, "res_extend_ms": 0.0}
    monkeypatch.setattr(pf, "lifetime", lambda: dict(life))
    clk = {"t": 10.0}
    lines = []
    d = ds.FormhpDStep(64, clock=lambda: clk["t"], emit=lines.append, cpu_clock=None, pace=0)
    for i in range(66):
        d.begin(8)
        clk["t"] += 0.015
        d.end()
        clk["t"] += 0.005
        if i == 30:                                      # a 480 ms prefill pass between two rounds (< IDLE_RESTART_S)
            clk["t"] += 0.480
            life["extend_ms"] += 470.0
            life["res_extend_ms"] += 10.0
    assert lines, "no FORMHP-DSTEP line"
    e = ds.eff_round()
    assert e["n"] == 64 and e["windows"] == 1
    # merge_tor: (wall_sum - n x (sr_ms.extend + sr_res_ms.extend)) / n = (63 x 20 + 500 - 480) / 64 = 20 ms
    assert abs(e["ms"] - 20.0) < 1e-6
    # an idle pause > IDLE_RESTART_S restarts the window: never in the round
    clk["t"] += 30.0
    for _ in range(66):
        d.begin(8)
        clk["t"] += 0.015
        d.end()
        clk["t"] += 0.005
    assert abs(ds.eff_round()["last"] - 20.0) < 1e-6


def test_eff_round_skips_unseparable_and_short_windows():
    assert ds.note_eff_round(1600.0, 64, None) is None   # no PFPAUSE counters: merge_tor counts such lines out
    assert ds.note_eff_round(100.0, 4, 0.0) is None      # too short
    assert ds.note_eff_round(100.0, 64, 500.0) is None   # edge: a pass outside the window's wall -> not positive
    assert ds.eff_round()["ms"] is None


def test_decision_lines_name_the_source_and_value():
    fit = _fit()
    _dstep_window()
    _lend_cycle(fit, span_s=5.0, decode_rounds=2)
    fit.hold_cost_ms()
    note = fit.hold_round_note()
    assert note.startswith("src=dstep-eff/1w") and "window=2" in note
    src = open(cf.__file__).read()
    assert src.count("self.hold_round_note()") >= 2      # the refusal line and the give line


def test_switch_off_is_the_old_window_figure(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_HOLD_ROUND_EFF", "0")
    fit = _fit()
    _dstep_window()
    _lend_cycle(fit, span_s=5.0, decode_rounds=2)
    _hold, _rounds, round_ms = fit.hold_cost_ms()
    assert round_ms > 2000.0 and fit.hold_round_src == "window-legacy"


# ---- review holdprice-1108 A1 / M1 ------------------------------------------------------------------------------------------
def test_run_engine_rounds_count_through_dstep_only(monkeypatch):
    """A1: the C++ RUN engine calls only formhp_dstep.begin/end (formhp_round_run._dstep_round), never note_round_cold -- the
    one-shot's cold bound must still see those rounds (230v7n: 1531 FORMHP-ROUND lines against >= 3136 DSTEP rounds)."""
    fit = _fit()
    _dstep_window()                                      # the price: eff 25 ms
    clk = {"t": 50.0}
    d = ds.FormhpDStep(64, clock=lambda: clk["t"], emit=lambda _l: None, cpu_clock=None, pace=0)
    monkeypatch.setattr(ds, "_ACTIVE", d)
    fit._note_lend(types.SimpleNamespace(ms=20.0, converted=0))
    for _ in range(70):                                  # 69 walls; a line (and its _reset) at the 64th
        ds.begin(8)
        clk["t"] += 0.015
        ds.end()
        clk["t"] += 0.010
    assert sum(int(v[1]) for v in cf.DECODE_COLD.values()) == 79 + 71297   # DECODE_COLD untouched: the RUN path
    assert ds.decode_rounds_total() >= 69
    hb = {"ms": 5000.0, "ms_total": 5000.0, "shrink_ms": 1.0, "fill_ms": 14.0, "lent_mib": 1831.0, "interrupted": False}
    fit._fold_handback(types.SimpleNamespace(last_handback=hb, room_copy=None))
    eff = ds.eff_round()["ms"]                           # the line folded the RUN window into the EMA too
    assert abs(fit.room_cost_ms - (35.0 + 1.0 * min(5000.0, 69 * eff))) < 1e-6
    assert fit.room_cost_ms > 35.0 + 1000.0              # not ~0: the cold share of the RUN rounds is priced


def test_no_price_bounds_by_counted_rounds_not_the_wall():
    """M1: no DSTEP window, no window figure (boot start / DSTEP or PFPAUSE off): 0 rounds -> no cold term, n rounds -> n x seed."""
    fit = _fit()
    _lend_cycle(fit, span_s=6.0, decode_rounds=0, hb_ms=5000.0)
    assert abs(fit.room_cost_ms - 35.0) < 1e-6
    fit2 = _fit()
    _lend_cycle(fit2, span_s=6.0, decode_rounds=4, hb_ms=5000.0, cls="return")
    assert abs(fit2.room_cost_ms - (35.0 + 1.0 * 4 * cf.HOLD_ROUND_SEED_MS)) < 1e-6
