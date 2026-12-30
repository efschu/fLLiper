# SPDX-License-Identifier: Apache-2.0
"""formhp-roomalias-1111 POOL CALIBRATE (pure host, no CUDA): the pool price of a pass rides the boot's OWN measurement once
one exists -- FLLIPER_FORMHP_POOL_CALIBRATE, default ON; Notaus 0 = the old price.

Numbers are the two 1112 boots' own constants (formhp_pfpool's block above ``POOL_CALIB_BEYOND_FRAC`` names the lines):
NVFP4 boot ..._ad871d4226_1112_002106, l.~20681: rows=10688 priced pool=10610 MiB with ratio 9619 (= the fresh-width floor
0.90 x rows, "no measured fresh pass >= 0.75 x rows"); the SAME pass measured afterwards (PFPOOL PASS id=11 grow_mib=3292 /
outside_mib=802; WIDEN-PEAK id=11 peak_mib=4094, mib_per_row=0.3831, learned_max=0.4020). The next widths of that lend then
read the peak 4094 -- the calibration's whole point -- instead of the floor again. Cases 2 and 5 are the discriminating ones:
they are RED on the price without the calibration (floor 0.90 x rows); cases 1, 3, 4 pin that the floor and the old price stay
untouched exactly where the brief keeps them (no measurement / measurement too narrow / switch off). The OOM guards
(formhp-oom229d-1101 floor, formhp-widen-1031 WIDEN floor) stay as the unchanged fallback; above every measured width the
calibrated ratio carries the surcharge POOL_CALIB_BEYOND_FRAC (1.1), so the calibration never eats that protection.

CPU only, one file, plain pytest, never -n.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20
# the boots' constants (same numbers the module documents)
CAL_ROWS = 10688     # the measured pass of boot ..._ad871d4226 (PASS id=11 / WIDEN-PEAK id=11)
CAL_PEAK = 4094      # its measured WIDEN-PEAK peak_mib (net pool-side MiB, side books apart)
BOOT_B_W = 14784     # the later chunk width that was still priced at the floor
BOOT_A_W = 14208     # the same width one page down (case 5: "~ Messung")
R_MEAS = CAL_PEAK / CAL_ROWS     # 0.3831 MiB/row -- the boot's own measured per-row figure


@pytest.fixture
def env(monkeypatch):
    """The pool module with its env seam read straight from os.environ (the fix_1030 file's pattern, trimmed)."""
    for n in ("FLLIPER_FORMHP_PF_POOL", "FLLIPER_FORMHP_PF_POOL_MIN_ROWS", "FLLIPER_FORMHP_PF_POOL_SHARED",
              "FLLIPER_FORMHP_POOL_CALIBRATE"):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setattr(pp, "_env_on", lambda name, default=True: os.environ.get(name, "1") not in ("0", "false", "off"))
    monkeypatch.setattr(pp, "min_rows", lambda: int(os.environ.get("FLLIPER_FORMHP_PF_POOL_MIN_ROWS", "1024")))
    # ``on()`` additionally asks the torch for a live CUDA context (formhp_pfpool.on); this file is CPU-only by design, so the
    # seam answers for it -- otherwise ``price_parts`` takes its "pool off" early return and every term is 0 (the same seam
    # test_formhp_pfpool_fix_1030.py:358 sets). The calibration arithmetic itself is pure host math.
    monkeypatch.setattr(pp, "on", lambda: True)
    pp._KEPT.clear()
    pp._KIND.clear()
    pp._LEND["rows_max"] = 0
    del pp._RATIO[:]
    del pp._PTS[:]
    del pp._WIDEN[:]
    del pp._WIDEN_PTS[:]
    del pp._WIDEN_WIDE[:]
    del pp._OUTSIDE[:]
    pp._OUT_FORM.clear()
    pp._OUT_FORM_CLEAN.clear()
    pp._FRESH.clear()
    del pp._FRESH_ROWS[:]
    return monkeypatch


def _seed_measured(monkeypatch=None):
    """One recorded fresh-pool measurement, exactly as note_widen_peak / note_fresh write it at the pass-end event."""
    pp._WIDEN.append(R_MEAS)
    pp._WIDEN_PTS.append((CAL_ROWS, float(CAL_PEAK), 1))
    pp._WIDEN_WIDE.append((CAL_ROWS, float(CAL_PEAK), 1))
    pp._FRESH.append((CAL_ROWS, 0, float(CAL_PEAK)))


def _floor_price(rows: int) -> int:
    return int(float(pp.SEED_POOL_MIB_PER_ROW) * float(rows) * MIB)


def test_without_a_measurement_the_price_stays_the_floor(env):
    """First pass of an unknown width: floor 0.90/row over a learned 0.5 -- exactly the price before the calibration."""
    pp._RATIO.append(0.5)
    z = pp.price_parts(2048)
    assert z["floor"] == int(0.9 * 2048 * MIB)
    assert z["ratio"] == int(pp.fresh_floor_mib(2048) * MIB) == int(0.9 * 2048 * MIB)
    assert pp.calibrated_row_mib(2048) is None      # no point -> None -> the caller keeps the floor


def test_measured_pass_prices_a_wider_chunk_from_the_measurement(env):
    """Case (A)/(2): measurement rows=10688 peak=4094, asked W=14784 -- the price is the measurement (upper median x rows,
    x BEYOND_FRAC above the measured width), NOT the floor 0.90 x rows. RED without the calibration: floor pricing 13305 MiB."""
    pp._RATIO.append(0.5)
    _seed_measured()
    z = pp.price_parts(BOOT_B_W)
    expected = int(R_MEAS * pp.POOL_CALIB_BEYOND_FRAC * float(BOOT_B_W) * MIB)
    assert z["ratio"] == expected                                     # ~0.383 x rows (+ the OOM-direction surcharge)
    assert z["floor"] == 0                                            # the fresh-width floor stands aside for the measurement
    assert z["ratio"] < _floor_price(BOOT_B_W)                        # clearly under the floor -- the room stays for the experts


def test_measurement_narrower_than_the_evidence_bar_keeps_the_floor(env):
    """Case (3): measured rows=6000 for W=14784 -- below CALIB_KEEP_FRAC x W: another width's evidence, the floor keeps pricing."""
    pp._RATIO.append(0.5)
    pp._WIDEN.append(4320.0 / 6000.0)
    pp._WIDEN_PTS.append((6000, 4320.0, 1))
    pp._WIDEN_WIDE.append((6000, 4320.0, 1))
    z = pp.price_parts(BOOT_B_W)
    assert z["ratio"] == int(0.9 * BOOT_B_W * MIB)                    # the floor, exactly as before
    assert pp.calibrated_row_mib(BOOT_B_W) is None


def test_switch_off_prices_the_old_numbers(env):
    """Case (4): FLLIPER_FORMHP_POOL_CALIBRATE=0 with the SAME measurement -- the old floor price returns."""
    env.setenv("FLLIPER_FORMHP_POOL_CALIBRATE", "0")
    pp._RATIO.append(0.5)
    _seed_measured()
    z = pp.price_parts(BOOT_B_W)
    assert z["ratio"] == int(0.9 * BOOT_B_W * MIB)                    # the old price, unchanged
    assert pp.calibrated_row_mib(BOOT_B_W) is not None                # the helper still reads; only the price ignores it


def test_after_the_measured_pass_the_next_width_reads_the_measurement(env):
    """Case (5): boot (A) -- first pass 10688 stays floor-priced WITHOUT a measurement (case 1), the NEXT 14208-row width is the
    measurement x rows (+ BEYOND_FRAC): RED without the calibration (floor ~12.8k instead of ~6.0k)."""
    pp._RATIO.append(0.5)
    _seed_measured()
    z = pp.price_parts(BOOT_A_W)
    expected = int(R_MEAS * pp.POOL_CALIB_BEYOND_FRAC * float(BOOT_A_W) * MIB)
    assert z["ratio"] == expected
    assert z["ratio"] < _floor_price(BOOT_A_W)
    # the widen floor (unchanged fallback) never lifts the measured price above itself at this width:
    assert z["need"] == max(z["pool"] + z["outside"], z["widen"])
    assert z["need"] <= expected + pp.fmt_fixed_bytes(BOOT_A_W) + pp.context_term_bytes(BOOT_A_W) \
        + pp.rot_term_bytes(BOOT_A_W) + z["outside"] + MIB


def test_measurement_of_another_prefill_form_does_not_speak(env):
    """hf7a (condition 3): the pool shape follows the prefill FORM (K ranges). A fresh-pool measurement made as K=1 does not
    price a pass planned as K=3 (no fall-back to all points: None -> the legacy floor stays); the measurement of K=3 does."""
    pp._RATIO.append(0.5)
    _seed_measured()                                                  # form K=1, rows 10688
    env.setattr(pp, "planned_form", lambda rows: (3, int(rows) // 3))
    assert pp.calibrated_row_mib(BOOT_B_W) is None
    assert pp.price_parts(BOOT_B_W)["ratio"] == int(0.9 * BOOT_B_W * MIB)   # the floor, exactly as before
    pp._WIDEN.append(R_MEAS)                                          # now one of the asked form (all three recorders, as the pass-end writes)
    pp._WIDEN_PTS.append((CAL_ROWS, float(CAL_PEAK), 3))
    pp._WIDEN_WIDE.append((CAL_ROWS, float(CAL_PEAK), 3))
    got = pp.calibrated_row_mib(BOOT_B_W)
    assert got is not None and abs(got - R_MEAS * pp.POOL_CALIB_BEYOND_FRAC * BOOT_B_W) < 1e-6 * BOOT_B_W
