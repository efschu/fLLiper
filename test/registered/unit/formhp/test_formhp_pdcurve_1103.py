# SPDX-License-Identifier: Apache-2.0
"""formhp-pdcurve-1103: the PDCONC decode deadline / efficiency width priced on the MEASURED pass curve (per width bucket, per prefix
depth) instead of the robust line a + b x rows; the short picks' fixed cost counts only for the picks that ride the width (reserve fit).

Boot 230au (boot_weg2_dkrnfnvfp4bbar1sw311030514_bae6650708_1103_051439.D.log):
* 'FORMHP-PDCONC-DEADLINE 1 seat(s) decode ... chunk <= 128 rows (deadline 1000 ms, deadline: a + reserved = 666 ms (+ reserved
  597 ms of short picks); serial line a=70 ms + b=1.9173 ms/row measured n=64 robust ...)' -- the 128-row pass ran 697.6 ms (PREFILLCLOCK),
  the line said 315 ms; 54 chunks <= 256 rows with >= 64k pending. FORMHP-SHORTFIRST refunded 13 -> 211.
* a 5054-row turn on a 519680-cell prefix beside one decoding seat: 'efficiency ... a=800 ms ... b=0.8361 -> chunk <= 896 rows',
  six passes of 832/896 rows (1666-2028 ms each) + six decode turns, ~255 rows/s.
The rounds below are FORMHP-PREFILLCLOCK rank=0 (tokens, wall_ms, attn_prefix, attn_stage card ms) of that boot, in time order.
CPU only; real formhp_pdconc functions."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import sys  # noqa: E402
import types as _t  # noqa: E402

import pytest  # noqa: E402

import flliper.srt as _srt  # noqa: E402
from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import feature_effect_lines as fel  # noqa: E402
from flliper.srt import formhp_pdconc as P  # noqa: E402
from flliper.srt import formhp_short_first as SF  # noqa: E402
from flliper.test.request_fields import req_with  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

#: (8192-row passes without a decode, then 512-1024-row passes beside it, 54k-200k cells)
W1 = (
    (8192, 1992.3, 54592, 99.6), (8192, 1980.9, 62784, 113.6), (8192, 2089.2, 70976, 124.9), (8092, 2184.9, 121180, 190.9),
    (1024, 1396.7, 79744, 39.0), (889, 1272.6, 121337, 99.6), (640, 1204.3, 81088, 38.9), (960, 1249.8, 82048, 39.5),
    (704, 1234.5, 82752, 40.2), (896, 1203.2, 83648, 40.0), (960, 1215.9, 84608, 41.3), (832, 1233.7, 85440, 42.1),
    (960, 1228.4, 86400, 41.9), (576, 1236.9, 86976, 41.7), (960, 1251.1, 87936, 42.3), (960, 1220.4, 88896, 42.5),
    (8192, 2126.9, 97088, 167.1), (8192, 2089.1, 105280, 177.3), (8192, 2246.8, 113472, 186.4), (8106, 2168.9, 122026, 206.8),
    (832, 1612.9, 122240, 62.6), (778, 1331.2, 122816, 115.9), (896, 1245.7, 123712, 58.9), (832, 1318.7, 124544, 59.4),
    (832, 1233.2, 125376, 59.6), (832, 1229.4, 126208, 60.0), (832, 1250.0, 127040, 60.5), (832, 1230.2, 127872, 60.8),
    (832, 1265.5, 128704, 61.4), (704, 1235.8, 129408, 61.5), (704, 1228.1, 130112, 61.9), (704, 1250.8, 130816, 62.5),
    (768, 1245.7, 131584, 62.7), (640, 1255.2, 132224, 63.3), (768, 1250.3, 132992, 63.6), (640, 1668.1, 133632, 63.8),
    (512, 751.6, 134144, 64.1), (576, 705.6, 134720, 64.0), (576, 722.8, 135296, 65.0), (512, 763.5, 135808, 65.3),
    (512, 786.2, 136320, 66.0), (512, 779.4, 136832, 65.3), (512, 716.7, 137344, 65.3), (576, 736.4, 137920, 67.2),
    (576, 711.2, 138496, 65.8), (576, 832.2, 139072, 66.1), (576, 921.7, 139648, 66.5), (576, 1120.0, 140224, 67.0),
    (576, 977.9, 140800, 67.1), (576, 903.3, 141376, 67.2), (576, 990.3, 141952, 67.5), (576, 1122.6, 142528, 68.1),
    (576, 1151.3, 143104, 68.9), (576, 1247.7, 143680, 68.9), (576, 1253.1, 144256, 68.7), (576, 1203.1, 144832, 69.7),
    (576, 1211.9, 145408, 69.1), (576, 1208.9, 145984, 69.4), (576, 1252.6, 146560, 69.8), (576, 1247.4, 147136, 70.0),
    (512, 742.1, 147648, 70.3), (576, 1162.1, 148224, 70.9), (512, 767.4, 148736, 70.6), (576, 1125.1, 149312, 70.9),
    (512, 751.3, 149824, 71.5), (576, 1080.9, 150400, 71.6), (512, 586.6, 150912, 71.6), (576, 561.5, 151488, 72.0),
    (576, 614.0, 152064, 72.9), (576, 578.4, 152640, 72.5), (576, 574.7, 153216, 73.0), (576, 612.7, 153792, 73.0),
    (576, 608.4, 154368, 73.2), (576, 680.9, 154944, 74.0), (576, 822.7, 155520, 74.0), (576, 817.3, 156096, 74.1),
    (576, 1401.8, 156672, 74.4), (512, 768.5, 157184, 74.9), (576, 860.4, 157760, 75.9), (576, 864.1, 158336, 75.1),
    (576, 949.6, 158912, 75.5), (448, 654.0, 159360, 76.9), (448, 659.0, 159808, 76.5), (640, 1073.3, 160448, 77.0),
    (576, 710.2, 161024, 76.8), (576, 718.0, 161600, 76.7), (640, 1059.1, 162240, 77.3), (640, 1110.6, 162880, 77.3),
    (640, 1104.5, 163520, 77.7), (640, 1129.2, 164160, 78.1), (640, 1101.9, 164800, 78.1), (640, 1214.2, 165440, 79.7),
    (576, 891.0, 166016, 79.7), (576, 1141.6, 166592, 79.0), (576, 1230.1, 167168, 79.5), (576, 1220.1, 167744, 79.9),
    (576, 1246.3, 168320, 80.3), (576, 1247.7, 168896, 82.0), (8192, 2365.0, 177088, 204.6), (7680, 2346.0, 184768, 215.3),
    (7680, 2349.9, 192448, 219.8), (7587, 2396.4, 199872, 252.6),
)
MID = (
    (576, 1485.3, 200448, 102.9), (576, 1214.6, 201024, 95.4), (576, 1257.4, 201600, 95.4), (576, 1284.7, 202176, 96.3),
    (64, 561.8, 202240, 96.0), (64, 511.2, 202304, 96.5), (64, 496.1, 202368, 96.0), (64, 1546.0, 202432, 96.4), (64, 506.0, 202496, 98.2),
    (64, 495.0, 202560, 96.6), (64, 440.6, 202624, 96.3), (64, 466.9, 202688, 96.3), (64, 459.8, 202752, 96.1), (64, 459.0, 202816, 96.1),
    (64, 482.9, 202880, 96.4), (64, 434.8, 202944, 96.2), (64, 466.5, 203008, 96.3), (64, 494.9, 203072, 97.7), (64, 464.9, 203136, 96.7),
    (64, 481.8, 203200, 97.1), (64, 512.8, 203264, 98.0), (64, 497.0, 203328, 97.8), (64, 488.6, 203392, 97.2), (64, 496.2, 203456, 96.5),
    (64, 490.2, 203520, 96.5), (64, 493.1, 203584, 96.5), (64, 495.3, 203648, 96.4), (64, 468.8, 203712, 96.9), (64, 522.2, 203776, 96.5),
    (64, 444.1, 203840, 96.5), (64, 485.3, 203904, 97.4), (64, 460.4, 203968, 96.5), (64, 471.9, 204032, 97.0), (64, 483.9, 204096, 96.7),
    (64, 479.6, 204160, 96.6), (64, 497.9, 204224, 96.6), (64, 527.7, 204288, 96.9), (64, 476.9, 204352, 97.0), (64, 459.3, 204416, 96.9),
    (64, 474.6, 204480, 97.7), (64, 505.2, 204544, 96.9), (64, 474.1, 204608, 97.0), (64, 510.4, 204672, 96.9), (64, 456.3, 204736, 96.8),
    (64, 483.4, 204800, 96.9), (8072, 3029.7, 212672, 260.8), (576, 1311.0, 213248, 106.0), (1425, 1566.4, 214528, 163.3),
    (832, 1449.7, 215360, 108.1), (704, 1218.2, 216064, 102.5), (704, 1242.4, 216768, 102.6), (768, 1323.7, 217536, 103.0),
    (704, 1290.4, 218240, 103.4), (704, 1287.0, 218944, 104.4), (704, 1304.4, 219648, 104.1), (704, 1301.2, 220352, 105.5),
    (704, 1328.6, 221056, 104.7), (640, 1273.4, 221696, 104.9), (640, 1276.4, 222336, 105.5), (704, 1300.0, 223040, 105.9),
    (630, 1375.9, 223488, 167.1), (704, 1353.3, 224192, 106.4), (704, 1335.9, 224896, 107.0), (320, 910.4, 225216, 107.3),
    (640, 1332.6, 225856, 107.7), (640, 1334.9, 226496, 108.4), (640, 1315.2, 227136, 108.3), (640, 1308.0, 227776, 107.9),
    (640, 1296.4, 228416, 108.0), (704, 1344.2, 229120, 108.6), (704, 1354.7, 229824, 108.7), (640, 1299.9, 230464, 109.1),
    (640, 1272.9, 231104, 109.2), (576, 1758.0, 231680, 109.8), (640, 1323.1, 232320, 110.7), (704, 1293.6, 233024, 110.4),
    (640, 1293.8, 233664, 110.6), (640, 1308.4, 234304, 111.5), (704, 1344.7, 235008, 111.3), (640, 1344.8, 235648, 111.9),
    (704, 1317.2, 236352, 111.8), (704, 1280.2, 237056, 113.8), (640, 1264.9, 237696, 113.2), (640, 1308.6, 238336, 113.0),
    (640, 1306.2, 238976, 113.2),
)
#: The 64 rounds before the decision (the 262k read ends, the 9039-row read starts)
R64 = (
    (640, 1289.7, 239616, 113.3), (640, 1338.6, 240256, 114.1), (640, 1297.1, 240896, 114.4), (576, 1278.2, 241472, 114.4),
    (576, 1284.3, 242048, 114.8), (448, 935.8, 242496, 115.0), (576, 1339.3, 243072, 117.7), (704, 1306.8, 243776, 116.3),
    (576, 1286.9, 244352, 116.0), (704, 1287.0, 245056, 116.1), (704, 1309.3, 245760, 116.2), (640, 1281.1, 246400, 116.5),
    (640, 1282.2, 247040, 119.4), (512, 779.0, 247552, 118.0), (640, 1286.1, 248192, 118.7), (640, 1327.4, 248832, 117.8),
    (576, 908.8, 249408, 118.2), (576, 1277.2, 249984, 118.5), (576, 1267.4, 250560, 118.8), (576, 1296.2, 251136, 119.1),
    (576, 1295.7, 251712, 120.7), (576, 1282.6, 252288, 119.5), (576, 1283.2, 252864, 119.6), (576, 1289.7, 253440, 120.0),
    (576, 1292.9, 254016, 120.4), (576, 1306.0, 254592, 121.2), (512, 875.6, 255104, 120.6), (320, 810.9, 255424, 121.1),
    (256, 743.6, 255680, 120.8), (256, 647.8, 255936, 120.9), (256, 662.9, 256192, 121.5), (256, 685.6, 256448, 124.8),
    (256, 718.4, 256704, 124.1), (256, 675.7, 256960, 121.4), (256, 670.1, 257216, 121.5), (256, 648.2, 257472, 121.7),
    (256, 682.7, 257728, 121.8), (256, 656.2, 257984, 122.9), (256, 698.8, 258240, 122.0), (256, 700.2, 258496, 122.4),
    (256, 614.1, 258752, 122.3), (256, 626.5, 259008, 122.4), (256, 666.8, 259264, 122.4), (256, 664.7, 259520, 122.8),
    (256, 656.4, 259776, 122.8), (256, 648.0, 260032, 122.8), (256, 700.8, 260288, 123.9), (256, 736.4, 260544, 123.7),
    (256, 689.8, 260800, 123.4), (256, 563.9, 261056, 123.3), (320, 714.0, 261376, 123.4), (192, 647.8, 261568, 123.8),
    (192, 591.6, 261760, 124.6), (192, 597.0, 261952, 125.0), (173, 743.1, 262125, 124.6), (377, 579.6, 0, 0.0), (448, 512.3, 512, 1.4),
    (448, 631.6, 960, 1.6), (448, 661.5, 1408, 1.5), (448, 527.5, 1856, 1.6), (448, 819.6, 2304, 2.1), (448, 826.3, 2752, 2.5),
    (448, 778.9, 3200, 2.8), (448, 765.4, 3648, 2.7),
)
#: The 524k read's last chunks before the decision
D0717 = (
    (7424, 2446.9, 236352, 231.9), (7424, 2460.6, 243776, 237.1), (7616, 2524.7, 251392, 249.2), (7616, 2479.9, 259008, 256.6),
    (7616, 2524.8, 266624, 252.9), (7616, 2534.8, 274240, 259.7), (7616, 2601.9, 281856, 265.6), (7616, 2624.2, 289472, 272.4),
    (7872, 2734.9, 297344, 279.4), (7872, 2757.6, 305216, 287.1), (7872, 2881.7, 313088, 295.2), (7872, 2808.3, 320960, 302.3),
    (7872, 2809.8, 328832, 309.8), (7872, 2877.9, 336704, 322.1), (8192, 2934.1, 344896, 325.0), (8192, 3125.6, 353088, 499.0),
    (8192, 3039.8, 361280, 341.0), (8192, 3033.9, 369472, 349.1), (8192, 3094.0, 377664, 357.1), (8192, 3192.9, 385856, 367.8),
    (7744, 3354.5, 393600, 576.6), (7744, 3176.7, 401344, 380.2), (7744, 3203.3, 409088, 386.0), (7744, 3210.5, 416832, 394.1),
    (7744, 3371.6, 424576, 400.7), (7744, 3365.8, 432320, 408.9), (7744, 3525.5, 440064, 417.2), (7104, 3371.9, 447168, 425.9),
    (7040, 3351.2, 454208, 430.4), (7040, 3363.4, 461248, 441.5), (7040, 3452.9, 468288, 443.2), (7040, 3506.5, 475328, 450.9),
    (7040, 3534.8, 482368, 458.1), (7040, 3597.6, 489408, 463.8), (5888, 3104.9, 495296, 467.9), (5888, 3100.5, 501184, 478.3),
    (5888, 3079.6, 507072, 481.3), (5888, 3093.2, 512960, 485.4), (5824, 3121.0, 518784, 489.3), (5785, 3212.8, 524569, 494.7),
)
#: decision: the robust line, the short pick's fixed cost, the prefix (attn_prefix of the 128-row pass 3776, its chunk start 3648)
A_0549, B_0549, RES_0549, DEPTH_0549 = 70.0, 1.9173, 597.0, 3648
#: the 9039-row read had 3776 rows done
REST_0549 = 9039 - 3776
#: decision: line a=800 b=0.8361, the 5054-row turn on 519680 cells; its 832/896-row passes ran 1666-2028 ms
A_0717, B_0717, DEPTH_0717, REST_0717 = 800.0, 0.8361, 519680, 5054
WALLS_0717_896 = (2028.4, 1681.2, 1666.3, 1700.5, 1708.8, 1691.0, 1728.6)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    P.reset_serial_rounds_for_tests()
    for k in ("FLLIPER_FORMHP_PDCONC_CURVE", "FLLIPER_FORMHP_PDCONC_RESERVE_FIT", "FLLIPER_FORMHP_PDCONC_TAIL"):
        monkeypatch.delenv(k, raising=False)
    yield
    P.reset_serial_rounds_for_tests()


def _feed(*rings):
    for ring in rings:
        for t, w, d, st in ring:
            P.note_curve_round(t, w, d, st)


def _rig(monkeypatch, line, depth, reserved=0.0, pick_rows=204, page=64):
    """pass_deadline_rows with one decoding seat, a serial pass, the given line and prefix; one planned short pick of ``pick_rows`` rows
    with ``reserved`` ms fixed, which rides only a width whose short share (rows_frac 0.5) holds its rows + one page."""
    monkeypatch.setattr(P, "deadline_on", lambda: True)
    monkeypatch.setattr(P, "decode_seats", lambda rb: 1)
    monkeypatch.setattr(P, "side_takes_chunk", lambda sched, rest: False)
    monkeypatch.setattr(P, "serial_line", lambda: (line[0], line[1], "measured n=64 robust"))
    monkeypatch.setattr(P, "_pass_depth", lambda sched: int(depth))
    held = -(-pick_rows // page) * page + page
    fake = _t.ModuleType("flliper.srt.formhp_short_first")
    fake.reserved_ms = lambda sched, cap, pg: float(reserved)
    fake.fitting_reserved_ms = lambda sched, width, pg: float(reserved) if int(int(width) * 0.5) >= held else 0.0
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_short_first", fake)
    monkeypatch.setattr(_srt, "formhp_short_first", fake, raising=False)


# ---------------------------------------------------------------------------------------------------------------- the defect, as logged
def test_230au_the_line_rule_gives_128_rows_and_misprices_them():
    """The old rule with the logged numbers: (1000 - 70 - 597) / 1.9173 = 173 -> 128 rows, 'predicted' 70 + 597 + 245 = 912 ms; the 128-row
    pass itself (no short rode it: 64-row share < 320 held rows) ran 697.6 ms against the line's 70 + 245 = 315 ms."""
    rows, why = P.deadline_rows(1000.0, A_0549, B_0549, 64, 16384, reserved_ms=RES_0549)
    assert rows == 128 and why.startswith("deadline")
    assert A_0549 + B_0549 * 128 < 0.5 * 697.6


# --------------------------------------------------------------------------------------------------------------------- RED before the fix
def test_230au_054940_one_decoding_seat_takes_the_rest_of_the_read(monkeypatch):
    """RED before (128 rows): on the measured curve the 128-row pass costs ~0.4-0.7 s, the whole 5263-row rest ~1.6 s -- the efficiency rule
    (1:1) takes the rest in one pass; the short pick rides that width, so its 597 ms count."""
    _feed(W1, MID, R64)
    _rig(monkeypatch, (A_0549, B_0549), DEPTH_0549, reserved=RES_0549)
    rows = P.pass_deadline_rows(object(), REST_0549, 16384, 64)
    assert rows is None or rows >= REST_0549, rows
    if rows is not None:
        assert P._PROMISE["src"] == "curve" and P._PROMISE["rule"] == "efficiency" and P._PROMISE["reserved"] == RES_0549


def test_230au_071747_the_turn_on_a_519k_prefix_runs_as_one_pass(monkeypatch):
    """RED before (896 rows x 6 passes + 6 turns): the curve at 519680 cells prices 896 rows ~1.6 s (measured 1666-2028 ms) and the
    whole 5054-row turn ~2.9 s -> one pass."""
    _feed(W1, MID, R64, D0717)
    _rig(monkeypatch, (A_0717, B_0717), DEPTH_0717)
    cv = P.pass_curve(DEPTH_0717)
    w896 = P.curve_cost(cv["points"], 896)
    meas = sorted(WALLS_0717_896)[len(WALLS_0717_896) // 2]
    assert abs(w896 / meas - 1.0) <= 0.15, (w896, meas)
    rows = P.pass_deadline_rows(object(), REST_0717, 16384, 64)
    assert rows is None or rows >= REST_0717, rows


@pytest.mark.caps_width_only
def test_reserve_fit_counts_only_picks_that_ride(monkeypatch):
    """RED before (128): with the line rule (curve off) the 597 ms of a 204-row pick narrow the width to 128 rows, whose 64-row short share
    refunds the pick -- the pass carried nothing for its reservation. Fit: 448 rows, reserved 0 (the pick does not fit 448 either)."""
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_CURVE", "0")
    _rig(monkeypatch, (A_0549, B_0549), DEPTH_0549, reserved=RES_0549)
    rows = P.pass_deadline_rows(object(), REST_0549, 16384, 64)
    assert rows == 448, rows
    assert P._PROMISE["reserved"] == 0.0


def test_fitting_reserved_ms_mirrors_before_chunk():
    sched = _t.SimpleNamespace()
    st = SF.state(sched)
    st.plan = {"f316c7e0": {"rows": 204.0, "pred": 3724.0, "fixed": 597.0, "q0": 0.0},
               "0135fed3": {"rows": 364.0, "pred": 6177.0, "fixed": 597.0, "q0": 0.0}}
    st.plan_why = ""
    assert SF.fitting_reserved_ms(sched, 128, 64) == 0.0          # 64-row share: no pick (230au 'reserved 1193' at 64 rows)
    assert SF.fitting_reserved_ms(sched, 640, 64) == 597.0        # 320-row share: the 204-row pick (320 held)
    assert SF.fitting_reserved_ms(sched, 2624, 64) == 1194.0      # Width 2624, held 768: both rode


# ------------------------------------------------------------------------------------------------------------------ the curve's own rules
def test_on_a_linear_pass_cost_the_curve_rule_is_the_line_rule():
    """Decision for decision: on rounds that lie on a + b x rows the curve gives the line rule's width (deadline and efficiency)."""
    for a, b in ((847.0, 0.2105), (200.0, 0.15)):
        P.reset_serial_rounds_for_tests()
        _feed([(r, a + b * r, 0, 0.0) for r in (512, 1024, 2048, 4096, 8192) for _ in range(3)])
        cv = P.pass_curve(0)
        rows, why, pred, _al, _bl = P.curve_rows(1000.0, cv, 64, 16384)
        rows_l, why_l = P.deadline_rows(1000.0, a, b, 64, 16384)
        assert abs(rows - rows_l) <= 64 and why.split(" ")[0] == why_l.split(" ")[0].rstrip(":"), (a, b, rows, rows_l, why[:40], why_l[:40])
        assert pred == pytest.approx(a + b * rows, rel=1e-6)


def test_the_depth_term_is_measured():
    """Staging 39-495 card ms at 54k-525k cells (~0.45-1 ms per 1k cells; the median of the rounds kept), the rest grows with the chunk
    (same-bucket pairs at different depths, e.g. 832 rows ~1230 ms at 125k vs 576-704 rows ~1290 ms at 240-250k)."""
    _feed(W1, MID, R64, D0717)
    s, q, src = P.depth_model()
    assert 0.0004 <= s <= 0.0011, (s, src)
    assert q > 0.0 and "rows-term measured" in src, (q, src)


def test_no_curve_without_measured_buckets():
    _feed([(576, 1290.0, 250000, 120.0)] * 8)
    assert P.pass_curve(250000) is None


@pytest.mark.caps_width_only
def test_switches_off_restore_the_logged_decision(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_CURVE", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_RESERVE_FIT", "0")
    _feed(W1, MID, R64)
    _rig(monkeypatch, (A_0549, B_0549), DEPTH_0549, reserved=RES_0549)
    assert P.pass_deadline_rows(object(), REST_0549, 16384, 64) == 128


def test_on_line_names_the_inputs():
    txt = P.curve_on_line()
    for k in ("curve=on", "reserve_fit=on", "deadline_ms=1000", "keep/bucket=8", "min_n=3", "depth term"):
        assert k in txt, (k, txt)


# ---------------------------------------------------------------------------------------------------------------------- FEATURE-EFFECT
def test_feature_effect_line_prefill_rate_against_decode_gap(monkeypatch):
    """As one window: 832-896-row passes (chunk_ms ~1790) + turns (~900 ms, ~31 decodes) -> ~310 rows/s. Paket 2b (review B5 / M4): the K2
    fields are the turn share (decode time / chunk time >= 0.5), the decode ROUNDS' p50 / p90 (~29 ms, each round hold to hold) and the seats' token rate;
    the pause behind the pass (1.8 s) is reported and is NO verdict input -- the verdict here is IMPL_GAP (rate below 0.5 x physics), never HARM from it."""
    fe.reset_for_tests()
    clock = [1000.0]
    monkeypatch.setattr(fe, "_clock", lambda: clock[0])
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "60")
    for rows, chunk_ms, turn_ms, dec in ((896, 1777, 896, 34), (832, 1790, 923, 29), (832, 1792, 928, 32), (832, 1825, 939, 31)):
        fel.pdconc_curve_decision("efficiency", True, 0.0)
        fel.pdconc_curve_turn(rows, chunk_ms, turn_ms, dec, 2500.0, reason="budget", rounds_ms=[turn_ms / dec] * dec, tokens_per_seat=float(dec))
        fel.pdconc_curve_pass(chunk_ms - 100.0, 1600.0)
    clock[0] += 61.0
    lines = [ln for ln in fe.tick() if "name=pdconc-curve" in ln]
    assert len(lines) == 1, lines
    ln = lines[0]
    for k in ("metric=prefill_rows_per_s_beside_decode", "turn_share_p50=", "share_miss=0/4", "decode_round_ms_p50=", "decode_round_ms_p90=",
              "seat_tok_s_mean=", "pause_ms_p50=", "pause_ms_max=", "decisions_curve=4", "verdict=IMPL_GAP"):
        assert k in ln, (k, ln)
    assert "decode_gap_ms" not in ln, ln   # the old pause-plus-rounds gap against the deadline is gone
    p90 = float(ln.split("decode_round_ms_p90=")[1].split(" ")[0])
    assert 25.0 <= p90 <= 35.0, ln


# ------------------------------------------------------------------------------------- behavioural RED (old code API only: 128 rows before)
def _idle_round(monkeypatch, rows, wall, depth, stage_ms):
    """One serial PREFILLCLOCK round through the public path (note_round_begin / note_prefill_round), plain class, with the staged prefix
    depth the kvstream take left for it (an attribute the old code never reads)."""
    from flliper.srt import formhp_kvstream as KV

    monkeypatch.setattr(P, "_swap_sig", lambda: (False, 5))
    monkeypatch.setattr(P, "_fill_sig", lambda: (False, 3))
    monkeypatch.setattr(P, "_room_sig", lambda: (False, (1, 1, 1)))
    last = getattr(KV, "ATT_LAST", None)
    if last is None:
        monkeypatch.setattr(KV, "ATT_LAST", {}, raising=False)
        last = KV.ATT_LAST
    last.clear()
    last.update(n_max=int(depth), stage_card_ms=float(stage_ms))
    P.note_round_begin()
    P.note_prefill_round(int(rows), float(wall))


def _sched_0549():
    cr = req_with(prefix_indices=[0] * DEPTH_0549, origin_input_ids=[0] * 9039, rid="2a0d2d8b")
    return _t.SimpleNamespace(running_batch=None, chunked_req=cr, waiting_queue=[])


def _rig_old_api(monkeypatch, reserved, pick_rows=204, page=64):
    """Only symbols the old formhp_pdconc has: the line, one decoding seat, a serial pass; the short-first module faked (the extra
    ``fitting_reserved_ms`` is ignored by the old code)."""
    monkeypatch.setattr(P, "deadline_on", lambda: True)
    monkeypatch.setattr(P, "decode_seats", lambda rb: 1)
    monkeypatch.setattr(P, "side_takes_chunk", lambda sched, rest: False)
    monkeypatch.setattr(P, "serial_line", lambda: (A_0549, B_0549, "measured n=64 robust"))
    held = -(-pick_rows // page) * page + page
    fake = _t.ModuleType("flliper.srt.formhp_short_first")
    fake.reserved_ms = lambda sched, cap, pg: float(reserved)
    fake.fitting_reserved_ms = lambda sched, width, pg: float(reserved) if int(int(width) * 0.5) >= held else 0.0
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_short_first", fake)
    monkeypatch.setattr(_srt, "formhp_short_first", fake, raising=False)


def test_red_230au_054940_the_logged_decision_is_no_longer_128_rows(monkeypatch):
    """BEHAVIOURAL RED: the old code returns 128 (the logged 'chunk <= 128 rows'); with the measured curve the rest of the read (5263 rows)
    runs as one pass (None = the memory width, or a width >= the rest)."""
    for t, w, d, st in W1 + MID + R64:
        _idle_round(monkeypatch, t, w, d, st)
    _rig_old_api(monkeypatch, RES_0549)
    rows = P.pass_deadline_rows(_sched_0549(), REST_0549, 16384, 64)
    assert rows != 128, "the old rule: the logged 128-row chunk"
    assert rows is None or rows >= REST_0549, rows


def test_red_230au_054940_the_phantom_reservation_no_longer_narrows(monkeypatch):
    """BEHAVIOURAL RED (curve off, reserve fit on): the old code returns 128 for a reservation whose pick cannot ride 128 rows; the fit
    gives the line's own width for no riding pick, 448 rows."""
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_CURVE", "0")
    _rig_old_api(monkeypatch, RES_0549)
    rows = P.pass_deadline_rows(_sched_0549(), REST_0549, 16384, 64)
    if P.deadline_caps_width():
        assert rows == 448, rows
    else:   # p2wide-1103 default: no width cap at all, so nothing can narrow the pass to the phantom reservation's 128 rows
        assert rows is None or rows >= REST_0549, rows
