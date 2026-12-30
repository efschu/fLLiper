# SPDX-License-Identifier: Apache-2.0
"""formhp-k5-line-1102 (strand 5, -> (a)): the time model of the PDCONC decode deadline
(serial alternation, SIDE=0, Basalt b9f9b125).

Boot 145213 (26a8d41081, SIDE=0): every FORMHP-PDCONC-DEADLINE line in 80 minutes read "serial line a=290 ms + b=0.3669 ms/row seed a +
measured b (serial rounds n=1, no line yet) -> chunk <= 1920 rows; rounds kept out of the line {'fill':127,'swap':449,'layerpf':26,
'graph':204}" -- of its 993 deadline-bound passes not one was a plain serial round, so the line never left the seed. The 1920-row chunks then
ran 1.2-1.3 s with a ~69 % fixed share (real a ~0.85 s) at ~1300 tok/s, and the decode turns between them delivered 9-60 tok/s.

(1) swap / fill rounds -- the normal serial pass under expert streaming -- feed the robust line; graph / layerpf / room stay out, each named.
(2) once measured, never the seed again: a ring without width spread keeps the measured slope and re-reads the intercept.
(3) the width rule is named per pass (deadline / efficiency) with a, b, n; the efficiency width is where the decode's stall over its
    minimum a and the prefill's rate loss are equal (W = 2a): a=847 ms, b=0.2105 ms/row -> ~4000 rows, ~1.7 s, not 1920 rows at 69 % fixed.
CPU only; real formhp_pdconc functions; the round classification is the review-27c latch, driven by the swap / fill signatures."""

from __future__ import annotations

import logging

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

from flliper.srt import formhp_chunk_fit as F  # noqa: E402
from flliper.srt import formhp_pdconc as P  # noqa: E402

#: real deadline-bound serial passes of boot 145213 (FORMHP-PDCONC-DEADLINE pass rows= wall_ms= excluded_from_line=), every 17th of the
#: 829 swap / fill passes, in time order
BOOT_145213_PASSES = (
    (1920, 1605.0, "fill"), (1920, 1451.0, "swap"), (395, 1935.0, "swap"), (1792, 1227.0, "swap"), (1264, 1525.0, "swap"),
    (632, 846.0, "swap"), (600, 944.0, "swap"), (1664, 1188.0, "swap"), (704, 1070.0, "fill"), (459, 773.0, "swap"), (271, 716.0, "swap"),
    (692, 1031.0, "swap"), (271, 587.0, "swap"), (1856, 1386.0, "swap"), (1856, 1336.0, "swap"), (988, 1593.0, "fill"),
    (715, 1041.0, "swap"), (724, 1376.0, "swap"), (351, 1074.0, "swap"), (1280, 1168.0, "fill"), (1856, 1179.0, "swap"),
    (534, 962.0, "swap"), (871, 1336.0, "fill"), (362, 653.0, "swap"), (1920, 1189.0, "swap"), (1920, 1145.0, "fill"),
    (1920, 1201.0, "swap"), (1920, 1255.0, "swap"), (1920, 1342.0, "swap"), (1920, 1263.0, "swap"), (1920, 1318.0, "fill"),
    (1856, 1310.0, "fill"), (376, 831.0, "swap"), (1920, 1109.0, "swap"), (1920, 1105.0, "fill"), (1920, 1119.0, "swap"),
    (1920, 1138.0, "fill"), (1920, 1206.0, "swap"), (1920, 1227.0, "swap"), (1792, 1420.0, "swap"), (1920, 1217.0, "swap"),
    (1920, 1245.0, "swap"), (1920, 1266.0, "swap"), (1814, 1511.0, "swap"), (1920, 1182.0, "swap"), (1920, 1225.0, "swap"),
    (1920, 1111.0, "fill"), (1152, 1077.0, "fill"), (1920, 1205.0, "swap"),
)
#: the same boot's unbound serial chunks (no decoding seat; FORMHP-PREFILLCLOCK rank=0 tokens >= 12000), first ten
BOOT_145213_WIDE = ((15104, 4601.0), (15040, 4272.0), (15040, 3931.0), (15040, 3916.0), (16368, 4181.0), (16384, 2931.0),
                    (16384, 2811.0), (16384, 2934.0), (16384, 3045.0), (16384, 3018.0))
IDLE = ((False, 5), (False, 3), (False, (1, 1, 1)))


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    P.reset_serial_rounds_for_tests()
    monkeypatch.delenv("FLLIPER_FORMHP_PDCONC_LINE_ACTIVE", raising=False)
    yield
    P.reset_serial_rounds_for_tests()


class _Sig:
    def __init__(self, v):
        self.v = v

    def __call__(self):
        return self.v


def _round(monkeypatch, rows, wall, cls=""):
    """One PREFILLCLOCK round through the review-27c latch: a swap job / an expert fill active at its start when ``cls`` says so."""
    sw = _Sig((cls == "swap", 5))
    fi = _Sig((cls == "fill", 3))
    ro = _Sig((cls == "room", (1, 1, 1)))
    monkeypatch.setattr(P, "_swap_sig", sw)
    monkeypatch.setattr(P, "_fill_sig", fi)
    monkeypatch.setattr(P, "_room_sig", ro)
    P.note_round_begin()
    sw.v, fi.v, ro.v = IDLE
    P.note_prefill_round(rows, wall)


def _feed_boot(monkeypatch, passes=BOOT_145213_PASSES, wide=BOOT_145213_WIDE):
    for rows, wall in wide[:4]:
        _round(monkeypatch, rows, wall, "swap")
    for rows, wall, cls in passes:
        _round(monkeypatch, rows, wall, cls)


def test_swap_and_fill_rounds_give_a_measured_line(monkeypatch):
    """RED before: every boot-145213 pass was excluded -> the seed (a=290). Now the line is measured after a few chunks."""
    for i, (rows, wall, cls) in enumerate(BOOT_145213_PASSES[:12]):
        _round(monkeypatch, rows, wall, cls)
    a, b, src = P.serial_line()
    assert src.startswith("measured"), (a, b, src)
    assert P._SERIAL_SKIPS == {} and sum(P._SERIAL_IN_LINE.values()) == 12


def test_the_boot_line_and_the_width_it_gives(monkeypatch):
    """With the boot's rounds: a ~0.85 s, b ~0.21 ms/row (the whole boot: a=847, b=0.2105) -> the EFFICIENCY rule, ~a/b rows, a chunk
    of ~2a; before: the seed put 1920 rows (1.2-1.3 s real, 69 % fixed)."""
    _feed_boot(monkeypatch)
    a, b, src = P.serial_line()
    assert src.startswith("measured") and 700.0 <= a <= 1000.0 and 0.15 <= b <= 0.30, (a, b, src)
    rows, why = P.deadline_rows(1000.0, a, b, 64, 16384)
    assert why.startswith("efficiency"), why
    assert abs(rows - a / b) <= 64 and rows >= 3000, (rows, a, b)
    assert a / (a + b * rows) == pytest.approx(0.5, abs=0.02)  # the fixed part is half the predicted chunk wall


def test_graph_layerpf_and_room_rounds_stay_out(monkeypatch):
    from flliper.srt import formhp_layerpf as LP
    from flliper.srt import formhp_pfgraph as PG

    _round(monkeypatch, 4096, 1700.0, "room")
    monkeypatch.setattr(PG, "active", lambda: True)
    _round(monkeypatch, 183, 591.0)
    monkeypatch.setattr(PG, "active", lambda: False)
    monkeypatch.setattr(LP, "last_pass", lambda: {"rows": 9024, "k": 3, "rmax": 3008, "id": 7})
    _round(monkeypatch, 9024, 5000.0)
    assert P.serial_rounds() == [] and P._SERIAL_SKIPS == {"room": 1, "graph": 1, "layerpf": 1}


def test_once_measured_never_the_seed_again(monkeypatch):
    """RED before: 145213 at 75 % of the boot -- 64 rounds all at the 1920-row deadline width: no spread, robust_line None. The measured
    slope is kept and the intercept follows the current rounds; the seed never comes back."""
    _feed_boot(monkeypatch)
    a0, b0, _ = P.serial_line()
    for k in range(P.SERIAL_ROUNDS_KEEP):
        _round(monkeypatch, 1920, 1250.0 + (k % 5) * 10.0, "swap")  # a slower host: same width, walls ~1270
    assert P.robust_line(P.serial_rounds()) is None
    a, b, src = P.serial_line()
    assert "seed" not in src and "kept b" in src, src
    assert b == pytest.approx(b0) and a == pytest.approx(1270.0 - b0 * 1920, abs=15.0), (a, b, a0, b0)


@pytest.mark.caps_width_only
def test_each_pass_names_its_rule_and_line(monkeypatch, caplog):
    """Per pass: rule (deadline / efficiency), a, b, n, source and the round's class."""
    # formhp-pdcurve-1103: this test pins the LINE rule (the measured pass curve and the reserve fit have their own tests,
    # test_formhp_pdcurve_1103.py) -- both switched off here
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_CURVE", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_RESERVE_FIT", "0")
    _feed_boot(monkeypatch)
    a, b, src = P.serial_line()
    rows, why = P.deadline_rows(1000.0, a, b, 64, 16384)
    monkeypatch.setattr(P, "deadline_on", lambda: True)
    monkeypatch.setattr(P, "decode_seats", lambda rb: 2)
    monkeypatch.setattr(P, "side_takes_chunk", lambda sched, rest: False)
    with caplog.at_level(logging.INFO):
        assert P.pass_deadline_rows(object(), 100000, 16384, 64) == rows  # the real decision sets the promise
        _round(monkeypatch, rows, a + b * rows + 40.0, "swap")
    msgs = [r.getMessage() for r in caplog.records]
    line = [m for m in msgs if "-DEADLINE pass" in m][-1]
    for part in ("rule=efficiency weight=equal(decode:prefill 1:1)", f"a={a:.0f}", f"b={b:.4f}", "n=", "src=measured",
                 "class=swap (in the line)"):
        assert part in line, (part, line)
    decision = [m for m in msgs if "seat(s) decode" in m][-1]
    assert "efficiency weight=equal(decode:prefill 1:1)" in decision, decision  # review 52: the policy named beside D and decode_share


def test_the_deadline_rule_still_decides_on_a_fast_line():
    """a <= deadline / 2: the deadline width as before (the two rules meet at a = deadline / 2: continuous)."""
    rows, why = P.deadline_rows(1000.0, 300.0, 0.2, 64, 16384)
    assert why == "deadline" and rows == int(700.0 / 0.2) // 64 * 64
    r_lo, w_lo = P.deadline_rows(1000.0, 499.0, 0.2, 1, 16384)
    r_hi, w_hi = P.deadline_rows(1000.0, 501.0, 0.2, 1, 16384)
    assert w_lo == "deadline" and w_hi.startswith("efficiency") and abs(r_hi - r_lo) <= 20


def test_the_switch_restores_the_review27b_rule(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_LINE_ACTIVE", "0")
    _round(monkeypatch, 1920, 1250.0, "swap")
    _round(monkeypatch, 1920, 1250.0, "fill")
    assert P.serial_rounds() == [] and P._SERIAL_SKIPS == {"swap": 1, "fill": 1}


def test_the_decode_turn_keeps_its_share_of_the_wider_chunk():
    """Basalt prompt_read.cpp:187-192: the turn after a chunk is decode_share x its wall -- a wider chunk, a proportionally longer turn
    (rounds of the same length, the same decode share of the card)."""
    st = P.PdConcState() if hasattr(P, "PdConcState") else None
    if st is None:
        pytest.skip("no PdConcState")
    P._open_turn(st, 0.0, 1700.0, 2, "beside")
    assert st.turn_budget_s == pytest.approx(P.decode_share() * 1.7)


def test_the_robust_line_survives_the_slow_rounds_that_motivated_the_exclusion(monkeypatch):
    """review 27b's outliers (64 rows 4140.9 ms with a swap, 7552 rows 12.85 s with a fill) now enter the ring: the robust line keeps
    a and b within a few percent."""
    _feed_boot(monkeypatch)
    a0, b0, _ = P.serial_line()
    _round(monkeypatch, 64, 4140.9, "swap")
    _round(monkeypatch, 7552, 12850.0, "fill")
    a1, b1, _ = P.serial_line()
    assert abs(a1 - a0) <= 0.06 * a0 and abs(b1 - b0) <= 0.06 * b0, (a0, b0, a1, b1)


def test_review52_the_weighting_is_a_named_policy_and_1to1_keeps_the_width(monkeypatch):
    """Review 52: W = 2a follows from the EQUAL weighting of the two relative losses -- a policy, not a measurement. Named in the
    reason; at 1:1 the width is a / b exactly as before (no behaviour change); another weighting moves it by the general form."""
    rows, why = P.deadline_rows(1000.0, 847.0, 0.2105, 1, 16384)
    assert why.startswith("efficiency weight=equal(decode:prefill 1:1)") and rows == int(847.0 / 0.2105), (rows, why)
    monkeypatch.setattr(P, "EFFICIENCY_WEIGHT", (1.0, 2.0))  # a prefill-heavier policy: W = a (1 + 2) -> rows = 2a / b
    rows2, why2 = P.deadline_rows(1000.0, 847.0, 0.2105, 1, 16384)
    assert "set(decode:prefill 1:2)" in why2 and rows2 == int(2 * 847.0 / 0.2105), (rows2, why2)


@pytest.mark.caps_width_only
def test_review52_the_short_picks_fixed_cost_is_part_of_the_pass(monkeypatch, caplog):
    """Strand 6 (e) interface (pull, its hunk /tmp/k6_k5_reserved_ms_hunk.diff): pass_deadline_rows asks formhp_short_first.reserved_ms
    (sched, cap, page) -- the short picks' summed fixed cost -- only when the deadline applies; the deadline then prices
    a + reserved + b x rows (named reserved_ms in the decision and pass lines). Missing / raising module: 0 (import guard)."""
    # formhp-pdcurve-1103: this test pins the LINE rule (the measured pass curve and the reserve fit have their own tests,
    # test_formhp_pdcurve_1103.py) -- both switched off here
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_CURVE", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_RESERVE_FIT", "0")
    import sys
    import types as _t

    for rows, wall in ((64, 337.0), (64, 330.0), (2048, 714.0), (4096, 1103.0), (6592, 1577.0), (9024, 2040.0), (9024, 2038.0),
                       (4096, 1100.0)):
        _round(monkeypatch, rows, wall)  # a fast line: a ~325 ms, b ~0.19 -> the deadline rule decides
    a, b, _src = P.serial_line()
    monkeypatch.setattr(P, "deadline_on", lambda: True)
    monkeypatch.setattr(P, "decode_seats", lambda rb: 3)
    monkeypatch.setattr(P, "side_takes_chunk", lambda sched, rest: False)
    import flliper.srt as _srt

    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_short_first", None)  # the module missing: the import raises
    monkeypatch.delattr(_srt, "formhp_short_first", raising=False)
    plain = P.pass_deadline_rows(object(), 100000, 16384, 64)  # import guard: 0 reserved
    assert plain == P.deadline_rows(1000.0, a, b, 64, 16384)[0]
    asked = []
    fake = _t.ModuleType("flliper.srt.formhp_short_first")
    fake.reserved_ms = lambda sched, cap, page: (asked.append((cap, page)), 100.0)[1]
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_short_first", fake)
    monkeypatch.setattr(_srt, "formhp_short_first", fake, raising=False)
    with caplog.at_level(logging.INFO):
        held = P.pass_deadline_rows(object(), 100000, 16384, 64)
        _round(monkeypatch, held, a + 100.0 + b * held, "swap")
    assert asked == [(16384, 64)]
    assert held == P.deadline_rows(1000.0, a, b, 64, 16384, reserved_ms=100.0)[0] < plain, (held, plain)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("reserved 100 ms by short_first" in m for m in msgs)
    assert any("-DEADLINE pass" in m and "reserved_ms=100" in m for m in msgs)
    monkeypatch.setattr(P, "decode_seats", lambda rb: 0)
    assert P.pass_deadline_rows(object(), 100000, 16384, 64) is None and asked == [(16384, 64)]  # not asked when the deadline does not apply
    monkeypatch.setattr(P, "decode_seats", lambda rb: 3)
    fake.reserved_ms = lambda sched, cap, page: 1 / 0
    assert P.pass_deadline_rows(object(), 100000, 16384, 64) == plain  # a raising module: 0


@pytest.mark.caps_width_only
def test_review52b_in_the_efficiency_case_the_short_picks_add_their_cost_once(monkeypatch):
    """Review 52b: R (the short picks' fixed cost) belongs to the shorts. In the efficiency case the long chunk keeps its own balance
    width (rows independent of R) and the pass wall adds R once: predicted and bound grow by exactly R -- not W = 2 (a + R)."""
    # formhp-pdcurve-1103: this test pins the LINE rule (the measured pass curve and the reserve fit have their own tests,
    # test_formhp_pdcurve_1103.py) -- both switched off here
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_CURVE", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_RESERVE_FIT", "0")
    import sys
    import types as _t
    import flliper.srt as _srt

    _feed_boot(monkeypatch)
    a, b, _src = P.serial_line()
    r0, w0 = P.deadline_rows(1000.0, a, b, 64, 16384)
    r1, w1 = P.deadline_rows(1000.0, a, b, 64, 16384, reserved_ms=200.0)
    assert w0.startswith("efficiency") and w1.startswith("efficiency") and r1 == r0, (r0, r1)
    monkeypatch.setattr(P, "deadline_on", lambda: True)
    monkeypatch.setattr(P, "decode_seats", lambda rb: 2)
    monkeypatch.setattr(P, "side_takes_chunk", lambda sched, rest: False)
    fake = _t.ModuleType("flliper.srt.formhp_short_first")
    fake.reserved_ms = lambda sched, cap, page: 0.0
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_short_first", fake)
    monkeypatch.setattr(_srt, "formhp_short_first", fake, raising=False)
    assert P.pass_deadline_rows(object(), 100000, 16384, 64) == r0
    pred0, bound0 = P._PROMISE["pred"], P._PROMISE["bound"]
    fake.reserved_ms = lambda sched, cap, page: 200.0
    assert P.pass_deadline_rows(object(), 100000, 16384, 64) == r0  # the long chunk's width does not move with R
    assert P._PROMISE["pred"] == pytest.approx(pred0 + 200.0) and P._PROMISE["bound"] == pytest.approx(bound0 + 200.0)
    assert P._PROMISE["bound"] == pytest.approx(2.0 * a + 200.0)  # W = 2a + R at 1:1
