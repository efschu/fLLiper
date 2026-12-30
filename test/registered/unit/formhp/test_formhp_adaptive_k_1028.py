# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ADAPTIVE-K controller (CPU only): Basalt's choose/expected/observe semantics, the batch allocation against brute
force, the online span fit, and the probe / full-width schedule."""

import itertools
import random

from flliper.srt.speculative import formhp_adaptive_k as ak


def test_expected_matches_basalt_formula():
    p = [0.9, 0.8, 0.5, 0.4, 0.3, 0.2, 0.1]
    # Basalt Controller::expected: e = 1 + sum_i prod_{j<=i} p_j over k = width-1 drafts
    assert ak.expected_tokens(p, 1) == 1.0
    assert abs(ak.expected_tokens(p, 2) - 1.9) < 1e-12
    assert abs(ak.expected_tokens(p, 3) - (1.9 + 0.72)) < 1e-12
    run, e = 1.0, 1.0
    for x in p:
        run *= x
        e += run
    assert abs(ak.expected_tokens(p, 8) - e) < 1e-12


def test_observe_matches_basalt():
    m = ak.PositionAccept(7, prior=0.5, ema=0.1)
    m.observe(width=4, correct=1)  # 3 drafts verified, first accepted, second rejected, third unseen
    assert abs(m.p[0] - 0.55) < 1e-12 and abs(m.p[1] - 0.45) < 1e-12 and m.p[2] == 0.5
    m2 = ak.PositionAccept(7, prior=0.5, ema=0.1)
    m2.p[3] = 0.2
    m2.observe(width=3, correct=2)  # all verified accepted: tail pulled toward p[1]
    assert abs(m2.p[0] - 0.55) < 1e-12 and abs(m2.p[1] - 0.55) < 1e-12
    assert abs(m2.p[3] - (0.2 + 0.1 * (0.55 - 0.2))) < 1e-12
    m3 = ak.PositionAccept(7, prior=0.5, ema=0.1)
    m3.observe(width=1, correct=5)  # nothing verified: nothing learned
    assert m3.p == [0.5] * 7


def _brute(seat_p, block, cost):
    best = None
    for ws in itertools.product(range(1, block + 1), repeat=len(seat_p)):
        e = sum(ak.expected_tokens(p, w) for p, w in zip(seat_p, ws))
        r = e / cost(sum(ws))
        if best is None or r > best[0] + 1e-12:
            best = (r, ws)
    return best


def test_allocate_is_the_brute_force_optimum():
    rng = random.Random(7)
    for _ in range(60):
        bs = rng.randint(1, 3)
        seat_p = [[rng.uniform(0.2, 0.98) for _ in range(7)] for _ in range(bs)]
        a, b, fixed = rng.uniform(5, 20), rng.uniform(0, 60), rng.uniform(0, 10)
        cost = lambda n: fixed + a + b * ak.distinct_fraction(n, 10 / 512)  # noqa: E731
        widths, e, rate = ak.allocate(seat_p, 8, cost, min_gain=0.0)
        r_best, _ = _brute(seat_p, 8, cost)
        assert abs(rate - r_best) <= 1e-9 * r_best, (widths, rate, r_best)
        assert abs(e - sum(ak.expected_tokens(p, w) for p, w in zip(seat_p, widths))) < 1e-9


def test_allocate_flat_cost_keeps_full_width():
    seat_p = [[0.6] * 7] * 6
    widths, _, _ = ak.allocate(seat_p, 8, lambda n: 30.0)
    assert widths == [8] * 6
    widths, _, _ = ak.allocate(seat_p, 8, lambda n: None)
    assert widths == [8] * 6


def test_allocate_min_gain_keeps_incumbent():
    seat_p = [[0.6] * 7] * 6
    cost = lambda n: 30.0 + 0.01 * n  # noqa: E731 -- a tiny slope: narrowing gains < 3 %
    widths, _, _ = ak.allocate(seat_p, 8, cost, min_gain=0.03)
    assert widths == [8] * 6


def test_span_fit_recovers_line():
    f = ak.SpanFit(10 / 512, forget=1.0)
    for n in (48, 18, 48, 12, 30, 48, 18):
        f.observe(n, 12.0 + 40.0 * ak.distinct_fraction(n, 10 / 512))
    a, b = f.coef()
    assert abs(a - 12.0) < 1e-6 and abs(b - 40.0) < 1e-6
    g = ak.SpanFit(10 / 512)
    for _ in range(10):
        g.observe(48, 39.0)
    assert g.coef() is None  # one N only: not identifiable -> the controller does not narrow on an assumption


def _draw(rng, width, p=0.6):
    c = 0
    while c < width - 1 and rng.random() < p:
        c += 1
    return c


def test_controller_probes_then_narrows_on_measured_slope():
    rng = random.Random(3)
    c = ak.AdaptiveK(8, 10, 512)
    keys = list(range(6))
    q = 10 / 512
    seen = set()
    for _ in range(300):
        ws = c.choose(keys)
        n = sum(ws)
        seen.add(n)
        span = 12.0 + 45.0 * ak.distinct_fraction(n, q)
        c.observe_span(6, n, span)
        c.observe_period(6, n, span + 1.5)
        c.observe_result([_draw(rng, w) for w in ws])  # true per-position acceptance 0.6
    assert 48 in seen and 18 in seen  # both ends measured
    ws = c.choose(keys)
    while c.round % ak.FULL_EVERY == 0 or c.round % ak.PROBE_EVERY == 0:
        c.observe_result([0] * 6)
        ws = c.choose(keys)
    # p = 0.6, span 12 + 45 U(N): full 6 x 2.42 tokens / 41.0 ms < 6 x 1.96 / 26.9 ms at width 3 -> narrower
    assert sum(ws) < 48, ws
    assert all(1 <= w <= 8 for w in ws)
    line = c.format_line()
    assert line.startswith("FORMHP-ADAPTIVE-K rank=0 on=1")


def test_controller_off_is_full_width_and_flat_cost_stays_full():
    c = ak.AdaptiveK(8, 10, 512, enabled=False)
    assert c.choose([1, 2, 3]) == [8, 8, 8]
    d = ak.AdaptiveK(8, 10, 512)
    for _ in range(100):
        ws = d.choose([1])
        d.observe_span(1, sum(ws), 14.9 - (8 - ws[0]) * 0.3)  # bs1 host-bound: the verify shrinks a little with the rows ...
        d.observe_period(1, sum(ws), 18.1)  # ... the window period does not (host-bound)
        d.observe_result([min(ws[0] - 1, 2)])
    for _ in range(5):
        ws = d.choose([1])
        d.observe_result([0])
        if d.round % ak.PROBE_EVERY and d.round % ak.FULL_EVERY:
            assert ws == [8]


def test_misaligned_result_drops_queue():
    c = ak.AdaptiveK(8, 10, 512)
    c.choose([1, 2])
    c.observe_result([1, 1, 1])
    assert not c.pending and c._st["misaligned"] == 1
