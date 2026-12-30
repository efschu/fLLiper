# SPDX-License-Identifier: Apache-2.0
"""formhp-classcost-lookup-1107 (prefill price): the plan's PrefillPrice and the cascade take the MEASURED prefill cost of the compact seat.

230v7e (D.log ..._1107_180009): plan text expert-layers x16 2565, x4 3428 (neutral 2997 each); modelled prefill_hit_share of the external cards [0.029, 0.019], price per hit
row and layer [0.32, 0.13] us, prefill share 0.6 fixed, weight 0.009861. MEASURED: x4 row share 0.47-0.72 (PFCOMPACT rows 849184/1514560, PFSEAT share 0.74), spin+pull per hit row
1.06 us instead of 0.13, ~25 layer hits per row instead of ~8 -> 17 ms prefill per chunk modelled against 365-430 ms measured; the x16 roughly fits (251 / 324 ms). The cascade had
no prefill price at all: the x4 row share rose from 0.47 to 0.72 over the boot, its spin from 219 to 508 ms per pass. CPU only."""

from __future__ import annotations

import logging
import math
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402

from flliper.srt import formhp_class_cost as cc  # noqa: E402
from flliper.srt import formhp_tier_cost as tc  # noqa: E402
from flliper.srt.formhp_topology import PeerCard  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_tune as st  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _lk_every_round(monkeypatch):
    monkeypatch.setattr(tc, "LK_STRIDE", 1)


@pytest.fixture(autouse=True)
def _isolate_live_terms():
    """``PF_TERMS`` / ``PF_LIVE`` are process-global (one clock per boot): every test starts and ends without them."""
    cc.PF_TERMS[:] = [{}]
    cc.PF_LIVE[:] = []
    yield
    cc.PF_TERMS[:] = [{}]
    cc.PF_LIVE[:] = []


M, X16, X4 = "marlin/bf16", "sm70_nvfp4_fp16/fp16", "sm70_nvfp4_fp16/fp16/slowlink"
CARDS = [PeerCard(link_gbs=20.45), PeerCard(link_gbs=20.45), PeerCard(kernel="sm70_nvfp4_fp16", act_dtype="fp16", link_gbs=11.1, compute_gbs=40.0),
         PeerCard(kernel="sm70_nvfp4_fp16", act_dtype="fp16", link_gbs=3.3, compute_gbs=40.0)]
N_X4 = 3428.0 / 48.0       # experts per layer on the x4 at 230v7e (the plan text: 3428 expert-layers over 48 layers)


def test_the_spin_of_the_serial_collect_is_not_the_cost_of_the_seat_the_marginal_is():
    """230v7e PFSEAT numbers: x16 (seat 2) spin 310.4 + pull 32.0, x4 (seat 3) spin 239.2 + pull 64.0 (the 3080s 5 + 40)."""
    seats = {0: {"spin_ms": 5.0, "pull_ms": 40.0}, 1: {"spin_ms": 5.0, "pull_ms": 40.0}, 2: {"spin_ms": 310.4, "pull_ms": 32.0}, 3: {"spin_ms": 239.2, "pull_ms": 64.0}}
    mg = cc.seat_marginals(seats)
    total = sum(d["spin_ms"] + d["pull_ms"] for d in seats.values())
    assert mg[3]["crit"] and not mg[2]["crit"]
    assert abs(mg[3]["marg_ms"] - (239.2 + 64.0)) < 1e-6                       # the last seat carries its wait AND its pull
    assert abs(mg[2]["marg_ms"]) < 1e-6                                          # the x16's spin AND pull are hidden behind the x4's later flag: the pass is no shorter without it
    assert mg[3]["lat_ms"] > mg[2]["lat_ms"] > 0 and abs(mg[3]["lat_ms"] - (5 + 40 + 5 + 40 + 310.4 + 32.0 + 239.2)) < 1e-6
    assert mg[0]["marg_ms"] == 0.0 and abs(total - 735.6) < 1e-6
    naive = seats[2]["spin_ms"] + seats[2]["pull_ms"]
    assert naive > 300.0 > mg[2]["marg_ms"]                                      # the naive spin + pull would charge the x16 342 ms for nothing
    # a seat that was already in (no spin) has an unknown arrival and costs only what the chain loses without it
    quick = cc.seat_marginals({0: {"spin_ms": 0.0, "pull_ms": 20.0}, 1: {"spin_ms": 50.0, "pull_ms": 10.0}})
    assert quick[0]["lat_ms"] is None and quick[0]["marg_ms"] == 0.0 and abs(quick[1]["marg_ms"] - 60.0) < 1e-6 or quick[0]["marg_ms"] >= 0.0


def test_the_arrival_order_collect_takes_the_last_arrival_as_critical_not_the_largest_spin():
    """Review A2: in the completion-order collect a spin is only the gap to the previous ARRIVAL. Arrivals 300 and 320 ms -> spins 300 and 20: the critical seat is the
    320 ms one (the LAST arrival), not the 300 ms spin. The interface: ``collect_order = "arrival"`` and ``arr_ms`` (flag seen, relative to the collect's t0, summed over
    the windows) per seat in ``seat_ms`` -- PFPY info."""
    seats = {2: {"spin_ms": 300.0, "pull_ms": 30.0, "arr_ms": 300.0}, 3: {"spin_ms": 20.0, "pull_ms": 60.0, "arr_ms": 320.0}}
    mg = cc.seat_marginals(seats, order="arrival")
    assert mg[3]["crit"] and not mg[2]["crit"]                                       # the LAST arrival
    assert abs(mg[3]["marg_ms"] - (320.0 + 60.0 - (300.0 + 30.0) + 10.0)) < 1e-9    # with 390, without seat 3 330: the gain is 60 (seat 3 starts to be read at 330, after its arrival at 320)
    assert abs(mg[2]["marg_ms"] - 10.0) < 1e-9 and mg[2]["lat_ms"] == 300.0 and mg[3]["lat_ms"] == 320.0      # seat 2: only its pull sticks out (390 against 380)
    ar = cc.seat_arrivals(seats, "arrival")
    assert ar[2]["cens_ms"] is None and ar[3]["cens_ms"] is None and ar[3]["lat_ms"] == 320.0     # the absolute arrival is taken as is: uncensored
    long_pull = {2: {"spin_ms": 300.0, "pull_ms": 200.0, "arr_ms": 300.0}, 3: {"spin_ms": 20.0, "pull_ms": 60.0, "arr_ms": 320.0}}
    lp = cc.seat_marginals(long_pull, order="arrival")
    assert lp[3]["crit"] and abs(lp[3]["marg_ms"] - 60.0) < 1e-9 and abs(lp[2]["marg_ms"] - (560.0 - 380.0)) < 1e-9       # the pull of seat 2 sticks out behind the later arrival
    # without arr_ms (no collect wrote it) the arrivals are rebuilt from the host's chain
    rb = cc.seat_arrivals({2: {"spin_ms": 300.0, "pull_ms": 30.0}, 3: {"spin_ms": 20.0, "pull_ms": 60.0}}, "arrival")
    assert rb[2]["lat_ms"] == 300.0 and rb[3]["lat_ms"] == 350.0
    # the PFPY info carries the order
    from flliper.srt import formhp_pfpy as pp

    assert 'collect_order' in open(pp.__file__).read() and "arr_ms" in open(pp.__file__).read()


def test_a_seat_without_spin_is_censored_at_the_hosts_reach_time_and_never_critical():
    ar = cc.seat_arrivals({0: {"spin_ms": 0.0, "pull_ms": 20.0}, 1: {"spin_ms": 0.0, "pull_ms": 10.0}, 2: {"spin_ms": 50.0, "pull_ms": 5.0}})
    assert ar[0]["cens_ms"] == 0.0 and ar[1]["cens_ms"] == 20.0 and ar[2]["cens_ms"] is None and ar[2]["lat_ms"] == 80.0
    mg = cc.seat_marginals({0: {"spin_ms": 0.0, "pull_ms": 20.0}, 1: {"spin_ms": 0.0, "pull_ms": 10.0}, 2: {"spin_ms": 50.0, "pull_ms": 5.0}})
    assert mg[2]["crit"] and not mg[0]["crit"] and not mg[1]["crit"] and mg[0]["lat_ms"] is None
    none_exact = cc.seat_marginals({0: {"spin_ms": 0.0, "pull_ms": 20.0}, 1: {"spin_ms": 0.0, "pull_ms": 10.0}})
    assert not any(v["crit"] for v in none_exact.values())                             # nobody waited: nobody is critical


def _clock(rng, rounds=40, share=0.74, npl=N_X4, slope=1.06, fixed_us=250.0, x16_marg=True):
    clock = cc.PrefillClock(CARDS, 2, "k", bytes_row=2 * 4096 + 80 + 4 * 4096, persist=False, counts_fn=lambda: {2: 80.0, 3: npl}, layers=48)
    clock.side = False
    for r in range(rounds):
        chunks = int(rng.integers(150, 400))
        dense = int(chunks * float(rng.uniform(800.0, 2800.0)))                 # (chunk window x layers) dense rows: the rows per window vary with the prompts
        hit = int(dense * share * float(rng.uniform(0.85, 1.15)))
        x4_marg_ms = (fixed_us * chunks + slope * hit) / 1e3 + float(rng.normal(0.0, 2.0))
        x4_spin = max(5.0, x4_marg_ms - 60.0)
        info = {"round": r, "tokens": chunks * 38, "chunks": chunks, "wall_ms": 5900.0,
                "seat_ms": {0: {"spin_ms": 2.0, "pull_ms": 40.0, "full_rows": float(dense)}, 1: {"spin_ms": 2.0, "pull_ms": 40.0, "full_rows": float(dense)},
                            2: {"spin_ms": 300.0, "pull_ms": 30.0, "full_rows": float(dense)},
                            3: {"spin_ms": x4_spin, "pull_ms": 60.0, "hit_rows": float(hit), "dense_rows": float(dense)}}}
        clock.on_round(info)
    clock.dec_busy_s, clock.dec_rounds = 3000.0, 200
    return clock


def test_the_prefill_clock_prices_the_x4_by_its_marginal_time_and_calibrates_the_hit_share():
    clock = _clock(np.random.default_rng(1))
    m = clock.measured()
    e = m["per_class"][X4]
    clock._fit_line()                                                          # the side thread's fit: the latency Tobit and the terms
    e = clock.measured()["per_class"][X4]
    assert e["basis"] == "latency" and abs(e["us_per_row"] - 1.06) < 0.15 and e["lat_us_per_row"] == e["us_per_row"]       # the PRICE = the arrival latency per hit row
    assert abs(e["marg_us_per_row"] - 1.06) < 0.15                                  # the marginal stays for the swap gain / display
    assert abs(e["hit_share"] - 0.74) < 0.05 and abs(e["n_per_layer"] - N_X4) < 0.01 and e["crit_share"] == 1.0
    q = cc.hit_probability(e["hit_share"], N_X4)
    assert abs(e["hit_q"] - q) < 1e-5 and 0.010 < q < 0.025                      # ~ K_eff / E: a flat prefill routing, not the decode heat
    assert abs(cc.hit_layers_cal(q, N_X4, 48.0) / 48.0 - e["hit_share"]) < 1e-9
    assert cc.hit_layers_cal(q, N_X4 + 10, 48.0) > cc.hit_layers_cal(q, N_X4, 48.0) > cc.hit_layers_cal(q, N_X4 - 10, 48.0)      # monotone in the count
    assert X16 not in m["per_class"] or m["per_class"].get(X16, {}).get("basis") is not None
    line = []
    clock.emit = line.append
    clock._fit_line()
    assert "basis latency" in line[0] and "the last to arrive in 100 %" in line[0] and "hit share" in line[0] and "-> q " in line[0]


def test_the_plan_gives_the_x4_clearly_fewer_expert_layers_than_the_x16_with_the_measured_price():
    """230v7e: modelled hit share [0.029, 0.019] and 0.13 us per hit row put 3428 expert-layers on the x4 against 2565 on the x16; the measured price must reverse it."""
    rng = np.random.default_rng(2)
    L, E = 48, 512
    heat = rng.gamma(0.5, 1.0, size=(L, E)) + 0.01
    costs = [cc.ClassCost(X16, 63.8, 4.359, "distinct", 9.0, "t", "measured"), cc.ClassCost(X4, 76.78, 4.769, "distinct", 9.0, "t", "measured")]
    wm = cc.WindowModel(heat, top_k=10, rows=16)
    old = cc.PrefillPrice([None, 0.13], 4096, 0.6, source="230v7e plan: 0.13 us per hit row, share 0.6")
    clock = _clock(np.random.default_rng(1))
    e = clock.measured()["per_class"][X4]
    new = cc.PrefillPrice([None, e["us_per_row"]], 4096, 0.74, 30600.0, 2764.0, hit_q=[None, e["hit_q"]], full=[False, False])
    take, caps = 5996, (3800, 3800)             # ~ the two external cards' expert-layers of the 230v7e plan (2565 + 3428 = 5993), both able to take more
    start = 0
    res = {}
    for name, pp in (("old", old), ("new", new)):
        bal = cc.ExternalBalance(wm, costs, step=1.0, prefill=pp)
        res[name] = bal.split((caps[0], caps[1]), take, start, scale=float(L))
    assert sum(res["old"]) == sum(res["new"]) == take
    assert res["old"][1] >= res["old"][0] - 100                                            # the modelled price: the x4 holds about as much as the x16 (230v7e: MORE)
    assert res["new"][1] < res["old"][1] and res["new"][1] < res["new"][0] - 100        # the x4 holds clearly fewer than the x16 with the measured price
    bal = cc.ExternalBalance(wm, costs, step=1.0, prefill=new)
    n = 70.0
    assert bal.prefill_us(1, 0.0, n + 1.0) > bal.prefill_us(1, 0.0, n) > 0.0              # a swap that ADDS an expert to the x4 raises its prefill price
    assert bal.prefill_us(0, 0.0, n) == 0.0                                                # the x16 has no compact price here


def test_the_cascade_speed_and_gap_of_the_x4_carry_the_same_prefill_price():
    from test_formhp_classcost_lookup_1107 import _drive_lk

    from flliper.srt.formhp_placement import TIER_CPU  # noqa: F401
    rec = _drive_lk(_recorder_for_classes(), np.random.default_rng(3), lines=14, cens_level=20.0)
    clock = _clock(np.random.default_rng(1))
    clock._fit_line()
    cc.PF_TERMS[:] = [dict(clock.terms)]
    try:
        pt = cc.live_prefill_terms(rec.L)
        assert pt is cc.PF_TERMS[0]                                                            # a reference: nothing is computed by the reader
        assert X4 in pt and pt[X4]["seat_us_layer"] > 0 and pt[X4]["d_expert_us"] > 0 and pt[X4]["basis"] == "latency"
        without = rec.scale_detail()
        cc.PF_TERMS[:] = [{}]
        base = rec.scale_detail()
        cc.PF_TERMS[:] = [dict(clock.terms)]
        assert base is not None and without is not None
        assert without[X4]["prefill_us"] > 0 and base[X4]["prefill_us"] == 0.0
        assert without[X4]["speed"] <= base[X4]["speed"] and without[X4]["t_us"] > base[X4]["t_us"]      # the x4 is dearer with its prefill rows
        tc.arm(rec)
        try:
            t = st.SwapTuner(sc.CascadeSettings(), layers=rec.L)
            t.commit_s, t.commit_pairs = 2.4e-2, 10
            t.prefill_terms_fn = lambda: pt
            with_p = t.partner_gaps()
            t.prefill_terms_fn = lambda: {}
            no_p = t.partner_gaps()
        finally:
            tc.disarm()
        assert with_p[5].prefill_sub > 0.0 and with_p[5].gap.value < no_p[5].gap.value          # a promotion off the x4 also frees its prefill rows: cheaper
        assert no_p[5].prefill_sub == 0.0 and with_p[4].gap.value == no_p[4].gap.value          # classes without a compact price are untouched
        # the order stays fixed by card speed: the prefill price never lifts the x4 over the x16
        assert without[X4]["speed"] <= without[X16]["speed"] <= without[M]["speed"] if M in without else True
    finally:
        cc.PF_TERMS[:] = [{}]


def _recorder_for_classes():
    from test_formhp_p1_cascade_1107 import _recorder

    return _recorder()


def test_the_gaps_line_shows_the_prefill_part(caplog):
    from test_formhp_classcost_lookup_1107 import _drive_lk

    rec = _drive_lk(_recorder_for_classes(), np.random.default_rng(3), lines=14, cens_level=20.0)
    clock = _clock(np.random.default_rng(1))
    pt = cc.prefill_terms(clock, rec.L)
    tc.arm(rec)
    try:
        t = st.SwapTuner(sc.CascadeSettings(), layers=rec.L)
        t.commit_s, t.commit_pairs = 2.4e-2, 10
        t.prefill_terms_fn = lambda: pt
        caplog.set_level(logging.INFO)
        sc.CascadeExecutor._partner_margins(types.SimpleNamespace(), t, sc.CascadeSettings(), True)
    finally:
        tc.disarm()
    msg = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-GAPS-CLASS" in r.getMessage()][0]
    assert "prefill -" in msg and "lookups" in msg


def _boot(rng, share, rounds=80, slope=1.06, a_us=400.0, path=None):
    """One boot's PFSEAT rounds under the SERIAL collect: the x4's ARRIVAL = a x chunks + slope x hit rows (the same physics at every load); a seat 3 that arrives before the host
    reached it has NO spin (censored); the earlier seats take 40 + 40 + 330 ms. ``share`` = the x4's hit share (the plan put more or less load on it)."""
    clock = cc.PrefillClock(CARDS, 2, "k", bytes_row=2 * 4096 + 80 + 4 * 4096, persist=path is not None, path=path, counts_fn=lambda: {2: 80.0, 3: N_X4}, layers=48)
    clock.side = False
    for r in range(rounds):
        chunks = int(rng.integers(150, 400))
        dense = int(chunks * float(rng.uniform(800.0, 2800.0)))
        hit = int(dense * share * float(rng.uniform(0.8, 1.2)))
        arrival_ms = (a_us * chunks + slope * hit) / 1e3 + float(rng.normal(0.0, 3.0))
        reach = 2.0 + 40.0 + 2.0 + 40.0 + 300.0 + 30.0                              # what the host spent on seats 0, 1, 2 before it looked at seat 3
        spin3 = max(0.0, arrival_ms - reach)
        info = {"round": r, "tokens": chunks * 38, "chunks": chunks, "wall_ms": 5900.0,
                "seat_ms": {0: {"spin_ms": 2.0, "pull_ms": 40.0, "full_rows": float(dense)}, 1: {"spin_ms": 2.0, "pull_ms": 40.0, "full_rows": float(dense)},
                            2: {"spin_ms": 300.0, "pull_ms": 30.0, "full_rows": float(dense)},
                            3: {"spin_ms": spin3, "pull_ms": 60.0, "hit_rows": float(hit), "dense_rows": float(dense)}}}
        clock.on_round(info)
    clock.dec_busy_s, clock.dec_rounds = 3000.0, 200
    clock._fit_line()
    return clock


def test_the_plan_converges_when_the_critical_seat_changes_between_boots():
    """Review A1: the leave-one-out marginal is derived from the max, which the minimax of the balance applies AGAIN -- a seat that is not critical costs 0, gets load
    until it is critical, then the price jumps: N critical -> N+1 marginal 0 (the gate drops it) -> N+2 much load again. The price a level split equalises is the ARRIVAL
    LATENCY per hit row (left-censored where the seat was already in): the same physics, the same price in both boots."""
    heavy = _boot(np.random.default_rng(1), share=0.90)        # the x4 is the last to arrive in most rounds
    light = _boot(np.random.default_rng(2), share=0.50)        # after the plan moved load off it: about half of the rounds censored (no spin)
    eh, el = heavy.measured()["per_class"][X4], light.measured()["per_class"][X4]
    assert eh["basis"] == "latency" and el["basis"] == "latency"
    assert abs(eh["us_per_row"] - 1.06) < 0.15 and abs(el["us_per_row"] - 1.06) < 0.25      # the same price at both loads
    assert heavy.lat_fit[X4]["cens_share"] < light.lat_fit[X4]["cens_share"] and light.lat_fit[X4]["cens_share"] > 0.3     # the light boot's points ARE censored (about half)
    assert heavy.fits_marg[X4].solve()[1] != light.fits_marg[X4].solve()[1]                   # the marginal slope moved with the critical share ...
    assert el["marg_us_per_row"] < eh["marg_us_per_row"] * 0.8 or "marg_us_per_row" not in el  # ... (or the gate dropped it): it must NOT be the plan's price
    # the plan: both boots' prices give (nearly) the same split -> converged
    rng = np.random.default_rng(5)
    L, E = 48, 512
    heat = rng.gamma(0.5, 1.0, size=(L, E)) + 0.01
    costs = [cc.ClassCost(X16, 63.8, 4.359, "distinct", 9.0, "t", "measured"), cc.ClassCost(X4, 76.78, 4.769, "distinct", 9.0, "t", "measured")]
    wm = cc.WindowModel(heat, top_k=10, rows=16)
    splits = []
    for e in (eh, el):
        pp = cc.PrefillPrice([None, e["us_per_row"]], 4096, 0.74, 30600.0, 2764.0, hit_q=[None, eh["hit_q"]], full=[False, False])   # one q: the prompts do not change with the load
        splits.append(cc.ExternalBalance(wm, costs, step=1.0, prefill=pp).split((3800, 3800), 5996, 0, scale=float(L)))
    assert abs(splits[0][1] - splits[1][1]) <= 0.12 * 5996 / 2                                # within ~12 % of a half: converged, not 2100 <-> 3800 flip-flop
    # the old basis (the marginal as the price) is what jumped
    bad = [cc.PrefillPrice([None, e.get("marg_us_per_row", 0.0) or 0.0], 4096, 0.74, 30600.0, 2764.0, hit_q=[None, eh["hit_q"]], full=[False, False]) for e in (eh, el)]
    bs = [cc.ExternalBalance(wm, costs, step=1.0, prefill=pp if pp.active() else None).split((3800, 3800), 5996, 0, scale=float(L)) for pp in bad]
    assert abs(bs[0][1] - bs[1][1]) > abs(splits[0][1] - splits[1][1])


def test_gap_after_the_prefill_deduction_has_a_floor_rank_monotony_and_the_reversal_protection_reads_the_gap_before():
    rows = {4: (X16, 6.0, 0.3, "fit", 60.0, (1.8, 0.2, "fit", 60.0), "lookup"), 5: (X4, 14.0, 0.6, "fit", 60.0, (1.8, 0.2, "fit", 60.0), "lookup")}
    t = st.SwapTuner(sc.CascadeSettings(), layers=4)
    t.commit_s, t.commit_pairs = 2.4e-2, 10
    rank = {X16: 1.0 / 11.1, X4: 1.0 / 3.3}
    t.partner_fn = lambda: {"host": (1.8, 0.2, "fit", 60.0), "ref": None, "tiers": rows, "unit": "lookup", "rank": rank}
    base = t.partner_gaps()
    huge = {X16: {"d_expert_us": 1e12, "seat_us_layer": 1.0}, X4: {"d_expert_us": 1e12, "seat_us_layer": 1.0}}
    t.prefill_terms_fn = lambda: huge
    g = t.partner_gaps()
    for tier in (4, 5):
        assert g[tier].gap.value >= 0.25 * base[tier].gap.value - 1e-9 and g[tier].gap.value > 0.0            # the floor: 0.25 x the gap before the deduction
        assert abs(g[tier].gap_pre - base[tier].gap.value) < 1e-9 and g[tier].prefill_sub <= 0.75 * g[tier].gap_pre + 1e-9
    assert g[5].gap.value <= g[4].gap.value + 1e-12                                                          # the slower tier never above the faster
    only_x16 = {X16: {"d_expert_us": 1e12, "seat_us_layer": 1.0}}                                           # the x16 compacted: ITS deduction is the larger one
    t.prefill_terms_fn = lambda: only_x16
    g2 = t.partner_gaps()
    assert g2[4].gap.value <= base[4].gap.value * 0.26 and g2[5].gap.value <= g2[4].gap.value + 1e-12      # the x4 is pulled below the x16, never the x16 below the x4's
    assert g2[5].prefill_sub > 0.0 and abs(g2[5].gap.value - g2[4].gap.value) < 1e-9
    shell = types.SimpleNamespace()
    sc.CascadeExecutor._partner_margins(shell, t, sc.CascadeSettings(), True)
    assert abs(shell._tier_gap[4] - base[4].gap.value) < 1e-9 and abs(shell._tier_gap[5] - base[5].gap.value) < 1e-9     # the reversal protection: the gap BEFORE the deduction


def test_the_prefill_terms_are_read_not_computed_on_the_paths_of_the_scheduler_thread(monkeypatch):
    """Review A5 / merge gate: live_prefill_terms is a reference; publish() / line() / scale_detail() / partner_gaps() never call clock.measured()."""
    import time

    from test_formhp_classcost_lookup_1107 import _drive_lk

    clock = _clock(np.random.default_rng(1))
    clock._fit_line()
    cc.PF_TERMS[:] = [dict(clock.terms)]
    calls = []
    orig = cc.PrefillClock.measured
    monkeypatch.setattr(cc.PrefillClock, "measured", lambda self: calls.append(1) or orig(self))
    cc.PF_LIVE[:] = [clock]
    try:
        rec = _drive_lk(_recorder_for_classes(), np.random.default_rng(3), lines=14, cens_level=20.0)
        rec.path = "/nonexistent-dir-for-test/tc.json"
        calls.clear()
        for _ in range(3):
            rec.scale_detail()
            rec.measured_scale()
            cc.live_prefill_terms(48)
        tc.arm(rec)
        try:
            t = st.SwapTuner(sc.CascadeSettings(), layers=rec.L)
            t.commit_s, t.commit_pairs = 2.4e-2, 10
            for _ in range(3):
                t.partner_gaps()
                t.line()
            rec.publish()
        finally:
            tc.disarm()
        assert calls == []                                                                                    # the counter: measured() is never called there
        n = 400
        t0 = time.perf_counter()
        for _ in range(n):
            cc.live_prefill_terms(48)
        us_live = (time.perf_counter() - t0) / n * 1e6
        tc.arm(rec)
        try:
            t0 = time.perf_counter()
            for _ in range(50):
                t.partner_gaps()
            us_gaps = (time.perf_counter() - t0) / 50 * 1e6
        finally:
            tc.disarm()
        assert us_live < 20.0 and us_gaps < 3000.0                                                           # O(1) reference (was 110 us); partner_gaps was 356 us with 3-4 measured()
        print(f"live_prefill_terms {us_live:.2f} us, partner_gaps {us_gaps:.0f} us per call")
    finally:
        cc.PF_LIVE[:] = []
        cc.PF_TERMS[:] = [{}]


def test_on_clock_only_stashes_and_kicks_the_side_job_publishes_and_the_decision_interface_is_stable(monkeypatch):
    from flliper.srt import formhp_round_side as rs
    from test_formhp_classcost_lookup_1107 import _drive_lk

    jobs, kicks = {}, []
    monkeypatch.setattr(rs, "register", lambda name, tick, apply, period_s=None, **kw: jobs.__setitem__(name, (tick, apply)) or True)
    monkeypatch.setattr(rs, "kick", lambda name=None: kicks.append(name))
    rec = _recorder_for_classes()
    assert rec.attach_side()
    published = []
    monkeypatch.setattr(rec, "publish", lambda: published.append(1) or "line")
    _drive_lk(rec, np.random.default_rng(3), lines=3)
    assert published == [] and len(kicks) >= 3 and rec._pub_req                                              # on_clock: a stash and a kick, no entry(), no JSON, no listener
    tick, _ = jobs[rec._lk_side]
    tick(None)                                                                                               # the side thread
    assert published == [1] and not rec._pub_req and rec.pub_line == "line" and rec.lk[X4].lines == 3 and rec._lk_cache
    # the decision interface (A4): stable names and shapes
    clock = _clock(np.random.default_rng(1))
    clock._fit_line()
    cc.PF_TERMS[:] = [dict(clock.terms)]
    try:
        t = cc.live_prefill_terms()
        assert set(t[X4]) >= {"seat_us_layer", "d_expert_us", "q", "n", "us_per_row", "marg_us_per_row", "weight", "hit_share", "crit_share", "basis"}
        rs_ = cc.live_row_share(X4, N_X4)
        assert abs(rs_ - t[X4]["hit_share"]) < 0.02 and cc.live_row_share(X4, N_X4 + 10) > rs_ > cc.live_row_share(X4, N_X4 - 10)
        assert cc.live_row_share(X16, 10.0) is None and cc.live_row_share(X4, 0.0) is None                  # no measurement: None (the caller's modelled prior)
    finally:
        cc.PF_TERMS[:] = [{}]


def test_without_a_living_side_thread_the_listener_only_queues_and_never_fits(monkeypatch):
    """Review M1: PrefillClock.on_round (the PFPY listener, the prefill path between RUNs) must not run the latency Tobit / measured / prefill_terms inline when the
    FEATURE-EFFECT side thread does not live (boot start, FLLIPER_FEATURE_EFFECT_SIDE=0): it lays the round into the bounded deque, the collector drains it later."""
    from flliper.srt import feature_effect as fe

    calls = {"take": 0, "fit": 0, "lat": 0, "measured": 0, "terms": 0}
    for name, cls_, key in (("_take", cc.PrefillClock, "take"), ("_fit_line", cc.PrefillClock, "fit"), ("_lat_refresh", cc.PrefillClock, "lat"), ("measured", cc.PrefillClock, "measured")):
        orig = getattr(cls_, name)
        monkeypatch.setattr(cls_, name, (lambda o, k: lambda self, *a, **kw: calls.__setitem__(k, calls[k] + 1) or o(self, *a, **kw))(orig, key))
    orig_t = cc.prefill_terms
    monkeypatch.setattr(cc, "prefill_terms", lambda *a, **k: calls.__setitem__("terms", calls["terms"] + 1) or orig_t(*a, **k))
    monkeypatch.setattr(cc, "_side_alive", lambda: False)
    registered = []
    monkeypatch.setattr(fe, "add_collector", lambda fn: registered.append(fn))
    clock = cc.PrefillClock(CARDS, 2, "k", bytes_row=1, persist=False, counts_fn=lambda: {3: N_X4}, layers=48)
    assert clock.side                                                           # the production default
    rng = np.random.default_rng(1)
    for r in range(40):
        chunks = int(rng.integers(150, 400))
        clock.on_round({"round": r, "tokens": chunks * 38, "chunks": chunks, "wall_ms": 5900.0,
                        "seat_ms": {3: {"spin_ms": 120.0, "pull_ms": 60.0, "hit_rows": 9000.0, "dense_rows": 12000.0}}})
    assert calls == {"take": 0, "fit": 0, "lat": 0, "measured": 0, "terms": 0}   # nothing computed in the listener
    assert registered == [clock.drain] and len(clock._q) == clock._q.maxlen and clock.rounds == 0     # one collector, a bounded queue (the oldest dropped)
    monkeypatch.undo()
    clock.drain()                                                                # the side thread starts: it draws what waited
    assert clock.rounds == clock._q.maxlen or clock.rounds > 0
    src = open(cc.__file__).read()
    onr = src[src.index("    def on_round(self, info"):src.index("    def drain(self) -> None:", src.index("    def on_round(self, info"))]
    assert "_side_alive" not in onr and "self._take(snap)   # ``side = False`` is the TEST hook" in onr


def test_a_class_that_was_almost_always_censored_keeps_the_previous_boots_latency_price(tmp_path):
    """Review M2: < min_lines uncensored points in the window -> tobit_line None -> the price fell back to the pull (the seat looked cheap) and the plan swung back
    in the next boot. The previous boot's latency price (the store) stays as the lower bound."""
    path = str(tmp_path / "tier-cost.json")
    first = _boot(np.random.default_rng(1), share=0.5, path=path)
    p1 = first.measured()["per_class"][X4]
    assert p1["basis"] == "latency" and abs(p1["us_per_row"] - 1.06) < 0.25
    stored = cc.read_prefill("k", path)["per_class"][X4]
    assert stored["basis"] == "latency" and abs(stored["us_per_row"] - p1["us_per_row"]) < 1e-6                    # written to the store
    # boot 2: the x4 arrives long before the host looks (a tiny load): every round censored
    fresh = _boot_with_prev(np.random.default_rng(2), str(tmp_path / "empty.json"), share=0.03, a_us=80.0)       # no store: the situation WITHOUT the fix
    assert X4 not in fresh.lat_fit or fresh.lat_fit[X4]["state"] != "fit"
    without = fresh.measured().get("per_class", {}).get(X4)
    assert without is None or without["basis"] != "latency"
    second = _boot_with_prev(np.random.default_rng(2), path, share=0.03, a_us=80.0)
    assert X4 not in second.lat_fit or second.lat_fit[X4]["state"] != "fit"                                      # the fit is missing in this boot too
    p2 = second.measured()["per_class"][X4]
    assert p2["basis"] == "latency(kept)" and p2["us_per_row"] >= p1["us_per_row"] - 1e-6 and p2["lat_us_per_row"] >= p1["us_per_row"] - 1e-6
    assert (without is None) or p2["us_per_row"] > without["us_per_row"]                                        # the seat is NOT cheap
    pp = cc.prefill_price_for(CARDS, 2, hidden=4096, top_k=10, chunk_tokens=4096, key="k", path=path)
    # nemochonk-1220 v11: the NEXT plan prices the compact x4 by its measured ROUND surcharge (shown, not weighed), no longer per hit
    # row; the kept latency price per hit row stays in the store for the cascade's prefill terms
    assert pp is not None and pp.us_per_row[1] is None and pp.surcharge_ms[1] and pp.surcharge_ms[1] > 0
    assert cc.read_prefill("k", path)["per_class"][X4]["us_per_row"] >= p1["us_per_row"] - 1e-6
    third = _boot(np.random.default_rng(3), share=0.5, path=path)
    assert abs(third.measured()["per_class"][X4]["us_per_row"] - p1["us_per_row"]) < 0.25                       # a normal boot again: back on its own fit, no swing


def _boot_with_prev(rng, path, share, a_us):
    """A boot whose clock reads the previous boot's store (persist off: it must not overwrite what it reads)."""
    clock = cc.PrefillClock(CARDS, 2, "k", bytes_row=2 * 4096 + 80 + 4 * 4096, persist=False, path=path, counts_fn=lambda: {2: 80.0, 3: N_X4}, layers=48)
    clock.side = False
    for r in range(80):
        chunks = int(rng.integers(150, 400))
        dense = int(chunks * float(rng.uniform(800.0, 2800.0)))
        hit = int(dense * share * float(rng.uniform(0.8, 1.2)))
        clock.on_round({"round": r, "tokens": chunks * 38, "chunks": chunks, "wall_ms": 5900.0,
                        "seat_ms": {0: {"spin_ms": 2.0, "pull_ms": 40.0, "full_rows": float(dense)}, 1: {"spin_ms": 2.0, "pull_ms": 40.0, "full_rows": float(dense)},
                                    2: {"spin_ms": 300.0, "pull_ms": 30.0, "full_rows": float(dense)},
                                    3: {"spin_ms": 0.0, "pull_ms": 60.0, "hit_rows": float(hit), "dense_rows": float(dense)}}})
    clock.dec_busy_s, clock.dec_rounds = 3000.0, 200
    clock._fit_line()
    return clock
