# SPDX-License-Identifier: Apache-2.0
"""formhp-pfbal-1026: a prefill window's cold experts are water-filled over the three cards by measured per-card terms
(t = fixed + n x per_expert), re-solved per window with its own rows; the 3080s' round trip is measured and priced.

Pinned here (CPU only, one file, plain pytest, never -n):
  * ``RoundTripEstimator``: a peer-late round measures rt (own + late - modelled peer finish, median); two chunk sizes fit
    rt = a + b T (the tail chunk gets its own); a host-late round only lowers it (censored bound); 0 <= rt <= cap;
  * ``waterfill``: equal costs end on one level within one expert (the closed form), caps and eligibility hold, ties go to a 3080;
  * ``PfBal.terms``: residents and compute scale with T, convert and stall do not; rt in the 3080s' fixed term; the host's dense
    x dense_overlap; copy=serial adds the whole copy;
  * the split: FLLIPER_FORMHP_PFBAL off (``bal`` None) is the pfbw LPT exactly; on the formb52 board the measured model keeps the
    cold experts on the fused 5090, main's literal model (serial copy + dense inside + no rt) fills the 3080s' rings; the round
    trip is frozen per round;
  * ``p2p_eval`` on the formb49 figures (cold_first, link_bound) and a synthetic would_pay;
  * the FORMHP-PFBAL line (rates/fixed/shares/pred/meas per card, cap_bound, late, rt, p2p); dense learnt per token-layer; the env
    defaults;
  * WP11 rig (host + two peer threads): the line, the learning, and a large round trip keeps the cold rows on the host -- outputs
    exact against the dense reference in both rounds.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_pfbal as PB
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

#: formb46 / formb49 constants: one NVFP4 expert blob 14565 MiB / 5524 experts
BLOB = int(14565 * 2**20 / 5524)


def _w(own, late, pred):
    return {"own_ms": own, "late_ms": late, "pred_peer_ms": pred}


# ---------------------------------------------------------------------------------------------------------------------
# the round trip
# ---------------------------------------------------------------------------------------------------------------------
def test_peer_late_rounds_measure_and_fold_the_round_trip():
    e = PB.RoundTripEstimator()
    assert e.lat_ms == 0.0 and e.how == "seed" and e.rt(11000) == 0.0
    r = e.update([_w(20.0, 30.0, 10.0)] * 30 + [_w(20.0, 0.0, 10.0)] * 18, 11000)  # 30 of 48 late: 20 + 30 - 10 = 40
    assert r["how"] == "measured" and r["late_windows"] == 30 and r["windows"] == 48
    assert e.rt(11000) == pytest.approx(40.0) and r["late_ms"] == pytest.approx(900.0)
    e.update([_w(20.0, 10.0, 10.0)] * 48, 11000)  # same T: a constant, the newer point weighs more
    assert 20.0 < e.rt(11000) < 40.0 and e.b == 0.0


def test_two_chunk_sizes_fit_a_fixed_and_a_per_token_part():
    e = PB.RoundTripEstimator(ewma=0.0)  # equal weights: the exact line through the points
    e.update([_w(10.0, 15.0, 5.0)] * 8, 1000)   # rt 20
    e.update([_w(10.0, 105.0, 5.0)] * 8, 10000)  # rt 110
    assert e.b == pytest.approx(0.01) and e.a == pytest.approx(10.0)
    assert e.rt(1592) == pytest.approx(25.92) and e.rt(11000) == pytest.approx(120.0)  # the tail chunk gets its own rt


def test_host_late_rounds_only_lower_the_round_trip_and_it_stays_in_range():
    e = PB.RoundTripEstimator(start_ms=30.0)
    r = e.update([_w(22.0, 0.0, 10.0)] * 48, 11000)  # arrival <= own: rt <= 12
    assert r["how"] == "bound" and e.rt(11000) == pytest.approx(12.0)
    r = e.update([_w(40.0, 0.0, 10.0)] * 48, 11000)  # bound 30 > 12: kept, never raised by a bound
    assert r["how"] == "kept" and e.rt(11000) == pytest.approx(12.0)
    e.update([_w(5.0, 0.0, 10.0)] * 48, 11000)  # a negative bound clamps at 0
    assert e.rt(11000) == 0.0
    big = PB.RoundTripEstimator()
    big.update([_w(10.0, 5000.0, 0.0)] * 4, 4096)  # a deadline-length stall is a fault, not a round trip
    assert big.rt(4096) == PB.LAT_MAX_MS
    assert PB.RoundTripEstimator().update([], 1)["how"] == "none"


# ---------------------------------------------------------------------------------------------------------------------
# the solve
# ---------------------------------------------------------------------------------------------------------------------
def test_waterfill_equal_costs_reaches_one_level_within_caps_and_eligibility():
    fixed = [4.0, 11.0, 11.0]
    per = [0.2, 0.6, 0.6]
    split, t = PB.waterfill(list(range(185)), fixed, lambda c, r: per[c], [1 << 30, 99, 99])
    n = [len(split[c]) for c in range(3)]
    assert sum(n) == 185 and abs(n[1] - n[2]) <= 1
    assert max(t) - min(t) <= max(per) + 1e-9  # one level within one expert
    # the closed form: level L with sum (L - f) / p = N
    L = (185 + sum(f / p for f, p in zip(fixed, per))) / sum(1 / p for p in per)
    for c in range(3):
        assert abs(n[c] - (L - fixed[c]) / per[c]) <= 1.5
    capped, _ = PB.waterfill(list(range(185)), fixed, lambda c, r: per[c], [1 << 30, 10, 10])
    assert len(capped[1]) == len(capped[2]) == 10 and len(capped[0]) == 165
    only_host, _ = PB.waterfill([3, 4], [0.0, 0.0, 0.0], lambda c, r: 1.0, [9, 9, 9], eligible=lambda c, r: c == 0 or r != 4)
    assert 4 in only_host[0] and only_host[1] + only_host[2] == [3]  # ties go to a 3080, an unreadable row stays home


class _E:
    def __init__(self):
        self.sg = self.su = 1.0
        self.sd = 1.0


def formb52_table(stall_host=10.0, stall_peer=4.5):
    """The measured board of formb52 round 1 (11392 rows): host tier 213.0, cold 5878 experts h2d 837.2 convert 0 (fused) compute
    148.3; each 3080 resident 552.7, 1120 experts h2d 456.2 convert 36.5 compute 212.7, wait_copy 4.5."""
    tab = PC.RateModel().table()
    T, L = 11392, 48
    for c, (res, n, h2d, conv, comp, wait) in {PC.CARD_HOST: (213.0, 5878, 837.2, 0.0, 148.3, stall_host),
                                                PC.CARD_P1: (552.7, 1120, 456.2, 36.5, 212.7, stall_peer),
                                                PC.CARD_P2: (552.7, 1120, 456.2, 36.5, 212.7, stall_peer)}.items():
        tab[c, PC.ST_RES] = res / (T * L)
        tab[c, PC.ST_H2D] = h2d / n
        tab[c, PC.ST_CONV] = conv / n
        tab[c, PC.ST_CET] = comp / (n * T)
        tab[c, PC.ST_STALL] = wait / n
        tab[c, PC.ST_N] = 1
    tab[PC.CARD_P1, PC.ST_CAP] = tab[PC.CARD_P2, PC.ST_CAP] = 32
    return tab


def test_terms_scale_with_the_windows_rows_and_carry_rt_dense_and_copy():
    tab = formb52_table()
    bal = PB.PfBal(cuda=False, emit=lambda line: None, rt_on=True, copy_mode="stall", dense_overlap=0.0)
    bal.est.lat_ms = 30.0
    t = bal.terms(tab, 11392, None)
    assert t.fixed[0] == pytest.approx(213.0 / 48) and t.fixed[1] == pytest.approx(552.7 / 48 + 30.0)
    assert t.per_expert[0] == pytest.approx(10.0 / 5878 + 148.3 / 5878)
    assert t.per_expert[1] == pytest.approx((36.5 + 4.5 + 212.7) / 1120)
    tail = bal.terms(tab, 1592, None)  # the tail chunk: residents and compute shrink with T, convert and stall do not
    assert tail.fixed[1] == pytest.approx(552.7 / 48 * 1592 / 11392 + 30.0)
    assert tail.per_expert[1] == pytest.approx((36.5 + 4.5) / 1120 + 212.7 / 1120 * 1592 / 11392)
    serial = PB.PfBal(cuda=False, emit=lambda line: None, rt_on=False, copy_mode="serial", dense_overlap=1.0).terms(tab, 11392, None)
    assert serial.fixed[1] == pytest.approx(552.7 / 48)  # rt off
    assert serial.fixed[0] == pytest.approx(213.0 / 48 + PB.SEED_DENSE_MS_PER_TOKEN_LAYER * 11392)  # the whole dense inside
    assert serial.per_expert[0] == pytest.approx(837.2 / 5878 + 148.3 / 5878)
    routed = bal.terms(tab, 2048, {1: 40.0})
    assert routed.cost(0, 1) == pytest.approx(10.0 / 5878 + float(tab[0, PC.ST_COMP]) * 40.0)


def _pc(n_rows=185, L=2, *, bal=None, tab=None):
    sh = PC.create_local({"layers": L, "rows": n_rows, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20,
                          "expert_bytes": 128})
    sh.offs[:] = 0
    for c in (PC.CARD_P1, PC.CARD_P2):
        sh.stats[c, PC.ST_CAP] = 32
    pc = PC.HostPeerCold(sh, layers=L, stream_all_min=16)
    pc.stream_all_host_only = False
    if tab is not None:
        pc.rates.table = lambda: tab.copy()
    pc.bal = bal
    return pc, [_E() for _ in range(n_rows)]


def _assign(pc, arena, T=11392):
    slots = torch.full((4, 2), -1, dtype=torch.int32)
    host = pc.assign(0, 7, slots, arena, T, stream=True, n_cold=-1)
    return host, pc.last[0], pc.finish_of(0)


def _bal(**kw):
    return PB.PfBal(cuda=False, emit=lambda line: None, **kw)


def test_off_is_the_pfbw_lpt_split():
    tab = formb52_table()
    off, arena = _pc(tab=tab)
    _h, split, fin = _assign(off, arena)
    tabx = tab.copy()
    base = [tabx[c, PC.ST_RES] * 11392 for c in range(3)]
    ref, rfin = PC.lpt_assign(list(range(185)), None, tabx[:, PC.ST_H2D:PC.ST_COMP + 1], base,
                              [int(tabx[c, PC.ST_CAP]) for c in range(3)], eligible=lambda c, r: True,
                              per_expert_ms=[float(tabx[c, PC.ST_CET]) * 11392 for c in range(3)])
    assert split == ref and fin == rfin and off.terms_of(0) is None


def test_formb52_measured_terms_keep_the_cold_on_the_fused_host_and_the_serial_copy_model_does_not():
    tab = formb52_table()
    # measured model (defaults): the fused 5090 costs 0.027 ms an expert, a 3080 0.226 + its residents 11.5 ms a window -> the
    # host takes the window's cold experts (+ the round trip on the 3080s only makes that clearer)
    pc, arena = _pc(tab=tab, bal=_bal(rt_on=True, copy_mode="stall", dense_overlap=0.0))
    _h, split, fin = _assign(pc, arena)
    # only the probe (formb59: a 3080 with an empty split is never measured again) -- one expert each
    assert len(split[PC.CARD_P1]) == len(split[PC.CARD_P2]) == PB.PROBE_PER_WINDOW == 1
    assert len(split[PC.CARD_HOST]) == 185 - 2
    assert fin[0] < fin[1]  # still the 3080s' residents are the long pole: the split cannot fix that, only the round trip can
    # main's literal model (serial copy, the whole dense inside the window, no round trip): the 3080s take their full rings
    lit, _ = _pc(tab=tab, bal=_bal(rt_on=False, copy_mode="serial", dense_overlap=1.0))
    _h2, s2, _f2 = _assign(lit, arena)
    assert len(s2[PC.CARD_P1]) == 32 and len(s2[PC.CARD_P2]) == 32 and lit.capped_by_layer[0]
    # serial copy without the dense: about today's split (formb52: 1120 of ~8900 a round per 3080 = ~23 a window)
    mid, _ = _pc(tab=tab, bal=_bal(rt_on=False, copy_mode="serial", dense_overlap=0.0))
    _h3, s3, f3 = _assign(mid, arena)
    assert 15 <= len(s3[PC.CARD_P1]) <= 32 and max(f3) - min(f3) < 1.0


def test_the_solve_is_per_window_with_its_own_rows():
    tab = formb52_table()
    bal = _bal(rt_on=False, copy_mode="serial", dense_overlap=0.0)
    big, arena = _pc(tab=tab, bal=bal)
    _h, s_big, _f = _assign(big, arena, T=11392)
    tail, _ = _pc(tab=tab, bal=bal)
    _h2, s_tail, _f2 = _assign(tail, arena, T=1592)
    # residents shrink with T faster than the 3080's convert + copy: the tail chunk's split differs from the big chunk's
    assert len(s_tail[PC.CARD_P1]) != len(s_big[PC.CARD_P1])


def test_the_round_trip_is_frozen_for_the_round():
    tab = formb52_table()
    bal = _bal(rt_on=True, copy_mode="serial", dense_overlap=0.0)
    bal.est.lat_ms = 5.0
    pc, arena = _pc(tab=tab, bal=bal)
    slots = torch.full((4, 2), -1, dtype=torch.int32)
    pc.assign(0, 7, slots, arena, 11392, stream=True, n_cold=-1)
    bal.est.lat_ms = 999.0  # learnt mid-round (cannot happen: end_round runs after the last window) -- still frozen
    pc.assign(1, 8, slots, arena, 11392, stream=True, n_cold=-1)
    assert pc.terms_of(1).rt == 5.0 and pc._rt_ab == (5.0, 0.0)


# ---------------------------------------------------------------------------------------------------------------------
# P2P of resident experts: the evaluation on the measured figures
# ---------------------------------------------------------------------------------------------------------------------
def test_formb49_peers_late_cold_first_then_link_bound():
    # formb49 round 0 (16064 rows, stream-all host-only): collect 1806 ms, peer_late 48/48; host tier 204.7 ms over 105 experts x
    # 48 layers; 3080 resident ~2.63x slower per expert; 5090 ingress: cold 809.7 ms + partials 7.9 GB / 25.2 GB/s
    h_pe = 204.7 / 48 / 105
    kw = dict(late_windows=48, windows=48, late_ms=1806.0, host_own_ms=1071.0, pred_peer_ms=760.0, host_ms_per_expert=h_pe,
              peer_ms_per_expert=h_pe * 2.63 * 48 / 48, blob_bytes=BLOB, gbps=20.45, host_ingress_ms=809.7 + 7.9e3 / 25.2,
              wall_ms=4019.3, peers_cold_room=0)
    first = PB.p2p_eval(peers_cold=2430, **kw)
    assert first["dir"] == "to_host" and first["verdict"] == "cold_first"
    ev = PB.p2p_eval(peers_cold=0, **kw)
    assert ev["dir"] == "to_host" and ev["verdict"] == "link_bound"
    # the gain asks for more blobs than the 5090's ingress can take: their link time exceeds the gain
    assert ev["link_ms"] > ev["gain_ms"] and ev["bytes"] > 10 * 2**30


def test_host_late_cold_first_and_a_case_that_would_pay():
    h_pe, p_pe = 0.0406, 0.107
    ev = PB.p2p_eval(late_windows=0, windows=48, late_ms=0.0, host_own_ms=1071.0, pred_peer_ms=700.0, host_ms_per_expert=h_pe,
                     peer_ms_per_expert=p_pe, blob_bytes=BLOB, gbps=20.45, host_ingress_ms=1100.0, wall_ms=4000.0,
                     peers_cold=0, peers_cold_room=500)
    assert ev["dir"] == "to_peers" and ev["verdict"] == "cold_first" and ev["gain_ms"] > 0
    # the same gap with no cold room: 2.77 MB per 40-us expert -> link-bound
    ev2 = PB.p2p_eval(late_windows=0, windows=48, late_ms=0.0, host_own_ms=1071.0, pred_peer_ms=700.0, host_ms_per_expert=h_pe,
                      peer_ms_per_expert=p_pe, blob_bytes=BLOB, gbps=20.45, host_ingress_ms=1100.0, wall_ms=4000.0,
                      peers_cold=0, peers_cold_room=0)
    assert ev2["verdict"] == "link_bound" and ev2["link_ms"] > ev2["gain_ms"]
    # a small blob per expensive expert would pay (the line names it; the copy is not built)
    ev3 = PB.p2p_eval(late_windows=0, windows=48, late_ms=0.0, host_own_ms=1071.0, pred_peer_ms=700.0, host_ms_per_expert=5.0,
                      peer_ms_per_expert=13.0, blob_bytes=1 << 20, gbps=20.45, host_ingress_ms=1100.0, wall_ms=4000.0,
                      peers_cold=0, peers_cold_room=0)
    assert ev3["verdict"] == "would_pay"
    assert PB.p2p_eval(late_windows=0, windows=48, late_ms=0.0, host_own_ms=500.0, pred_peer_ms=700.0, host_ms_per_expert=h_pe,
                       peer_ms_per_expert=p_pe, blob_bytes=BLOB, gbps=20.45, host_ingress_ms=0.0, wall_ms=1.0, peers_cold=0,
                       peers_cold_room=0)["verdict"] == "balanced"
    assert PB.p2p_eval(late_windows=0, windows=0, late_ms=0.0, host_own_ms=0.0, pred_peer_ms=0.0, host_ms_per_expert=0.0,
                       peer_ms_per_expert=0.0, blob_bytes=BLOB, gbps=20.45, host_ingress_ms=0.0, wall_ms=0.0, peers_cold=0,
                       peers_cold_room=0)["verdict"] == "no_rates"


# ---------------------------------------------------------------------------------------------------------------------
# the line
# ---------------------------------------------------------------------------------------------------------------------
def test_pfbal_line_carries_rates_fixed_terms_shares_and_finishes():
    lines = []
    bal = PB.PfBal(cuda=False, gbps=20.45, emit=lines.append, rt_on=True, copy_mode="stall", dense_overlap=0.0)
    tab = formb52_table()
    tab[PC.CARD_P1, PC.ST_M_RES], tab[PC.CARD_P1, PC.ST_M_COLD], tab[PC.CARD_P1, PC.ST_M_N] = 552.7, 253.7, 3
    terms = bal.terms(tab, 9920, None)
    for layer in range(4):  # own 10 ms, peers late 20 ms; the split modelled the later peer at 8 ms with no round trip yet
        bal.window(layer, 0.0, 0.010, 0.030, [10.0, 8.0, 7.0], 0.0, terms)
    assert bal.round_wall_ms() >= 0.0
    line = bal.end_round(round_no=3, tokens=9920, wall_ms=100.0, mode="stream_all", split={"host": 10, "peer1": 4, "peer2": 4},
                         resident={"host": 105, "peer1": 140, "peer2": 140}, host_meas_ms=41.0, host_ingress_ms=30.0,
                         rates=tab, blob_bytes=BLOB, peers_cold_room=0, cap_bound=2)
    assert lines == [line] and line.startswith("FORMHP-PFBAL round=3 tokens=9920 mode=stream_all windows=4 copy=stall ")
    for frag in ("dense_overlap=0.00", "rt=on", "host=fixed_ms:", ",cold:10,share_pct:55.6,res:105,pred_ms:40.0,own_ms:40.0,"
                 "meas_ms:41.0", "peer1=fixed_ms:", ",cold:4,share_pct:22.2,res:140,pred_ms:32.0,meas_ms:806.4(prev)",
                 "peer2=", "meas_ms:-", "cap_bound=2", "late_windows=4/4", "late_ms=80.0", "rt_ms=0.00->22.00(measured;",
                 "p2p=dir:to_host", "verdict:cold_first", "built:0", "p2p_gbps=20.45"):
        assert frag in line, (frag, line)
    assert bal.est.rt(9920) == pytest.approx(22.0)  # 10 + 20 - 8
    # an unreadable mark drops that window, never the round
    bal.window(0, 0.0, "x", 0.03, [1.0, 1.0, 1.0], 0.0)
    bal.window(1, None, 0.0, 0.0, [1.0], 0.0)  # incomplete marks are not recorded
    out = bal.end_round(round_no=4, tokens=1, wall_ms=1.0, mode="routed", split={}, resident={}, host_meas_ms=0.0,
                        host_ingress_ms=0.0, rates=tab, blob_bytes=BLOB, peers_cold_room=0)
    assert "windows=0" in out


def test_dense_is_learnt_per_token_layer():
    bal = _bal()
    bal.note_dense(860.0, 11200, 48)
    assert bal.dense_ms_tl == pytest.approx(860.0 / (11200 * 48)) and bal.dense_measured == 1
    bal.note_dense(0.0, 11200, 48)  # nothing measured: unchanged
    assert bal.dense_measured == 1


def test_repro_formb69_small_rounds_do_not_price_a_big_rounds_dense_per_token():
    """formhp-prefill-1027, formb69 (_215104): 64-row rounds with dense_card 105-156 ms, then a 6272-row stream-all round priced
    'dense_ms=6939.8' at dense_overlap 0.65 (~0.04 ms/token-layer from the small rounds); its real dense_card was 361.7 ms."""
    bal = _bal()
    for ms in (133.3, 155.8, 121.3, 127.7):
        bal.note_dense(ms, 64, 48)
    one = bal.dense_layer_ms(6272)
    assert one < 2 * 361.7 / 48  # one size seen: its fixed part + the seed slope, never 64-row ms scaled per token
    bal.note_dense(361.7, 6272, 48)
    bal.note_dense(463.8, 4905, 48)
    bal.note_dense(168.7, 2517, 48)
    for T, real in ((6272, 361.7), (2517, 168.7), (64, 125.0)):
        assert bal.dense_layer_ms(T) * 48 == pytest.approx(real, rel=0.6), (T, bal.dense_a, bal.dense_b)
    assert bal.dense_a > 1.0 and bal.dense_b >= 0.0  # a fixed part per layer is learnt
    # the window's term: 0.65 of ONE layer, summed over 48 windows ~ 0.65 x the round's dense (was 6939.8)
    tab = PC.RateModel().table()
    bal.dense_overlap = 0.65
    dense48 = 48 * bal.terms(tab, 6272, None).dense
    assert dense48 < 600.0


def test_dense_without_rounds_is_the_seed_per_token_layer():
    bal = _bal()
    assert bal.dense_layer_ms(11200) == pytest.approx(PB.SEED_DENSE_MS_PER_TOKEN_LAYER * 11200)


def test_env_switch_default_on(monkeypatch):
    from flliper.srt.environ import envs

    monkeypatch.delenv("FLLIPER_FORMHP_PFBAL", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PFBAL_P2P_GBPS", raising=False)
    for k in ("FLLIPER_FORMHP_PFBAL_RT", "FLLIPER_FORMHP_PFBAL_COPY", "FLLIPER_FORMHP_PFBAL_DENSE_OVERLAP"):
        monkeypatch.delenv(k, raising=False)
    assert envs.FLLIPER_FORMHP_PFBAL.get() is True and PB.pfbal_enabled()
    assert PB.p2p_gbps() == pytest.approx(20.45)
    b = PB.PfBal(cuda=False)
    assert b.rt_on is True and b.copy_mode == "stall" and b.dense_overlap == 0.0
    monkeypatch.setenv("FLLIPER_FORMHP_PFBAL", "0")
    assert not PB.pfbal_enabled()


# ---------------------------------------------------------------------------------------------------------------------
# WP11 rig
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def rig_factory():
    import test_formhp_worker_forward_wp11 as wp11

    rigs = []

    def make(**kw):
        r = wp11.Rig(**kw)
        rigs.append(r)
        return r

    yield make
    for r in rigs:
        r.stop.set()
        for t in r.threads:
            t.join(10.0)


def test_rig_prints_the_line_learns_and_a_large_round_trip_keeps_the_cold_rows_on_the_host(rig_factory):
    import test_formhp_peercold_1026 as pcold

    rig = rig_factory()
    stream, sh, _lines = pcold._wire(rig)
    rig.host.prefillclock.emit = lambda line: None
    pc = rig.host.peer_cold
    out = []
    # the seeds price every card alike (same residents, same copy): the 3080s take a share
    pc.bal = PB.PfBal(cuda=False, emit=out.append, rt_on=True, copy_mode="serial", dense_overlap=0.0)
    rig.forward(12)  # prefill: exact against the dense reference
    assert len(out) == 1 and out[0].startswith("FORMHP-PFBAL round=") and " windows=" in out[0]
    assert "host=fixed_ms:" in out[0] and "peer1=fixed_ms:" in out[0] and "peer2=fixed_ms:" in out[0] and "rt_ms=0.00->" in out[0]
    assert pc.bal.est.rounds == 1
    first = dict(pc.stats)
    assert first["peer1"] > 0 and first["peer2"] > 0
    pc.bal.est.lat_ms = 1e6  # a round trip no cold row can amortize: the next round gives the 3080s only the probe
    w0 = pc.stats["windows"]
    rig.forward(12)  # still exact
    rig.close()
    probes = (pc.stats["windows"] - w0) * PB.PROBE_PER_WINDOW
    assert pc.stats["peer1"] - first["peer1"] <= probes and pc.stats["peer2"] - first["peer2"] <= probes
    assert pc.stats["host"] > first["host"] and len(out) == 2


# ---------------------------------------------------------------------------------------------------------------------
# formb59: the small-sample rate and the RATE GUARD
# ---------------------------------------------------------------------------------------------------------------------
def test_formb59_a_57_row_round_with_one_expert_folds_no_rate():
    row = PC.RateModel().table()[PC.CARD_P1].copy()
    row[:] = 0
    # formb59 round 0, peer1: tokens=57, cold_experts=1, convert 13.7, compute 7.1, resident 28.3
    PC.RateModel.update(row, h2d_ms=0.1, conv_ms=13.7, comp_ms=7.1, experts=1, lookups=1, res_ms=28.3, tokens=57 * 48,
                        chunk_rows=57, wait_ms=0.0)
    assert row[PC.ST_VALID] == 0 and row[PC.ST_CET] == 0 and row[PC.ST_RES] == 0  # nothing believed
    assert row[PC.ST_M_N] == 1 and row[PC.ST_M_RES] == pytest.approx(28.3)  # the round itself is still recorded
    # a real round folds: 1450 experts x 16064 rows (formb52-like)
    PC.RateModel.update(row, h2d_ms=587.0, conv_ms=60.0, comp_ms=360.0, experts=1450, lookups=460000, res_ms=773.0,
                        tokens=16064 * 48, chunk_rows=16064, wait_ms=5.0)
    assert row[PC.ST_VALID] == 1 and row[PC.ST_CET] == pytest.approx(360.0 / (1450 * 16064))


def test_rate_guard_prices_an_absurd_term_with_its_seed_and_names_it(caplog):
    tab = formb52_table()
    tab[PC.CARD_P1, PC.ST_CET] = 7.1 / 57  # the formb59 value: 0.125 ms per expert-row
    tab[PC.CARD_HOST, PC.ST_RES] = 143.8 / (57 * 48)  # the formb59 host value
    bal = _bal(rt_on=False, copy_mode="stall", dense_overlap=0.0)
    with caplog.at_level("WARNING"):
        t = bal.terms(tab, 7424, None)
        bal.terms(tab, 7424, None)
    assert t.per_expert[PC.CARD_P1] < 1.0  # was 940 ms
    assert t.per_expert[PC.CARD_P1] == pytest.approx(36.5 / 1120 + 4.5 / 1120 + PB.SEED_CET_MS[1] * 7424)
    assert t.fixed[PC.CARD_HOST] == pytest.approx(PB.SEED_RES_MS_PER_TOKEN_LAYER * 7424)
    msgs = [r.getMessage() for r in caplog.records if "RATE-GUARD" in r.getMessage()]
    assert len(msgs) == 2  # one per (card, term), not per window
    assert any("card=peer1 term=cet_ms_per_expert_row" in m for m in msgs)
    assert any("card=host term=resident_ms_per_token_layer" in m for m in msgs)
    assert bal.guarded[(PC.CARD_P1, "cet_ms_per_expert_row")] == 2
    # the split on these terms: the 3080s are priced sanely again and take a share
    pc, arena = _pc(tab=tab, bal=bal)
    _h, split, _f = _assign(pc, arena, T=7424)
    assert len(split[PC.CARD_P1]) >= 1 and len(split[PC.CARD_P2]) >= 1


def test_probe_keeps_every_3080_measured_within_caps_and_eligibility():
    split, t = PB.waterfill(list(range(10)), [0.0, 1e6, 1e6], lambda c, r: 1.0, [99, 3, 0], probe=2)
    assert len(split[1]) == 2 and split[2] == [] and len(split[0]) == 8  # peer2 has no ring room: no probe
    only_host = PB.waterfill(list(range(4)), [0.0, 1e6, 1e6], lambda c, r: 1.0, [99, 3, 3], probe=1,
                             eligible=lambda c, r: c == 0)[0]
    assert only_host[1] == [] and only_host[2] == [] and len(only_host[0]) == 4

