# SPDX-License-Identifier: Apache-2.0
"""formhp-prefill4-1027: the 3080s get the prefill's cold experts
(tier order 5090 > 3080 > CPU in every path, relayed 27.10.).

Pinned here (CPU only, one file, plain pytest, never -n), on the formb83 figures (boot_..._9e47183c0e_1027_074714.D.log,
round 2677, 8384 rows, 48 windows; FORMHP-PFPY host seat0=spin:8.2,pull:516.9 seat1=spin:35.8,pull:564.5 cold_ms=426.0;
FORMHP-PFBAL rt_ms=21.18 per_expert host 0.0162 peers 3.0664, cold host:2202 peers 48 + 48):

  * HOST-SIDE estimator: a window whose partials were in before the host looked (peer_wait <= eps) is a BOUND for rt, never a
    sample -- its late is the host's own read; a peer-late window's sample excludes the read;
  * ``HostSide``: the read per window without the host's cold ingress (a + b T), the issue ms per expert (folded only from a
    real share), the ingress per blob;
  * ``PfBal.terms``: the host carries its read in its fixed term and issue + ingress per expert; off = the old terms exactly;
  * the split: the old model on the formb83 board hands the host every row but the probes (the bug, reproduced); with the
    measured host side the 3080s take the bulk, within their rings;
  * ``RateModel.update``: a probe-only round (1 expert a window) folds no ST_CET; 4 a window do;
  * PFHYB tier order: with the cards' window budget known, a row goes to the CPU only while the uplink binds; the stream price is
    the uplink's; without a budget the old rule is unchanged;
  * the exchange's arrival-order collect records (later-flag wait, read after it) per chunk.
"""

from __future__ import annotations

import os
os.environ.setdefault("FLLIPER_FORMHP_PFHYB_WAIT_MEASURED", "0")  # formhp-latte-1029: these tests price the drop rule itself
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_pfbal as PB
from flliper.srt.layers.moe import formhp_pfhyb as PH
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

T83, L = 8384, 48
#: formb83 round 2640: cold_mib=10940 for 4149 experts
BLOB83 = int(10940 * 2**20 / 4149)


def _w(own, late, pred, **kw):
    d = {"own_ms": own, "late_ms": late, "pred_peer_ms": pred}
    d.update(kw)
    return d


def formb83_table(*, peer_cet_polluted: bool = True):
    """formb83 round 2677: host tier 199.0, 2202 cold experts h2d 501.9 convert 0 (fused) compute 36.1 wait 0.2; each 3080
    resident 413.4, its 48 probe experts h2d 5.5 convert 3.0 compute 146.0. ``peer_cet_polluted``: ST_CET as the old fold left it
    (146 / (48 x 8384)); else the seed (no probe-only fold any more)."""
    tab = PC.RateModel().table()
    for c, (res, n, h2d, conv, comp, wait) in {PC.CARD_HOST: (199.0, 2202, 501.9, 0.0, 36.1, 0.2),
                                                PC.CARD_P1: (413.4, 48, 5.5, 3.0, 146.0, 0.0),
                                                PC.CARD_P2: (413.4, 48, 5.5, 3.0, 146.0, 0.0)}.items():
        tab[c, PC.ST_RES] = res / (T83 * L)
        tab[c, PC.ST_H2D] = h2d / n
        tab[c, PC.ST_CONV] = conv / n
        tab[c, PC.ST_CET] = comp / (n * T83) if (c == PC.CARD_HOST or peer_cet_polluted) else PC.START_CET_MS[c]
        tab[c, PC.ST_STALL] = wait / n
        tab[c, PC.ST_N] = 1
    tab[PC.CARD_P1, PC.ST_CAP] = tab[PC.CARD_P2, PC.ST_CAP] = 32
    return tab


class _E:
    def __init__(self):
        self.sg = self.su = self.sd = 1.0


def _pc(n_rows=48, *, bal=None, tab=None):
    sh = PC.create_local({"layers": 2, "rows": n_rows, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20,
                          "expert_bytes": BLOB83})
    sh.offs[:] = 0
    for c in (PC.CARD_P1, PC.CARD_P2):
        sh.stats[c, PC.ST_CAP] = 32
    pc = PC.HostPeerCold(sh, layers=2, stream_all_min=16)
    pc.stream_all_host_only = False
    if tab is not None:
        pc.rates.table = lambda: tab.copy()
    pc.bal = bal
    return pc, [_E() for _ in range(n_rows)]


def _split(pc, arena, T=T83):
    slots = torch.full((4, 2), -1, dtype=torch.int32)
    pc.assign(0, 7, slots, arena, T, stream=True, n_cold=-1)
    return pc.last[0], pc.finish_of(0)


def _bal(**kw):
    return PB.PfBal(cuda=False, emit=lambda line: None, **kw)


# ---------------------------------------------------------------------------------------------------------------------
# the estimator: ready windows bound rt, the read is the host's
# ---------------------------------------------------------------------------------------------------------------------
def test_formb83_ready_windows_bound_rt_instead_of_measuring_the_hosts_read():
    old = PB.RoundTripEstimator()
    # formb83 per window: own 8.7, late 21.4 (spin ~0 + read ~11.3 + adds), pred peer 11.9 -> the old sample 18.2
    r_old = old.update([_w(8.7, 21.4, 11.9)] * 48, T83)
    assert r_old["how"] == "measured" and old.rt(T83) == pytest.approx(18.2)
    new = PB.RoundTripEstimator()
    new.lat_ms = 21.18  # where formb83 stood
    r = new.update([_w(8.7, 21.4, 11.9, peer_wait_ms=0.3, pull_ms=11.3)] * 48, T83)
    assert r["ready_windows"] == 48 and r["late_windows"] == 0 and r["how"] == "bound"
    assert new.rt(T83) == 0.0  # own 8.7 < pred 11.9: the partials were in before the host's own work was even queued


def test_a_peer_late_window_samples_without_the_hosts_read():
    e = PB.RoundTripEstimator()
    r = e.update([_w(8.0, 30.0, 10.0, peer_wait_ms=12.0, pull_ms=11.0)] * 48, T83)
    assert r["how"] == "measured" and r["ready_windows"] == 0
    assert e.rt(T83) == pytest.approx(8.0 + 30.0 - 10.0 - 11.0)
    # windows without the host-side keys keep the old rule (a decode-size rig, the serial collect)
    e2 = PB.RoundTripEstimator()
    e2.update([_w(8.0, 30.0, 10.0)] * 48, T83)
    assert e2.rt(T83) == pytest.approx(28.0)


# ---------------------------------------------------------------------------------------------------------------------
# HostSide
# ---------------------------------------------------------------------------------------------------------------------
def test_hostside_learns_the_read_without_its_cold_ingress_and_the_issue_per_expert():
    hs = PB.HostSide(gbps=25.7)
    ipe = hs.ingress_pe(BLOB83)
    assert ipe == pytest.approx(BLOB83 / 25.7e6) and 0.10 < ipe < 0.11
    # formb83: 46 host experts a window, read 11.3 ms, issue 8.9 ms
    u = hs.update([{"pull_ms": 11.3, "issue_ms": 8.9, "host_n": 46}] * 48, T83, BLOB83)
    assert u["how"] == "measured" and hs.pull_ms(T83) == pytest.approx(11.3 - 46 * ipe)
    assert hs.issue_pe == pytest.approx(8.9 / 46)
    # a second size: a + b T
    hs.update([{"pull_ms": 2.0, "issue_ms": 1.0, "host_n": 10}] * 48, 1664, BLOB83)
    assert hs.b > 0 and hs.pull_ms(1664) < hs.pull_ms(T83)
    # a probe-size host share does not set the issue price (launch costs of a tiny share)
    hs2 = PB.HostSide(gbps=25.7)
    hs2.update([{"pull_ms": 5.0, "issue_ms": 3.0, "host_n": 2}] * 48, T83, BLOB83)
    assert hs2.issue_pe == 0.0 and hs2.issue_rounds == 0


def test_terms_carry_the_host_side_and_off_is_the_old_terms():
    tab = formb83_table()
    on = _bal(rt_on=True, copy_mode="stall", dense_overlap=0.0, hostside=True)
    off = _bal(rt_on=True, copy_mode="stall", dense_overlap=0.0, hostside=False)
    for b in (on, off):
        b.est.lat_ms = 5.0
        b.blob_bytes = BLOB83
    on.hs.a, on.hs.b, on.hs.issue_pe = 6.3, 0.0, 0.19
    t_on, t_off = on.terms(tab, T83, None), off.terms(tab, T83, None)
    assert off.hs is None
    assert t_on.fixed[0] == pytest.approx(t_off.fixed[0] + 6.3)
    assert t_on.per_expert[0] == pytest.approx(t_off.per_expert[0] + 0.19 + BLOB83 / 25.7e6)
    assert t_on.fixed[1:] == t_off.fixed[1:] and t_on.per_expert[1:] == t_off.per_expert[1:]
    routed_on, routed_off = on.terms(tab, 1024, {3: 5.0}), off.terms(tab, 1024, {3: 5.0})
    assert routed_on.cost(0, 3) == pytest.approx(routed_off.cost(0, 3) + 0.19 + BLOB83 / 25.7e6)


# ---------------------------------------------------------------------------------------------------------------------
# the split on the formb83 board
# ---------------------------------------------------------------------------------------------------------------------
def test_repro_formb83_the_old_model_hands_the_host_every_row_but_the_probes():
    bal = _bal(rt_on=True, copy_mode="stall", dense_overlap=0.0, hostside=False)
    bal.est.lat_ms = 21.18
    pc, arena = _pc(tab=formb83_table(peer_cet_polluted=True), bal=bal)
    split, _fin = _split(pc, arena)
    assert len(split[PC.CARD_P1]) == len(split[PC.CARD_P2]) == PB.PROBE_PER_WINDOW
    assert len(split[PC.CARD_HOST]) == 48 - 2


def test_formb83_with_the_measured_host_side_the_3080s_take_the_bulk_within_their_rings():
    bal = _bal(rt_on=True, copy_mode="stall", dense_overlap=0.0, hostside=True)
    bal.blob_bytes = BLOB83
    # what formb83 measured, now booked where it is paid: rt bounded to 0 (ready windows), read 11.3 - 46 x 0.107 per window,
    # issue 8.9 / 46 per host expert
    bal.est.lat_ms = 0.0
    bal.hs.a, bal.hs.b, bal.hs.issue_pe = 11.3 - 46 * BLOB83 / 25.7e6, 0.0, 8.9 / 46
    pc, arena = _pc(tab=formb83_table(peer_cet_polluted=False), bal=bal)
    split, fin = _split(pc, arena)
    n_p = len(split[PC.CARD_P1]) + len(split[PC.CARD_P2])
    assert n_p >= 0.7 * 48 and len(split[PC.CARD_P1]) <= 32 and len(split[PC.CARD_P2]) <= 32
    assert sorted(split[PC.CARD_HOST] + split[PC.CARD_P1] + split[PC.CARD_P2]) == list(range(48))  # every row exactly once
    assert max(fin) - min(fin) < 1.0  # the cards finish together
    # a polluted 3080 ST_CET (the old probe fold) would undo it -- which is why the fold is guarded
    pc2, arena2 = _pc(tab=formb83_table(peer_cet_polluted=True), bal=bal)
    split2, _f2 = _split(pc2, arena2)
    assert 3 * (len(split2[PC.CARD_P1]) + len(split2[PC.CARD_P2])) < n_p


def test_end_round_feeds_the_host_side_and_prints_it():
    out = []
    bal = PB.PfBal(cuda=False, emit=out.append, rt_on=True, copy_mode="stall", dense_overlap=0.0, hostside=True)
    bal.est.lat_ms = 21.18
    for layer in range(L):
        bal.window(layer, 0.0, 0.0087, 0.0301, [8.0, 11.9, 11.9], 0.0, None, peer_wait_ms=0.3, pull_ms=11.3, issue_ms=8.9,
                   host_n=46)
    tab = formb83_table(peer_cet_polluted=False)
    line = bal.end_round(round_no=2677, tokens=T83, wall_ms=2218.7, mode="stream_all", split={"host": 2202, "peer1": 48,
                         "peer2": 48}, resident={"host": 52, "peer1": 163, "peer2": 163}, host_meas_ms=238.3,
                         host_ingress_ms=500.0, rates=tab, blob_bytes=BLOB83, peers_cold_room=0)
    assert bal.blob_bytes == BLOB83 and bal.est.rt(T83) == 0.0
    assert bal.hs.issue_pe == pytest.approx(8.9 / 46) and bal.hs.pull_ms(T83) == pytest.approx(11.3 - 46 * BLOB83 / 25.7e6)
    assert " host_side=pull_ms:" in line and ",issue_pe_ms:0.1935," in line and ",ready:48/48 " in line and out == [line]
    off = PB.PfBal(cuda=False, emit=lambda s: None, hostside=False)
    off.window(0, 0.0, 0.001, 0.002, [1.0, 1.0, 1.0], 0.0, None, peer_wait_ms=0.0, pull_ms=1.0)
    assert " host_side=off " in off.end_round(round_no=1, tokens=2048, wall_ms=1.0, mode="routed", split={}, resident={},
                                              host_meas_ms=0.0, host_ingress_ms=0.0, rates=tab, blob_bytes=0,
                                              peers_cold_room=0)


def test_env_defaults_on(monkeypatch):
    assert PB.hostside_enabled() and PB.ingress_gbps() == pytest.approx(25.7)
    assert PB.PfBal(cuda=False).hs is not None
    monkeypatch.setenv("FLLIPER_FORMHP_PFBAL_HOSTSIDE", "0")
    assert not PB.hostside_enabled() and PB.PfBal(cuda=False).hs is None


# ---------------------------------------------------------------------------------------------------------------------
# RateModel: no ST_CET from a probe-only round
# ---------------------------------------------------------------------------------------------------------------------
def test_formb83_a_probe_only_round_folds_no_cet_but_a_real_share_does():
    row = PC.RateModel().table()[PC.CARD_P1].copy()
    row[:] = 0
    PC.RateModel.update(row, h2d_ms=5.5, conv_ms=3.0, comp_ms=146.0, experts=48, lookups=1567, res_ms=413.4,
                        tokens=T83 * L, chunk_rows=T83, wait_ms=0.0, windows=L)
    assert row[PC.ST_CET] == 0 and row[PC.ST_VALID] == 1 and row[PC.ST_RES] == pytest.approx(413.4 / (T83 * L))
    # formb83 round 2631 (1028 rows, 570 experts = 11.9 a window): folds
    PC.RateModel.update(row, h2d_ms=206.4, conv_ms=19.0, comp_ms=23.2, experts=570, lookups=9930, res_ms=70.4,
                        tokens=1028 * L, chunk_rows=1028, wait_ms=0.0, windows=L)
    assert row[PC.ST_CET] == pytest.approx(23.2 / (570 * 1028))
    # no windows given: the old rule (every caller that does not know its windows)
    row2 = PC.RateModel().table()[PC.CARD_P1].copy()
    row2[:] = 0
    PC.RateModel.update(row2, h2d_ms=5.5, conv_ms=3.0, comp_ms=146.0, experts=48, lookups=1567, res_ms=413.4,
                        tokens=T83 * L, chunk_rows=T83, wait_ms=0.0)
    assert row2[PC.ST_CET] == pytest.approx(146.0 / (48 * T83))


# ---------------------------------------------------------------------------------------------------------------------
# PFHYB tier order
# ---------------------------------------------------------------------------------------------------------------------
def _hyb(n_rows=120, budget=None, h2d=0.2307, cards=None):
    heat = np.zeros((2, 512), dtype=np.float64)
    heat[0, :] = 1.0  # flat heat: every row lam = T x 10 / 512
    heat[0, :n_rows] = 0.01  # the cold rows: rarely routed
    rows = np.full((2, 512), -1, dtype=np.int64)
    rows[0, :n_rows] = np.arange(n_rows)
    h = PH.HybridColdSet(heat_fn=lambda: heat, rows_fn=lambda: rows, cpu_costs_fn=lambda: (73.7, 23.5, 1.0),
                         expert_bytes=BLOB83, top_k=10, kappa=3.0, cpu_ms_max=0.0, emit=lambda s: None)
    h.freeze(1072, h2d, budget_ms=budget, cards_rows=cards)
    return h


def test_formb84_without_a_budget_the_old_rule_drops_most_rows_to_the_cpu():
    h = _hyb(budget=None)
    kept, dropped, pred = h.select(0, list(range(120)), 1072)
    assert len(dropped) > 60 and h._t_s == pytest.approx(0.2307)  # formb84 round 3163: 86 % dropped


def test_tier_order_the_cards_take_what_their_window_time_hides_the_cpu_only_the_overflow():
    t_up = BLOB83 / 26.0e6
    big = _hyb(budget=1e6)
    kept, dropped, _p = big.select(0, list(range(120)), 1072)
    assert dropped == [] and len(kept) == 120 and big._t_s == pytest.approx(max(t_up, BLOB83 / 31.5e6))
    # a budget below the uplink time of all 120 rows: rows go to the CPU only until the rest fits under it
    b = 80 * big._t_s
    small = _hyb(budget=b)
    kept2, dropped2, _p2 = small.select(0, list(range(120)), 1072)
    assert 0 < len(dropped2) <= 41 and len(kept2) * small._t_s >= b - small._t_s
    small.note_window(120, len(kept2), len(dropped2), _p2)
    assert f"budget_ms={b:.2f}" in small.end_round(1, 1072)


def test_tier_order_rows_beyond_the_cards_capacity_go_to_the_cpu_lowest_heat_first():
    h = _hyb(budget=1e6, cards=100)  # the uplink does not bind, but the cards take only 100 of the 120 rows
    kept, dropped, _p = h.select(0, list(range(120)), 1072)
    assert len(kept) == 100 and len(dropped) == 20
    roomy = _hyb(budget=1e6, cards=500)
    assert roomy.select(0, list(range(120)), 1072)[1] == []


def test_formb83_board_prices_the_cards_window_budget_and_capacity():
    bal = _bal(rt_on=True, copy_mode="stall", dense_overlap=0.49, hostside=True)
    bal.blob_bytes = BLOB83
    bal.est.lat_ms = 0.0
    bal.hs.a, bal.hs.issue_pe = 11.3 - 46 * BLOB83 / 25.7e6, 8.9 / 46
    bal.dense_points = [(float(T83), 314.5 / 0.49 / L)]  # formb83 round 2677: dense_ms=314.5 at overlap 0.49
    bal._fit_dense()
    pc, arena = _pc(tab=formb83_table(peer_cet_polluted=False), bal=bal)
    pc._tab = pc.rates.table()
    pc._rt_ab = (0.0, 0.0)
    budget, cards = pc._hyb_budget(T83)
    terms = bal.terms(pc._tab, T83, None, rt_T=0.0)
    assert budget == pytest.approx(bal.dense_layer_ms(T83) + max(terms.fixed))
    host_room = int((budget - terms.fixed[0]) / terms.per_expert[0])
    assert cards == 64 + host_room and 64 < cards < 167  # both rings + the host's room, below formb83's ~167 live rows a window
    assert PC.HostPeerCold(pc.share, layers=2, stream_all_min=16)._hyb_budget(T83) is None  # no split model: the old rule


# ---------------------------------------------------------------------------------------------------------------------
# the exchange's arrival-order collect: the host-side split of a chunk's collect
# ---------------------------------------------------------------------------------------------------------------------
def test_collect_records_the_later_flag_wait_and_the_read_after_it():
    """The pfp2p arrival harness (in-process fabric, both 3080s' partials pulled): one 3080 in at once, the other only after
    the host spun ~30 ms -> the chunk's later-flag wait carries those ms, the read after it does not; a 3080 that was in before
    the host looked gives a wait ~0. The serial collect measures it too (formhp-pfbalpush-1028)."""
    import time

    import test_formhp_pfp2p_1026 as p2p
    from flliper.srt.layers.moe.formhp_exchange import plan_chunks

    geo, exs = p2p._three()
    host = exs[0]
    host.arrival_order = True
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    exs[1].send_partial(torch.ones(8, p2p.H), 0, 2, 0, plan.n_chunks)
    t_start = time.perf_counter()

    def idle():
        if time.perf_counter() - t_start > 0.03 and not getattr(idle, "sent", False):
            idle.sent = True
            exs[2].send_partial(torch.ones(8, p2p.H), 0, 2, 0, plan.n_chunks)

    host.idle = idle
    host.collect_chunk(0, 2, 0, plan, torch.zeros(16, p2p.H), deadline_s=5.0)
    wait_ms, read_ms = host.last_collect
    assert wait_ms >= 25.0 and 0.0 <= read_ms < wait_ms
    # both in before the host looked: the wait is ~0 (a bound for FORMHP-PFBAL's rt, the read is the host's)
    geo2, exs2 = p2p._three()
    exs2[0].arrival_order = True
    for r in (1, 2):
        exs2[r].send_partial(torch.ones(8, p2p.H), 0, 2, 0, plan.n_chunks)
    exs2[0].collect_chunk(0, 2, 0, plan, torch.zeros(16, p2p.H), deadline_s=5.0)
    assert exs2[0].last_collect[0] < PB.LATE_EPS_MS
    # the serial collect (seat-order pull; push_bar1_write takes the same loop): measured too since formhp-pfbalpush-1028
    # (None there left FORMHP-PFBAL at ready:0/48 on the push transport) -- (sum of seat spins, sum of the work after each flag)
    geo3, exs3 = p2p._three()
    exs3[0].arrival_order = False
    for r in (1, 2):
        exs3[r].send_partial(torch.ones(8, p2p.H), 0, 2, 0, plan.n_chunks)
    exs3[0].collect_chunk(0, 2, 0, plan, torch.zeros(16, p2p.H), deadline_s=5.0)
    assert exs3[0].last_collect is not None and min(exs3[0].last_collect) >= 0.0


# ---------------------------------------------------------------------------------------------------------------------
# FORMHP-COLDISSUE: the host thread's ms on its own cold stream, by section, once per round
# ---------------------------------------------------------------------------------------------------------------------
def test_coldissue_line_splits_the_host_threads_cold_ms_and_resets():
    import time as _time

    from flliper.srt.layers.moe import formhp_cold_stream as CS

    cs = CS.GpuStreamColdWave.__new__(CS.GpuStreamColdWave)
    cs.grouped_scales = False   # item 12: issue_line reads it since §49b (the wave_split keys of the grouped path); a bare __new__ object has none
    cs.stats = {"calls": 3, "waves": 6, "experts": 150, "prefetch_hits": 4, "prefetch_dropped": 1, "prefetched_waves": 5,
                "pumped_waves": 2, "prefetch_capped": 0, "ring_short": 0}
    t = _time.perf_counter() - 0.010
    cs._iss_add("predict", t)
    cs._iss_add("copy", _time.perf_counter() - 0.002)
    cs._iss_n["miss_waves"] += 2
    line = cs.issue_line(rank=0)
    assert line.startswith("FORMHP-COLDISSUE rank=0 host_ms=") and " experts=150 " in line and " miss_waves=2 " in line
    assert float(line.split("predict_ms=")[1].split()[0]) >= 9.0 and " prefetch_hits=4 " in line
    cs.stats["experts"] = 200
    line2 = cs.issue_line(rank=0)
    assert " experts=50 " in line2 and " host_ms=0.0 " in line2 and " miss_waves=0 " in line2  # deltas, reset
