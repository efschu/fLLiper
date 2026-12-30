# SPDX-License-Identifier: Apache-2.0
"""formhp-pfbal2-1031: why the 3080s waited 75 % of a prefill chunk (formb227 NVFP4, PFBAL round 9/10, PREFILLCLOCK rank 0/1/2).

Repro from the log (boot_weg2_dkrnfnvfp4bbar1sw310312130_e6319a3cca_1031_213049.D.log, 8960 rows, 48 windows):
  * host: cold 7299 experts, convert 111.5 + compute 445.2 ms (0.076 ms/expert), host_tier 125, h2d 925 (hidden: exposed 9.9 ms);
  * peers: 1457 / 1418 cold experts, convert 49.6 + compute 177.2 ms (0.156 ms/expert), resident 447 ms, wait 1419 of 1893 ms;
  * PFBAL priced the peers at per_expert_ms 0.47 (measured 0.156) and 719-800 ms fixed (resident 447): their per-expert copy-STALL rate came
    from the 64-row round before it (an exposed copy of a tiny window) and was applied to every expert of an 8960-row window whose copies
    are hidden; and cap_bound=40/48: the 3080s' ring is 32 rows a window ("lend 2 of 254 MiB": the peers' lender grants nothing above the
    booked line), 30.4 experts a window = 14 % of the cold experts, whatever the price.
Pinned: the stall rate is folded only from stream-all-like rounds (Notaus FLLIPER_FORMHP_PFBAL_STALL_FIX=0 = the old fold), the repro's peer
price falls to the measured one, the booked peer ring (default 64 rows = +253 MiB per 3080) doubles the cap, and the water-fill on the
logged terms moves the cold share to the 3080s (14 -> ~24 %) and cuts the host's MoE branch of the window by ~14 % (the chunk ~7 %); the plan books the ring; the line
carries the before/after fields.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pytest

from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_pfbal as PB
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

T = 8960
WINDOWS = 48


def _rates() -> np.ndarray:
    """The board's rates after the 64-row round 8 and the 8960-row round 9 of formb227 (the numbers of the log)."""
    tab = np.zeros((3, PC.N_ST), dtype=np.float64)
    U = PC.RateModel.update
    # round 8: 64 rows, routed. host: 179 experts, copy exposed 16 ms; peers: 38 / 27 experts, copy exposed ~9 ms
    U(tab[0], h2d_ms=20.6, conv_ms=2.7, comp_ms=15.0, experts=179, lookups=5000, res_ms=124.0, tokens=64 * WINDOWS, chunk_rows=0,
      wait_ms=16.0, round_rows=64)
    U(tab[1], h2d_ms=11.0, conv_ms=1.3, comp_ms=4.0, experts=38, lookups=3000, res_ms=65.0, tokens=64 * WINDOWS, chunk_rows=64,
      wait_ms=9.0, windows=WINDOWS)
    U(tab[2], h2d_ms=8.0, conv_ms=0.9, comp_ms=3.0, experts=27, lookups=2500, res_ms=51.0, tokens=64 * WINDOWS, chunk_rows=64,
      wait_ms=7.0, windows=WINDOWS)
    # round 9: 8960 rows, stream-all
    U(tab[0], h2d_ms=925.3, conv_ms=111.5, comp_ms=445.2, experts=7299, lookups=900000, res_ms=125.0, tokens=T * WINDOWS, chunk_rows=T,
      wait_ms=9.9, round_rows=T)
    U(tab[1], h2d_ms=398.3, conv_ms=49.6, comp_ms=177.2, experts=1457, lookups=154921, res_ms=447.4, tokens=T * WINDOWS, chunk_rows=T,
      wait_ms=0.2, windows=WINDOWS)
    U(tab[2], h2d_ms=380.0, conv_ms=49.0, comp_ms=175.0, experts=1418, lookups=150000, res_ms=440.0, tokens=T * WINDOWS, chunk_rows=T,
      wait_ms=0.2, windows=WINDOWS)
    return tab


def _terms(tab, overlap=0.0):
    bal = PB.PfBal(cuda=False, emit=lambda line: None, rt_on=False, copy_mode="stall", dense_overlap=overlap)
    return bal.terms(tab, T, None)


def test_the_stall_of_a_64_row_round_no_longer_prices_an_8960_row_window(monkeypatch):
    tab = _rates()
    t = _terms(tab)
    peer_measured = (49.6 + 177.2) / 1457                     # 0.156 ms per cold expert, convert + compute
    assert abs(t.per_expert[1] - peer_measured) / peer_measured < 0.25, t.per_expert
    assert abs(t.per_expert[2] - (49.0 + 175.0) / 1418) / ((49.0 + 175.0) / 1418) < 0.25
    host_measured = (111.5 + 445.2) / 7299                    # 0.076
    assert abs(t.per_expert[0] - host_measured) / host_measured < 0.25
    # the Notaus: the old fold from every round carries the 64-row exposure into the big window (formb227: 0.47 against 0.156)
    monkeypatch.setenv("FLLIPER_FORMHP_PFBAL_STALL_FIX", "0")
    old = _terms(_rates())
    assert old.per_expert[1] > 2.0 * peer_measured, old.per_expert
    assert t.per_expert[1] < 0.6 * old.per_expert[1]


def test_the_stall_fix_defaults_on_and_the_peer_wave_to_64(monkeypatch):
    assert PC.stall_fix_on() and PC.peer_wave() == 64
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_COLD_WAVE", "0")
    assert PC.peer_wave() == 32                    # 0 = follow the host's wave
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_COLD_WAVE", "96")
    assert PC.peer_wave() == 96


def _window_split(caps, overlap=0.46):
    tab = _rates()
    t = _terms(tab, overlap)
    rows = list(range(212))                                  # ~ (7299 + 1457 + 1418) / 48 cold experts a window
    cost = lambda c, r: t.per_expert[c]                      # noqa: E731
    out, fin = PB.waterfill(rows, t.fixed, cost, caps, probe=1)
    return out, fin


def test_the_booked_peer_ring_lets_the_water_level_be_reached_and_cuts_the_hosts_branch():
    """With the measured prices and the round's dense overlap (0.46) the level of the window is n ~ 51 cold experts a 3080 (host fixed
    carries 0.46 x dense): the ring of 32 sits below it (cap_bound), 64 holds it. The hosts branch of the window falls ~14 % (the
    chunk ~7 %: the rest of the 3080s' wait is the host's own, not overlapped dense, which no split moves)."""
    big = 10 ** 6
    out32, fin32 = _window_split([big, 32, 32])
    out64, fin64 = _window_split([big, 64, 64])
    out96, fin96 = _window_split([big, 96, 96])
    assert len(out32[1]) == 32 and len(out32[2]) == 32             # cap_bound: the level asks for more than the ring
    assert 45 <= len(out64[1]) <= 60 and 45 <= len(out64[2]) <= 60  # the level, below the new cap
    assert (len(out96[1]), len(out96[2])) == (len(out64[1]), len(out64[2]))   # a bigger ring changes nothing once the level is reached
    assert fin64[0] <= 0.88 * fin32[0], (fin32, fin64)
    assert max(fin64) / min(fin64) < 1.15                          # the cards end together at 64; at 32 the host is the late one
    assert fin32[0] > 1.15 * min(fin32[1:])
    share32 = 100.0 * (len(out32[1]) + len(out32[2])) / 212
    share64 = 100.0 * (len(out64[1]) + len(out64[2])) / 212
    assert share32 < 31 and share64 > share32 + 8
    # the full dense inside the windows (a wavefront of more ranges) lifts the level to ~73: the ring of 96 pays then
    o64, f64 = _window_split([big, 64, 64], overlap=1.0)
    o96, f96 = _window_split([big, 96, 96], overlap=1.0)
    assert len(o64[1]) == 64 and len(o96[1]) > 64 and f96[0] < f64[0]


def test_the_plan_books_the_ring_it_asks_for(monkeypatch):
    from flliper.srt import formhp_plan as P

    monkeypatch.setenv("FLLIPER_FORMHP_PEER_COLD_WAVE", "32")
    b32 = P.peer_cold_ring_mib()
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_COLD_WAVE", "64")
    b64 = P.peer_cold_ring_mib()
    assert b64 == pytest.approx(2.0 * b32)
    assert 240 < (b64 - b32) < 330                       # ~ +253 MiB per 3080 at the NVFP4 expert bytes


def test_the_pfbal_line_names_the_balance(monkeypatch):
    lines = []
    bal = PB.PfBal(cuda=False, emit=lines.append, rt_on=False, copy_mode="stall", dense_overlap=0.0)
    tab = _rates()
    tab[1, PC.ST_CAP] = tab[2, PC.ST_CAP] = 64
    tab[1, PC.ST_M_N] = tab[2, PC.ST_M_N] = 1
    tab[1, PC.ST_M_RES], tab[1, PC.ST_M_COLD] = 447.0, 227.0
    tab[2, PC.ST_M_RES], tab[2, PC.ST_M_COLD] = 440.0, 224.0
    line = bal.end_round(round_no=9, tokens=T, wall_ms=1870.0, mode="stream_all", split={"host": 4000, "peer1": 3000, "peer2": 3000},
                         resident={"host": 6, "peer1": 154, "peer2": 152}, host_meas_ms=690.0, host_ingress_ms=0.0, rates=tab,
                         blob_bytes=2_764_824, peers_cold_room=64)
    assert "pfbal2=peer_wave:64,stall_fix:on,peer_busy_pct:36/36,peer_cap:64/64,peer_cold_pct:60.0" in line


# -- a copy that runs beside the card's work costs nothing ------------------------------------------------------------------------------------------------------------------------------------
#: the 422B's pass 709 (nacht79, 28.12., 11 111 rows, 36 windows): (cold experts, ms of their copies, of their computing, of the card's own experts, MiB aside: the most a window stages there)
PASS_709 = {1: (1255, 620.0, 615.0, 1862.6, 36), 2: (1259, 620.0, 618.0, 1840.4, 36), 3: (502, 1173.3, 606.3, 1562.6, 16), 4: (513, 1160.0, 600.0, 1482.3, 16)}


def _pass_709(cap=None, copy_v100=None):
    tab = np.zeros((5, PC.N_ST), dtype=np.float64)
    PC.RateModel.update(tab[0], h2d_ms=2072.4, conv_ms=3.4, comp_ms=517.6, experts=3481, lookups=568000, res_ms=373.0, tokens=11111 * 36, chunk_rows=11111, wait_ms=291.0, round_rows=11111)
    for c, (n, copy, comp, own, most) in PASS_709.items():
        copy = copy if copy_v100 is None or c < 3 else copy_v100 * n
        PC.RateModel.update(tab[c], h2d_ms=copy, conv_ms=13.6, comp_ms=comp, experts=n, lookups=39000, res_ms=own, tokens=11111 * 36, chunk_rows=11111, wait_ms=0.4, windows=36)
        tab[c, PC.ST_CAP] = most if cap is None else cap[c]
    return PB.PfBal(cuda=False, emit=lambda line: None, rt_on=False, dense_overlap=0.55).terms(tab, 11111, None)


def test_the_copies_of_a_v100_that_run_beside_its_work_are_not_charged(monkeypatch):
    """The split priced 502 experts on the V100 with 3.6 ms each and the card with 3 387 ms; it was through after 2 137."""
    t = _pass_709()
    for c, (n, _copy, comp, own, _most) in PASS_709.items():
        took = own + comp + 13.6
        assert 36 * t.fixed[c] + n * t.per_expert[c] == pytest.approx(took, rel=0.02), c
    assert 1.1 < t.per_expert[3] < 1.3
    monkeypatch.setenv(PB.COPY_HIDES_ENV, "0")
    old = _pass_709()
    assert old.per_expert[3] == pytest.approx(3.57, abs=0.05) and old.per_expert[1] == t.per_expert[1]      # as it was, and never for a card whose link is not slow


def test_a_copy_the_window_cannot_hide_is_charged_with_what_is_left_of_it(monkeypatch):
    """The V100 with two lanes: 5.1 ms an expert. A window of 16 takes 82 ms to copy and works 62; the card is priced for the copy then, at the most it stages."""
    t = _pass_709(copy_v100=5.1)
    n, comp, own = 16, 606.3 / 502 + 13.6 / 502, 1562.6 / 36
    assert t.per_expert[3] == pytest.approx(5.1 - own / n, abs=0.02)
    assert t.fixed[3] + n * t.per_expert[3] == pytest.approx(n * 5.1, abs=0.5)                                # exactly the copies' time where the ring is full
    assert _pass_709(copy_v100=5.1, cap={1: 36, 2: 36, 3: 32, 4: 32}).per_expert[3] > t.per_expert[3]          # more of them a window: less of each is hidden
    assert _pass_709(copy_v100=5.1, cap={1: 36, 2: 36, 3: 0, 4: 0}).per_expert[3] == pytest.approx(5.1, abs=0.02)      # nobody said how many it stages: behind the experts' own computing alone
    assert PB.late_copy_ms(2.0, 40.0, 1.2, 16) == 0.0 and PB.late_copy_ms(5.1, 0.0, 1.0, 16) == pytest.approx(4.1)
    monkeypatch.setenv(PB.COPY_HIDES_ENV, "off")
    assert PB.late_copy_ms(2.0, 40.0, 1.2, 16) == 2.0


def test_more_places_on_the_partners_take_the_experts_off_the_main_card():
    """184 streamed experts a window: with rings of 36 and 16 the 5090 keeps 80 of them, with 48 and 24 fewer than 45, and the window ends earlier."""
    big, got = 10 ** 6, {}
    for name, caps in (("36/16", [big, 36, 36, 16, 16]), ("48/24", [big, 48, 48, 24, 24])):
        t = _pass_709(cap=dict(enumerate(caps)))
        fixed, per = [1326.1 / 36] + list(t.fixed[1:]), [0.7948] + list(t.per_expert[1:])                       # (the 5090's as the log has them: its dense layers are not in this table)
        out, fin = PB.waterfill(list(range(184)), fixed, lambda c, r: per[c], caps, probe=1)
        got[name] = (len(out[0]), max(fin))
    assert got["36/16"][0] == 80 and got["48/24"][0] <= 60 and got["48/24"][1] < 0.85 * got["36/16"][1], got

