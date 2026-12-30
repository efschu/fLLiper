# SPDX-License-Identifier: Apache-2.0
"""formhp-peerwall-1028: the 3080s' PRICE SCALE in the prefill split (FORMHP-PFBAL ``peer_wall_scale=``).

nf_68: the 3080s' time over the split's prediction 1.63 (best-value boot) / 1.47 (formb154), ~1450 instead of ~300 cold
experts per 3080 and chunk since pfsmall, the 5090 waiting 690 ms (504) in the collect. Each 3080 now carries a factor on its
resident and per-expert terms: EWMA of its measured SM ms of a round (board ``ST_M_RES + ST_M_COLD``) over the split's
prediction of the same terms (window finish minus the priced round trip), within [1, 3], start 1; rt stays as learnt.

Pinned here (CPU only, one file, plain pytest, never -n):

  * start: scale 1, the terms identical to the switch off, the line names ``peer1:1.000(r=-,n=0)``;
  * a 3080 measured 1.5x its prediction -> the next solve gives it fewer cold experts (red on the old code: same split);
  * bounds: a 10x ratio stops at 3, a 0.2x ratio never goes below 1;
  * gates: a round under MIN_RATE_ROWS rows / under MIN_RATE_EXPERTS cold experts, or a board row of another round (rows do
    not match), is no sample; a board row seen once is folded once;
  * rt is not scaled; FLLIPER_FORMHP_PF_PEER_WALL_SCALE=0 -> the old terms, ``peer_wall_scale=off``.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_pfbal as PB
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

T = 2048
LAYERS = 8
ROWS = list(range(4000))
CAPS = [1 << 30, 1500, 1500]
RT = 1.0


def _bal(**kw):
    kw.setdefault("emit", lambda line: None)
    return PB.PfBal(cuda=False, rt_on=True, copy_mode="stall", dense_overlap=0.0, hostside=False, **kw)


def _solve(bal, tab):
    """One stream-all window: terms -> waterfill; (terms, split, finish per card)."""
    tm = bal.terms(tab, T, None, rt_T=RT)
    split, fin = PB.waterfill(ROWS, tm.fixed, tm.cost, CAPS)
    return tm, split, fin


def _round(bal, tab, round_no, *, tokens=T, meas_factor=None, split_override=None):
    """A round of LAYERS identical windows (the host's marks: own 10 ms, no late); with ``meas_factor`` the board already
    carries each 3080's measurement of the PREVIOUS round = factor x that round's predicted SM ms (bal._pw_pending)."""
    tm, split, fin = _solve(bal, tab)
    if meas_factor is not None:
        for c in (PC.CARD_P1, PC.CARD_P2):
            prev_rows, _, prev_pred = bal._pw_pending[c][-1]
            tab[c, PC.ST_M_TOK] = prev_rows
            tab[c, PC.ST_M_RES] = 0.25 * meas_factor * prev_pred
            tab[c, PC.ST_M_COLD] = 0.75 * meas_factor * prev_pred
            tab[c, PC.ST_M_N] += 1
    for layer in range(LAYERS):
        bal.window(layer, 0.0, 0.010, 0.010, fin, tm.rt, tm)
    counts = split_override or {"host": len(split[0]), "peer1": len(split[1]), "peer2": len(split[2])}
    line = bal.end_round(round_no=round_no, tokens=tokens, wall_ms=100.0, mode="stream_all", split=counts,
                         resident={"host": 16, "peer1": 140, "peer2": 140}, host_meas_ms=10.0, host_ingress_ms=1.0,
                         rates=tab, blob_bytes=1 << 20, peers_cold_room=0)
    return split, fin, line


def _table():
    tab = PC.RateModel().table()
    tab[:, PC.ST_M_N] = 0.0
    tab[:, PC.ST_N] = 1.0        # (measured prices: one from the seeds is no sample, ds41-1227)
    tab[:, PC.ST_CONV] = PB.SEED_CONV_MS
    tab[:, PC.ST_CET] = PB.SEED_CET_MS
    return tab


# ---------------------------------------------------------------------------------------------------------------------
def test_start_scale_one_terms_identical_to_off_and_named_on_the_line():
    tab = _table()
    on, off = _bal(), _bal(peer_wall=False)
    assert on.peer_wall_on and on.peer_scale == [1.0, 1.0, 1.0]
    a, b = on.terms(tab, T, None, rt_T=RT), off.terms(tab, T, None, rt_T=RT)
    assert a.fixed == b.fixed and a.per_expert == b.per_expert
    _, _, line = _round(on, tab, 1)
    assert "peer_wall_scale=peer1:1.000(r=-,n=0),peer2:1.000(r=-,n=0)" in line


def test_peer_measured_one_and_a_half_times_its_prediction_gets_fewer_cold_experts():
    """RED on the old code: the 3080 ran 1.5x what the split priced, the next solve still handed it the same rows."""
    tab = _table()
    bal = PB.PfBal(cuda=False, emit=lambda line: None, rt_on=True, copy_mode="stall", dense_overlap=0.0, hostside=False)
    split1, _, _ = _round(bal, tab, 1)
    assert len(split1[PC.CARD_P1]) >= PC.MIN_RATE_EXPERTS
    _, _, line = _round(bal, tab, 2, meas_factor=1.5)
    _, split3, _ = _solve(bal, tab)
    for c in (PC.CARD_P1, PC.CARD_P2):
        assert bal.peer_scale[c] == pytest.approx(1.0 + PB.PEER_WALL_EWMA * 0.5)  # EWMA of 1.5 from 1.0
        assert bal.peer_ratio[c] == pytest.approx(1.5)
        assert len(split3[c]) < len(split1[c]), (c, len(split1[c]), len(split3[c]))
    assert len(split3[PC.CARD_HOST]) > len(split1[PC.CARD_HOST])
    assert "peer_wall_scale=peer1:1.150(r=1.50,n=1),peer2:1.150(r=1.50,n=1)" in line
    # the host's price never moves
    assert bal.peer_scale[PC.CARD_HOST] == 1.0


def test_scale_bounded_to_one_and_three():
    tab = _table()
    bal = _bal()
    _round(bal, tab, 1)
    for k in range(2, 30):
        _round(bal, tab, k, meas_factor=10.0)
    assert bal.peer_scale[PC.CARD_P1] == pytest.approx(PB.PEER_WALL_MAX)
    assert bal.peer_scale_n[PC.CARD_P1] >= 20
    low = _bal()
    tab2 = _table()
    _round(low, tab2, 1)
    for k in range(2, 10):
        _round(low, tab2, k, meas_factor=0.2)
    assert low.peer_scale[PC.CARD_P1] == pytest.approx(PB.PEER_WALL_MIN)
    # from 3 an over-prediction pulls it down again (EWMA), never below 1
    for k in range(30, 40):
        _round(bal, tab, k, meas_factor=0.5)
    assert PB.PEER_WALL_MIN <= bal.peer_scale[PC.CARD_P1] < PB.PEER_WALL_MAX


def test_gates_small_round_few_experts_foreign_round_and_once_per_board_row():
    tab = _table()
    bal = _bal()
    _round(bal, tab, 1, tokens=PC.MIN_RATE_ROWS - 1)  # under the rate table's row gate
    _round(bal, tab, 2, meas_factor=2.0)
    assert bal.peer_scale_n[PC.CARD_P1] == 0 and bal.peer_scale[PC.CARD_P1] == 1.0
    few = {"host": 3990, "peer1": PC.MIN_RATE_EXPERTS - 1, "peer2": PC.MIN_RATE_EXPERTS - 1}
    _round(bal, tab, 3, split_override=few)  # this round: too few cold experts on the 3080s
    _round(bal, tab, 4, meas_factor=2.0)
    assert bal.peer_scale_n[PC.CARD_P1] == 0
    # the board row of a round the host has no prediction for (rows do not match): no sample
    _round(bal, tab, 5)
    tab[PC.CARD_P1, PC.ST_M_TOK] = T + 1
    tab[PC.CARD_P1, PC.ST_M_RES], tab[PC.CARD_P1, PC.ST_M_COLD] = 500.0, 500.0
    tab[PC.CARD_P1, PC.ST_M_N] += 1
    _round(bal, tab, 6)
    assert bal.peer_scale_n[PC.CARD_P1] == 0
    # one board row is folded once, however many rounds still read it
    _round(bal, tab, 7, meas_factor=2.0)
    n, sc = bal.peer_scale_n[PC.CARD_P1], bal.peer_scale[PC.CARD_P1]
    assert n == 1 and sc > 1.0
    _round(bal, tab, 8)
    _round(bal, tab, 9)
    assert bal.peer_scale_n[PC.CARD_P1] == 1 and bal.peer_scale[PC.CARD_P1] == sc


def test_round_trip_not_scaled_and_switch_off(monkeypatch):
    tab = _table()
    bal = _bal()
    bal.peer_scale = [1.0, 2.0, 2.0]
    on = bal.terms(tab, T, None, rt_T=RT)
    base = _bal(peer_wall=False).terms(tab, T, None, rt_T=RT)
    for c in (PC.CARD_P1, PC.CARD_P2):
        assert on.fixed[c] - RT == pytest.approx(2.0 * (base.fixed[c] - RT))  # residents x 2, rt as learnt
        assert on.per_expert[c] == pytest.approx(2.0 * base.per_expert[c])
    assert on.fixed[PC.CARD_HOST] == base.fixed[PC.CARD_HOST]
    assert on.per_expert[PC.CARD_HOST] == base.per_expert[PC.CARD_HOST]
    routed_on = bal.terms(tab, T, {1: 3.0}, rt_T=RT)
    routed_base = _bal(peer_wall=False).terms(tab, T, {1: 3.0}, rt_T=RT)
    assert routed_on.cost(PC.CARD_P1, 1) == pytest.approx(2.0 * routed_base.cost(PC.CARD_P1, 1))
    # the env switch: 0 = the old prices, the line says off
    monkeypatch.setenv("FLLIPER_FORMHP_PF_PEER_WALL_SCALE", "0")
    off = _bal()
    assert not off.peer_wall_on
    off.peer_scale = [1.0, 2.0, 2.0]  # even a stale factor is not applied
    assert off.terms(tab, T, None, rt_T=RT).per_expert == base.per_expert
    _round(off, tab, 1)
    _, _, line = _round(off, tab, 2, meas_factor=None)
    assert "peer_wall_scale=off" in line and off.peer_scale_n == [0, 0, 0]
