"""ds41-1227: what a prompt pass of DeepSeek-V4.1 taught the split of the experts in host RAM (start 29, 5 985 tokens a pass).

  * a range's hand-over inside a window is no lateness of the partner cards: counted as theirs, the first wide pass learnt a round trip of 85 ms a window and the next one sent 5 202 of 6 129 experts to
    the 5090 (4.9 s instead of 3.7; starts 31 and 32 the same: 5.7 and 8.7 s);
  * a rate per row and layer divides by the rows that were walked: the model's upper blocks skip rows;
  * a prediction from the seeds is no sample of the partners' price scale; the guard against absurd prices knows how large an expert is;
  * the CPU's part of a window goes to its worker before this card's own experts are launched; a worker that does not start is named at the join, no lookup is lost;
  * a ring with fewer slots than a window has sub-chunks gets the next request as soon as a slot is free, not behind this card's launches;
  * a window without a row that counts passes the whole protocol.
"""

from __future__ import annotations

import os
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("FLLIPER_FORMHP_PFHYB_WAIT_MEASURED", "0")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

import formhp_wp11_kit as kit
import test_formhp_peercold_1026 as pcold
import test_formhp_pfhyb_1027 as hyt
import test_formhp_pfovl_1026 as ov
from test_formhp_pfhyb_1027 import rig_factory  # noqa: F401 -- the fixture

from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_pfbal as PB
from flliper.srt.layers.moe import formhp_pfhyb as HY
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _bal(**kw):
    kw.setdefault("emit", lambda line: None)
    return PB.PfBal(cuda=False, rt_on=True, copy_mode="stall", dense_overlap=0.0, hostside=False, **kw)


def _end(bal, tab, tokens=5985, split=None):
    return bal.end_round(round_no=1, tokens=tokens, wall_ms=100.0, mode="stream_all", split=split or {"host": 200, "peer1": 300, "peer2": 300}, resident={"host": 10, "peer1": 47, "peer2": 64},
                         host_meas_ms=10.0, host_ingress_ms=1.0, rates=tab, blob_bytes=11_106_816, peers_cold_room=0)


def _table(measured=True):
    tab = PC.RateModel().table()
    tab[:, PC.ST_M_N], tab[:, PC.ST_N] = 0.0, 1.0 if measured else 0.0
    return tab


# ---- the hand-over -----------------------------------------------------------------------------------------------------------------------------
def test_a_hand_over_is_no_lateness_of_the_partners():
    """Own work 30 ms, the last partial 100 ms later; 85 of them this card handed the first range its rows (the CPU's part, the range's next dense)."""
    tab = _table()
    for hand, late in (((), 100.0), ([(0.035, 0.120)], 15.0), ([(0.035, 0.055), (0.060, 0.125)], 15.0)):
        bal = _bal()
        for layer in range(20):
            bal.window(layer, 0.0, 0.030, 0.130, [30.0, 25.0, 25.0], 0.0, bal.terms(tab, 5985, None, rt_T=0.0), hand=hand)
        _end(bal, tab)
        got = bal.last["update"]
        assert got["late_ms"] == pytest.approx(20 * late) and bal.est.rt(5985) == pytest.approx(30.0 + late - 25.0), hand


def test_a_wavefront_marks_its_hand_over(rig_factory, monkeypatch):  # noqa: F811
    seen = []
    orig = PB.PfBal.window
    monkeypatch.setattr(PB.PfBal, "window", lambda self, *a, **k: seen.append((a[1:4], k["hand"])) or orig(self, *a, **k))
    r, _calls = hyt._hyb_rig(rig_factory, True)
    r.host.prefillclock.emit = lambda line: None
    r.host.peer_cold.bal = _bal()
    x = ov.tokens(40)
    ov.wavefront(r, ov.make_toy(r), x, r.host.a_rows(40))
    cut = len(seen)
    ov.sequential(r, ov.make_toy(r), x, [0])
    r.close()
    assert cut == kit.L and len(seen) == 2 * kit.L
    for (m0, own, coll), hand in seen[:cut]:
        assert len(hand) == 1 and own <= hand[0][0] <= hand[0][1] <= coll                                # (inside what was counted as the partners')
    assert all(not hand for _m, hand in seen[cut:])                                                      # (one range: none)


# ---- the rates ---------------------------------------------------------------------------------------------------------------------------------
def _pass(rig, rows):
    """One prompt pass whose layers walk ``rows``: exact against the dense reference."""
    rnd = rig.host.round_no
    for layer, T in enumerate(rows):
        h, (ids, w) = kit.make_h(rnd, layer, T), kit.make_route(rnd, layer, T)
        out = rig.host.moe_forward(layer, h, ids, w, shared_out=kit.shared_out(rig.W, h))
        assert torch.equal(out.float(), kit.dense_reference(rig.W, layer, h, ids, w).to(kit.DT).float()), (rnd, layer)


def test_a_rate_divides_by_the_rows_that_were_walked(rig_factory, monkeypatch):  # noqa: F811
    rig = rig_factory()
    pcold._wire(rig)
    rig.host.prefillclock.emit = lambda line: None
    pc, asked, dense = rig.host.peer_cold, [], []
    pc.bal = _bal()
    monkeypatch.setattr(PC.RateModel, "update", staticmethod(lambda row, **k: asked.append((k["tokens"], k["chunk_rows"], k.get("round_rows")))))
    monkeypatch.setattr(pc.bal, "note_dense", lambda ms, tokens, layers: dense.append((tokens, layers)))
    rows = [40, 40, 12, 12][: kit.L]
    _pass(rig, rows)
    _pass(rig, [40] * kit.L)
    rig.close()
    full = 40 * kit.L
    assert sorted(a[0] for a in asked) == [sum(rows)] * 3 + [full] * 3                                    # (this card and both partners)
    assert dense == [(40, sum(rows) / 40), (40, kit.L)]


def test_a_prediction_from_the_seeds_is_no_sample_of_the_price_scale():
    bal, tab = _bal(), _table(measured=False)

    def one(meas):
        tm = bal.terms(tab, 5985, None, rt_T=0.0)
        if meas is not None:
            for c in (PC.CARD_P1, PC.CARD_P2):
                tab[c, PC.ST_M_TOK], tab[c, PC.ST_M_RES], tab[c, PC.ST_M_COLD] = 5985, 0.4 * meas, 0.6 * meas
                tab[c, PC.ST_M_N] += 1
        for layer in range(20):
            bal.window(layer, 0.0, 0.01, 0.01, [10.0, 20.0, 20.0], 0.0, tm)
        return _end(bal, tab)

    one(None)                                                # priced by the seeds (another model's) ...
    tab[:, PC.ST_N] = 1.0
    line = one(3200.0)                                       # ... 8 times too low: the rates were measured in that round, nothing is left for the scale
    assert bal.peer_scale[1:3] == [1.0, 1.0] and "peer1:1.000(r=-,n=0)" in line
    one(440.0)                                               # the next prediction (400 ms) came from measured rates: 1.1 times
    assert bal.peer_scale[1] == pytest.approx(1.0 + PB.PEER_WALL_EWMA * 0.1) and bal.peer_scale_n[1] == 1


def _board(cards=5):
    sh = types.SimpleNamespace(stats=np.zeros((cards, PC.N_ST)), n_cards=cards)
    return sh, PC.RateModel(sh, cards)


def test_a_rate_nobody_measured_is_none_of_zero():
    """Start 33: a question of 20 tokens measured the V100s' copies, their residents stayed 0 on the board and went into the first long prompt's split for nothing: 47 ms foretold, 469 taken, and the price
    scale learnt from the ratio stood at 3 for the prompts behind it."""
    sh, rates = _board()
    seeds = rates.table()
    PC.RateModel.update(sh.stats[3], h2d_ms=106.0, conv_ms=10.0, comp_ms=7.0, experts=52, lookups=300, res_ms=30.0, tokens=20 * 40, chunk_rows=20, wait_ms=0.0, windows=40)
    t = rates.table()
    assert t[3, PC.ST_H2D] == pytest.approx(106 / 52) and t[3, PC.ST_CONV] == pytest.approx(10 / 52)                 # what it measured
    assert t[3, PC.ST_RES] == seeds[3, PC.ST_RES] > 0 and t[3, PC.ST_CET] == seeds[3, PC.ST_CET] > 0                  # what it could not
    bal = _bal()
    tm = bal.terms(t, 5985, None, rt_T=0.0)
    assert tm.fixed[3] == pytest.approx(seeds[3, PC.ST_RES] * 5985) and tm.seeded == (True,) * 5
    for c, res in ((0, 375.0), (1, 532.0), (2, 560.0), (3, 357.0), (4, 381.0)):                                       # the first wide pass: every card
        PC.RateModel.update(sh.stats[c], h2d_ms=400.0, conv_ms=1.0, comp_ms=110.0, experts=160, lookups=9000, res_ms=res, tokens=120_000, chunk_rows=5985, wait_ms=5.0, windows=20)
    t = rates.table()
    assert t[4, PC.ST_RES] == pytest.approx(381 / 120_000) and bal.terms(t, 5985, None, rt_T=0.0).seeded == (False,) * 5


def test_what_the_seeds_foretold_teaches_neither_the_scale_nor_the_price_of_an_expert(monkeypatch):
    from flliper.srt import formhp_rtsplit as RT

    monkeypatch.setattr(RT, "LARGE_WORK", [])
    sh, rates = _board()
    bal = _bal()
    split = {"host": 640, "peer1": 320, "peer2": 320, "peer3": 160, "peer4": 160}

    def one(rnd, work):
        tab = rates.table()
        tm = bal.terms(tab, 5985, None, rt_T=0.0)
        fin = [tm.fixed[c] + tm.per_expert[c] * split["host" if c == 0 else f"peer{c}"] / 20 for c in range(5)]
        for layer in range(20):
            bal.window(layer, 0.0, 0.01, 0.01, fin, 0.0, tm)
        RT.LARGE_WORK.append((rnd, {c - 1: work for c in range(1, 5)}))
        bal.end_round(round_no=rnd, tokens=5985, wall_ms=100.0, mode="stream_all", split=split, resident={"host": 10}, host_meas_ms=10.0, host_ingress_ms=1.0, rates=tab, blob_bytes=11_106_816, peers_cold_room=0)
        for c in range(5):                                       # what the pass took: 20 ms of residents a window, 160 or 320 experts at 0.7 ms
            n = split["host" if c == 0 else f"peer{c}"]
            PC.RateModel.update(sh.stats[c], h2d_ms=2.0 * n, conv_ms=0.1 * n, comp_ms=0.6 * n, experts=n, lookups=9000, res_ms=400.0, tokens=20 * 5985, chunk_rows=5985, wait_ms=0.0, windows=20)
        return fin

    PC.RateModel.update(sh.stats[3], h2d_ms=106.0, conv_ms=10.0, comp_ms=7.0, experts=52, lookups=300, res_ms=30.0, tokens=800, chunk_rows=20, windows=40)
    assert one(1, 70.0)[3] < 8.0                                 # (the seeds': another model's)
    fin = one(2, 0.0)                                            # reads what pass 1 took, eight times what had been foretold
    assert bal.peer_scale == [1.0] * 5 and bal.work_extra == [0.0] * 5
    assert fin[3] == pytest.approx(20.0 + 8 * (0.1 + 0.6), rel=0.03)                                                   # (a copy as fast as every partner's hides behind the work; the short question still
                                                                                                                       #  weighs in the mean of its conversions)
    one(3, fin[3] + 16.0)                                        # its own clock says 16 ms a window more than a price of measured rates
    assert max(abs(v - 1.0) for v in bal.peer_scale) < 0.05
    assert bal.work_extra[3] == pytest.approx(PB.WORK_EWMA * 16.0 / 8, rel=0.05)


def test_the_windows_a_card_had_experts_in_are_the_ones_that_count(rig_factory, monkeypatch):  # noqa: F811
    """120 experts in the 20 wide windows of a pass are 6 a window; over its 40 windows, half of them empty, they were 3: too few to measure by, and the card's price froze."""
    rig = rig_factory()
    pcold._wire(rig)
    rig.host.prefillclock.emit = lambda line: None
    seen = []
    monkeypatch.setattr(PC.RateModel, "update", staticmethod(lambda row, **k: seen.append((k.get("windows"), k["experts"]))))
    own = {}
    for rank, peer in rig.peers.items():
        begin = peer.cold.rows_of
        peer.cold.rows_of = lambda layer, seq, begin=begin, rank=rank: own.setdefault((rank, layer), begin(layer, seq))
    _pass(rig, [40] * kit.L)
    rig.close()
    want = sorted((sum(1 for (r, _l), rows in own.items() if r == rank and rows), sum(len(rows) for (r, _l), rows in own.items() if r == rank)) for rank in rig.peers)
    assert sorted(x for x in seen if x[0] is not None) == [((w or kit.L), n) for w, n in want]


def test_the_guard_knows_how_large_an_expert_is():
    tab = _table()
    tab[PC.CARD_HOST, PC.ST_CET] = 5.1567e-05                # start 29: 0.31 ms for an expert of 11.1 MB at 5 985 rows, 26 times the seed
    small, large = _bal(), _bal()
    large.blob_bytes = 11_106_816
    a, b = small.terms(tab, 5985, None, rt_T=0.0), large.terms(tab, 5985, None, rt_T=0.0)
    assert b.per_expert[0] - a.per_expert[0] == pytest.approx((5.1567e-05 - PB.SEED_CET_MS[0]) * 5985) and not large.guarded
    tab[PC.CARD_HOST, PC.ST_CET] = 5.1567e-05 * 8
    assert large.terms(tab, 5985, None, rt_T=0.0).per_expert[0] == pytest.approx(a.per_expert[0]) and large.guarded


# ---- the CPU's part ----------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ahead", ["1", "0"])
def test_the_cpus_part_is_handed_over_before_this_cards_own_experts(rig_factory, monkeypatch, ahead):  # noqa: F811
    monkeypatch.setenv("FLLIPER_FORMHP_PFHYB_AHEAD", ahead)
    rig, calls = hyt._hyb_rig(rig_factory, True)
    order, submit, own = [], HY.submit_cpu, rig.host.host_experts
    monkeypatch.setattr(HY, "submit_cpu", lambda fn: order.append("cpu") or submit(fn))
    rig.host.host_experts = lambda *a, **k: order.append("own") or own(*a, **k)
    rig.forward(12)                                          # exact against the dense reference
    rig.close()
    assert calls and rig.host.peer_cold.hyb.fallbacks == 0 and order.count("cpu") == kit.L
    first = [order[i + 1: i + 2] for i, what in enumerate(order) if what == "cpu"] if ahead == "1" else [order[i - 1: i] for i, what in enumerate(order) if what == "cpu"]
    assert first == [["own"]] * kit.L and order[0] == ("cpu" if ahead == "1" else "own")


def test_a_worker_that_does_not_start_is_named_at_the_join(rig_factory, monkeypatch):  # noqa: F811
    rig, calls = hyt._hyb_rig(rig_factory, True)

    def none(fn):
        raise RuntimeError("no thread (test)")

    monkeypatch.setattr(HY, "submit_cpu", none)
    rig.forward(12)                                          # exact: this card streamed what the CPU should have computed
    rig.close()
    assert not calls and rig.host.peer_cold.hyb.fallbacks == kit.L


# ---- the ring ----------------------------------------------------------------------------------------------------------------------------------
def test_a_flat_ring_sends_the_next_request_between_this_cards_launches(rig_factory, monkeypatch):  # noqa: F811
    """Three sub-chunks through two slots a partner (FLLIPER_FORMHP_PF_XCHG_DEPTH=2): the third went out behind the first collect, i.e. behind all of this card's launches of the window."""
    rig, _calls = hyt._hyb_rig(rig_factory, False)
    ex, own, order = rig.host.exchange, rig.host.host_experts, []
    put = ex.place_request_chunk
    assert ex.geometry.buffer_depth == 2 and len(list(fw.plan_chunks(21, ex.geometry.prefill_sub_chunk_rows))) == 3

    def launch(*a, **k):
        time.sleep(0.05)                                     # (the partners answer the first one meanwhile)
        order.append("own")
        return own(*a, **k)

    rig.host.host_experts = launch
    monkeypatch.setattr(ex, "place_request_chunk", lambda peer, h, ids, w, r, layer, k, *a, **kw: order.append((layer, k, peer)) or put(peer, h, ids, w, r, layer, k, *a, **kw))
    rig.forward(21)                                          # exact against the dense reference
    rig.close()
    behind = {what: order[:i].count("own") - 3 * what[0] for i, what in enumerate(order) if what != "own"}
    assert {k for _l, k, _p in behind} == {0, 1, 2} and all(n == 0 for (_l, k, _p), n in behind.items() if k < 2)
    assert all(n <= 1 for (_l, k, _p), n in behind.items() if k == 2), behind
    assert rig.host.eager_puts == 2 * kit.L


# ---- the window nobody reads -------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("wide_from,hyb", [(1, True), (1, False), (30, True)])
def test_an_empty_window_passes_the_whole_protocol(rig_factory, monkeypatch, wide_from, hyb):  # noqa: F811
    """``wide_from`` = 30: the empty windows are routed ones, as on the rig (their experts in host RAM would be split by what the rows ask for)."""
    rig, _calls = hyt._hyb_rig(rig_factory, hyb)
    host, stream = rig.host, rig.host.cold_stream
    stream.stream_all_min = host.peer_cold.stream_all_min = wide_from
    stream.all_rows = lambda layer, n, count=False: list(range(n))
    heat, share, ends = [], [], []
    stream.policy = types.SimpleNamespace(observe=lambda T, routed, live, layer=None: share.append(T), f_of=lambda T: 0.5, end_round=lambda: ends.append(host.idle_window))
    host.observe = types.SimpleNamespace(prefill_counts=lambda layer, c: heat.append(layer), counts=lambda layer, c: heat.append(layer), num_experts=kit.E)
    host.prefillclock.emit = lambda line: None
    host.peer_cold.bal = _bal()
    monkeypatch.setattr(fw, "get_formhp_host_runtime", lambda: host)
    seen, body = [], host._window
    host._window = lambda layer, h, *a, **k: seen.append((layer, int(h.shape[0]), body(layer, h, *a, **k))) or seen[-1][2]
    for _ in range(2):
        rnd = host.round_no
        for layer in range(kit.L):
            if layer < 2:
                h, (ids, w) = kit.make_h(rnd, layer, 40), kit.make_route(rnd, layer, 40)
                out = host.moe_forward(layer, h, ids, w, shared_out=kit.shared_out(rig.W, h))
                assert torch.equal(out.float(), kit.dense_reference(rig.W, layer, h, ids, w).to(kit.DT).float())
            else:
                fw.formhp_host_idle(layer, kit.H, kit.K, "cpu", kit.DT)
        assert host.round_no == rnd + 1 and not host.idle_window
    empty = [(n, out) for layer, n, out in seen if layer >= 2]
    assert len(empty) == 2 * (kit.L - 2) and all(n == fw.IDLE_WINDOW_ROWS and not bool(out.any()) for n, out in empty)
    assert sorted(heat) == [0, 0, 1, 1] and fw.IDLE_WINDOW_ROWS not in share                               # (nobody learns from a window without rows)
    assert ends == [True, True]                                                                            # (a pass ends in its last window, and that one is empty here)
    heat.clear()
    rig.forward(12)
    assert sorted(heat) == list(range(kit.L))
    host.observe = None
    rig.forward(3)                                           # a decode round behind it
    rig.close()
