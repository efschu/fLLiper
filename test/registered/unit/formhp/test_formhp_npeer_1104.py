# SPDX-License-Identifier: Apache-2.0
"""formhp-npeer-1104: the partner cards generic for N (the rule 02.11.: 2x V100 are coming, up to 4
partners at the switch; a 2-peer assumption is a defect; altlast-2peer-literale-1104.md).

Two directions per module:
* 2 peers BEFORE == AFTER: the v2 board (host + two peers) keeps its layout, bytes, header and control-word indices; the split, the prefill
  balance and its line are the same (the module-by-module before/after run against the Paket-C sources is equiv_2peer.py in the job's tmp; here
  the v2 facts as golden values).
* 3 (and 4) peers as a stand-in: a versioned v3 board (VERSION_NPEER, header[4] = cards), every loop takes every peer, a board of another card
  count stops by name, and what is still two-peer (plan budgets, tier codes, zero-copy owner codes) refuses BY NAME.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.srt.layers.moe import formhp_pfbal as PB  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _layout(n_cards=None, L=2, R=8):
    lay = {"layers": L, "rows": R, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": 64}
    if n_cards is not None:
        lay["n_cards"] = n_cards
    return lay


class _E:
    def __init__(self):
        import torch

        self.gu, self.down, self.sg, self.su, self.sd = torch.zeros(96, dtype=torch.uint8), torch.zeros(40, dtype=torch.uint8), 1.0, 1.0, 1.0


# ----------------------------------------------------------------------------------------------------- board: v2 unchanged, v3 versioned
def test_the_v2_board_is_unchanged_no_n_cards_version_2_sixteen_control_words():
    lay = PC.ColdShare.layout_for({0: [_E() for _ in range(5)], 1: [_E() for _ in range(3)]})
    assert "n_cards" not in lay and PC.n_cards_of(lay) == 3
    sh = PC.create_local(lay)
    assert sh.n_cards == 3 and sh.stats.shape == (3, PC.N_ST) and sh.fail.shape == (2, 2, 2) and sh.zc_ctl.shape == (PC.ZC_CTL,)
    sh.publish({})
    assert (int(sh.header[0]), int(sh.header[1]), int(sh.header[4])) == (PC.MAGIC, PC.VERSION, 0) and sh.header_mismatch() == ""
    assert PC.lpt_assign.__defaults__ is not None and PB._prefer(3) == (1, 2, 0) and sh.peer_cards == (1, 2)


def test_a_three_peer_board_is_v3_with_a_row_per_card_and_a_control_block_per_seat():
    lay = PC.ColdShare.layout_for({0: [_E() for _ in range(5)]}, n_cards=4)
    assert lay["n_cards"] == 4
    sh = PC.create_local(lay)
    assert sh.stats.shape == (4, PC.N_ST) and sh.fail.shape == (3, 1, 2) and sh.zc_ctl.shape == (PC.ZC_CTL + 3 * PC.ZC_SEAT_WORDS,)
    assert lay["size"] >= PC.ColdShare.layout_for({0: [_E() for _ in range(5)]})["size"]
    sh.publish({})
    assert (int(sh.header[1]), int(sh.header[4])) == (PC.VERSION_NPEER, 4) and sh.header_mismatch() == ""
    assert sh.peer_cards == (1, 2, 3)


def test_a_board_of_another_card_count_stops_by_name_never_reads_shifted_rows():
    lay4 = _layout(4)
    v3 = PC.create_local(lay4)
    v3.publish({})
    v2_view = PC.ColdShare(v3.buf, _layout(), keep=v3.keep)              # a process that believes in host + two peers
    why = v2_view.header_mismatch()
    assert "version" in why and "3 cards" in why, why
    ex = PC.PeerColdExecutor(v2_view, 0, device="cpu", wave=8, stager=lambda layer, rows: (None, len(rows), 0))
    from flliper.srt.formhp_worker_forward import FormhpSequenceDisagreement

    with pytest.raises(FormhpSequenceDisagreement, match="board header"):
        ex.rows_of(0, 0)


def test_card_counts_outside_the_board_and_seats_outside_it_are_refused():
    for bad in (1, PC.MAX_CARDS + 1):
        with pytest.raises(ValueError):
            PC.n_cards_of({"n_cards": bad})
    sh = PC.create_local(_layout())
    with pytest.raises(ValueError, match="not on this board"):
        PC.PeerColdExecutor(sh, 2, device="cpu", wave=8, stager=lambda layer, rows: (None, len(rows), 0))
    sh4 = PC.create_local(_layout(4))
    ex = PC.PeerColdExecutor(sh4, 2, device="cpu", wave=8, stager=lambda layer, rows: (None, len(rows), 0))
    assert ex.card == 3 and sh4.stats[3, PC.ST_CAP] == 8


def test_control_words_v2_indices_and_v3_blocks_never_overlap():
    from flliper.srt.layers.moe import formhp_zc as Z

    assert [PC.zc_seat_word(s, w) for s in (0, 1) for w in range(4)] == [0, 2, Z.ZC_CTL_PEER_COMPUTE, Z.ZC_CTL_ARITH_SEAT,
                                                                       1, 3, Z.ZC_CTL_PEER_COMPUTE + 1, Z.ZC_CTL_ARITH_SEAT + 1]
    for n in (4, 5):
        idx = [PC.zc_seat_word(s, w, n) for s in range(n - 1) for w in range(4)]
        assert len(set(idx)) == len(idx) and min(idx) >= PC.ZC_CTL and max(idx) < PC.zc_ctl_words(n)
        assert Z.ZC_CTL_ARITH_HOST < PC.ZC_CTL                                # the host-wide word keeps its index
    with pytest.raises(IndexError):
        PC.zc_seat_word(2, 0, 3)


def test_zc_arith_and_peer_compute_land_in_each_seats_word():
    from flliper.srt.layers.moe import formhp_zc as Z

    sh3, sh4 = PC.create_local(_layout()), PC.create_local(_layout(4))
    out3 = Z.publish_zc_arith(sh3, host_a16=False)
    assert set(out3) == {"host", "seat0", "seat1"} and int(sh3.zc_ctl[Z.ZC_CTL_ARITH_SEAT + 1]) == out3["seat1"]
    out4 = Z.publish_zc_arith(sh4, host_a16=False)
    assert set(out4) == {"host", "seat0", "seat1", "seat2"} and int(sh4.zc_ctl[PC.zc_seat_word(2, PC.ZC_SEAT_ARITH, 4)]) == out4["seat2"]
    old = Z._SHARE
    try:
        Z._SHARE = sh4
        assert Z.publish_peer_compute(2, 120.0) and int(sh4.zc_ctl[PC.zc_seat_word(2, PC.ZC_SEAT_COMPUTE, 4)]) == 120000
        assert not Z.publish_peer_compute(3, 120.0)                          # no seat 3 on a 4-card board
    finally:
        Z._SHARE = old


def test_a_zc_seat_without_an_owner_code_goes_not_ready_by_name():
    import inspect

    from flliper.srt.layers.moe import formhp_zc as Z

    src = inspect.getsource(Z)
    assert Z.ZC_OWNER_SEATS == 4 and "if int(self.seat) >= ZC_OWNER_SEATS:" in src and "has no owner code in the zero-copy kernels" in src


# ----------------------------------------------------------------------------------------------------- split + balance with 3 / 4 peers
def test_lpt_assign_gives_a_third_peer_rows_and_prefers_every_peer_over_the_host_on_ties():
    rows = list(range(12))
    rates = np.full((4, 3), 0.1)
    out, _fin = PC.lpt_assign(rows, None, rates, [0.0] * 4, [1 << 30, 3, 3, 3])
    assert [len(out[c]) for c in (1, 2, 3)] == [3, 3, 3] and len(out[0]) == 3
    one, _ = PC.lpt_assign([5], None, rates, [0.0] * 4, [1 << 30, 0, 0, 1])
    assert one[3] == [5]                                                     # a tie: the peer, not the host


def test_waterfill_mat_five_cards_peers_first_on_equal_cost():
    rows = list(range(4))                                                    # one level of water: every tie goes to a peer, none to the host
    out, _t = PB.waterfill_mat(rows, [0.0] * 5, [[1.0] * 4] * 5, None, [1 << 30, 2, 2, 2, 2])
    assert all(len(out[c]) == 1 for c in (1, 2, 3, 4)) and out[0] == []
    out8, _t8 = PB.waterfill_mat(list(range(8)), [0.0] * 5, [[1.0] * 8] * 5, None, [1 << 30, 2, 2, 2, 2])
    assert [len(out8[c]) for c in range(5)] == [1, 2, 2, 2, 1]               # water-filling over five cards, peers first at each level


def test_rate_model_and_host_counters_cover_every_card_of_the_board():
    sh = PC.create_local(_layout(4))
    rm = PC.RateModel(sh)
    t = rm.table()
    assert t.shape == (4, PC.N_ST) and t[3, PC.ST_CET] == pytest.approx(max(PC.START_CET_MS[1:]))
    sh.stats[3, PC.ST_CAP] = 17
    assert rm.table()[3, PC.ST_CAP] == 17
    h = PC.HostPeerCold(sh, layers=2, stream_all_min=4096)
    assert list(h.round)[:4] == ["host", "peer1", "peer2", "peer3"] and "peer3" in h.stats
    arena = [types.SimpleNamespace(sg=1.0, sd=2.0) for _ in range(8)]
    h._write(0, 4, {0: [0], 1: [1], 2: [2], 3: [3, 4]}, arena)
    assert list(sh.owners[0, 1:6]) == [0, 1, 2, 3, 3] and int(sh.owners[0, 0]) == 5
    sh.fail[2, 0] = (5, 1)
    h.last[0] = {0: [0], 1: [1], 2: [2], 3: [3, 4]}
    assert h.failures(0, 4) == [(3, [3, 4], 1)]


def test_pfbal_terms_and_line_with_three_peers():
    tab = PC.RateModel(n_cards=4).table()
    for c in (1, 2, 3):
        tab[c, PC.ST_CAP], tab[c, PC.ST_M_N], tab[c, PC.ST_M_RES], tab[c, PC.ST_M_COLD] = 64, 1, 440.0, 220.0
    bal = PB.PfBal(cuda=False, emit=lambda line: None, rt_on=False, copy_mode="stall", dense_overlap=0.0)
    tm = bal.terms(tab, 8960, None)
    assert len(tm.fixed) == len(tm.per_expert) == 4 and len(bal.peer_scale) == 4
    line = bal.end_round(round_no=1, tokens=8960, wall_ms=1800.0, mode="stream_all", split={"host": 4000, "peer1": 2000, "peer2": 2000, "peer3": 2000},
                         resident={"host": 6, "peer1": 150, "peer2": 150, "peer3": 150}, host_meas_ms=700.0, host_ingress_ms=0.0, rates=tab,
                         blob_bytes=2_764_824, peers_cold_room=64)
    assert "peer3=fixed_ms:" in line and "peer_cap:64/64/64" in line and "peer_cold_pct:60.0" in line and "peer3:1.000" in line, line


def test_pfbal_line_with_two_peers_is_the_v2_line():
    tab = PC.RateModel().table()
    tab[1, PC.ST_CAP] = tab[2, PC.ST_CAP] = 64
    bal = PB.PfBal(cuda=False, emit=lambda line: None, rt_on=False, copy_mode="stall", dense_overlap=0.0)
    line = bal.end_round(round_no=1, tokens=8960, wall_ms=1800.0, mode="stream_all", split={"host": 4000, "peer1": 3000, "peer2": 3000},
                         resident={"host": 6, "peer1": 150, "peer2": 150}, host_meas_ms=700.0, host_ingress_ms=0.0, rates=tab,
                         blob_bytes=2_764_824, peers_cold_room=64)
    assert "peer3" not in line and "peer_cap:64/64," in line and " peer1=fixed_ms:" in line and " peer2=fixed_ms:" in line
    assert "peer_wall_scale=peer1:1.000(r=-,n=0),peer2:1.000(r=-,n=0)" in line


# ----------------------------------------------------------------------------------------------------- topology + construction guard
def test_topology_is_one_source_and_the_v2_roles_are_unchanged():
    assert topo.peer_ranks(3) == (1, 2) and topo.peer_ranks(5) == (1, 2, 3, 4)
    assert [topo.role_of(r) for r in range(4)] == ["host", "peer1", "peer2", "peer3"]
    assert all(topo.rank_of_role(topo.role_of(r)) == r for r in range(6)) and not topo.is_peer_role("cpu")
    # formhp-v100-1106: the components carry up to topo.MAX_PEERS (6) partners (the C++ exchange of 1e39f3196); beyond, refused by name
    assert topo.check_planned(3) == "" and topo.check_planned(5) == "" and "TIER_CPU=3" in topo.check_planned(1 + topo.MAX_PEERS + 1)
    gap = topo.check_planned(1 + topo.MAX_PEERS + 1)
    assert "formhp_xchg_kernels.cu" in gap and "formhp_peer_order.py" in gap and "zero-copy owner codes" in gap
    assert topo.check_world(3) == "" and "--tp-size 3" in topo.check_world(2) and topo.check_world(4) == ""
    assert "TIER_CPU=3" in topo.check_world(1 + topo.MAX_PEERS + 1)
    assert topo.world_of(types.SimpleNamespace(world_size=4)) == 4 and topo.world_of(object()) == 3


def test_construct_takes_the_topology_and_refuses_a_third_peer_by_name(monkeypatch):
    import inspect

    from flliper.srt import formhp_construct as fc

    assert [fc.role_of_rank(r) for r in (0, 1, 2, 3)] == ["host", "peer1", "peer2", "peer3"]
    with pytest.raises(fc.FormhpConstructError, match="7 peers; the plan covers 6"):
        fc.role_of_rank(7)
    src = inspect.getsource(fc)
    assert "peers=(1, 2)" not in src and "world=3," not in src and '{"peer1": 1, "peer2": 2}' not in src and "tp_size) != 3" not in src
    monkeypatch.setattr(fc.fw, "formhp_active", lambda: True)
    with pytest.raises(fc.FormhpConstructError, match="formhp_xchg_kernels"):
        fc.formhp_prepare_process(types.SimpleNamespace(tp_size=8, tp_rank=0, gpu_id=0, is_draft_worker=False))


# ----------------------------------------------------------------------------------------------------- review npeer-pcfix-1104 (D1 / D5 / D10 / D11)
def _open_board(world):
    """``open_cold_share`` over ``world`` thread ranks (the live path: rank 0 builds the layout from ITS arenas and the rendezvous' world)."""
    import threading

    from flliper.srt.layers.moe.formhp_transport import ThreadRendezvous

    rvs = ThreadRendezvous.make(world)
    arenas = {0: [_E() for _ in range(5)], 1: [_E() for _ in range(3)]}
    out = [None] * world

    def run(r):
        out[r] = PC.open_cold_share(rvs[r], arenas if r == 0 else None, pin=False)

    ts = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(60)
    return out


def test_d1_the_live_board_of_a_two_peer_boot_is_the_host_plus_two_board_and_four_ranks_make_a_v3_board():
    """MUTANT D1 (``layout_for(n_cards = rv.world + 1)``: a 4-card board in a 2-peer boot -- card 3 has no process, the split hands it cold rows
    nobody computes, the window runs into its deadline). The world decides, through ``open_cold_share`` itself."""
    got3 = _open_board(3)
    assert all(sh is not None and why == "" for sh, why in got3), got3
    sh3 = got3[0][0]
    assert "n_cards" not in sh3.layout and sh3.n_cards == 3 and sh3.stats.shape[0] == 3 and all(s.n_cards == 3 for s, _w in got3)
    sh3.publish({})
    assert int(sh3.header[1]) == PC.VERSION and int(sh3.header[4]) == 0 and all(s.header_mismatch() == "" for s, _w in got3)
    got4 = _open_board(4)
    sh4 = got4[0][0]
    assert sh4.layout["n_cards"] == 4 and sh4.n_cards == 4 and all(s.n_cards == 4 for s, _w in got4)
    sh4.publish({})
    assert (int(sh4.header[1]), int(sh4.header[4])) == (PC.VERSION_NPEER, 4)


def test_d5_a_window_where_only_peer2_fills_its_ring_is_capped():
    """MUTANT D5 (``capped_by_layer`` reads peer1 only): the PFBAL cap_bound counts a window in which ONLY the second peer took its full ring."""
    sh = PC.create_local(_layout(R=64))
    h = PC.HostPeerCold(sh, layers=2, stream_all_min=1 << 30)
    h.bal = PB.PfBal(cuda=False, emit=lambda line: None, rt_on=False, copy_mode="stall", dense_overlap=0.0)
    tab = h.rates.table()
    tab[1, PC.ST_CAP], tab[2, PC.ST_CAP] = 1000, 2
    h._tab = tab
    rows = list(range(40))
    split = h._split(0, rows, {r: 50.0 for r in rows}, 4096)
    assert len(split[2]) == 2 and len(split[1]) < 1000 and h.capped_by_layer[0] is True, {c: len(v) for c, v in split.items()}
    tab[2, PC.ST_CAP] = 1000
    h._split(1, rows, {r: 50.0 for r in rows}, 4096)
    assert h.capped_by_layer[1] is False


class _BalSpy:
    def __init__(self):
        self.kw = None

    def note_dense(self, *a, **k):
        pass

    def round_wall_ms(self):
        return 1000.0

    def end_round(self, **kw):
        self.kw = kw


def test_d10_the_worker_reads_each_cards_residents_from_its_own_tier_and_never_the_cpu_tier_for_a_card_without_one():
    """MUTANT D10 (residents from the tier column c + 1): behaviour, not source -- ``FormhpHostRuntime._pfbal_end_round`` with tier capacities
    {host 7, peer1 150, peer2 140, cpu 9999}."""
    from flliper.srt import formhp_worker_forward as wf

    for n_cards, want in ((3, {"host": 7, "peer1": 150, "peer2": 140}), (4, {"host": 7, "peer1": 150, "peer2": 140, "peer3": 0})):
        sh = PC.create_local(_layout(n_cards if n_cards != 3 else None))
        spy = _BalSpy()
        tab = PC.RateModel(sh).table()
        pc = types.SimpleNamespace(share=sh, _tab=tab, rates=None, stream_all_min=1 << 30, stream_all_host_only=True, bal=spy, capped_by_layer={})
        me = types.SimpleNamespace(tier_map=types.SimpleNamespace(tier_capacities=lambda: {0: 7, 1: 150, 2: 140, 3: 9999}))
        pclk = types.SimpleNamespace(tokens=1024, ms={}, _split=lambda: {})
        wf.FormhpHostRuntime._pfbal_end_round(me, pc, pclk, {"host": 10, "peer1": 5, "peer2": 5}, 1, 48, 2560, n_cards - 1)
        assert spy.kw is not None and spy.kw["resident"] == want, (n_cards, spy.kw and spy.kw["resident"])


def test_d9_the_worker_sees_a_failure_reported_by_the_second_seat():
    from flliper.srt import formhp_worker_forward as wf

    for n_cards, seat in ((3, 1), (4, 2)):
        sh = PC.create_local(_layout(n_cards if n_cards != 3 else None))
        sh.fail[seat, 0] = (8, 0)                                            # seq 7 + 1, from chunk 0
        me = types.SimpleNamespace(peer_cold=types.SimpleNamespace(share=sh))
        assert wf.FormhpHostRuntime._pfo_peer_cold_failed(me, 0, types.SimpleNamespace(seq=7, k_a=2)) is True
        assert wf.FormhpHostRuntime._pfo_peer_cold_failed(me, 0, types.SimpleNamespace(seq=6, k_a=2)) is False
    assert PC.tier_of_card(2) == 2 and PC.tier_of_card(3) == 4  # formhp-v100-1106: the generic partner code, never TIER_CPU = 3


def test_d11_the_p2p_evaluation_counts_the_cold_rows_of_every_peer(monkeypatch):
    """MUTANT D11 (``peers_cold`` of the first peer only)."""
    seen = []
    real = PB.p2p_eval

    def spy(**kw):
        seen.append(kw["peers_cold"])
        return real(**kw)

    monkeypatch.setattr(PB, "p2p_eval", spy)
    for n_cards, split in ((3, {"host": 4000, "peer1": 1000, "peer2": 2000}), (4, {"host": 4000, "peer1": 1000, "peer2": 2000, "peer3": 500})):
        tab = PC.RateModel(n_cards=n_cards).table()
        bal = PB.PfBal(cuda=False, emit=lambda line: None, rt_on=False, copy_mode="stall", dense_overlap=0.0)
        bal.end_round(round_no=1, tokens=8960, wall_ms=1800.0, mode="stream_all", split=split, resident={"host": 6}, host_meas_ms=700.0,
                      host_ingress_ms=0.0, rates=tab, blob_bytes=2_764_824, peers_cold_room=64)
    assert seen == [3000, 3500]


def test_a_board_of_another_stats_width_stops_by_name():
    """Review npeer-pcfix-1104 (named): pc_fix moved N_ST 29 -> 31; header[5] carries the width and a reader of another width stops."""
    sh = PC.create_local(_layout())
    sh.publish({})
    assert int(sh.header[5]) == PC.N_ST and sh.header_mismatch() == ""
    sh.header[5] = PC.N_ST - 2                                               # a board written by an image without the staging columns
    assert "stats width" in sh.header_mismatch()


def test_d13_the_two_peer_seeds_are_the_measured_seeds_card_for_card():
    """MUTANT D13 (one flat seed for every card): the host + two board keeps START_CET_MS card for card; only a further peer borrows a 3080's."""
    assert PC.start_cet_ms(3) == PC.START_CET_MS
    assert tuple(PC.RateModel().table()[:, PC.ST_CET]) == PC.START_CET_MS
    assert PC.start_cet_ms(4) == PC.START_CET_MS + (max(PC.START_CET_MS[1:]),)
