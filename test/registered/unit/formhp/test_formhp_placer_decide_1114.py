# SPDX-License-Identifier: Apache-2.0
"""formhp-placer-1113 ZP6B5x (decision 14.11.): the decode's pair plan takes its CANDIDATES from the placer's Soll (the D list) -- ``DecideSource`` -- and the
old LFU ranking is only the fallback. CPU only: the Result is built by hand, the plan is the real ``CascadeExecutor.plan_programs`` of the hostrunde_1027 world. Pinned: the pairing of Soll moves
into 2-cycles per boundary step, what stays unpaired / stale / pinned, the fallbacks (counted), the switch, the executor's answer (moves_done / moves_refused), the line, prefill = no source."""
from __future__ import annotations

import dataclasses
import inspect
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe import formhp_placer as PL  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe.formhp_swaps import TierTables  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

ST = (PL.Stage("5090", TIER_HOST, 0), PL.Stage("p1", TIER_PEER1, 1), PL.Stage("p2", TIER_PEER2, 2), PL.Stage("cpu", TIER_CPU, None))   # stage ordinals 0..3, the CPU last


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("FLLIPER_FORMHP_PLACER", "FLLIPER_FORMHP_PLACER_EXEC", "FLLIPER_FORMHP_PLACER_DECIDES"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(PL, "_prefill_open", lambda: False)
    PL.reset_for_tests()
    yield
    PL.reset_for_tests()


def _res(d, L=4, E=8, epoch=3, mode="decode", veraltet=False):
    """d = [(layer, expert, from_stage, to_stage, value)]"""
    z = np.zeros((L, E), np.int64)
    a = np.asarray(d, np.float64).reshape(-1, 5)
    return PL.Result(snap_epoch=epoch, mode=mode, stages=ST, soll=z, ist=z, d_layer=a[:, 0].astype(np.int64), d_expert=a[:, 1].astype(np.int64), d_from=a[:, 2].astype(np.int64),
                     d_to=a[:, 3].astype(np.int64), d_value=a[:, 4], reasons={}, soll_count=[0] * 4, ist_count=[0] * 4, k_sum=[0] * 3, r_sum=[0] * 3, out_share=0.0, heat_total=0.0,
                     veraltet=veraltet)


def _row(**at):
    r = np.full(8, TIER_PEER1, np.int64)
    for k, v in at.items():
        r[int(k[1:])] = v
    return r


def test_a_soll_exchange_is_a_pair_of_the_boundary_step_it_crosses():
    # layer 0: expert 5 on the CPU -> 5090 and expert 2 on the 5090 -> CPU (a 2-cycle at the 5090 boundary); layer 1: expert 6 on the CPU -> p1, expert 3 on p1 -> CPU (peers step)
    src = PL.DecideSource(_res([(0, 5, 3, 0, 40.0), (0, 2, 0, 3, 40.0), (1, 6, 3, 1, 9.0), (1, 3, 1, 3, 9.0)]))
    row0 = _row(e5=TIER_CPU, e2=TIER_HOST)
    h = src.items(0, "host", None, row0)
    assert len(h) == 1 and (h[0].promote, h[0].demote, h[0].promote_from, h[0].demote_from) == (5, 2, TIER_CPU, TIER_HOST) and h[0].gain == 40.0
    assert src.items(0, "peers", None, row0) == [] and src.items(0, "pp", None, row0) == []
    row1 = _row(e6=TIER_CPU, e3=TIER_PEER1)
    p = src.items(1, "peers", None, row1)
    assert len(p) == 1 and (p[0].promote, p[0].demote, p[0].promote_from, p[0].demote_from) == (6, 3, TIER_CPU, TIER_PEER1)
    assert src.items(1, "host", None, row1) == []
    assert src.layers("host") == [0] and src.layers("peers") == [1] and src.layers("pp") == []
    assert PL.DECIDE["unpaired"] == 0


def test_two_partner_cards_exchange_in_the_pp_step_and_the_most_valuable_pair_up_first():
    src = PL.DecideSource(_res([(0, 1, 2, 1, 5.0), (0, 2, 2, 1, 50.0), (0, 3, 1, 2, 4.0), (0, 4, 1, 2, 40.0)]))
    row = _row(e1=TIER_PEER2, e2=TIER_PEER2, e3=TIER_PEER1, e4=TIER_PEER1)
    got = src.items(0, "pp", None, row)
    assert [(i.promote, i.demote) for i in got] == [(2, 4), (1, 3)]                  # the 50-value ascent meets the 40-value descent first
    assert all(i.promote_from == TIER_PEER2 and i.demote_from == TIER_PEER1 for i in got)


def test_what_no_two_cycle_carries_stays_in_the_soll_unpaired_and_a_stale_or_pinned_cell_is_dropped():
    src = PL.DecideSource(_res([(0, 5, 3, 0, 40.0)]))                                # an ascent into a free row: no descent to meet
    assert src.items(0, "host", None, _row(e5=TIER_CPU)) == [] and PL.DECIDE["unpaired"] == 1
    src = PL.DecideSource(_res([(0, 5, 3, 0, 40.0), (0, 2, 0, 3, 40.0)]))
    assert src.items(0, "host", None, _row(e5=TIER_PEER1, e2=TIER_HOST)) == [] and PL.DECIDE["stale_cell"] == 1    # expert 5 no longer sits on the CPU
    assert src.items(0, "host", {2}, _row(e5=TIER_CPU, e2=TIER_HOST)) == [] and PL.DECIDE["pinned"] == 1


def test_the_source_falls_back_to_the_old_planner_and_names_why(monkeypatch):
    L, E = 4, 8
    assert PL.decide_source(None, L, E) is None and PL.DECIDE["fb_noresult"] == 1
    PL.PLACER.last = _res([(0, 5, 3, 0, 1.0), (0, 2, 0, 3, 1.0)])
    PL.PLACER.epoch = 3
    assert isinstance(PL.decide_source(None, L, E), PL.DecideSource) and PL.DECIDE["plans"] == 1
    PL.PLACER.epoch = 3 + PL.DECIDE_MAX_AGE + 1
    assert PL.decide_source(None, L, E) is None and PL.DECIDE["fb_stale"] == 1
    PL.PLACER.epoch = 3
    PL.PLACER.last = _res([(0, 5, 3, 0, 1.0)], mode="prefill")
    assert PL.decide_source(None, L, E) is None and PL.DECIDE["fb_shape"] == 1
    PL.PLACER.last = _res([(0, 5, 3, 0, 1.0)])
    assert PL.decide_source(None, L + 1, E) is None and PL.DECIDE["fb_shape"] == 2
    assert PL.decide_source(None, L, E, peers_only=True) is None and PL.DECIDE["fb_prefill"] == 1
    monkeypatch.setattr(PL, "_prefill_open", lambda: True)
    assert PL.decide_source(None, L, E) is None and PL.DECIDE["fb_prefill"] == 2                          # nothing is decided in a prefill
    monkeypatch.setattr(PL, "_prefill_open", lambda: False)
    monkeypatch.setenv("FLLIPER_FORMHP_PLACER_DECIDES", "0")
    assert PL.decide_on() is False and PL.decide_source(None, L, E) is None
    monkeypatch.delenv("FLLIPER_FORMHP_PLACER_DECIDES")
    monkeypatch.setenv("FLLIPER_FORMHP_PLACER_EXEC", "0")
    assert PL.decide_on() is False                                                                     # needs the executing placer
    assert PL.decide_text() == " exec=off"


def test_the_line_names_exec_and_the_executors_answer():
    PL.decide_note(offered=5, taken=3)
    t = PL.decide_text()
    assert t.startswith(" exec=on moves_done=3 moves_refused=2 decide=plans:")
    r = _res([(0, 5, 3, 0, 1.0), (0, 2, 0, 3, 1.0)], L=1)
    assert PL.format_line(r, 3).endswith(t)


# ---------------------------------------------------------------------------------------------------------------------------- the real plan
L_, E_ = 6, 32
CAP_ = {TIER_HOST: 8, TIER_PEER1: 8, TIER_PEER2: 8, TIER_CPU: 8}


def _executor():
    s0 = sc.CascadeSettings(background=False, summary_every_s=0.0, slots_per_peer=64, tune_every_s=0.0)
    tabs = TierTables.initial(L_, E_, CAP_)
    ex = sc.CascadeExecutor(tabs, s0.executor_config(s0.class_pairs()), s0, top_k=4)
    rng = np.random.default_rng(5)
    for l in range(L_):
        t = np.asarray(tabs.tier_of[l]).astype(int)
        ex.heat[l] = np.where(t == TIER_HOST, 40.0, np.where(t == TIER_CPU, 3.0, 12.0)) * rng.lognormal(0.0, 0.9, E_)
    return ex


def _soll_pair(ex, layer=2):
    """a CPU expert that comes up to the 5090 and the 5090 expert it takes the place of -- the placer's Soll move, not the LFU rule's choice"""
    row = np.asarray(ex.tables.tier_of[layer])
    up = int(np.nonzero(row == TIER_CPU)[0][3])
    dn = int(np.nonzero(row == TIER_HOST)[0][2])
    return up, dn


def test_the_plan_takes_the_placers_pair_and_not_its_own_ranking_and_counts_the_executors_answer():
    ex = _executor()
    base_chosen, *_ = _executor().plan_programs()                                   # the old source on the same world
    assert base_chosen
    up, dn = _soll_pair(ex)
    PL.PLACER.last = dataclasses.replace(_res([(2, up, 3, 0, 99.0), (2, dn, 0, 3, 99.0)], L=L_, E=E_), snap_epoch=PL.PLACER.epoch)
    chosen, planned, _link, _deferred = ex.plan_programs()
    got = [(int(p.layer), int(p.swap.promote), int(p.swap.demote)) for p in chosen]
    assert got == [(2, up, dn)] and planned == {2: 1}                               # exactly the Soll's exchange: none of the LFU pairs
    assert PL.DECIDE["plans"] == 1 and PL.DECIDE["offered"] == 1 and PL.DECIDE["taken"] == 1 and PL.DECIDE["refused"] == 0
    assert PL.decide_text().startswith(" exec=on moves_done=1 moves_refused=0")


def test_without_a_fresh_result_or_with_the_switch_off_the_old_planner_decides(monkeypatch):
    base = [(int(p.layer), int(p.swap.promote), int(p.swap.demote)) for p in _executor().plan_programs()[0]]
    assert PL.decide_source(None, L_, E_) is None
    got = [(int(p.layer), int(p.swap.promote), int(p.swap.demote)) for p in _executor().plan_programs()[0]]
    assert got == base and PL.DECIDE["fb_noresult"] >= 1
    ex = _executor()
    up, dn = _soll_pair(ex)
    PL.PLACER.last = dataclasses.replace(_res([(2, up, 3, 0, 99.0), (2, dn, 0, 3, 99.0)], L=L_, E=E_), snap_epoch=PL.PLACER.epoch)
    monkeypatch.setenv("FLLIPER_FORMHP_PLACER_DECIDES", "0")
    assert [(int(p.layer), int(p.swap.promote), int(p.swap.demote)) for p in ex.plan_programs()[0]] == base      # bisect switch: the old LFU source


def test_a_pair_the_executor_refuses_is_counted_refused(monkeypatch):
    ex = _executor()
    up, dn = _soll_pair(ex)
    PL.PLACER.last = dataclasses.replace(_res([(2, up, 3, 0, 99.0), (2, dn, 0, 3, 99.0)], L=L_, E=E_), snap_epoch=PL.PLACER.epoch)
    ex.settings = dataclasses.replace(ex.settings, adapt_swaps=0) if hasattr(ex, "settings") else ex.settings   # the 5090's pair cap 0: every pair is a cap refusal
    chosen, *_ = ex.plan_programs()
    assert [(int(p.layer), int(p.swap.promote)) for p in chosen] == [] and PL.DECIDE["offered"] == 1 and PL.DECIDE["refused"] == 1 and PL.DECIDE["taken"] == 0


def test_source_pins():
    src = inspect.getsource(sc)
    assert "_pd = _placer.decide_source(" in src and "_cpp = False" in src and "_pd.items(l, _stp, kwl.get(\"pinned\"), rows[l])" in src
    assert "_placer.decide_note(len(_pd.offered_keys)" in src and "host_busy = [l in _lh for l in range(self.L)]" in src


# ---------------------------------------------------------------------------------------------------------------------------- ZP7B5: lane-aware offering
def _many(n_pairs, layers=4):
    """n 5090|CPU... no: n exchanges 5090 <-> p1, one per (layer, k): ascent p1->5090 and descent 5090->p1, value = 100 - rank"""
    d = []
    for i in range(n_pairs):
        l, e = i % layers, 10 + (i // layers) * 2
        v = 100.0 - i
        d += [(l, e, 1, 0, v), (l, e + 1, 0, 1, v)]
    return d


def test_the_lanes_bound_the_offer_and_the_most_valuable_pairs_take_the_slots_not_the_lowest_layers():
    src = PL.DecideSource(_res(_many(6), L=4, E=32))
    calls = []
    src.set_lane(lambda pf, df: calls.append((pf, df)) or 3)                         # the route 5090|p1 has three lane pairs left
    rows = {l: np.full(32, TIER_PEER1, np.int64) for l in range(4)}
    for l in range(4):
        rows[l][[10, 12, 14]] = TIER_PEER1
        rows[l][[11, 13, 15]] = TIER_HOST
    got = [(l, it.promote) for l in range(4) for it in src.items(l, "host", None, rows[l])]
    assert len(got) == 3 and calls == [(TIER_PEER1, TIER_HOST)]                      # one figure per route
    top3 = {(0, 10), (1, 10), (2, 10)}                                               # values 100, 99, 98 are layers 0, 1, 2 (e=10): by value, the layer order is not the criterion
    assert set(got) == top3 and PL.DECIDE["lane_cut"] == 3
    assert src.layers("host") == [0, 1, 2]


def test_a_route_without_lane_room_offers_nothing_and_without_a_lane_figure_the_offer_is_unbounded():
    src = PL.DecideSource(_res(_many(2), L=4, E=32))
    src.set_lane(lambda pf, df: 0)
    rows = np.full(32, TIER_PEER1, np.int64)
    rows[[11, 13]] = TIER_HOST
    assert [it for l in range(4) for it in src.items(l, "host", None, rows)] == [] and PL.DECIDE["lane_cut"] == 2 and src.layers("host") == []
    src2 = PL.DecideSource(_res(_many(2), L=4, E=32))                                 # no figure (a double / an executor without lanes)
    assert sum(len(src2.items(l, "host", None, rows)) for l in range(4)) == 2


def test_the_admission_publishes_the_lane_arithmetic_and_the_plan_offers_no_more_pairs_than_the_lanes_carry():
    import inspect

    src = inspect.getsource(sc)
    assert "def lane_pairs(pf: int, df: int) -> int:" in src and "admit.lane_pairs = lane_pairs" in src
    assert "_pd.set_lane(getattr(admit, \"lane_pairs\", None)" in src
    # the mutant of this ticket: the lane pair that the lanes cannot carry is offered again -> lane_cut stays 0 with a binding lane
    a = PL.DecideSource(_res(_many(4), L=4, E=32))
    a.set_lane(lambda pf, df: 1)
    rows = np.full(32, TIER_PEER1, np.int64)
    rows[[11, 13]] = TIER_HOST
    assert sum(len(a.items(l, "host", None, rows)) for l in range(4)) == 1 and PL.DECIDE["lane_cut"] == 3


def test_the_real_plan_takes_no_more_pairs_of_a_route_than_its_lane_figure(monkeypatch):
    ex = _executor()
    row = np.asarray(ex.tables.tier_of[2])
    cpus = [int(x) for x in np.nonzero(row == TIER_CPU)[0][:6]]
    hosts = [int(x) for x in np.nonzero(row == TIER_HOST)[0][:6]]
    d = []
    for i, (u, w) in enumerate(zip(cpus, hosts)):
        d += [(2, u, 3, 0, 99.0 - i), (2, w, 0, 3, 99.0 - i)]
    PL.PLACER.last = dataclasses.replace(_res(d, L=L_, E=E_), snap_epoch=PL.PLACER.epoch)
    chosen, *_ = ex.plan_programs(admit=None)
    assert len(chosen) == 6                                                           # 5090 | CPU has no mailbox lane: unbounded, nothing is cut
    assert PL.DECIDE["lane_cut"] == 0


# ---------------------------------------------------------------------------------------------------------------------------- ZP9B5: ONE lane book for the whole offer
from flliper.srt.formhp_placement import is_peer_tier  # noqa: E402

_BAR, _MAIL = 2, 4          # one 3080 seat: BAR1 slots per direction / mailbox slots per direction (formb169: 32 / 193)


def _fake_lane(admit_used):
    """the executor's lane arithmetic for ONE seat (the test_formhp_mailoverflow_1028 ``_admit``): ``try(used, pf, df)`` charges one pair or refuses it."""
    caps = {"down": _MAIL, "up": _MAIL, "bdown": _BAR, "bup": _BAR}

    def try_(u, pf, df):
        ip = {pf: is_peer_tier(pf), df: is_peer_tier(df)}
        need = dict.fromkeys(caps, 0)
        for src, dst in ((pf, df), (df, pf)):
            if ip[dst] and not ip[src]:
                need[sc.half_lane("down", src == TIER_HOST, True, u["bdown"] + need["bdown"], _BAR, True)] += 1
            elif ip[src] and not ip[dst]:
                need[sc.half_lane("up", dst == TIER_HOST, True, u["bup"] + need["bup"], _BAR, True)] += 1
        if any(u[k] + n > caps[k] for k, n in need.items() if n):
            return False
        for k, n in need.items():
            u[k] += n
        return True

    return try_


def _admit_with(mode):
    """the plan's admission over one seat's lanes + the attributes the placer reads: mode 'scratch' (ZP9B5), 'figure' (ZP7B5: a per-route number from the untouched book), 'none'"""
    used = {"down": 0, "up": 0, "bdown": 0, "bup": 0}
    try_ = _fake_lane(used)

    def admit(prog):
        return try_(used, int(prog.swap.promote_from), int(prog.swap.demote_from))

    def figure(pf, df):
        u, n = dict(used), 0
        while n < 100 and try_(u, pf, df):
            n += 1
        return n

    if mode == "scratch":
        def scratch():
            u = dict(used)
            return lambda pf, df: try_(u, int(pf), int(df))

        admit.lane_scratch = scratch
    if mode in ("scratch", "figure"):
        admit.lane_pairs = figure
    return admit, used


def _two_route_world():
    ex = _executor()
    d = []
    for i, l in enumerate(range(5)):
        row = np.asarray(ex.tables.tier_of[l])
        p1 = [int(x) for x in np.nonzero(row == TIER_PEER1)[0][:2]]
        h = int(np.nonzero(row == TIER_HOST)[0][0])
        c = int(np.nonzero(row == TIER_CPU)[0][0])
        v = 90.0 - i
        d += [(l, p1[0], 1, 0, v), (l, h, 0, 1, v)]          # route A (5090 | p1): p1 -> 5090, 5090 -> p1
        d += [(l, c, 3, 1, 50.0 - i), (l, p1[1], 1, 3, 50.0 - i)]   # route B (peers step, CPU | p1): CPU -> p1, p1 -> CPU
    return ex, d


def _run(mode):
    PL.reset_for_tests()
    ex, d = _two_route_world()
    PL.PLACER.last = dataclasses.replace(_res(d, L=L_, E=E_), snap_epoch=PL.PLACER.epoch)
    admit, used = _admit_with(mode)
    chosen, *_ = ex.plan_programs(admit=admit)
    return chosen, used, dict(PL.DECIDE)


def test_two_routes_that_share_a_seats_mailbox_share_its_budget_in_the_offer():
    chosen, used, dec = _run("scratch")
    cap_pairs = _BAR + _MAIL                                                         # the seat carries 6 pairs in all (2 on BAR1, 4 through the mailbox, host-route overflow included)
    assert len(chosen) == cap_pairs and dec["refused"] == 0 and dec["offered"] == cap_pairs     # one book: nothing offered that the admission then refuses as ``lane``
    assert dec["lane_cut"] == 4                                                       # 10 pairs in the Soll, 6 fit
    assert used["bdown"] == used["bup"] == _BAR and used["down"] == used["up"] == _MAIL


def test_the_zp7b5_per_route_figure_over_offers_the_shared_mailbox_and_the_admission_refuses_the_excess():
    chosen, used, dec = _run("figure")                                               # the MUTANT of this ticket: each route told the whole budget of the untouched book
    assert dec["refused"] > 0 and len(chosen) == _BAR + _MAIL                         # the same 6 pairs get through, the rest of the offer is refused (the 764 + peer|cpu lane of the boot)


def test_without_any_lane_figure_the_whole_soll_is_offered_as_before():
    chosen, used, dec = _run("none")
    assert dec["offered"] == 10 and dec.get("lane_cut", 0) == 0


def test_the_scratch_book_follows_the_plans_order_host_step_first_and_a_cut_pair_is_counted():
    src = PL.DecideSource(_res(_many(3), L=4, E=32))
    seen = []
    book = {"n": 2}

    def scratch():
        return lambda pf, df: (seen.append((pf, df)), book.__setitem__("n", book["n"] - 1), book["n"] >= 0)[2]

    src.set_lane(None, scratch)
    rows = np.full(32, TIER_PEER1, np.int64)
    rows[[11, 13, 15]] = TIER_HOST
    got = sum(len(src.items(l, "host", None, rows)) for l in range(4))
    assert got == 2 and PL.DECIDE["lane_cut"] == 1 and len(seen) == 3
    import inspect

    assert "admit.lane_scratch = lane_scratch" in inspect.getsource(sc) and "def _lane_try(" in inspect.getsource(sc)
