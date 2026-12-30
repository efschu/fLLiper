# SPDX-License-Identifier: Apache-2.0
"""formhp-peertier-1110 step 2 (decision 10.11.): the C++ planner exchanges experts by heat across EVERY boundary of the card speed order 5090 | 3080 | v100a | v100b | CPU.

Pinned: the C++ per-layer plan equals the Python twin item for item in the five-class table (all steps, the pp step per boundary, with pinned / touched / ping-pong
protection); the v2 table plans exactly as before; the plan converges to 0 inversions on both partner boundaries and a second plan on the result is empty (ping-pong);
the executor's whole plan (take, caps, admission as a FLIP job) moves a hot v100b expert up one boundary and never refuses by 'route' with the flip on; without the
flip a partner<->partner pair is refused by name; the admission counts the mailbox halves of both seats; the route / gap / busy / inversion helpers; class renumbering
when a seat goes static; the data path (V100 -> 3080 slot copy, the LAND of a v2v job waits). Mutant 'all peers one class' (ranks ignored) is red.
"""

from __future__ import annotations

import os
import types

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_topology as topo
from flliper.srt.layers.moe import expert_heat_migration as ehm
from flliper.srt.layers.moe import formhp_plan_cpp as pc
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe import formhp_tier_inv as ti

T1, T2, T4, T5 = 1, 2, 4, 5
CARDS = (topo.PeerCard(name="3080a", link_gbs=20.45), topo.PeerCard(name="3080b", link_gbs=20.45),
         topo.PeerCard(name="v100a", kernel=topo.KERNEL_SM70_NVFP4_FP16, link_gbs=11.1), topo.PeerCard(name="v100b", kernel=topo.KERNEL_SM70_NVFP4_FP16, link_gbs=3.3))
TC5 = ehm.tier_class_table(4, (), ranks=topo.partner_speed_ranks(CARDS))          # (0, 1, 1, 4, 2, 3)
TC1 = ehm.tier_class_table(4)                                                      # every partner class 1
PAIRS5 = ehm.neighbor_class_pairs(TC5)
TIERS = (0, T1, T2, T4, T5, 3)


def _key(it):
    if isinstance(it, sc.SwapChain):
        h0, h1 = it.hops
        return ("chain", h0.promote, h0.demote, h0.promote_from, h0.demote_from, h0.gain, h1.promote, h1.demote, h1.promote_from, h1.demote_from, h1.gain, it.gain)
    return ("pair", it.promote, it.demote, it.promote_from, it.demote_from, it.gain)


def _world(rng, E=160):
    tier = np.full(E, 3, dtype=np.int64)               # the rest on the CPU
    perm = rng.permutation(E)
    sizes = [(0, 30), (T1, 14), (T2, 14), (T4, 16), (T5, 16)]
    pos = 0
    for t, n in sizes:
        tier[perm[pos:pos + n]] = t
        pos += n
    u = rng.gamma(0.6, 4.0, size=E)
    u[rng.random(E) < 0.15] = 0.0
    return np.round(u, 2), tier


# ------------------------------------------------------------------------------------------------------------------------------- C++ == Python twin
@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("step", ["all", "host", "peers", ("pp", 1), ("pp", 2)])
def test_cpp_equals_python_in_the_five_class_table(seed, step):
    assert pc.enabled(), pc._BROKEN
    rng = np.random.default_rng(seed)
    u, tier = _world(rng)
    s = sc.CascadeSettings()
    pinned = frozenset(rng.choice(len(u), size=int(rng.integers(0, 6)), replace=False).tolist()) or None
    excl = set(rng.choice(len(u), size=int(rng.integers(0, 4)), replace=False).tolist()) or None
    revset = set(rng.choice(len(u), size=10, replace=False).tolist())
    rev = (lambda e, d: d == -1 and e in revset) if seed % 2 else None
    boost = 1.0 + float(rng.integers(0, 3))
    bw = {T1: 1.0, T2: 1.0, T4: float(rng.choice([1.0, 0.5, 2.0])), T5: 0.3}
    pp = isinstance(step, tuple)
    kw = dict(tier_class=TC5, class_pairs=PAIRS5, pinned=pinned, reversing=rev, gap_boost=boost, peer_bw=bw, exclude=excl, peer_tiers=(T1, T2, T4, T5))
    g_py, g_cpp = {}, {}
    a = sc.plan_lfu_layer(u, tier, s, gated=g_py, step=("pp" if pp else step), **({"pp_k": step[1]} if pp else {}), **kw)
    b = pc.plan_lfu_layer_cpp(u, tier, s, gated=g_cpp, step=step, **kw)
    assert [_key(x) for x in a] == [_key(x) for x in b]
    assert {k: g_py.get(k, 0) for k in ("gap", "pingpong", "chain")} == {k: g_cpp.get(k, 0) for k in ("gap", "pingpong", "chain")}


def test_the_pp_step_plans_only_neighbouring_classes_and_the_host_step_only_the_first_partner_class():
    rng = np.random.default_rng(11)
    u, tier = _world(rng)
    s = sc.CascadeSettings()
    tcl = [int(c) for c in TC5]
    items = pc.plan_lfu_layer_cpp(u, tier, s, tier_class=TC5, class_pairs=PAIRS5, peer_tiers=(T1, T2, T4, T5), gap_boost=1.0, step="all")
    assert items
    for it in items:
        assert not isinstance(it, sc.SwapChain)                                       # no chain in the neighbour-only table
        a, b = tcl[it.promote_from], tcl[it.demote_from]
        assert (min(a, b), max(a, b)) in PAIRS5, (it, a, b)                           # every exchange is across one boundary, no class skipped
        assert a > b                                                                  # the hot expert comes from the slower class


def test_v2_table_plans_exactly_as_before_and_has_no_pp_step():
    rng = np.random.default_rng(5)
    u, tier = _world(rng)
    tier = np.where(tier == T4, T1, np.where(tier == T5, T2, tier))
    s = sc.CascadeSettings()
    kw = dict(tier_class=sc.DEFAULT_TIER_CLASS, class_pairs=sc.ALL_CLASS_PAIRS, gap_boost=1.0)
    assert pc.allowed_bits(sc.ALL_CLASS_PAIRS, sc.DEFAULT_TIER_CLASS) == 7
    assert pc.allowed_bits(sc.ADJACENT_CLASS_PAIRS, sc.DEFAULT_TIER_CLASS) == 5
    a = pc.plan_lfu_layer_cpp(u, tier, s, step="all", **kw)
    b = sc.plan_lfu_layer(u, tier, s, step="all", **kw)
    assert [_key(x) for x in a] == [_key(x) for x in b]
    assert pc.allowed_bits(PAIRS5, TC5) == 1 | 4 | 8 and pc.allowed_bits(((0, 1),), TC5) == 1
    assert pc.partner_tiers_of(TC5) == (T5,) and pc.partner_tiers_of(sc.DEFAULT_TIER_CLASS) == (1, 2)


def test_the_batched_plan_equals_the_per_layer_plan_for_every_pp_boundary():
    rng = np.random.default_rng(2)
    L, E = 6, 160
    worlds = [_world(rng, E) for _ in range(L)]
    H = np.stack([w[0] for w in worlds])
    R = np.stack([w[1] for w in worlds])
    s = sc.CascadeSettings()
    z = np.zeros((L, E), np.uint8)
    for k in (1, 2):
        b = pc.plan_layers_cpp(H, R, s, busy=np.ones(L, bool), keep=np.ones((L, E), np.uint8), touched=z, rev_up=z, rev_dn=z, tier_class=TC5, class_pairs=PAIRS5, gap_boost=1.0,
                               gated={}, peer_bw=None, step=("pp", k))
        got = [(int(b.layer[i]), _key(b.item(i))) for i in range(b.n)]
        want = []
        for l in range(L):
            for it in sc.plan_lfu_layer(H[l], R[l], s, tier_class=TC5, class_pairs=PAIRS5, peer_tiers=(T1, T2, T4, T5), step="pp", pp_k=k):
                want.append((l, _key(it)))
        assert got == want and got, k


# ------------------------------------------------------------------------------------------------------------------------------- convergence and ping-pong
def _apply_pairs(items, tier, slot):
    for it in items:
        hot_t, cold_t = int(tier[it.promote]), int(tier[it.demote])
        slot[it.promote], slot[it.demote] = slot[it.demote], slot[it.promote]
        tier[it.promote], tier[it.demote] = cold_t, hot_t


def _inv_pairs(u, tier):
    res = ti.inversions_by_boundary(u[None, :], tier[None, :], TC5)
    return res["3080|v100a"][0] + res["v100a|v100b"][0]


def test_repeated_plans_remove_every_partner_inversion_and_a_second_run_plans_nothing():
    rng = np.random.default_rng(9)
    u, tier = _world(rng)
    u = np.where(tier == T5, u * 3.0, u)                 # the slow card holds hot experts: inversions on both partner boundaries
    slot = np.arange(len(u))
    s = sc.CascadeSettings()
    before = _inv_pairs(u, tier)
    assert before > 0
    for _ in range(12):
        items = [x for x in pc.plan_lfu_layer_cpp(u, tier, s, tier_class=TC5, class_pairs=PAIRS5, peer_tiers=(T1, T2, T4, T5), gap_boost=1.0, step="all")
                 if sc.pair_route_of(types.SimpleNamespace(swap=x), TC5) == "peer_peer"]
        if not items:
            break
        _apply_pairs(items, tier, slot)
    left = _inv_pairs(u, tier)
    ghost = [x for x in pc.plan_lfu_layer_cpp(u, tier, s, tier_class=TC5, class_pairs=PAIRS5, peer_tiers=(T1, T2, T4, T5), gap_boost=1.0, step=("pp", 1))]
    ghost += [x for x in pc.plan_lfu_layer_cpp(u, tier, s, tier_class=TC5, class_pairs=PAIRS5, peer_tiers=(T1, T2, T4, T5), gap_boost=1.0, step=("pp", 2))]
    assert ghost == []                                    # converged under the gap: the same layout twice plans 0 exchanges (no ping-pong)
    assert left < before                                  # the raw count falls; what remains is inside the gap (ties / differences below min_gap), not a missed exchange
    cls = np.asarray(TC5)[tier]
    for k in (1, 2):
        assert u[cls == k + 1].max() - u[cls == k].min() <= s.min_gap + 1e-9, k      # the fixed point of Basalt's rule on each partner boundary


def test_mutant_all_peers_one_class_is_red():
    """the old table: ranks ignored -> one partner class -> no partner boundary at all, the inversions stay"""
    rng = np.random.default_rng(9)
    u, tier = _world(rng)
    u = np.where(tier == T5, u * 3.0, u)
    s = sc.CascadeSettings()
    before = _inv_pairs(u, tier)
    items = pc.plan_lfu_layer_cpp(u, tier, s, tier_class=TC1, class_pairs=ehm.neighbor_class_pairs(TC1), peer_tiers=(T1, T2, T4, T5), gap_boost=1.0, step="all")
    assert not any(sc.pair_route_of(types.SimpleNamespace(swap=x), TC1) == "peer_peer" for x in items)
    assert before > 0
    items5 = pc.plan_lfu_layer_cpp(u, tier, s, tier_class=TC5, class_pairs=PAIRS5, peer_tiers=(T1, T2, T4, T5), gap_boost=1.0, step="all")
    assert any(sc.pair_route_of(types.SimpleNamespace(swap=x), TC5) == "peer_peer" for x in items5)      # the real table does


def test_route_names_by_role_and_the_pair_route():
    sw = lambda a, b: types.SimpleNamespace(swap=types.SimpleNamespace(promote_from=a, demote_from=b))   # noqa: E731
    assert sc.pair_route_of(sw(T5, T4), TC5) == "peer_peer" and sc.pair_route_of(sw(T4, T1), TC5) == "peer_peer"
    assert sc.pair_route_of(sw(T1, 0), TC5) == "host_peer" and sc.pair_route_of(sw(3, T5), TC5) == "peer_cpu" and sc.pair_route_of(sw(3, 0), TC5) == "host_cpu"
    assert sc.pair_route_of(sw(T2, T4), TC1) == "peer_peer"   # (the old table: both partners class 1 -> role partner, partner)
    assert sc.pair_route(sw(T5, T4)) == "peer_peer" and sc.pair_route(sw(T1, 0)) == "host_peer" and sc.pair_route(sw(3, T5)) == "peer_cpu"


def test_tier_inversions_walk_every_neighbour_pair():
    rng = np.random.default_rng(4)
    u, tier = _world(rng)
    u = np.where(tier == T5, u * 3.0, u)
    raw5, _s = sc.tier_inversions(u, tier, TC5)
    by = ti.inversions_by_boundary(u[None, :], tier[None, :], TC5)
    assert raw5 == by["5090|3080"][0] + by["3080|v100a"][0] + by["v100a|v100b"][0] + by["peer|cpu"][0] - by["peer|cpu"][0] + _cpu_inv(u, tier, TC5)
    U, T = np.stack([u, u]), np.stack([tier, tier])
    assert sc.tier_inversions_all(U, T, TC5, 0.9)[0] == 2 * raw5


def _cpu_inv(u, tier, tc):
    cls = np.asarray(tc)[tier]
    m = u[cls == 3].min() if (cls == 3).any() else None
    return int((u[cls == 4] > m).sum()) if m is not None else 0


# ------------------------------------------------------------------------------------------------------------------------------- class renumbering when a seat goes static
def test_a_seat_that_goes_static_renumbers_the_partner_classes_densely():
    ex = types.SimpleNamespace(cfg=types.SimpleNamespace(tier_class=TC5), tuner=types.SimpleNamespace(tier_class={t: int(c) for t, c in enumerate(TC5)}))
    assert sc.set_tier_static(ex, T4) is True
    assert ex.cfg.tier_class == (0, 1, 1, 3, ehm.STATIC_CLASS, 2)               # v100b follows the 3080s directly, the CPU is class 3
    assert ex.tuner.tier_class[5] == 2 and ex.tuner.tier_class[4] == ehm.STATIC_CLASS and ex.tuner.tier_class[3] == 3
    assert ehm.neighbor_class_pairs(ex.cfg.tier_class) == ((0, 1), (1, 2), (2, 3))
    ex.cfg.class_pairs = None
    exp = types.SimpleNamespace(cfg=types.SimpleNamespace(tier_class=TC5, class_pairs=PAIRS5), tuner=None)
    assert sc.set_tier_static(exp, T4) and exp.cfg.class_pairs == ((0, 1), (1, 2), (2, 3))              # the pairs of the new order, the CPU pair kept
    exn = types.SimpleNamespace(cfg=types.SimpleNamespace(tier_class=TC5, class_pairs=PAIRS5[:3]), tuner=None)   # no CPU arenas: (v100b, CPU) was never a pair
    assert sc.set_tier_static(exn, T4) and exn.cfg.class_pairs == ((0, 1), (1, 2))
    ex2 = types.SimpleNamespace(cfg=types.SimpleNamespace(tier_class=ehm.DEFAULT_TIER_CLASS), tuner=None)        # the v2 table is never renumbered
    assert sc.set_tier_static(ex2, T1) is True and ex2.cfg.tier_class == (0, ehm.STATIC_CLASS, 1, 2)


# ------------------------------------------------------------------------------------------------------------------------------- the executor: take, caps, admission
L_, E_ = 4, 160


def _executor(tc=TC5, pairs=PAIRS5, flip_ready=True):
    rng = np.random.default_rng(21)
    worlds = [_world(rng, E_) for _ in range(L_)]
    tier_of = np.stack([w[1] for w in worlds]).astype(np.uint8)
    heat = np.stack([w[0] for w in worlds])
    heat[:, :] = np.where(tier_of == T5, heat * 3.0 + 5.0, heat)                 # hot experts on the slowest partner
    cap = {0: 30 + 4, T1: 14 + 4, T2: 14 + 4, T4: 16 + 4, T5: 16 + 4}
    slot_of = np.full((L_, E_), -1, np.int16)
    cpu_row = np.full((L_, E_), -1, np.int32)
    for l in range(L_):
        for t in (0, T1, T2, T4, T5):
            m = np.nonzero(tier_of[l] == t)[0]
            slot_of[l, m] = np.arange(len(m))
        m = np.nonzero(tier_of[l] == 3)[0]
        cpu_row[l, m] = np.arange(len(m))
    from flliper.srt.layers.moe.formhp_swaps import TierTables

    s = sc.CascadeSettings()   # (flip defaults to True)
    ex = sc.CascadeExecutor(TierTables(tier_of, slot_of, cpu_row), s.executor_config(pairs, tier_class=tc), s, top_k=8)
    ex.heat[:] = heat
    ex.peer_bw = {T1: 1.0, T2: 1.0, T4: 0.5, T5: 0.2}
    return ex, cap


def test_the_executor_plans_a_hot_v100b_expert_up_across_the_boundary_through_the_take_and_the_flip_admission():
    ex, cap = _executor()
    taken_any = []

    def admit_factory(flip):
        def admit(prog):
            if sc.pair_route(prog) != "peer_peer":
                return True
            if not flip:
                return False
            return True

        admit.pp_ok = bool(flip)
        return admit

    chosen, planned, link, deferred = ex.plan_programs(admit_factory(True))
    pp = [p for p in chosen if sc.pair_route(p) == "peer_peer"]
    assert pp, "a hot expert on the slowest partner card must be exchanged across a boundary"
    classes = [int(TC5[p.swap.promote_from]) for p in pp]
    for p in pp:
        a, b = int(TC5[p.swap.promote_from]), int(TC5[p.swap.demote_from])
        assert a == b + 1 and a >= 2                                   # one boundary up, never a class skipped
    # without the flip the partner exchanges are not planned at all (no refusal noise)
    ex2, _ = _executor()
    ch2, *_ = ex2.plan_programs(admit_factory(False))
    assert not [p for p in ch2 if sc.pair_route(p) == "peer_peer"]
    assert classes


def test_rule_inversions_busy_layers_and_pp_gaps_know_the_boundaries():
    ex, _cap = _executor()
    cpu_c, last, multi = ex._class_geometry()
    assert (cpu_c, last, multi) == (4, 3, True)
    s = ex.settings
    pg = ex._pp_gaps({"peer_peer": 11.5})
    assert set(pg) == {1, 2} and all(v == 11.5 for v in pg.values())            # no class gaps measured: the route's seed
    ex._tier_gap = {T1: 40.0, T2: 40.0, T4: 20.0, T5: 8.0}                      # host_peer gap per partner tier: a slower card pays after fewer lookups
    pg = ex._pp_gaps({"peer_peer": 11.5})
    assert pg[1] == pytest.approx(1.0 / (1.0 / 20.0 - 1.0 / 40.0)) and pg[2] == pytest.approx(1.0 / (1.0 / 8.0 - 1.0 / 20.0))
    busy = ex._busy_pp(s, pg)
    assert set(busy) == {1, 2} and busy[2].any()
    ex._pp_gap_now = pg
    assert ex.rule_inversions() > 0
    ex1, _ = _executor(TC1, ehm.neighbor_class_pairs(TC1))
    assert ex1._pp_gaps({"peer_peer": 11.5}) == {} and ex1._busy_pp(s, {}) == {}


def test_the_tuner_prices_the_partner_route_and_feeds_its_three_roles_in_the_five_class_table():
    from flliper.srt.layers.moe import formhp_swap_tune as tune

    assert "peer_peer" in tune.ROUTES and tune.ROUTES[:3] == ("host_peer", "host_cpu", "peer_cpu")
    assert tune.role_of_class(0, 4) == 0 and tune.role_of_class(1, 4) == 1 and tune.role_of_class(3, 4) == 1 and tune.role_of_class(4, 4) == 2
    assert tune.role_of_class(ehm.STATIC_CLASS, 4) is None and tune.role_of_class(2, 2) == 2
    s = sc.CascadeSettings()
    tn = tune.SwapTuner(s, layers=4, tier_class={t: int(c) for t, c in enumerate(TC5)})
    assert tn.gap("peer_peer").value == s.seed_gap_peer_peer and tn.gap("peer_peer").source == "seed"


# ------------------------------------------------------------------------------------------------------------------------------- the admission of a partner<->partner pair
def _plan_ctx(flip, relay=True, caps_slots=64):
    """the driver half: admit(prog) of ``_plan_compute_inner`` on a double (only the closure that matters)"""
    d = object.__new__(sc.CascadeSwapDriver)
    ex, cap = _executor()
    d.executor = ex
    d.settings = ex.settings
    d.seat_of_tier = {T1: 0, T2: 1, T4: 2, T5: 3}
    d.external_seats = frozenset({2, 3})
    d.mailbox = types.SimpleNamespace(slots=caps_slots, bar=None, vlanes={})
    d.store = types.SimpleNamespace(cpu={l: [object()] * 200 for l in range(L_)}, host=types.SimpleNamespace(blocks={}))
    d._cap = lambda l, t: cap.get(int(t), 0)
    d._flip_ready = lambda: flip
    d._local_ok = lambda: True
    d.skips = {}
    d._lent_tier_code = lambda: 99
    d.v100_room = False
    d._lookups = lambda: (0, 0)
    d._lookups_at_commit = (0, 0)
    d.urgent_now = lambda: False
    d.room_now = lambda: False
    return d, ex, cap


def test_the_pp_admission_counts_the_mailbox_halves_of_both_seats_and_needs_the_flip(monkeypatch):
    from flliper.srt.layers.moe.formhp_swaps import build_pair_ops

    d, ex, cap = _plan_ctx(True, caps_slots=2)
    captured = {}

    def fake_programs(admit):
        captured["admit"] = admit
        return [], {}, 0, 0

    monkeypatch.setattr(ex, "plan_programs", fake_programs)
    sc.CascadeSwapDriver._plan_compute_inner(d, False)
    admit = captured["admit"]
    assert admit.pp_ok is True
    t = ex.tables
    # an exchange of layer 0: a v100b expert (hot) with a v100a expert -> two V100 -> V100 halves: v100b UP + v100a DOWN, v100a UP + v100b DOWN
    l = 0
    e_hot = int(np.nonzero(np.asarray(t.tier_of[l]) == T5)[0][0])
    e_cold = int(np.nonzero(np.asarray(t.tier_of[l]) == T4)[0][0])
    sw = ehm.TieredSwap(promote=e_hot, demote=e_cold, promote_from=T5, demote_from=T4, gain=9.0)
    prog = build_pair_ops(t, l, sw, 1, lambda a, b: True)
    assert sc.pair_route(prog) == "peer_peer"
    assert admit(prog) is True
    e_hot2 = int(np.nonzero(np.asarray(t.tier_of[l]) == T5)[0][1])
    e_cold2 = int(np.nonzero(np.asarray(t.tier_of[l]) == T4)[0][1])
    prog2 = build_pair_ops(t, l, ehm.TieredSwap(promote=e_hot2, demote=e_cold2, promote_from=T5, demote_from=T4, gain=9.0), 1, lambda a, b: True)
    assert admit(prog2) is True                                      # 2 slots per direction and seat
    e_hot3 = int(np.nonzero(np.asarray(t.tier_of[l]) == T5)[0][2])
    e_cold3 = int(np.nonzero(np.asarray(t.tier_of[l]) == T4)[0][2])
    prog3 = build_pair_ops(t, l, ehm.TieredSwap(promote=e_hot3, demote=e_cold3, promote_from=T5, demote_from=T4, gain=9.0), 1, lambda a, b: True)
    assert admit(prog3) is False and admit.why[0] == "lane"           # the third would need a third UP slot on each seat


def test_without_the_flip_a_partner_pair_is_refused_by_name_and_not_planned(monkeypatch):
    from flliper.srt.layers.moe.formhp_swaps import build_pair_ops

    d, ex, cap = _plan_ctx(False)
    captured = {}
    monkeypatch.setattr(ex, "plan_programs", lambda admit: (captured.setdefault("admit", admit), [], {}, 0, 0)[1:])
    sc.CascadeSwapDriver._plan_compute_inner(d, False)
    admit = captured["admit"]
    assert admit.pp_ok is False
    t = ex.tables
    e_hot = int(np.nonzero(np.asarray(t.tier_of[0]) == T5)[0][0])
    e_cold = int(np.nonzero(np.asarray(t.tier_of[0]) == T4)[0][0])
    prog = build_pair_ops(t, 0, ehm.TieredSwap(promote=e_hot, demote=e_cold, promote_from=T5, demote_from=T4, gain=9.0), 1, lambda a, b: True)
    assert admit(prog) is False and admit.why[0] == "route"


def test_a_3080_to_v100_half_needs_the_peer_relay(monkeypatch):
    from flliper.srt.layers.moe.formhp_swaps import build_pair_ops

    monkeypatch.setenv("FLLIPER_FORMHP_PEER_RELAY", "0")
    d, ex, cap = _plan_ctx(True)
    captured = {}
    monkeypatch.setattr(ex, "plan_programs", lambda admit: (captured.setdefault("admit", admit), [], {}, 0, 0)[1:])
    sc.CascadeSwapDriver._plan_compute_inner(d, False)
    t = ex.tables
    e_hot = int(np.nonzero(np.asarray(t.tier_of[0]) == T4)[0][0])        # the v100a expert climbs to a 3080
    e_cold = int(np.nonzero(np.asarray(t.tier_of[0]) == T1)[0][0])       # the 3080 expert goes to the v100a: a 3080 -> V100 half: the relay
    prog = build_pair_ops(t, 0, ehm.TieredSwap(promote=e_hot, demote=e_cold, promote_from=T4, demote_from=T1, gain=9.0), 1, lambda a, b: True)
    assert captured["admit"](prog) is False and captured["admit"].why[0] == "route"


# ------------------------------------------------------------------------------------------------------------------------------- end to end on the CPU: plan -> admission -> flip remap -> job items
def test_end_to_end_the_plan_admits_partner_exchanges_remaps_them_to_spare_homes_and_builds_the_job_items(monkeypatch):
    d, ex, cap = _plan_ctx(True)
    d._p2p_ok = lambda a, b: True
    chosen, planned, link, deferred, *_ = sc.CascadeSwapDriver._plan_compute_inner(d, False)
    pp = [p for p in chosen if sc.pair_route(p) == "peer_peer"]
    assert pp, "no partner exchange planned"
    for p in pp:
        a, b = int(TC5[p.swap.promote_from]), int(TC5[p.swap.demote_from])
        assert a == b + 1 and a >= 2
    d.holder = {}
    d._row_backed = lambda *a, **k: False
    remap = d._remap_flip(chosen)
    assert remap is not None                                              # every final home is a spare (the admission counted them)
    job = sc._Job(1, remap[0], planned, link, deferred, t_plan=0.0, tick_plan=0, urgent=False)
    job.flip = True
    job.bar_on = False
    d._build_items(job)                                                   # the data path of every half exists (relay / v2v / host legs)
    assert job.v2v or job.relay
    for (l, e), (s_src, s_dst) in job.v2v.items():
        assert s_src in (2, 3) and s_src != s_dst
    n_up = {}
    for it in list(job.up) + list(job.bup):
        n_up[it[0]] = n_up.get(it[0], 0) + 1
    assert all(n <= d.mailbox.slots for n in n_up.values())
    d._check_flip(job.moves)                                              # the old homes keep serving: every destination a spare, every source the live home
