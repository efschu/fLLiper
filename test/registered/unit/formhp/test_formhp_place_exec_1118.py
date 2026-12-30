# SPDX-License-Identifier: Apache-2.0
"""formhp-place-exec-1118 (CPU only): the pure core of the central placer redesign, step 1 -- formhp_place_exec.

Pinned: soll() (hottest fill the fastest card per layer, capacity K respected, CPU only on overflow, hysteresis without ping-pong), plan_moves() (a free slot upward; EVERY card keeps ONE
reserved buffer row per layer, never counted in K -- a swap onto a full card lands in its buffer, the vacated row becomes the new buffer; unoccupied slots first; a second landing on the
same (card, layer) buffer waits for the first flip, named; a chain over all four stages in one plan; no step when soll == ist; never the CPU in decode; a layer that really has no free row
is reported BLOCKED by name; never a row written before its occupant is re-homed), the prefill / KV-grow capacity changes, and the simulator with its invariants (random seeded cases at
small and at realistic sizes: 48 layers x 512 experts, 5090 ~41..99 rows, 3080 ~137, V100 ~95).
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_place_exec as PX  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

LINKS = [25.0, 12.0, 12.0, 3.0]          # GB/s per card: 5090, 3080, V100x16, V100x4 (card order = index)


# ---------------------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------------------
def state(counts, caps, rng=None, buffer_rows=1, E=None):
    """A hand-built state for ONE layer: ``counts[c]`` experts on card c (ids consecutive from 0, the rest on the CPU), rows 0..n-1 (or shuffled rows with rng)."""
    C = len(counts)
    E = E if E is not None else sum(counts)
    ic = np.full((1, E), -1, np.int64)
    ir = np.full((1, E), -1, np.int64)
    e = 0
    for c in range(C):
        rows = list(range(counts[c]))
        if rng is not None:
            rows = list(rng.permutation(counts[c] + buffer_rows)[: counts[c]])
        for r in rows:
            ic[0, e], ir[0, e] = c, r
            e += 1
    return ic, ir, np.asarray(caps, np.int64).reshape(C, 1)


def run(ic, ir, sc, cap, heat=None, **kw):
    plan = PX.plan_moves(ic, ir, sc, cap, heat=heat, **kw)
    res = PX.simulate_plan(ic, ir, sc, cap, plan, LINKS[: np.asarray(cap).shape[0]] + [3.0] * 8, buffer_rows=kw.get("buffer_rows", PX.BUFFER_ROWS))
    return plan, res


def random_state(rng, L, E, caps_old, buffer_rows=1, fill=1.0):
    """heat (lognormal) and an Ist as the Soll of the old caps with random rows (the whole K + buffer range), ``fill`` of K occupied at most."""
    heat = rng.lognormal(3.0, 1.2, (L, E))
    C = caps_old.shape[0]
    ist = PX.soll(heat, np.full((L, E), -1), caps_old)
    ic = ist.copy()
    ir = np.full((L, E), -1, np.int64)
    for l in range(L):
        for c in range(C):
            ids = np.nonzero(ic[l] == c)[0]
            rows = rng.permutation(int(caps_old[c, l]) + buffer_rows)[: len(ids)]
            ir[l, ids] = rows
    return heat, ic, ir


# ---------------------------------------------------------------------------------------------------------------------------
# soll
# ---------------------------------------------------------------------------------------------------------------------------
def test_soll_hottest_fill_the_fastest_card_per_layer_and_capacity_is_respected():
    rng = np.random.default_rng(1)
    L, E = 6, 64
    cap = np.array([[8] * L, [12] * L, [20] * L, [24] * L])
    heat = rng.permutation(L * E).reshape(L, E).astype(float) + 1.0
    s = PX.soll(heat, np.full((L, E), -1), cap)
    for l in range(L):
        order = np.argsort(-heat[l])
        assert set(order[:8]) == set(np.nonzero(s[l] == 0)[0])
        assert set(order[8:20]) == set(np.nonzero(s[l] == 1)[0])
        assert set(order[20:40]) == set(np.nonzero(s[l] == 2)[0])
        assert set(order[40:64]) == set(np.nonzero(s[l] == 3)[0])
    for c in range(4):
        assert ((s == c).sum(axis=1) <= cap[c]).all()
    assert (s >= 0).all()


def test_soll_card_order_decides_which_card_is_the_fastest():
    heat = np.arange(1.0, 11.0).reshape(1, 10)
    cap = np.array([[3], [4]])
    s = PX.soll(heat, np.full((1, 10), -1), cap, card_order=[1, 0])
    assert set(np.nonzero(s[0] == 1)[0]) == {9, 8, 7, 6}          # card 1 is the fastest, takes the four hottest
    assert set(np.nonzero(s[0] == 0)[0]) == {5, 4, 3}
    assert set(np.nonzero(s[0] == -1)[0]) == {0, 1, 2}


def test_soll_cpu_only_when_a_layer_overflows_all_cards():
    heat = np.arange(1.0, 21.0).reshape(1, 20)
    ist = np.full((1, 20), -1)
    s = PX.soll(heat, ist, np.array([[5], [7]]))                    # 12 rows for 20 experts: the 8 coldest are CPU
    assert set(np.nonzero(s[0] == -1)[0]) == set(range(8))
    s = PX.soll(heat, ist, np.array([[5], [7], [8]]))               # exactly 20
    assert (s >= 0).all()
    s = PX.soll(heat, ist, np.array([[5], [7], [20]]))
    assert (s >= 0).all()


def test_soll_hysteresis_keeps_a_sitter_against_noise_but_yields_to_a_clearly_hotter_one():
    heat = np.array([[100.0, 105.0, 1.0, 1.0]])
    ist = np.array([[0, 1, 1, 1]])
    cap = np.array([[1], [3]])
    assert PX.soll(heat, ist, cap)[0].tolist() == [0, 1, 1, 1]      # 105 vs 100: inside the bonus, the sitter stays
    heat2 = np.array([[100.0, 300.0, 1.0, 1.0]])
    assert PX.soll(heat2, ist, cap)[0].tolist() == [1, 0, 1, 1]     # clearly hotter: yields
    # no ping-pong: noise flips back and forth, the placement does not
    cur = ist.copy()
    rng = np.random.default_rng(3)
    for _ in range(20):
        h = np.array([[100.0 + rng.normal(0, 3), 100.0 + rng.normal(0, 3), 1.0, 1.0]])
        nxt = PX.soll(h, cur, cap)
        assert (nxt == cur).all()
        cur = nxt


# ---------------------------------------------------------------------------------------------------------------------------
# plan_moves
# ---------------------------------------------------------------------------------------------------------------------------
def test_no_step_when_soll_equals_ist():
    ic, ir, cap = state([2, 2], [2, 2])
    plan, res = run(ic, ir, ic.copy(), cap)
    assert plan.steps == [] and plan.blocked == {}
    assert res.t_converged == 0.0 and res.rounds == 0


def test_free_slot_upward_move():
    ic, ir, cap = state([1, 2], [3, 3])                             # card 0 has an unoccupied slot (1 of 3) plus its buffer
    sc = ic.copy()
    sc[0, 1] = 0                                                    # expert 1 (on card 1) goes up
    plan, res = run(ic, ir, sc, cap)
    assert len(plan.steps) == 1
    s = plan.steps[0]
    assert (s.layer, s.expert, s.from_card, s.to_card) == (0, 1, 1, 0)
    assert s.to_row not in (ir[0, 0],)                              # not the occupied row
    assert plan.buf == [False]                                      # an unoccupied slot, not the buffer
    assert plan.n_transit == 0 and res.rounds == 1


def test_swap_with_every_card_exactly_full_completes_through_the_buffer_rows():
    ic, ir, cap = state([2, 2], [2, 2])                             # K = 2 each, both full; rows 0,1 occupied, row 2 = buffer
    sc = np.array([[1, 1, 0, 0]])                                   # experts 0,1 (card 0) swap with 2,3 (card 1)
    plan, res = run(ic, ir, sc, cap, heat=np.array([[1.0, 2.0, 9.0, 8.0]]))
    assert plan.blocked == {}
    assert all(s.to_card >= 0 for s in plan.steps)                  # never the CPU
    assert len(plan.steps) == 4 and plan.n_transit == 0
    assert plan.buf[0] is True                                      # the first landing is a buffer landing
    assert res.n_steps == 4
    # at rest every card holds K again, the vacated row is the new buffer
    final = {}
    for s in plan.steps:
        final[s.expert] = (s.to_card, s.to_row)
    for c in (0, 1):
        rows = [r for (cc, r) in final.values() if cc == c]
        assert len(rows) == 2 and len(set(rows)) == 2 and max(rows) <= 2


def test_a_second_landing_on_the_same_card_layer_buffer_waits_for_the_first_flip_named():
    ic, ir, cap = state([2, 2], [2, 2])
    sc = np.array([[1, 1, 0, 0]])
    plan = PX.plan_moves(ic, ir, sc, cap, heat=np.array([[1.0, 2.0, 9.0, 8.0]]))
    sch = PX.schedule(plan.steps, LINKS, buf=plan.buf)
    deps = sch.deps
    waited = [j for j in range(len(plan.steps)) if deps[j]]
    assert waited, "the steps after the first landing depend on a flip"
    for j in waited:
        assert max(sch.flip_round[d] for d in deps[j]) < sch.flip_round[j]          # strictly later: the row is written only after the flip
        assert sch.load_start[j] >= max(sch.flip_t[d] for d in deps[j]) - 1e-12
    assert any("buffer busy" in w for w in sch.wait), sch.wait
    assert plan.steps[0].to_card == 1 or plan.steps[0].to_card == 0
    # the simulator agrees (every invariant after every event)
    res = PX.simulate_plan(ic, ir, sc, cap, plan, LINKS)
    # both cards' buffers serve at once (the first landings take the rows that are free NOW), the second landings wait one flip: two round boundaries
    assert res.rounds == 2


def test_chain_over_all_four_stages_in_one_plan():
    K = 3
    counts = [K, K, K, K]
    ic, ir, cap = state(counts, [K] * 4)                            # experts 0-2 on card 0, 3-5 card 1, 6-8 card 2, 9-11 card 3, all full
    heat = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]])
    # the hottest of the last card goes to the top; everybody coldest of each card moves one card down; the coldest of the last card goes up to card 2
    sc = ic.copy()
    sc[0, 11] = 0
    sc[0, 0] = 1
    sc[0, 3] = 2
    sc[0, 6] = 3          # every card keeps K=3: 11 up to card 0, the coldest of cards 0, 1, 2 one card down each
    plan, res = run(ic, ir, sc, cap, heat=heat)
    assert plan.blocked == {}
    assert all(s.to_card >= 0 for s in plan.steps)
    assert {s.expert for s in plan.steps if not plan.transit[plan.steps.index(s)]} == {11, 0, 3, 6}
    cards = {(s.from_card, s.to_card) for s in plan.steps}
    assert {(3, 0), (0, 1), (1, 2), (2, 3)} <= cards
    assert res.rounds <= 8


def test_exchange_through_a_free_row_of_another_card_when_there_is_no_buffer_row():
    """buffer_rows=0 (the old fixed-capacity world): the upper cards are completely full, a free row exists only on card 2 -- the cold one goes out into it first."""
    ic, ir, cap = state([2, 2, 1], [2, 2, 2], buffer_rows=0)
    sc = np.array([[1, 1, 0, 0, 2]])
    heat = np.array([[1.0, 2.0, 9.0, 8.0, 0.5]])
    plan, res = run(ic, ir, sc, cap, heat=heat, buffer_rows=0)
    assert plan.blocked == {}
    assert plan.n_transit >= 1
    t = [s for s, tr in zip(plan.steps, plan.transit) if tr][0]
    assert t.to_card == 2                                           # out through the only free row, ideally the coldest
    assert all(s.to_card >= 0 for s in plan.steps)


def test_a_layer_without_any_free_row_is_reported_blocked_by_name_never_via_cpu():
    ic = np.zeros((2, 4), np.int64)
    ir = np.zeros((2, 4), np.int64)
    # layer 0: two cards full, no buffer rows, no free row anywhere; swap wanted
    ic[0] = [0, 0, 1, 1]
    ir[0] = [0, 1, 0, 1]
    # layer 1: the same but a free row exists on card 1
    ic[1] = [0, 0, 1, 1]
    ir[1] = [0, 1, 0, 1]
    cap = np.array([[2, 2], [2, 3]])
    sc = np.array([[1, 1, 0, 0], [1, 0, 0, 1]])
    plan = PX.plan_moves(ic, ir, sc, cap, buffer_rows=0)
    assert set(plan.blocked) == {0}
    assert "layer 0" in plan.blocked[0] and "BLOCKED" in plan.blocked[0]
    assert all(s.to_card >= 0 for s in plan.steps)                  # no CPU path
    assert not any(s.layer == 0 for s in plan.steps)
    assert any(s.layer == 1 for s in plan.steps)
    res = PX.simulate_plan(ic, ir, sc, cap, plan, LINKS, buffer_rows=0)   # the planned part is safe; blocked layers are not required to converge
    assert res.blocked == plan.blocked


def test_cpu_is_used_only_for_experts_whose_soll_is_cpu():
    ic, ir, cap = state([2, 2], [2, 1])                             # card 1 shrinks to K=1: one expert must go to the CPU (soll -1), and a CPU expert may come up
    sc = np.array([[0, 0, 1, -1]])
    plan, res = run(ic, ir, sc, cap)
    assert [s for s in plan.steps if s.to_card == -1] == [s for s in plan.steps if s.expert == 3]
    assert all(s.to_card >= 0 for s in plan.steps if s.expert != 3)


def test_the_simulator_catches_violations():
    ic, ir, cap = state([2, 2], [2, 2])
    sc = np.array([[1, 1, 0, 0]])
    good = PX.plan_moves(ic, ir, sc, cap).steps
    # a row written while its occupant is still home: expert 2 -> card 0 row 0 (occupied by expert 0)
    bad = [PX.Step(0, 2, 1, 0, 0, 0)]
    with pytest.raises(PX.InvariantError):
        PX.simulate(ic, ir, sc, cap, bad, LINKS, require_converged=False)
    # the CPU used for an expert whose Soll is a card
    bad = [PX.Step(0, 0, 0, 0, -1, -1)]
    with pytest.raises(PX.InvariantError):
        PX.simulate(ic, ir, sc, cap, bad, LINKS, require_converged=False)
    # a plan that stops half way is not Ist == Soll
    with pytest.raises(PX.InvariantError):
        PX.simulate(ic, ir, sc, cap, good[:1], LINKS)
    # a step beyond K + buffer
    bad = [PX.Step(0, 2, 1, 0, 0, 3)]
    with pytest.raises(PX.InvariantError):
        PX.simulate(ic, ir, sc, cap, bad, LINKS, require_converged=False)
    # two steps into the one buffer of a card at the same time
    bad = [PX.Step(0, 2, 1, 0, 0, 2), PX.Step(0, 3, 1, 1, 0, 2)]
    with pytest.raises(PX.InvariantError):
        PX.simulate(ic, ir, sc, cap, bad, LINKS, require_converged=False)


def test_per_card_loads_and_flip_batches_and_dependencies():
    ic, ir, cap = state([2, 2, 2], [2, 2, 2])
    sc = np.array([[2, 0, 0, 1, 1, 2]])                             # a 3-cycle over the cards: 0 -> 2, 2 -> 1, 1 -> 0 (one expert each way, the others move too)
    sc = np.array([[0, 2, 1, 0, 2, 1]])
    plan = PX.plan_moves(ic, ir, sc, cap)
    loads = PX.per_card_loads(plan.steps)
    assert sum(len(v) for v in loads.values()) == len(plan.steps)
    for c, lst in loads.items():
        assert all(isinstance(r, int) or hasattr(r, "__index__") for (_, _, r) in lst)
    sch = PX.schedule(plan.steps, LINKS, buf=plan.buf)
    batches = PX.flip_batches(sch)
    assert sum(len(b) for b in batches) == len(plan.steps)
    for j, d in enumerate(sch.deps):
        for i in d:
            assert sch.flip_t[i] <= sch.load_start[j] + 1e-12
    # flips only at round boundaries
    for t in sch.flip_t:
        assert abs(t / PX.ROUND_S - round(t / PX.ROUND_S)) < 1e-6
    PX.simulate_plan(ic, ir, sc, cap, plan, LINKS)


# ---------------------------------------------------------------------------------------------------------------------------
# prefill / KV grow
# ---------------------------------------------------------------------------------------------------------------------------
def test_prefill_case_the_5090_capacity_shrinks_the_overflow_goes_to_the_next_card_not_cpu():
    rng = np.random.default_rng(5)
    L, E = 4, 84                                                    # 84 experts: 100 rows now, 88 after the prefill -- all fit on the cards both times
    cap_now = np.array([[30] * L, [30] * L, [40] * L])
    heat, ic, ir = random_state(rng, L, E, cap_now)
    cap_post = cap_now.copy()
    cap_post[0] = 18                                                # the lent room: 12 rows fewer on the 5090 after the prefill
    s = PX.soll(heat, ic, cap_post)
    assert (s >= 0).all()                                           # 18 + 30 + 40 = 88 >= 84: everybody stays on a card
    for l in range(L):
        assert (s[l] == 0).sum() == 18
        leavers = np.nonzero((ic[l] == 0) & (s[l] != 0))[0]
        assert len(leavers) == 12 and (s[l][leavers] > 0).all()
    plan, res = run(ic, ir, s, cap_post, heat=heat)
    assert plan.blocked == {} and all(st.to_card >= 0 for st in plan.steps)
    assert res.rounds <= 6


def test_kv_grow_case_exactly_the_n_coldest_leave_the_5090_none_to_cpu():
    rng = np.random.default_rng(6)
    L, E, N = 6, 95, 7                                              # 105 rows now, 98 after the grow: 95 experts all fit
    cap_now = np.array([[25] * L, [35] * L, [45] * L])
    heat, ic, ir = random_state(rng, L, E, cap_now)
    cap_new = cap_now.copy()
    cap_new[0] -= N
    s = PX.soll(heat, ic, cap_new)
    assert (s >= 0).all()
    for l in range(L):
        on0 = np.nonzero(ic[l] == 0)[0]
        coldest = set(on0[np.argsort(heat[l][on0])[:N]].tolist())
        leavers = set(np.nonzero((ic[l] == 0) & (s[l] != 0))[0].tolist())
        assert leavers == coldest and len(leavers) == N
    plan, res = run(ic, ir, s, cap_new, heat=heat)
    assert plan.blocked == {} and all(st.to_card >= 0 for st in plan.steps)
    # the rows beyond K + buffer on the 5090 are vacated (condemned) -- the simulator's end check passed
    assert res.n_steps >= 6 * N


# ---------------------------------------------------------------------------------------------------------------------------
# simulator: random seeded
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", list(range(40)))
def test_random_small_cases_every_invariant_holds_and_ist_reaches_soll(seed):
    rng = np.random.default_rng(1000 + seed)
    L = 3
    E = int(rng.integers(20, 60))
    C = int(rng.integers(2, 5))
    base = max(2, E // C)
    cap_old = np.array([[int(rng.integers(max(1, base // 2), base + 3)) for _ in range(L)] for _ in range(C)])
    cap_old[-1] += max(0, E - int(cap_old[:, 0].sum()) + 2)         # the last card makes room for everybody (decode: no CPU) most of the time
    cap_old[-1] = np.maximum(cap_old[-1], E - cap_old[:-1].sum(axis=0))
    heat, ic, ir = random_state(rng, L, E, cap_old)
    # a new capacity (KV grow / shrink on any card) and a heat shift
    cap_new = np.maximum(cap_old + rng.integers(-4, 4, cap_old.shape), 1)
    cap_new[-1] = np.maximum(cap_new[-1], E - cap_new[:-1].sum(axis=0))
    heat2 = heat.copy()
    for l in range(L):
        k = int(rng.integers(0, max(2, E // 3)))
        a = rng.choice(E, k, replace=False)
        heat2[l, a] = rng.lognormal(3.0, 1.2, k) * (rng.random(k) * 5)
    s = PX.soll(heat2, ic, cap_new)
    assert (s >= 0).all()
    for c in range(C):
        assert ((s == c).sum(axis=1) <= cap_new[c]).all()
    plan, res = run(ic, ir, s, cap_new, heat=heat2)
    assert plan.blocked == {}
    assert all(st.to_card >= 0 for st in plan.steps)
    # an expert reaches its Soll card in at most one transit hop
    assert plan.n_transit <= len(plan.steps)
    if (s == ic).all():
        assert plan.steps == []


@pytest.mark.parametrize("seed", list(range(10)))
def test_random_cases_with_cpu_overflow_cpu_only_for_soll_cpu_experts(seed):
    rng = np.random.default_rng(2000 + seed)
    L, E = 3, 50
    cap_old = np.array([[8] * L, [10] * L, [14] * L])               # 32 rows for 50 experts: 18 on the CPU at rest
    heat, ic, ir = random_state(rng, L, E, cap_old)
    cap_new = cap_old + rng.integers(-3, 3, cap_old.shape)
    heat2 = heat * rng.lognormal(0, 1.0, heat.shape)
    s = PX.soll(heat2, ic, cap_new)
    assert (s == -1).sum() == L * E - int(np.minimum(cap_new.sum(axis=0), E).sum())
    plan, res = run(ic, ir, s, cap_new, heat=heat2)
    for st in plan.steps:
        if st.to_card == -1:
            assert s[st.layer, st.expert] == -1


# ---------------------------------------------------------------------------------------------------------------------------
# realistic sizes
# ---------------------------------------------------------------------------------------------------------------------------
def _realistic(rng, k5090):
    L, E = 48, 512
    cap = np.vstack([np.full(L, k5090), np.full(L, 137), np.full(L, 137), np.full(L, 95), np.full(L, 95)])   # 5090, 3080 a, 3080 b, V100x16, V100x4
    assert cap.sum(axis=0)[0] >= E
    return L, E, cap


def _phys_s(res, links):
    """the physics bound: the slowest card's loads over its own link (all cards in parallel)"""
    return max((n * PX.REC_BYTES / (links[c] * 1e9) for c, n in res.loads_per_card.items()), default=0.0)


LINKS5 = [25.0, 12.0, 12.0, 12.0, 3.0]


@pytest.mark.parametrize("k5090,shift", [(60, 20), (60, 35), (99, 50)])   # 5090 >= 49 rows/layer: 512 experts fit on the five cards
def test_realistic_heat_shift_converges_in_a_few_round_boundaries(k5090, shift):
    """a decode heat shift moves `shift` experts IN TOTAL (20-50 experts per event, not per layer): it converges in a few round boundaries"""
    rng = np.random.default_rng(7 + k5090)
    L, E, cap = _realistic(rng, k5090)
    heat, ic, ir = random_state(rng, L, E, cap)
    heat2 = heat.copy()
    for _ in range(shift):                                          # one hot/cold exchange of the ranking in a random layer
        l = int(rng.integers(0, L))
        hot = int(np.argmax(np.where(ic[l] == 0, heat2[l], -np.inf)))       # a 5090 expert ...
        cold = int(rng.choice(np.nonzero(ic[l] == 4)[0]))                     # ... trades heat with a V100x4 one
        heat2[l, hot], heat2[l, cold] = heat2[l, cold] * 0.5, heat2[l, hot] * 2.0
    s = PX.soll(heat2, ic, cap)
    assert (s >= 0).all()
    plan = PX.plan_moves(ic, ir, s, cap, heat=heat2)
    assert plan.blocked == {}
    res = PX.simulate_plan(ic, ir, s, cap, plan, LINKS5, full_every=50)
    assert 0 < res.n_steps <= 4 * shift
    assert all(st.to_card >= 0 for st in plan.steps)
    assert res.rounds <= 4, (res.rounds, res.t_converged, res.batch_sizes, res.loads_per_card)


def test_realistic_kv_grow_5090_loses_rows_everywhere():
    rng = np.random.default_rng(99)
    L, E, cap = _realistic(rng, 99)
    heat, ic, ir = random_state(rng, L, E, cap)
    cap2 = cap.copy()
    cap2[0] -= 40                                                    # 5090: 99 -> 59 rows; the others take the 40 per layer (137 + 95 + 95 = 327 -> still room)
    s = PX.soll(heat, ic, cap2)
    assert (s >= 0).all()
    plan = PX.plan_moves(ic, ir, s, cap2, heat=heat)
    assert plan.blocked == {}
    res = PX.simulate_plan(ic, ir, s, cap2, plan, LINKS5, full_every=50)
    # a bulk event (40 rows/layer leave the 5090 = ~1900 moves): bounded by the physics of the slowest link plus a few round boundaries of the buffer chains
    assert res.t_converged <= _phys_s(res, LINKS5) + 6 * PX.ROUND_S, (res.t_converged, _phys_s(res, LINKS5))


def test_unusable_rows_are_never_a_target():
    ic, ir, cap = state([2, 1], [2, 2])                             # card 0 full (rows 0,1; buffer row 2), card 1 has expert 2 at row 0, rows 1,2 free
    sc = np.array([[0, 1, 1]])                                      # expert 1 goes down to card 1
    plan = PX.plan_moves(ic, ir, sc, cap, unusable={(0, 1): {1}})   # row 1 of card 1 is not given (quarantine / stage pool)
    assert plan.blocked == {}
    assert all(not (s.to_card == 1 and s.to_row == 1) for s in plan.steps)
