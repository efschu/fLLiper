# SPDX-License-Identifier: Apache-2.0
"""P0C-PUBLISH-BUDGET (03.11.): the KV-DOWN publish runs inside the slice, in rotation, and the pass names itself every minute. CPU only.

Boot A (boot_weg2_dkrnfnvfp4bbar1sw311031101_0ce6c4b38e_1103_110138.D.log): ``KvDown._pass`` -> ``demote_above`` ->
``_publish_chains`` -> ``publish_unbacked_sweep`` ran AFTER the 20 ms slice with no bound of its own, once a second, 830-970 ms a pass
(``refused_by=arena_claim:128,parent_unbacked:6529``), the effective decode round 31 -> 211 ms; the pass line printed only on a changed key (the last
one, ``ms=281.6``) and the storm stood in no KV-DOWN line.

Pinned here (the danger directions have their mutants):
  * the publish gets what the demotion left of the slice, at least the floor; the sweep ends with ``stopped=budget`` and what it did not reach stays
    un-backed on the card (nothing leaves because of the budget);
  * the chains go in rotation: a chain the cut pass did not reach is the first of the next one -- a head chain that is refused every pass never starves
    the chains behind it (MUTANT: no rotation -> the tail chains are never served);
  * switch off = the unbounded publish of before (no clock handed to the sweep);
  * the minute line sums EVERY pass (the pass line prints only on a changed key);
  * the live lines: ON with the inputs, BLOCKED with the reason, FEATURE-EFFECT name=kvdown-publish.
"""

from __future__ import annotations

import importlib.util
import logging
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kv_down as kd  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_p0c_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _sibling("test_formhp_kvdown_1028")  # the fake tree, the stage world
_Tree, _Alloc, _setup = T._Tree, T._Alloc, T._setup


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    kd._reset_publish_state_for_tests()
    fe.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_EVERY_S", "0")
    yield
    ke.set_boot_tokens(None)
    ke.install(None)
    kd._reset_publish_state_for_tests()
    fe.reset_for_tests()


class _BudgetTree(_Tree):
    """A tree whose sweep behaves like the real one where it matters here: ``clock.expired()`` is asked before every node, a node costs
    ``cost_ms`` of the (fake) pass clock, a node in ``refuse`` is refused, any other is backed; ``walked`` and ``stopped`` as the real stats."""

    def __init__(self, alloc, tk, cost_ms=11.0):
        super().__init__(alloc)
        self.tk, self.cost_ms, self.refuse = tk, cost_ms, set()
        self.sweeps = []  # (ids handed, clock handed)

    def publish_unbacked_sweep(self, max_issue=64, first=None, chain_only=False, clock=None):
        assert chain_only and first is not None
        self.sweeps.append(([n.id for n in first], clock))
        st = {"unbacked": 0, "issued": 0, "refused": 0, "arena_refused": 0, "walked": 0}
        for n in first:
            if clock is not None and clock.expired():
                st["stopped"] = "budget"
                break
            st["walked"] += 1
            st["unbacked"] += 1
            self.tk["now"] += self.cost_ms / 1000.0
            if n.id in self.refuse:
                st["refused"] += 1
                st["arena_refused"] += 1
                continue
            if st["issued"] >= max_issue:
                continue
            n.component_data[0].host_value = "host"
            st["issued"] += 1
        return st


def _kd_world(monkeypatch, n_chains=4, cost_ms=11.0, anchor_slice=20.0):
    """A pending KV shrink with ``n_chains`` single-node kept (un-backed, childless) chains above the wanted stage; returns (kdn, tree, tk, nodes)."""
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_SLICE_MS", str(anchor_slice))
    w, t, caps, alloc, _tree, s = _setup(monkeypatch)
    tk = {"now": 0.0}
    tree = _BudgetTree(alloc, tk, cost_ms)
    s.tree_cache = tree
    a = tree.add("A", range(1, 901), t=1.0)
    nodes = [tree.add(f"U{i}", range(901 + 700 * i, 901 + 700 * (i + 1)), a, l2=False, t=2.0 + i) for i in range(n_chains)]
    kdn = s._formhp_mem_sched.compactor
    kdn.perf = lambda: tk["now"]
    kdn_clock = {"now": 1000.0}
    kdn.clock = lambda: kdn_clock["now"]
    w.ex._last_grow_t = -1e9
    w.ex._last_stage_grow_t = -1e9
    w.ex._need_win = ke.PeakWindow()
    return kdn, tree, tk, nodes, kdn_clock, w


def _run_pass(kdn, clk):
    clk["now"] += 5.0  # past the gap between two passes
    return kdn(0, False, 6500)


# ------------------------------------------------------------------------------------------------ the budget
def test_the_publish_gets_what_the_demotion_left_of_the_slice_and_at_least_the_floor(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_SLICE_MS", "20")
    assert kd.publish_budget_ms(20.0, 0.0) == 20.0
    assert kd.publish_budget_ms(20.0, 15.0) == 5.0
    assert kd.publish_budget_ms(20.0, 25.0) == 4.0  # the floor: a busy demotion never starves the publish
    assert kd.publish_budget_ms(None, 3.0) == 17.0  # no slice (=0): the default slice is booked
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_PUBLISH_BUDGET", "0")
    assert kd.publish_budget_ms(20.0, 0.0) is None


def test_the_sweep_ends_at_the_budget_and_what_it_did_not_reach_stays_on_the_card(monkeypatch):
    kdn, tree, tk, nodes, clk, w = _kd_world(monkeypatch, n_chains=4, cost_ms=11.0)
    tree.refuse = {n.id for n in nodes}  # the arena refuses every one: nothing is backed
    _run_pass(kdn, clk)
    ids, sc = tree.sweeps[0]
    assert sc is not None and abs(sc.budget - 0.020) < 1e-9, "the sweep got the slice's 20 ms as its own wall clock"
    assert sc.stop_reason == "budget", "4 chains of one node (11 ms each) against 20 ms: the clock ended the sweep"
    assert len(ids) == 4 and len(tree.sweeps) == 1
    assert tree.evicted_ids == [] and all(not n.evicted for n in nodes), "nothing left the card"
    assert kdn.counters["kept_unsecured"] == 4


def test_the_pass_result_names_what_the_publish_cost_and_left(monkeypatch):
    kdn, tree, tk, nodes, clk, w = _kd_world(monkeypatch, n_chains=4, cost_ms=11.0)
    tree.refuse = {n.id for n in nodes}
    res = kd.demote_above(tree, 1001, budget_ms=20.0, clock=kdn.perf)
    assert res.publish_cut and res.publish_nodes == 4 and res.publish_walked == 2 and res.publish_deferred == 2
    assert abs(res.publish_ms - 22.0) < 1e-6 and abs(res.publish_budget_ms - 20.0) < 1e-6
    assert res.publish_refused == 2 and res.published == 0


def test_switch_off_is_the_unbounded_publish_of_before(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_PUBLISH_BUDGET", "0")
    kdn, tree, tk, nodes, clk, w = _kd_world(monkeypatch, n_chains=4, cost_ms=11.0)
    tree.refuse = {n.id for n in nodes}
    with caplog.at_level(logging.INFO):
        _run_pass(kdn, clk)
    ids, sc = tree.sweeps[0]
    assert sc is None, "no clock handed to the sweep: unbounded as before"
    assert any("P0C-PUBLISH BLOCKED reason=switch_off" in r.getMessage() for r in caplog.records)


# ------------------------------------------------------------------------------------------------ the rotation (danger: chains stay un-backed)
def _serve_all(monkeypatch, passes):
    """Chain 0 is refused in every pass (a full arena for it), chains 1-3 are grantable: a budget that fits two nodes."""
    kdn, tree, tk, nodes, clk, w = _kd_world(monkeypatch, n_chains=4, cost_ms=11.0)
    tree.refuse = {nodes[0].id}
    for _ in range(passes):
        _run_pass(kdn, clk)
    return tree, nodes, kdn


def test_a_head_chain_that_is_refused_every_pass_does_not_starve_the_chains_behind_it(monkeypatch):
    tree, nodes, kdn = _serve_all(monkeypatch, passes=3)
    # pass 1 reaches chains 0 (refused) and 1 (backed), cuts; pass 2 resumes at chain 2 ... every grantable chain is backed within 3 passes
    assert [n.backuped for n in nodes] == [False, True, True, True], [n.backuped for n in nodes]


def test_mutant_no_rotation_leaves_the_tail_chains_un_backed(monkeypatch):
    """MUTANT (danger direction: the budget leaves chains un-backed for good): the cursor is ignored, every pass starts with the refused head."""
    monkeypatch.setattr(kd, "_rotate_chains", lambda chains, cursor: chains)
    # TWO refused heads: without the rotation the budget (two nodes a pass) is spent on them for good
    kdn2, tree2, tk2, nodes2, clk2, w2 = _kd_world(monkeypatch, n_chains=4, cost_ms=11.0)
    tree2.refuse = {nodes2[0].id, nodes2[1].id}
    for _ in range(4):
        _run_pass(kdn2, clk2)
    assert [n.backuped for n in nodes2[2:]] == [False, False], "no rotation: the chains behind the refused heads are never served"


def test_two_refused_heads_are_passed_by_the_rotation(monkeypatch):
    kdn, tree, tk, nodes, clk, w = _kd_world(monkeypatch, n_chains=4, cost_ms=11.0)
    tree.refuse = {nodes[0].id, nodes[1].id}
    for _ in range(4):
        _run_pass(kdn, clk)
    assert [n.backuped for n in nodes[2:]] == [True, True], "the cursor moved past the refused heads"


def test_a_kept_chain_is_backed_then_demoted_by_the_same_machine(monkeypatch):
    """End to end: the budgeted passes back the chains in turns, a backed leaf leaves at the next pass, the stage comes down."""
    kdn, tree, tk, nodes, clk, w = _kd_world(monkeypatch, n_chains=3, cost_ms=11.0)
    for _ in range(6):
        _run_pass(kdn, clk)
    assert all(n.backuped for n in nodes) and set(tree.evicted_ids) == {n.id for n in nodes}


def test_no_budget_cut_when_everything_fits(monkeypatch):
    kdn, tree, tk, nodes, clk, w = _kd_world(monkeypatch, n_chains=2, cost_ms=5.0)
    res = kd.demote_above(tree, 1001, budget_ms=20.0, clock=kdn.perf)
    assert not res.publish_cut and res.publish_walked == 2 and res.publish_deferred == 0 and res.published == 2
    assert kd._PUB["above"]["cursor"] is None


# ------------------------------------------------------------------------------------------------ the live lines
def test_on_line_carries_its_inputs_once_per_state(monkeypatch, caplog):
    kdn, tree, tk, nodes, clk, w = _kd_world(monkeypatch, n_chains=4, cost_ms=11.0)
    tree.refuse = {n.id for n in nodes}
    with caplog.at_level(logging.INFO):
        for _ in range(3):
            _run_pass(kdn, clk)
    on = [r.getMessage() for r in caplog.records if "P0C-PUBLISH ON" in r.getMessage()]
    assert len(on) == 1, on
    for field in ("budget_ms=20.0", "slice_ms=20.0", "min_ms=4.0", "max_issue=32", "chains=4", "nodes=4"):
        assert field in on[0], (field, on[0])


def test_blocked_line_names_the_reason_when_publish_max_is_zero(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_PUBLISH_MAX", "0")
    kdn, tree, tk, nodes, clk, w = _kd_world(monkeypatch, n_chains=2)
    with caplog.at_level(logging.INFO):
        _run_pass(kdn, clk)
    assert tree.sweeps == []
    assert any("P0C-PUBLISH BLOCKED reason=publish_max" in r.getMessage() and "kept_nodes=2" in r.getMessage() for r in caplog.records)


def test_feature_effect_line_names_the_publish_cost_against_the_slice(monkeypatch, caplog):
    kdn, tree, tk, nodes, clk, w = _kd_world(monkeypatch, n_chains=4, cost_ms=11.0)
    tree.refuse = {n.id for n in nodes}
    for _ in range(3):
        _run_pass(kdn, clk)
    fe._STATE["t0"] = fe._clock() - 1e6  # the window is due
    lines = fe.tick()
    ln = [x for x in lines if "name=kvdown-publish" in x]
    assert ln, lines
    assert "metric=publish_ms" in ln[0] and "target=20" in ln[0] and "cuts=3" in ln[0] and "deferred=" in ln[0], ln[0]


def test_starvation_is_named(monkeypatch, caplog):
    """A chain unreached for more than STARVE_PASSES passes is named (the mutant above would show it)."""
    monkeypatch.setattr(kd, "_rotate_chains", lambda chains, cursor: chains)
    kdn, tree, tk, nodes, clk, w = _kd_world(monkeypatch, n_chains=4, cost_ms=11.0)
    tree.refuse = {nodes[0].id, nodes[1].id}
    with caplog.at_level(logging.INFO):
        for _ in range(kd.STARVE_PASSES + 2):
            _run_pass(kdn, clk)
    assert any("P0C-PUBLISH STARVED" in r.getMessage() for r in caplog.records)


# ------------------------------------------------------------------------------------------------ the minute line
def test_the_minute_line_sums_every_pass_while_the_pass_line_stays_quiet(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_MINUTE_S", "60")
    kdn, tree, tk, nodes, clk, w = _kd_world(monkeypatch, n_chains=4, cost_ms=11.0)
    tree.refuse = {n.id for n in nodes}  # the same key every pass: the storm of boot A
    with caplog.at_level(logging.INFO):
        for _ in range(14):
            clk["now"] += 5.0
            kdn(0, False, 6500)
    msgs = [r.getMessage() for r in caplog.records]
    pass_lines = [m for m in msgs if "FORMHP-KV-DOWN pass " in m]
    minute = [m for m in msgs if "FORMHP-KV-DOWN minute" in m]
    assert len(pass_lines) == 1, "the pass line prints only on a changed key"
    assert len(minute) == 1, minute
    m = minute[0]
    assert "passes=13" in m and "publish_cuts=13" in m and "budget=ON" in m, m
    assert "pass_ms_sum=" in m and "refused=" in m and "deferred=" in m, m


def test_the_minute_line_can_be_switched_off(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_MINUTE_S", "0")
    kdn, tree, tk, nodes, clk, w = _kd_world(monkeypatch, n_chains=2)
    with caplog.at_level(logging.INFO):
        for _ in range(14):
            clk["now"] += 5.0
            kdn(0, False, 6500)
    assert not any("FORMHP-KV-DOWN minute" in r.getMessage() for r in caplog.records)


# ------------------------------------------------------------------------------------------------ review P1: a refused head chain of SEVERAL nodes
def _multi_node_world(monkeypatch):
    """Review 03.11. starve.py: chain 0 = U0 -> U0b -> U0c (all refused), behind it three single-node chains the arena would take; 11 ms a node, slice 20 ms."""
    kdn, tree, tk, nodes, clk, w = _kd_world(monkeypatch, n_chains=4, cost_ms=11.0)
    a = nodes[0]
    b = tree.add("U0b", range(5000, 5100), a, l2=False, t=0.1)
    c = tree.add("U0c", range(5100, 5200), b, l2=False, t=0.2)
    tree.refuse = {a.id, b.id, c.id}
    return kdn, tree, nodes, clk


def test_a_refused_head_chain_of_several_nodes_does_not_hold_the_cursor(monkeypatch):
    kdn, tree, nodes, clk = _multi_node_world(monkeypatch)
    for _ in range(4):
        _run_pass(kdn, clk)
    assert all(n.backuped for n in nodes[1:]), [n.backuped for n in nodes]
    firsts = [ids[:2] for ids, _c in tree.sweeps]
    assert any(f[0] != "U0" for f in firsts), "every sweep began with the refused head chain"


def _old_next_cursor(starts, walked):
    cur = starts[0][0]
    for lid, st in starts:
        if st <= walked:
            cur = lid
        else:
            break
    return cur


def test_mutant_the_cursor_stays_in_the_chain_the_pass_began_with(monkeypatch):
    """MUTANT (danger direction: chains behind a refused multi-node head stay un-backed for good -- the v1 cursor): ten passes, never one of U1-U3."""
    monkeypatch.setattr(kd, "_next_cursor", _old_next_cursor)
    kdn, tree, nodes, clk = _multi_node_world(monkeypatch)
    for _ in range(10):
        _run_pass(kdn, clk)
    assert [n.backuped for n in nodes[1:]] == [False, False, False]
    assert max(kd._PUB["above"]["age"].values()) >= 10


def test_next_cursor_advances_by_one_chain_and_a_single_chain_stays():
    assert kd._next_cursor([(1, 0), (2, 3), (3, 4)], 2) == 2, "cut inside the first chain: on to the next one with nodes"
    assert kd._next_cursor([(1, 0), (2, 3), (3, 4)], 3) == 2, "cut at the start of chain 2: chain 2"
    assert kd._next_cursor([(1, 0), (2, 3), (3, 4)], 4) == 3
    assert kd._next_cursor([(1, 0), (2, 0), (3, 4)], 1) == 3, "a chain without nodes of its own (same start) is passed by"
    assert kd._next_cursor([(1, 0)], 1) == 1, "a single chain: nothing to move to"


# ------------------------------------------------------------------------------------------------ review P2: the steer's publish has its own cursor
def _steer_like_publish(tree, kdn):
    """What ``_steer`` -> ``_room_below`` does inside every pass: the second demotion, below the wanted stage, with its own un-backed leaf."""
    return kd.demote_below(tree, 901, 10 ** 6, budget_ms=20.0, clock=kdn.perf, spent_before_ms=20.0)


def test_the_steer_publish_does_not_overwrite_the_cursor_of_the_main_publish(monkeypatch):
    kdn, tree, nodes, clk = _multi_node_world(monkeypatch)
    below = tree.add("B0", range(1, 100), tree.root_node, l2=False, t=0.05)  # an un-backed leaf BELOW the wanted stage (the steer's set)
    tree.refuse.add(below.id)
    for _ in range(5):
        _run_pass(kdn, clk)
        _steer_like_publish(tree, kdn)
    assert all(n.backuped for n in nodes[1:]), [n.backuped for n in nodes]
    assert kd._PUB["above"] is not kd._PUB["below"]


def _cursor_after_a_cheap_steer(monkeypatch, mutant=False):
    """One main pass cuts and sets the main cursor; then the steer's second demotion publishes WITHOUT a cut (1 ms a node, the budget is not reached)."""
    if mutant:
        orig = kd._publish_chains
        monkeypatch.setattr(kd, "_publish_chains", lambda *a, **k: orig(*a, **dict(k, site="above")))
    kdn, tree, nodes, clk = _multi_node_world(monkeypatch)
    below = tree.add("B0", range(1, 100), tree.root_node, l2=False, t=0.05)
    tree.refuse.add(below.id)
    _run_pass(kdn, clk)
    main = kd._PUB["above"]["cursor"]
    assert main is not None
    tree.cost_ms = 1.0
    res = kd.demote_below(tree, 901, 10 ** 6, budget_ms=20.0, clock=kdn.perf, spent_before_ms=0.0)
    assert not res.publish_cut and res.publish_nodes > 0, "the steer's sweep ran to its end"
    return main, kd._PUB["above"]["cursor"]


def test_a_steer_publish_leaves_the_main_cursor_where_it_was(monkeypatch):
    main, after = _cursor_after_a_cheap_steer(monkeypatch)
    assert after == main


def test_mutant_one_shared_state_lets_the_steer_reset_the_main_cursor(monkeypatch):
    """MUTANT (danger direction: the rotation is undone by the steer in every pass of the storm state -- v1): both sites write the 'above' state, the
    steer's uncut sweep sets the cursor to None."""
    main, after = _cursor_after_a_cheap_steer(monkeypatch, mutant=True)
    assert after is None and main is not None
