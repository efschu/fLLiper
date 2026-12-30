# SPDX-License-Identifier: Apache-2.0
"""formhp-leanidle-1202 (461): a pending lean shrink of the KV stage goes on while the server is IDLE.

It replaces
the rule of 15.11. (formhp-z4m-1115). The device case (Z1E87 695f93ea68, 01.12.):
after seven long sessions the stage stood at 1 441 792 tokens (kv_host ~17.5 GiB) through the idle phase -- "LEAN held ... held=8192",
"hold-exempt reason=kv_stage_pending:idle_pause count=4096" -- and the eviction walk had no call site in an idle iteration at all.

The rule (``formhp_kv_elastic.lean_idle_due``): idle for the sustained-low-use window, or the host below its account's floor; an open episode holds the loop
out of QUIET; nothing freed for LEAN_IDLE_STALL_S = stalled, the line waits twice as long after every stall; work ends the idle phase.

Every danger direction has a mutant (the invariant is a ``check_*`` function, the mutant must go RED). CPU only. Fremdprojekte: none -- the own walk
(``lean_evict_step`` / ``formhp_kv_down._demote``), the own host account and the own idle gate are USED; the fakes are the lean-evict tests' (reused, not rebuilt).
"""

from __future__ import annotations

import importlib.util
import logging
import os
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_host_konto as HK  # noqa: E402
from flliper.srt import formhp_kv_down as kd  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt.managers.scheduler_components.idle_sleeper import IdleSleeper  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_spec = importlib.util.spec_from_file_location("_leanidle_lev", Path(__file__).with_name("test_formhp_lean_evict_1111.py"))
LEV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LEV)          # the lean-evict tests' world (_setup / _clock, the kvdown tree): reused, not rebuilt

_reset = LEV._reset                    # their autouse fixture (the machines' reset) serves this module too
WINDOW = 30.0
STALL_TICKS = int(ke.LEAN_IDLE_STALL_S) + 2      # a slice a second for the stall time of the code (a mutant's own value does not stretch the test)


@pytest.fixture(autouse=True)
def _idle_env(monkeypatch, _reset):
    for e in (ke.LEAN_IDLE_ENV, ke.LEAN_IDLE_MS_ENV, ke.LEAN_IDLE_PASSAGE_ENV, ke.LEAN_IDLE_DIRECT_ENV):
        monkeypatch.delenv(e, raising=False)
    monkeypatch.setenv(ke.LEAN_IDLE_AFTER_ENV, str(WINDOW))
    monkeypatch.setattr(ke, "_lean_host_short", lambda now: None)      # the host is not short unless a test says so
    for k in ke.LEAN_IDLE_STATS:
        ke.LEAN_IDLE_STATS[k] = 0
    yield
    for k in ke.LEAN_IDLE_STATS:
        ke.LEAN_IDLE_STATS[k] = 0


def world(monkeypatch, locked=False):
    """The long turn is over: its cached tail (B, 5600 tokens) holds the floor above the wanted stage (1000); the shrink is decided and held; the loop is idle."""
    w, t, caps, alloc, tree, s = LEV._setup(monkeypatch)
    c = LEV._clock(monkeypatch)
    a = tree.add("A", range(1, 901), t=1.0)
    b = tree.add("B", range(901, 6501), a, t=2.0)
    if locked:
        b.component_data[0].lock_ref = 1
        tree.refresh()
    s.running_batch.reqs = []
    s.idle_sleeper = types.SimpleNamespace(_settled=True, work_seq=7)
    ke.scheduler_tick(s)
    assert w.ex.tokens == 7000 and s._formhp_mem_sched.pending is not None and ke._LEAN_EVICT["target"] is not None
    return w, c, tree, s


def check_idle_shrink_after_the_window(monkeypatch):
    w, c, tree, s = world(monkeypatch)
    assert ke.lean_idle_due(s) is None and ke.lean_evict_step(s, idle=True) is None and tree.evicted_ids == []   # the window is not over: paused
    c["t"] += WINDOW - 1.0
    assert ke.lean_evict_step(s, idle=True) is None and tree.evicted_ids == []
    c["t"] += 2.0
    why = ke.lean_idle_due(s)
    assert why is not None and why.startswith("age: idle for 31 s"), why
    res = ke.lean_evict_step(s, idle=True)
    assert res is not None and res.region_freed_tokens > 0 and "B" in tree.evicted_ids
    assert ke._LEAN_EVICT["idle_ep"] is not None and ke.lean_idle_due(s) == why          # the open episode stays due (the loop is held out of quiet)
    ke.scheduler_tick(s)                                                                    # the floor dropped: this tick shrinks the stage
    assert w.ex.tokens == 1000, w.ex.tokens
    assert ke._LEAN_EVICT["target"] is None and ke._LEAN_EVICT["idle_ep"] is None and ke.lean_idle_due(s) is None
    assert ke.LEAN_IDLE_STATS["episodes"] == 1 and ke.LEAN_IDLE_STATS["done"] == 1 and ke.LEAN_IDLE_STATS["age"] == 1
    assert ke.LEAN_IDLE_STATS["freed_tokens"] == 5500, ke.LEAN_IDLE_STATS      # the tail above the line (1000): slots 1001..6500


def test_461_the_stage_shrinks_at_idle_once_the_window_is_over(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger=ke.__name__):
        check_idle_shrink_after_the_window(monkeypatch)
    said = [r.getMessage() for r in caplog.records if "idle shrink #1" in r.getMessage()]
    assert len(said) == 2 and "begins (age: idle for 31 s" in said[0] and "wanted stage is 1000 tokens" in said[0], said
    assert "ends: done" in said[1] and "5500 token(s)" in said[1], said


def test_mutant_461_the_pause_of_1115_is_red(monkeypatch):
    monkeypatch.setattr(ke, "lean_idle_due", lambda sched, now=None: None)
    with pytest.raises(AssertionError):
        check_idle_shrink_after_the_window(monkeypatch)


def test_461_switch_off_is_the_pause_at_idle_of_before(monkeypatch):
    monkeypatch.setenv(ke.LEAN_IDLE_ENV, "0")
    w, c, tree, s = world(monkeypatch)
    c["t"] += 10 * WINDOW
    assert ke.lean_idle_due(s) is None
    assert ke.lean_evict_step(s, idle=True) is None and ke.lean_evict_step(s) is None and tree.evicted_ids == []   # the idle call and the settled loop: paused
    s.idle_sleeper._settled = False                                                       # a request's rounds: the thin slice of before
    c["t"] += 1.0
    assert ke.lean_evict_step(s) is not None and "B" in tree.evicted_ids
    assert ke.LEAN_IDLE_STATS["episodes"] == 0


def check_work_ends_the_idle_phase(monkeypatch):
    w, c, tree, s = world(monkeypatch)
    assert ke.lean_idle_due(s) is None                                                    # the idle phase begins here
    c["t"] += 20.0
    s.idle_sleeper.work_seq += 1                                                          # a batch ran (IdleSleeper.reset)
    assert ke.lean_idle_due(s) is None
    c["t"] += 11.0                                                                        # 31 s after the first look, 11 s after the work
    assert ke.lean_idle_due(s) is None and ke.lean_evict_step(s, idle=True) is None and tree.evicted_ids == []
    c["t"] += 20.0                                                                        # 31 s after the work
    assert ke.lean_idle_due(s) is not None


def test_461_work_restarts_the_idle_window(monkeypatch):
    check_work_ends_the_idle_phase(monkeypatch)


def test_mutant_461_idle_seconds_that_ignore_the_work_are_red(monkeypatch):
    t0 = {}

    def blind(sched, now):                                                                # the first look for ever: a request in between is not seen
        return now - t0.setdefault("t", now)

    monkeypatch.setattr(ke, "_lean_idle_mark", blind)
    with pytest.raises(AssertionError):
        check_work_ends_the_idle_phase(monkeypatch)


def test_461_idle_sleeper_counts_every_reset():
    sl = IdleSleeper.__new__(IdleSleeper)
    assert sl.work_seq == 0
    sl.reset()
    sl.reset(no_batch=True)
    assert sl.work_seq == 2 and IdleSleeper.work_seq == 0


REAL_SHORT = ke._lean_host_short


def check_host_below_its_floor_is_at_once(monkeypatch, short=REAL_SHORT):
    w, c, tree, s = world(monkeypatch)
    k = types.SimpleNamespace(avail=lambda: 1500 << 20, floor_bytes=2048 << 20)
    monkeypatch.setattr(HK, "enabled", lambda: True)
    monkeypatch.setattr(HK, "konto", lambda: k)
    monkeypatch.setattr(ke, "_lean_host_short", short)
    why = ke.lean_idle_due(s)                                                             # the first idle look: no window
    assert why is not None and why.startswith("need: the host has 1500 MiB available, below its account's floor of 2048 MiB"), why
    assert ke.lean_evict_step(s, idle=True) is not None and "B" in tree.evicted_ids
    assert ke.LEAN_IDLE_STATS["need"] == 1 and ke.LEAN_IDLE_STATS["age"] == 0


def test_461_a_host_below_its_floor_shrinks_at_once(monkeypatch):
    check_host_below_its_floor_is_at_once(monkeypatch)


def test_461_a_host_above_its_floor_waits_for_the_window(monkeypatch):
    w, c, tree, s = world(monkeypatch)
    k = types.SimpleNamespace(avail=lambda: 9000 << 20, floor_bytes=2048 << 20)
    monkeypatch.setattr(HK, "enabled", lambda: True)
    monkeypatch.setattr(HK, "konto", lambda: k)
    monkeypatch.setattr(ke, "_lean_host_short", REAL_SHORT)
    assert ke.lean_idle_due(s) is None and ke.lean_evict_step(s, idle=True) is None and tree.evicted_ids == []


def test_mutant_461_a_rule_blind_for_the_host_is_red(monkeypatch):
    with pytest.raises(AssertionError):
        check_host_below_its_floor_is_at_once(monkeypatch, short=lambda now: None)       # the account is never read: the window alone


def check_a_blocked_line_stalls_and_backs_off(monkeypatch, caplog=None):
    """B is held by a lock: nothing above the line can leave. The episode ends as STALLED after LEAN_IDLE_STALL_S, the loop may go quiet, and the line is tried
    again 60 s / 120 s after its first / second stall -- never a period."""
    w, c, tree, s = world(monkeypatch, locked=True)
    ke.lean_idle_due(s)
    c["t"] += WINDOW + 1.0
    assert ke.lean_idle_due(s) is not None
    for _ in range(STALL_TICKS):                                        # a slice a second for the stall time
        ke.lean_evict_step(s, idle=True)
        c["t"] += 1.0
    assert tree.evicted_ids == [] and w.ex.tokens == 7000
    assert ke._LEAN_EVICT["idle_ep"] is None and ke.LEAN_IDLE_STATS["stalled"] == 1
    assert ke.lean_idle_due(s) is None, "a stalled line does not hold the loop (the defect of 15.11.: held for hours)"
    t_stall = float(ke._LEAN_EVICT["idle_stalls"][2])
    c["t"] = t_stall + 2 * WINDOW - 1.0
    assert ke.lean_idle_due(s) is None
    c["t"] = t_stall + 2 * WINDOW + 1.0
    why = ke.lean_idle_due(s)
    assert why is not None and "try 2 of this line" in why, why
    for _ in range(STALL_TICKS):
        ke.lean_evict_step(s, idle=True)
        c["t"] += 1.0
    assert ke.LEAN_IDLE_STATS["stalled"] == 2 and ke._LEAN_EVICT["idle_stalls"][1] == 2
    t_stall = float(ke._LEAN_EVICT["idle_stalls"][2])
    c["t"] = t_stall + 4 * WINDOW - 1.0
    assert ke.lean_idle_due(s) is None
    c["t"] = t_stall + 4 * WINDOW + 1.0
    assert ke.lean_idle_due(s) is not None


def test_461_a_blocked_line_stalls_named_and_waits_twice_as_long(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger=ke.__name__):
        check_a_blocked_line_stalls_and_backs_off(monkeypatch)
    said = [r.getMessage() for r in caplog.records if "ends: stalled" in r.getMessage()]
    assert len(said) == 2 and "nothing above the line was freed for 120 s" in said[0] and "0 token(s)" in said[0], said


def test_mutant_461_an_episode_that_never_stalls_is_red(monkeypatch):
    monkeypatch.setattr(ke, "LEAN_IDLE_STALL_S", 1e9)
    with pytest.raises(AssertionError):
        check_a_blocked_line_stalls_and_backs_off(monkeypatch)


def check_the_slices(monkeypatch):
    """An idle slice is lean_idle_ms wide, a loaded one (a decode RUN's round) stays the thin slice -- and the loaded call ends the open idle episode."""
    w, c, tree, s = world(monkeypatch, locked=True)
    budgets = []
    real = kd._demote
    monkeypatch.setattr(kd, "_demote", lambda tree_, above, **k: budgets.append(k.get("budget_ms")) or real(tree_, above, **k))
    ke.lean_idle_due(s)
    c["t"] += WINDOW + 1.0
    ke.lean_evict_step(s, idle=True)
    assert ke._LEAN_EVICT["idle_ep"] is not None
    c["t"] += 1.1
    s.idle_sleeper._settled = False                                                       # a request is running: the round's call
    ke.lean_evict_step(s)
    assert ke._LEAN_EVICT["idle_ep"] is None and ke.LEAN_IDLE_STATS["interrupted"] == 1
    assert len(budgets) == 2 and budgets[0] > 10.0 and budgets[1] <= ke.lean_evict_ms(), budgets
    assert budgets[0] <= ke.LEAN_IDLE_MS


def test_461_an_idle_slice_is_wide_a_loaded_one_thin_and_it_ends_the_episode(monkeypatch):
    check_the_slices(monkeypatch)                                                         # (a plain pin: the cache never slows a decode round)


def check_the_quiet_gate(due):
    """``round_tick_pending``: the shrink is idle work while the rule names a reason -- else the pause of 15.11., counted."""
    ms = types.SimpleNamespace(pending=3)
    sched = types.SimpleNamespace(_formhp_mem_sched=ms, _formhp_solo=True, idle_sleeper=types.SimpleNamespace(_settled=True))
    asked = []
    fake = types.SimpleNamespace(installed=lambda: types.SimpleNamespace(), lean_idle_due=lambda s_: asked.append(s_) or due)
    import sys

    old = sys.modules.get("flliper.srt.formhp_kv_elastic")
    sys.modules["flliper.srt.formhp_kv_elastic"] = fake
    try:
        n0 = hooks.IDLE_PAUSE_EXEMPT["n"]
        why = hooks.round_tick_pending(sched)
        return why, hooks.IDLE_PAUSE_EXEMPT["n"] - n0, asked
    finally:
        sys.modules["flliper.srt.formhp_kv_elastic"] = old


def test_461_the_quiet_gate_holds_while_the_rule_names_a_reason():
    why, exempt, asked = check_the_quiet_gate("age: idle for 31 s (window 30 s)")
    assert why == "kv_lean_idle_shrink" and exempt == 0 and len(asked) == 1
    why, exempt, asked = check_the_quiet_gate(None)
    assert why != "kv_lean_idle_shrink" and exempt == 1 and len(asked) == 1


def test_461_the_real_rule_feeds_the_gate(monkeypatch):
    w, c, tree, s = world(monkeypatch)
    assert hooks.round_tick_pending(s) != "kv_lean_idle_shrink"
    c["t"] += WINDOW + 1.0
    assert hooks.round_tick_pending(s) == "kv_lean_idle_shrink"


# ---- formhp-leandrain-1202 (462): the need rule at once, the age rule after a long rest; a slice that frees nothing asks the L2 passage ------------------
# Z1E88 (e0dab1aabb) 02.12., after one 1 008 556-token request with the host below its floor: 27 520 tokens left in the first two
# idle slices, 576 in the next 160 -- every page was on disk ("WRITE-BEHIND ... pending=0"), the KV arena was full of the 150 400 tokens the walk
# itself had demoted, and nothing handed them back. The stage stayed at 1 048 576 tokens.
def test_462_the_age_window_is_long_and_never_below_the_decision_window(monkeypatch):
    monkeypatch.delenv(ke.LEAN_IDLE_AFTER_ENV, raising=False)
    monkeypatch.setattr(ke, "shrink_hold_s", lambda: 30.0)
    assert ke.lean_idle_after_s() == ke.LEAN_IDLE_AFTER_S == 600.0
    monkeypatch.setattr(ke, "shrink_hold_s", lambda: 900.0)
    assert ke.lean_idle_after_s() == 900.0
    monkeypatch.setenv(ke.LEAN_IDLE_AFTER_ENV, "0")
    assert ke.lean_idle_after_s() == 0.0


def check_a_slice_that_frees_nothing_asks_the_passage(monkeypatch):
    """B is held (nothing can leave): the slice frees nothing and asks the passage. Slots came back -> the next idle iteration tries again (no 1 s
    wait) and the episode has made progress; nothing came back -> the wait for the rebuild, as before."""
    w, c, tree, s, _b = world_l3(monkeypatch)
    gave = [5, 0]
    asked = []
    monkeypatch.setattr(ke, "_lean_idle_passage", lambda sched, tree_: asked.append((sched, tree_)) or gave[min(len(asked) - 1, 1)])
    ke.lean_idle_due(s)
    c["t"] += WINDOW + 1.0
    t1 = c["t"]
    assert ke.lean_evict_step(s, idle=True) is not None
    assert asked == [(s, tree)]
    ep = ke._LEAN_EVICT["idle_ep"]
    assert ep["passages"] == 1 and ep["passage_slots"] == 5 and ep["prog_t"] == t1
    assert ke._LEAN_EVICT["idle_until"] is None, "slots came back: the next idle iteration walks again"
    c["t"] += 0.06
    assert ke.lean_evict_step(s, idle=True) is not None and len(asked) == 2
    assert ke._LEAN_EVICT["idle_until"] == c["t"] + ke.LEAN_ABOVE_TTL_S, "nothing came back: the rebuild's wait"
    assert ep["passages"] == 1 and ke.LEAN_IDLE_STATS["passages"] == 1 and ke.LEAN_IDLE_STATS["passage_slots"] == 5


def test_462_a_slice_that_frees_nothing_asks_the_l2_passage(monkeypatch):
    check_a_slice_that_frees_nothing_asks_the_passage(monkeypatch)


def test_mutant_462_a_walk_that_never_asks_for_room_is_red(monkeypatch):
    real = ke.lean_evict_step

    def no_passage(sched, idle=False):                                                    # the walk of (461): an empty slice only waits
        keep = ke._lean_idle_passage
        ke._lean_idle_passage = lambda sched_, tree_: 0
        try:
            return real(sched, idle=idle)
        finally:
            ke._lean_idle_passage = keep

    monkeypatch.setattr(ke, "lean_evict_step", no_passage)
    with pytest.raises(AssertionError):
        check_a_slice_that_frees_nothing_asks_the_passage(monkeypatch)


def test_462_a_passage_that_gives_slots_keeps_the_episode_from_stalling(monkeypatch):
    w, c, tree, s, _b = world_l3(monkeypatch)
    monkeypatch.setattr(ke, "_lean_idle_passage", lambda sched, tree_: 3)
    ke.lean_idle_due(s)
    c["t"] += WINDOW + 1.0
    for _ in range(STALL_TICKS):
        ke.lean_evict_step(s, idle=True)
        c["t"] += 1.0
    assert ke._LEAN_EVICT["idle_ep"] is not None and ke.LEAN_IDLE_STATS["stalled"] == 0


def test_462_the_passage_is_the_trees_own_and_single_user_only(monkeypatch):
    from flliper.srt.mem_cache import anchor_arena_grow as AAG

    calls = []
    tree = types.SimpleNamespace(pdflip_idle_passage=lambda need: calls.append(need) or 7)
    monkeypatch.setattr(AAG, "single_user", lambda t: True)
    assert ke._lean_idle_passage(None, tree) == 7 and calls == [0]
    monkeypatch.setattr(AAG, "single_user", lambda t: False)                              # a TP / PP group: the passes of before
    assert ke._lean_idle_passage(None, tree) == 0 and calls == [0]
    monkeypatch.setattr(AAG, "single_user", lambda t: True)
    monkeypatch.setenv(ke.LEAN_IDLE_PASSAGE_ENV, "0")
    assert ke._lean_idle_passage(None, tree) == 0 and calls == [0]
    monkeypatch.delenv(ke.LEAN_IDLE_PASSAGE_ENV)
    assert ke._lean_idle_passage(None, types.SimpleNamespace()) == 0                     # a tree without the passage
    boom = types.SimpleNamespace(pdflip_idle_passage=lambda need: 1 / 0)
    assert ke._lean_idle_passage(None, boom) == 0                                        # never raises


def test_462_a_loaded_slice_never_asks_the_passage(monkeypatch):
    w, c, tree, s, _b = world_l3(monkeypatch)
    asked = []
    monkeypatch.setattr(ke, "_lean_idle_passage", lambda sched, tree_: asked.append(1) or 9)
    s.idle_sleeper._settled = False
    assert ke.lean_evict_step(s) is not None and asked == []                              # beside a decode: the thin slice, no room making


# ---- formhp-leandirect-1202 (465): a store-backed leaf leaves at idle; the passage only where children hold it; the holders are named -----------------
# Z1E89 (da0e45f8c2) 02.12., after one 1 008 556-token request, wanted stage 73 216: "idle shrink #2 ends: stalled ... 128 token(s) ...
# freed ... in 127 slice(s), 7 L2 passage(s) gave 2328 slot(s) back"; FEATURE-EFFECT kvdown-publish "passes=67 ... nodes=20528 ... issued=0 refused=0";
# the session came back "matched=1008512 (device=964608 host=0 store=43904)" in 17.9 s (0.8 s without the passages, Z1E88). Two rules excluded each other:
# the tree drops a store-backed leaf only childless AND with a full L2 arena (E1); the passage that removes the children empties the arena; and the
# "L2 way" the walk sends such a leaf on does nothing on the real tree -- its publish sweep skips l3_present (C2/R-5).
def real_like(tree):
    """The attrape in the two points where the real tree differs from it: the sweep skips a store-backed node, and E1 reads the idle walk's flag."""
    def sweep(max_issue=64, first=None, chain_only=False, clock=None):
        todo = [n for n in (first or []) if not (n.backuped or n.l3_present)]
        tree.published.append([n.id for n in todo])
        for n in todo[:max_issue]:
            n.component_data[0].host_value = "host"
        return {"issued": len(todo[:max_issue]), "walked": len(first or [])}

    tree.publish_unbacked_sweep = sweep
    tree._pdflip_l3_drop_under_pressure = lambda n: bool(tree.pressure or getattr(tree, "_formhp_lean_direct", False))


def world_l3(monkeypatch, child=True, pressure=False):
    """The long turn is over and on disk: its device tail B (5600 tokens) is store-backed without a host copy; H is the host-only L2 copy the walk demoted
    behind it; the L2 arena has room (E1 says "demote")."""
    w, t, caps, alloc, tree, s = LEV._setup(monkeypatch)
    c = LEV._clock(monkeypatch)
    real_like(tree)
    tree.pressure = pressure
    a = tree.add("A", range(1, 901), t=1.0)
    b = tree.add("B", range(901, 6501), a, l2=False, l3=True, t=2.0)
    if child:
        h = LEV.KD._Node("H", None, b, t=3.0)
        h.component_data[0].host_value = "host"
        tree.refresh()
    s.running_batch.reqs = []
    s.idle_sleeper = types.SimpleNamespace(_settled=True, work_seq=7)
    ke.scheduler_tick(s)
    assert w.ex.tokens == 7000 and s._formhp_mem_sched.pending is not None and ke._LEAN_EVICT["target"] is not None
    return w, c, tree, s, b


def check_a_childless_store_backed_leaf_leaves_at_idle(monkeypatch):
    w, c, tree, s, b = world_l3(monkeypatch, child=False)
    ke.lean_idle_due(s)
    c["t"] += WINDOW + 1.0
    res = ke.lean_evict_step(s, idle=True)
    assert res is not None and tree.l3_dropped == ["B"] and res.l3_direct == 1 and res.region_freed_tokens == 5500, (tree.l3_dropped, res)
    assert getattr(tree, "_formhp_lean_direct", False) is False, "the flag is that one call's"
    assert tree.evicted_ids == [] and tree.udh_children_lost == []
    ke.scheduler_tick(s)
    assert w.ex.tokens == 1000, "the floor fell: the stage shrinks at the next tick"


def test_465_a_childless_store_backed_leaf_leaves_at_idle_with_room_in_the_arena(monkeypatch):
    check_a_childless_store_backed_leaf_leaves_at_idle(monkeypatch)


def test_mutant_465_the_l2_way_alone_is_red(monkeypatch):
    monkeypatch.setenv(ke.LEAN_IDLE_DIRECT_ENV, "0")                                      # the walk of (462): publish (a no-op for l3_present), wait
    with pytest.raises(AssertionError):
        check_a_childless_store_backed_leaf_leaves_at_idle(monkeypatch)


def test_465_the_l2_way_does_nothing_for_a_store_backed_leaf_and_stalls(monkeypatch):
    """The form before, on a tree that behaves like the real one: every slice hands B to the sweep, nothing is issued, the episode stalls."""
    monkeypatch.setenv(ke.LEAN_IDLE_DIRECT_ENV, "0")
    w, c, tree, s, b = world_l3(monkeypatch, child=False)
    ke.lean_idle_due(s)
    c["t"] += WINDOW + 1.0
    for _ in range(STALL_TICKS):
        ke.lean_evict_step(s, idle=True)
        c["t"] += 1.0
    assert tree.l3_dropped == [] and tree.evicted_ids == [] and not any(tree.published) and ke.LEAN_IDLE_STATS["stalled"] == 1 and w.ex.tokens == 7000


def test_465_beside_a_decode_e1_stays(monkeypatch):
    w, c, tree, s, b = world_l3(monkeypatch, child=False)
    s.idle_sleeper._settled = False
    res = ke.lean_evict_step(s)
    assert res is not None and tree.l3_dropped == [] and res.to_l2 == 1 and res.l3_direct == 0, "a loaded slice never drops against E1"


def test_465_with_a_full_arena_the_trees_own_rule_drops_as_before(monkeypatch):
    w, c, tree, s, b = world_l3(monkeypatch, child=False, pressure=True)
    ke.lean_idle_due(s)
    c["t"] += WINDOW + 1.0
    res = ke.lean_evict_step(s, idle=True)
    assert tree.l3_dropped == ["B"] and res.l3_direct == 0, "E1 already lets it pass: not counted as lifted"


def check_children_first_the_passage_then_the_drop(monkeypatch):
    w, c, tree, s, b = world_l3(monkeypatch, child=True)
    asked = []

    def passage(sched, tree_):
        asked.append(1)
        b.children.clear()                                                                # the L3-secured host-only child leaves L2 and the tree
        tree.refresh()
        return 88

    monkeypatch.setattr(ke, "_lean_idle_passage", passage)
    ke.lean_idle_due(s)
    c["t"] += WINDOW + 1.0
    r1 = ke.lean_evict_step(s, idle=True)
    assert r1.to_l2 == 1 and r1.region_freed_tokens == 0 and asked == [1] and tree.l3_dropped == [], "a leaf with children never drops them"
    c["t"] += 0.06
    r2 = ke.lean_evict_step(s, idle=True)
    assert tree.l3_dropped == ["B"] and r2.l3_direct == 1 and asked == [1] and tree.udh_children_lost == []
    ke.scheduler_tick(s)
    assert w.ex.tokens == 1000


def test_465_children_first_the_passage_then_the_drop(monkeypatch):
    check_children_first_the_passage_then_the_drop(monkeypatch)


def test_mutant_465_a_drop_that_takes_the_children_along_is_red(monkeypatch):
    real = kd._demote

    def greedy(tree, above, **k):                                                         # "store-backed = droppable", children or not
        for n in list(tree.evictable_device_leaves):
            if n.l3_present and not n.backuped and n.children:
                tree.pressure = True
                tree._pdflip_l3_drop(n, {0: 0, 2: 0})
        return real(tree, above, **k)

    monkeypatch.setattr(kd, "_demote", greedy)
    with pytest.raises(AssertionError):
        check_children_first_the_passage_then_the_drop(monkeypatch)


def check_a_locked_line_never_asks_the_passage(monkeypatch):
    w, c, tree, s = world(monkeypatch, locked=True)
    asked = []
    monkeypatch.setattr(ke, "_lean_idle_passage", lambda sched, tree_: asked.append(1) or 9)
    ke.lean_idle_due(s)
    c["t"] += WINDOW + 1.0
    for _ in range(5):
        ke.lean_evict_step(s, idle=True)
        c["t"] += ke.LEAN_ABOVE_TTL_S + 0.1
    assert asked == [], "nothing is held by children: no L2 copy is thrown away for nothing"


def test_465_a_line_held_by_a_locked_chain_never_asks_the_passage(monkeypatch):
    check_a_locked_line_never_asks_the_passage(monkeypatch)


def test_mutant_465_the_passage_at_every_dry_slice_is_red(monkeypatch):
    real = kd._demote

    def every_dry(tree, above, **k):                                                      # the rule of (462): a slice that freed nothing asks for room
        res = real(tree, above, **k)
        if not res.region_freed_tokens and not res.cut:
            res.to_l2 = max(1, res.to_l2)
        return res

    monkeypatch.setattr(kd, "_demote", every_dry)
    with pytest.raises(AssertionError):
        check_a_locked_line_never_asks_the_passage(monkeypatch)


def test_465_who_holds_names_the_class_and_one_example(monkeypatch):
    w, c, tree, s, b = world_l3(monkeypatch, child=True)
    lim = int(ke._LEAN_EVICT["target"]["limit_slot"])
    txt = kd.who_holds(tree, lim)
    assert txt.startswith("l3_children=1 node(s) / 5500 token(s) [node=B above=5500 kv=l3 children=1 (device 0, host copy 1) lock_ref=0]"), txt
    b.children.clear()
    tree.refresh()
    assert kd.who_holds(tree, lim).startswith("l3_no_pressure=1 node(s) / 5500 token(s)")
    tree.pressure = True
    assert kd.who_holds(tree, lim).startswith("ready=1 node(s) / 5500 token(s)")
    b.component_data[0].lock_ref = 1
    tree.refresh()
    assert kd.who_holds(tree, lim).startswith("locked=1 node(s) / 5500 token(s)")
    assert "no tree node has a page above the line" in kd.who_holds(tree, 10**9)
    assert kd.who_holds(object(), 5).startswith("unreadable (")                           # never raises


def test_465_a_stalled_episode_names_its_holders(monkeypatch, caplog):
    w, c, tree, s, b = world_l3(monkeypatch, child=True)
    monkeypatch.setattr(ke, "_lean_idle_passage", lambda sched, tree_: 0)                 # the child's L3 copy is not written yet: nothing comes back
    ke.lean_idle_due(s)
    c["t"] += WINDOW + 1.0
    with caplog.at_level(logging.INFO):
        for _ in range(STALL_TICKS + 2):
            ke.lean_evict_step(s, idle=True)
            c["t"] += 1.0
    lines = [r.getMessage() for r in caplog.records if "idle shrink #1 ends: stalled" in r.getMessage()]
    assert lines, [r.getMessage()[:80] for r in caplog.records]
    assert "holders above the line: l3_children=1 node(s) / 5500 token(s) [node=B" in lines[0], lines[0]
    assert "last slice: above=5500 freed=0 to_host=0 dropped=0 (direct 0) held: children_or_e1=1" in lines[0], lines[0]
    assert "stage machine: " in lines[0] and "hold S" in lines[0], lines[0]


def test_465_the_trees_e1_gate_reads_the_flag():
    """The real tree's gate: the flag lifts E1 for the idle walk's call, and only the flag."""
    from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as U

    node = types.SimpleNamespace(key=[0] * 64)
    t = types.SimpleNamespace(cache_controller=types.SimpleNamespace(mem_pool_host=None))
    from flliper.srt.pdflip import pp_room_vote as PR

    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(U, "_pdflip_l3_drop_pressure_on", staticmethod(lambda: True))
        mp.setattr(PR, "backup_room_tokens", lambda pool: 10**6)                          # room for the claim: E1 says "demote"
        assert U._pdflip_l3_drop_under_pressure(t, node) is False
        t._formhp_lean_direct = True
        assert U._pdflip_l3_drop_under_pressure(t, node) is True
        t._formhp_lean_direct = False
        assert U._pdflip_l3_drop_under_pressure(t, node) is False
    finally:
        mp.undo()


# ---- formhp-leanfollow-1202 (467): after a line was reached the idle loop keeps ticking while the stage machine has a step down before it ------------------
# Z1E90 (fb18d5e4c3) 02.12.: "idle shrink #1 ends: done ... 515520 token(s) ... freed", "kv_tokens 589824->524288" -- and the stage stood there.
def _ms(stage, stages=(1000, 4000, 7000), air=10):
    return types.SimpleNamespace(stage_tokens=stages, stage=stage, air_tokens=air, pending=None,
                                 _smallest_holding=lambda need: next((j for j, v in enumerate(stages) if v >= need), None))


def check_the_follow_up(monkeypatch):
    c = LEV._clock(monkeypatch)
    s = types.SimpleNamespace(_formhp_solo=True, idle_sleeper=types.SimpleNamespace(_settled=True, work_seq=7), _formhp_mem_sched=_ms(2))
    assert ke.lean_idle_due(s) is None, "no line, no episode before: the quiet loop"
    ke._LEAN_EVICT["work_seq"] = 7
    ke._LEAN_EVICT["idle_ep"] = {"n": 1, "t0": c["t"], "prog_t": c["t"], "freed": 5500, "slices": 1, "why": "age: x", "gen": 1, "passages": 0, "passage_slots": 0}
    ke._lean_idle_close("done: the line is gone", c["t"])
    why = ke.lean_idle_due(s)
    assert why is not None and why.startswith("follow: the stage stands at 7000 tokens"), why      # two steps above the need: the machine will shrink
    s._formhp_mem_sched.stage = 1
    assert ke.lean_idle_due(s) is None and ke._LEAN_EVICT["follow"] is None, "one step above the need: the machine keeps it (its own rule) -- quiet"


def test_467_after_a_reached_line_the_loop_ticks_while_a_step_down_is_before_the_machine(monkeypatch):
    check_the_follow_up(monkeypatch)


def test_mutant_467_a_loop_that_goes_quiet_at_the_first_line_is_red(monkeypatch):
    monkeypatch.setattr(ke, "_lean_idle_follow", lambda sched, now: None)
    with pytest.raises(AssertionError):
        check_the_follow_up(monkeypatch)


def test_467_the_follow_up_is_bounded_and_ends_with_work(monkeypatch):
    c = LEV._clock(monkeypatch)
    s = types.SimpleNamespace(_formhp_solo=True, idle_sleeper=types.SimpleNamespace(_settled=True, work_seq=7), _formhp_mem_sched=_ms(2))
    ke._LEAN_EVICT["follow"] = (c["t"] + ke.LEAN_IDLE_FOLLOW_S, 7)
    assert ke.lean_idle_due(s) is not None
    c["t"] += ke.LEAN_IDLE_FOLLOW_S + 0.1
    assert ke.lean_idle_due(s) is None and ke._LEAN_EVICT["follow"] is None, "the time is over: the quiet loop"
    ke._LEAN_EVICT["follow"] = (c["t"] + ke.LEAN_IDLE_FOLLOW_S, 7)
    s.idle_sleeper.work_seq = 8                                                               # a request came
    assert ke.lean_idle_due(s) is None and ke._LEAN_EVICT["follow"] is None
    ke._LEAN_EVICT["follow"] = (c["t"] + ke.LEAN_IDLE_FOLLOW_S, 8)
    s._formhp_solo = False
    assert ke.lean_idle_due(s) is None                                                         # a group: never
    s._formhp_solo = True
    monkeypatch.setenv(ke.LEAN_IDLE_ENV, "0")
    assert ke.lean_idle_due(s) is None                                                         # the switch of (461) off: the pause of before
    monkeypatch.delenv(ke.LEAN_IDLE_ENV)
    s._formhp_mem_sched = None
    assert ke.lean_idle_due(s) is None and ke._LEAN_EVICT["follow"] is None                    # never raises


def test_467_only_a_done_episode_arms_the_follow_up(monkeypatch):
    c = LEV._clock(monkeypatch)
    for outcome, armed in (("stalled: x", False), ("interrupted: a request / work", False), ("done: the line is gone", True)):
        ke._LEAN_EVICT["follow"] = None
        ke._LEAN_EVICT["idle_ep"] = {"n": 1, "t0": c["t"], "prog_t": c["t"], "freed": 0, "slices": 1, "why": "age: x", "gen": 1, "passages": 0, "passage_slots": 0}
        ke._lean_idle_close(outcome, c["t"])
        assert (ke._LEAN_EVICT["follow"] is not None) is armed, outcome
