# SPDX-License-Identifier: Apache-2.0
"""formhp-kvstreamstage-1105 (FORMHP-KVSTREAM-STAGE, order A2a): under FORMHP-KVSTREAM the KV stage stands at the top -- KV-DOWN,
KV-BACK and the KV elastic's stage machine do not run at all. CPU only.

Pinned:
  * one grow to the top at the first tick (allocator cap at the top), then no census / floor / MemSched.step / compactor (KV-DOWN pass,
    steer, KV-BACK move) / max_live_page -- over many ticks with request churn and cached tree pages above every lower stage;
  * the named OFF line (FORMHP-KV-DOWN/BACK OFF) and the ON line once; FEATURE-EFFECT kvstream-stage-fixed with the stage ms; ROUNDGAP
    span rt_kv_stage; mutant "line missing" -> red;
  * live KV is never moved, demoted or re-pointed (random sequences): the allocator's live set changes only by the requests' own
    alloc / free, the stage never stands below a live page;
  * the chunk room's KV-AHEAD target with the empty census is the one the full census gives (the stage term is the top either way);
  * a refused top grow is retried at the next tick (the admission waits on the mapped stage), named;
  * mutant "under KVSTREAM the KV-DOWN pass runs after all" -> red; switch 0 -> the old form (pass + shrink) again;
  * SYNC GUARD across the round boundary with KVSTREAM on: 0 device calls (sync / mem_get_info / empty_cache / max_live_page / host
    conversion of a device free list) in the steady state, and no kv-floor side job is registered.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import random
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kv_down as kd  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_kv_floor_async as kfa  # noqa: E402
from flliper.srt import formhp_kvstream as ks  # noqa: E402
from flliper.srt import formhp_kvstream_stage as kss  # noqa: E402
from flliper.srt import formhp_round_side as rs  # noqa: E402
from flliper.srt import formhp_roundgap as rg  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.srt.pdflip.d_mem_sched import MemSched  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_kss_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KV = _sibling("test_formhp_kv_elastic_1026")
KD = _sibling("test_formhp_kvdown_1028")
RS = _sibling("test_formhp_round_side_1105")
guard = RS.guard  # the sync guard fixture of the round side (counts device calls on the main thread while armed)
STAGES = (1000, 2000, 4000, 7000)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for e in (kss.ENV, rs.ENV, kfa.ENV, rg.ENV):
        monkeypatch.delenv(e, raising=False)
    # formhp-kv-stage-lean-1111: this file pins the FIXED-top form, which is the LEAN=0 fallback now (the lean stage is the default)
    monkeypatch.setenv(kss.LEAN_ENV, "0")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_EVERY_S", "0")
    for m in (kss, rs, kfa, rg, fe):
        m.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.setattr(ks, "_PLAN", object())  # FORMHP-KVSTREAM live: the K/V in pinned host RAM
    yield
    for m in (kss, rs, kfa, rg, fe):
        m.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.install(None)


class _Count:
    def __init__(self):
        self.n = {}

    def hit(self, what):
        self.n[what] = self.n.get(what, 0) + 1


def _instrument(monkeypatch, c):
    """Count every stage-part entry (the calls that must not happen under KVSTREAM); the real functions still run."""
    def wrap(owner, attr, label):
        real = getattr(owner, attr)

        def f(*a, **k):
            c.hit(label)
            return real(*a, **k)
        monkeypatch.setattr(owner, attr, f)

    wrap(ke, "demand_census", "census")
    wrap(MemSched, "step", "MemSched.step")
    wrap(kfa, "floor_callable", "floor_callable")
    wrap(kd, "demote_above", "kv_down.demote_above")
    wrap(kd.KvDown, "_pass", "KvDown._pass")
    wrap(kd.KvDown, "_move_locked", "KvBack._move_locked")
    wrap(kd.KvDown, "_steer", "KvDown._steer")


def _setup(monkeypatch):
    """KV-DOWN's own world (fake tree + allocator with a live set), one long turn arriving."""
    w = KV._world()
    t = {"now": 100.0}
    w.ex.clock = lambda: t["now"]
    ke.install(w.ex)
    caps = []
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: caps.append(tokens) or tokens)
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: STAGES)
    monkeypatch.setattr(ke, "shrink_hold_s", lambda: 30.0)
    alloc = KD._Alloc()
    mlp = {"n": 0}

    def max_live_page(a):
        mlp["n"] += 1
        return max(a.live) if a.live else 0
    monkeypatch.setattr(V, "max_live_page", max_live_page)
    tree = KD._Tree(alloc)
    s = KV._sched(waiting_tokens=(6500,))
    s.token_to_kv_pool_allocator = alloc
    s.tree_cache = tree
    return w, t, caps, alloc, tree, s, mlp


def _scenario(monkeypatch, caplog):
    """The formb139 shape under KVSTREAM: a long turn, its cached pages above every lower stage, then short agents and idle windows."""
    c = _Count()
    w, t, caps, alloc, tree, s, mlp = _setup(monkeypatch)
    _instrument(monkeypatch, c)
    with caplog.at_level(logging.INFO):
        ke.scheduler_tick(s)
        s.running_batch.reqs, s.waiting_queue = list(s.waiting_queue), []
        ke.scheduler_tick(s)
        a = tree.add("A", range(1, 901), t=1.0)
        tree.add("B", range(901, 6501), a, t=2.0)
        KD._finish_and_idle(s, t, w)
    c.n["max_live_page"] = mlp["n"]
    return c, w, caps, tree, s


def _stage_part_ran(c, tree, caplog) -> list:
    bad = [k for k, v in c.n.items() if v]
    if tree.evicted_ids or tree.l3_dropped:
        bad.append(f"demoted {tree.evicted_ids + tree.l3_dropped}")
    if any(r.getMessage().startswith(("FORMHP-KV-DOWN pass", "FORMHP-KV-DOWN steer", "FORMHP-KV-BACK move")) for r in caplog.records):
        bad.append("KV-DOWN/BACK line")
    return bad


# ------------------------------------------------------------------------------------------------------------------------------ the gate
def test_under_kvstream_the_stage_goes_to_the_top_once_and_no_stage_part_runs(monkeypatch, caplog):
    c, w, caps, tree, s = _scenario(monkeypatch, caplog)
    assert w.ex.tokens == 7000 and caps == [7000]                     # one grow, cap at the top
    assert w.ex.counters["grow"] == 1 and w.ex.counters["shrink"] == 0
    assert _stage_part_ran(c, tree, caplog) == [], c.n
    assert s._formhp_mem_sched.compactor is None and s._formhp_mem_sched.stage == len(STAGES) - 1
    assert kss.stats()["skipped"] >= 80 and kss.stats()["grow"] == 1
    msgs = [r.getMessage() for r in caplog.records]
    assert sum(1 for m in msgs if m.startswith(kss.OFF_MARK + ":")) == 1
    assert sum(1 for m in msgs if m.startswith(kss.MARK + " ON")) == 1
    assert any(m.startswith(kss.MARK + " top 1000->7000") for m in msgs)
    assert any("FORMHP-KV-BACK OFF (FORMHP-KVSTREAM" in m for m in msgs)


def test_mutant_kv_down_pass_under_kvstream_is_red(monkeypatch, caplog):
    """Mutant: the gate is gone (KV-DOWN pass, floor read and stage machine run under KVSTREAM) -- the check above sees it."""
    monkeypatch.setattr(kss, "active", lambda: False)
    c, w, caps, tree, s = _scenario(monkeypatch, caplog)
    bad = _stage_part_ran(c, tree, caplog)
    assert "KvDown._pass" in bad and "max_live_page" in bad and "census" in bad and "MemSched.step" in bad, bad
    assert w.ex.tokens == 1000                                          # the old form: pass, demotion, shrink


def test_switch_off_restores_the_stage_machine(monkeypatch, caplog):
    monkeypatch.setenv(kss.ENV, "0")
    kss.reset_for_tests()
    c, w, caps, tree, s = _scenario(monkeypatch, caplog)
    assert tree.evicted_ids == ["B"] and w.ex.tokens == 1000 and c.n.get("KvDown._pass")
    assert not any(r.getMessage().startswith(kss.OFF_MARK) for r in caplog.records)


def test_no_kvstream_plan_keeps_the_stage_machine(monkeypatch, caplog):
    monkeypatch.setattr(ks, "_PLAN", None)
    c, w, caps, tree, s = _scenario(monkeypatch, caplog)
    assert w.ex.tokens == 1000 and c.n.get("KvDown._pass") and c.n.get("census")


def test_kv_down_call_itself_refuses_under_kvstream(monkeypatch):
    """Belt and braces: a compactor somebody installed before the plan came up does nothing under KVSTREAM."""
    w, t, caps, alloc, tree, s, mlp = _setup(monkeypatch)
    ms = types.SimpleNamespace(stage_tokens=STAGES, compactor=None, air_tokens=0)
    k = kd.KvDown(s, w.ex, ms)
    w.ex.tokens = 7000
    assert k(0, True, 7000) is None and mlp["n"] == 0
    assert kd.install(s, w.ex, ms) is None and ms.compactor is None


def test_refused_top_grow_is_retried_and_named(monkeypatch, caplog):
    w, t, caps, alloc, tree, s, mlp = _setup(monkeypatch)
    w.state["busy"] = "the last table record is not acked by both peers yet"
    with caplog.at_level(logging.INFO):
        ke.scheduler_tick(s)
        assert w.ex.tokens == 1000 and caps == [] and kss.stats()["grow_refused"] == 1
        w.state["busy"] = None
        ke.scheduler_tick(s)
    assert w.ex.tokens == 7000 and caps == [7000] and mlp["n"] == 0
    assert any(r.getMessage().startswith(kss.MARK + " deferred 1000->7000") for r in caplog.records)


# ------------------------------------------------------------------------------------------------------------------------------ live KV
def test_random_sequences_never_touch_live_kv(monkeypatch):
    """Random admit / decode / finish / cache sequences: every page the requests and the tree hold stays where it is (nothing moved,
    demoted, re-pointed by the stage path), the stage never stands below a live page."""
    rnd = random.Random(1105)
    w, t, caps, alloc, tree, s, mlp = _setup(monkeypatch)
    c = _Count()
    _instrument(monkeypatch, c)
    ke.scheduler_tick(s)
    assert w.ex.tokens == 7000
    s.waiting_queue = []
    free = list(range(1, 7001))
    held = {}  # rid -> pages
    nodes = []
    for step in range(600):
        op = rnd.random()
        if op < 0.35 and len(held) < 6 and len(free) > 600:
            n = rnd.randint(1, 500)
            rid = f"q{step}"
            pages = [free.pop(rnd.randrange(len(free))) for _ in range(n)]
            held[rid] = pages
            alloc.live.update(pages)
            s.running_batch.reqs.append(types.SimpleNamespace(rid=rid, origin_input_ids=[0] * n, output_ids=[]))
        elif op < 0.6 and held:
            rid = rnd.choice(sorted(held))
            pages = held.pop(rid)
            s.running_batch.reqs = [r for r in s.running_batch.reqs if r.rid != rid]
            if rnd.random() < 0.5:   # the finished prompt stays cached in the tree (often above every lower stage)
                nodes.append(tree.add(f"n{step}", pages, t=float(step)))
            else:
                alloc.live.difference_update(pages)
                free.extend(pages)
        elif op < 0.7:
            t["now"] += 31.0          # an idle window: the old form would decide a shrink here
        before = set(alloc.live)
        ke.scheduler_tick(s)
        assert alloc.live == before, step                       # the stage path never touched a live page
        assert not alloc.live or max(alloc.live) <= w.ex.tokens, step
        assert w.ex.tokens == 7000
    assert all(not n.evicted for n in nodes) and tree.evicted_ids == [] and tree.l3_dropped == []
    assert not any(c.n.values()), c.n and mlp["n"] == 0


def _room_target(monkeypatch, cen, tokens):
    w = KV._world()
    w.ex.tokens, w.ex.k = tokens, 4
    ms = types.SimpleNamespace(stage_tokens=STAGES, air_tokens=24, air_full=24, _smallest_holding=lambda n: next(
        (j for j, x in enumerate(STAGES) if x >= n), None))
    monkeypatch.setattr(ke, "predict_room", lambda sched, ex, now=None: (300, False))
    monkeypatch.setattr(ke, "slots_for_stage", lambda need, freed, boot: 1 + (int(need) % 3))   # k follows the bytes the target needs
    monkeypatch.setattr(w.ex, "ahead_pump", lambda now=None: None)
    monkeypatch.setattr(w.ex, "_victims_for", lambda k, heat=None: {})
    ke.ahead_tick(None, w.ex, ms, cen, now=1.0)
    a = w.ex._ahead
    return None if a is None else (a["k"], a.get("k_stage"), a.get("standing"))


def test_room_target_with_the_empty_census_equals_the_full_census(monkeypatch):
    """KV-AHEAD's chunk room at the top: the target k from the empty census is the one the full census gives."""
    full = ke.Census(used=5200, queued=1500, reserve=200, seats=6)
    a, b = _room_target(monkeypatch, full, 7000), _room_target(monkeypatch, ke.Census(seats=6), 7000)
    assert a == b and a is not None, (a, b)
    # sensitivity: below the top the census decides the stage term (this is why the empty census is used only at the top)
    assert _room_target(monkeypatch, full, 2000) != _room_target(monkeypatch, ke.Census(seats=6), 2000)


# ------------------------------------------------------------------------------------------------------------------------------ lines
def test_fe_line_and_roundgap_span(monkeypatch):
    tt = {"now": 0.0}
    monkeypatch.setattr(fe, "_clock", lambda: tt["now"])
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "1")
    w, t, caps, alloc, tree, s, mlp = _setup(monkeypatch)
    ke.scheduler_tick(s)
    s.waiting_queue = []
    b = RS._B() if hasattr(RS, "_B") else None
    for _ in range(8):
        rg.result_done(b)
        ke.scheduler_tick(s)
        rg.launch(b)
    assert "rt_kv_stage" in rg._S["span_hist"] or "rt_kv_stage" in rg._S["spans"]
    tt["now"] = 5.0
    lines = [ln for ln in fe.tick() if f"name={kss.FE_NAME}" in ln]
    assert lines and "metric=stage_ms" in lines[0] and "verdict=OK" in lines[0], lines


def _on_lines(caplog):
    msgs = [r.getMessage() for r in caplog.records]
    return (sum(1 for m in msgs if m.startswith(kss.OFF_MARK + ":")) == 1
            and sum(1 for m in msgs if m.startswith(kss.MARK + " ON")) == 1)


def test_mutant_line_missing_is_red(monkeypatch, caplog):
    monkeypatch.setattr(kss, "say", lambda ex, stages: None)
    w, t, caps, alloc, tree, s, mlp = _setup(monkeypatch)
    with caplog.at_level(logging.INFO):
        ke.scheduler_tick(s)
    assert not _on_lines(caplog)


# ------------------------------------------------------------------------------------------------------------------------------ sync guard
def test_round_boundary_with_kvstream_has_no_device_call(monkeypatch, guard):
    """Steady state with KVSTREAM on: round boundary + the KV elastic tick, the allocator's free lists DEVICE-like tensors -- 0 device
    calls on the round path, and no kv-floor job exists (nothing to mirror: no floor is read)."""
    w = KV._world()
    t = {"now": 100.0}
    w.ex.clock = lambda: t["now"]
    ke.install(w.ex)
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: tokens)
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: STAGES)
    alloc = types.SimpleNamespace(num_pages=7000, free_pages=RS._dev(range(3000, 7001)), release_pages=RS._dev([]))
    s = KV._sched(running_tokens=(2500, 300))
    s.token_to_kv_pool_allocator = alloc
    ke.scheduler_tick(s)                     # the one-time grow (boot; its own fences are the executor's, outside the steady state)
    assert w.ex.tokens == 7000
    for i in range(120):
        RS._ARMED[0] = True
        try:
            rs.round_boundary(s)
            ke.scheduler_tick(s)
        finally:
            RS._ARMED[0] = False
        if i % 30 == 29:
            t["now"] += 31.0
            s.running_batch.reqs = s.running_batch.reqs[:1]
    assert guard["n"] == 0, guard["what"]
    assert "kv-floor" not in rs.stats()


def test_sync_guard_sees_the_old_form(monkeypatch, guard):
    """The guard itself on this path: without the gate a pending shrink reads the floor on the round path (the mirror's first read
    or max_live_page) -- counted."""
    monkeypatch.setattr(kss, "active", lambda: False)
    monkeypatch.setenv(rs.ENV, "0")      # the floor read in the path (no side thread): what the gate removes
    monkeypatch.setenv(kfa.ENV, "0")
    rs.reset_for_tests()
    kfa.reset_for_tests()
    w = KV._world()
    t = {"now": 100.0}
    w.ex.clock = lambda: t["now"]
    ke.install(w.ex)
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: tokens)
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: STAGES)
    monkeypatch.setattr(ke, "shrink_hold_s", lambda: 0.0)
    alloc = types.SimpleNamespace(num_pages=7000, free_pages=RS._dev(range(6800, 7001)), release_pages=RS._dev([]))
    s = KV._sched(waiting_tokens=(6500,))
    s.token_to_kv_pool_allocator = alloc
    ke.scheduler_tick(s)
    s.waiting_queue = []
    for _ in range(80):
        t["now"] += 31.0
        RS._ARMED[0] = True
        try:
            rs.round_boundary(s)
            ke.scheduler_tick(s)
        finally:
            RS._ARMED[0] = False
    assert guard["n"] >= 1 and "max_live_page" in guard["what"], guard["what"]
