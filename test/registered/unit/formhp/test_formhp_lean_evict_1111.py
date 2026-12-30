# SPDX-License-Identifier: Apache-2.0
"""formhp-lean-evict-1111 (boot ..._093954 "LEAN held ... held=1024 grow=9 shrink=0"):
without KV-DOWN the secured, evictable cache leaves above the wanted stage hold the live floor up, so the lean stage never shrinks and the index
keys (48 MiB per 65536 stage) stay mapped while experts starve. The fix: when a lean shrink is pending, _lean_evict_offer records the wanted stage
and lean_evict_step evicts those leaves ON THE SCHEDULER THREAD, budgeted, beside KVFREE (_formhp_run_full_pass / loop_step). CPU only.

Re-review (6): NEVER a side thread -- demote_above / _evict_device_leaf write the radix tree, the free lists and the host backup; a second
writer contaminated the free list (boot 08:25 crash). Pinned: the walk runs on the CALLER (scheduler) thread, no round-side job is registered;
after a load drop the stage shrinks to the usage; a locked leaf stays. Mutant: eviction off -> the stage stays held high.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import threading
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_kvstream as ks  # noqa: E402
from flliper.srt import formhp_kvstream_stage as kss  # noqa: E402
from flliper.srt import formhp_round_side as rs  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_lev_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KV = _sibling("test_formhp_kv_elastic_1026")
KD = _sibling("test_formhp_kvdown_1028")
STAGES = (1000, 2000, 4000, 7000)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for e in (kss.LEAN_ENV, kss.ENV, "FLLIPER_FORMHP_KV_LEAN_EVICT", "FLLIPER_FORMHP_KV_LEAN_EVICT_MS"):
        monkeypatch.delenv(e, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_EVERY_S", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_REST", "0")   # the clocks; with the place of one conversation: test_formhp_kv_rest_1228
    for m in (kss, rs):
        m.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.install(None)
    ke._lean_evict_reset()
    monkeypatch.setattr(ks, "_PLAN", object())          # FORMHP-KVSTREAM live -> the lean stage runs
    yield
    for m in (kss, rs):
        m.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.install(None)
    ke._lean_evict_reset()


def _setup(monkeypatch):
    w = KV._world()
    t = {"now": 100.0}
    w.ex.clock = lambda: t["now"]
    ke.install(w.ex)
    caps = []
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: caps.append(int(tokens)) or int(tokens))
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: STAGES)
    monkeypatch.setattr(ke, "shrink_hold_s", lambda: 0.0)
    alloc = KD._Alloc()
    monkeypatch.setattr(V, "max_live_page", lambda a: max(a.live) if a.live else 0)
    tree = KD._Tree(alloc)
    s = KV._sched(waiting_tokens=(6500,))
    s.token_to_kv_pool_allocator = alloc
    s.tree_cache = tree
    s._formhp_solo = True                               # the Form B solo host (S1 b)
    ke.scheduler_tick(s)                                # the long turn arrives: grow to the top
    assert w.ex.tokens == 7000
    s.running_batch.reqs, s.waiting_queue = list(s.waiting_queue), []
    ke.scheduler_tick(s)
    return w, t, caps, alloc, tree, s


def test_after_load_drop_the_evictable_leaves_are_cleared_and_the_stage_shrinks(monkeypatch, caplog):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    a = tree.add("A", range(1, 901), t=1.0)             # the finished turn's prompt cached: prefix below 1000, tail up to 6500 (backed)
    b = tree.add("B", range(901, 6501), a, t=2.0)
    s.running_batch.reqs = []                           # the load drops: nothing running, only the cached leaves hold the floor
    with caplog.at_level(logging.INFO):
        ke.scheduler_tick(s)                            # the shrink is decided but held: the floor (6500) is above the wanted stage
        assert w.ex.tokens == 7000 and s._formhp_mem_sched.pending is not None
        assert ke._LEAN_EVICT["target"] is not None     # the wanted stage is recorded for the scheduler-thread walk
        res = ke.lean_evict_step(s)                     # the budgeted slice ON THE SCHEDULER THREAD clears the evictable leaves
        assert res is not None and res.region_freed_tokens > 0
        assert "B" in tree.evicted_ids                  # the tail above the stage left
        ke.scheduler_tick(s)                            # the floor dropped: the stage shrinks to the usage
        assert w.ex.tokens == 1000, w.ex.tokens
        assert caps[-1] == 1000                         # the cap followed the shrink down
    assert ke._LEAN_EVICT["freed_tokens"] > 0
    assert any("evict: freed" in r.getMessage() and "MiB" in r.getMessage() for r in caplog.records)
    assert kss.stats()["lean_shrink"] >= 1


def test_the_eviction_runs_on_the_caller_thread_no_side_job(monkeypatch):
    # Re-review (6): the walk runs on the CALLER (scheduler) thread, never a side thread (the boot-08:25 free-list data race)
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    tree.add("B", range(901, 6501), tree.add("A", range(1, 901), t=1.0), t=2.0)
    s.running_batch.reqs = []
    registered = []
    monkeypatch.setattr(rs, "register", lambda *a, **k: registered.append(a[0]) or True)
    ke.scheduler_tick(s)                                # records the target; must NOT register a round-side job
    assert registered == []                             # no side job -- the walk is the scheduler thread's
    caller = threading.get_ident()
    ke.lean_evict_step(s)                               # called from this (the scheduler) thread
    assert ke._LEAN_EVICT["thread"] == caller           # the eviction ran on the caller thread, not a side thread


def test_a_locked_leaf_is_not_evicted(monkeypatch):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    a = tree.add("A", range(1, 901), t=1.0)
    b = tree.add("B", range(901, 6501), a, t=2.0)
    b.component_data[0].lock_ref = 1                    # a running request holds B: it is NOT evictable
    tree.refresh()
    s.running_batch.reqs = []
    ke.scheduler_tick(s)
    ke.lean_evict_step(s)
    assert "B" not in tree.evicted_ids                  # the locked leaf stays -- only evictable leaves leave (head/preload prefix excluded)
    assert 6500 in alloc.live


def test_mutant_eviction_off_keeps_the_stage_held_high(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_LEAN_EVICT", "0")
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    a = tree.add("A", range(1, 901), t=1.0)
    b = tree.add("B", range(901, 6501), a, t=2.0)
    s.running_batch.reqs = []
    for _ in range(5):
        ke.scheduler_tick(s)                            # no eviction: the floor stays at 6500, the stage never shrinks
        ke.lean_evict_step(s)
    assert w.ex.tokens == 7000 and s._formhp_mem_sched.pending is not None   # the forbidden state the pin catches
    assert tree.evicted_ids == [] and ke._LEAN_EVICT["target"] is None


def test_the_offer_targets_the_wanted_stage_in_pages(monkeypatch):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    tree.add("B", range(901, 6501), tree.add("A", range(1, 901), t=1.0), t=2.0)
    s.running_batch.reqs = []
    ke.scheduler_tick(s)
    tgt = ke._LEAN_EVICT["target"]
    assert tgt is not None
    assert tgt["tree"] is tree and tgt["limit_slot"] == 1001      # the wanted stage (1000 tokens) at page_size 1: pages 1..1000
    res = ke.lean_evict_step(s)
    assert res is not None and res.region_freed_tokens > 0


# -- S1 (review of e1b507b013): no stale line, throttled, cached node set ---------------------------------------------------------------------
def _clock(monkeypatch, t0=1000.0):
    c = {"t": t0}
    monkeypatch.setattr(ke, "_lean_clock", lambda: c["t"])
    return c


def test_s1a_after_the_shrink_is_done_the_old_line_is_dropped_and_nothing_above_it_is_demoted(monkeypatch):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    c = _clock(monkeypatch)
    a = tree.add("A", range(1, 901), t=1.0)
    tree.add("B", range(901, 6501), a, t=2.0)
    s.running_batch.reqs = []
    ke.scheduler_tick(s)
    ke.lean_evict_step(s)
    ke.scheduler_tick(s)                                # the shrink is done
    assert w.ex.tokens == 1000
    assert ke._LEAN_EVICT["target"] is None             # the line of the finished shrink is gone
    c["t"] += 5.0
    late = tree.add("C", range(2001, 2501), t=9.0)      # a fresh cached leaf ABOVE the old line (1000)
    before = list(tree.evicted_ids)
    assert ke.lean_evict_step(s) is None                # nothing runs: no pending shrink
    assert tree.evicted_ids == before and "C" not in tree.evicted_ids


def test_s1a_an_aborted_pending_drops_the_target(monkeypatch):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    _clock(monkeypatch)
    tree.add("B", range(901, 6501), tree.add("A", range(1, 901), t=1.0), t=2.0)
    s.running_batch.reqs = []
    ke.scheduler_tick(s)
    assert ke._LEAN_EVICT["target"] is not None
    s._formhp_mem_sched.pending = None                  # the machine dropped the pending shrink (load came back)
    assert ke.lean_evict_step(s) is None                # the step itself notices: no run on the old line
    assert ke._LEAN_EVICT["target"] is None and tree.evicted_ids == []


def test_s1a_a_new_stage_change_clears_the_target(monkeypatch):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    _clock(monkeypatch)
    tree.add("B", range(901, 6501), tree.add("A", range(1, 901), t=1.0), t=2.0)
    s.running_batch.reqs = []
    ke.scheduler_tick(s)
    assert ke._LEAN_EVICT["target"] is not None
    s.running_batch.reqs = list(s.waiting_queue) or [type(s)(rid="x", origin_input_ids=[0] * 6000, output_ids=[])]
    s.waiting_queue = [type(s)(rid="y", origin_input_ids=[0] * 6900, output_ids=[])]
    ke.scheduler_tick(s)                                # the load is back: the machine grows / drops the pending -> no stale line
    assert s._formhp_mem_sched.pending is None or w.ex.tokens != 1000
    assert ke._LEAN_EVICT["target"] is None


def test_s1b_throttled_like_kvfree_and_only_on_the_solo_host(monkeypatch):
    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    c = _clock(monkeypatch)
    tree.add("B", range(901, 6501), tree.add("A", range(1, 901), t=1.0), t=2.0)
    s.running_batch.reqs = []
    ke.scheduler_tick(s)
    s._formhp_solo = False
    assert ke.lean_evict_step(s) is None and tree.evicted_ids == []     # not the solo host: nothing
    s._formhp_solo = True
    assert ke.lean_evict_step(s) is not None                           # first slice runs
    assert ke._LEAN_EVICT["passes"] == 1
    c["t"] += 0.01
    assert ke.lean_evict_step(s) is None and ke._LEAN_EVICT["passes"] == 1 and ke._LEAN_EVICT["throttled"] == 1   # inside 50 ms: nothing
    c["t"] += 0.06


def test_s1c_the_node_set_above_the_line_is_built_once_per_generation_not_per_round(monkeypatch):
    from flliper.srt import formhp_kv_down as kd

    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    c = _clock(monkeypatch)
    a = tree.add("A", range(1, 901), t=1.0)
    b = tree.add("B", range(901, 6501), a, t=2.0)
    b.component_data[0].lock_ref = 1                    # locked: nothing can leave, the set stays
    tree.refresh()
    s.running_batch.reqs = []
    ke.scheduler_tick(s)
    calls = []
    real = kd.above_nodes
    monkeypatch.setattr(kd, "above_nodes", lambda *a_, **k: calls.append(1) or real(*a_, **k))
    for _ in range(15):                                 # 15 rounds, 60 ms apart (0.9 s, inside the 1 s window)
        c["t"] += 0.06
        ke.lean_evict_step(s)
    assert len(calls) == 1                              # built once, the idle step does not walk again
    c["t"] += 1.2
    ke.lean_evict_step(s)
    assert len(calls) == 2                              # rebuilt after the window


def test_s1c_the_cached_set_serves_the_following_slices_while_leaves_remain(monkeypatch):
    from flliper.srt import formhp_kv_down as kd

    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    c = _clock(monkeypatch)
    tree.add("B", range(901, 6501), tree.add("A", range(1, 901), t=1.0), t=2.0)
    s.running_batch.reqs = []
    ke.scheduler_tick(s)
    builds, demotes = [], []
    real_above, real_demote = kd.above_nodes, kd._demote
    monkeypatch.setattr(kd, "above_nodes", lambda *a, **k: builds.append(1) or real_above(*a, **k))

    def cut_demote(tree_, above, **k):                  # every slice frees something and is cut by its budget: more leaves remain
        demotes.append(1)
        r = real_demote(tree_, {}, **k)
        r.region_freed_tokens, r.cut = 1, True
        return r

    # an empty dict returns at once in _demote; the fake result stands for 'freed some, cut'
    monkeypatch.setattr(kd, "_demote", cut_demote)
    for _ in range(6):
        c["t"] += 0.06
        ke.lean_evict_step(s)
    assert len(demotes) == 6 and len(builds) == 1       # six slices, ONE build (the set is cached for the generation)


def test_s1c_a_slice_that_found_nothing_sleeps_until_the_rebuild(monkeypatch):
    from flliper.srt import formhp_kv_down as kd

    w, t, caps, alloc, tree, s = _setup(monkeypatch)
    c = _clock(monkeypatch)
    a = tree.add("A", range(1, 901), t=1.0)
    b = tree.add("B", range(901, 6501), a, t=2.0)
    b.component_data[0].lock_ref = 1
    tree.refresh()
    s.running_batch.reqs = []
    ke.scheduler_tick(s)
    demotes = []
    real_demote = kd._demote
    monkeypatch.setattr(kd, "_demote", lambda *a_, **k: demotes.append(1) or real_demote(*a_, **k))
    for _ in range(15):                                 # 0.9 s of rounds, the only leaf above the line is locked
        c["t"] += 0.06
        ke.lean_evict_step(s)
    assert len(demotes) == 1                            # one slice found nothing; the rest of the window does not walk the leaves again


def test_the_line_is_a_place_of_a_token_and_what_lies_under_it_stays(monkeypatch):
    """Qwen3.8-Flash-Next has 64 tokens a page. The line was the stage's count of PAGES, held against the places of tokens: 1412 for a stage of 90368. Every conversation that rested lost all of its K/V but the first 1412 tokens
    while somebody else ran, also what lay well inside the stage."""
    from types import SimpleNamespace

    page, stage = 64, 64 * 16
    alloc = KD._Alloc()
    tree = KD._Tree(alloc)
    of = lambda first, last: range(first * page, (last + 1) * page)
    low = tree.add("low", of(1, 15), t=1.0)
    tree.add("top", of(16, 16), low, t=1.0)             # the stage's last page
    tree.add("high", of(17, 30), t=5.0)                 # used last, and the only one above the stage
    s = SimpleNamespace(tree_cache=tree, _formhp_solo=True, idle_sleeper=None)
    ms = SimpleNamespace(pending=0, stage_tokens=(stage, 2 * stage))
    ke._lean_evict_offer(s, ms, page)
    for _ in range(3):
        ke.lean_evict_step(s)
        ke._LEAN_EVICT["t_last"] = ke._LEAN_EVICT["idle_until"] = None
    assert tree.evicted_ids == ["high"]
