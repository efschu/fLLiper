# SPDX-License-Identifier: Apache-2.0
"""B1 (30.09., NF y4i): the HiCache publish leaves the D->P flip's quiesce.

THE FINDING (y4i 09301011, 12 D->P flips, front clock ms-exact): the first
Quiesce-/flush_cache was rejected in 11/12 flips ("hicache_backup(n)"),
#1470 FLUSH-PUBLISH waited before that 32-166 ms, FLIP begin -> Quiesce done
median 98 ms (53-410); D was empty before every flip for 137-333 ms.

(1) D-IDLE-PUBLISH: the sweep from Scheduler.on_idle -- only on empty
    run/queue, not sleeping, without clock, with node cap.
(2) FLUSH-QUIESCE-NONBLOCK: the quiesce answers "quiesced" when the
    only blockers across all ranks are its own backup; tree, pools and
    ongoing writes remain -- the sleep leg drains, publishes,
    joins and resets before kv_cache pauses.
"""

from __future__ import annotations

import inspect
import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="stage-a-test-cpu")


def _nb():
    from flliper.srt.managers import pdflip_flush_nonblock as nb

    return nb


@pytest.fixture
def armed_d(monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    monkeypatch.setenv("FLLIPER_PDFLIP_ENABLE_D_IDLE_PUBLISH", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_ENABLE_FLUSH_QUIESCE_NONBLOCK", "1")


class _Batch:
    def __init__(self, n=0):
        self.reqs = [object()] * n

    def is_empty(self):
        return not self.reqs


class _Tree:
    def __init__(self, sweeps=(), group_max=0):
        self.sweeps = list(sweeps)
        self.sweep_calls = []
        self.drains = 0
        self.resets = 0
        self.group_max_calls = []
        self._gm = group_max

    def publish_unbacked_sweep(self, max_issue=64, **_):
        self.sweep_calls.append(max_issue)
        return dict(self.sweeps.pop(0)) if self.sweeps else {"unbacked": 0, "issued": 0, "pending": 0}

    def writing_check(self, write_back=False):
        if write_back:
            self.drains += 1

    def hicache_group_max(self, vec, label=""):
        self.group_max_calls.append((list(vec), label))
        return [max(int(vec[0]), int(self._gm))]

    def reset(self):
        self.resets += 1


def _sched(tree, *, blockers=("hicache_backup(1)",), group_idle=False, running=0, waiting=0,
           dormant=False, fct=7):
    s = types.SimpleNamespace(
        enable_hierarchical_cache=True, tree_cache=tree, running_batch=_Batch(running),
        waiting_queue=[object()] * waiting, chunked_req=None, anchor_tails=None,
        pdflip_dormant=dormant, _engine_paused=False, forward_ct=fct,
        ps=types.SimpleNamespace(pp_size=1, pp_rank=0))
    s.idle_blockers = lambda exempt_prefetch=(): list(blockers)
    s.group_idle_verdict = lambda tp_group_verdict=False: (group_idle, "stub verdict")
    return s


# ---- the switches ------------------------------------------------------------------

def test_switches_default_on_after_metal():
    # y4l metal (rc12z30y4l, -clk-po-pm-b1): on by default; "off" via env
    from flliper.srt.environ import envs

    assert envs.FLLIPER_PDFLIP_ENABLE_D_IDLE_PUBLISH.get() is True
    assert envs.FLLIPER_PDFLIP_ENABLE_FLUSH_QUIESCE_NONBLOCK.get() is True
    assert envs.FLLIPER_PDFLIP_FLUSH_NONBLOCK_GROUPS.get() == "D"
    assert envs.FLLIPER_PDFLIP_D_IDLE_PUBLISH_MAX_ISSUE.get() == 1


def test_groups_gate(monkeypatch, armed_d):
    nb = _nb()
    assert nb.idle_publish_on() and nb.quiesce_nonblock_on()
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "P")
    assert not nb.idle_publish_on() and not nb.quiesce_nonblock_on()


def test_hard_blockers_keep_every_other_clause():
    nb = _nb()
    own = ["hicache_write_through(2)", "hicache_backup(1)", "hicache_prefetch(1: ab)",
           "waiting_queue", "hicache_load_back(1)"]
    assert nb.hard_blockers(own) == ["hicache_prefetch(1: ab)", "waiting_queue", "hicache_load_back(1)"]


# ---- part 2: the quiesce verdict ---------------------------------------------------

def test_quiesce_verdict_soft_only_answers_quiesced(armed_d):
    nb = _nb()
    tree = _Tree()
    s = _sched(tree, blockers=["hicache_write_through(1)", "hicache_backup(1)"])
    detail = nb.quiesce_verdict(s, group_idle=False, tp_group_verdict=True)
    assert detail and "quiesced" in detail and "BEFORE the kv_cache pause" in detail
    assert tree.group_max_calls == [([0], "flush_cache/nonblock_hard")]


def test_quiesce_verdict_refuses_on_any_hard_blocker_in_the_group(armed_d):
    nb = _nb()
    # this rank soft only, another rank hard (the reduced MAX says 1)
    tree = _Tree(group_max=1)
    s = _sched(tree, blockers=["hicache_backup(1)"])
    assert nb.quiesce_verdict(s, group_idle=False, tp_group_verdict=True) is None
    # this rank hard
    tree = _Tree()
    s = _sched(tree, blockers=["hicache_backup(1)", "hicache_prefetch(1: ab)"])
    assert nb.quiesce_verdict(s, group_idle=False, tp_group_verdict=True) is None
    assert tree.group_max_calls == [([1], "flush_cache/nonblock_hard")]


def test_quiesce_verdict_inert_outside_its_case(armed_d, monkeypatch):
    nb = _nb()
    tree = _Tree()
    s = _sched(tree)
    assert nb.quiesce_verdict(s, group_idle=True, tp_group_verdict=True) is None     # idle: the reset
    assert nb.quiesce_verdict(s, group_idle=False, tp_group_verdict=False) is None   # sleep leg's own flush
    s.ps.pp_size = 3
    assert nb.quiesce_verdict(s, group_idle=False, tp_group_verdict=True) is None    # PP: the vote lap
    s.ps.pp_size = 1
    monkeypatch.setenv("FLLIPER_PDFLIP_ENABLE_FLUSH_QUIESCE_NONBLOCK", "0")
    assert nb.quiesce_verdict(s, group_idle=False, tp_group_verdict=True) is None
    assert tree.group_max_calls == []    # no collective was posted in any of these


def test_quiesce_sweep_blocking(armed_d, monkeypatch):
    nb = _nb()
    s = _sched(_Tree())
    assert nb.quiesce_sweep_blocking(s, {}, True) is False
    assert nb.quiesce_sweep_blocking(s, {"unbacked": 3, "issued": 3}, True) is False
    assert nb.quiesce_sweep_blocking(s, {"unbacked": 5, "issued": 3}, True) is True  # a node left
    assert nb.quiesce_sweep_blocking(s, {}, False) is True                           # not the quiesce
    monkeypatch.setenv("FLLIPER_PDFLIP_ENABLE_FLUSH_QUIESCE_NONBLOCK", "0")
    assert nb.quiesce_sweep_blocking(s, {}, True) is True


# ---- part 2 through Scheduler.flush_cache ------------------------------------------

def _flush(s, tp=True):
    from flliper.srt.managers.scheduler import Scheduler

    return Scheduler.flush_cache(s, tp_group_verdict=tp)


def test_flush_base_drains_and_refuses(monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    monkeypatch.setenv("FLLIPER_PDFLIP_ENABLE_FLUSH_QUIESCE_NONBLOCK", "0")   # the off form
    tree = _Tree(sweeps=[{"unbacked": 1, "issued": 1, "pending": 1}, {"unbacked": 0}])
    s = _sched(tree)
    assert _flush(s) is False                 # the y4i 400: hicache_backup(1)
    assert tree.drains >= 1 and tree.resets == 0


def test_flush_nonblock_issues_does_not_join_and_answers_quiesced(armed_d, caplog):
    tree = _Tree(sweeps=[{"unbacked": 1, "issued": 1, "pending": 1}])
    s = _sched(tree, blockers=["hicache_write_through(1)"])
    with caplog.at_level(logging.INFO):
        assert _flush(s) is True
    assert tree.sweep_calls == [256]          # one issuing pass
    assert tree.drains == 0                   # no write-back join in the quiesce
    assert tree.resets == 0                   # the tree is kept for the sleep leg
    assert "B1 NONBLOCK: issued, not joined here" in caplog.text
    assert "PDFLIP-FLUSH-NONBLOCK quiesced" in caplog.text


def test_flush_nonblock_keeps_the_1470_loop_when_a_node_is_left(armed_d):
    # pin budget: 3 un-backed, 1 issued -> the blocking loop, then quiesced
    tree = _Tree(sweeps=[{"unbacked": 3, "issued": 1, "pending": 1},
                         {"unbacked": 2, "issued": 2, "pending": 2},
                         {"unbacked": 0}])
    s = _sched(tree, blockers=["hicache_backup(3)"])
    assert _flush(s) is True
    assert len(tree.sweep_calls) == 3 and tree.drains >= 2 and tree.resets == 0


def test_flush_nonblock_still_refuses_a_hard_blocker(armed_d):
    tree = _Tree(sweeps=[{"unbacked": 0}], group_max=1)
    s = _sched(tree, blockers=["hicache_backup(1)"])
    assert _flush(s) is False and tree.resets == 0


# ---- part 1: the idle publisher ----------------------------------------------------

def test_idle_publish_gate_and_cap(armed_d, monkeypatch):
    nb = _nb()
    monkeypatch.setenv("FLLIPER_PDFLIP_D_IDLE_PUBLISH_MAX_ISSUE", "2")
    for kw in ({"dormant": True}, {"running": 1}, {"waiting": 1}):
        tree = _Tree()
        assert nb.idle_publish(_sched(tree, **kw)) is None and tree.sweep_calls == []
    tree = _Tree(sweeps=[{"unbacked": 3, "issued": 2, "pending": 0}])
    s = _sched(tree)
    st = nb.idle_publish(s)
    assert st["issued"] == 2 and tree.sweep_calls == [2]
    monkeypatch.setenv("FLLIPER_PDFLIP_ENABLE_D_IDLE_PUBLISH", "0")
    assert nb.idle_publish(_sched(_Tree())) is None


def test_idle_publish_walks_once_per_forward(armed_d):
    nb = _nb()
    tree = _Tree(sweeps=[{"unbacked": 1, "issued": 1}, {"unbacked": 0, "issued": 0}])
    s = _sched(tree, fct=10)
    nb.idle_publish(s)                  # issued all it saw -> clean at forward 10
    nb.idle_publish(s)
    nb.idle_publish(s)
    assert tree.sweep_calls == [1]      # no repeat walk while nothing ran
    s.forward_ct = 11                   # a forward ran: walk again
    nb.idle_publish(s)
    assert tree.sweep_calls == [1, 1]
    # a pass left nodes (cap) -> the next idle pass continues
    tree2 = _Tree(sweeps=[{"unbacked": 3, "issued": 1}, {"unbacked": 2, "issued": 1}])
    s2 = _sched(tree2, fct=3)
    nb.idle_publish(s2)
    nb.idle_publish(s2)
    assert tree2.sweep_calls == [1, 1]
    # refused (nothing issuable): no spin
    tree3 = _Tree(sweeps=[{"unbacked": 2, "issued": 0, "refused": 2}])
    s3 = _sched(tree3, fct=5)
    nb.idle_publish(s3)
    nb.idle_publish(s3)
    assert tree3.sweep_calls == [1]


def test_idle_publish_never_raises(armed_d, caplog):
    nb = _nb()

    class _Bad(_Tree):
        def publish_unbacked_sweep(self, **_):
            raise RuntimeError("arena")

    with caplog.at_level(logging.WARNING):
        assert nb.idle_publish(_sched(_Bad())) is None
    assert "PDFLIP-D-IDLE-PUBLISH raised RuntimeError" in caplog.text


# ---- the wiring and the sleep leg's order (the data-safety premise) ----------------

def test_on_idle_publishes_before_the_idle_test():
    from flliper.srt.managers.scheduler import Scheduler

    src = inspect.getsource(Scheduler.on_idle)
    assert src.index("_pdflip_flush_nonblock.idle_publish(self)") < src.index("if not self.is_fully_idle():")


def test_sleep_leg_drains_asserts_flushes_before_the_kv_pause():
    """Part 2 hands the drain, the publish and the reset to the sleep
    leg; this pins the order that makes it lossless."""
    from flliper.srt.managers.scheduler_components import weight_updater as wu

    src = open(wu.__file__).read()
    i = src.index("    def _pdflip_release_memory_occupation_body") if \
        "    def _pdflip_release_memory_occupation_body" in src else \
        src.index("self._pdflip_drain_hicache_before_sleep()\n        _pdflip_ph(\"drain_hicache\")")
    body = src[i:]
    i_drain = body.index("self._pdflip_drain_hicache_before_sleep()")
    i_assert = body.index("self._pdflip_sleep_idle()")
    # Q-570: the flush runs through the guard that leaves no device value in any rank's tree
    i_flush = body.index("self._pdflip_sleep_flush()")
    i_pause = body.index("self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_KV_CACHE)")
    assert i_drain < i_assert < i_flush < i_pause


def test_the_1470_join_and_reset_order_is_unchanged():
    from flliper.srt.managers.scheduler import Scheduler

    src = inspect.getsource(Scheduler.flush_cache)
    i_q = src.index("_pdflip_flush_nonblock.quiesce_verdict(")
    i_join = src.index("self._pdflip_join_store_writes_before_reset()")
    i_reset = src.index("self.tree_cache.reset()")
    # the quiesced answer returns before any reset; the idle path is as before
    assert i_q < i_join < i_reset


# ---- part 1c: the idle pump (formhp-idlepump-1201, (456)) --------------------------
# METAL Z1E84 01.12.: "PDFLIP PUBLISH-SWEEP n=377 unbacked=191 issued=0 refused=191 ... arena_full_skipped=190
# refused_by=arena_claim:3,parent_unbacked:188" -- the pass marked the forward count clean; 4 s later every page had its L3 copy
# ("written_total=23450", "complete=2592 pinned=2592 own_held=2592") and nobody asked again: 191 of 196 nodes stayed device-only.
REFUSED_377 = {"unbacked": 191, "issued": 0, "refused": 191, "arena_refused": 191, "pending": 1}


@pytest.fixture
def pump(armed_d, monkeypatch):
    nb = _nb()
    monkeypatch.delenv("FLLIPER_PDFLIP_D_IDLE_PUBLISH_PUMP", raising=False)
    ev = {"gen": 100, "hand": 0, "single": True}
    monkeypatch.setattr(nb, "_pump_single_user", lambda scheduler: ev["single"])
    from flliper.srt.mem_cache import l3_secured as l3s

    monkeypatch.setattr(l3s, "cycles", lambda: ev["gen"])      # ev["gen"]: the write-behind's finished cycles ((457): not the record's generation)
    monkeypatch.setitem(l3s.HAND_STATS, "freed", 0)
    for k in nb.PUMP_STATS:
        monkeypatch.setitem(nb.PUMP_STATS, k, 0)
    return nb, ev, l3s


def _pump_tree(sweeps):
    t = _Tree(sweeps=sweeps)
    t.ongoing_write_through = {}
    return t


def test_456_metal_a_pass_refused_for_room_is_asked_again_when_an_l3_copy_is_published(pump, caplog):
    nb, ev, _l3s = pump
    tree = _pump_tree([dict(REFUSED_377), {"unbacked": 191, "issued": 1, "pending": 1}, {"unbacked": 190, "issued": 1, "pending": 2},
                       dict(REFUSED_377, unbacked=189, refused=189)])
    s = _sched(tree, fct=40)
    with caplog.at_level(logging.INFO):
        nb.idle_publish(s)                               # the metal's pass: refused for room
        for _ in range(5):
            assert nb.idle_publish(s) is None            # nothing moved: no walk (the loop ticks every <= 50 ms)
        assert tree.sweep_calls == [1], "a waiting pump walked the tree although no event of the room came"
        ev["gen"] += 1                                   # the write-behind published a copy
        st = nb.idle_publish(s)
    assert st is not None and st["issued"] == 1 and tree.sweep_calls == [1, 1], "the metal: nobody asked again before the next forward"
    nb.idle_publish(s)                                   # nodes are left and the last pass issued: the next iteration continues (as before)
    nb.idle_publish(s)                                   # refused again: waits for the next event
    assert tree.sweep_calls == [1, 1, 1, 1]
    assert nb.idle_publish(s) is None and tree.sweep_calls == [1, 1, 1, 1]
    said = [r.getMessage() for r in caplog.records if nb.LINE_PUMP in r.getMessage()]
    assert len(said) == 1 and "begin unbacked=191" in said[0], said
    assert nb.PUMP_STATS["episodes"] == 1 and nb.PUMP_STATS["rearmed"] == 1 and nb.PUMP_STATS["issued"] == 1


def test_456_a_hand_over_free_is_an_event_too_and_a_published_chunk_or_an_ack_is_not(pump, monkeypatch):
    """(457): the record's generation (one move per published chunk of 8 pages) and the write-through count are NOT events -- Z1E85
    "PDFLIP-D-IDLE-PUMP end=forward issued=0 sweeps=187 rearmed=187 s=6.7": a tree walk per chunk, nothing issued."""
    nb, ev, l3s = pump
    tree = _pump_tree([dict(REFUSED_377), {"unbacked": 191, "issued": 1}])
    tree.ongoing_write_through = {7: object()}
    s = _sched(tree, fct=41)
    nb.idle_publish(s)
    assert nb.idle_publish(s) is None
    for _ in range(187):
        l3s._bump()                                      # the writer publishes chunk after chunk
        assert nb.idle_publish(s) is None
    tree.ongoing_write_through.clear()                   # an ack: its slots are COMPLETE now -- the writer's cycle is the event, not this
    assert nb.idle_publish(s) is None and tree.sweep_calls == [1], "the spin of the metal"
    l3s.HAND_STATS["freed"] += 3
    assert nb.idle_publish(s) is not None and tree.sweep_calls == [1, 1]


def test_456_an_event_during_the_refused_walk_itself_is_not_lost(pump, monkeypatch):
    """the snapshot is taken BEFORE the sweep: a copy published while the sweep walked re-arms the very next iteration"""
    nb, ev, _l3s = pump
    tree = _pump_tree([dict(REFUSED_377), {"unbacked": 191, "issued": 1}])
    real = tree.publish_unbacked_sweep

    def sweep(max_issue=64, **kw):
        out = real(max_issue=max_issue, **kw)
        if len(tree.sweep_calls) == 1:
            ev["gen"] += 1                               # the write-behind's last copy lands while the refused pass walks
        return out

    tree.publish_unbacked_sweep = sweep
    s = _sched(tree, fct=42)
    nb.idle_publish(s)
    assert nb.idle_publish(s) is not None and tree.sweep_calls == [1, 1], "the lost wake-up: all pages copied, the pump waits for ever"


def test_456_the_drain_ends_the_episode_and_a_forward_ends_it_too(pump, caplog):
    nb, ev, _l3s = pump
    tree = _pump_tree([dict(REFUSED_377, unbacked=2, refused=2, arena_refused=2), {"unbacked": 2, "issued": 1}, {"unbacked": 1, "issued": 1}])
    s = _sched(tree, fct=43)
    with caplog.at_level(logging.INFO):
        nb.idle_publish(s)
        ev["gen"] += 1
        nb.idle_publish(s)
        nb.idle_publish(s)
    said = [r.getMessage() for r in caplog.records if nb.LINE_PUMP in r.getMessage()]
    assert len(said) == 2 and "end=drained issued=2 of 2" in said[1], said
    assert nb.PUMP_STATS["drained"] == 1 and getattr(s, "_pdflip_idle_pump_ep", None) is None
    # an episode a request cuts short: named with what it left; the pass after the forward is the ordinary one
    caplog.clear()
    tree2 = _pump_tree([dict(REFUSED_377), {"unbacked": 191, "issued": 1}])
    s2 = _sched(tree2, fct=50)
    with caplog.at_level(logging.INFO):
        nb.idle_publish(s2)
        s2.forward_ct = 51
        nb.idle_publish(s2)
    said = [r.getMessage() for r in caplog.records if nb.LINE_PUMP in r.getMessage()]
    assert any("end=forward" in m and "unbacked_left=191 of 191" in m for m in said), said
    assert nb.PUMP_STATS["by_forward"] == 1


@pytest.mark.parametrize("why", ["switch_off", "tp_group", "no_room_reason", "snapshot_unreadable"])
def test_456_mutant_and_fences_the_pass_of_before(pump, monkeypatch, why):
    """the switch off IS the metal; a TP / PP group keeps its lockstep passes; a refusal no room event heals does not arm; an unreadable
    snapshot never arms."""
    nb, ev, l3s = pump
    refused = dict(REFUSED_377)
    if why == "switch_off":
        monkeypatch.setenv("FLLIPER_PDFLIP_D_IDLE_PUBLISH_PUMP", "0")
    elif why == "tp_group":
        ev["single"] = False
    elif why == "no_room_reason":
        refused = {"unbacked": 2, "issued": 0, "refused": 2}          # e.g. direct_no_hashes: no event of the room changes it
    else:
        monkeypatch.setattr(nb, "pump_snapshot", lambda scheduler: None)
    tree = _pump_tree([refused, {"unbacked": 191, "issued": 1}])
    s = _sched(tree, fct=44)
    nb.idle_publish(s)
    ev["gen"] += 5
    l3s.HAND_STATS["freed"] += 5
    assert nb.idle_publish(s) is None and tree.sweep_calls == [1], why
    s.forward_ct = 45
    assert nb.idle_publish(s) is not None and tree.sweep_calls == [1, 1], "the next forward re-arms the pass, as before"


def test_456_the_gate_stands_above_the_pump(pump):
    """a request waits / a batch runs: the pump does not walk although its event came (HiCache never brakes prefill or decode)"""
    nb, ev, _l3s = pump
    tree = _pump_tree([dict(REFUSED_377), {"unbacked": 191, "issued": 1}])
    s = _sched(tree, fct=46)
    nb.idle_publish(s)
    ev["gen"] += 1
    s.waiting_queue = [object()]
    assert nb.idle_publish(s) is None and tree.sweep_calls == [1]
    s.waiting_queue = []
    s.running_batch = _Batch(1)
    assert nb.idle_publish(s) is None and tree.sweep_calls == [1]
    s.running_batch = _Batch(0)
    assert nb.idle_publish(s) is not None and tree.sweep_calls == [1, 1]


def test_456_the_snapshot_reads_the_real_counters():
    nb = _nb()
    from flliper.srt.mem_cache import l3_secured as l3s

    tree = _pump_tree([])
    a = nb.pump_snapshot(_sched(tree))
    assert a == (l3s.cycles(), int(l3s.HAND_STATS["freed"]))
    l3s._bump()
    assert nb.pump_snapshot(_sched(tree)) == a, "a published chunk is no event of the pump"
    # the writer's loop: a pass that wrote and was not cut short ends a cycle; a cut pass, an empty pass and a failed one do not
    for tot, moves in (({"sliced": True, "written": 9}, False), ({"sliced": False, "written": 0}, False), (None, False),
                       ({"sliced": False, "written": 3}, True)):
        before = l3s.cycles()
        l3s.note_cycle(tot)
        assert (l3s.cycles() != before) is moves, tot
    assert nb.pump_snapshot(_sched(tree)) != a


# ---- (457): the pump makes the room it can make itself ------------------------------
# METAL Z1E85 01.12.: "PDFLIP-D-IDLE-PUMP begin unbacked=127 refused=127 arena_refused=127" and nothing for 360 s -- every
# page of the arena already HAD its L3 copy (no event came), and the sweep's own spill passes over the claimer's ancestor chain, which on
# one long session is every L2 copy there is.
def _room_tree(sweeps, frees):
    t = _pump_tree(sweeps)
    t.passages = []

    def passage(need_pages=0):
        t.passages.append(need_pages)
        return frees.pop(0) if frees else 0

    t.pdflip_idle_passage = passage
    return t


def test_457_metal_no_event_comes_the_pump_hands_the_copied_pages_back_and_sweeps_again(pump, monkeypatch, caplog):
    nb, ev, _l3s = pump
    for k in nb.PUMP_ROOM_STATS:
        monkeypatch.setitem(nb.PUMP_ROOM_STATS, k, 0)
    refused = dict(REFUSED_377, unbacked=127, refused=127, arena_refused=127)
    tree = _room_tree([dict(refused), {"unbacked": 127, "issued": 1}, {"unbacked": 126, "issued": 1}, dict(refused, unbacked=125),
                       {"unbacked": 125, "issued": 1}], frees=[330, 330])
    s = _sched(tree, fct=60)
    with caplog.at_level(logging.INFO):
        nb.idle_publish(s)                               # refused: the passage frees 330 slots
        assert tree.passages == [0]
        st = nb.idle_publish(s)                          # NO event came -- the metal stood here for 360 s
    assert st is not None and st["issued"] == 1 and tree.sweep_calls == [1, 1], "the pump waits for an event although it freed room itself"
    nb.idle_publish(s)                                   # the next node
    nb.idle_publish(s)                                   # refused again (the freed slots are used up): a node went out since -> passage again
    assert tree.passages == [0, 0]
    nb.idle_publish(s)
    assert tree.sweep_calls == [1, 1, 1, 1, 1] and nb.PUMP_ROOM_STATS == {"asked": 2, "freed_calls": 2, "slots": 660}
    said = [r.getMessage() for r in caplog.records if nb.LINE_PUMP in r.getMessage()]
    assert len(said) == 1 and "begin unbacked=127" in said[0], said   # the episode is named although the pump never waited


def test_457_a_passage_that_frees_nothing_or_does_not_help_waits_for_the_event_and_is_asked_again_after_it(pump, monkeypatch):
    nb, ev, _l3s = pump
    for k in nb.PUMP_ROOM_STATS:
        monkeypatch.setitem(nb.PUMP_ROOM_STATS, k, 0)
    refused = dict(REFUSED_377)
    # (a) nothing copied yet: the passage frees nothing -> the event wait of (456)
    tree = _room_tree([dict(refused), dict(refused), {"unbacked": 191, "issued": 1}], frees=[0, 64])
    s = _sched(tree, fct=61)
    nb.idle_publish(s)
    for _ in range(4):
        assert nb.idle_publish(s) is None
    assert tree.passages == [0] and tree.sweep_calls == [1], "a passage per idle iteration: the spin (457) must not make"
    ev["gen"] += 1                                       # the write-behind published copies: sweep (still refused), THEN the passage finds them
    nb.idle_publish(s)
    assert tree.passages == [0, 0] and tree.sweep_calls == [1, 1]
    assert nb.idle_publish(s) is not None and tree.sweep_calls == [1, 1, 1], "the freed slots were not used at once"
    # (b) slots freed, but the sweep is refused again without issuing (another pool says no): no second passage before an event
    tree2 = _room_tree([dict(refused), dict(refused), dict(refused)], frees=[330, 330, 330])
    s2 = _sched(tree2, fct=62)
    nb.idle_publish(s2)
    nb.idle_publish(s2)
    for _ in range(4):
        assert nb.idle_publish(s2) is None
    assert tree2.passages == [0] and tree2.sweep_calls == [1, 1], "passage -> refused sweep -> passage ...: a loop without progress"


@pytest.mark.parametrize("why", ["switch_off", "tp_group", "no_passage_on_the_tree"])
def test_457_fences_no_passage_where_the_pump_is_not_armed(pump, monkeypatch, why):
    nb, ev, _l3s = pump
    tree = _room_tree([dict(REFUSED_377)], frees=[330])
    if why == "switch_off":
        monkeypatch.setenv("FLLIPER_PDFLIP_D_IDLE_PUBLISH_PUMP", "0")
    elif why == "tp_group":
        ev["single"] = False
    else:
        del tree.pdflip_idle_passage
    s = _sched(tree, fct=63)
    nb.idle_publish(s)
    assert tree.passages == [] and nb.idle_publish(s) is None and tree.sweep_calls == [1], why

