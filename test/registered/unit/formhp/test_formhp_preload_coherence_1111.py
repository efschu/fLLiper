# SPDX-License-Identifier: Apache-2.0
"""formhp-qmadmit-1111 P1 (review): FORMHP-PRELOAD coherence -- the load's PRODUCER reaches the next
batch, and a request whose match crosses the loading node is deferred, so no pass reads UNFILLED KV.

THE HOLE (review): formhp_preload discarded the producer id from tree.ready_to_load_host_cache(). The next
prefill batch got hicache_consumer_index=-1 (scheduler.py wake_preload.consumer_index), LayerDoneCounter.
wait_until then does NOT wait (cache_controller.py: if consumer_index < 0: return). A pass that runs before
the ack -- (a) a RUN end for another reason, (b) a second head sharing the prefix, (c) the timeout/error path
-- read KV the H->D copy had not filled: silently wrong values.

THE FIX: (1) store the producer on the tree where WAKE-PRELOAD stores its own (_pdflip_preload_producer);
wake_preload.consumer_index hands it to the next batch. (2) the admission defers a request whose match ends
on / crosses a node in tree.ongoing_load_back (formhp_preload.loading_match, Form B only).

Mutant: without the producer handoff (the setattr removed) test_producer_reaches_the_next_batch is red.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_preload as FP  # noqa: E402
from flliper.srt.pdflip import wake_preload as WP  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class _Node:
    def __init__(self, nid, parent=None, evicted=True):
        self.id = nid
        self.parent = parent
        self.evicted = evicted


class _Tree:
    """The surface the preload touches; ready_to_load_host_cache returns a real producer id (2)."""
    def __init__(self, avail=1_000_000, evictable=0, producer=2):
        self.cache_controller = object()
        self.ongoing_load_back = {}
        self.root_node = _Node(0, evicted=False)
        self.token_to_kv_pool_allocator = SimpleNamespace(available_size=lambda: avail)
        self._evictable = evictable
        self._producer = producer
        self.calls = []
        self.landed = False

    def evictable_size(self):
        return self._evictable

    def load_back(self, node, mem_quota=None, req=None):
        self.calls.append(("load_back", node.id, mem_quota))
        self.ongoing_load_back[node.id] = object()      # the lock stays until the ack
        return True

    def ready_to_load_host_cache(self):
        self.calls.append(("start_loading",))
        return self._producer

    def loading_check(self):
        self.calls.append(("loading_check",))
        if self.landed:
            self.ongoing_load_back.clear()

    # A2: lock tracking (the preload holds a lock on the landed node until admission)
    def inc_lock_ref(self, node):
        self.locks = getattr(self, "locks", {})
        self.locks[node.id] = self.locks.get(node.id, 0) + 1
        return SimpleNamespace(to_dec_params=lambda: ("dec", node.id))

    def dec_lock_ref(self, node, params):
        self.locks = getattr(self, "locks", {})
        self.locks[node.id] = self.locks.get(node.id, 0) - 1


class _Head:
    def __init__(self, rid, node, host_hit=4096, mamba_hit=1):
        self.rid = rid
        self.node = node
        self._hit = (host_hit, mamba_hit)
        self.host_hit_length = self.mamba_host_hit_length = 0
        self.best_match_node = None
        self.origin_input_ids = []
        self.output_ids = []
        self.prefix_indices = []

    def init_next_round_input(self, tree, cow_mamba=None):
        assert cow_mamba is False
        self.host_hit_length, self.mamba_host_hit_length = self._hit
        self.best_match_node = self.node


def _sched(tree, head):
    s = SimpleNamespace(tree_cache=tree, waiting_queue=[head], _formhp_solo=True)
    s._publish_rank_alone_evict_floor = lambda avail: None
    return s


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PRELOAD", raising=False)   # default AN
    yield


def _start(tree, head):
    """Run one preload step that STARTS a load (pending)."""
    s = _sched(tree, head)
    assert FP.step(s, now=1000.0) == FP.PENDING
    return s


# ---------------------------------------------------------------------------
# (1) the producer reaches the next batch
# ---------------------------------------------------------------------------
def test_producer_reaches_the_next_batch():
    """The load's producer id is stored on the tree and wake_preload.consumer_index hands it to a batch
    that loads nothing (idx=-1). MUTANT: without the handoff the batch gets -1 and does not wait."""
    node = _Node(77)
    tree, head = _Tree(producer=2), _Head("h1", node)
    _start(tree, head)
    assert getattr(tree, WP.ATTR, None) == 2                       # stored where WAKE-PRELOAD stores it
    assert WP.consumer_index(tree, -1) == 2                        # the next batch waits on producer 2
    assert WP.consumer_index(tree, -1) == -1                       # consumed once (WAKE-PRELOAD semantics)


def test_producer_handoff_survives_a_run_end_before_the_ack():
    """(a) A RUN ends for another reason while the load is in flight: the producer is on the tree, so the
    pass's batch still waits (consumer_index >= 0) instead of reading unfilled KV."""
    node = _Node(77)
    tree, head = _Tree(producer=1), _Head("h1", node)
    s = _start(tree, head)
    assert tree.ongoing_load_back                                  # load still in flight (no ack)
    # the RUN ended; the pass builds a batch that loads nothing -> it must inherit the producer
    assert WP.consumer_index(tree, -1) == 1
    # and the head's match is deferred so it is not admitted reading unfilled KV
    assert FP.loading_match(tree, head) is True


def test_own_load_producer_wins_over_the_preload():
    """A batch that loads something (idx >= 0) uses its OWN producer; the preload's is consumed but not used."""
    node = _Node(77)
    tree, head = _Tree(producer=2), _Head("h1", node)
    _start(tree, head)
    assert WP.consumer_index(tree, 0) == 0                         # its own load
    assert getattr(tree, WP.ATTR, None) is None                    # the preload's was consumed


# ---------------------------------------------------------------------------
# (2) the match defer (loading_match)
# ---------------------------------------------------------------------------
def test_loading_match_defers_a_request_ending_on_the_loading_node():
    node = _Node(77)
    tree, head = _Tree(), _Head("h1", node)
    s = _start(tree, head)                                         # arms the solo flag + starts the load
    assert FP.loading_match(tree, head) is True                    # best_match_node is the loading node


def test_loading_match_defers_a_request_crossing_a_loading_ancestor():
    """(b) A second head shares the prefix: its match is a CHILD of the loading node -> the path walk finds it."""
    parent = _Node(77)
    child = _Node(78, parent=parent)
    tree = _Tree()
    head_a = _Head("hA", parent)
    s = _start(tree, head_a)                                       # loads node 77
    head_b = _Head("hB", child)
    head_b.init_next_round_input(tree, cow_mamba=False)
    assert FP.loading_match(tree, head_b) is True                  # crosses the loading ancestor 77


def test_loading_match_false_for_an_unrelated_match():
    node = _Node(77)
    tree, head = _Tree(), _Head("h1", node)
    s = _start(tree, head)
    other = _Head("h2", _Node(99))                                 # a different branch
    other.init_next_round_input(tree, cow_mamba=False)
    assert FP.loading_match(tree, other) is False


def test_loading_match_false_on_the_flip_forms():
    """No preload (solo flag absent): loading_match is always False even with an in-flight load -> the flip
    forms' admission is byte for byte."""
    node = _Node(77)
    tree = _Tree()
    tree.ongoing_load_back[77] = object()                          # a load in flight (e.g. the admission's own)
    head = _Head("h1", node)
    head.init_next_round_input(tree, cow_mamba=False)
    assert getattr(tree, FP._SOLO_ATTR, False) is False
    assert FP.loading_match(tree, head) is False


def test_loading_match_false_when_no_load_in_flight():
    node = _Node(77)
    tree, head = _Tree(), _Head("h1", node)
    s = _start(tree, head)
    tree.landed = True
    tree.loading_check()                                           # the ack clears ongoing_load_back
    assert FP.loading_match(tree, head) is False


def test_landing_clears_the_defer_and_the_producer_is_safe_after_ack():
    """After the ack the node is resident: no defer, and a batch that loads nothing may read it (the copy
    landed). The producer's finish_event is recorded, so waiting on it is harmless."""
    node = _Node(77)
    tree, head = _Tree(producer=2), _Head("h1", node)
    s = _start(tree, head)
    assert FP.loading_match(tree, head) is True
    tree.landed = True
    assert FP.step(s, now=1000.0 + 2.5) == FP.READY                # the ack lands
    assert not tree.ongoing_load_back
    assert FP.loading_match(tree, head) is False


# ---------------------------------------------------------------------------
# (c) timeout / error path: the producer is still handed off (the load may still be in flight)
# ---------------------------------------------------------------------------
def test_timeout_hands_the_head_back_but_the_producer_still_guarded_the_load(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PRELOAD_MAX_S", "1")
    node = _Node(77)
    tree, head = _Tree(producer=2), _Head("h1", node)
    s = _start(tree, head)
    assert getattr(tree, WP.ATTR, None) == 2                       # producer stored at start
    # the load has NOT landed; the preload times out and hands the head back to the pass
    assert FP.step(s, now=1000.0 + 5.0) == FP.READY
    assert b_state(s, head.rid) == "timeout"                       # the flight timed out (load not landed)
    # the load is still in flight: a pass matching the node is still deferred (no unfilled read)
    assert tree.ongoing_load_back
    assert FP.loading_match(tree, head) is True


def test_error_path_does_not_leave_a_stale_defer(monkeypatch):
    """An error in the step ends in the old path; the producer handoff and the defer never raise."""
    node = _Node(77)
    tree, head = _Tree(), _Head("h1", node)
    s = _start(tree, head)
    # a tree whose loading_match inputs are unreadable must not raise (returns False -> the pass decides)
    bad = SimpleNamespace(ongoing_load_back={77: object()}, root_node=None)
    setattr(bad, FP._SOLO_ATTR, True)
    assert isinstance(FP.loading_match(bad, head), bool)           # never raises on an exotic tree


def b_state(s, rid):
    return FP.books(s)["state"].get(rid)


# ---------------------------------------------------------------------------
# B3: the preload looks at the HEAD, not the parked victims order_waiting puts first
# ---------------------------------------------------------------------------
def test_b3_preload_skips_parked_victims_to_the_head():
    from flliper.srt.pdflip import d_seats as DS
    tree = _Tree()
    head = _Head("head", _Node(77))
    victim = _Head("victim", _Node(88))
    DS.mark_parked(victim, DS.SITE_PRESSURE, now=0.0)
    setattr(victim, DS.DISPLACED_FOR_ATTR, "head")                # displaced FOR the waiting head
    s = _sched(tree, head)
    s.waiting_queue = [victim, head]                              # order_waiting: parked victim first
    assert FP.step(s, now=1000.0) == FP.PENDING
    assert tree.calls[0][:2] == ("load_back", 77)                 # the HEAD's node, not the victim's (88)
    assert head.formhp_preloaded is True
    assert not getattr(victim, "formhp_preloaded", False)


def test_b3_all_waiters_parked_no_head_to_load():
    from flliper.srt.pdflip import d_seats as DS
    tree = _Tree()
    v1, v2 = _Head("v1", _Node(77)), _Head("v2", _Node(88))
    DS.mark_parked(v1, DS.SITE_PRESSURE, now=0.0)
    DS.mark_parked(v2, DS.SITE_PRESSURE, now=0.0)
    setattr(v1, DS.DISPLACED_FOR_ATTR, "chunk")                   # both held for the head that is still prefilling
    setattr(v2, DS.DISPLACED_FOR_ATTR, "chunk")
    s = _sched(tree, v1)
    s.chunked_req = SimpleNamespace(rid="chunk")                  # B2: the head left waiting after its first chunk
    s.waiting_queue = [v1, v2]
    assert FP.step(s, now=1000.0) is None                         # no admissible head: nothing to load
    assert not tree.calls


def test_b3_a_parked_request_without_a_hold_is_an_ordinary_waiter():
    """A pressure-parked request with NO DISPLACED_FOR (older-live rule / hold ended) is a normal waiter: it is the
    head and its prefix is loaded -- the old 'skip every parked one' left it unloaded and stalled the decode."""
    from flliper.srt.pdflip import d_seats as DS
    tree = _Tree()
    free_parked = _Head("fp", _Node(55))
    DS.mark_parked(free_parked, DS.SITE_PRESSURE, now=0.0)
    s = _sched(tree, free_parked)
    assert FP.step(s, now=1000.0) == FP.PENDING
    assert tree.calls[0][:2] == ("load_back", 55)


def test_b3_hold_for_a_head_that_is_gone_does_not_skip():
    from flliper.srt.pdflip import d_seats as DS
    tree = _Tree()
    v = _Head("v", _Node(66))
    DS.mark_parked(v, DS.SITE_PRESSURE, now=0.0)
    setattr(v, DS.DISPLACED_FOR_ATTR, "gone")                     # neither waiting nor prefilling: the hold has ended
    s = _sched(tree, v)
    assert FP.step(s, now=1000.0) == FP.PENDING
    assert tree.calls[0][:2] == ("load_back", 66)


def test_b3_a_victim_held_for_itself_is_not_skipped():
    from flliper.srt.pdflip import d_seats as DS
    tree = _Tree()
    v = _Head("v", _Node(66))
    DS.mark_parked(v, DS.SITE_PRESSURE, now=0.0)
    setattr(v, DS.DISPLACED_FOR_ATTR, "v")                        # admission_gate: held_for == own rid is no hold
    s = _sched(tree, v)
    assert FP.step(s, now=1000.0) == FP.PENDING


def test_b3_forget_clears_the_heads_stale_state_and_wait():
    tree, head = _Tree(), _Head("h1", _Node(77))
    s = _sched(tree, head)
    b = FP.books(s)
    b["state"]["h1"] = "no_fit"                                   # a stale verdict
    b["wait"] = {"rid": "h1", "t0": 0.0, "need": 100}             # a stale space-wait
    FP.forget(s, "h1")
    assert "h1" not in b["state"]
    assert b.get("wait") is None


# ---------------------------------------------------------------------------
# A2: the landed node stays locked until the head is admitted (the keeper cannot evict it)
# ---------------------------------------------------------------------------
def test_a2_landed_node_stays_locked_until_the_head_leaves():
    tree, head = _Tree(producer=2), _Head("h1", _Node(77))
    s = _start(tree, head)
    tree.landed = True
    assert FP.step(s, now=1002.5) == FP.READY                     # the ack lands
    b = FP.books(s)
    assert b.get("held_lock") is not None
    assert tree.locks.get(77, 0) == 1                             # locked: the keeper cannot evict the prefix
    s.waiting_queue = []                                          # the head is admitted (leaves the queue)
    FP.step(s, now=1003.0)
    assert b.get("held_lock") is None
    assert tree.locks.get(77, 0) == 0                             # released


def test_a2_forget_releases_the_held_lock():
    tree, head = _Tree(producer=2), _Head("h1", _Node(77))
    s = _start(tree, head)
    tree.landed = True
    FP.step(s, now=1002.5)
    assert tree.locks.get(77, 0) == 1
    FP.forget(s, "h1")                                            # displaced for / admitted
    assert tree.locks.get(77, 0) == 0
    assert FP.books(s).get("held_lock") is None


def test_a2_abort_event_releases_the_lock_at_once():
    """A2 (the abort is an EVENT): the lock for the aborted head goes at the abort, not at the next held round."""
    tree, head = _Tree(producer=2), _Head("h1", _Node(77))
    s = _start(tree, head)
    tree.landed = True
    FP.step(s, now=1002.5)
    assert tree.locks.get(77, 0) == 1
    FP.abort(s, "other", False)                                   # another rid: untouched
    assert tree.locks.get(77, 0) == 1
    FP.abort(s, "h", False)                                       # prefix semantics of the abort (rid startswith)
    assert tree.locks.get(77, 0) == 0
    assert FP.books(s).get("held_lock") is None


def test_a2_abort_all_releases():
    tree, head = _Tree(producer=2), _Head("h1", _Node(77))
    s = _start(tree, head)
    tree.landed = True
    FP.step(s, now=1002.5)
    FP.abort(s, None, True)
    assert tree.locks.get(77, 0) == 0


def test_a2_no_lock_for_a_head_that_left_before_the_ack():
    tree, head = _Tree(producer=2), _Head("h1", _Node(77))
    s = _start(tree, head)
    s.waiting_queue = [_Head("h2", _Node(99))]                    # h1 was aborted / admitted meanwhile; step polls its flight
    FP.books(s)["state"]["h2"] = "no_hit"                         # (h2 is judged: its _judge would drop a stale lock itself)
    tree.landed = True
    FP.step(s, now=1002.5)
    assert getattr(tree, "locks", {}).get(77, 0) == 0
    assert FP.books(s).get("held_lock") is None


@pytest.mark.parametrize("landed_first", (True, False))
def test_a2_no_lock_for_a_head_whose_picture_waits_for_room(landed_first):
    """It stays in the queue, for minutes perhaps, and is not read next (formhp_scheduler_hooks.reads_next): its prefix is not kept on the card meanwhile, whether it stood there already or lands now. Whoever stands behind it is the head."""
    tree, head = _Tree(producer=2), _Head("picture", _Node(77))
    s = _start(tree, head)
    tree.landed = landed_first
    if landed_first:
        assert FP.step(s, now=1002.5) == FP.READY and tree.locks[77] == 1
    s._formhp_vision_air_wait = {"picture": {}}
    assert FP.step(s, now=1003.0) is None                         # nobody else waits: there is no head
    assert getattr(tree, "locks", {}).get(77, 0) == 0
    s.waiting_queue.append(_Head("text", _Node(99)))
    b, tree.landed = FP.books(s), True
    if not landed_first:
        b["state"]["text"] = "no_hit"                             # (judged already: judging it would drop a lock of the picture's)
    FP.step(s, now=1003.5)
    assert getattr(tree, "locks", {}).get(77, 0) == 0 and b.get("held_lock") is None and b["state"]["picture"] == "landed"
    assert not landed_first or b["flight"]["rid"] == "text"


def test_a3_nobody_waits_for_a_free_row_for_a_head_whose_picture_waits_for_room():
    """The preload had asked for the rows its prefix needs. The ask ends when the picture begins to wait, and it is judged anew when it is read next: not by the clock of the first time, which has run out by then."""
    free = [0]
    tree, head = _Tree(), _Head("picture", _Node(77))
    tree.token_to_kv_pool_allocator = SimpleNamespace(available_size=lambda: free[0])
    s = _sched(tree, head)
    b = FP.books(s)
    b["wait"] = {"rid": "picture", "t0": 1000.0, "need": 5000, "free0": 0}
    s._formhp_vision_air_wait = {"picture": {}}
    assert FP.step(s, now=1010.0) is None and b["wait"] is None
    s._formhp_vision_air_wait, free[0] = {}, 1_000_000
    assert FP.step(s, now=1100.0) == FP.PENDING and b["flight"]["rid"] == "picture"


def test_a2_scheduler_wiring_admission_and_abort():
    import inspect
    from flliper.srt.managers import scheduler as SC
    loop = inspect.getsource(SC.Scheduler._get_new_batch_prefill_raw)
    i = loop.index("if added:")
    assert "_formhp_preload.forget(self, req.rid)" in loop[i:i + 900]      # at the admission (head in can_run_list)
    ab = inspect.getsource(SC.Scheduler._abort_request_now)
    assert "_formhp_preload.abort(self, recv_req.rid, bool(recv_req.abort_all))" in ab


# ---------------------------------------------------------------------------
# A3: the keeper cannot make room -> hand the head back to the pass NOW (not a 30 s queue block)
# ---------------------------------------------------------------------------
def test_a3_keeper_short_hands_the_head_back_immediately():
    from flliper.srt import formhp_kvfree as KF
    tree = _Tree(avail=1000, evictable=100000)                    # free short, but evictable covers the head
    head = _Head("h1", _Node(77), host_hit=50000)
    s = _sched(tree, head)
    assert FP.step(s, now=1000.0) == FP.PENDING                   # space_wait: the keeper is told to make room
    assert FP.books(s).get("wait") is not None
    KF.books(s).update(last="short", last_t=1000.05, last_target=58192)   # the keeper cannot evict (the backup wall)
    assert FP.step(s, now=1000.1) == FP.READY                     # hands back at once, NOT a 30 s block
    b = FP.books(s)
    assert b["state"]["h1"] == "no_space"
    assert b.get("wait") is None
    assert b["n"]["keeper_short"] == 1


def test_a3_keeper_making_progress_keeps_waiting():
    from flliper.srt import formhp_kvfree as KF
    tree = _Tree(avail=1000, evictable=100000)
    head = _Head("h1", _Node(77), host_hit=50000)
    s = _sched(tree, head)
    assert FP.step(s, now=1000.0) == FP.PENDING
    KF.books(s)["last"] = "walk"                                  # the keeper IS making room
    assert FP.step(s, now=1000.1) == FP.PENDING                   # keep waiting (not handed back)


def test_a3_stale_or_small_target_verdict_is_ignored():
    """A3 (review): a 'short' made BEFORE the wait began, or for a target smaller than the head's need, says nothing."""
    from flliper.srt import formhp_kvfree as KF
    tree = _Tree(avail=1000, evictable=100000)
    head = _Head("h1", _Node(77), host_hit=50000)
    s = _sched(tree, head)
    assert FP.step(s, now=1000.0) == FP.PENDING
    KF.books(s).update(last="short", last_t=999.0, last_target=58192)      # older than t0
    assert FP.step(s, now=1000.1) == FP.PENDING
    KF.books(s).update(last="short", last_t=1000.05, last_target=9000)     # fresh, but a smaller target
    assert FP.step(s, now=1000.2) == FP.PENDING
    KF.books(s).update(last="short", last_t=1000.25, last_target=58192)    # fresh and covering
    assert FP.step(s, now=1000.3) == FP.READY


def test_a3_no_space_is_judged_again_when_the_free_rows_rise():
    from flliper.srt import formhp_kvfree as KF
    tree = _Tree(avail=1000, evictable=100000)
    head = _Head("h1", _Node(77), host_hit=50000)
    s = _sched(tree, head)
    assert FP.step(s, now=1000.0) == FP.PENDING
    KF.books(s).update(last="short", last_t=1000.05, last_target=58192)
    assert FP.step(s, now=1000.1) == FP.READY                     # handed back: no_space
    assert FP.step(s, now=1000.2) == FP.READY                     # still short: stays
    tree.token_to_kv_pool_allocator.available_size = lambda: 200000   # a leave / the keeper freed the room
    assert FP.step(s, now=1000.3) == FP.PENDING                   # judged again -> the load starts
    assert [c for c in tree.calls if c[0] == "load_back"]


def test_a3_keeper_records_when_its_verdict_fell():
    from flliper.srt import formhp_kvfree as KF
    tree = SimpleNamespace(token_to_kv_pool_allocator=SimpleNamespace(available_size=lambda: 10**7))
    s = SimpleNamespace(_formhp_solo=True, tree_cache=tree, server_args=SimpleNamespace(chunked_prefill_size=1600))
    assert KF.step(s, now=777.0) == "ok"
    kb = KF.books(s)
    assert kb["last_t"] == 777.0 and kb["last_target"] > 0
    tree2 = SimpleNamespace(token_to_kv_pool_allocator=SimpleNamespace(available_size=lambda: 10),
                            evictable_size=lambda: 0)             # short on room, nothing evictable -> "short"
    s2 = SimpleNamespace(_formhp_solo=True, tree_cache=tree2, server_args=SimpleNamespace(chunked_prefill_size=1600))
    assert KF.step(s2, now=888.0) == "short"
    assert KF.books(s2)["last_t"] == 888.0 and KF.books(s2)["last"] == "short"


# ---------------------------------------------------------------------------
# A4: the preload never evicts -- a mamba-only load carries a capped quota, never quota=None
# ---------------------------------------------------------------------------
def test_a4_mamba_only_load_passes_a_capped_quota_not_none():
    tree = _Tree(avail=1000000)
    head = _Head("h1", _Node(77, evicted=True), host_hit=0, mamba_hit=1)
    s = _sched(tree, head)
    assert FP.step(s, now=1000.0) == FP.PENDING
    lb = [c for c in tree.calls if c[0] == "load_back"][0]
    assert lb[2] is not None                                      # the quota=None branch is gone
    assert lb[2] == 1000000 - 8192                                # capped (no uncapped eviction)


def test_a4_hard_check_no_fit_when_kv_exceeds_free():
    tree = _Tree(avail=100, evictable=0)                          # nothing evictable, free far below the head
    head = _Head("h1", _Node(77), host_hit=50000)
    s = _sched(tree, head)
    assert FP.step(s, now=1000.0) == FP.READY                     # no_fit (the pass decides), never an eviction
    assert FP.books(s)["state"]["h1"] == "no_fit"
    assert not [c for c in tree.calls if c[0] == "load_back"]


# ---------------------------------------------------------------------------
# A5: the landed branch arms the landing bell when the head is house-held (no 1-round RUNs)
# ---------------------------------------------------------------------------
def test_a5_landed_branch_checks_haus_held():
    import inspect
    from flliper.srt.speculative import formhp_round_run_sched as RRS
    src = inspect.getsource(RRS.loop_step)
    i = src.index("if st.preload_wait and ev is None:")
    blk = src[i:i + 700]
    assert "_haus_held()" in blk                                  # the landed branch checks the house hold
    assert "_land_arm(st, sched, drv, wq, vh=True)" in blk        # arms the bell instead of a 1-round ask


# ---------------------------------------------------------------------------
# P1-D: loading_match only the preload's OWN load; producer restored on retreat
# ---------------------------------------------------------------------------
def test_p1d_loading_match_only_the_preloads_own_load():
    tree, head = _Tree(), _Head("h1", _Node(77))
    s = _start(tree, head)                                        # preload loads node 77
    tree.ongoing_load_back[99] = object()                         # the PASS's own load-back of another node
    other = _Head("h2", _Node(99))
    other.init_next_round_input(tree, cow_mamba=False)
    assert FP.loading_match(tree, other) is False                 # 99 is not the preload's -> no defer
    assert FP.loading_match(tree, head) is True                   # 77 is the preload's


def test_p1d_loading_match_cleared_on_ack():
    tree, head = _Tree(), _Head("h1", _Node(77))
    s = _start(tree, head)
    assert FP.loading_match(tree, head) is True
    tree.landed = True
    FP.step(s, now=1002.5)                                        # the ack forgets the load node
    assert FP.loading_match(tree, head) is False


def test_p1d_restore_producer_after_retreat():
    tree, head = _Tree(producer=2), _Head("h1", _Node(77))
    s = _start(tree, head)
    assert getattr(tree, WP.ATTR) == 2
    assert WP.consumer_index(tree, -1) == 2                       # the batch consumes it...
    assert getattr(tree, WP.ATTR, None) is None                   # ...and it is gone (the retreat case)
    FP.restore_producer(s)                                        # P1-D: the retreat restores it
    assert getattr(tree, WP.ATTR) == 2
    assert WP.consumer_index(tree, -1) == 2                       # the next pass waits on the load again


def test_p1d_restore_producer_noop_when_not_loading():
    tree, head = _Tree(producer=2), _Head("h1", _Node(77))
    s = _sched(tree, head)                                        # no load started
    FP.restore_producer(s)
    assert getattr(tree, WP.ATTR, None) is None


# ---------------------------------------------------------------------------
# P1-C: the next RUN polls the head's load from round 1; a load deferral is not a refusal
# ---------------------------------------------------------------------------
def test_p1c_head_loading_true_only_for_the_heads_flight():
    tree, head = _Tree(), _Head("h1", _Node(77))
    s = _start(tree, head)
    assert FP.head_loading(s) is True                             # the flight belongs to the head
    s.waiting_queue = [_Head("other", _Node(88))]                 # a different head
    assert FP.head_loading(s) is False


def test_p1c_step_pending_when_head_match_on_loading_node():
    """A second head shares the loading node: step holds it (PENDING) and polls the ack, no second load."""
    tree = _Tree()
    head_a = _Head("hA", _Node(77))
    s = _start(tree, head_a)                                      # loads node 77 for hA
    head_b = _Head("hB", _Node(77))                               # same node (shared prefix)
    s.waiting_queue = [head_b]
    assert FP.step(s, now=1000.1) == FP.PENDING                   # held for the shared loading node
    assert len([c for c in tree.calls if c[0] == "load_back"]) == 1   # no second load started


def test_p1c_load_deferral_is_not_a_refused_pass():
    import inspect
    from flliper.srt.speculative import formhp_round_run_sched as RRS
    src = inspect.getsource(RRS._pass_changed_nothing)
    assert "head_loading(sched)" in src                           # a loading head -> the pass changed (not refused)
    tsrc = inspect.getsource(RRS.try_start)
    i = tsrc.index("_pl_head.head_loading(sched)")                 # RUN start derives preload_wait from the head's load
    blk = tsrc[i:i + 900]
    assert "st.preload_wait = _pw" in blk
    assert "_seat_free_at(sched, st, _comp_batch(sched, st)" in blk   # (b): only with a free seat; full seats -> no hold


def test_p1c_no_flight_but_loading_node_holds_then_ack_frees():
    """No flight tracked (books reset) but the head's node is still loading: PENDING; after the ack READY."""
    tree = _Tree()
    head = _Head("h1", _Node(55))
    s = _start(tree, head)
    s.__dict__["_fp_books"]["flight"] = None                       # the flight record is gone, the load is not
    s.__dict__["_fp_books"]["state"]["h1"] = "landed"              # (judged earlier; the node is still loading)
    assert FP.step(s, now=1000.2) == FP.PENDING
    tree.landed = True                                             # the ack arrives
    assert FP.step(s, now=1000.3) == FP.READY


def test_p1c_timed_out_load_is_not_held_again():
    tree = _Tree()
    head = _Head("h1", _Node(55))
    s = _start(tree, head)
    assert FP.step(s, now=1000.0 + 31.0) == FP.READY               # timeout: handed back
    assert FP.step(s, now=1000.0 + 32.0) == FP.READY               # and NOT held again by the still-loading node


if __name__ == "__main__":
    import unittest

    unittest.main()