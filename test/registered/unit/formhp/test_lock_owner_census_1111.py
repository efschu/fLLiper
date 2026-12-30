"""formhp-lockcensus-1111 -- LOCK-OWNER-CENSUS (python/flliper/srt/mem_cache/lock_owner_census.py).

A fake tree (nodes with component_data/lock_ref/parent/children/value, fake scheduler) names every owner class once;
the checks: the sums per class, unattributed holding the rest WITH named samples, the multi counter for a node with
two holders, aux-only locks counted separately, the 30 s throttle (two calls inside the window = one line), the named
error line on a broken tree (no exception to the caller), the empty queue + empty tree skip, the solo-host condition
and the switch off -> no line at all."""
import logging
from pathlib import Path

import pytest

from flliper.srt.mem_cache import lock_owner_census as LC
from flliper.srt.speculative import formhp_round_run_sched as RS


# -- the fake tree ---------------------------------------------------------------------------------------------
class CD:
    def __init__(self, value=None, lock_ref=0):
        self.value = value
        self.lock_ref = lock_ref


class Node:
    counter = 0

    def __init__(self, parent=None, tok=0, lock=0, aux=0):
        Node.counter += 1
        self.id = Node.counter
        self.parent = parent
        self.children = {}
        self.component_data = [CD(list(range(tok)), lock), CD(None, aux)]
        if parent is not None:
            parent.children[self.id] = self


class Slot:
    def __init__(self, last_node):
        self.last_node = last_node
        self.is_holding_kv = True


class Session:
    def __init__(self, slots):
        self.slots = slots


class Tree:
    def __init__(self):
        # the real root carries a lock_ref on every component (unified_radix_cache.py ~2704) and an empty FULL value
        self.root_node = Node(tok=0, lock=1)
        self.ongoing_write_through = {}
        self.ongoing_load_back = {}
        self.session = None
        self.evict = 33
        self.prot = 5

    def _collect_all_nodes(self):
        nodes, stack = [], [self.root_node]
        while stack:
            n = stack.pop()
            nodes.append(n)
            stack.extend(n.children.values())
        return nodes

    def evictable_size(self):
        return self.evict

    def protected_size(self):
        return self.prot


class Alloc:
    def __init__(self):
        self.size = 1000

    def available_size(self):
        return 200


def _sched(tree=None):
    tree = tree if tree is not None else Tree()
    return type("Sched", (), {})()


def _make_sched():
    """root / a1-a2 (running req) / b (chunked req, ALSO in running_batch) / c (waiting head) /
    d (preload held_lock) / e (write-through) / f (load-back) / g (parked waiter) / h (session slot) /
    i (aux-only lock) / j (locked, nobody) -- tokens 10+20, 5, 7, 6, 8, 4, 3, 2, 9 (unlocked aux), 6."""
    tree = Tree()
    root = tree.root_node
    a1 = Node(root, tok=10, lock=1)
    a2 = Node(a1, tok=20, lock=1)
    b = Node(root, tok=5, lock=1)
    c = Node(root, tok=7, lock=1)
    d = Node(root, tok=6, lock=1)
    e = Node(root, tok=8, lock=1)
    f = Node(root, tok=4, lock=1)
    g = Node(root, tok=3, lock=1)
    h = Node(root, tok=2, lock=1)
    i = Node(root, tok=9, lock=0, aux=1)
    j = Node(root, tok=6, lock=1)
    tree.ongoing_write_through[e.id] = (e, None, [e])
    tree.ongoing_load_back[f.id] = (f, None, None)
    tree.session = Session({"s1": Slot(h)})

    req_run = type("R", (), {})()
    req_run.rid = "run"
    req_run.last_node = a2
    req_run.best_match_node = None
    req_chunk = type("R", (), {})()
    req_chunk.rid = "chk"
    req_chunk.last_node = b
    req_chunk.best_match_node = None
    req_wait = type("R", (), {})()
    req_wait.rid = "wait"
    req_wait.last_node = None              # not admitted yet -- best_match_node carries the match
    req_wait.best_match_node = c
    req_park = type("R", (), {})()
    req_park.rid = "park"
    req_park.last_node = g
    req_park.best_match_node = None
    setattr(req_park, LC.PARK_SITE_ATTR, "pressure")

    sched = _sched(tree)
    sched._formhp_solo = True
    sched.tree_cache = tree
    sched.running_batch = type("B", (), {})()
    sched.running_batch.reqs = [req_run, req_chunk]
    sched.chunked_req = req_chunk
    sched.waiting_queue = [req_wait, req_park]
    sched.token_to_kv_pool_allocator = Alloc()
    sched.__dict__["_fp_books"] = {"held_lock": {"rid": "wait", "node": d, "params": None}}
    return sched


# -- the sums per owner class ----------------------------------------------------------------------------------
def test_every_owner_class_counts_its_own_tokens():
    c = LC.census(_make_sched())
    assert c["running"] == 30 and c["running_reqs"] == 2        # a1+a2; the chunked path is NOT counted as running
    assert c["chunked"] == 5
    assert c["waiting_held"] == 7                               # best_match_node of the waiting head
    assert c["preload_held"] == 6
    assert c["write_through"] == 8 and c["wt_nodes"] == 1
    assert c["load_back"] == 4 and c["lb_nodes"] == 1
    assert c["parked"] == 3 and c["parked_reqs"] == 1
    assert c["session"] == 2
    assert c["aux_locked"] == 9                                 # base unlocked behind the aux lock -- not a locked token
    assert c["locked_total"] == 10 + 20 + 5 + 7 + 6 + 8 + 4 + 3 + 2 + 6   # aux and the root excluded
    assert c["nodes"] == 12 and c["reported_evictable"] == 33 and c["protected"] == 5   # root + 11
    assert c["pool_used"] == 1000 - 200 - 33


def test_unattributed_holds_the_rest_and_names_up_to_five_samples():
    c = LC.census(_make_sched())
    assert c["unattributed"] == 6                               # only j: locked, on no path, in no ongoing dict
    assert len(c["samples"]) == 1
    nid, lock, depth, tok, leaf = c["samples"][0].split(":")
    assert lock == "1" and depth == "1" and tok == "6" and leaf == "1"


def test_a_node_with_two_holders_counts_once_and_moves_multi():
    c = LC.census(_make_sched())
    assert c["multi"] == 1                                      # b: chunked path AND running_batch -> first class wins
    assert c["chunked"] + c["running"] == 35                    # counted once, in the first matching class


def test_a_locked_deep_leaf_sample_carries_depth_and_the_leaf_mark():
    tree = Tree()
    mid = Node(tree.root_node, tok=1, lock=1)
    leaf = Node(mid, tok=2, lock=1)
    sched = _sched(tree)
    sched._formhp_solo = True
    sched.tree_cache = tree
    sched.running_batch = type("B", (), {})()
    sched.running_batch.reqs = []
    sched.chunked_req = None
    sched.waiting_queue = []
    sched.token_to_kv_pool_allocator = Alloc()
    c = LC.census(sched)
    assert c["locked_total"] == 3 and c["unattributed"] == 3     # both belong to no holder
    assert c["samples"] == [f"{mid.id}:1:1:1:0", f"{leaf.id}:1:2:2:1"]   # id:lock:depth:tok:leaf


# -- the line, the throttle, the error path, the switch ---------------------------------------------------------
def test_the_line_is_logged_once_per_30s(caplog):
    sched = _make_sched()
    with caplog.at_level(logging.INFO):
        assert LC.log_if_due(sched, now=100.0) is not None
        assert LC.log_if_due(sched, now=110.0) is None          # inside the window: no second walk
        assert LC.log_if_due(sched, now=130.0) is not None
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("LOCK-OWNER-CENSUS")]
    assert len(lines) == 2
    assert lines[0].startswith("LOCK-OWNER-CENSUS locked_total=71 running=30/2 chunked=5 waiting_held=7 preload_held=6 ")
    assert "write_through=8/1 load_back=4/1 parked=3/1 session=2 aux_locked=9 unattributed=6 samples=[" in lines[0]
    assert "multi=1 reported_evictable=33 protected=5 pool_used=767 " in lines[0]
    assert "walk_ms=" in lines[0] and "nodes=12" in lines[0]


def test_a_broken_tree_gives_a_named_error_line_and_no_exception(caplog):
    sched = _make_sched()

    class Broken:
        root_node = sched.tree_cache.root_node

        def _collect_all_nodes(self):
            raise RuntimeError("boom")

    sched.tree_cache = Broken()
    sched.waiting_queue = ["x"]
    with caplog.at_level(logging.INFO):
        assert LC.log_if_due(sched, now=100.0) is None          # never raises to the scheduler
        assert LC.log_if_due(sched, now=105.0) is None          # error lines stay once per minute
    err = [r.getMessage() for r in caplog.records if "LOCK-OWNER-CENSUS error=" in r.getMessage()]
    assert len(err) == 1 and "error=RuntimeError: boom" in err[0]


def test_the_switch_off_logs_no_line(caplog, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_LOCK_OWNER_CENSUS", "0")
    assert not LC.enabled()
    sched = _make_sched()
    with caplog.at_level(logging.INFO):
        assert LC.log_if_due(sched, now=100.0) is None
    assert not [r for r in caplog.records if r.getMessage().startswith("LOCK-OWNER-CENSUS")]
    monkeypatch.delenv("FLLIPER_FORMHP_LOCK_OWNER_CENSUS")
    assert LC.enabled()                                         # Vorgabe AN


def test_empty_queue_and_empty_tree_or_a_non_solo_host_logs_nothing(caplog):
    sched = _make_sched()
    sched.waiting_queue = []
    sched.tree_cache = Tree()                                   # root only, no children
    with caplog.at_level(logging.INFO):
        assert LC.log_if_due(sched, now=100.0) is None
        sched._formhp_solo = False                              # tree fills back up, but this is not the Form B host
        busy = Tree()
        Node(busy.root_node, tok=4, lock=1)
        sched.tree_cache = busy
        assert LC.log_if_due(sched, now=200.0) is None
    assert not [r for r in caplog.records if r.getMessage().startswith("LOCK-OWNER-CENSUS")]


# -- the hook sites -----------------------------------------------------------------------------------------------
def test_kvfree_tick_calls_the_census_hook_and_the_full_pass_holds_its_pin(monkeypatch):
    # The refusals came at 7 of 8 seats: there only loop_step's _kvfree_tick runs every iteration (§69's full pass needs ALL seats),
    # so the census hook must stand in BOTH sites. Recorder: the tick reaches log_if_due with its scheduler. Pin: the scheduler's
    # _formhp_run_full_pass keeps the same guarded call (its block runs with every seat taken).
    calls = []
    monkeypatch.setattr(LC, "log_if_due", lambda s, now=None: calls.append(s) or None)
    sched = _make_sched()
    RS._kvfree_tick(sched)
    assert calls == [sched]
    sched_src = (Path(RS.__file__).resolve().parents[1] / "managers" / "scheduler.py").read_text(encoding="utf-8")
    i = sched_src.index("def _formhp_run_full_pass(")
    assert "_loc.log_if_due(self)" in sched_src[i:sched_src.index("def _formhp_preload_step(")]


def test_both_hook_sites_share_one_throttle_line_per_30s(caplog, monkeypatch):
    # The throttle is module-wide (the books stand on the scheduler), not per hook site: the tick and the held full pass inside ONE
    # 30 s window make ONE line together. The clock is pinned through the module's own time name; site 2 mirrors scheduler.py's
    # guarded call (pinned in the test above) -- _loc.log_if_due(sched).
    monkeypatch.setattr(LC, "time", type("T", (), {"monotonic": staticmethod(lambda: 100.0), "perf_counter": staticmethod(lambda: 0.0)})())
    sched = _make_sched()
    with caplog.at_level(logging.INFO):
        RS._kvfree_tick(sched)                    # site 1: every idle iteration inside a RUN
        LC.log_if_due(sched)                      # site 2: the held full pass's guarded call, same shape
        assert LC.log_if_due(sched) is None       # a third ask inside the window stays silent
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("LOCK-OWNER-CENSUS")]
    assert len(lines) == 1
    assert sched.__dict__["_loc_books"]["t_last"] == 100.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:warnings"]))
