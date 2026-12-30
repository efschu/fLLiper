"""FORMHP-PRELOAD loads the beginning of the waiting request out of host RAM beside the decode. ``load_back`` enters rows and state in the tree as the card's own and locks them; the copy starts behind that. If it does not start, or
breaks off, the tree must not go on holding what has not come: the next pass would compute on it, and the lock would stay for good.

On the whole real hybrid cache of test_state_copy_waits_for_load_1229: the preload's own step, both ends of the load, the marks and the tick that drops what is marked."""

import logging
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_state_copy_waits_for_load_1229 as S  # noqa: E402
from flliper.srt import formhp_preload as FP  # noqa: E402
from flliper.srt.layers.moe import formhp_nan_purge as NP  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


@pytest.fixture
def w(monkeypatch):
    for env in ("FLLIPER_FORMHP_NAN_PURGE", "FLLIPER_FORMHP_PREFILL_DEFER", "FLLIPER_FORMHP_PRELOAD"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PRELOAD_MARGIN_TOKENS", "0")
    monkeypatch.setattr(S.watch, "WAITS", {"n": 0, "open": 0})
    NP._reset_for_tests()
    w = S.World(monkeypatch)
    w.head = w.request("head", S.BEGINNING + [50])
    w.sched = SimpleNamespace(waiting_queue=[w.head], tree_cache=w.tree, _formhp_solo=True, running_batch=None, chunked_req=None, ps=SimpleNamespace(pp_rank=0, tp_size=1, pp_size=1))
    w.sched._publish_rank_alone_evict_floor = lambda avail: setattr(w.tree, "uniform_avail_floor", int(avail))
    w.room = lambda: (int(w.alloc.available_size()), int(w.pool.mamba_allocator.available_size()))
    yield w
    NP._reset_for_tests()


def _breaks_at(w, monkeypatch, k):
    """The card's copy fails at its ``k``-th call (no memory for its buffer, a driver's error)."""
    calls, copy = [], w.card.transfer_kv_per_layer_direct_pf_lf

    def one(**kw):
        calls.append(1)
        if len(calls) > k:
            raise RuntimeError("no room for the staging buffer")
        copy(**kw)

    for mod in (S.mph, S.mha):
        monkeypatch.setattr(mod, "transfer_kv_per_layer_direct_pf_lf", one)
    return calls


def _refused(controller, queue, direction):
    getattr(controller, queue).clear()
    return False


@pytest.mark.parametrize("how", ["at the first copy", "in the middle", "refused at its start"])
def test_a_load_that_breaks_off_leaves_nothing_in_the_tree(w, monkeypatch, caplog, how):
    """MUTANT: the error is noted and the pass "loads as before": the tree answers with twelve rows of the card nobody has filled."""
    room = w.room()
    if how == "refused at its start":
        monkeypatch.setattr(S.hcc, "consume_gate", _refused)
    else:
        _breaks_at(w, monkeypatch, 0 if how == "at the first copy" else 5)
    with caplog.at_level(logging.ERROR):
        assert FP.step(w.sched) == FP.READY
    b = FP.books(w.sched)
    assert b["n"]["broken"] == 1 and b["n"]["started"] == 0 and b["flight"] is None and "the server goes on" in caplog.text
    loads = w.tree.cache_controller.load_stream
    assert w.tree.ongoing_load_back == {} and loads.done == len(loads.work) and w.tree.cache_controller.load_queue == []
    w.look_at(w.head)                                                             # at once: its pass comes before the next tick
    assert len(w.head.prefix_indices) == 0 and w.head.host_hit_length == 0 and w.tree.ready_to_load_host_cache() == -1
    NP.scheduler_tick(w.sched)
    assert not NP.pending() and w.room() == room and list(w.tree.root_node.children.values()) == []


def test_every_node_the_load_was_for_leaves_the_tree(w, monkeypatch, caplog):
    """The beginning stands on two nodes. MUTANT: only the last one goes, and the rows of the one above it stay on the card, taken and empty."""
    (node,) = w.tree.root_node.children.values()
    w.tree._split_node(node.key, node, 6)
    assert node.evicted and node.parent.evicted and node.parent is not w.tree.root_node
    room = w.room()
    _breaks_at(w, monkeypatch, 5)
    with caplog.at_level(logging.ERROR):
        assert FP.step(w.sched) == FP.READY
    assert "2 node(s) and 0 single state(s) leave the tree" in caplog.text
    NP.scheduler_tick(w.sched)
    assert w.room() == room and list(w.tree.root_node.children.values()) == []


def test_a_load_that_another_pass_left_in_the_queue_goes_with_it(w, monkeypatch, caplog):
    """A pass has loaded for a request and taken nobody in the end: its load waits in the queue and starts with the preload's. MUTANT: only the preload's own node goes, and the other request computes on rows nobody has filled."""
    others = [t + 100 for t in S.BEGINNING]
    w._put_away(others)
    room = w.room()
    w.tree.uniform_avail_floor = int(w.alloc.available_size())
    left = w.request("left", others + [50])
    w.look_at(left)
    assert S.release_admission_acquired_mamba_slot(left, w.tree, site="admission_revert") and len(w.tree.cache_controller.load_queue) == 1
    _breaks_at(w, monkeypatch, 5)
    with caplog.at_level(logging.ERROR):
        assert FP.step(w.sched) == FP.READY
    assert "2 node(s) and 0 single state(s) leave the tree" in caplog.text and w.tree.ongoing_load_back == {}
    w.look_at(left)
    assert len(left.prefix_indices) == 0 and left.host_hit_length == 0
    NP.scheduler_tick(w.sched)
    assert w.room() == room and list(w.tree.root_node.children.values()) == []


def test_where_only_the_state_was_to_come_the_rows_stay_for_whoever_stands_on_them(w, monkeypatch, caplog):
    """Its rows lie on the card and another request runs on them; the state alone had gone to host RAM. MUTANT: the node leaves the tree, and the other one's answer is ended for rows that are right."""
    other = w.request("other", S.BEGINNING + [70])
    w.a_pass(other)
    w.tree.cache_controller.load_stream.run()
    w.tree.loading_check()
    (node,) = w.tree.root_node.children.values()
    state = node.component_data[S.ComponentType.MAMBA]
    w.tree._evict_component_and_detach_lru(node, w.tree.components[S.ComponentType.MAMBA])
    assert not node.evicted and state.value is None and state.host_value is not None
    room, other.last_node = w.room(), node
    w.tree.inc_lock_ref(node)
    w.sched.running_batch = SimpleNamespace(reqs=[other], is_empty=lambda: False)
    monkeypatch.setattr(S.hcc, "consume_gate", _refused)
    with caplog.at_level(logging.ERROR):
        assert FP.step(w.sched) == FP.READY
    assert "0 node(s) and 1 single state(s) leave the tree" in caplog.text and w.tree.ongoing_load_back == {}
    assert state.value is None and state.host_value is None and state.lock_ref == 0 and state.host_lock_ref == 0
    w.look_at(w.head)
    assert len(w.head.prefix_indices) == 0 and w.head.mamba_host_hit_length == 0
    NP.scheduler_tick(w.sched)
    assert other.to_finish is None and not node.evicted and w.room() == room


@pytest.mark.parametrize("stops", [False, True])
def test_a_decode_goes_on_after_any_error_of_the_preload_but_this(stops, monkeypatch):
    """MUTANT: the handlers around the rounds take it like every other error, and the next pass computes on what the tree holds."""
    from flliper.srt.speculative import formhp_round_run_sched as R

    def raises(*a):
        raise (FP.LoadBroken if stops else ValueError)("of the preload")

    sched = SimpleNamespace(_formhp_preload_step=raises, _formhp_run_full_pass=raises, running_batch=None)
    st = SimpleNamespace(preload_wait=False, preload_holds=0, full_round=-1, rounds=0, full_errors=0, full_last=None, full_held=0, held_work_ns=0, held_work_n=0, memo=None, memo_round=-1)
    monkeypatch.setattr(R, "_wait_sig", lambda *a: "sig")
    monkeypatch.setattr(R, "_room_key", lambda *a, **k: "room")
    monkeypatch.setattr(R, "memo_cap_s", lambda st: float("inf"))

    def memo(sched, st):
        st.memo, st.full_round = {"t0": 0.0, "sig": "sig", "room": "room"}, -1
        return R._memo_round(sched, st, [1])

    for ask in (R._preload_hold, R._full_round, memo):
        if stops:
            with pytest.raises(FP.LoadBroken):
                ask(sched, st)
        else:
            assert not ask(sched, st)


def test_what_cannot_be_taken_back_stops_the_server_by_name(w, monkeypatch):
    def dead():
        raise RuntimeError("the card does not answer")

    _breaks_at(w, monkeypatch, 0)
    w.tree.cache_controller.load_stream.synchronize = dead
    with pytest.raises(FP.LoadBroken, match="no room for the staging buffer; and what has not come .* the card does not answer"):
        FP.step(w.sched)


def test_an_error_behind_the_last_copy_is_no_broken_load(w, monkeypatch, caplog):
    """The copies are on their way and their end is noted: the head waits for them as ever, and finds rows and state."""
    start = w.tree.cache_controller.start_loading

    def raises_behind():
        start()
        raise ValueError("a line of the log")

    monkeypatch.setattr(w.tree.cache_controller, "start_loading", raises_behind)
    with caplog.at_level(logging.WARNING):
        assert FP.step(w.sched) == FP.PENDING
    b = FP.books(w.sched)
    assert b["n"]["broken"] == 0 and b["flight"]["rid"] == "head" and "only what comes behind them raised" in caplog.text and not NP.pending()
    monkeypatch.setattr(w.tree.cache_controller, "start_loading", start)
    w.tree.cache_controller.load_stream.run()
    assert FP.step(w.sched) == FP.READY and b["n"]["landed"] == 1
    assert w.a_pass(w.head) == -1 and w.state(w.head) == S.RIGHT


def test_without_a_way_out_of_the_tree_the_server_stops_by_name(w, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_NAN_PURGE", "0")
    _breaks_at(w, monkeypatch, 0)
    with pytest.raises(FP.LoadBroken, match="no room for the staging buffer"):
        FP.step(w.sched)


def test_no_more_is_asked_than_whether_nodes_may_leave_the_tree(w, monkeypatch):
    """Whether a pass could be taken back does not matter: none is. MUTANT: the server stops for a switch that has nothing to do with it."""
    monkeypatch.setenv("FLLIPER_FORMHP_PREFILL_DEFER", "0")
    _breaks_at(w, monkeypatch, 0)
    assert FP.step(w.sched) == FP.READY and FP.books(w.sched)["n"]["broken"] == 1


def test_an_error_in_front_of_the_load_goes_the_old_way(w, monkeypatch):
    def nothing_entered(*a, **k):
        raise ValueError("nothing entered yet")

    monkeypatch.setattr(w.tree, "load_back", nothing_entered)
    assert FP.step(w.sched) is None
    b = FP.books(w.sched)
    assert b["n"]["errors"] == 1 and b["n"]["broken"] == 0 and not NP.pending()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
