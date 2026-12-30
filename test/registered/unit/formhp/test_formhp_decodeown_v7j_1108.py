"""230v7j died twice: ``end_batch_mismatch rows 1 vs 2`` then ``RuntimeError: shape mismatch: value tensor of shape [2] cannot be broadcast to indexing result of shape [1]``
in the scheduler's relay; slot_gen_mismatch climbed (4 -> 8).

ROOT CAUSE: the engine's ``sw_done`` ("round + 1 of the last switch") is reset only at a RUN's START. After the first switch of a RUN it keeps S1 + 1; the SECOND switch's ask set
``pending_switch`` and ``switch_seen()`` returned S1 at once -- the second composition was registered at the FIRST one's round (comps [(S1, rows1), (S1, rows2)]): every round between S1 and the
real S2 mapped to the wrong rows (slot_gen_mismatch), the scheduler's batch_for took the successor's batch for rounds of the previous composition, and the RUN's end met a scheduler batch (the
second composition, 1 row) against a run state that never activated it (2 rows) -> relay shape error.

Fixes: the driver remembers the engine's switch word at the ask and sees a switch only when it CHANGES; the engine clears it when it accepts a new switch; the relay follows the batch the OUTPUTS
belong to (named DEFECT on a difference), a draft input whose rows do not fit is never relayed; a consumed round whose outputs do not fit its batch is discarded (named) and the RUN ends.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_cxx_tail as ct  # noqa: E402
from flliper.srt.speculative import formhp_decodeown as fdo  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402


def _load(name, fname):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S1 = _load("_s1_ring_v7j", "test_formhp_decodeown_s1_ring_1107.py")
BLOCK = S1.BLOCK


@pytest.fixture(scope="module")
def L():
    return rl.lib()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    rr.reset_for_tests()
    fdo.reset_for_tests()
    yield


def _two_switch_run(L, grant=400, gpu_s=0.004):
    w = S1.World(L, 64, gpu_s=gpu_s)
    got = []
    drv = rr.RunDriver(w.eng, w.ring, rows=3, block=BLOCK, on_round=lambda o: got.append(o), L=L, grant=grant)
    body, keep = w.program_body([0, 1, 2])
    drv.install(0, body, keep=keep)
    drv.leave_on = True
    drv.set_stop_ids([])
    gens = {}
    for pid, ids in ((1, [0, 2]), (2, [0])):
        b, k = w.program_body(ids)
        t, gl = drv.composition(len(ids), max_len=[1 << 40] * len(ids), leave=True)
        drv.install(pid, b, keep=k + [t, gl], pre=[rl.gate_load_op(gl, L)], live=True)
        gens[pid] = t.gen
    return w, drv, got, gens


def _pump(drv, until, timeout=20.0):
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        drv.poll()
        if until():
            return
        time.sleep(0.0005)
    raise AssertionError("timeout")


def test_the_second_switch_of_a_run_is_not_seen_at_the_first_ones_round(L):
    w, drv, got, gens = _two_switch_run(L)
    try:
        assert drv.start(0, 10, grant=400)
        _pump(drv, lambda: drv.consumed.value >= 14)
        assert drv.switch(1, rows=2) is not None
        _pump(drv, lambda: drv.pending_switch is None)
        S1r = drv.comps[0][0]
        _pump(drv, lambda: drv.consumed.value >= S1r + 6)
        at = int(w.eng.next_round()) + 6
        assert drv.switch(2, rows=1, at_round=at) is not None
        assert drv.pending_switch is not None
        assert drv.switch_seen() is None, "the first switch's word was read as the second switch's report (230v7j)"
        drv.poll()
        assert drv.pending_switch is not None and len(drv.comps) == 1          # still pending: nothing registered at the stale round
        _pump(drv, lambda: drv.pending_switch is None)
        S2r = drv.comps[1][0]
        assert S2r >= at > S1r + 6
        _pump(drv, lambda: drv.consumed.value >= S2r + 6)
        drv.finish()
        assert drv.gen_mismatch == 0 and drv.gen_unknown == 0                  # every round's rows (switch bookkeeping) agree with its slot
        assert [o.rows for o in got if o.round < S1r][:1] == [3]
        assert {o.rows for o in got if S1r <= o.round < S2r} == {2} and {o.rows for o in got if o.round >= S2r} == {1}
        assert {o.gen for o in got if S1r <= o.round < S2r} == {gens[1]}
    finally:
        w.close()


def test_the_driver_sees_a_switch_only_when_the_engine_word_changed():
    drv = rr.RunDriver.__new__(rr.RunDriver)
    done = {"v": 0}
    drv.engine = types.SimpleNamespace(switch_done=lambda: done["v"], next_round=lambda: 50, switch=lambda pid, r, order=False: 0)
    drv.running = object()
    drv.pending_switch = None
    drv.comps = []
    done["v"] = 21                                   # the first switch happened at round 20 and is long registered
    assert drv.switch(2, rows=1, at_round=60) == 60
    assert drv.switch_seen() is None                 # the stale word (21) is NOT this switch's report
    done["v"] = 0
    assert drv.switch_seen() is None
    done["v"] = 61
    assert drv.switch_seen() == 60


def _ndi(rows, relay_batch=None):
    d = types.SimpleNamespace(new_seq_lens=torch.zeros(rows, dtype=torch.int64))
    if relay_batch is not None:
        d.formhp_relay_batch = relay_batch
    return d


class _Req:
    def __init__(self):
        self.done, self.why = False, None
        self.rid = f"r{id(self) % 100000}"

    def finished(self):
        return self.done

    def set_finish_with_abort(self, why):
        self.why = why

    def update_finish_state(self):
        if self.why is not None:
            self.done = True


class _B:
    def __init__(self, rows):
        self.reqs = [_Req() for _ in range(rows)]
        self.req_pool_indices = torch.arange(rows)
        self.spec_info = None

    def filter_batch(self):
        self.reqs = [r for r in self.reqs if not r.done]


def _batch(rows):
    return _B(rows)


class _Sched:
    """The few scheduler members the abort path touches: a draft worker, the tree cache, the output streamer."""

    def __init__(self):
        self.streamed, self.released, self.draft_told = [], [], []
        self.tree_cache = object()
        self.draft_worker = types.SimpleNamespace(note_request_finished=lambda rid, natural_stop: self.draft_told.append(rid))
        self.model_worker = types.SimpleNamespace()
        self.output_streamer = types.SimpleNamespace(stream_output=lambda reqs, lp: self.streamed.append(list(reqs)))
        self.running_batch = None
        self._relay_forward_payload = lambda fi, res: None


@pytest.fixture
def abort_env(monkeypatch):
    released = []
    import flliper.srt.mem_cache.common as mc

    monkeypatch.setattr(mc, "release_kv_cache", lambda req, tc, is_insert=True: released.append((req, is_insert)))
    return released


def test_the_relay_follows_the_batch_of_the_outputs_and_names_the_difference(caplog):
    relayed = []
    sched = types.SimpleNamespace(_relay_forward_payload=lambda fi, res: relayed.append(int(fi.shape[0])), running_batch=None)
    mine, own = _batch(1), _batch(2)
    ndi = _ndi(2, relay_batch=own)
    caplog.set_level("ERROR")
    got = rs._relay_end(sched, mine, ndi)              # 230v7j: the scheduler's batch had 1 row, the outputs' 2
    assert got is own and relayed == [2] and own.spec_info is ndi and mine.spec_info is None
    assert any("DEFECT relay_batch_mismatch" in r.getMessage() for r in caplog.records)


def test_a_draft_input_whose_rows_do_not_fit_is_not_relayed_the_requests_are_finished_in_the_same_step_and_the_batch_is_emptied(caplog, abort_env):
    relayed = []
    sched = _Sched()
    sched._relay_forward_payload = lambda fi, res: relayed.append(1)
    b = _batch(2)
    reqs = list(b.reqs)
    caplog.set_level("ERROR")
    got = rs._relay_end(sched, b, _ndi(5))             # review A1/A1': no RuntimeError (it killed the server), no half-aborted batch left behind
    assert got is b and relayed == []
    assert all(r.done and "relay_rows" in r.why for r in reqs)                           # finished in THIS step (finished_reason), not at some later round
    assert b.reqs == [] and b.spec_info is None                                           # the batch is EMPTY: a later prefill merge / decode meets no rows without spec_info
    assert [x[1] for x in abort_env] == [False, False] and len(abort_env) == 2             # KV released without a radix insert
    assert sched.draft_told and len(sched.streamed) == 1 and len(sched.streamed[0]) == 2   # the draft worker is told, the output is streamed
    assert any("DEFECT relay_rows" in r.getMessage() for r in caplog.records)


def test_a_round_whose_outputs_do_not_fit_its_batch_aborts_the_requests_and_drops_every_round_still_in_flight(caplog, abort_env):
    asked = []
    st = rs.SchedRun.__new__(rs.SchedRun)
    st.driver = types.SimpleNamespace(request=lambda ev, *a: asked.append(ev))
    st.comps, st.plan, st.n_comps_seen = [], None, 0
    st.batch = _batch(1)
    st._t_last_consume = None
    st.worker = types.SimpleNamespace(cxxrun_result=lambda *a: (_ for _ in ()).throw(AssertionError("must not be processed")))
    caplog.set_level("ERROR")
    sched = _Sched()
    rs.SchedRun._consume(st, sched, types.SimpleNamespace(round=7, rows=2, gen=5))
    assert asked == ["finish"] and any("DEFECT round_batch_mismatch" in r.getMessage() for r in caplog.records)
    assert st.batch.reqs[0].done and "round_batch_mismatch" in st.batch.reqs[0].why           # review A2: aborted by name, not merely skipped
    rs.SchedRun._consume(st, sched, types.SimpleNamespace(round=8, rows=1, gen=5))   # a LATER round that would fit is dropped too (in flight after the finish)
    assert asked == ["finish"] and fdo.snapshot()["counts"].get("round_dropped_after_void") == 1


def test_a_switch_logs_one_line_with_the_switch_point_the_asked_round_the_rows_and_the_lag(caplog):
    drv = types.SimpleNamespace(comps=[(40, 1)], consumed=types.SimpleNamespace(value=44), engine=types.SimpleNamespace(next_round=lambda: 48), retire=lambda i: None)
    old, new = _batch(2), _batch(1)
    st = rs.SchedRun.__new__(rs.SchedRun)
    st.rel, st.dead, st.batch, st.comps, st.n_comps_seen, st.leaves, st.joins, st.plan_join = None, {}, old, [(0, old)], 0, 0, 0, None
    st.plan = types.SimpleNamespace(batch=new, at_round=38, left=[old.reqs[0]], joined=[], adopt=True)
    caplog.set_level("INFO")
    assert rs._take_switch(st, drv)
    line = [r.getMessage() for r in caplog.records if " SWITCH n=1 " in r.getMessage()]
    assert line and "at_round=38" in line[0] and "taken_at=40" in line[0] and "lag_rounds=2" in line[0] and "rows 2->1" in line[0]


# -- the reviewer's three probes (rv-v7j): N switches in one RUN, leave+join, a refused switch between two ------------------------------------------------------------------------
def _world(L, first, comps, grant=600, gpu_s=0.003):
    w = S1.World(L, 64, gpu_s=gpu_s)
    got = []
    drv = rr.RunDriver(w.eng, w.ring, rows=len(first), block=BLOCK, on_round=lambda o: got.append(o), L=L, grant=grant)
    body, keep = w.program_body(first)
    drv.install(0, body, keep=keep)
    drv.leave_on = True
    drv.set_stop_ids([])
    gens = {}
    for pid, ids in comps:
        b, k = w.program_body(ids)
        t, gl = drv.composition(len(ids), max_len=[1 << 40] * len(ids), leave=True)
        drv.install(pid, b, keep=k + [t, gl], pre=[rl.gate_load_op(gl, L)], live=True)
        gens[pid] = (t.gen, len(ids))
    return w, drv, got, gens


def _chain(drv, w, seq):
    firsts = []
    for pid, rows in seq:
        if firsts:
            _pump(drv, lambda: drv.consumed.value >= firsts[-1] + 4)
        at = int(w.eng.next_round()) + 3
        assert drv.switch(pid, rows=rows, at_round=at) is not None
        assert drv.switch_seen() is None
        _pump(drv, lambda: drv.pending_switch is None)
        S = drv.comps[-1][0]
        assert S >= at, (S, at, drv.comps)
        firsts.append(S)
    return firsts


def _check(drv, got, firsts, rows_seq):
    assert drv.gen_mismatch == 0 and drv.gen_unknown == 0
    bounds = firsts + [1 << 62]
    for i, rows in enumerate(rows_seq):
        seg = {o.rows for o in got if bounds[i] <= o.round < bounds[i + 1]}
        assert seg == {rows}, (i, seg, rows, firsts)


def test_three_switches_in_one_run_4_3_2_1(L):
    w, drv, got, gens = _world(L, [0, 1, 2, 3], [(1, [0, 1, 3]), (2, [0, 3]), (3, [3])])
    try:
        assert drv.start(0, 10, grant=600)
        _pump(drv, lambda: drv.consumed.value >= 12)
        firsts = _chain(drv, w, [(1, 3), (2, 2), (3, 1)])
        assert firsts[0] < firsts[1] < firsts[2]
        _pump(drv, lambda: drv.consumed.value >= firsts[-1] + 5)
        drv.finish()
        _check(drv, got, firsts, [3, 2, 1])
    finally:
        w.close()


def test_leave_then_join_3_2_3(L):
    w, drv, got, gens = _world(L, [0, 1, 2], [(1, [0, 2]), (2, [0, 1, 2])])
    try:
        assert drv.start(0, 10, grant=600)
        _pump(drv, lambda: drv.consumed.value >= 12)
        firsts = _chain(drv, w, [(1, 2), (2, 3)])
        _pump(drv, lambda: drv.consumed.value >= firsts[-1] + 5)
        drv.finish()
        _check(drv, got, firsts, [2, 3])
    finally:
        w.close()


def test_a_refused_switch_between_two_does_not_shift_the_next(L):
    w, drv, got, gens = _world(L, [0, 1, 2, 3], [(1, [0, 1, 3]), (2, [0, 3])])
    try:
        assert drv.start(0, 10, grant=600)
        _pump(drv, lambda: drv.consumed.value >= 12)
        f1 = _chain(drv, w, [(1, 3)])
        _pump(drv, lambda: drv.consumed.value >= f1[-1] + 4)
        assert drv.switch(7, rows=2) is None        # program 7 not installed: the engine refuses, nothing pending
        assert drv.pending_switch is None
        f2 = _chain(drv, w, [(2, 2)])
        _pump(drv, lambda: drv.consumed.value >= f2[-1] + 5)
        drv.finish()
        _check(drv, got, f1 + f2, [3, 2])
    finally:
        w.close()


def test_a_switch_asked_right_after_the_run_start_is_kept_not_wiped_by_the_engine_thread(L):
    # residual risk of the review: the RUN command used to clear the switch word on the ENGINE thread, so a switch asked between the submit and the command's pick-up was lost
    # (switch_unseen). The word is now cleared by the submit itself. Best effort over many starts (the window is microseconds).
    for _ in range(12):
        w, drv, got, gens = _world(L, [0, 1, 2], [(1, [0, 2])], gpu_s=0.002)
        try:
            assert drv.start(0, 10, grant=600)
            ask = None
            for _k in range(20):
                ask = drv.switch(1, rows=2, at_round=int(w.eng.next_round()) + 4)
                if ask is not None:
                    break
            assert ask is not None
            _pump(drv, lambda: drv.pending_switch is None, timeout=10.0)
            drv.finish()
        finally:
            w.close()
            rr.reset_for_tests()


def test_a2_prime_the_abort_covers_every_composition_of_the_run_a_joiner_of_a_later_composition_too(caplog, abort_env):
    # case 3 -> 2 -> 3: the joiner sits only in the registered successor (plan.batch) / a later composition, not in the batch the mismatching round maps to
    asked = []
    old, mid, joined = _batch(3), _batch(2), _batch(3)
    pending = _batch(3)
    st = rs.SchedRun.__new__(rs.SchedRun)
    st.driver = types.SimpleNamespace(request=lambda ev, *a: asked.append(ev))
    st.comps, st.n_comps_seen = [(10, mid), (20, joined)], 0
    st.batch = joined
    st.plan = types.SimpleNamespace(batch=pending)
    st._t_last_consume = None
    st.worker = types.SimpleNamespace(cxxrun_result=lambda *a: (_ for _ in ()).throw(AssertionError("no")))
    st.batch_for = lambda r: old                       # the round maps to the OLD batch (3 rows) while its outputs have 2
    sched = _Sched()
    rs.SchedRun._consume(st, sched, types.SimpleNamespace(round=15, rows=2, gen=5))
    every = {id(r) for b in (old, mid, joined, pending) for r in b.reqs}
    aborted = {id(r) for b in (old, mid, joined, pending) for r in b.reqs if r.done}
    assert aborted == every and asked == ["finish"]


def test_a2_second_prime_the_void_flag_is_reset_when_a_run_starts():
    import inspect

    src = inspect.getsource(rs.try_start)
    assert src.index("st.starts += 1") < src.index('st.__dict__["_void"] = False')
