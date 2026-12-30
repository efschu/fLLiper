"""formhp-mergeassert-1108: NF Form B 230v7m (c44d2fa27) died 08.11. in ``DFlashDraftInputV2.merge_batch``
(``assert spec_info.nxt_kv_lens_cpu is not None``, scheduler.py get_next_batch_to_run -> running_batch.merge_batch(last_batch)).

Chain (log boot_weg2_dkrnfnvfp4bbar1sw311080905_c44d2fa272_1108_090627.D.log): inside ONE RUN a first row left (switch S1 taken, a NEW batch
object b1 ran rounds), a second row left (switch S2 registered), a new request ended the RUN before S2's first round
(``FORMHP-CXXRUN switch unseen at the RUN's end (next_round 73639 ...)``). ``_end_unseen_switch`` reverted to b1 but forced ``adopt=False``,
so the scheduler's ``running_batch`` stayed the RUN's START batch b0 -- whose spec_info the offer had prepared (``nxt_kv_lens_cpu`` set) and
that the relay never replaced (the relay went to b1). The 176-token prefill that followed merged into b0 -> AssertionError.

Without GPU: a fake driver / worker drives the real ``loop_step`` end handling (``_take_switch`` x2, ``_end_unseen_switch``, adopt, ``_relay_end``),
then the real ``DFlashDraftInputV2.merge_batch`` of the next extend batch into ``sched.running_batch.spec_info``.
"""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402
from flliper.srt.speculative.draft_worker_common import make_draft_input_v2  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


class _Req:
    def __init__(self, rid, done=False):
        self.rid, self.done, self.to_finish = rid, done, None

    def finished(self):
        return self.done

    def set_finish_with_abort(self, why):
        self.to_finish = why

    def update_finish_state(self):
        if self.to_finish is not None:
            self.done = True


def _spec(rows, prepared):
    """A DFLASH draft input as the scheduler holds it: ``prepared`` = after prepare_for_decode (the offer's KV reservation), i.e. nxt_kv_lens_cpu set."""
    di = make_draft_input_v2(bonus_tokens=torch.zeros(rows, dtype=torch.int64), new_seq_lens=torch.full((rows,), 100, dtype=torch.int64))
    di.future_indices = torch.arange(rows, dtype=torch.int64)
    if prepared:
        di.nxt_kv_lens_cpu = torch.full((rows,), 108, dtype=torch.int32)
        di.nxt_kv_lens_sum = int(di.nxt_kv_lens_cpu.sum())
    return di


class _Batch:
    def __init__(self, reqs, prepared):
        self.reqs = list(reqs)
        self.req_pool_indices = torch.arange(len(self.reqs), dtype=torch.int64)
        self.spec_info = _spec(len(self.reqs), prepared)
        self.batch_is_full = False

    def filter_batch(self):
        self.reqs = [r for r in self.reqs if not r.finished()]

    def is_empty(self):
        return not self.reqs


def _batch(reqs, prepared):
    return _Batch(reqs, prepared)


class _Drv:
    def __init__(self):
        self.comps = []
        self.consumed = types.SimpleNamespace(value=0)
        self.engine = types.SimpleNamespace(next_round=lambda: int(self.consumed.value) + 1)
        self.gate = types.SimpleNamespace(len_retired=0)
        self.end_t = None
        self.fallbacks = {}
        self.retired = []
        self.end = None
        self.asked = []

    def switch(self, pid, rows, at_round=None, keep=None, order=False):
        self.asked.append((pid, rows))
        return 1

    def retire(self, i):
        self.retired.append(i)

    def step(self):
        return self.end


class _Worker:
    def __init__(self):
        self.ended_with = None
        self.next_plan = None
        self.ndi_none = False

    def cxxrun_switch(self, batch, dead, join):
        return self.next_plan

    def cxxrun_offer(self, batch):  # noqa: D401 -- only marks the worker as RUN-capable
        return "unused"

    def cxxrun_end(self, batch, end):
        # DfRun.end: the run state's composition (the last one that RAN a round) -- here b1 -- gets a fresh next draft input
        self.ended_with = batch
        if self.ndi_none:          # DfRun.end: no round ran / an engine error (it set the aborts) -> no next draft input
            if getattr(end, "error", None):
                for r in batch.reqs:
                    r.set_finish_with_abort("engine error")
            return None
        ndi = make_draft_input_v2(bonus_tokens=torch.ones(len(batch.reqs), dtype=torch.int64),
                                  new_seq_lens=torch.full((len(batch.reqs),), 104, dtype=torch.int64))
        ndi.formhp_relay_batch = batch
        return ndi


def _plan(batch, left):
    return types.SimpleNamespace(batch=batch, left=list(left), joined=[], at_round=None, adopt=True, pid=7, rows=len(batch.reqs), keep=None, order=False)


def _register(sched, st, drv, S, plan, dead_row, consumed_before):
    """The real leave path: a finished row (``st.dead``, as _consume marks it) -> _leave_step asks the worker's switch and the driver; the engine
    reports it at S (drv.comps grows) -> the next _leave_step registers it (_take_switch)."""
    drv.consumed.value = consumed_before
    st.dead = {dead_row: consumed_before}
    st.worker.next_plan = plan
    n_asked = len(drv.asked)
    rs._leave_step(sched, st, drv)
    assert len(drv.asked) == n_asked + 1 and st.plan is plan
    drv.comps.append((S, None))
    drv.consumed.value = S - 1
    rs._leave_step(sched, st, drv)
    assert st.plan is None and st.batch is plan.batch


def _world(n_switches):
    r0, r1, r2 = _Req(0), _Req(1), _Req(2)
    b0 = _batch([r0, r1, r2], prepared=True)     # the RUN's start batch: prepared by update_running_batch + the offer, never run by Python
    worker, drv = _Worker(), _Drv()
    sched = types.SimpleNamespace(running_batch=b0, last_batch="stale", waiting_queue=None, relayed=[])
    sched._relay_forward_payload = lambda fi, res: sched.relayed.append(int(fi.shape[0]))
    st = rs.SchedRun(worker)
    sched._cxxrun = st
    st.driver, st.batch = drv, b0
    st.comps, st.dead, st.plan, st.n_comps_seen, st.rel = [(10, b0)], {}, None, 0, None
    st.adopt_hist = []
    st.leave_on = True
    r0.done = True                                # first leave: row 0 finished -> successor b1 (a NEW object, spec_info prepared by the composer)
    b1 = _batch([r1, r2], prepared=True)
    _register(sched, st, drv, 20, _plan(b1, left=[r0]), dead_row=0, consumed_before=15)
    batches = {"b0": b0, "b1": b1}
    if n_switches >= 2:
        r1.done = True                            # second leave: row 1 finished (row 0 of b1) -> successor b2, reported by the engine at S=40, never consumed
        b2 = _batch([r2], prepared=True)
        _register(sched, st, drv, 40, _plan(b2, left=[r1]), dead_row=0, consumed_before=35)   # b1 ran rounds 20..34
        drv.consumed.value = 39
        batches["b2"] = b2
    st.leave_on = False                           # the end step: no further switch registration (st.plan is None anyway)
    drv.end = types.SimpleNamespace(next_round=40, status="declined", why="boundary", events={"new_request"}, why_row=-1, error=None, rounds=29)
    return sched, st, worker, batches


def _extend_spec(rows=1):
    """The draft input of the prefill that ran after the RUN end (forward_extend's output: no nxt_kv_lens_cpu)."""
    return _spec(rows, prepared=False)


def test_two_switches_last_unseen_the_running_batch_is_the_successor_that_ran_and_the_next_merge_holds():
    sched, st, worker, bs = _world(2)
    assert rs.loop_step(sched) is False                                     # the RUN ended in this step
    assert worker.ended_with is bs["b1"]                                    # the relay's composition: the last one that ran a round
    # the defect: running_batch stayed b0 (prepared spec_info, rows 0 and 1 already gone) while the relay landed on b1
    assert sched.running_batch is bs["b1"], [r.rid for r in sched.running_batch.reqs]
    assert sched.running_batch.spec_info.nxt_kv_lens_cpu is None            # the relay's fresh draft input, as after any run_batch
    assert sched.last_batch is None
    # the next pass: the prefill of the new request merges into the running batch -- the line that raised
    sched.running_batch.spec_info.merge_batch(_extend_spec(1))
    assert int(sched.running_batch.spec_info.future_indices.shape[0]) == 3


def test_the_crash_itself_merging_into_the_start_batch_raises_exactly_the_logged_assert():
    """Guard of the test's own premise: the start batch's prepared spec_info + an extend draft input = the 230v7m AssertionError."""
    b0 = _batch([_Req(0), _Req(1), _Req(2)], prepared=True)
    with pytest.raises(AssertionError):
        b0.spec_info.merge_batch(_extend_spec(1))


def test_one_switch_unseen_still_reverts_to_the_start_batch_without_adopt():
    """The single-switch revert (review H-A) is unchanged: the start batch IS the scheduler's running batch, nothing is adopted."""
    sched, st, worker, bs = _world(1)
    # the only switch (S=20) is reported but never consumed: the RUN ends at next_round 20
    st.driver.consumed.value = 19
    st.driver.end = types.SimpleNamespace(next_round=20, status="declined", why="boundary", events={"new_request"}, why_row=-1, error=None, rounds=9)
    rs._end_unseen_switch(sched, st, st.driver.end)
    assert st.batch is bs["b0"] and st.adopt is False and st.adopt_hist == []


def test_the_first_run_of_a_process_may_end_with_a_switch_the_card_never_took():
    """v100-1224: a row finished, its switch was asked, the RUN ended before the engine reported it. ``adopt`` was first set by a switch that WAS taken or by a RUN's end, so in the
    process's first RUN reading it raised AttributeError in the scheduler's thread. The object is the class's own, as :func:`try_start` makes it once a process; the later RUNs behave the same."""
    worker, joining = _Worker(), object()
    sched = types.SimpleNamespace(running_batch=None, last_batch="stale", waiting_queue=None, relayed=[])
    sched._relay_forward_payload = lambda fi, res: sched.relayed.append(int(fi.shape[0]))
    st = sched._cxxrun = rs.SchedRun(worker)
    for _turn in range(2):
        r0, r1, drv = _Req(0), _Req(1), _Drv()
        b0, b1 = _batch([r0, r1], prepared=True), _batch([r1], prepared=True)
        sched.running_batch, st.driver, st.batch = b0, drv, b0
        st.comps, st.dead, st.plan, st.n_comps_seen, st.rel, st.leave_on = [(10, b0)], {}, None, 0, None, True
        r0.done, drv.end, drv.consumed.value, st.dead, worker.next_plan = True, None, 15, {0: 15}, _plan(b1, left=[r0])
        rs._leave_step(sched, st, drv)
        assert st.plan is worker.next_plan and len(drv.asked) == 1, "the switch is asked, the engine has not reported it"
        st.plan_join, st.leave_on, st.dead = joining, False, {}
        drv.end = types.SimpleNamespace(next_round=17, status="declined", why="length", events=set(), why_row=1, error=None, rounds=7)
        try:
            assert rs.loop_step(sched) is False
        except AttributeError as e:                                         # what ended the scheduler's thread: 'SchedRun' object has no attribute 'adopt'
            pytest.fail(f"the RUN's end raised: {e}")
        assert st.plan is None and st.adopt is False
        assert worker.ended_with is b0 and sched.running_batch is b0, "nobody ran a round of the successor: the batch is the one that did"
        assert list(sched._cxxrun_join_q) == [joining], "the request that was to join waits at the head again"
        sched._cxxrun_join_q.clear()


def test_unit_revert_restores_the_flag_of_the_current_composition():
    st = rs.SchedRun.__new__(rs.SchedRun)
    a, b, c = (types.SimpleNamespace(reqs=[i]) for i in range(3))
    st.comps, st.adopt_hist, st.plan = [(10, a), (20, b), (40, c)], [True, True], None
    st.batch, st.adopt, st.taken_join = c, True, None
    rs._end_unseen_switch(types.SimpleNamespace(), st, types.SimpleNamespace(next_round=40))
    assert st.batch is b and st.adopt is True and st.adopt_hist == [True]
    # a successor registered without adopt (a test fake's plan) stays unadopted after the revert
    st.comps, st.adopt_hist = [(10, a), (20, b), (40, c)], [False, True]
    st.batch, st.adopt = c, True
    rs._end_unseen_switch(types.SimpleNamespace(), st, types.SimpleNamespace(next_round=40))
    assert st.batch is b and st.adopt is False


def _plain_run(rounds, error=None):
    """A RUN without leave: start batch b0 prepared by update_running_batch + the offer; its end relays nothing (DfRun.end -> None)."""
    reqs = [_Req(0), _Req(1)]
    b0 = _batch(reqs, prepared=True)
    worker, drv = _Worker(), _Drv()
    worker.ndi_none = True
    sched = types.SimpleNamespace(running_batch=b0, last_batch="stale", waiting_queue=None, relayed=[])
    sched._relay_forward_payload = lambda fi, res: sched.relayed.append(int(fi.shape[0]))
    st = rs.SchedRun(worker)
    sched._cxxrun = st
    st.driver, st.batch = drv, b0
    st.comps, st.dead, st.plan, st.n_comps_seen, st.rel, st.leave_on = [(10, b0)], {}, None, 0, None, False
    drv.end = types.SimpleNamespace(next_round=10, status="declined", why="boundary", events={"new_request"}, why_row=-1, error=error, rounds=rounds)
    return sched, b0, reqs


def test_review_mittel_a_run_without_a_round_withdraws_the_offers_preparation_and_the_next_prefill_merges():
    """The gate declined round F before it counted (rounds = 0, on new_request): no relay. The prefill that follows merges into the running batch."""
    sched, b0, reqs = _plain_run(rounds=0)
    assert rs.loop_step(sched) is False and sched.last_batch is None
    assert sched.running_batch is b0 and sched.relayed == []
    assert b0.spec_info.nxt_kv_lens_cpu is None and b0.spec_info.nxt_kv_lens_sum is None
    assert int(b0.spec_info.future_indices.shape[0]) == 2          # the draft input of round F is kept (today's round consumes it)
    b0.spec_info.merge_batch(_extend_spec(1))                      # 230v7m's line: no assert
    assert int(b0.spec_info.future_indices.shape[0]) == 3
    assert not any(r.finished() for r in reqs)


def test_review_mittel_an_engine_error_end_finishes_the_aborts_and_empties_the_batch():
    sched, b0, reqs = _plain_run(rounds=3, error="E_TEST")
    assert rs.loop_step(sched) is False
    assert all(r.finished() for r in reqs)                         # finished in THIS step (not only to_finish)
    assert b0.spec_info is None and b0.is_empty()                  # the scheduler's merge then takes the prefill batch as the running batch
