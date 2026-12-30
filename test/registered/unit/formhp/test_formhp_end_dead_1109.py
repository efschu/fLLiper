"""formhp-zulassung-1109 F1: the RUN end takes the rows that finished in the RUN out of the batch that becomes the scheduler's
running batch BEFORE the admission pass (vLLM v1 ``update_from_output`` frees finished requests before the next ``schedule()``).

Live 09.11. 22:12-22:30 (aeb82714d): 6 seats, 7-12 clients, ``batch_is_full`` latched by the pass that filled them; a row finished inside the RUN; the pass after the end counted the
dead row's seat as taken (the flag gate / ``running_bs`` with the dead row), declined, and ``update_running_batch`` filtered it right behind -- the next RUN started with no forward in
between (``switch_clean``) and asked nothing: the head waited for a foreign event (125 of 205 armed RUNs).

These tests drive the REAL ``loop_step`` end branch (relay, ``_leave_close``, ``cxxrun_end``), the REAL ``DFlashDraftInputV2`` filter / merge (``make_draft_input_v2``) and the REAL
admission gate (the #962b holder). Danger directions (mutants M1-M4 in the commit): rows shifted in spec_info / future_indices (the filter before the relay: the relay writes a draft
input of N rows over a batch of N-k), the merge assert (a draft input that does not match the rows), the release list not run before the filter, the flag not cleared (the gate declines).
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402
from flliper.srt.speculative.draft_worker_common import make_draft_input_v2  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _load(name, rel):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), rel)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


G = _load("_enddead_962b_gate", os.path.join("..", "managers", "test_batch_full_empty_invariant_962b.py"))


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_END_DROP_DEAD", raising=False)
    rr.reset_for_tests()
    rs.reset_for_tests()
    yield
    rr.reset_for_tests()
    rs.reset_for_tests()


class _Req:
    def __init__(self, rid, done=False):
        self.rid, self.done, self.to_finish = rid, done, None
        self.origin_input_ids = []

    def finished(self):
        return self.done

    def set_finish_with_abort(self, why):
        self.to_finish = why

    def update_finish_state(self):
        if self.to_finish is not None:
            self.done = True


class _Batch:
    """The fields ``ScheduleBatch.filter_batch`` keeps aligned: reqs, req_pool_indices (torch rows), the draft input's own filter (the REAL DFlashDraftInputV2.filter_batch)."""

    def __init__(self, reqs, batch_is_full=False, prepared=False):
        self.reqs = list(reqs)
        n = len(self.reqs)
        self.req_pool_indices = torch.arange(100, 100 + n, dtype=torch.int64)       # row i <-> pool slot 100 + i (an identity per row: a shifted row is visible)
        self.spec_info = make_draft_input_v2(bonus_tokens=torch.arange(n, dtype=torch.int64), new_seq_lens=torch.full((n,), 100, dtype=torch.int64))
        self.spec_info.future_indices = self.req_pool_indices
        if prepared:
            self.spec_info.nxt_kv_lens_cpu = torch.full((n,), 108, dtype=torch.int32)
            self.spec_info.nxt_kv_lens_sum = int(self.spec_info.nxt_kv_lens_cpu.sum())
        self.batch_is_full = batch_is_full
        self.filter_calls = 0
        self.log = None

    def filter_batch(self, chunked_req_to_exclude=None, keep_indices=None):
        self.filter_calls += 1
        if self.log is not None:
            self.log.append("filter")
        if keep_indices is None:
            keep_indices = [i for i, r in enumerate(self.reqs) if not r.finished()]
        if len(keep_indices) == 0:
            self.reqs = []
            return
        if len(keep_indices) == len(self.reqs):
            return
        kd = torch.tensor(keep_indices, dtype=torch.int64)
        self.reqs = [self.reqs[i] for i in keep_indices]
        self.req_pool_indices = self.req_pool_indices[kd]
        if self.spec_info:
            self.spec_info.filter_batch(new_indices=kd, has_been_filtered=False, new_indices_cpu=keep_indices)

    def is_empty(self):
        return not self.reqs


class _Drv:
    def __init__(self, end):
        self.comps = []
        self.consumed = types.SimpleNamespace(value=0)
        self.gate = types.SimpleNamespace(len_retired=0)
        self.end_t = None
        self.fallbacks = {}
        self.retired = []
        self.rows = 6
        self.end = end

    def retire(self, i):
        self.retired.append(i)

    def request(self, ev):
        pass

    def step(self):
        return self.end


class _Worker:
    def __init__(self, relay=True, rows=6):
        self.relay = relay
        self.rows = rows            # the RUN's composition: DfRun.end builds the next draft input over ALL of its rows, the dead ones included
        self.ended_with = None

    def cxxrun_end(self, batch, end):
        self.ended_with = batch
        if not self.relay:
            return None
        ndi = make_draft_input_v2(bonus_tokens=torch.ones(self.rows, dtype=torch.int64), new_seq_lens=torch.full((self.rows,), 104, dtype=torch.int64))
        ndi.formhp_relay_batch = batch
        return ndi


def _end(why="finish", error=None, rounds=9):
    return types.SimpleNamespace(next_round=10, status="declined", why=why, events=set(), why_row=-1, error=error, rounds=rounds)


def _world(dead=(2,), n=6, full=True, queued=1, relay=True, prepared=False, end=None):
    """A 6-row RUN whose rows ``dead`` finished inside it (no leave switch took them), a latched flag, ``queued`` waiting requests."""
    reqs = [_Req(f"r{i}", done=(i in dead)) for i in range(n)]
    b = _Batch(reqs, batch_is_full=full, prepared=prepared)
    sched = types.SimpleNamespace(running_batch=b, last_batch="stale", waiting_queue=[types.SimpleNamespace(rid=f"q{i}", origin_input_ids=[]) for i in range(queued)],
                                  relayed=[])
    sched._relay_forward_payload = lambda fi, res: sched.relayed.append(int(fi.shape[0]))
    worker = _Worker(relay=relay, rows=n)
    st = rs.SchedRun(worker)
    sched.__dict__["_cxxrun"] = st
    drv = _Drv(end if end is not None else _end())
    st.driver, st.batch = drv, b
    st.comps, st.dead, st.plan, st.n_comps_seen, st.rel, st.leave_on = [(10, b)], {}, None, 0, None, False
    st.adopt_hist = []
    return sched, st, worker, b, reqs


def _gate(running_batch, queued=1, allocatable=None):
    if allocatable is None:
        allocatable = 6 - len(running_batch.reqs)
    holder = G._gate_holder(waiting_queue=[G._Req(f"q{i}") for i in range(queued)], allocatable=allocatable)
    assert holder._decode_forbidden_this_phase() is False
    return G._run_gate(holder, running_batch)


# ------------------------------------------------------------------------------------------------------------------------------------ (a)
def test_a_the_end_takes_the_dead_row_out_clears_the_flag_and_keeps_every_row_aligned():
    sched, st, worker, b, reqs = _world(dead=(2,))
    assert rs.loop_step(sched) is False
    assert sched.running_batch is b and worker.ended_with is b
    assert [r.rid for r in b.reqs] == ["r0", "r1", "r3", "r4", "r5"]            # the dead row is gone
    assert b.batch_is_full is False and rr.FULL_FLAG_CLEARED == {"end": 1}
    # the relay ran on the 6-row batch (the draft input of 6 rows), THEN the filter: spec_info / future_indices carry exactly the survivors' rows
    assert sched.relayed == [6]
    assert b.req_pool_indices.tolist() == [100, 101, 103, 104, 105]
    assert b.spec_info.future_indices.tolist() == [100, 101, 103, 104, 105]
    assert int(b.spec_info.future_indices.shape[0]) == len(b.reqs) == 5         # (the relayed draft input is future-indexed: its rows follow future_indices)
    assert (st.end_dead, st.end_dead_q, st.end_dead_fwd, st.end_dead_pend) == (1, 1, 0, True)
    assert sched.last_batch is None


def test_a2_several_dead_rows_leave_in_one_end_and_a_row_between_them_keeps_its_identity():
    sched, st, worker, b, reqs = _world(dead=(0, 3, 4))
    assert rs.loop_step(sched) is False
    assert [r.rid for r in b.reqs] == ["r1", "r2", "r5"]
    assert b.req_pool_indices.tolist() == [101, 102, 105] and b.spec_info.future_indices.tolist() == [101, 102, 105]
    assert b.batch_is_full is False


# ------------------------------------------------------------------------------------------------------------------------------------ (b)
def test_b_the_pass_behind_the_end_admits_in_the_same_pass_the_unfiltered_batch_declined():
    sched, st, worker, b, reqs = _world(dead=(2,))
    # the control: the batch as it WAS handed to the pass before F1 (6 rows with a dead one, flag latched) -- the real gate declines
    old = _Batch([_Req(f"r{i}", done=(i == 2)) for i in range(6)], batch_is_full=True)
    verdict, note = _gate(old, allocatable=0)
    assert verdict == "declined" and "batch_full_or_empty_queue(batch_is_full=1" in note
    assert rs.loop_step(sched) is False
    verdict, note = _gate(b)                                                      # 5 rows, one free seat, the flag cleared by the end
    assert verdict == "admitted", note


def test_b_mutant_no_flag_clear_keeps_the_gate_declining(monkeypatch):
    # M2: the filter without ``clear_full_flag_on_shrink`` -- the latched flag declines the pass although a seat is free (red against the fix)
    monkeypatch.setattr(rr, "clear_full_flag_on_shrink", lambda *a, **k: False)
    sched, st, worker, b, reqs = _world(dead=(2,))
    assert rs.loop_step(sched) is False
    assert len(b.reqs) == 5 and b.batch_is_full is True
    verdict, note = _gate(b)
    assert verdict == "declined" and "batch_full_or_empty_queue" in note


# ------------------------------------------------------------------------------------------------------------------------------------ (c)
def test_c_an_end_without_a_dead_row_leaves_the_batch_untouched():
    sched, st, worker, b, reqs = _world(dead=())
    si, fi = b.spec_info, b.spec_info.future_indices
    assert rs.loop_step(sched) is False
    assert sched.running_batch is b and b.filter_calls == 0 and len(b.reqs) == 6
    assert b.batch_is_full is True and rr.FULL_FLAG_CLEARED == {}
    assert (st.end_dead, st.end_dead_q, st.end_dead_pend) == (0, 0, False)
    assert b.spec_info is not si and b.spec_info.future_indices is b.req_pool_indices   # the relay's own rebinding, nothing of F1's
    assert fi is not None


# ------------------------------------------------------------------------------------------------------------------------------------ (d)
def _log_order(monkeypatch, sched, st, b):
    order = []
    b.log = order
    real_close, real_relay = rs._leave_close, rs._relay_end
    monkeypatch.setattr(rs, "_leave_close", lambda *a, **k: (order.append("leave_close"), real_close(*a, **k))[1])
    monkeypatch.setattr(rs, "_relay_end", lambda *a, **k: (order.append("relay"), real_relay(*a, **k))[1])
    real_end = st.worker.cxxrun_end
    st.worker.cxxrun_end = lambda batch, end: (order.append("cxxrun_end"), real_end(batch, end))[1]
    return order


def test_d_the_order_is_release_flush_then_end_then_relay_then_the_filter(monkeypatch):
    sched, st, worker, b, reqs = _world(dead=(1,))
    order = _log_order(monkeypatch, sched, st, b)
    assert rs.loop_step(sched) is False
    assert order == ["leave_close", "cxxrun_end", "relay", "filter"]


def test_d_mutant_the_filter_before_the_release_flush_is_red(monkeypatch):
    # M1: the filter in front of ``_leave_close`` -- the release list of the dead rows runs on a batch that already lost them (the order test is red against it)
    sched, st, worker, b, reqs = _world(dead=(1,))
    order = _log_order(monkeypatch, sched, st, b)
    real_close = rs._leave_close

    def early(st_, end, sched_):
        b.filter_batch()
        return real_close(st_, end, sched_)

    monkeypatch.setattr(rs, "_leave_close", lambda st_, end, sched_: (order.append("leave_close"), early(st_, end, sched_))[1])
    rs.loop_step(sched)
    assert order[:2] == ["leave_close", "filter"] and order != ["leave_close", "cxxrun_end", "relay", "filter"]


def test_d_mutant_the_filter_before_the_relay_writes_a_draft_input_of_the_wrong_row_count(monkeypatch):
    # M4: ``filter_batch`` in front of ``_relay_end`` -- the relay's draft input has 6 rows, the batch 5: the DEFECT relay_rows path (abort by name), never a shifted write
    sched, st, worker, b, reqs = _world(dead=(2,))
    real_relay = rs._relay_end

    def filter_then_relay(sched_, batch, ndi):
        batch.filter_batch()
        return real_relay(sched_, batch, ndi)

    monkeypatch.setattr(rs, "_relay_end", filter_then_relay)
    rs.loop_step(sched)
    assert sched.relayed == []                                                    # the guard refused the relay (6 rows over 5)
    assert b.is_empty()                                                           # its abort emptied the batch -- the mutant is visibly wrong (the real order keeps 5 live rows)


# ------------------------------------------------------------------------------------------------------------------------------------ (e)
def test_e_an_error_end_filters_once_and_the_end_drop_adds_nothing():
    sched, st, worker, b, reqs = _world(dead=(), relay=False, end=_end(error="E_TEST", rounds=3))
    assert rs.loop_step(sched) is False
    assert all(r.finished() for r in reqs) and b.is_empty()                       # the abort finished every open row and emptied the batch (_end_without_relay)
    assert b.filter_calls == 1                                                    # ... by ONE filter; the end drop saw an empty batch
    assert st.end_dead == 0


# ------------------------------------------------------------------------------------------------------------------------------------ (f)
def test_f_the_switch_off_leaves_the_dead_row_for_update_running_batch(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_END_DROP_DEAD", "0")
    sched, st, worker, b, reqs = _world(dead=(2,))
    assert rs.loop_step(sched) is False
    assert len(b.reqs) == 6 and b.filter_calls == 0 and b.batch_is_full is True and st.end_dead == 0


def test_f_default_on():
    assert rs.end_drop_dead_on() is True
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_END_DROP_DEAD.get() is True


# ------------------------------------------------------------------------------------------------------------------------------------ (g) the merge
def test_g_the_filtered_batch_merges_the_next_prefills_draft_input_without_the_assert():
    # the formhp-mergeassert-1108 danger class: the batch that the next prefill merges into holds a draft input that matches its rows
    sched, st, worker, b, reqs = _world(dead=(2, 5))
    assert rs.loop_step(sched) is False
    assert len(b.reqs) == 4
    ext = make_draft_input_v2(bonus_tokens=torch.zeros(1, dtype=torch.int64), new_seq_lens=torch.full((1,), 100, dtype=torch.int64))
    ext.future_indices = torch.tensor([200], dtype=torch.int64)
    b.spec_info.merge_batch(ext)
    assert b.spec_info.future_indices.tolist() == [100, 101, 103, 104, 200]
    assert int(b.spec_info.future_indices.shape[0]) == len(b.reqs) + 1


def test_g2_no_relay_end_withdraws_the_preparation_then_filters_and_merges():
    # the end that relayed nothing (rounds = 0, a new_request before round F counted): the prepared spec_info (nxt_kv_lens_cpu set) is withdrawn by _end_without_relay, THEN the
    # dead row's filter keeps the draft input of round F aligned -- and the merge of the prefill holds
    sched, st, worker, b, reqs = _world(dead=(1,), relay=False, prepared=True, end=_end(why="boundary", rounds=0))
    assert rs.loop_step(sched) is False
    assert len(b.reqs) == 5 and b.spec_info.nxt_kv_lens_cpu is None and b.spec_info.future_indices.tolist() == [100, 102, 103, 104, 105]
    ext = make_draft_input_v2(bonus_tokens=torch.zeros(1, dtype=torch.int64), new_seq_lens=torch.full((1,), 100, dtype=torch.int64))
    ext.future_indices = torch.tensor([200], dtype=torch.int64)
    b.spec_info.merge_batch(ext)
    assert int(b.spec_info.future_indices.shape[0]) == 6


def test_g3_the_control_unfiltered_prepared_batch_still_raises_the_logged_assert():
    # the premise guard of g2 (as in test_formhp_mergeassert_1108): a prepared draft input merged with an extend one is the 230v7m assert
    b = _Batch([_Req("a"), _Req("b")], prepared=True)
    ext = make_draft_input_v2(bonus_tokens=torch.zeros(1, dtype=torch.int64), new_seq_lens=torch.full((1,), 100, dtype=torch.int64))
    ext.future_indices = torch.tensor([200], dtype=torch.int64)
    with pytest.raises(AssertionError):
        b.spec_info.merge_batch(ext)


# ------------------------------------------------------------------------------------------------------------------------------------ (h)
def test_h_every_row_dead_empties_the_batch_and_clears_the_flag():
    sched, st, worker, b, reqs = _world(dead=tuple(range(6)))
    assert rs.loop_step(sched) is False
    assert b.is_empty() and b.batch_is_full is False and st.end_dead == 1
    assert rr.FULL_FLAG_CLEARED == {"end": 1}


def test_h2_no_queue_counts_the_end_but_asks_no_judgement_and_no_stamp():
    from flliper.srt import formhp_phase_choice_effect as pce

    pce._SEATFREE["t"] = None
    sched, st, worker, b, reqs = _world(dead=(2,), queued=0)
    assert rs.loop_step(sched) is False
    assert (st.end_dead, st.end_dead_q, st.end_dead_pend) == (1, 0, False) and pce._SEATFREE["t"] is None


def test_h3_a_queue_stamps_the_seat_free_moment_for_the_phase_choice_instrument():
    from flliper.srt import formhp_phase_choice_effect as pce

    pce._SEATFREE["t"] = None
    sched, st, worker, b, reqs = _world(dead=(2,), queued=2)
    assert rs.loop_step(sched) is False
    assert pce._SEATFREE["t"] is not None
    pce._SEATFREE["t"] = None


# ------------------------------------------------------------------------------------------------------------------------------------ (i) the line / the judgement
def test_i_the_sched_line_names_end_dead(caplog):
    import logging

    caplog.set_level(logging.INFO, logger=rs.logger.name)
    sched, st, worker, b, reqs = _world(dead=(2,))
    rs.loop_step(sched)
    assert any("end_dead=1/1/0" in m for m in caplog.messages)


def test_i2_the_next_start_counts_the_forward_between_the_end_and_it():
    st = rs.SchedRun(types.SimpleNamespace())
    st.end_dead_pend, st.gap = True, {"fct": 3}
    st.driver = types.SimpleNamespace(switch_clean=False)     # a forward ran (prefill-first: the pass admitted)
    rs._end_dead_judge(st)
    assert (st.end_dead_fwd, st.end_dead_pend) == (1, False)
    st.end_dead_pend = True
    st.driver = types.SimpleNamespace(switch_clean=True)      # no forward: the pass admitted nobody -- not counted
    rs._end_dead_judge(st)
    assert (st.end_dead_fwd, st.end_dead_pend) == (1, False)
    st.end_dead_pend, st.gap = True, None                      # no gap record: not judged
    st.driver = types.SimpleNamespace(switch_clean=False)
    rs._end_dead_judge(st)
    assert st.end_dead_fwd == 1 and st.end_dead_pend is False


def test_i3_try_start_calls_the_judgement_before_it_closes_the_gap():
    import inspect

    src = inspect.getsource(rs.try_start)
    assert src.index("_end_dead_judge(st)") < src.index("st.gaps.close(")


def test_j_the_end_drop_is_in_a_helper_loop_step_stays_free_of_the_flag_rule():
    # the fullflag-1108 pin (no flag rule inline in the run loop) holds: the call sits in ``_end_drop_dead``, once per RUN END, after the relay and outside the forward context
    import inspect

    assert "clear_full_flag_on_shrink" in inspect.getsource(rs._end_drop_dead) and "filter_batch()" in inspect.getsource(rs._end_drop_dead)
    ls = inspect.getsource(rs.loop_step)
    assert "clear_full_flag_on_shrink" not in ls and "_end_drop_dead(sched, st, batch, end)" in ls
    assert ls.index("_relay_end(sched, batch, ndi)") < ls.index("_end_drop_dead(sched, st, batch, end)") < ls.index("sched.last_batch = None")
