"""S-E1 "finished without a RUN end" (230v7k: 60 % of all RUN ends were `length`) -- the gate treats the LOGICAL length end of a row like a stop id (the row is retired, the RUN goes on); only
the PHYSICAL bound (max_phys = min(kv_allocated_len, row width, track boundary)) still declines. See formhp_round_loop.h (max_phys)."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_decodeown as fdo  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402


def _load(name, fname):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CL = _load("_cxxloop_lenleave", "test_formhp_cxxloop_1029.py")


@pytest.fixture(scope="module")
def L():
    return rl.lib()


@pytest.fixture(autouse=True)
def _fresh():
    fdo.reset_for_tests()
    yield


def _run_gate(L, logical, phys, rows=2, honest_phys=None, leave=True, stop_row1_at=None, row1=(1 << 40, 1 << 41)):
    """Rounds of the gate world (nsl of every row grows by 3 per round from 100, lag 1, reserve 16): row 0 has the logical bound ``logical`` and the physical bound ``phys``; row 1 is far away.
    Returns (decline record, retired mask, len_retired, the largest nsl_lagged + reserve any ISSUED round saw on row 0)."""
    eng, drv, ring, g, p = CL._gate_world(L, lag=1, rows=rows, stop_ids=(2,), eos_at_round=stop_row1_at)
    try:
        g.first_round = 0
        g.stop_round = 1 << 40
        g.mapper_lb = 1 << 40
        g.max_len[0], g.max_phys[0] = logical, phys
        g.max_len[1], g.max_phys[1] = row1
        g.leave_mode = 1 if leave else 0
        g.live_mask = (1 << rows) - 1
        p.box["r"] = 0
        p2 = rl.Program(keep=p.keep, ops=p.ops[1:])
        eng.set_program(1, p2)
        eng.set_program(0, p)
        assert eng.run_command(1, 0).status == rl.DONE
        eng.set_stop(1 << 40)
        assert eng.submit(0, 1, run=True) == 0
        r = eng.wait(10.0)
        drv.drain()
        worst = 0
        for rnd in range(1, int(r.round)):                       # every ISSUED round read slot rnd - lag: its lagged length + reserve is what it relied on
            src = rnd - 1
            if src >= 0 and ring.seq(src) == src + 1:
                worst = max(worst, int(ring.nsl(src, rows)[0]) + int(g.reserve))
        return r, int(g.retired), int(g.len_retired), worst, int(g.why), int(g.why_row), g
    finally:
        eng.close()
        ring.close()


def test_the_logical_length_end_retires_the_row_and_the_run_goes_on_only_the_physical_bound_declines(L):
    PHYS = 190
    r, retired, len_ret, worst, why, why_row, g = _run_gate(L, logical=130, phys=PHYS)
    assert r.status == rl.DECLINED and why == 3 and why_row == 0                    # WHY_LENGTH on row 0 ...
    assert len_ret == 1 and retired & 1                                               # ... AFTER the row was retired at its logical end (not declined there)
    assert worst <= PHYS, (worst, PHYS)                                               # no issued round ever relied on a length beyond the physical bound (KV writes stay inside kv_allocated_len)
    assert r.rounds > 8                                                               # the run went on well past the logical end (130 -> 190: ~20 rounds of +3)


def test_without_a_physical_bound_the_logical_one_declines_as_before_and_outside_leave_mode_too(L):
    r, retired, len_ret, worst, why, why_row, g = _run_gate(L, logical=130, phys=0)
    assert r.status == rl.DECLINED and why == 3 and why_row == 0 and len_ret == 0 and not retired & 1
    r2, retired2, len_ret2, _w, why2, row2, _g = _run_gate(L, logical=130, phys=190, leave=False)
    assert r2.status == rl.DECLINED and why2 == 3 and row2 == 0 and len_ret2 == 0


def test_mutant_a_physical_bound_that_is_logical_plus_1000_breaks_the_kv_bound_and_this_test_goes_red(L):
    PHYS = 190                                                                          # the real KV reservation
    r, retired, len_ret, worst, why, why_row, g = _run_gate(L, logical=130, phys=130 + 1000, honest_phys=PHYS)
    assert worst > PHYS                                                                 # the issued rounds relied on lengths beyond kv_allocated_len: exactly what the honest bound prevents
    r_h, _ret, _lr, worst_h, *_ = _run_gate(L, logical=130, phys=PHYS)
    assert worst_h <= PHYS < worst                                                      # the honest run stays inside, the mutant does not


def test_a_row_retired_by_a_stop_id_no_longer_declines_at_its_logical_end(L):
    # row 1: a stop id is seen early (retired by the gate), its LOGICAL bound (140) passes a few rounds later: before this change that declined the batch; now only row 0's physical bound ends the run
    r, retired, len_ret, worst, why, why_row, g = _run_gate(L, logical=1 << 30, phys=170, stop_row1_at=3, row1=(140, 1 << 41))
    assert r.status == rl.DECLINED and why == 3 and why_row == 0 and retired & 2
    assert len_ret == 0                                                                  # row 1 was retired by its STOP ID, not by the length end


def test_the_gate_template_carries_the_physical_bounds_into_the_live_gate(L):
    src, dst = rl.SteadyGateC(), rl.SteadyGateC()
    for r in range(3):
        src.max_len[r], src.max_phys[r] = 100 + r, 500 + r
    gl = rl.GateLoadC(ctypes.addressof(dst), ctypes.addressof(src), 0)
    assert L.formhp_rl_gate_load(ctypes.byref(gl), 0, 7) == 0
    assert [dst.max_phys[r] for r in range(3)] == [500, 501, 502] and [dst.max_len[r] for r in range(3)] == [100, 101, 102]


class _R:
    def __init__(self, mx, out, rid="r"):
        self.sampling_params = types.SimpleNamespace(max_new_tokens=mx)
        self.output_ids = list(range(out))
        self.done = False
        self.rid = rid

    def finished(self):
        return self.done


def test_survivors_near_end_is_true_only_when_every_open_row_ends_within_two_times_lag_plus_three_tokens():
    drv = types.SimpleNamespace(lag=2)
    st = types.SimpleNamespace(dead={0: 5}, batch=types.SimpleNamespace(reqs=[_R(96, 96), _R(96, 90)]))      # row 0 dead, row 1 has 6 tokens left (<= 10)
    assert rs._survivors_near_end(st, drv) is True
    st.batch.reqs[1] = _R(96, 60)                                                                             # 36 left: a switch is worth composing
    assert rs._survivors_near_end(st, drv) is False
    st.batch.reqs[1] = types.SimpleNamespace(sampling_params=types.SimpleNamespace(max_new_tokens=None), output_ids=[], finished=lambda: False)
    assert rs._survivors_near_end(st, drv) is False                                                           # no max_new_tokens: unknown, compose as before


def test_the_unseen_line_names_the_end_and_the_counter_for_length_retired_rows_is_wired(caplog):
    import inspect

    caplog.set_level("INFO")
    st = types.SimpleNamespace(plan=types.SimpleNamespace(), plan_join=None, comps=[(0, object())], batch=object(), adopt=True)
    end = types.SimpleNamespace(next_round=427, status="declined", why="length", events=[], why_row=1)
    rs._end_unseen_switch(types.SimpleNamespace(), st, end)
    assert any("switch unseen" in r.getMessage() and "declined/length" in r.getMessage() and "row=1" in r.getMessage() for r in caplog.records)
    assert "length_retired_in_run" in inspect.getsource(rs.loop_step) and "len_retired" in inspect.getsource(rs.loop_step)


def test_lengths_returns_the_physical_row_bounds_without_the_max_new_tokens_term(monkeypatch):
    from flliper.srt.speculative import formhp_df_run as dfr

    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_LENGTH_GRANT", "1")
    block, lag = 8, 2
    rt = types.SimpleNamespace(req_to_token=torch.zeros(4, 4096, dtype=torch.int32))
    self_ = types.SimpleNamespace(w=types.SimpleNamespace(model_runner=types.SimpleNamespace(req_to_token_pool=rt)), reserve_fn=lambda b: 2 * b, grant=64)
    req = types.SimpleNamespace(kv_committed_len=300, sampling_params=types.SimpleNamespace(max_new_tokens=96), origin_input_ids=list(range(280)))
    batch = types.SimpleNamespace(reqs=[req], token_to_kv_pool_allocator=types.SimpleNamespace(page_size=1))
    lens = dfr.DfRun._lengths(self_, batch, 1, block, lag, ("k", False, 0))
    assert not isinstance(lens, str), lens
    m_end = 280 + 96
    assert int(lens[2][0]) == m_end + block * (lag + 1) - 1                          # the logical bound: the max_new_tokens end
    assert len(lens.phys) == 1 and int(lens.phys[0]) == 4096 - 0 and int(lens.phys[0]) > int(lens[2][0])         # the physical bound: the row width, no max_new_tokens term


S2 = _load("_s2_switch_lenleave", "test_formhp_decodeown_s2_switch_1107.py")


def test_no_token_beyond_max_new_tokens_reaches_the_user_when_rows_end_by_length_inside_the_run(L, monkeypatch):
    # the sim world's rows end by max_new_tokens (r0: 40, the joiner / row 1 later): with the logical end now a LEAVE the card computes a few overshoot rounds for a finished row; the
    # scheduler drops them like after a stop id -- no request's output may exceed its max, and the gate really retired rows at their logical end
    import threading

    from flliper.srt.managers.scheduler import Scheduler

    for k, v in (("FLLIPER_FORMHP_CXXLOOP", "1"), ("FLLIPER_FORMHP_CXXLOOP_RUN", "1"), ("FLLIPER_FORMHP_CXXRUN_FULL", "1"), ("FLLIPER_FORMHP_CXXRUN_GRANT", "400")):
        monkeypatch.setenv(k, v)
    S2.rr.reset_for_tests()
    S2.rs.reset_for_tests()
    fdo.reset_for_tests()
    w = S2.SwitchWorld(L, max_tokens=170)
    w.reqs[0].max_tokens = 40
    c = S2.W.Req(2, 7, 150, 120)
    c.first_bonus = 13
    c.track_slots, c.next_track = [20, 21], 0
    w.fm.new_seq_lens_buf[7], w.fm.output_tokens_buf[7] = 150, 13
    for r in (*w.reqs, c):       # the sim requests carry no max_new_tokens: give them their world limit so the gate HAS a logical length end
        r.sampling_params.max_new_tokens = int(r.max_tokens)
    s = S2.SwitchStub(w, S2.SBatch([c]), 30)
    w.consumed_fn = lambda: len(s.log)
    s.batch = w.batch = S2.SBatch(w.reqs)
    s.reqs = w.reqs
    th = threading.Thread(target=Scheduler.event_loop_overlap, args=(s,), daemon=True)
    th.start()
    th.join(120.0)
    assert not th.is_alive()
    w.close()
    for r in w.reqs_all:
        assert len(r.out) <= int(r.max_tokens), (r.rid, len(r.out), r.max_tokens)
    assert fdo.snapshot()["counts"].get("length_retired_in_run", 0) >= 1          # the new path really ran (rows retired at their logical end), not merely the old decline


def test_a1_prime_with_a_real_schedulebatch_the_emptied_batch_is_taken_over_by_the_next_prefill_and_decodes_nothing_stale():
    # A1' follow-up step with the real class: after _abort_open(empty=True) the batch is empty, the scheduler's own rule (`if running_batch.is_empty(): running_batch = new_batch`) hands
    # the next prefill batch over WITHOUT a merge (merge_batch would raise on one-sided spec state), and no row without spec_info is left to decode.
    try:
        from flliper.srt.managers.schedule_batch import ScheduleBatch
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"ScheduleBatch not importable here: {exc}")

    class Rq(_R):
        def set_finish_with_abort(self, why):
            self.why = why

        def update_finish_state(self):
            self.done = True

    try:
        b = ScheduleBatch(reqs=[Rq(10, 3, "a"), Rq(10, 3, "b")])
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"ScheduleBatch cannot be built bare: {type(exc).__name__}: {exc}")
    b.spec_info = object()
    sched = types.SimpleNamespace(draft_worker=None, model_worker=None, tree_cache=None, output_streamer=None)
    try:
        n = rs._abort_open(sched, [b], "test", empty=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"filter_batch of a bare ScheduleBatch is not runnable here: {type(exc).__name__}: {exc}")
    assert n == 2 and b.is_empty() and b.spec_info is None


def test_a1_a_row_whose_logical_and_physical_bounds_coincide_declines_as_before_and_is_not_counted_as_a_length_leave(L):
    r, retired, len_ret, worst, why, why_row, g = _run_gate(L, logical=130, phys=130)
    assert r.status == rl.DECLINED and why == 3 and why_row == 0
    assert len_ret == 0 and not retired & 1                     # no room to continue into: no leave, and length_retired_in_run (the acceptance number) is not inflated


def test_a2_an_unchanged_set_of_finished_rows_returns_before_the_per_row_pass(monkeypatch):
    calls = []
    monkeypatch.setattr(rs, "_survivors_near_end", lambda st, drv: calls.append(1) or True)
    q = []
    sched = types.SimpleNamespace(__dict__={"_cxxrun_join_q": q})
    st = types.SimpleNamespace(rel=None, plan=None, dead={0: 3}, batch=types.SimpleNamespace(reqs=[object(), object()]), comps=[(0, None)], leave_on=True)
    st.__dict__.setdefault("_skip_sig", None)
    drv = types.SimpleNamespace(consumed=types.SimpleNamespace(value=5), lag=2)
    rs._leave_step(sched, st, drv)
    rs._leave_step(sched, st, drv)
    rs._leave_step(sched, st, drv)
    assert calls == [1]                                          # judged once for this set of dead rows, then straight out


def test_a3_leave_is_not_armed_without_overlap_or_with_a_mamba_radix_strategy_that_inserts_the_running_state_by_name(caplog, monkeypatch):
    import flliper.srt.runtime_context as rc

    class SA:
        disable_radix_cache = False
        mamba_radix_cache_strategy = "extra_buffer"

    monkeypatch.setattr(rc, "get_server_args", lambda: SA())
    assert rs._leave_unsafe(types.SimpleNamespace(enable_overlap=True)) == ""                       # Form B: overlap + extra_buffer
    assert rs._leave_unsafe(types.SimpleNamespace(enable_overlap=False)) == "overlap_off"
    SA.mamba_radix_cache_strategy = "no_buffer"
    assert rs._leave_unsafe(types.SimpleNamespace(enable_overlap=True)).startswith("mamba_radix_cache_strategy=no_buffer")
    SA.disable_radix_cache = True                                                                       # no radix cache: nothing is inserted, safe
    assert rs._leave_unsafe(types.SimpleNamespace(enable_overlap=True)) == ""
    # armed / not armed, with the WARN line once
    SA.disable_radix_cache = False
    rs._SAID.pop("leave_unsafe", None)
    st = types.SimpleNamespace(worker=types.SimpleNamespace(cxxrun_switch=lambda *a: None), comps=None, dead=None, plan=None, n_comps_seen=0, _t_last_consume=None, leave_on=None)
    drv = types.SimpleNamespace(leave_on=None)
    caplog.set_level("WARNING")
    rs._leave_arm(st, drv, 0, object(), types.SimpleNamespace(enable_overlap=True))
    assert st.leave_on is False and any("LEAVE not armed by=mamba_radix_cache_strategy=no_buffer" in r.getMessage() for r in caplog.records)
