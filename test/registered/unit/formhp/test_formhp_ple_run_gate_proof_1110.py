"""formhp-plegate-1110: the RUN's proof line for the PLE gate (``PLE-GATE-RUN``, formhp_ple_run.GateProof).

Since on 10.11. the RUN printed no ``PLE-DECODE-PREAD`` line: a gate that ran out (path A) and a round that was never armed (path B) were
invisible, and the Xid 13 could not be told apart. Pinned: the counters come from the stager's PINNED host copies (no device read), the line
is named once per event with the two paths separated, throttled (carry-over, no timer), the worker's MISSED rounds are counted, a stager without the
counter API (the fakes of the RUN tests) costs nothing, a failing proof never costs a round, the ``ple.post`` stretch refreshes the copies and the plan
carries the proof."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import logging
import types

import torch

from flliper.srt.models import qwen4_exp_ple_decode_pread as dp
from flliper.srt.speculative import formhp_ple_run as pr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class FakeStager:
    """The counter side of PleDecodeStager (the real methods bound to a bare object): gated, pinned host copies, worker stats."""

    gated = True

    def __init__(self, spins=2_000_000):
        self._gated = True
        self._gate_ctr_host = torch.zeros(2, dtype=torch.int32)
        self._ctr_host = torch.zeros(2, dtype=torch.int32)
        self._run_seen = None
        self._wstats = torch.zeros(2, dp.STATS_WORDS, dtype=torch.int64)
        self._gate_spins = spins

    run_gate_baseline = dp.PleDecodeStager.run_gate_baseline
    run_gate_delta = dp.PleDecodeStager.run_gate_delta
    worker_missed_total = dp.PleDecodeStager.worker_missed_total

    def device_round(self, passed=0, timeout=0, rows=0, hit=0):
        """What the recorded snapshot copies in: the device counters advanced."""
        self._gate_ctr_host += torch.tensor([passed, timeout], dtype=torch.int32)
        self._ctr_host += torch.tensor([rows, hit], dtype=torch.int32)


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def _proof(st, **kw):
    clk = Clock()
    kw.setdefault("every", 1)
    return pr.GateProof([st], clock=clk, **kw), clk


def test_quiet_run_prints_nothing_and_counts():
    st = FakeStager()
    p, _ = _proof(st)
    for r in range(40):
        st.device_round(passed=1, rows=384, hit=384)
        assert p.on_round(r) is None
    assert p.passed == 40 and p.timeouts == 0 and p.unarmed_est() == 0 and p.k_rows == 40 * 384 and p.lines == 0


def test_gate_timeout_is_one_named_line_path_a(caplog):
    st = FakeStager()
    p, _ = _proof(st)
    st.device_round(passed=1)
    p.on_round(1)
    st.device_round(timeout=1, rows=384, hit=0)
    with caplog.at_level(logging.WARNING, logger=pr.logger.name):
        line = p.on_round(2)
    assert line and line.startswith("PLE-GATE-RUN gate_timeout=+1 total_timeout=1 total_pass=1 run_rounds=2 unarmed_est=0")
    assert "path=A(armed, the gate ran out" in line and "2000000 polls" in line and "kernel_rows=384 kernel_hit=0" in line and "round=2" in line
    assert [r.getMessage() for r in caplog.records] == [line]
    assert pr.GATE_RUN_STATS["timeout"] >= 1


def test_unarmed_rounds_are_path_b_not_a_timeout():
    st = FakeStager()
    p, _ = _proof(st, slack=3)
    lines = []
    for r in range(12):
        st.device_round(passed=1) if r < 4 else None  # from round 4 on the gather runs with no armed gate: neither a pass nor a timeout
        line = p.on_round(r)
        if line:
            lines.append(line)
    assert len(lines) == 1 and "path=B(" in lines[0] and "gate_timeout=+0" in lines[0]
    assert p.timeouts == 0 and p.unarmed_est() == 8


def test_two_paths_are_told_apart_in_one_run():
    a, b = FakeStager(), FakeStager()
    pa, _ = _proof(a)
    pb, _ = _proof(b)
    a.device_round(passed=1)
    assert pa.on_round(0) is None
    a.device_round(timeout=1)
    la = pa.on_round(1)
    assert "path=A(" in la and "unarmed_est=0" in la
    # b: eight gathers that were neither armed-and-passed nor armed-and-timed-out
    lb = [x for x in (pb.on_round(r) for r in range(8)) if x]
    assert len(lb) == 1 and "path=B(" in lb[0] and "gate_timeout=+0" in lb[0] and "unarmed_est=8" in lb[0]
    assert pb.timeouts == 0


def test_throttle_carries_the_events_over_without_a_timer():
    st = FakeStager()
    p, clk = _proof(st, gap_s=5.0)
    st.device_round(timeout=1)
    assert p.on_round(0)
    clk.t += 1.0
    st.device_round(timeout=2)
    assert p.on_round(1) is None  # inside the gap: no line, the events wait
    assert p.pending_timeouts == 2
    clk.t += 1.0
    assert p.on_round(2) is None  # still inside the gap, nothing new either
    clk.t += 4.0
    line = p.on_round(3)  # the first read after the gap flushes what was carried
    assert line and "gate_timeout=+2 total_timeout=3" in line
    clk.t += 10.0
    assert p.on_round(4) is None  # no event, no line: no timer
    assert p.lines == 2


def test_reads_every_nth_round_only():
    st = FakeStager()
    p, _ = _proof(st, every=4)
    st.device_round(timeout=1)
    assert [p.on_round(r) is not None for r in range(1, 5)] == [False, False, False, True]


def test_baseline_ignores_what_the_python_rounds_counted_before():
    st = FakeStager()
    st.device_round(passed=500, timeout=7, rows=9, hit=9)
    p, _ = _proof(st)
    st.device_round(passed=1)
    assert p.on_round(1) is None
    assert p.timeouts == 0 and p.passed == 1


def test_worker_missed_rounds_are_counted_from_the_run_start():
    st = FakeStager()
    st._wstats[0, dp.ST_MISSED] = 5
    p, _ = _proof(st)
    assert p.missed() == 0
    st._wstats[1, dp.ST_MISSED] = 2
    st.device_round(timeout=1)
    line = p.on_round(3)
    assert "worker_missed=2" in line


def test_counter_wraparound_is_a_delta_not_a_negative():
    st = FakeStager()
    st._gate_ctr_host[1] = 2**31 - 1
    p, _ = _proof(st)
    st._gate_ctr_host[1] = torch.tensor(-2**31, dtype=torch.int32)  # +1, wrapped
    assert p.on_round(0) is not None and p.timeouts == 1


def test_stager_without_the_counter_api_costs_nothing():
    fake = types.SimpleNamespace(autonomous=True, active=True)
    p = pr.GateProof([fake])
    for r in range(20):
        assert p.on_round(r) is None
    assert p.unarmed_est() == 0


def test_a_failing_proof_never_costs_a_round(caplog):
    class Bad:
        def on_round(self, n):
            raise RuntimeError("boom")

    plan = pr.PlePlan(pre=[], post=[], keep=[], seq_base=0, proof=Bad())
    m = dp
    before = m._GATE_SEQ
    with caplog.at_level(logging.WARNING, logger=pr.logger.name):
        plan.on_round(5)
        plan.on_round(6)
    assert m._GATE_SEQ >= 6 and plan.proof is None
    assert sum("proof failed" in r.getMessage() for r in caplog.records) == 1
    m._GATE_SEQ = before


def test_plan_on_round_drives_the_proof_and_the_gate_seq():
    st = FakeStager()
    proof = pr.GateProof([st], every=1)
    plan = pr.PlePlan(pre=[], post=[], keep=[], seq_base=10, stagers=(st,), proof=proof)
    st.device_round(timeout=1)
    before = dp._GATE_SEQ
    plan.on_round(3)
    assert proof.timeouts == 1 and dp._GATE_SEQ >= 13
    dp._GATE_SEQ = before


def test_plan_stretch_refreshes_the_pinned_counters_and_the_plan_carries_the_proof():
    """PleRun.plan with the injectable recorder: the recorded stretch calls ``snapshot_counters`` of every stager, the plan gets its proof."""
    calls = []
    bs, width, hist = 2, 4, 2
    ctxt = torch.zeros(8, hist, dtype=torch.int64)
    mmap = torch.arange(4)
    pool = types.SimpleNamespace(get_mamba_indices=lambda rows: mmap[rows], get_ngram_context=lambda idx: ctxt.index_select(0, idx))
    flag, windows = torch.zeros(1, dtype=torch.int64), torch.zeros(64, dtype=torch.int64)
    expect = torch.full((1,), -1, dtype=torch.int64)
    seq_t = torch.zeros(1, dtype=torch.int64)
    st = FakeStager()
    st.autonomous = True
    st.active = True
    st.params = lambda: types.SimpleNamespace(ngram_size=3, heads_per_ngram=2)
    st._ctx_cap, st.capacity = 64, 4096
    st._ensure_auto = lambda: True
    st._mbox = ((flag, windows), None)
    st._seq_on = lambda d, p: seq_t
    st._gate_dev = {"cpu": (expect,)}
    st._workers = types.SimpleNamespace(_procs=[types.SimpleNamespace(stdin=types.SimpleNamespace(fileno=lambda: 0))])
    st.snapshot_counters = lambda: calls.append(1)
    recorded = []
    run = pr.PleRun(record=lambda fn: (recorded.append(fn) or [], []), driver=lambda: (0, 0, 0), L=None)
    stage = types.SimpleNamespace(autonomous=True, stagers=(st,))
    rows = torch.arange(bs)
    tokens = torch.zeros(bs, width, dtype=torch.int64)
    try:
        plan = run.plan(stage, pool, rows, tokens, width, first_round=0, seq_base=0)
    except Exception:  # noqa: BLE001 -- the note op needs the native library; the stretch is what is pinned here
        plan = None
    assert recorded, "the stretch was handed to the recorder"
    recorded[0]()
    assert calls == [1], "the recorded stretch refreshes the stager's pinned counter copies"
    if isinstance(plan, pr.PlePlan):
        assert isinstance(plan.proof, pr.GateProof) and plan.proof.stagers == (st,)


# ---- Weg D: the round counter at the RUN end ------------------------------------------------------------------------------------------
# on_round follows only CONSUMED-and-processed rounds; a round the scheduler dropped (round_batch_mismatch / _void,
# formhp_round_run_sched.py: ``return`` before ``cxxrun_result``) never moves it although the pread workers already took its number


def _plan(seq_base):
    return pr.PlePlan(pre=[], post=[], keep=[], seq_base=seq_base)


def test_dropped_rounds_leave_the_counter_behind_until_the_end_moves_it():
    before = dp._GATE_SEQ
    try:
        dp._GATE_SEQ = 0
        plan = _plan(seq_base=100)
        for r in range(0, 5):  # rounds 0..4 processed; 5..8 issued, consumed by the ring, DROPPED by the scheduler (void)
            plan.on_round(r)
        assert dp._GATE_SEQ == 104 < 108  # the workers saw up to 108: the next round would number 105 and reuse a seen number
        plan.on_end(8)
        assert dp._GATE_SEQ == 108
        plan.on_end(3)  # monotone: an earlier end never lowers it
        assert dp._GATE_SEQ == 108
    finally:
        dp._GATE_SEQ = before


def test_run_end_moves_every_composition_plan_and_the_largest_wins():
    from flliper.srt.speculative import formhp_df_run as dfr

    before = dp._GATE_SEQ
    try:
        dp._GATE_SEQ = 0
        cur = types.SimpleNamespace(ple=_plan(10), comps={1: {"ple": _plan(30)}, 2: {"ple": None}})
        end = types.SimpleNamespace(next_round=9)  # last issued = 8
        dfr.DfRun._ple_seq_to_issued(cur, end)
        assert dp._GATE_SEQ == 38
        dfr.DfRun._ple_seq_to_issued(cur, types.SimpleNamespace(next_round=0))  # nothing ran
        dfr.DfRun._ple_seq_to_issued(types.SimpleNamespace(ple=None, comps={}), end)  # no PLE plan: nothing, no error
        assert dp._GATE_SEQ == 38
    finally:
        dp._GATE_SEQ = before


def test_run_end_hook_is_the_first_thing_end_does():
    import pathlib
    import re

    src = (pathlib.Path(pr.__file__).parent / "formhp_df_run.py").read_text()
    body = src[src.index("    def end(self, batch: Any, end: Any)"):]
    first = body.index("self._ple_seq_to_issued(cur, end)")
    assert first < body.index("end.error") and first < body.index("_swap_release(cur)")
    assert not re.search(r"\n    def cancel", body[:first])


def test_sched_drop_path_does_not_reach_on_round_the_reason_for_the_end_hook():
    """The evidence of the drop: the void branch returns before cxxrun_result (the only caller of PlePlan.on_round)."""
    import pathlib

    sched = (pathlib.Path(pr.__file__).parent / "formhp_round_run_sched.py").read_text()
    void_ret = sched.index('self.driver.request("finish")\n            return')
    result_call = sched.index("result = self.worker.cxxrun_result(batch, out)")
    assert void_ret < result_call
    run = (pathlib.Path(pr.__file__).parent / "formhp_df_run.py").read_text()
    assert run.count(".ple.on_round(") == 1 or run.count("cur.ple.on_round(int(out.round))") == 1
